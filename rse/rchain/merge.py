"""Merge of an accepted edit (spec section 8), FROM M_0 (2026-12-12): the chain record (chain.json + R/edits, the fp32
LoRA factors of every accepted edit in order) is the source of truth; the merged checkpoint of generation g + 1 is a
derived cache

    W_{g+1} = bf16( fp32(W_0) + sum over ALL accepted edits k <= g of B_k A_k )

i.e. ONE rounding from the original base, never bf16(fp32(W_g) + B_g A_g) on an already-rounded checkpoint (no
accumulated rounding drift; the merged M_final equals the stacked adapters on M_0 of the final evaluation up to one
rounding). An edit written for M_g was constructed from M_g's weights (e.g. its SVD directions), but the stored delta
B_g A_g is a fixed matrix: summing the deltas on W_0 is exact (W_0 + sum_k B_k A_k is precisely the model every gate
was meant to measure, without the intermediate roundings). Unchanged shards are hard-linked to M_0
(lora_code.primitives.lora.merge_into_model with every accepted LoRA; fp32 accumulation per tensor). The realised-error
readout (max_realised_rel_err) is against this definition: || bf16(W_0 + sum dW) - W_0 - sum dW || / || sum dW ||.

Checkpoints are reproducible from M_0 + the record: `cli.py rebuild --k K` regenerates M_K (the model written by
generation K) and verifies its fingerprint against model.json; `cli.py prune` lists superseded checkpoints (every merged
checkpoint except the newest one, which the next generation / fork serves) and their reclaimable size (files not
hard-linked elsewhere); it deletes them only with --apply or RSE_RCHAIN_PRUNE=1, logging every deletion to
R/logs/prune.jsonl (default: keep).

The merged checkpoint is gens/gNN/model/<model key>_rchain_<domain>_gNN/ (its basename starts with the fw01.profile
model key). The accepted LoRA and its matched random are copied to R/edits/g<NN>_<name>.<ext> and
g<NN>_<name>__random.<ext> as LoRA factors, so (i) M_g can be reconstructed from M_0 and (ii) R_final = M_0 + the
matched randoms of the accepted edits can be built. The gate-best random of the generation (gate.json best_random) is
copied too (g<NN>_<name>__selrandom.<ext>): R_sel = M_0 + those is the selection-matched control of the final
evaluation (impl audit finding 4). An empty generation carries M_g over (model.json source 'carried'). Mock: the model
dir holds model.json {mock, parent, edits} (fingerprint 'mock:<path>').

Device (finding 10.2): the merge runs on the first GPU of the step's GPU list, mapped through CUDA_VISIBLE_DEVICES
(never a hard-coded cuda:0). Disk (10.4): a real merge refuses (exit 1) with less than MERGE_MIN_FREE_GIB free on the
chain's filesystem. Fidelity (5): max_realised_rel_err above MERGE_REL_ERR_WARN is warned and flagged
(merge_fidelity_warning in model.json / chain.json; the final reports it): later generations run on the rounded
checkpoint, the final evaluates the exact stacked factors on M_0.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from rse.b32 import common as CM


def _ext(p: str) -> str:
    return Path(p).suffix.lstrip(".") or "bin"


def device_index(gpus, env: dict | None = None) -> int | None:
    """The CUDA ordinal of physical GPU gpus[0] in this process (CUDA_VISIBLE_DEVICES maps physical -> ordinal; unset:
    ordinal = physical index). None when not visible."""
    import os
    env = os.environ if env is None else env
    if not gpus:
        return None
    phys = int(list(gpus)[0])
    vis = env.get("CUDA_VISIBLE_DEVICES")
    if vis is None or vis.strip() == "":
        return phys
    ids = [x.strip() for x in vis.split(",") if x.strip()]
    return ids.index(str(phys)) if str(phys) in ids else None


def _device(gpus) -> str:
    try:
        import torch
        if torch.cuda.is_available() and gpus:
            k = device_index(gpus)
            if k is not None and k < torch.cuda.device_count():
                return f"cuda:{k}"
    except ImportError:
        pass
    return "cpu"


def check_disk(path, mock: bool, env: dict | None = None) -> dict:
    """Free space on the filesystem of `path` >= MERGE_MIN_FREE_GIB (env override), else exit 1 (real runs)."""
    import os
    from rse.rchain import config as K
    env = os.environ if env is None else env
    need = float(env.get(K.MERGE_MIN_FREE_ENV) or K.MERGE_MIN_FREE_GIB)
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free / 2 ** 30
    if free < need and not mock:
        raise SystemExit(f"rse.rchain merge: only {free:.1f} GiB free on {p} (< {need} GiB needed for a merged "
                         f"checkpoint; {K.MERGE_MIN_FREE_ENV} overrides): free space or move the chain dir")
    return {"free_gib": round(free, 1), "need_gib": need}


def fidelity_warning(report: dict) -> str | None:
    from rse.rchain import config as K
    e = (report or {}).get("max_realised_rel_err")
    if e is None or float(e) <= K.MERGE_REL_ERR_WARN:
        return None
    return (f"max_realised_rel_err {float(e):.4f} > {K.MERGE_REL_ERR_WARN}: the bf16 checkpoint bf16(W_0 + sum dW) "
            "realises the summed accepted deltas only approximately (the next generations run on these rounded "
            "weights; the final evaluates the exact stacked adapters on M_0)")


def _digest(path: str, mock: bool) -> str:
    if mock:
        from lora_code.mock import MockLoRA
        return MockLoRA.from_json(json.loads(Path(path).read_text())).digest()
    from lora_code.primitives.lora import LoRA
    return LoRA.load_raw(Path(path)).digest()


def store_edits(cp, g: int, acc: dict, mock: bool) -> dict:
    """Copy the accepted LoRA, its matched random and the gate-best random into R/edits (digests verified)."""
    out = {}
    todo = [("edit_file", acc["lora_file"], acc["art_digest"], False), ("random_file", acc["random_file"],
                                                                     acc["random_digest"], True)]
    if acc.get("sel_random_file"):
        todo.append(("sel_random_file", acc["sel_random_file"], acc.get("sel_random_digest"), "sel"))
    for key, src, dig, rnd in todo:
        if not src:
            raise SystemExit(f"rse.rchain merge: accepted generation {g} has no {key} source")
        if dig and _digest(src, mock) != dig:
            raise SystemExit(f"rse.rchain merge: {src} digest differs from the recorded {dig}")
        if rnd == "sel":
            dst = cp.edits / f"g{int(g):02d}_{acc['name']}__selrandom.{_ext(src)}"
        else:
            dst = cp.edit_file(g, acc["name"], _ext(src), random=rnd)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or CM.sha_file(dst) != CM.sha_file(src):
            shutil.copy2(src, dst)
        out[key] = str(dst.relative_to(cp.root))
    return out


def base_model(cp) -> str:
    """M_0: the model path of the chain lock."""
    from rse import runlock as RL
    return RL.load(cp.root)["core"]["model_path"]


def prior_parts(cp, g: int, mock: bool) -> list:
    """[(generation, LoRA object, digest)] of every accepted edit of generations < g (chain.json + R/edits; digests
    verified)."""
    out = []
    for k, e in accepted_edits(cp):
        if k >= int(g):
            continue
        p = Path(cp.root) / e["edit_file"]
        if not p.exists():
            raise SystemExit(f"rse.rchain merge: {p} missing: the record of generation {k} is incomplete")
        if mock:
            from lora_code.mock import MockLoRA
            lo = MockLoRA.from_json(json.loads(p.read_text()))
        else:
            from lora_code.primitives.lora import LoRA
            lo = LoRA.load_raw(p)
        if e.get("art_digest") and lo.digest() != e["art_digest"]:
            raise SystemExit(f"rse.rchain merge: {p} digest differs from chain.json (generation {k})")
        out.append((k, lo, lo.digest()))
    return out


def merge_from_base(cp, parts: list, out_dir: Path, gpus, mock: bool) -> tuple[dict, str]:
    """Write bf16(fp32(W_0) + sum of the parts) into out_dir -> (report, fingerprint). parts: [(g, LoRA, digest)]."""
    from rse.rchain import lock as LK
    m0 = base_model(cp)
    if out_dir.exists():
        shutil.rmtree(out_dir)                 # an interrupted merge (no model.json yet) is redone from scratch
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if mock:
        out_dir.mkdir(parents=True)
        body = {"mock": True, "parent": str(m0), "merge_from": "M_0",
                "edits": [{"generation": k, "art_digest": d} for k, _, d in parts]}
        (out_dir / "model.json").write_text(json.dumps(body, indent=1))
        return {"mock": True, "max_realised_rel_err": 0.0, "merge_from": "M_0"}, LK.fingerprint(str(out_dir), True)
    from lora_code.primitives.lora import merge_into_model
    from lora_code.primitives.weights import WeightStore
    report = merge_into_model([lo for _, lo, _ in parts], Path(m0), out_dir, store=WeightStore(Path(m0)),
                              device=_device(gpus))
    report["merge_from"] = "M_0"
    return report, LK.fingerprint(str(out_dir), False)


def run(cp, gp, gpus, mock: bool) -> dict:
    """-> model.json {path, fingerprint, source 'merged' | 'carried', generation, merge_report}; chain.json updated."""
    from rse.rchain import lock as LK
    lk = LK.verify_gen(gp, mock)
    acc = json.loads(gp.accept.read_text())
    if gp.model_record.exists():
        rec = json.loads(gp.model_record.read_text())
        _record_chain(cp, gp, lk, acc, rec)        # idempotent: a crash before the chain.json update is repaired
        return rec
    m_in = lk["core"]["model_path"]
    if not acc.get("accepted"):
        rec = {"path": m_in, "fingerprint": lk["core"]["model_fingerprint"], "source": "carried",
               "generation": gp.g, "merge_report": None, "written": time.strftime("%F %T")}
        CM.dump(gp.model_record, rec)
        _record_chain(cp, gp, lk, acc, rec)
        return rec
    edits = store_edits(cp, gp.g, acc, mock)
    out_dir = gp.model_dir
    disk = check_disk(out_dir.parent, mock)
    if mock:
        from lora_code.mock import MockLoRA
        lo = MockLoRA.from_json(json.loads((Path(cp.root) / edits["edit_file"]).read_text()))
    else:
        from lora_code.primitives.lora import LoRA
        lo = LoRA.load_raw(Path(cp.root) / edits["edit_file"])
    if lo.digest() != acc["art_digest"]:
        raise SystemExit("rse.rchain merge: the accepted LoRA changed after the gate")
    parts = prior_parts(cp, gp.g, mock) + [(gp.g, lo, lo.digest())]
    report, fp = merge_from_base(cp, parts, out_dir, gpus, mock)
    (gp.model_parent / "merge_report.json").write_text(json.dumps(report, indent=1, default=str))
    warn = fidelity_warning(report)
    if warn:
        import sys
        print(f"[rchain merge] WARNING generation {gp.g}: {warn}", file=sys.stderr, flush=True)
    rec = {"path": str(out_dir), "fingerprint": fp, "source": "merged", "generation": gp.g,
           "merge_from": "M_0", "base_model": base_model(cp), "served_parent": m_in,
           "parts": [[k, d] for k, _, d in parts],
           "definition": "bf16(fp32(W_0) + sum of the accepted deltas B_k A_k, k <= g): one rounding from M_0",
           "merge_report": {"max_realised_rel_err": report.get("max_realised_rel_err"),
                            "mean_realised_rel_err": report.get("mean_realised_rel_err"),
                            "file": str((gp.model_parent / "merge_report.json").relative_to(cp.root))},
           "merge_fidelity_warning": warn, "disk": disk, "device": "mock" if mock else _device(gpus),
           "accepted": acc["name"], "kind": acc.get("kind"), "origin": acc.get("origin"), "edits": edits,
           "written": time.strftime("%F %T")}
    CM.dump(gp.model_record, rec)
    _record_chain(cp, gp, lk, acc, rec)
    try:
        pr = prune(cp, apply=False)
        if pr["superseded"]:
            import sys
            print(f"[rchain merge] {len(pr['superseded'])} superseded checkpoint(s), {pr['reclaimable_gib']} GiB "
                  "reclaimable (kept; cli.py prune --apply deletes them, cli.py rebuild --k K regenerates one)",
                  file=sys.stderr)
    except Exception:  # noqa: BLE001 - an informational listing never fails the merge
        pass
    return rec


def _record_chain(cp, gp, lk: dict, acc: dict, rec: dict) -> dict:
    """chain.json generations[g] from model.json + accept.json (the same entry whenever it is written)."""
    from rse.rchain import record as RC
    entry = {"status": "in_progress", "model_in": lk["core"]["model_path"],
             "model_in_fingerprint": lk["core"]["model_fingerprint"], "fold": f"G_{gp.g}",
             "gate_sha256": acc.get("gate_record_sha256"), "notes_sha256": None,
             "model_out": rec["path"], "model_out_fingerprint": rec["fingerprint"], "accepted": None}
    if rec.get("source") == "merged":
        edits = rec["edits"]
        entry["accepted"] = {"name": acc["name"], "kind": acc.get("kind"), "origin": acc.get("origin"),
                             "seed_like": bool(acc.get("seed_like")), "art_digest": acc["art_digest"],
                             "edit_file": edits["edit_file"],
                             "random_name": acc["random_name"], "random_file": edits["random_file"],
                             "random_digest": acc["random_digest"],
                             "sel_random_name": acc.get("sel_random_name"),
                             "sel_random_file": edits.get("sel_random_file"),
                             "sel_random_digest": acc.get("sel_random_digest"),
                             "sel_random_construction": acc.get("sel_random_construction"),
                             "switches": acc.get("switches"), "fork_arm": acc.get("fork_arm"),
                             "max_realised_rel_err": (rec.get("merge_report") or {}).get("max_realised_rel_err"),
                             "merge_fidelity_warning": rec.get("merge_fidelity_warning")}
    cur = RC.generation(cp, gp.g) or {}
    if cur.get("status") in ("accepted", "empty"):
        entry.pop("status")                     # never step a finished generation back to in_progress
    return RC.update_generation(cp, gp.g, entry)


def accepted_edits(cp) -> list:
    """[(g, accepted entry)] of the chain record, in generation order (Part C final: stack them)."""
    from rse.rchain import record as RC
    d = RC.load(cp)
    out = []
    for k in sorted(d.get("generations") or {}, key=int):
        e = d["generations"][k]
        if e.get("accepted"):
            out.append((int(k), e["accepted"]))
    return out


# ---------------------------------------------------------------- rebuild / prune
def merged_generations(cp) -> list:
    """[(g, model.json record)] of every generation whose model.json is a merge, in order."""
    out = []
    for k, _ in accepted_edits(cp):
        gp = cp.gen(k)
        if Path(gp.model_record).exists():
            rec = json.loads(Path(gp.model_record).read_text())
            if rec.get("source") == "merged":
                out.append((k, rec))
    return out


def rebuild(cp, k: int, gpus, mock: bool) -> dict:
    """Regenerate M_k (the checkpoint written by generation k) from M_0 + the record into its own path and verify
    its fingerprint against model.json (exit 1 on a mismatch). An existing checkpoint with the right fingerprint is
    kept."""
    from rse.rchain import lock as LK
    gp = cp.gen(int(k))
    if not Path(gp.model_record).exists():
        raise SystemExit(f"rse.rchain rebuild: generation {k} has no model.json")
    rec = json.loads(Path(gp.model_record).read_text())
    if rec.get("source") != "merged":
        raise SystemExit(f"rse.rchain rebuild: generation {k} carried its model over (nothing to rebuild)")
    if rec.get("merge_from") != "M_0":
        raise SystemExit(f"rse.rchain rebuild: generation {k}'s checkpoint was not merged from M_0: not rebuildable")
    out = Path(rec["path"])
    if out.exists() and LK.fingerprint(str(out), mock) == rec["fingerprint"]:
        return {"generation": int(k), "path": str(out), "rebuilt": False, "fingerprint_ok": True}
    parts = prior_parts(cp, int(k) + 1, mock)
    if [[g, d] for g, _, d in parts] != rec.get("parts"):
        raise SystemExit(f"rse.rchain rebuild: the chain record's edits {[[g, d] for g, _, d in parts]} differ from "
                         f"model.json parts {rec.get('parts')}")
    check_disk(out.parent, mock)
    _, fp = merge_from_base(cp, parts, out, gpus, mock)
    ok = fp == rec["fingerprint"]
    _log(cp, {"op": "rebuild", "generation": int(k), "path": str(out), "fingerprint": fp, "ok": ok})
    if not ok:
        raise SystemExit(f"rse.rchain rebuild: rebuilt M_{k} fingerprint {fp} != model.json {rec['fingerprint']} "
                         "(non-deterministic merge arithmetic?): the rebuilt checkpoint is NOT the one the chain ran on")
    return {"generation": int(k), "path": str(out), "rebuilt": True, "fingerprint_ok": True}


def _own_bytes(p: Path) -> int:
    """Bytes freed by deleting p: files with no other hard link (unchanged shards are links to M_0)."""
    n = 0
    for x in (p.rglob("*") if p.is_dir() else [p]):
        if x.is_file():
            st = x.stat()
            if st.st_nlink == 1:
                n += st.st_size
    return n


def superseded(cp) -> list:
    """[(g, path)] of merged checkpoints not needed any more: every one but the newest merged checkpoint (the model the
    next generation, or a fork's arms, serve) and any model path a not-finished generation lock serves."""
    from rse import runlock as RL
    from rse.rchain import driver as D
    gens = merged_generations(cp)
    if not gens:
        return []
    keep = {str(gens[-1][1]["path"])}
    nxt = D.next_generation(cp)
    gp = cp.gen(nxt)
    if Path(gp.lock).exists():
        keep.add(str(RL.load(gp.root)["core"].get("model_path")))
    return [(g, r["path"]) for g, r in gens if str(r["path"]) not in keep and Path(r["path"]).exists()]


def prune(cp, apply: bool = False) -> dict:
    sup = superseded(cp)
    rows = [{"generation": g, "path": p, "reclaimable_gib": round(_own_bytes(Path(p)) / 2 ** 30, 3)} for g, p in sup]
    tot = round(sum(r["reclaimable_gib"] for r in rows), 3)
    if apply:
        for r in rows:
            _log(cp, dict(r, op="prune"))
            shutil.rmtree(r["path"])
    return {"superseded": rows, "reclaimable_gib": tot, "applied": bool(apply),
            "note": "every pruned checkpoint is reproducible: cli.py rebuild --k <generation>"}


def _log(cp, row: dict) -> None:
    p = Path(cp.root) / "logs" / "prune.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(dict(row, ts=time.strftime("%FT%TZ", time.gmtime()))) + "\n")


def _cmd_rebuild(a) -> int:
    from rse.rchain import cli as CL
    print(json.dumps(rebuild(CL.chain_paths(a), int(a.k), CM.gpus(a.gpus), a.mock)))
    return 0


def _cmd_prune(a) -> int:
    import os
    from rse.rchain import cli as CL
    from rse.rchain import config as K
    r = prune(CL.chain_paths(a), apply=bool(a.apply or os.environ.get(K.PRUNE_ENV) == "1"))
    print(json.dumps(r, indent=1))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("rebuild", help="regenerate the merged checkpoint of generation --k from M_0 + the record")
    CL.add_common(p, gpu=True)
    p.add_argument("--k", type=int, required=True)
    p.set_defaults(func=_cmd_rebuild)
    p = sub.add_parser("prune", help="list (default) or delete (--apply / RSE_RCHAIN_PRUNE=1) superseded checkpoints")
    CL.add_common(p)
    p.add_argument("--apply", action="store_true")
    p.set_defaults(func=_cmd_prune)
