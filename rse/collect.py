"""Collect the candidates of iter-1 session launches and build their matched random directions.

Allocation (iter-1 decision 1): every launch wrote gen_00/rse_allocation.json before any session ran (thread ->
candidate name, arm, editor seed, 1:1 random partner). collect requires a TERMINAL state for every allocated thread
(a candidates.jsonl row: built, or a confirmed failure = the zero edit); a thread without one stops the collection.
Rows that are not in the allocation, duplicate names or duplicate pairings are errors. The allocation is copied into
candidates.json and every later step (scoring, analysis) works from it.

Per candidate (one per editor session = allocated attempt, "按分配尝试计"): arm, program, the frozen construction note
(a note without its freeze record, or whose hash differs, is rejected: the candidate is a failure), the edit
description parsed from the built LoRA (layers, modules, rank, per-module ||dW||/||W||, edit type = Paper B's
classify() strategy), the tools used, the construction trace (rse.trace: recovered slice + sandbox lineage +
three-way check; the number of items whose activations made the directions comes from the lineage), the note's
consistency flag (checked on verified execution facts only, plan §3.2), process features, and the status:
    ok | failed (no build / empty / no valid or no frozen note / error) | over_cap (rank > 64 or ||dW||/||W|| > 0.1)
failed and over_cap count as the zero edit (idea §2.4); degeneracy is decided at scoring (rse.score, guard v3).
Matched random direction (iter-1 decision 11; audit round 2): same modules and ranks, Gaussian directions, and
per-module ||dW||_F matched IN THE DEPLOYED FORMAT (both sides cast to bf16 as save_peft serves them) in the band
[source * (1 - DEPLOYED_RTOL), source] -- from below, so under the same deployed cap the random never exceeds it alone;
a module whose deployed source norm is 0 gets a zero B. A pair that cannot be matched (e.g. underflow) is recorded
(status pair_unmatched on both rows) and both count as zero edits; collection never aborts on it. Every history editor candidate / every attr candidate
(random-attr). iter-1 C2: the random direction is scored on its own guard result; it is NOT built only when there is
nothing to match:
    source failed    -> status source_failed (no LoRA to match)
    source over_cap  -> status source_over_cap (the matched direction would exceed the same cap: treated as not built)
Both count as the zero edit; a source that later fails the degeneracy guard keeps its random direction.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rse import config as C
from rse import note as N

PREFIX, RANDOM_PREFIX, RANDOM_ARM = C.PREFIX, C.RANDOM_PREFIX, C.RANDOM_ARM
DEPLOYED_RTOL = 1e-2               # |deployed ||dW|| of the random - of the source| <= 1% of the source's


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _seed(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def edit_facts(path: Path, mock: bool, store=None) -> dict:
    """{modules, layers, leaves, ranks, max_rank, rel_max, rel: {module: ||dW||/||W||}, n_modules}."""
    if mock:
        d = json.loads(Path(path).read_text())
        mods = {m: {"rank": int(v.get("rank", 1)), "rel": float(v.get("rel", 0.0))} for m, v in d["modules"].items()}
        gain, damage = float(d.get("gain", 0)), float(d.get("damage", 0))
    else:
        from lora_code.primitives.lora import LoRA
        lo = LoRA.load_raw(Path(path))
        mods = {}
        for m in lo.modules():
            w = float(store.norm(m)) if store is not None else float("nan")
            mods[m] = {"rank": int(lo.rank(m)), "rel": float(lo.fro_norm(m)) / max(w, 1e-30)}
        gain = damage = None
    layers = sorted({int(m.split(".")[1]) for m in mods if m.split(".")[0] == "layers"})
    leaves = sorted({m.split(".")[-1] for m in mods})
    blocks = sorted({".".join(m.split(".")[2:]) for m in mods})
    out = {"modules": sorted(mods), "n_modules": len(mods), "layers": layers, "leaves": leaves, "types": blocks,
           "ranks": sorted({v["rank"] for v in mods.values()}), "max_rank": max((v["rank"] for v in mods.values()),
                                                                              default=0),
           "rel_max": max((v["rel"] for v in mods.values()), default=0.0),
           "rel_total": sum(v["rel"] ** 2 for v in mods.values()) ** 0.5,
           "rel": {m: round(v["rel"], 6) for m, v in mods.items()},
           "rank_of": {m: v["rank"] for m, v in mods.items()}}
    if mock:
        out["mock_gain"], out["mock_damage"] = gain, damage
    return out


def over_cap(facts: dict) -> list[str]:
    bad = []
    if facts["max_rank"] > C.RANK_CAP:
        bad.append(f"rank {facts['max_rank']} > {C.RANK_CAP}")
    if facts["rel_max"] > C.TAU:
        bad.append(f"||dW||/||W|| {facts['rel_max']:.4f} > {C.TAU}")
    return bad


def _session(rd: Path) -> dict:
    p = rd / "gen_00" / "rse_session.json"
    if not p.exists():
        raise SystemExit(f"{rd}: no gen_00/rse_session.json (not an rse launch)")
    return json.loads(p.read_text())


def allocation(rd: Path) -> dict:
    p = Path(rd) / "gen_00" / "rse_allocation.json"
    if not p.exists():
        raise SystemExit(f"{rd}: no gen_00/rse_allocation.json (the launch did not record its allocation)")
    a = json.loads(p.read_text())
    body = {k: v for k, v in a.items() if k not in ("sha256", "created")}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != a.get("sha256"):
        raise SystemExit(f"{p}: edited after the launch (hash mismatch)")
    return a


def frozen_notes(gd: Path) -> dict:
    out = {}
    for r in _jsonl(gd / "rse_notes.jsonl"):
        out[r["cid"]] = r                     # the last build record of a cid (an infra retry rebuilds it)
    return out


def collect(run_dirs: list[Path], out: Path, eval_set: str, mock: bool, model_path: str | None = None) -> dict:
    import yaml
    store = None
    rows = []
    stages = set()
    allocs = {}
    for rd in run_dirs:
        rd = Path(rd)
        lock = yaml.safe_load((rd / "run_config.yaml").read_text())
        if bool(lock.get("mock")) != bool(mock):
            raise SystemExit(f"{rd}: run mode mock={lock.get('mock')} but collect mock={mock}")
        model_path = model_path or lock.get("model_path")
        sess = _session(rd)
        alloc = allocation(rd)
        stg = sess["stage"]
        if alloc["stage"] != stg:
            raise SystemExit(f"{rd}: allocation of stage {alloc['stage']}, session record of {stg}")
        stages.add(stg)
        allocs[str(rd)] = alloc
        gd = rd / "gen_00"
        notes = frozen_notes(gd)
        st = json.loads((rd / "state.json").read_text()) if (rd / "state.json").exists() else {}
        if not any(k.endswith("/search") for k in st):
            raise SystemExit(f"{rd}: the session search is not finished (state.json)")
        if not mock and store is None:
            from lora_code.primitives.weights import WeightStore
            store = WeightStore(Path(model_path))
        by_thread = {}
        for r in _jsonl(gd / "candidates.jsonl"):
            th = int(r.get("thread", 0))
            if str(th) not in alloc["threads"]:
                raise SystemExit(f"{rd}: candidate {r.get('cid')} of thread {th} is not in the allocation")
            by_thread[th] = r                         # the last record of a thread (an infra retry rebuilds it)
        missing = sorted(int(t) for t in alloc["threads"] if int(t) not in by_thread)
        if missing:
            raise SystemExit(f"{rd}: allocated thread(s) {missing} have no terminal state in gen_00/candidates.jsonl "
                             "(neither built nor a recorded failure): collection blocked")
        for th in sorted(by_thread):
            r = by_thread[th]
            a = alloc["threads"][str(th)]
            arm = a["arm"]
            if sess["threads"].get(str(th), {}).get("arm") != arm:
                raise SystemExit(f"{rd}: thread {th} arm differs between the allocation and the session record")
            prog_p = gd / (r.get("program") or f"programs/{r['cid']}.py")
            program = prog_p.read_text() if prog_p.exists() else ""
            nt, nerr = N.extract(program)
            fr = notes.get(r["cid"])
            note_ok = nt is not None and not N.validate(nt)
            if nt is not None and not (fr and fr.get("sha256")):
                note_ok, nerr = False, "construction note without its freeze record (gen_00/rse_notes.jsonl)"
            if fr and fr.get("sha256") and nt is not None and N.freeze(nt) != fr["sha256"]:
                raise SystemExit(f"{rd} {r['cid']}: the construction note changed after it was frozen")
            art = r.get("artifact") or {}
            row = {"name": a["name"], "arm": arm if stg.endswith("main") else "history",
                   "kind": "editor", "stage": stg, "cid": r["cid"], "thread": th, "run_dir": str(rd),
                   "seed": a.get("seed"), "session_replica": sess["threads"].get(str(th), {}).get("replica"),
                   "random_partner": a.get("random_partner"),
                   "program_file": str(prog_p), "program_sha256": hashlib.sha256(program.encode()).hexdigest(),
                   "path": art.get("path"), "art_digest": art.get("digest"), "error": r.get("error"),
                   "strategy": art.get("strategy"), "tools_used": art.get("tools_used") or {},
                   "edit_summary": art.get("edit"), "note": nt, "note_valid": bool(note_ok),
                   "note_sha256": (fr or {}).get("sha256"), "note_error": nerr,
                   "cost": r.get("cost") or {}}
            buildable = bool(art.get("path")) and int(art.get("modules") or 0) > 0 and not r.get("error") and note_ok
            session = N.session_calls(gd / "editor" / f"thread_{th}.jsonl")
            ptools = N.program_calls(program, art.get("tools_used"))
            row["session_calls"] = session
            row["program_tools"] = ptools
            row["program_stripped"] = N.strip(program)
            row["process"] = N.process_features(session + N.API_CALL.findall(N.strip(program)))
            facts = edit_facts(Path(art["path"]), mock, store) if buildable else None
            row["edit"] = facts
            if facts is not None:
                row["edit"]["type"] = art.get("strategy") or "unknown"
                bad = over_cap(facts)
                row["status"] = "over_cap" if bad else "ok"
                row["cap_detail"] = bad
            else:
                row["status"] = "failed"
            from rse import trace as T
            row["trace"] = T.candidate_trace(gd, th, r["cid"], program, facts)
            lf = row["trace"].get("lineage_facts") or {}
            if facts is not None:
                row["edit"]["n_items_directions"] = lf.get("n_items_directions")
                row["edit"]["acts_modules"] = lf.get("acts_modules")
            row["trace_ops"] = T.trace_ops(row)
            if nt is not None:
                row["consistency"] = N.consistency_trace(nt, session, row["trace_ops"], facts or {})
            else:
                row["consistency"] = {"consistent": False, "flag": "无说明", "mismatches": ["no note"], "n_claims": 0}
            if mock and facts is not None:
                row["mock_skill"] = round(float(facts["mock_gain"]) - float(facts["mock_damage"]), 6)
            rows.append(row)
    if len(stages) != 1:
        raise SystemExit(f"rse.collect: runs of several stages {sorted(stages)}; collect one stage per score dir")
    stg = stages.pop()
    out.mkdir(parents=True, exist_ok=True)
    rows += randoms(rows, out, mock, store)
    seen, partners = set(), set()
    for r in rows:
        if r["name"] in seen:
            raise SystemExit(f"duplicate candidate name {r['name']}")
        seen.add(r["name"])
        if r.get("paired_with"):
            if r["paired_with"] in partners:
                raise SystemExit(f"duplicate pairing: {r['paired_with']} has two random partners")
            partners.add(r["paired_with"])
    allocated = sorted(t["name"] for a in allocs.values() for t in a["threads"].values())
    pairs = {k: v for a in allocs.values() for k, v in (a.get("pairs") or {}).items()}
    if len(allocated) != len(set(allocated)):
        raise SystemExit("rse.collect: the same candidate name is allocated by several launches")
    got_pairs = {r["paired_with"]: r["name"] for r in rows if r.get("paired_with")}
    if got_pairs != pairs:
        raise SystemExit(f"rse.collect: random pairing differs from the allocation ({sorted(set(got_pairs.items()) ^ set(pairs.items()))[:6]})")
    cj = {"stage": stg, "eval_set": eval_set, "mock": bool(mock), "model": C.MODEL, "model_path": model_path,
          "runs": [str(x) for x in run_dirs], "rows": rows,
          "allocation": {"launches": {k: {"sha256": a["sha256"], "binding": a.get("binding") or {}}
                                      for k, a in allocs.items()},
                         "editors": allocated, "pairs": pairs,
                         "arms": {arm: sorted(r["name"] for r in rows if r["arm"] == arm)
                                  for arm in sorted({r["arm"] for r in rows})}}}
    (out / "candidates.json").write_text(json.dumps(cj, indent=1, ensure_ascii=False))
    by = {}
    for r in rows:
        by.setdefault(r["arm"], {}).setdefault(r["status"], 0)
        by[r["arm"]][r["status"]] += 1
    print(json.dumps({"stage": stg, "eval_set": eval_set, "by_arm": by}, ensure_ascii=False))
    return cj


def deployed_norms(lo, mock: bool) -> dict:
    """{module: ||B A||_F} after the cast to bf16 that save_peft serves (mock: the stored norm)."""
    if mock:
        return {m: float(v.get("rel", 0.0)) for m, v in lo.modules_.items()}
    import torch

    from lora_code.primitives.lora import lowrank_fro
    return {m: float(lowrank_fro(A.to(torch.bfloat16).float(), B.to(torch.bfloat16).float()))
            for m, (A, B) in lo.factors.items()}


def random_deployed(src, seed: int, mock: bool, rtol: float = DEPLOYED_RTOL):
    """fw01.arms.random_like, then each module rescaled until its deployed (bf16) norm lies in [want * (1 - rtol),
    want] (audit round 2): matched FROM BELOW the source's deployed norm, so under the same deployed cap the random
    direction is never the only one over it; the scale is split evenly over A and B (sqrt each), so neither factor
    underflows alone. A module whose deployed source norm is 0 gets B = 0. -> (lora, report); report["ok"] False =
    the pair cannot be matched (recorded; both sides then count as zero edits, rse.collect.randoms)."""
    from fw01.arms import random_like
    lo = random_like(src, seed, mock=mock)
    want = deployed_norms(src, mock)
    if not mock:
        import math

        import torch
        for m in lo.modules():
            A, B = lo.factors[m]
            if want[m] == 0.0:
                lo.factors[m] = (A, torch.zeros_like(B))
                continue
            for _ in range(8):
                got = deployed_norms(type(lo)({m: (A, B)}), False)[m]
                if want[m] * (1 - rtol) <= got <= want[m]:
                    break
                if not (got > 0.0) or not math.isfinite(got):
                    break                                   # underflow / overflow: unmatched, reported below
                f = (want[m] * (1 - rtol / 4)) / got         # aim inside the band, just below the source
                r = math.sqrt(f)
                A, B = A * r, B * r
            lo.factors[m] = (A, B)
    got = deployed_norms(lo, mock)
    rel = {m: (abs(got[m] - want[m]) / want[m] if want[m] else (0.0 if got[m] == 0 else float("inf"))) for m in want}
    above = [m for m in want if got[m] > want[m]]
    ranks_ok = sorted(lo.modules()) == sorted(src.modules()) and all(lo.rank(m) == src.rank(m) for m in src.modules())
    rep = {"rtol": rtol, "max_rel_err": max(rel.values(), default=0.0), "ranks_and_modules_match": bool(ranks_ok),
           "above_source": above, "rule": "deployed norm in [source * (1 - rtol), source]",
           "ok": bool(ranks_ok and all(v <= rtol for v in rel.values()) and not above),
           "deployed_norms_source": {m: round(v, 8) for m, v in want.items()},
           "deployed_norms_random": {m: round(v, 8) for m, v in got.items()}}
    return lo, rep


def randoms(rows: list[dict], out: Path, mock: bool, store=None) -> list[dict]:
    res = []
    for r in rows:
        pre = r["name"].split("_t")[0]
        if pre not in RANDOM_PREFIX:
            continue
        name = C.random_name(r["name"])
        if r.get("random_partner") not in (None, name):
            raise SystemExit(f"{r['name']}: allocated random partner {r.get('random_partner')} != {name}")
        row = {"name": name, "arm": RANDOM_ARM[pre], "kind": "random", "stage": r["stage"], "paired_with": r["name"],
               "thread": r["thread"], "status": "source_" + r["status"] if r["status"] != "ok" else "ok",
               "path": None, "edit": None, "note": None, "error": None,
               "not_built_reason": {"failed": "source failed to build: nothing to match",
                                    "over_cap": "source exceeds the caps: the matched direction would exceed them too "
                                                "(treated as not built)"}.get(r["status"])}
        if r["status"] == "ok":
            seed = _seed("iter0:random", r["name"], r.get("art_digest"))   # same seed rule as iter-0
            d = out / "random"
            d.mkdir(parents=True, exist_ok=True)
            if mock:
                from lora_code.mock import MockLoRA
                src = MockLoRA.from_json(json.loads(Path(r["path"]).read_text()))
                lo, rep = random_deployed(src, seed, mock=True)
                p = d / f"{name}.json"
                p.write_text(json.dumps(lo.to_json()))
            else:
                from lora_code.primitives.lora import LoRA
                lo, rep = random_deployed(LoRA.load_raw(Path(r["path"])), seed, mock=False)
                p = d / f"{name}.safetensors"
                lo.save_raw(p)
            if not rep["ok"]:
                # audit round 2: never a stage abort; the pair is recorded and BOTH sides count as zero edits
                row.update(status="pair_unmatched", deployed_match=rep, seed=seed,
                           not_built_reason="the matched random direction cannot be built within the deployed-norm "
                                            "band of its source: the pair counts as two zero edits")
                r.update(status="pair_unmatched", pair_unmatched=rep)
                res.append(row)
                continue
            row.update(path=str(p), seed=seed, art_digest=lo.digest(), deployed_match=rep,
                       edit={k: r["edit"][k] for k in ("modules", "n_modules", "layers", "leaves", "types", "ranks",
                                                       "max_rank", "rel_max", "rel_total", "rel")},
                       strategy="random_like (matched, deployed format)")
            row["edit"]["type"] = "random_like (matched)"
            if mock:
                row["mock_skill"] = 0.0
        res.append(row)
    return res
