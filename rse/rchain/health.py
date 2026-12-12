"""Generation health / diagnosis stage and the freeze of H_g, V_g and the probe subset (spec section 5).

health   zero adapter 'zero', 4 samples per item (seed blocks 0-1), cap 32,768, token ids kept, on M_g:
         math one stage <gen>/health on screen u G_g; code <gen>/health on G_g (fold tests) and <gen>/health_s on the
         screen T_S (TACO tests). The fold samples are the selection samples of H_g / V_g; the screen samples are the
         diagnosis table the editor sees and the source of the probe subset.
delta    (generation >= 2, 2026-12-12) diagnosis_delta.json: the script-computed change of the screen diagnosis from
         M_{g-1} (previous generation's diagnosis.json) and from M_0 (generation 1's) to M_g on the same screen items:
         per item C / W / T before and after, per-sample flips (T->C, C->T, W->C, C->W, W->T, T->W; sample j of both
         models uses the same decoding seed, so samples are paired by j), change of mean generated length; aggregate
         totals. Built ONLY from screen-role health samples; sealed in frozen.json (diagnosis_delta_sha256); part of
         the editor's base material in every arm (rse.rchain.experience.delta_text).
freeze   diagnosis.json (per screen item C / W / T of 4, lengths, think length; no fold content), probe ids (48 screen
         items with >= 1 non-C, in a per-generation hash order, padded with all-C items), H_g = fold items with >= 1
         non-C selection sample, V_g = the rest (rse.b32.health.headroom_split), sealed in frozen.json and the
         generation lock (rchain_frozen) before any candidate is scored.
"""
from __future__ import annotations

import hashlib
import statistics
import time
from pathlib import Path

from rse.b32 import common as CM
from rse.rchain import config as K

PROBE_RULE = ("screen items with >= 1 non-C (W or T) of their 4 diagnosis samples, ordered by sha256("
              "'rchain:probe:g<NN>:<id>'), first 48; padded with all-C items in the same order when fewer")


def label(g: int) -> str:
    return f"rchain_g{int(g):02d}_health"


def health_adapter() -> list:
    return [{"name": K.HEALTH_ADAPTER, "kind": "zero", "samples": len(K.HEALTH_BLOCKS) * K.BLOCK_N}]


def run_health(gp, dom, gpus, mock, concurrency: int) -> dict:
    """Every health stage in order (complete stages verified and skipped by the scorer); stops at the first stage that
    ends with errors -> {"errors", "stages", "failed_stage"?}."""
    out = {"errors": 0, "stages": {}}
    for st, r in dom.health_stages():
        m = dom.score(gp.root / st, run_dir=gp.root, label=label(gp.g), role=r, ids=dom.role_ids(r),
                      adapters=health_adapter(), blocks={K.HEALTH_ADAPTER: list(K.HEALTH_BLOCKS)}, selection=None,
                      keep_tokens=True, gpus=list(gpus), mock=mock, cap=K.CAP, concurrency=int(concurrency))
        out["stages"][st] = {k: (m or {}).get(k) for k in ("label", "n_items", "errors", "stalled", "complete")}
        if (m or {}).get("errors"):
            out["errors"] = int(m["errors"])
            out["failed_stage"] = st
            break
    return out


def outcomes_of(rec, i: str) -> list:
    from rse.i2.outcomes import outcome
    return [outcome(s, K.CAP) for _, s in sorted(rec.samples[i], key=lambda x: int(x[1]["j"]))]


def think_tokens(s: dict) -> int:
    te = s.get("think_end")
    return int(te) if te is not None else int(s.get("n_tok") or 0)


def diagnosis_rows(view_records, screen_ids: list) -> list:
    """[{'id','C','W','T','mean_tokens','median_tokens','mean_think_tokens'}] per screen item (sorted ids)."""
    rows = []
    for i in sorted(screen_ids):
        ss = [s for _, s in sorted(view_records.samples[i], key=lambda x: int(x[1]["j"]))]
        oc = outcomes_of(view_records, i)
        toks = [int(s.get("n_tok") or 0) for s in ss]
        th = [think_tokens(s) for s in ss]
        rows.append({"id": i, "C": oc.count("C"), "W": oc.count("W"), "T": oc.count("T"), "outcomes": "".join(oc),
                     "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
                     "median_tokens": statistics.median(toks) if toks else None,
                     "mean_think_tokens": round(sum(th) / len(th), 1) if th else None})
    return rows


def probe_order_key(g: int, i: str) -> str:
    return hashlib.sha256(K.PROBE_ORDER_SEED.format(g=int(g), id=i).encode()).hexdigest()


def probe_ids(rows: list, g: int, n: int = K.PROBE_N) -> dict:
    """The fixed probe subset of generation g (rule PROBE_RULE). Returns ids sorted, their hash, and counts."""
    not_c = sorted((r["id"] for r in rows if r["C"] < r["C"] + r["W"] + r["T"]), key=lambda i: probe_order_key(g, i))
    all_c = sorted((r["id"] for r in rows if r["W"] + r["T"] == 0), key=lambda i: probe_order_key(g, i))
    pick = not_c[:n]
    pad = all_c[:max(0, n - len(pick))]
    ids = sorted(pick + pad)
    return {"ids": ids, "sha256": CM.sha_ids(ids), "n": len(ids), "n_not_all_C": len(not_c), "n_padded": len(pad),
            "rule": PROBE_RULE}


FLIPS = ("T->C", "C->T", "W->C", "C->W", "W->T", "T->W")


def delta_rows(before: list, after: list) -> dict:
    """{'rows': per screen item before / after C W T, flips by sample index, d mean tokens; 'totals'} of two diagnosis
    row lists on the same items. Flips need the per-sample outcome strings ('outcomes'); a row without them (an
    older diagnosis) gets flips None."""
    b = {r["id"]: r for r in before}
    a = {r["id"]: r for r in after}
    if set(a) != set(b):
        raise SystemExit("rse.rchain: the two diagnoses are not on the same screen items: no delta")
    rows, tot = [], {"items": len(a), "C_before": 0, "C_after": 0, "W_before": 0, "W_after": 0, "T_before": 0,
                     "T_after": 0, **{f: 0 for f in FLIPS}, "items_changed": 0, "flips_known": True}
    dl = []
    for i in sorted(a):
        x, y = b[i], a[i]
        fl = None
        if x.get("outcomes") and y.get("outcomes") and len(x["outcomes"]) == len(y["outcomes"]):
            fl = {f: 0 for f in FLIPS}
            for o1, o2 in zip(x["outcomes"], y["outcomes"]):
                k = f"{o1}->{o2}"
                if k in fl:
                    fl[k] += 1
            for f in FLIPS:
                tot[f] += fl[f]
        else:
            tot["flips_known"] = False
        d_tok = None if x.get("mean_tokens") is None or y.get("mean_tokens") is None else \
            round(float(y["mean_tokens"]) - float(x["mean_tokens"]), 1)
        if d_tok is not None:
            dl.append(d_tok)
        changed = any(int(x[k]) != int(y[k]) for k in ("C", "W", "T")) or bool(fl and any(fl.values()))
        tot["items_changed"] += int(changed)
        for k in ("C", "W", "T"):
            tot[f"{k}_before"] += int(x[k])
            tot[f"{k}_after"] += int(y[k])
        rows.append({"id": i, "before": {k: int(x[k]) for k in ("C", "W", "T")},
                     "after": {k: int(y[k]) for k in ("C", "W", "T")}, "flips": fl, "d_mean_tokens": d_tok,
                     "changed": changed})
    tot["d_mean_tokens"] = round(sum(dl) / len(dl), 1) if dl else None
    return {"rows": rows, "totals": tot}


def build_delta(gp) -> dict | None:
    """diagnosis_delta.json of generation gp (None for generation 1): vs the previous generation and vs M_0."""
    import json
    from rse.rchain import paths as PA
    if gp.g < 2:
        return None
    cur = json.loads(Path(gp.diagnosis).read_text())
    out = {"generation": gp.g, "screen_role": cur.get("screen_role"), "cap": cur.get("cap"),
           "samples_per_item": cur.get("samples_per_item"), "source": "screen-role health samples only",
           "pairing": "sample j of both models has the same decoding seed (blocks 0-1): flips are counted per j"}
    for key, g0 in (("vs_previous", gp.g - 1), ("vs_M0", 1)):
        pp = PA.GenPaths(gp.chain_root, g0, gp.domain).diagnosis
        if not Path(pp).exists():
            raise SystemExit(f"rse.rchain: {pp} missing: the diagnosis delta needs generation {g0}'s diagnosis")
        prev = json.loads(Path(pp).read_text())
        out[key] = dict(delta_rows(prev["rows"], cur["rows"]), generation_before=g0,
                        diagnosis_before_sha256=CM.sha_file(pp))
    out["diagnosis_sha256"] = CM.sha_file(gp.diagnosis)
    CM.dump(gp.diagnosis_delta, out)
    return out


def summary(rows: list) -> dict:
    n = sum(r["C"] + r["W"] + r["T"] for r in rows)
    c = {k: sum(r[k] for r in rows) for k in ("C", "W", "T")}
    return {"n_items": len(rows), **{k: round(100.0 * v / n, 2) if n else None for k, v in c.items()},
            "n_all_C": sum(1 for r in rows if r["W"] + r["T"] == 0),
            "n_not_all_C": sum(1 for r in rows if r["W"] + r["T"] > 0)}


def _check_covers(hv, ids: list, dom, role: str) -> None:
    if hv.spec.get("ids_sha256") != CM.sha(sorted(ids)) or int(hv.spec.get("n_items") or -1) != len(ids):
        raise SystemExit(f"rse.rchain: {hv.dir} did not score exactly the {role} ids of this generation")
    dom.check_stage_spec(hv.spec, role, hv.dir)


def stage_fingerprints(gp, dom) -> dict:
    return {st: dom.view(gp.root, st).fingerprint() for st, _ in dom.health_stages()}


def records_of(gp, dom, role: str):
    """Records of role 'S' or 'E' from the health stage that holds it (covers checked)."""
    st = dom.health_stage(role)
    hv = dom.view(gp.root, st)
    st_role = dict(dom.health_stages())[st]
    _check_covers(hv, dom.role_ids(st_role), dom, st_role)
    return hv, hv.records(dom.ids(role)["ids"])


def frozen_lock_value(rec: dict) -> dict:
    return {"record_sha256": rec["record_sha256"], "H_sha256": rec["H"]["sha256"], "V_sha256": rec["V"]["sha256"],
            "probe_sha256": rec["probe"]["sha256"]}


def freeze(gp, dom, mock) -> dict:
    """diagnosis.json + sealed frozen.json + RL.add rchain_frozen (an existing record is verified and returned)."""
    from rse import runlock as RL
    from rse.b32 import health as BH
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    from rse.lcb import stage as ST
    if gp.frozen.exists():
        if "rchain_frozen" in RL.load(gp.root):
            return load_frozen(gp, dom)
        # a crash between writing frozen.json and adding it to the lock: nothing after the freeze can have read it (the
        # driver runs no later step before 'freeze' is marked), and the record is a deterministic function of the
        # complete health stages, so it is rebuilt from them (same H / V / probe ids) and then bound
        gp.frozen.unlink()
    for st, _ in dom.health_stages():
        SC2.verify_complete(gp.root / st)
    s_view, s_rec = records_of(gp, dom, "S")
    e_view, e_rec = records_of(gp, dom, "E")
    lk = RL.load(gp.root)
    rows = diagnosis_rows(s_rec, dom.ids("S")["ids"])
    diag = {"generation": gp.g, "model_fingerprint": lk["core"]["model_fingerprint"], "cap": K.CAP,
            "samples_per_item": len(K.HEALTH_BLOCKS) * K.BLOCK_N, "blocks": list(K.HEALTH_BLOCKS),
            "grading": "strict" if dom.name == "math" else "lcb", "screen_role": dom.role_names["S"],
            "summary": summary(rows), "rows": rows, "created": time.strftime("%F %T")}
    CM.dump(gp.diagnosis, diag)
    dl = build_delta(gp)
    pr = probe_ids(rows, gp.g)
    e = dom.ids("E")
    h, v = BH.headroom_split(e_rec, e["ids"], K.CAP)
    fp = e_view.fingerprint()
    rec = CM.sealed({
        "generation": gp.g, "diagnosis_sha256": CM.sha_file(gp.diagnosis), "probe": pr,
        "diagnosis_delta_sha256": CM.sha_file(gp.diagnosis_delta) if dl is not None else None,
        "H": {"ids": h, "sha256": CM.sha_ids(h), "n": len(h)}, "V": {"ids": v, "sha256": CM.sha_ids(v), "n": len(v)},
        "n_E": len(e["ids"]), "E_sha256": e["sha256"], "E_role": e["role"],
        "rule_H": "fold items with >= 1 non-C (W or T) of their 4 selection samples at 32,768 tokens; V = the rest",
        "selection": dict(e_view.selection(), stage_dir=str(e_view.dir.relative_to(gp.root)), model=e_view.zero,
                          samples_per_item=len(e_view.blocks) * e_view.block_n, cap=K.CAP,
                          sample_seeds=sorted({O.sample_seed(e_view.seed, e_view.block_n * b + k, e_view.block_n)
                                               for b in e_view.blocks for k in range(e_view.block_n)}), **fp),
        "records_sha256": ST.records_sha(e_rec, e["ids"]),
        "health_stages": stage_fingerprints(gp, dom), "created": time.strftime("%F %T")})
    CM.dump(gp.frozen, rec)
    RL.add(gp.root, "rchain_frozen", frozen_lock_value(rec))
    return rec


def load_frozen(gp, dom=None) -> dict:
    """The verified frozen record: sealed, = the gen lock's rchain_frozen, diagnosis unchanged; with dom, every health
    stage unchanged since the freeze."""
    from rse import runlock as RL
    rec = CM.load_sealed(gp.frozen, "the frozen H_g / V_g / probe record (step freeze)")
    for k in ("H", "V", "probe"):
        if CM.sha_ids(rec[k]["ids"]) != rec[k]["sha256"]:
            raise SystemExit(f"rse.rchain: {gp.frozen}: {k} ids do not match their hash")
    if RL.load(gp.root).get("rchain_frozen") != frozen_lock_value(rec):
        raise SystemExit(f"rse.rchain: {gp.frozen} is not the record in the generation lock (rchain_frozen)")
    if not gp.diagnosis.exists() or CM.sha_file(gp.diagnosis) != rec["diagnosis_sha256"]:
        raise SystemExit(f"rse.rchain: {gp.diagnosis} changed after the freeze")
    if rec.get("diagnosis_delta_sha256") and (not Path(gp.diagnosis_delta).exists() or
                                              CM.sha_file(gp.diagnosis_delta) != rec["diagnosis_delta_sha256"]):
        raise SystemExit(f"rse.rchain: {gp.diagnosis_delta} changed after the freeze")
    if dom is not None:
        for st, f in rec["health_stages"].items():
            if dom.view(gp.root, st).fingerprint() != f:
                raise SystemExit(f"rse.rchain: the health stage {st} changed after the freeze")
    return rec


def selection_records(gp, dom, ids: list):
    """The selection samples (fold health samples) of the given fold ids."""
    rec = load_frozen(gp)
    hv = dom.view(gp.root, rec["selection"]["stage_dir"])
    if hv.fingerprint() != {k: rec["selection"][k] for k in hv.fingerprint()}:
        raise SystemExit("rse.rchain: the selection stage changed after the freeze")
    return hv.records(list(ids))


def expected_lengths(rec, ids: list) -> dict:
    """{id: mean generated tokens} of one model's frozen samples (the request-order priority, item 12c)."""
    out = {}
    for i in ids:
        ss = [s for _, s in rec.samples.get(i, [])]
        out[i] = round(sum(int(s.get("n_tok") or 0) for s in ss) / len(ss), 1) if ss else 0.0
    return out


def fold_priority(gp, dom, ids: list) -> dict | None:
    """Expected lengths of fold items from the frozen health (selection) samples; None for code (its own order) or
    when RSE_RCHAIN_LENGTH_ORDER=off."""
    import os
    if getattr(dom, "name", "math") != "math" or os.environ.get("RSE_RCHAIN_LENGTH_ORDER", "on") == "off":
        return None
    return expected_lengths(selection_records(gp, dom, ids), ids)


def selection_scheme() -> dict:
    return {"seed": K.SEED, "blocks": list(K.HEALTH_BLOCKS), "block_n": K.BLOCK_N}


def stage_complete_shas(gp, dom) -> dict:
    from rse.i2 import score as SC2
    return {st: CM.sha_file(gp.root / st / SC2.COMPLETE) for st, _ in dom.health_stages()}


def path_rel(p: Path, root: Path) -> str:
    return str(Path(p).relative_to(root))
