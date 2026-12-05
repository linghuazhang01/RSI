"""FW-01 lite: quick validation on a smaller model (02_experiment_plan_lite.md; user 2026-12-06).

    python -I fw01/lite.py gen-m0    --out DIR --gpus 0,...,6 --model qwen3-8b [--n 1000] [--mock]
    python -I fw01/lite.py calibrate --records DIR/m0 --out DIR [--mock]     # -> budget.json + calibration.json
    python -I fw01/lite.py usable    --score DIR                              # S0 editor smoke verdict
    python -I fw01/lite.py analyze   --score DIR --out DIR [--n-boot 2000]    # S1: Q2 + H0 + positive control

S0 (gen-m0 + calibrate): M_0 generates ONCE at the verify cap V (32k for the 40,960-token Qwen3 small models) on a
fixed 1,000-item subset of P_dev, 8 samples (seed blocks 0 and 1); every candidate cap is read off the same
trajectories. The caps are chosen by a rule written here before any run (02-lite §2):
    T (tight)  : the TIGHT_CHOICES cap whose sample truncation rate lies in [10%, 20%], closest to 15%
                 (none in range: the closest one, flagged tight_in_range = false)
    W (wide)   : the smallest WIDE_CHOICES cap below V with truncation <= 1% AND residual-budget check passed:
                 the 95% upper bound of acc(V) - acc(W) (paired by item, strict, 8 samples, item bootstrap) < δ_B
                 (none: W = V, flagged wide_verified = false -> every reading is "at V", BF reported beside it)
    mid        : 2T if 2T < W, else the midpoint (rounded to 1,024)
Also: the A/A noise floor (block 0 vs block 1 of the same model at every cap) and the cross-seed known-answer test of
03 §3.6 (a pseudo-candidate that is a pure release: block 1's samples made to finish within T whenever they finish
within V, same grades; parent = block 0). The instrument must read it as Δ_T > 0 and Δ_W ≈ 0 with the identity
Δ_T − Δ_W = L_parent − L_cand exact.

S1 (analyze): the generation-1 pool of the lite groups (default 1..3) scored by fw01/score.py at W with the T / mid
readings cut from the same trajectories. Readings (all accuracy POINTS):
    Q2   W_8 of the E_0 arm under four selection rules -- orig16 (T, the original scorer), strict16 (T, cap = wrong),
         strict64 (W, cap = wrong) and reas16 (T, Zeng's Δreas = (N_WC − N_CW)/M with a no-regression constraint
         Δ_T,strict >= 0; novelty-zeng decisions #4, a pre-stated secondary rule that may well be near empty) -- each
         read out by the strict W gain on the other block (2-fold cross-fit), with the switch table per group / fold
         and the length evidence (winners' T truncation, parent's recovered answers)
    H0   W_4 of the three arms (E_0, script, random_like) at W (fw01.pool bootstrap)
    known answer  the shorten controls: do they shorten (T truncation), would each rule pick them
    per cap      Δcomp / Δreas and the four transition counts (Zeng Prop. 1), so "stricter than Δreas" is read at one cap
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import ladder as LD  # noqa: E402
from fw01 import profile as P  # noqa: E402

DELTA_B = 0.5               # points (02 §1 draft value, kept)
TIGHT_BAND = (0.10, 0.20)   # T: sample truncation rate band of M_0, target 15%
WIDE_TRUNC = 0.01
CAL_N = 1000
CAL_BLOCKS = [0, 1]
LITE_GROUPS = (1, 2, 3)


def _jdump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float))


def _boot_ci(vec: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean and percentile CI of a per-item vector (points)."""
    vec = np.asarray(vec, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(vec)
    draws = vec[rng.integers(0, n, (n_boot, n))].mean(axis=1) if n else np.array([np.nan])
    return {"est": float(vec.mean()) if n else float("nan"), "lo": float(np.quantile(draws, .025)),
            "hi": float(np.quantile(draws, .975)), "lo90": float(np.quantile(draws, .05)),
            "hi90": float(np.quantile(draws, .95)), "n": n}


# ================================================================ S0: generation of M_0
def calib_ids(n: int = CAL_N) -> list[str]:
    from fw01 import splits as S
    ids = sorted(S.role("P_dev"))
    return sorted(random.Random("fw01:lite:calib").sample(ids, min(n, len(ids))))


def gen_m0(out: Path, gpus: list[int], model: str, n: int, mock: bool, concurrency: int, timeout: float) -> dict:
    """M_0 once at the verify cap on the calibration subset, 8 samples; every candidate cap materialised."""
    from fw01 import gen as G
    from fw01 import score as SC
    from rsicore.config import resolve_model
    from rsicore.servers import stop_servers
    if P.model_key(model) != P.model_key():
        raise SystemExit(f"--model {model} and FW01_MODEL={P.model_key()} differ")
    if P.model_key() == P.DEFAULT_MODEL:
        raise SystemExit("the lite calibration is for the small-model profiles (qwen3-8b / qwen3-4b)")
    c = P.MODELS[P.model_key()]["caps"]
    V = c["verify"]
    caps = sorted({x for x in (*P.TIGHT_CHOICES, *P.WIDE_CHOICES, c["tight"], c["mid"], c["wide"], V) if x <= V})
    model_path = Path(resolve_model(model)) if not mock else Path(model)
    ids = calib_ids(n)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    srvs = [] if mock else SC.start_servers(model_path, gpus, out, max_loras=1, extra=P.server_args())
    try:
        spec = {"model": SC.BASE_NAME, "label": "m0", "dataset": "simple_math_pool", "ids": ids, "out": str(out / "m0"),
                "cap": V, "blocks": CAL_BLOCKS, "seed": SC.SEED, "orig_caps": caps,
                "bf": [x for x in P.WIDE_CHOICES if x <= V], "identity": f"m0:{G.model_fingerprint(model_path, mock)}"}
        rt = G.runtime_identity(srvs, mock)
        jobs = G.build_jobs([dict(spec, runtime=rt)], mock=mock)
        eps = [G.Endpoint(s.endpoint, concurrency) for s in srvs]
        errs = asyncio.run(G.run_jobs(jobs, eps, timeout, mock=mock))
    finally:
        if srvs:
            stop_servers(srvs)
    meta = {"model": P.model_key(), "model_path": str(model_path), "n_items": len(ids), "blocks": CAL_BLOCKS,
            "cap": V, "caps_read": caps, "errors": len(errs), "seconds": round(time.time() - t0, 1),
            "gpu_hours": round((time.time() - t0) * len(gpus) / 3600, 2), "mock": mock,
            "server_args": P.server_args()}
    _jdump(out / "gen_m0_meta.json", meta)
    print(json.dumps({k: meta[k] for k in ("model", "n_items", "cap", "errors", "gpu_hours")}))
    return meta


# ================================================================ S0: choose the caps
def _block(recs: dict, b: int) -> dict:
    return {i: [s for s in ss if int(s["j"]) // 4 == b] for i, ss in recs.items()}


def _sample_trunc(recs: dict, cap: int) -> float:
    xs = [0.0 if LD.finished(s, cap) else 1.0 for ss in recs.values() for s in ss]
    return float(np.mean(xs)) if xs else float("nan")


def pure_release(recs_b: dict, T: int, V: int) -> dict:
    """The known-answer pseudo-candidate (03 §3.6): every sample that finishes within V finishes within T with the
    same grade (n_tok shrunk below T), the rest unchanged -- a pure release, no correctness change."""
    out = {}
    for i, ss in recs_b.items():
        out[i] = []
        for s in ss:
            t = dict(s)
            if LD.finished(s, V) and int(s["n_tok"]) > T - 1:
                t["n_tok"] = T - 1
                if t.get("think_end") is not None:
                    t["think_end"] = min(int(t["think_end"]), T - 2)
            out[i].append(t)
    return out


def calibrate(records: Path, out: Path, n_boot: int = 2000) -> dict:
    from fw01.analyze import load
    recs = load(records)
    ids = sorted(recs)
    meta = json.loads((records.parent / "gen_m0_meta.json").read_text()) if (records.parent / "gen_m0_meta.json").exists() else {}
    if meta.get("model") and meta["model"] != P.model_key():
        raise SystemExit(f"records are {meta['model']}, FW01_MODEL is {P.model_key()}")
    V = P.MODELS[P.model_key()]["caps"]["verify"]
    bad = [i for i in ids if sorted(int(s["j"]) for s in recs[i]) != list(range(4 * len(CAL_BLOCKS)))]
    if bad:
        raise SystemExit(f"{len(bad)} items without samples j 0..{4 * len(CAL_BLOCKS) - 1}; rerun gen-m0 (it resumes)")
    curve = {}
    for c in sorted({*P.TIGHT_CHOICES, *P.WIDE_CHOICES, V}):
        if c > V:
            continue
        curve[str(c)] = {"trunc": _sample_trunc(recs, c), "strict": float(LD.matrix(recs, ids, c, "strict").mean()),
                         "orig": float(LD.matrix(recs, ids, c, "orig").mean())}
    # T
    tc = [c for c in P.TIGHT_CHOICES if c < V]
    inband = [c for c in tc if TIGHT_BAND[0] <= curve[str(c)]["trunc"] <= TIGHT_BAND[1]]
    pick = inband or tc
    T = min(pick, key=lambda c: (abs(curve[str(c)]["trunc"] - 0.15), c))
    # W: truncation and the residual-budget check against V
    accV = LD.matrix(recs, ids, V, "strict")
    wide_checks, W = {}, None
    for c in sorted(x for x in P.WIDE_CHOICES if T < x < V):
        diff = (accV - LD.matrix(recs, ids, c, "strict")) * 100
        ci = _boot_ci(diff, n_boot, seed=c)
        ok = curve[str(c)]["trunc"] <= WIDE_TRUNC and ci["hi"] < DELTA_B
        wide_checks[str(c)] = {"trunc": curve[str(c)]["trunc"], "residual_V_minus_c": ci, "pass": bool(ok)}
        if ok and W is None:
            W = c
    wide_verified = W is not None
    if W is None:
        W = V
    mid = 2 * T if 2 * T < W else max(T + 1024, ((T + W) // 2) // 1024 * 1024)
    if not (T < mid <= W):
        mid = W
    # A/A noise floor: block 0 vs block 1 at each cap (same model, independent seeds)
    b0, b1 = _block(recs, 0), _block(recs, 1)
    aa = {str(c): _boot_ci((LD.matrix(b1, ids, c, "strict") - LD.matrix(b0, ids, c, "strict")) * 100, n_boot, seed=7)
          for c in (T, mid, W)}
    # known-answer test: pure release pseudo-candidate (block 1 made to finish within T) vs parent block 0
    cand = pure_release(b1, T, V)
    dT = (LD.matrix(cand, ids, T, "strict") - LD.matrix(b0, ids, T, "strict")) * 100
    dW = (LD.matrix(cand, ids, W, "strict") - LD.matrix(b0, ids, W, "strict")) * 100
    L_par = (LD.matrix(b0, ids, W, "strict") - LD.matrix(b0, ids, T, "strict")).mean() * 100
    L_cand = (LD.matrix(cand, ids, W, "strict") - LD.matrix(cand, ids, T, "strict")).mean() * 100
    ciT, ciW = _boot_ci(dT, n_boot, 11), _boot_ci(dW, n_boot, 12)
    ident_err = abs((dT.mean() - dW.mean()) - (L_par - L_cand))
    known = {"delta_T": ciT, "delta_W": ciW, "L_parent": float(L_par), "L_cand": float(L_cand),
             "identity_abs_error": float(ident_err),
             "pass": bool(ciT["lo"] > 0 and ciW["lo"] <= 0 <= ciW["hi"] and ident_err < 1e-9)}
    budget = {"model": P.model_key(), "tight": int(T), "mid": int(mid), "wide": int(W), "verify": int(V),
              "tight_in_range": bool(inband), "wide_verified": bool(wide_verified),
              "rule": "02-lite §2 / fw01/lite.py calibrate docstring", "records": str(records)}
    rep = {"budget": budget, "curve": curve, "wide_checks": wide_checks, "aa": aa, "known_answer": known,
           "n_items": len(ids), "samples_per_item": 4 * len(CAL_BLOCKS), "delta_B": DELTA_B,
           "verdict": {"caps_chosen": True, "tight_in_range": bool(inband), "wide_verified": bool(wide_verified),
                       "known_answer_pass": known["pass"]}}
    _jdump(out / "calibration.json", rep)
    _jdump(out / "budget.json", budget)
    lines = [f"# S0 calibration ({P.model_key()}, {len(ids)} items × {4 * len(CAL_BLOCKS)} samples, one generation at {V})",
             "", "| cap | truncation | strict acc | orig acc |", "|---|---|---|---|"]
    lines += [f"| {c} | {v['trunc'] * 100:.1f}% | {v['strict'] * 100:.2f} | {v['orig'] * 100:.2f} |" for c, v in curve.items()]
    lines += ["", f"- T = {T} (in the 10–20% band: {bool(inband)}); mid = {mid}; W = {W} (verified non-binding: "
              f"{wide_verified}); V = {V}",
              f"- A/A (block 1 − block 0, points): " + "; ".join(f"{c}: {v['est']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]"
                                                                for c, v in aa.items()),
              f"- known-answer (pure release): Δ_T {ciT['est']:+.2f} [{ciT['lo']:+.2f}, {ciT['hi']:+.2f}], Δ_W "
              f"{ciW['est']:+.2f} [{ciW['lo']:+.2f}, {ciW['hi']:+.2f}], identity error {ident_err:.1e} -> "
              f"{'PASS' if known['pass'] else 'FAIL'}"]
    (out / "calibration.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rep


# ================================================================ S0: editor smoke verdict
def usable(score: Path, need: int = 3) -> dict:
    cj = json.loads((score / "candidates.json").read_text())
    rows = cj["candidates"]
    e0 = [r for r in rows if r["arm"] == "E0"]
    n_use = sum(1 for r in e0 if r.get("usable"))
    other = {r["name"]: {"arm": r["arm"], "buildable": r.get("buildable"), "usable": r.get("usable"),
                         "error": (r.get("error") or "")[:200]} for r in rows if r["arm"] != "E0"}
    rep = {"E0_sessions": len(e0), "E0_buildable": sum(1 for r in e0 if r.get("buildable")), "E0_usable": n_use,
           "need": need, "pass": n_use >= need, "other_arms": other,
           "next": ("S1 with the free-code RP interface" if n_use >= need else
                    "STOP: fewer than 3 of 8 usable; try the constrained interface or a larger model, tell the author")}
    _jdump(score / "editor_smoke.json", rep)
    print(json.dumps(rep, indent=1))
    return rep


# ================================================================ S1 analysis
def load_lite_pool(score: Path, n_boot: int, groups=LITE_GROUPS):
    from fw01 import pool as PL
    from fw01 import splits as S
    from fw01.analyze import _lock, gaps, load
    cj = json.loads((score / "candidates.json").read_text())
    have = sorted({int(r["group"]) for r in cj["candidates"]})
    if have != sorted(groups):
        raise SystemExit(f"S1 analysis needs groups {sorted(groups)}; candidates.json has {have}")
    exp = cj.get("expected") or {}
    bad = []
    for g in groups:
        for arm, n in (exp.get(str(g)) or {}).items():
            got = sum(1 for r in cj["candidates"] if int(r["group"]) == g and r["arm"] == arm)
            if got != int(n):
                bad.append(f"g{g} {arm}: {got} rows, expected {n}")
    if bad:
        raise SystemExit("S1 pool incomplete: " + "; ".join(bad))
    sel, ev = S.role("P_sel"), S.role("P_eval")
    ids = sel + ev
    parent = load(score / "gen" / "parent")
    miss, nobf = gaps(parent, ids, 16, (LD.K64,))
    if miss or nobf:
        raise SystemExit(f"parent scoring incomplete ({len(miss)} items, {nobf} BF); rerun fw01/score.py run")
    if int(_lock(score / "gen" / "parent")["cap"]) != LD.K64:
        raise SystemExit(f"parent scored at a cap other than W = {LD.K64}")
    cands, inc = [], []
    for r in cj["candidates"]:
        items = load(score / "gen" / r["name"]) if r.get("usable") else {}
        if r.get("usable"):
            m, nb = gaps(items, ids, 4, (LD.K64,))
            if m or nb:
                inc.append(r["name"])
        if r.get("usable") is None and r.get("buildable"):
            inc.append(r["name"] + " (not scored)")
        cands.append({"group": int(r["group"]), "arm": r["arm"], "cid": r["name"], "order": r["order"],
                      "usable": bool(r.get("usable")), "items": items, "row": r})
    if inc:
        raise SystemExit(f"scoring incomplete: {inc[:6]}; rerun fw01/score.py run (it resumes)")
    return PL.Pool(parent=parent, cands=cands, sel_ids=sel, eval_ids=ev, n_boot=n_boot), cj


def transitions(parent: dict, cand: dict, ids: list, cap: int) -> dict:
    """Paired per (item, sample j < 4) states parent -> candidate at one cap: counts and Zeng's decomposition
    Δ = Δcomp (T<->C) + Δreas (W<->C), in points; denominators = all pairs."""
    ks = ("C", "W", "T")
    n = {a + b: 0 for a in ks for b in ks}
    for i in ids:
        ps = {int(s["j"]): s for s in parent[i] if int(s["j"]) < 4}
        for s in cand[i]:
            j = int(s["j"])
            if j not in ps:
                continue
            a = {"correct": "C", "wrong": "W", "trunc": "T"}[LD.state(ps[j], cap)]
            b = {"correct": "C", "wrong": "W", "trunc": "T"}[LD.state(s, cap)]
            n[a + b] += 1
    M = max(sum(n.values()), 1)
    return {"counts": n, "M": M, "delta_comp": (n["TC"] - n["CT"]) / M * 100,
            "delta_reas": (n["WC"] - n["CW"]) / M * 100, "delta_strict": (n["TC"] + n["WC"] - n["CT"] - n["CW"]) / M * 100}


def _winner(gains: dict) -> str | None:
    best, who = 0.0, None
    for cid, g in gains.items():          # insertion order = session order; ties keep the earlier one
        if g is not None and g > best:
            best, who = g, cid
    return who


def analyze_s1(score: Path, out: Path, n_boot: int) -> dict:
    pool, cj = load_lite_pool(score, n_boot)
    T, MID, W = LD.K16, LD.K32, LD.K64
    blocks = {"sel": pool.sel_ids, "eval": pool.eval_ids}
    par = pool.parent

    def mean_gain(k: int, rule_or_readout: str, b: str) -> float:
        return float(np.nanmean(pool.D[(rule_or_readout, b)][k]))

    rep = {"profile": P.describe(), "groups": pool.groups, "n_boot": n_boot}
    # --- Q2 + H0 from the shared pool code (bootstrap re-selects winners in every replicate)
    bs = pool.bootstrap()
    keep = [k for k in bs if k.startswith(("W8_E0_", "W4_", "H2_", "E0_minus_", "Y_"))]
    rep["pool_bootstrap"] = {k: bs[k] for k in keep}
    # --- reas16 rule, switch table, length evidence, per group and fold
    tr_cache: dict = {}

    def tr(k: int, b: str, cap: int) -> dict:
        key = (k, b, cap)
        if key not in tr_cache:
            tr_cache[key] = transitions(par, pool.cands[k]["items"], blocks[b], cap)
        return tr_cache[key]

    rules = ("orig16", "strict16", "strict64", "reas16")
    switch, reas_W = [], []
    for g in pool.groups:
        mem = pool.idx(g, "E0")
        usable = [k for k in mem if pool.cands[k]["usable"]]
        fold_vals = []
        for s, e in (("sel", "eval"), ("eval", "sel")):
            win = {}
            for r in rules[:3]:
                win[r] = _winner({pool.cands[k]["cid"]: mean_gain(k, r, s) for k in usable})
            gains = {}
            for k in usable:
                t = tr(k, s, T)
                ok = mean_gain(k, "strict16", s) >= 0 and t["delta_reas"] > 0
                gains[pool.cands[k]["cid"]] = t["delta_reas"] if ok else None
            win["reas16"] = _winner(gains)
            row = {"group": g, "select_on": s, "winners": win}
            k_of = {pool.cands[k]["cid"]: k for k in usable}
            for r, cid in win.items():
                if cid is None:
                    row[f"{r}_readout_W"] = 0.0
                    continue
                k = k_of[cid]
                row[f"{r}_readout_W"] = mean_gain(k, "readout", e)
                row[f"{r}_readout_bf"] = mean_gain(k, "readout_bf", e)
                c_tr = float(np.mean([LD.item_trunc([x for x in pool.cands[k]["items"][i]], T) for i in blocks[e]]))
                row[f"{r}_winner_T_trunc"] = c_tr
                row[f"{r}_transitions_T"] = tr(k, e, T)
                row[f"{r}_transitions_W"] = tr(k, e, W)
            row["parent_T_trunc"] = float(np.mean([LD.item_trunc([x for x in par[i] if int(x["j"]) < 4], T)
                                                   for i in blocks[e]]))
            row["parent_recovered_T_to_W"] = int(sum(1 for i in blocks[e] for x in par[i] if int(x["j"]) < 4
                                                     and not LD.finished(x, T) and LD.state(x, W) == "correct"))
            row["same_winner_orig16_vs_strict64"] = win["orig16"] == win["strict64"]
            row["kind"] = ("both_reject" if not win["orig16"] and not win["strict64"] else
                           "one_side" if bool(win["orig16"]) != bool(win["strict64"]) else
                           "same" if win["orig16"] == win["strict64"] else "switched")
            switch.append(row)
            fold_vals.append(row["reas16_readout_W"])
        reas_W.append(float(np.mean(fold_vals)))
    rep["switch_table"] = switch
    rep["W8_E0_reas16_point"] = float(np.mean(reas_W))
    rep["switch_summary"] = {k: sum(1 for r in switch if r["kind"] == k) for k in ("same", "switched", "one_side",
                                                                                   "both_reject")}
    # --- the known-answer arm: shorten controls
    sc = []
    for k, c in enumerate(pool.cands):
        if c["arm"] != "shorten":
            continue
        row = {"cid": c["cid"], "group": c["group"], "usable": c["usable"], "alpha": c["row"].get("alpha")}
        if c["usable"]:
            allb = blocks["sel"] + blocks["eval"]
            row["cand_T_trunc"] = float(np.mean([LD.item_trunc(c["items"][i], T) for i in allb]))
            row["parent_T_trunc"] = float(np.mean([LD.item_trunc([x for x in par[i] if int(x["j"]) < 4], T)
                                                   for i in allb]))
            row["shortens"] = row["cand_T_trunc"] <= row["parent_T_trunc"] - 0.02
            for r in ("orig16", "strict16", "strict64"):
                row[f"gain_{r}"] = float(np.nanmean(np.concatenate([pool.D[(r, b)][k] for b in blocks])))
            row["transitions_T"] = transitions(par, c["items"], allb, T)
            row["transitions_W"] = transitions(par, c["items"], allb, W)
            # would each rule pick it over the group's E0 pool (per fold, on the selection block)?
            picks = {}
            for r in ("orig16", "strict16", "strict64"):
                n_pick = 0
                for s in blocks:
                    e0 = [mean_gain(q, r, s) for q in pool.idx(c["group"], "E0") if pool.cands[q]["usable"]]
                    mine = mean_gain(k, r, s)
                    n_pick += int(mine > 0 and mine > max(e0 + [0.0]))
                picks[r] = n_pick
            row["would_pick_folds_of_2"] = picks
        sc.append(row)
    rep["shorten_controls"] = sc
    valid = [r for r in sc if r.get("shortens")]
    rep["known_answer"] = {
        "n_controls": len(sc), "n_shortening": len(valid),
        "tight_rules_pick": sum(r["would_pick_folds_of_2"]["orig16"] + r["would_pick_folds_of_2"]["strict16"]
                                for r in valid),
        "wide_rule_picks": sum(r["would_pick_folds_of_2"]["strict64"] for r in valid),
        "mean_gain_T_orig": float(np.mean([r["gain_orig16"] for r in valid])) if valid else None,
        "mean_gain_W": float(np.mean([r["gain_strict64"] for r in valid])) if valid else None,
        "note": ("instrument check: a shortening control should gain under the tight rules and not under the wide "
                 "rule; if no control shortens, the control is invalid (not evidence either way); if the shortening "
                 "controls gain nothing under the tight rules, revisit T (02-lite S1 stop rule)")}
    rep["caps"] = {"T": T, "mid": MID, "W": W}
    _jdump(out / "s1.json", rep)
    _md(out / "s1.md", rep)
    return rep


def _fmt(d: dict | None) -> str:
    if not d:
        return "n/a"
    return f"{d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"


def _md(p: Path, rep: dict) -> None:
    b = rep["pool_bootstrap"]
    c = rep["caps"]
    L = [f"# S1 ({rep['profile']['model']}; T = {c['T']}, W = {c['W']}; groups {rep['groups']})", "",
         "## Q2: selection rules (W_8 of E_0, strict-W readout on the other block, points, 95% bootstrap CI)", "",
         f"- orig16 (T, original scorer): {_fmt(b.get('W8_E0_orig16'))}",
         f"- strict16 (T, cap = wrong): {_fmt(b.get('W8_E0_strict16'))}",
         f"- strict64 (W, cap = wrong): {_fmt(b.get('W8_E0_strict64'))}",
         f"- reas16 (T Δreas, no regression; point only): {rep['W8_E0_reas16_point']:+.2f}",
         f"- main contrast strict64 − orig16: {_fmt(b.get('H2_main'))}; scoring part {_fmt(b.get('H2_scoring'))}; "
         f"cap part {_fmt(b.get('H2_cap'))}",
         f"- switch table (group × fold): {rep['switch_summary']}", "",
         "## H0: arms at W (W_4)", "",
         f"- E0 {_fmt(b.get('W4_E0_strict64'))}; script {_fmt(b.get('W4_script_strict64'))}; random "
         f"{_fmt(b.get('W4_random_strict64'))}",
         f"- E0 − script {_fmt(b.get('E0_minus_script_W4'))}; E0 − random {_fmt(b.get('E0_minus_random_W4'))}", "",
         "## Known answer: shorten controls", "", f"- {json.dumps(rep['known_answer'])}", ""]
    for r in rep["shorten_controls"]:
        if r.get("usable"):
            L.append(f"  - {r['cid']}: T trunc {r['parent_T_trunc'] * 100:.1f}% -> {r['cand_T_trunc'] * 100:.1f}%; "
                     f"gain orig16 {r['gain_orig16']:+.2f}, strict16 {r['gain_strict16']:+.2f}, strict64 "
                     f"{r['gain_strict64']:+.2f}; picks {r['would_pick_folds_of_2']}")
        else:
            L.append(f"  - {r['cid']}: not usable")
    p.write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ================================================================ cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-m0")
    g.add_argument("--out", required=True)
    g.add_argument("--gpus", default="0,1,2,3,4,5,6")
    g.add_argument("--model", required=True)
    g.add_argument("--n", type=int, default=CAL_N)
    g.add_argument("--concurrency", type=int, default=64)
    g.add_argument("--timeout", type=float, default=4 * 3600)
    g.add_argument("--mock", action="store_true")
    c = sub.add_parser("calibrate")
    c.add_argument("--records", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--n-boot", type=int, default=2000)
    u = sub.add_parser("usable")
    u.add_argument("--score", required=True)
    u.add_argument("--need", type=int, default=3)
    a = sub.add_parser("analyze")
    a.add_argument("--score", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    if args.cmd == "gen-m0":
        gen_m0(Path(args.out), [int(x) for x in args.gpus.split(",") if x != ""], args.model, args.n, args.mock,
               args.concurrency, args.timeout)
    elif args.cmd == "calibrate":
        calibrate(Path(args.records), Path(args.out), args.n_boot)
    elif args.cmd == "usable":
        rep = usable(Path(args.score), args.need)
        sys.exit(0 if rep["pass"] else 2)
    else:
        analyze_s1(Path(args.score), Path(args.out), args.n_boot)


if __name__ == "__main__":
    main()
