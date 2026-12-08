"""Main-comparison analysis and the decision report (research-plan/iter-1 plan §2, §5, §6; idea §2.1).

Readouts per arm (raw-native, attr, random-attr), by allocated attempt (a failed / over-cap / degenerate candidate is
the zero edit; a random-attr direction is the zero edit only when it was not built -- its source failed to build or
exceeded the caps -- or when it failed its OWN degeneracy guard, iter-1 C2), with the valid rate and the valid-only
distribution beside it. Main readout: Δacc@64k vs the pooled zero adapters (rse.readouts), on E_b; required beside it:
the truncation-rate change, Δacc at the 16k / 32k prefixes and the cap sensitivity s; secondary: the conservative real
gain and the forced-answer (BF) gain.
Bootstrap (2,000): candidates resampled within arm, items resampled within E_b, all arms share the same resampled item
ids in a replicate, random-attr resampled paired with its source attr candidate (the same candidate indices).

Gate 0 (validity, plan §6) BEFORE any method reading; any failure = "engineering problem": no method conclusion, the
round does not count as an adjustment round:
  - raw-native and attr each have >= 8 of 12 valid candidates; random-attr has >= 8 of 12 valid;
  - A/A passes (C6: pooled zero adapters minus the parent base, interval contains 0 and |point| < 1.5) on E_b and E_a;
  - the zero-adapter drift check passes on both scoring stages (E_a history pool, E_b main comparison).
Gate 1 only when gate 0 passes: D1 = attr - random-attr, D2 = attr - raw-native (mean Δacc difference, 95% interval,
smallest meaningful effect 1.0 point) and the four pre-registered branches. When gate 0 fails the report says so and
prints no D1 / D2 reading and no branch (analysis.json keeps the numbers under "descriptive_only_gate_failed").
Mechanism diagnostics (plan §5 + iter-0's): cap sensitivity s by arm; truncation change vs Δacc; edit magnitude (relative
norm, rank, number of modules) vs Δacc; number of items whose activations made the directions (sandbox lineage);
share of construction notes inconsistent with the construction trace; construction notes / process features; edit
type and layer-set distributions and repeat rate vs the history programs -- program similarity on the construction
trace (final program + recovered code + lineage, plan §3.2); expectation accuracy; notes validator violation rate.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from rse import config as C
from rse import readouts as R

ARMS = ("raw-native", "attr", "random-attr")

RULES = [
    ("D1、D2 点估计都 > 0", "方向成立",
     "触发扩展（iter-0 方案 §5：加 2 个历史池、distill、attr-perm，每臂 20 个），在合并数据上做 Stage A 正式判定"),
    ("D1 ≤ 0 且上界 < 1.0", "编辑者方向不比随机好", "停止；下一轮诊断编辑者（计 1 轮调整）"),
    ("D2 ≤ 0 且上界 < 1.0（D1 > 0）", "归因笔记不比原始历史好", "停止扩展；下一轮查笔记质量（计 1 轮调整）"),
    ("其他", "未分辨", "只补候选与历史池，再判"),
]
GATE_FAIL = ("第 0 关（有效性）未通过：判“工程问题”，不下方法结论，本轮不计调整轮数。D1 / D2 与判定分支均不报告；"
             "先修复下列未通过项再重跑。")


def decide(d1: dict, d2: dict, mde: float = C.MIN_EFFECT_POINTS) -> int:
    """Index into RULES (plan §6 gate 1, locked before the run). Only meaningful after gate 0 passed."""
    if d1["mean"] > 0 and d2["mean"] > 0:
        return 0
    if d1["mean"] <= 0 and d1["hi"] < mde:
        return 1
    if d2["mean"] <= 0 and d2["hi"] < mde and d1["mean"] > 0:
        return 2
    return 3


def valid_needed(k: int, scaled: bool = False) -> int:
    """>= 8 of 12 (plan §6). Main comparison: exactly 8 (with exactly 12 allocated, checked separately). Smoke / mock
    runs with a reduced allocation (scaled=True): ceil(8 * K / 12)."""
    if not scaled:
        return C.VALID_MIN
    return int(math.ceil(C.VALID_MIN * k / C.MAIN_SESSIONS_PER_ARM - 1e-9))


def validity_gate(arms: dict, aa: dict, drift: dict, scaled: bool = False, extra: list | None = None) -> dict:
    """arms = {arm: {"k", "valid"}} (k = ALLOCATED attempts); aa = {"E_b": aa_check, "E_a": aa_check | {"error"}};
    drift = {"E_b": ..., "E_a": ...}; extra = further checks (allocation completeness, run lock, bindings).
    -> {"pass": bool, "checks": [{name, pass, detail}]} (plan §6 gate 0). Main comparison: exactly 12 allocated per arm
    and >= 8 valid; the ceil(8K/12) scaling only when scaled (smoke / mock)."""
    checks = []
    for a in ARMS:
        d = arms.get(a) or {"k": 0, "valid": 0}
        if not scaled:
            checks.append({"name": f"{a} 分配 = {C.MAIN_ALLOCATED}", "pass": d["k"] == C.MAIN_ALLOCATED,
                           "detail": f"{d['k']} allocated"})
        need = valid_needed(d["k"], scaled) if d["k"] else C.VALID_MIN
        checks.append({"name": f"{a} 有效候选 ≥ {need} / {d['k']}", "pass": bool(d["k"]) and d["valid"] >= need,
                       "detail": f"{d['valid']} / {d['k']} valid"})
    checks += list(extra or [])
    for s in ("E_b", "E_a"):
        x = aa.get(s) or {}
        if "pooled_zero_minus_parent" not in x:
            checks.append({"name": f"A/A ({s})", "pass": False, "detail": x.get("error") or "missing"})
        else:
            c = x["pooled_zero_minus_parent"]
            checks.append({"name": f"A/A ({s}): 区间含 0 且 |点估计| < {C.AA_MAX_ABS_POINTS}", "pass": bool(x["pass"]),
                           "detail": f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"})
    for s in ("E_a", "E_b"):
        x = drift.get(s) or {}
        c = x.get("new_minus_pooled_points")
        checks.append({"name": f"零 adapter 漂移检查 ({s}): 新 − 旧合并 的区间含 0", "pass": bool(x.get("pass")),
                       "detail": (f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]; " if c else "") + x.get("verdict", "missing")})
    return {"pass": all(c["pass"] for c in checks), "checks": checks}


def arm_matrix(sc: R.Scores, rows: list[dict], key: str = "d64") -> np.ndarray:
    return np.stack([sc.vectors(r["name"])[key] for r in rows]) if rows else np.zeros((0, len(sc.ids)))


def paired_bootstrap(mats: dict[str, np.ndarray], pair: dict[str, str], n_boot: int = C.N_BOOT, seed: int = 42,
                     level: float = C.LEVEL) -> dict:
    """mats = {arm: (K_arm, n_items)} per-item differences (fractions); pair = {arm: source arm} for arms resampled
    with their source's candidate indices (same K, row k paired with row k). Returns point estimates and intervals
    (points) of every arm mean and of D1 / D2, plus the raw replicates."""
    rng = np.random.default_rng(seed)
    n = next(iter(mats.values())).shape[1]
    reps = {a: np.empty(n_boot) for a in mats}
    for b in range(n_boot):
        items = rng.integers(0, n, size=n)                  # shared by every arm
        cidx = {}
        for a in mats:
            if a in pair:
                continue
            cidx[a] = rng.integers(0, mats[a].shape[0], size=mats[a].shape[0])
        for a, src in pair.items():
            cidx[a] = cidx[src]
        for a, M in mats.items():
            reps[a][b] = 100.0 * M[cidx[a]][:, items].mean()
    al = (1 - level) / 2

    def ci(est, v):
        return {"mean": float(est), "lo": float(np.quantile(v, al)), "hi": float(np.quantile(v, 1 - al))}
    out = {"arms": {a: ci(100.0 * M.mean(), reps[a]) for a, M in mats.items()}, "reps": reps}
    if {"attr", "random-attr"} <= set(mats):
        out["D1"] = ci(100.0 * (mats["attr"].mean() - mats["random-attr"].mean()), reps["attr"] - reps["random-attr"])
    if {"attr", "raw-native"} <= set(mats):
        out["D2"] = ci(100.0 * (mats["attr"].mean() - mats["raw-native"].mean()), reps["attr"] - reps["raw-native"])
    return out


def aa_check(sc: R.Scores, idx: np.ndarray) -> dict:
    return R.aa_check(sc, idx)


def shingles(code: str, n: int = 5) -> set:
    toks = re.findall(r"\w+|[^\s\w]", code or "")
    return {tuple(toks[k:k + n]) for k in range(max(0, len(toks) - n + 1))}


def jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def _trace_text(row: dict) -> str:
    from rse.note import strip
    from rse.trace import trace_text
    if row.get("program_stripped") is None and Path(row.get("program_file") or "").exists():
        row = dict(row, program_stripped=strip(Path(row["program_file"]).read_text()))
    return trace_text(row)


def similarity(row: dict, hist: list[dict]) -> dict:
    """Best match of a candidate's construction trace among the history candidates' traces (plan §3.2)."""
    sh = shingles(_trace_text(row))
    best = {"program": 0.0, "layers": 0.0, "modules": 0.0, "edit_type_same": False}
    for h in hist:
        e1, e2 = row.get("edit") or {}, h.get("edit") or {}
        s = {"program": jacc(sh, shingles(_trace_text(h))),
             "layers": jacc(set(e1.get("layers") or []), set(e2.get("layers") or [])),
             "modules": jacc(set(e1.get("leaves") or []), set(e2.get("leaves") or [])),
             "edit_type_same": bool(e1 and e2 and e1.get("type") == e2.get("type"))}
        if s["program"] > best["program"]:
            best = s
    return best


def _summ(x) -> dict:
    x = [v for v in x if v is not None]
    if not x:
        return {"n": 0}
    a = np.array(x, dtype=float)
    return {"n": len(x), "mean": round(float(a.mean()), 3), "q25": round(float(np.quantile(a, .25)), 3),
            "median": round(float(np.median(a)), 3), "q75": round(float(np.quantile(a, .75)), 3)}


def avg_ranks(x) -> np.ndarray:
    """Ranks with ties given their average rank (1-based)."""
    a = np.asarray(x, dtype=float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    k = 0
    while k < len(a):
        j = k
        while j + 1 < len(a) and a[order[j + 1]] == a[order[k]]:
            j += 1
        r[order[k:j + 1]] = (k + j) / 2.0 + 1.0
        k = j + 1
    return r


def spearman(x, y):
    """Spearman's rho with average ranks for ties; 'not computable' for < 3 pairs or a constant side."""
    if len(x) < 3 or len(x) != len(y):
        return "not computable"
    if len(set(map(float, x))) < 2 or len(set(map(float, y))) < 2:
        return "not computable"
    return float(np.corrcoef(avg_ranks(x), avg_ranks(y))[0, 1])


def allocation_checks(cj: dict, by: dict, scaled: bool) -> list[dict]:
    """Every allocated editor has a row (collect enforced a terminal state), every allocated attr has exactly its
    random partner, the arms hold exactly the allocated names."""
    al = cj.get("allocation") or {}
    out = []
    names = {r["name"] for r in cj["rows"]}
    miss = [n for n in al.get("editors") or [] if n not in names]
    out.append({"name": "分配记录完整（每个分配的尝试都有终态）", "pass": bool(al.get("editors")) and not miss,
                "detail": f"{len(al.get('editors') or [])} allocated, missing {miss[:5]}"})
    pairs = al.get("pairs") or {}
    got = {r["paired_with"]: r["name"] for r in by.get("random-attr", [])}
    src = {r["name"] for r in by.get("attr", [])}
    ok = got == pairs and set(pairs) == src and len(set(got.values())) == len(got)
    out.append({"name": "attr ↔ random-attr 一一配对", "pass": bool(ok),
                "detail": f"{len(got)} pairs, allocation {len(pairs)}"})
    return out


def binding_checks(cj: dict, lock: dict | None, ea_dir: Path, notes_dir: Path | None, mock: bool) -> list[dict]:
    """The main launch was bound to this run's lock, guard calibration, E_a reference and published experience."""
    out = []
    bs = [l.get("binding") or {} for l in ((cj.get("allocation") or {}).get("launches") or {}).values()]
    if lock is None:
        return [{"name": "run lock", "pass": False, "detail": "no run_lock.json above the score dir"}]
    try:
        man = json.loads((Path(ea_dir) / "reference" / "reference_manifest.json").read_text())
    except OSError:
        man = {}
    exp_sha = None
    if notes_dir is not None:
        from rse import publish as PB
        try:
            exp_sha = PB.verify(Path(notes_dir))
        except SystemExit as e:
            out.append({"name": "经验发布记录与 E_b 盲审", "pass": False, "detail": str(e)[:300]})
    want = {"run_lock": lock.get("core_sha"), "guard_calibration": lock.get("guard_calibration"),
            "reference": man.get("sha256"), "experience": exp_sha}
    for k, v in want.items():
        got = sorted({b.get(k) for b in bs})
        out.append({"name": f"主会话绑定 {k}", "pass": bool(bs) and v is not None and got == [v],
                    "detail": f"launch {got} vs run {v}"})
    return out


def chain_checks(root: Path | None, ea_dir: Path, eb_dir: Path, notes_dir: Path | None, cj: dict) -> list[dict]:
    """Audit round 2 B6 at gate 0: the whole chain against the current files (run lock -> calibration -> E_a
    completion -> E_a gate -> reference -> publication -> arm inputs), the main launch's binding names exactly that
    chain, and the E_a score dir belongs to the same run and calibration as E_b."""
    from rse import chain as CH
    if root is None or notes_dir is None:
        return [{"name": "整轮链条（run lock → 校准 → E_a 完成记录 → 关卡 → 参照 → 发布 → 输入）", "pass": False,
                 "detail": "no run lock / no publication dir given"}]
    bs = [l.get("binding") or {} for l in ((cj.get("allocation") or {}).get("launches") or {}).values()]
    out = []
    for k, b in enumerate(bs or [None]):
        r = CH.verify(root, ea_dir, "E_a", notes_dir, binding=b, eb_dir=eb_dir)
        out.append({"name": "整轮链条（run lock → 校准 → E_a 完成记录 → 关卡 → 参照 → 发布 → 输入；E_a 与 E_b 同一 run / 校准）",
                    "pass": bool(r["ok"]) and b is not None, "detail": "; ".join(r["problems"][:3]) or "ok"})
    return out


def replica_balance(sc: R.Scores, by: dict) -> dict:
    """Allocated vs actually scored (usable, complete records) candidates per arm per replica (audit round 2 B8)."""
    rep = (sc.cj.get("replica_assignment") or {}).get("replicas") or {}
    n = int((sc.cj.get("replica_assignment") or {}).get("n_replicas") or 0)
    out = {}
    for a, rs in by.items():
        out[a] = {str(k): {"allocated": sum(1 for r in rs if rep.get(r["name"]) == k),
                           "scored": sum(1 for r in rs if rep.get(r["name"]) == k and r.get("usable"))}
                  for k in range(n)}
    out["gpus"] = (sc.cj.get("replica_assignment") or {}).get("gpus")
    out["replica_order"] = (sc.cj.get("replica_assignment") or {}).get("replica_order")
    return out


def d2_shared_replicas(sc: R.Scores, by: dict, n_boot: int) -> dict:
    """Sensitivity readout (descriptive, never a decision): D2 = attr - raw-native restricted to the replicas where BOTH
    arms have at least one scored candidate (by allocated attempt within those replicas; zero edits included)."""
    rep = (sc.cj.get("replica_assignment") or {}).get("replicas") or {}
    sc_r = {a: {rep.get(r["name"]) for r in by[a] if r.get("usable")} for a in ("attr", "raw-native")}
    shared = sorted(k for k in sc_r["attr"] & sc_r["raw-native"] if k is not None)
    sub = {a: [r for r in by[a] if rep.get(r["name"]) in shared] for a in ("attr", "raw-native")}
    if not shared or not all(sub.values()):
        return {"replicas": shared, "D2": "not computable (no replica where both arms have a scored candidate)"}
    b = paired_bootstrap({a: arm_matrix(sc, sub[a]) for a in sub}, {}, n_boot, seed=44)
    return {"replicas": shared, "k": {a: len(v) for a, v in sub.items()}, "D2": b["D2"],
            "note": "sensitivity only (plan §6 decisions use the full allocation)"}


def arm_readouts(sc: R.Scores, rs: list[dict], boot_arm: dict, bf_arm: dict | str) -> dict:
    vec = [sc.vectors(r["name"]) for r in rs]
    valid = [r for r in rs if r.get("usable")]
    return {
        "k": len(rs), "valid": len(valid), "valid_rate": len(valid) / len(rs) if rs else None,
        "delta_acc64": boot_arm,
        "valid_only_delta_acc64": _summ([100 * v["d64"].mean() for r, v in zip(rs, vec) if r.get("usable")]),
        "delta_acc32": _summ([100 * v["d32"].mean() for v in vec]),
        "delta_acc16": _summ([100 * v["d16"].mean() for v in vec]),
        "trunc_change": _summ([R.trunc_change(v["trunc_c"], v["trunc_z"]) for v in vec]),
        "cap_sensitivity_s": _summ([R.cap_sensitivity(v["d16"], v["d64"]) for v in vec]),
        "trunc_cand": _summ([100 * v["trunc_c"].mean() for v in vec]),
        "trunc_ref": _summ([100 * v["trunc_z"].mean() for v in vec]),
        "conservative_gain_secondary": _summ([R.conservative(v["d64"], v["trunc_c"], v["trunc_z"]) for v in vec]),
        "bf_delta_64k": bf_arm,
        "allocated": [r["name"] for r in rs],
        "status": {s: sum(1 for r in rs if r["status"] == s) for s in sorted({r["status"] for r in rs})}}


def analyze(eb_dir: Path, ea_dir: Path, hist_score_dir: Path, notes_dir: Path | None, out: Path,
            n_boot: int = C.N_BOOT, smoke: bool = False) -> dict:
    from rse import runlock as RL
    R.verify_score_dir(eb_dir, None if smoke else "E_b")      # complete scoring only (decision 2)
    sc = R.Scores(eb_dir)
    rows = sc.cj["rows"]
    scaled = bool(smoke or sc.cj.get("mock"))
    by = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    src = {r["paired_with"]: r for r in by["random-attr"]}
    if sorted(src) != sorted(r["name"] for r in by["attr"]):
        raise SystemExit("rse.analyze: random-attr rows are not paired 1:1 with the attr rows")
    by["random-attr"] = [src[r["name"]] for r in by["attr"]]      # random-attr in the order of its source attr
    mats = {a: arm_matrix(sc, by[a]) for a in ARMS}
    boot = paired_bootstrap(mats, {"random-attr": "attr"}, n_boot)
    bf_vecs = {a: [sc.vectors(r["name"])["dbf"] for r in by[a]] for a in ARMS}
    bf_ok = all(v is not None for vs in bf_vecs.values() for v in vs)
    if bf_ok:
        bb = paired_bootstrap({a: np.stack(v) for a, v in bf_vecs.items()}, {"random-attr": "attr"}, n_boot, seed=43)
    else:                                   # missing BF is UNAVAILABLE, never a zero gain
        bb = {"arms": {a: "unavailable (a triggered forced answer was not materialised)" for a in ARMS}}
    res = {"n_items": len(sc.ids), "n_boot": int(n_boot), "arms": {}, "scaled_validity": scaled,
           "reference": {"eb": sc.ref_manifest.get("sha256"), "source_eb": sc.ref_manifest.get("source"),
                         "pooled_zero_adapters": sc.ref_names}}
    for a in ARMS:
        res["arms"][a] = arm_readouts(sc, by[a], boot["arms"][a], bb["arms"][a])
    idx = R.item_index(len(sc.ids), n_boot)
    aa = {"E_b": R.aa_check(sc, idx)}
    drift = {"E_b": R.drift_check(sc, n_boot)}
    try:
        R.verify_score_dir(ea_dir, None if smoke else "E_a")
        sa = R.Scores(ea_dir)
        aa["E_a"] = R.aa_check(sa, R.item_index(len(sa.ids), n_boot))
        drift["E_a"] = R.drift_check(sa, n_boot)
    except SystemExit as e:
        aa["E_a"] = {"error": str(e)}
        drift["E_a"] = {"pass": False, "verdict": f"E_a score dir unreadable or incomplete: {e}"}
    res["aa"], res["drift"] = aa, drift
    root = RL.find_out(eb_dir)
    lock = None
    extra = allocation_checks(sc.cj, by, scaled)
    try:
        if root is None:
            raise SystemExit("no run_lock.json above the E_b score dir")
        meta = json.loads((Path(eb_dir) / "score_meta.json").read_text())
        lock = RL.verify(root, model=C.MODEL, mock=bool(sc.cj.get("mock")), guard_calibration=meta.get("guard_calibration"))
        extra.append({"name": "run lock（模型 / 模式 / guard 校准）", "pass": True, "detail": lock["core_sha"]})
    except SystemExit as e:
        extra.append({"name": "run lock（模型 / 模式 / guard 校准）", "pass": False, "detail": str(e)[:300]})
    if not smoke:
        extra += binding_checks(sc.cj, lock, Path(ea_dir), notes_dir, bool(sc.cj.get("mock")))
        extra += chain_checks(root, Path(ea_dir), Path(eb_dir), notes_dir, sc.cj)
    gate = validity_gate(res["arms"], aa, drift, scaled, extra)
    res["gate0"] = gate
    res["replica_balance"] = replica_balance(sc, by)
    contrasts = {"D1": boot["D1"], "D2": boot["D2"], "bf_D1": bb.get("D1", "unavailable"),
                 "bf_D2": bb.get("D2", "unavailable")}
    contrasts["D2_sensitivity_shared_replicas"] = d2_shared_replicas(sc, by, n_boot)
    if gate["pass"]:
        res["D2_sensitivity_shared_replicas"] = contrasts["D2_sensitivity_shared_replicas"]
    if smoke:                               # a smoke readout never carries a method decision
        res.update(branch=None, rule=None, verdict="smoke readout: no method decision",
                   descriptive_only_smoke=contrasts)
        out = Path(out) / "smoke_readout"
        out.mkdir(parents=True, exist_ok=True)
        (out / "smoke_analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
        (out / "smoke_report.md").write_text("# iter-1 smoke readout (P; reduced allocation)\n\n**No method decision: "
                                             "D1 / D2 and the branches are never read from a smoke readout.**\n\n"
                                             "```json\n" + json.dumps({"gate0": gate, "arms": {a: {k: v for k, v in
                                             d.items() if k in ('k', 'valid', 'status')} for a, d in res["arms"].items()}},
                                             indent=1, ensure_ascii=False, default=float) + "\n```\n")
        return res
    if gate["pass"]:
        branch = decide(boot["D1"], boot["D2"])
        res.update(contrasts, branch=branch, rule=RULES[branch],
                   bf_separate={"D1": bb.get("D1", "unavailable"), "D2": bb.get("D2", "unavailable")})
    else:
        res.update(branch=None, rule=None, verdict="engineering problem (gate 0 failed): no method conclusion",
                   descriptive_only_gate_failed=contrasts)
    # ---- mechanism diagnostics (plan §5 + iter-0's)
    hcj = json.loads((Path(hist_score_dir) / "candidates.json").read_text())
    hist = [r for r in hcj["rows"] if r["kind"] == "editor"]
    groups = {"history": hist, "raw-native": by["raw-native"], "attr": by["attr"], "random-attr": by["random-attr"]}
    diag = {}
    for g, rs in groups.items():
        d = {"n": len(rs)}
        if g in ARMS:
            vec = [sc.vectors(r["name"]) for r in rs]
            gains = [100 * v["d64"].mean() for v in vec]
            tch = [R.trunc_change(v["trunc_c"], v["trunc_z"]) for v in vec]
            d["trunc_change_vs_gain"] = {"spearman": spearman(tch, gains),
                                         "pairs": [[r["name"], round(t, 2), round(x, 2)] for r, t, x in zip(rs, tch, gains)]}
            d["cap_sensitivity_s"] = _summ([R.cap_sensitivity(v["d16"], v["d64"]) for v in vec])
            mags = [(r.get("edit") or {}) for r in rs]
            usable = [k for k, r in enumerate(rs) if r.get("usable")]
            d["edit_magnitude"] = {
                "rel_norm_total": _summ([m.get("rel_total") for m in mags]),
                "max_rank": _summ([m.get("max_rank") for m in mags]),
                "n_modules": _summ([m.get("n_modules") for m in mags]),
                "spearman_gain_vs_rel_norm_total_usable": spearman([mags[k].get("rel_total") or 0 for k in usable],
                                                                    [gains[k] for k in usable]),
                "spearman_gain_vs_n_modules_usable": spearman([mags[k].get("n_modules") or 0 for k in usable],
                                                              [gains[k] for k in usable]),
                "spearman_gain_vs_max_rank_usable": spearman([mags[k].get("max_rank") or 0 for k in usable],
                                                             [gains[k] for k in usable])}
        if g == "random-attr":
            diag[g] = d
            continue
        pr = [r.get("process") or {} for r in rs]
        ex = []
        for r in rs:
            if r.get("note") and g != "history":
                from rse.note import parse_expectation
                e = parse_expectation(r["note"])
                act = 100 * sc.vectors(r["name"])["d64"].mean()
                if e["gain_points"] is not None:
                    ex.append((e["gain_points"], act))
        types, lsets = {}, {}
        for r in rs:
            e = r.get("edit") or {}
            t = e.get("type") or r["status"]
            types[t] = types.get(t, 0) + 1
            from rse.cards import layer_set_text
            ls = layer_set_text(e.get("layers") or [])
            lsets[ls] = lsets.get(ls, 0) + 1
        trs = [r.get("trace") or {} for r in rs]
        need = [t for t in trs if t.get("needs_trace")]
        d.update({"diag_first_share": _summ([float(p.get("diag_first", False)) for p in pr]),
                  "diag_calls": _summ([p.get("diag_calls") for p in pr]),
                  "self_check_share": _summ([float(p.get("self_check", False)) for p in pr]),
                  "note_consistent_share": _summ([float((r.get("consistency") or {}).get("consistent", False))
                                                  for r in rs]),
                  "note_inconsistent_with_trace_share": _summ([float(not (r.get("consistency") or {}).get("consistent", False))
                                                               for r in rs if r.get("note")]),
                  "n_items_directions": _summ([(r.get("edit") or {}).get("n_items_directions") for r in rs]),
                  "load_edit_programs": len(need),
                  "trace_three_way_pass_share": _summ([float((t.get("check") or {}).get("pass", False)) for t in need]),
                  "trace_flags": {str(k): sum(1 for t in need if (t.get("check") or {}).get("flag") == k)
                                  for k in sorted({str((t.get("check") or {}).get("flag")) for t in need})},
                  "edit_types": types, "layer_sets": lsets})
        if ex:
            d["expectation"] = {"sign_accuracy": float(np.mean([(a > 0) == (b > 0) for a, b in ex])),
                                "mean_abs_error_points": float(np.mean([abs(a - b) for a, b in ex])), "n": len(ex)}
        if g != "history":
            sims = [similarity(r, hist) for r in rs]
            gains = [100 * sc.vectors(r["name"])["d64"].mean() for r in rs]
            d["repeat_rate_trace_sim_ge_0.8"] = float(np.mean([s["program"] >= 0.8 for s in sims])) if sims else None
            d["similarity_on_trace"] = {"program": _summ([s["program"] for s in sims]),
                                        "layers": _summ([s["layers"] for s in sims]),
                                        "modules": _summ([s["modules"] for s in sims]),
                                        "same_edit_type_share": _summ([float(s["edit_type_same"]) for s in sims])}
            d["gain_vs_trace_similarity_spearman"] = spearman([s["program"] for s in sims], gains)
        diag[g] = d
    res["diagnostics"] = diag
    if notes_dir and (Path(notes_dir) / "notes_meta.json").exists():
        res["notes_validator"] = json.loads((Path(notes_dir) / "notes_meta.json").read_text())
    res["editor_prompt_tokens"] = {a: _summ([(r.get("cost") or {}).get("editor_prompt_tokens") for r in by[a]])
                                   for a in ("raw-native", "attr")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    (out / "report.md").write_text(report(res, sc.cj["mock"]))
    return res


def _ci(c):
    return f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"


def report(res: dict, mock: bool) -> str:
    L = ["# iter-1 决策报告（主比较，E_b）", ""]
    if mock:
        L += ["> **MOCK RUN**：所有数字来自 mock 生成器（合成数据），只用于检验流水线，不是实验结果。", ""]
    g = res["gate0"]
    L += ["## 第 0 关：有效性（plan §6，跑前锁定）", "| 检查 | 结果 | 数值 |", "|---|---|---|"]
    for c in g["checks"]:
        L.append(f"| {c['name']} | {'通过' if c['pass'] else '**未通过**'} | {c['detail']} |")
    L.append("")
    if not g["pass"]:
        L += [f"**{GATE_FAIL}**", ""]
    L += [f"E_b 题数 {res['n_items']}，每题 2 个样本，64k 自然轨迹，strict；Δacc 相对零 adapter 合并参照（逐题取均值），按分配尝试计"
          f"（失败 = 零编辑）。区间：bootstrap {res['n_boot']} 次（臂内重抽候选、E_b 内重抽题目，各臂共用重抽题号，random-attr 与源 attr 候选成对）。",
          "", "## 各臂读数（描述）",
          "| 臂 | K | 有效 | Δacc@64k（点）[95%] | 截断率变化均值（候选−参照） | Δacc@32k 均值 | Δacc@16k 均值 | s 均值 | 仅有效候选中位数 | 保守真实增益均值（附带） | BF-64k 增益（附带） |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, d in res["arms"].items():
        L.append(f"| {a} | {d['k']} | {d['valid']} | {_ci(d['delta_acc64'])} | {d['trunc_change'].get('mean')} | "
                 f"{d['delta_acc32'].get('mean')} | {d['delta_acc16'].get('mean')} | {d['cap_sensitivity_s'].get('mean')} | "
                 f"{d['valid_only_delta_acc64'].get('median')} | {d['conservative_gain_secondary'].get('mean')} | "
                 f"{_ci(d['bf_delta_64k']) if isinstance(d['bf_delta_64k'], dict) else '不可用'} |")
    L.append("")
    if g["pass"]:
        L += ["## 第 1 关：预登记对比", f"- D1 = attr − random-attr: {_ci(res['D1'])}",
              f"- D2 = attr − raw-native: {_ci(res['D2'])}", "",
              "## 判定规则（plan §6，跑前锁定，原文）", "| 结果 | 判定 | 下一步 |", "|---|---|---|"]
        for k, (c, v, n) in enumerate(RULES):
            mark = " **← 触发**" if k == res["branch"] else ""
            L.append(f"| {c}{mark} | {v} | {n} |")
        c, v, n = res["rule"]
        L += ["", f"**触发的分支：{c} → {v}。下一步：{n}。** iter-1 本身不判 Stage A 通过；结论写成“给定这一池记录的条件效应”。",
              "说明：A/A 的新标准（区间含 0 且 |点估计| < 1.5）是看过 iter-0 数据之后定的；按新标准 iter-0 的两组 A/A 都通过。", ""]
    else:
        L += ["## 第 1 关：未进行", "第 0 关未通过，不读 D1 / D2，不触发任何判定分支。", ""]
    if res.get("replica_balance"):
        L += ["## 臂 × GPU 副本：分配数 / 实际评分数（审计第 2 轮 B8）", "```json",
              json.dumps(res["replica_balance"], ensure_ascii=False), "```",
              (f"D2 敏感性（只看两臂都有已评分候选的副本，描述性，不参与判定）："
               f"{json.dumps(res.get('D2_sensitivity_shared_replicas'), ensure_ascii=False, default=float)}"
               if g["pass"] else "D2 敏感性：第 0 关未通过，不报告。"), ""]
    L += ["## A/A 与漂移检查"]
    for s in ("E_b", "E_a"):
        x = res["aa"].get(s) or {}
        if "pooled_zero_minus_parent" in x:
            L.append(f"- A/A {s}: 合并零 adapter − 基座 {_ci(x['pooled_zero_minus_parent'])}；通过 {x['pass']}")
        else:
            L.append(f"- A/A {s}: 不可用（{x.get('error')}）")
    for s in ("E_a", "E_b"):
        x = res["drift"].get(s) or {}
        c = x.get("new_minus_pooled_points")
        L.append(f"- 漂移 {s}: 新零 adapter − 旧合并 {_ci(c) if c else 'n/a'}；{x.get('verdict')}")
    L += ["", "## 机制诊断（plan §5 与 iter-0 的五项，同一批数据）", "```json",
          json.dumps(res["diagnostics"], indent=1, ensure_ascii=False), "```"]
    if res.get("notes_validator"):
        L += ["", f"笔记检查：尝试 {res['notes_validator']['attempts']} 次，违规率 {res['notes_validator']['violation_rate_per_attempt']}"]
    L += ["", f"raw-native / attr 编辑者提示 token 数（实际送入）: {json.dumps(res['editor_prompt_tokens'], ensure_ascii=False)}"]
    return "\n".join(L) + "\n"
