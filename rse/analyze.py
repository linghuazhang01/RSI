"""Main-comparison analysis and the decision report (plan §1.3, §1.5, §2.3, §3, §4).

Readouts per arm (raw-native, attr, random-attr), by allocated attempt (a failed / over-cap / degenerate candidate
is the zero edit; a random-attr partner of such an attr candidate is the zero edit too), with the valid rate and the
valid-only distribution beside it. Main readout: Δacc@64k vs the zero adapter of the candidate's own replica, on E_b.
Bootstrap (2,000): candidates resampled within arm, items resampled within E_b, all arms share the same resampled
item ids in a replicate, random-attr resampled paired with its source attr candidate (the same candidate indices).
D1 = attr - random-attr, D2 = attr - raw-native: point estimate and 95% percentile interval (uncorrected), smallest
meaningful effect 1.0 point; the decision rules of plan §4 are applied verbatim. BF-64k reported separately.
A/A: parent base (x8) vs the zero adapters (per replica and pooled), on E_b and E_a, equivalence bound ±0.5 points.
Mechanism diagnostics (plan §3): cap sensitivity s by arm; construction notes / process ('diagnose first' share,
diagnostic tool calls) by arm and history pool; edit type and layer distributions and repeat rate vs the history
programs; expectation accuracy and note consistency by arm; note-validator violation rate.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from rse import config as C
from rse import readouts as R

ARMS = ("raw-native", "attr", "random-attr")

RULES = [
    ("D1、D2 点估计都 > 0", "方向成立", "触发扩展（§5），在合并数据上做 Stage A 正式判定"),
    ("D1 点估计 ≤ 0 且上界 < 1.0", "编辑者方向不比随机好，排除了有意义的效应",
     "停止；iter-1 诊断编辑者（诊断输入、编辑空间、示例偏置）"),
    ("D2 点估计 ≤ 0 且上界 < 1.0（D1 > 0）", "归因笔记不比原始历史好", "停止扩展；iter-1 查笔记质量与读取情况"),
    ("其他（点估计 ≤ 0 但上界 ≥ 1.0）", "未分辨", "只补候选与历史池（不加新臂），按 §5 的规模，然后重新判定"),
]


def decide(d1: dict, d2: dict, mde: float = C.MIN_EFFECT_POINTS) -> int:
    """Index into RULES (plan §4, locked before the run)."""
    if d1["mean"] > 0 and d2["mean"] > 0:
        return 0
    if d1["mean"] <= 0 and d1["hi"] < mde:
        return 1
    if d2["mean"] <= 0 and d2["hi"] < mde and d1["mean"] > 0:
        return 2
    return 3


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


def aa_check(sc: R.Scores, n_rep: int, idx: np.ndarray) -> dict:
    par = sc.recs("parent")
    pw = R.item_acc(par, sc.ids, sc.wide)
    per, pooled = {}, []
    for k in range(n_rep):
        name = f"zero_r{k}"
        if not (sc.dir / "gen" / name / "records.jsonl").exists():
            continue
        zw = R.item_acc(sc.recs(name), sc.ids, sc.wide)
        per[name] = R.boot(lambda a, b: 100 * (a.mean() - b.mean()), [zw, pw], idx)
        pooled.append(zw)
    z = np.mean(pooled, axis=0)
    pc = R.boot(lambda a, b: 100 * (a.mean() - b.mean()), [z, pw], idx)
    eq = -C.AA_EQUIV_POINTS < pc["lo"] and pc["hi"] < C.AA_EQUIV_POINTS
    return {"per_replica_zero_minus_parent": per, "pooled_zero_minus_parent": pc, "equivalent_within_0.5": bool(eq),
            "parent_acc_points": round(100 * float(pw.mean()), 2)}


def shingles(code: str, n: int = 5) -> set:
    toks = re.findall(r"\w+|[^\s\w]", code or "")
    return {tuple(toks[k:k + n]) for k in range(max(0, len(toks) - n + 1))}


def jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def similarity(row: dict, hist: list[dict]) -> dict:
    from rse.note import strip
    code = strip(Path(row["program_file"]).read_text()) if Path(row.get("program_file") or "").exists() else ""
    sh = shingles(code)
    best = {"program": 0.0, "layers": 0.0, "modules": 0.0, "edit_type_same": False}
    for h in hist:
        hc = strip(Path(h["program_file"]).read_text()) if Path(h.get("program_file") or "").exists() else ""
        e1, e2 = row.get("edit") or {}, h.get("edit") or {}
        s = {"program": jacc(sh, shingles(hc)), "layers": jacc(set(e1.get("layers") or []), set(e2.get("layers") or [])),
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


def spearman(x, y) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def analyze(eb_dir: Path, ea_dir: Path, hist_score_dir: Path, notes_dir: Path | None, out: Path,
            n_boot: int = C.N_BOOT) -> dict:
    sc = R.Scores(eb_dir)
    rows = sc.cj["rows"]
    by = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    # random-attr in the same order as its source attr candidates
    src = {r["paired_with"]: r for r in by["random-attr"]}
    by["random-attr"] = [src[r["name"]] for r in by["attr"]]
    mats = {a: arm_matrix(sc, by[a]) for a in ARMS}
    boot = paired_bootstrap(mats, {"random-attr": "attr"}, n_boot)
    branch = decide(boot["D1"], boot["D2"])
    idx = R.item_index(len(sc.ids), n_boot)
    res = {"n_items": len(sc.ids), "n_boot": int(n_boot), "arms": {}, "D1": boot["D1"], "D2": boot["D2"], "branch": branch,
           "rule": RULES[branch]}
    for a in ARMS:
        rs = by[a]
        vec = [sc.vectors(r["name"]) for r in rs]
        valid = [r for r in rs if r.get("usable")]
        res["arms"][a] = {
            "k": len(rs), "valid": len(valid), "valid_rate": len(valid) / len(rs) if rs else None,
            "delta_acc64": boot["arms"][a],
            "valid_only_delta_acc64": _summ([100 * v["d64"].mean() for r, v in zip(rs, vec) if r.get("usable")]),
            "conservative_gain": _summ([R.conservative(v["d64"], v["trunc_c"], v["trunc_z"]) for v in vec]),
            "cap_sensitivity_s": _summ([R.cap_sensitivity(v["d16"], v["d64"]) for v in vec]),
            "trunc_cand": _summ([100 * v["trunc_c"].mean() for v in vec]),
            "trunc_ref": _summ([100 * v["trunc_z"].mean() for v in vec]),
            "bf_delta_64k": _summ([100 * v["dbf"].mean() for v in vec if v["dbf"] is not None]),
            "status": {s: sum(1 for r in rs if r["status"] == s) for s in sorted({r["status"] for r in rs})}}
    bfm = {a: np.stack([sc.vectors(r["name"])["dbf"] if sc.vectors(r["name"])["dbf"] is not None else
                        np.zeros(len(sc.ids)) for r in by[a]]) for a in ARMS}
    bb = paired_bootstrap(bfm, {"random-attr": "attr"}, n_boot, seed=43)
    res["bf_separate"] = {"arms": bb["arms"], "D1": bb.get("D1"), "D2": bb.get("D2")}
    res["aa_eb"] = aa_check(sc, C.N_REPLICAS, idx)
    try:
        sa = R.Scores(ea_dir)
        res["aa_ea"] = aa_check(sa, C.N_REPLICAS, R.item_index(len(sa.ids), n_boot))
    except SystemExit as e:
        res["aa_ea"] = {"error": str(e)}
    # ---- mechanism diagnostics (plan §3)
    hcj = json.loads((Path(hist_score_dir) / "candidates.json").read_text())
    hist = [r for r in hcj["rows"] if r["kind"] == "editor"]
    groups = {"history": hist, "raw-native": by["raw-native"], "attr": by["attr"]}
    diag = {}
    for g, rs in groups.items():
        pr = [r.get("process") or {} for r in rs]
        ex = []
        for r in rs:
            if r.get("note") and r.get("usable") is not None and g != "history":
                from rse.note import parse_expectation
                e = parse_expectation(r["note"])
                act = 100 * sc.vectors(r["name"])["d64"].mean()
                if e["gain_points"] is not None:
                    ex.append((e["gain_points"], act))
        types, bands = {}, {}
        from rse.cards import layer_band, num_layers
        nl = num_layers(sc.cj.get("model_path"), sc.cj["mock"], rows + hist)
        for r in rs:
            e = r.get("edit") or {}
            t = e.get("type") or r["status"]
            types[t] = types.get(t, 0) + 1
            b = layer_band(e.get("layers") or [], nl)
            bands[b] = bands.get(b, 0) + 1
        d = {"n": len(rs), "diag_first_share": _summ([float(p.get("diag_first", False)) for p in pr]),
             "diag_calls": _summ([p.get("diag_calls") for p in pr]),
             "self_check_share": _summ([float(p.get("self_check", False)) for p in pr]),
             "note_consistent_share": _summ([float((r.get("consistency") or {}).get("consistent", False)) for r in rs]),
             "edit_types": types, "layer_bands": bands}
        if ex:
            d["expectation"] = {"sign_accuracy": float(np.mean([(a > 0) == (b > 0) for a, b in ex])),
                                "mean_abs_error_points": float(np.mean([abs(a - b) for a, b in ex])), "n": len(ex)}
        if g != "history":
            sims = [similarity(r, hist) for r in rs]
            gains = [100 * sc.vectors(r["name"])["d64"].mean() for r in rs]
            d["repeat_rate_program_sim_ge_0.8"] = float(np.mean([s["program"] >= 0.8 for s in sims])) if sims else None
            d["similarity"] = {"program": _summ([s["program"] for s in sims]), "layers": _summ([s["layers"] for s in sims]),
                               "modules": _summ([s["modules"] for s in sims]),
                               "same_edit_type_share": _summ([float(s["edit_type_same"]) for s in sims])}
            d["gain_vs_program_similarity_spearman"] = spearman([s["program"] for s in sims], gains)
        diag[g] = d
    res["diagnostics"] = diag
    if notes_dir and (Path(notes_dir) / "notes_meta.json").exists():
        res["notes_validator"] = json.loads((Path(notes_dir) / "notes_meta.json").read_text())
    tok = {}
    for a in ("raw-native", "attr"):
        tok[a] = _summ([(r.get("cost") or {}).get("editor_prompt_tokens") for r in by[a]])
    res["editor_prompt_tokens"] = tok
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    (out / "report.md").write_text(report(res, sc.cj["mock"]))
    return res


def _ci(c):
    return f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"


def report(res: dict, mock: bool) -> str:
    L = ["# iter-0 决策报告（主比较，E_b）", ""]
    if mock:
        L += ["> **MOCK RUN**：所有数字来自 mock 生成器（合成数据），只用于检验流水线，不是实验结果。", ""]
    L += [f"E_b 题数 {res['n_items']}，每题 2 个样本，64k 自然轨迹，strict；Δacc 相对同副本零 adapter，按分配尝试计（失败 = 零编辑）。"
          f"区间：bootstrap {res['n_boot']} 次（臂内重抽候选、E_b 内重抽题目，各臂共用重抽题号，random-attr 与源 attr 候选成对）。", "",
          "## 各臂", "| 臂 | K | 有效 | Δacc@64k（点）[95%] | 仅有效候选中位数 | 保守真实增益均值 | s 均值 | 截断率候选/参照 | BF-64k 增益（单列） |",
          "|---|---|---|---|---|---|---|---|---|"]
    for a, d in res["arms"].items():
        L.append(f"| {a} | {d['k']} | {d['valid']} | {_ci(d['delta_acc64'])} | {d['valid_only_delta_acc64'].get('median')} | "
                 f"{d['conservative_gain'].get('mean')} | {d['cap_sensitivity_s'].get('mean')} | "
                 f"{d['trunc_cand'].get('mean')} / {d['trunc_ref'].get('mean')} | {_ci(res['bf_separate']['arms'][a])} |")
    L += ["", "## 预登记对比", f"- D1 = attr − random-attr: {_ci(res['D1'])}",
          f"- D2 = attr − raw-native: {_ci(res['D2'])}", "",
          "## 决策规则（plan §4，跑前锁定，原文）", "| 结果 | 判定 | 下一步 |", "|---|---|---|"]
    for k, (c, v, n) in enumerate(RULES):
        mark = " **← 触发**" if k == res["branch"] else ""
        L.append(f"| {c}{mark} | {v} | {n} |")
    c, v, n = res["rule"]
    L += ["", f"**触发的分支：{c} → {v}。下一步：{n}。** iter-0 本身不判 Stage A 通过；结论写成“给定这一池记录的条件效应”。", "",
          "## A/A（父代基座 ×8 vs 零 adapter，等效界 ±0.5 点）",
          f"- E_b: 合并零 adapter − 基座 {_ci(res['aa_eb']['pooled_zero_minus_parent'])}；等效 {res['aa_eb']['equivalent_within_0.5']}"]
    if "pooled_zero_minus_parent" in res.get("aa_ea", {}):
        L.append(f"- E_a: 合并零 adapter − 基座 {_ci(res['aa_ea']['pooled_zero_minus_parent'])}；等效 {res['aa_ea']['equivalent_within_0.5']}")
    L += ["", "## 机制诊断（plan §3，同一批数据）", "```json", json.dumps(res["diagnostics"], indent=1, ensure_ascii=False), "```"]
    if res.get("notes_validator"):
        L += ["", f"笔记检查：尝试 {res['notes_validator']['attempts']} 次，违规率 {res['notes_validator']['violation_rate_per_attempt']}"]
    L += ["", f"raw-native / attr 编辑者提示 token 数（实际送入）: {json.dumps(res['editor_prompt_tokens'], ensure_ascii=False)}"]
    return "\n".join(L) + "\n"
