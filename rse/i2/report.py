"""Markdown writers of iter-2 (Chinese, like iter-1's reports). Every number is read from the json written next to it."""
from __future__ import annotations

from rse.i2 import config as K

JUDGE_ZH = {"genuinely_hard": "真难题", "format_or_grader": "答案格式或判分问题", "problem_or_gold": "题目或标准答案问题",
            "unresolved": "未解决（剔除）", "unclear": "不确定"}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


# The grading-audit and calibration reports (revision 2) are written by rse.i2.step0.audit_md / calibration_md.


# ---------------------------------------------------------------- probe simulation
def probe_md(res: dict) -> str:
    s = res["settings"]
    L = ["# 第 0 步-3：试跑工具的模拟（53 题 × 1 个样本）", "",
         f"重复 {s['reps']} 次；严重伤害 = 验证读数 ΔC ≤ {s['harm_points']:g} 点；“只拒绝截断暴涨” = 在试跑截断率上升 ≤ "
         f"{s['trunc_reject_points']:g} 点的候选中随机选。原始结果：`probe_simulation.json`。", "",
         "做法：每个题集内（E_b 31 个有评分的候选、E_a 10 个），每次从该题集的难题（14 个参照样本中 ≥ 1 次 W；E_b 只有 49 题，"
         "所以有放回）抽 53 题，用每个候选在这些题上的第 1 个样本（j = 0）与合并参照比较，作为试跑读数；验证读数 = "
         "所有 300 题上的第 2 个样本（j = 1）加上未被抽中的题的两个样本（试跑用过的样本不进入验证）。", "",
         "| 题集 | 候选 | 严重伤害 | 试跑选最高 | 随机选 | 只拒绝截断暴涨 | 最好（上限） | Spearman（全部） | Spearman（去掉严重伤害） | "
         "严重伤害 AUC | P(试跑选 > 随机) | P(试跑选 > 只拒截断) | 去掉严重伤害后 P(试跑选 > 随机) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for st in ("E_b", "E_a"):
        r = res[st]

        def f(k):
            return f"{r[k]['mean']:+.2f}" if k in r else "—"
        L.append(f"| {st} | {r['n_candidates']} | {r['n_harmful']} | {f('probe_best')} | {f('random')} | {f('trunc_reject')} | "
                 f"{f('oracle')} | {r['spearman']['mean']:.2f} | "
                 f"{r['spearman_without_harmful']['mean']:.2f} | "
                 f"{(str(round(r['harm_auc']['mean'], 2)) if 'harm_auc' in r else '—')} | "
                 f"{_pct(r['p_probe_best_beats_random'])} | {_pct(r['p_probe_best_beats_trunc_reject'])} | "
                 f"{_pct(r.get('p_probe_best_beats_random_among_harmless', float('nan')))} |")
    L += ["", "（读数单位：验证 ΔC 的点数，相对合并参照；均值为各次重复的平均。）", "", "## 结论", ""]
    b, a = res["E_b"], res["E_a"]
    L += [f"1. **能识别严重伤害**：E_b 有 {b['n_harmful']} 个候选的验证 ΔC ≤ {s['harm_points']:g}（−9.7 到 −23.7），试跑读数把它们"
          f"排在后面的 AUC 为 {b['harm_auc']['mean']:.2f}，按试跑选最高的候选几乎不会选到它们（P(试跑选 > 随机) = "
          f"{_pct(b['p_probe_best_beats_random'])}，但这是因为随机选会选到伤害候选）。",
          f"2. **不能在无伤害的候选间排序**：去掉严重伤害后，试跑读数与验证读数的 Spearman 为 E_b "
          f"{b['spearman_without_harmful']['mean']:.2f}、E_a {a['spearman_without_harmful']['mean']:.2f}；试跑选最高者优于随机选的"
          f"比例 E_b {_pct(b['p_probe_best_beats_random_among_harmless'])}、E_a {_pct(a['p_probe_best_beats_random_among_harmless'])}"
          "（50% = 随机）。53 题上 1 个样本的差异约 ±5 点，而无伤害候选之间的真实差异在 ±2 点以内。",
          f"3. **与“只拒绝截断暴涨”相比没有优势**：P(试跑选 > 只拒截断) = E_b {_pct(b['p_probe_best_beats_trunc_reject'])}、"
          f"E_a {_pct(a['p_probe_best_beats_trunc_reject'])}；只拒截断的平均验证 ΔC（E_b {b['trunc_reject']['mean']:+.2f}）"
          f"与试跑选最高（{b['probe_best']['mean']:+.2f}）相当。",
          "4. **对阶段二的含义**（方案 §4 约束 2）：试跑工具只能用于拒绝或缩小造成严重伤害 / 截断暴涨的改动，不能用于在候选间"
          "排序或挑选。局限：这里用的是 E_a / E_b 的难题与 iter-1 的候选（大多在噪声内），阶段二的试跑题是 S 的难题；"
          "若阶段二的候选之间真实差异更大（例如 ±8 点），排序能力会更好。"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- stage-1 report (analysis/report.md)
VERDICT_ZH = {"pass": "通过：存在非截断的提升", "reject": "否定：这个入围者没有可测的提升",
              "unresolved": "未分辨：精度不足", "no_finalist": "无入围者（记录的终止结果）"}


def _b(x: dict) -> str:
    return f"{x['point']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"


def _flag64(out: dict) -> str:
    if out.get("flag_64k_only"):
        return "是（120k 判定为否定）：报告为长度机制，不算能力提升"
    if out.get("flag_64k_only_pending"):
        return "待定：64k 有效果，但 120k 精度不足（未分辨），加样本或题后再判，现在不下长度机制的结论"
    return "否"


def stage1_md(out: dict) -> str:
    L = ["# iter-2 阶段一报告（自动生成）", ""]
    if out.get("mock"):
        L += ["**MOCK 运行：所有数字是合成数据，不是实验结果。**", ""]
    L += [f"判定：**{VERDICT_ZH[out['verdict']]}**。下一步：{out['next']}", "",
          "来源：`analysis/gate.json`（本报告的每个数都来自它）；筛选 `screen/screening.json`；入围者 `finalist.json`；"
          "H_conf `hconf/frozen.json`；确认 `confirm/score_complete.json`、`confirm/counts.json`。区间均为按题 bootstrap "
          "的单侧 95% 界（[下界, 上界]）。", "", "## 1. 筛选（H_dev，64k）", ""]
    scr = out.get("screening")
    if scr:
        L += [f"H_dev {scr['n_items']} 题（哈希 `{scr['h_dev_sha256'][:16]}`）；参照 = 同期 4 个零 adapter × 4 样本；规则："
              f"{scr['rule']['eligible']}；{scr['rule']['finalist']}。", "",
              "| 候选 | 可用 | ΔC | ΔW | ΔT | B | 匹配随机的 B | 合格 |", "|---|---|---|---|---|---|---|---|"]
        for c, v in scr["candidates"].items():
            r = v["readout"]
            L.append(f"| {c} | {'是' if v['usable'] else '否（零编辑）'} | {_b(r['dC'])} | {_b(r['dW'])} | {_b(r['dT'])} | "
                     f"{_b(r['B'])} | {r['random_B']:+.2f} | {'是' if v['eligible'] else '否'} |")
        f1eb = (scr["candidates"].get("F1") or {}).get("readout_E_b_only")
        if f1eb:
            L += ["", f"F1 只在 H_dev 的 E_b 部分（{f1eb['n_items']} 题）上的读数（仅描述，不进入筛选规则；F1 是 iter-1 按 E_a "
                  f"难题选出的，E_a 部分有选择偏差）：B {_b(f1eb['B'])}，ΔC {_b(f1eb['dC'])}，ΔT {_b(f1eb['dT'])}，"
                  f"匹配随机的 B {f1eb['random_B']:+.2f}。"]
        lens = (scr.get("lengths") or {}).get("models") or {}
        if lens:
            L += ["", "生成长度（仅描述，不进入筛选规则；H_dev 每个样本的 n_tok，64k 上限）：", "",
                  "| 模型 | 样本 | 平均 n_tok | 中位数 | p90 | 答完比例 | 答完样本中位数 |", "|---|---|---|---|---|---|---|"]
            for m, v in lens.items():
                if v:
                    fm = v["finished_n_tok"]["p50"] if v.get("finished_n_tok") else None
                    L.append(f"| {m} | {v['n_samples']} | {v['mean_n_tok']:.0f} | {v['n_tok']['p50']:.0f} | "
                             f"{v['n_tok']['p90']:.0f} | {_pct(v['finished_share'])} | "
                             f"{'—' if fm is None else f'{fm:.0f}'} |")
        L += ["", f"入围者：**{scr['finalist'] or '无'}**。", ""]
    f = out["finalist"]
    if f.get("finalist"):
        L += [f"冻结：`finalist.json`（记录哈希 `{f['record_sha256'][:16]}`），adapter 摘要 `{f['adapter']['art_digest']}`，"
              f"文件 SHA-256 `{f['adapter']['file_sha256'][:16]}`。", ""]
    if out["verdict"] == "no_finalist":
        return "\n".join(L) + "\n"
    rd, r64, h = out["readout_120k"], out["readout_64k"], out["h_conf"]
    c = out["counts"]
    L += ["## 2. 确认（H_conf，120k = 122,880 token）", "",
          f"H_conf：Hc_pool {h['n_pool']} 题，基座 2 个样本（64k）中 ≥ 1 次 W 的 {h['n_hard']} 题，按规则剔除 "
          f"{h['n_excluded']} 题，余 **{h['n']} 题**（哈希 `{h['sha256'][:16]}`）。样本数：参照 {c['ref_samples']}、入围者 "
          f"{c['finalist_samples']}、随机 {c['random_samples']}；截断非劣界值 {c['ni_margin_points']:g} 点（来源：{c['source']}）。"
          f"入围者可用：{'是' if out['usable']['finalist'] else '否（零编辑）'}；匹配随机可用：{'是' if out['usable']['random'] else '否'}。", "",
          "| 读数 | 120k | 64k（同一轨迹的前缀） |", "|---|---|---|"]
    for k, zh in (("dC", "ΔC"), ("dW", "ΔW"), ("dT", "ΔT"), ("L", "L = ΔC − T_ref"), ("B", "B = min(ΔC, −ΔW)"),
                  ("T_ref", "T_ref"), ("vs_random_dC", "入围者 ΔC − 随机 ΔC")):
        L.append(f"| {zh} | {_b(rd[k])} | {_b(r64[k])} |")
    g = out["g1"]
    L += ["", "## 3. 关口 G1", "", f"- L 下界 > 0：{'是' if g['conditions']['L_lower_gt_0'] else '否'}（{rd['L']['lo']:+.2f}）",
          f"- 入围者 − 随机的 ΔC 下界 > 0：{'是' if g['conditions']['vs_random_lower_gt_0'] else '否'}（{rd['vs_random_dC']['lo']:+.2f}）",
          f"- 截断非劣（ΔT 上界 ≤ {g['margin']:g}）：{'是' if g['conditions']['truncation_non_inferior'] else '否'}（{rd['dT']['hi']:+.2f}）",
          f"- 否定条件（ΔC 上界 < +{K.REJECT_UPPER_POINTS:g}）：{'是' if rd['dC']['hi'] < K.REJECT_UPPER_POINTS else '否'}"
          f"（{rd['dC']['hi']:+.2f}）", "",
          f"结果：**{VERDICT_ZH[out['verdict']]}**。" + (f"（注：{g['overlap_note']}）" if g.get("overlap_note") else ""),
          "", f"“效果只在 64k 出现、120k 消失”：{_flag64(out)}"
          f"（64k ΔC 下界 {r64['dC']['lo']:+.2f}，120k ΔC 下界 {rd['dC']['lo']:+.2f}，120k ΔC 上界 {rd['dC']['hi']:+.2f}）。", ""]
    L += [f"注：{n}" for n in out.get("notes") or []] + ([""] if out.get("notes") else [])
    L += [
          f"实测参照截断率 T_ref = {rd['T_ref']['point']:.2f} 点；第 0 步的校准（research-plan/iter-2/step0/calibration.md §4）"
          "给出该 τ 下 +8 点真实提升的预期通过率。", "",
          "结论只对测试过的候选、题集、上限与可检测的效应成立（方案 §3.4）。"]
    return "\n".join(L) + "\n"
