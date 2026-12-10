"""analysis/report.md of the LiveCodeBench stage (Chinese with an English summary). Every number is read from
analysis/gate.json (rse.lcb.stage.gate)."""
from __future__ import annotations

VERDICT_ZH = {"pass": "通过：存在不能由截断减少解释的提升", "reject": "否定：没有可测的提升",
              "unresolved": "未分辨：精度不足", "no_usable_candidate": "无可用候选（两个构造都失败，未评测）",
              "reject_partial": "部分否定：已评测的候选没有可测的提升，另一个候选没有构造出来（未评测，不是负结果）",
              "construction_failed": "构造失败（未评测，不是负结果）", "not_built": "未构造（未评测，不是负结果）"}
VERDICT_EN = {"pass": "pass: a gain not explained by fewer truncations", "reject": "reject: no measurable gain",
              "unresolved": "unresolved: not precise enough", "no_usable_candidate": "no usable candidate (not evaluated)",
              "reject_partial": "partial reject: the evaluated candidate shows no measurable gain; the other was not "
                                "built (not evaluated, not a negative result)",
              "construction_failed": "construction failed (not evaluated)", "not_built": "not built (not evaluated)"}


def _b(x: dict) -> str:
    return f"{x['point']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"


def _yn(x) -> str:
    return "是" if x else "否"


def _flag64(v: dict) -> str:
    return "是（仅描述，不是规则）" if v.get("flag_64k_prefix_only") else "否"


def gate_md(out: dict) -> str:
    lv = 100 * float(out.get("level", 0.975))
    v = out["verdict"]
    passed = ", ".join(out.get("passed") or []) or "—"
    L = ["# LiveCodeBench v6：候选判定报告（自动生成）", ""]
    if out.get("mock"):
        L += ["**MOCK 运行：所有数字是合成数据，不是实验结果。**", ""]
    L += ["## Summary (English)", "",
          f"Run verdict: **{VERDICT_EN[v]}**" + (f" (passed: {passed})" if v == "pass" else "") + ". "
          f"Each candidate (T1 self-distillation, C1 within-item contrastive direction) is tested with one-sided "
          f"{lv:g}% by-item bootstrap bounds (Bonferroni over {out.get('family', 2)} candidates) on the frozen L_E hard "
          f"set at the 81,920-token (80k) cap against contemporaneous zero adapters. Next: {out.get('next', '')}", "",
          f"判定：**{VERDICT_ZH[v]}**" + (f"（通过的候选：{passed}）" if v == "pass" else "") + f"。下一步：{out.get('next', '')}",
          "", "来源：`analysis/gate.json`；难题集 `hard/frozen.json`；候选 `build/candidates.json`；评测 "
          "`eval/score_complete.json`、`eval/counts.json`。", ""]
    h = out["hard"]
    L += ["## 1. 难题集与构造", "",
          f"L_E {h['n_pool']} 题中，体检选择样本（零改动 adapter，块 0-1，每题 4 条，80k = 81,920 token）至少 1 条 W 的 **{h['n_hard']} 题**"
          f"（哈希 `{h['sha256'][:16]}`）。比较样本用块 ≥ 2，与选择样本的随机种子不相交（判定时逐条检查）。", "",
          "| adapter | 构造状态 | 摘要 |", "|---|---|---|"]
    for n, r in out["build"].items():
        why = r.get("not_built_reason") or r.get("error") or ""
        L.append(f"| {n} | {r['status']}{('（' + why[:80] + '）') if why else ''} | `{r.get('art_digest') or '—'}` |")
    m = (out.get("material") or {}).get("summary") or {}
    if m:
        L += ["", f"构造材料（只用 L_S）：{m.get('items')} 题、{m.get('samples')} 条样本（来源 {m.get('by_source')}），"
              f"有 C 的题 {m.get('items_with_C')}，混合题（≥1 C 且 ≥1 W）{m.get('mixed_items')}。"]
    mat = out.get("material") or {}
    sk = mat.get("t1_skipped") or {}
    if sk:
        L += ["", f"T1 规则跳过的 C 样本（没有答案区：未闭合 `</think>` 或其后为空）：{sk.get('C_samples_skipped')} 条，"
              f"因此没有 T1 样本的题 {sk.get('items_skipped')} 道。"]
    hg = mat.get("health_gate") or {}
    if hg:
        L += ["", f"体检门槛：{hg.get('status')}（W {hg.get('W_share')}，T {hg.get('T_share')}，难题 {hg.get('n_hard')}"
              + (f"；原因：{hg.get('reasons')}" if hg.get("status") != "pass" and hg.get("reasons") else "") + "）。"]
    if v == "no_usable_candidate":
        L += ["", "两个构造都没有得到可用的改动，评测阶段没有运行。构造失败不是负结果。"]
        return "\n".join(L + ["", _limits(out)]) + "\n"
    c = out["counts"]
    L += ["", "## 2. 每个候选的读数（80k 上限；16k / 32k / 64k 为同一轨迹的前缀，仅描述）", "",
          f"样本数：候选 {c['cand_samples']}、匹配随机 {c['random_samples']}、参照 {c['ref_samples']}（两个零改动 adapter 合并；"
          f"来源：{c['source']}）；截断非劣界值 {c['ni_margin_points']:g} 点。区间为按题 bootstrap 的单侧 {lv:g}% 界。", ""]
    for name, r in out["candidates"].items():
        if not r.get("evaluated", True):
            L += [f"### {name}：**{VERDICT_ZH[r['verdict']]}**", "",
                  f"构造状态 {r.get('build_status')}：{str(r.get('not_built_reason') or '')[:300]}。没有构造出来，因此没有评测；"
                  "这不是这个构造的负结果。", ""]
            continue
        rd, g = r["readout_80k"], r["g1"]
        pre = r.get("prefix_readouts") or {}
        pk = sorted(pre, key=int)
        L += [f"### {name}：**{VERDICT_ZH[r['verdict']]}**", "",
              f"可用：{_yn(r['usable'])}" + ("" if r["usable"] else "（已构造但评测时被拒：按零改动判定，'否定'只表示没有改动可测）")
              + f"；匹配随机可用：{_yn(r['random_usable'])}。", "",
              "| 读数 | 80k（判定） | " + " | ".join(f"{int(k) // 1024}k 前缀" for k in pk) + " |",
              "|---|---|" + "---|" * len(pk)]
        for k, zh in (("dC", "ΔC"), ("dW", "ΔW"), ("dT", "ΔT"), ("L", "L = ΔC − T_ref"), ("B", "B = min(ΔC, −ΔW)"),
                      ("T_ref", "T_ref"), ("vs_random_dC", "候选 ΔC − 随机 ΔC")):
            L.append(f"| {zh} | {_b(rd[k])} | " + " | ".join(_b(pre[x][k]) for x in pk) + " |")
        L += ["", f"- L 下界 > 0：{_yn(g['conditions']['L_lower_gt_0'])}（{rd['L']['lo']:+.2f}）",
              f"- 候选 − 随机的 ΔC 下界 > 0：{_yn(g['conditions']['vs_random_lower_gt_0'])}（{rd['vs_random_dC']['lo']:+.2f}）",
              f"- 截断非劣（ΔT 上界 ≤ {g['margin']:g}）：{_yn(g['conditions']['truncation_non_inferior'])}（{rd['dT']['hi']:+.2f}）",
              f"- 否定条件（ΔC 上界 < +5）：{_yn(rd['dC']['hi'] < 5)}（{rd['dC']['hi']:+.2f}）",
              f"- 64k 前缀有效果（ΔC 下界 > 0）而 80k 上限没有：{_flag64(r)}"]
        L += [f"- 注：{n}" for n in r.get("notes") or []]
        fe = r["full_L_E_estimate"]
        L += [f"- 全 L_E 准确率变化（**估计**，不是测量：难题集 ΔC × 难题占比 {fe['hard_share']:.2f}，假设非难题无变化）："
              f"{fe['dC_points']:+.2f} 点（{fe['dC_bounds'][0]:+.2f} 到 {fe['dC_bounds'][1]:+.2f}）"]
        am = r.get("all_L_E_measured")
        if am:
            L += [f"- 全 L_E 准确率变化（**测量**，仅描述：难题集 + 其余 {am['n_rest']} 题，可选的 eval_rest 阶段）："
                  f"{am['dC_all_points']:+.2f} 点；其余题上 ΔC {_b(am['dC_rest'])}"]
        L += [""]
    if out.get("F1_descriptive"):
        f = out["F1_descriptive"]["readout_80k"]
        L += [f"F1（iter-1 数学候选，仅描述，不进入 G1）：ΔC {_b(f['dC'])}，ΔT {_b(f['dT'])}，L {_b(f['L'])}。", ""]
    tr = out.get("grading_timeout_reruns")
    if tr:
        L += [f"评分：超时 / 运行错误判定在评分池空闲时单独重跑 {tr.get('timeout_retried')} 次，其中判定改变 "
              f"{tr.get('verdict_changed')} 次、通过与否改变 {tr.get('passed_changed')} 次（CPU 争用的影响，仅描述；"
              "记录的是单独重跑的判定）。", ""]
    lens = (out.get("lengths") or {}).get("models") or {}
    if lens:
        L += ["生成长度（仅描述）：", "", "| 模型 | 样本 | 平均 n_tok | 中位数 | 答完比例 |", "|---|---|---|---|---|"]
        for n, x in lens.items():
            if x:
                L.append(f"| {n} | {x['n_samples']} | {x['mean_n_tok']:.0f} | {x['n_tok']['p50']:.0f} | "
                         f"{100 * x['finished_share']:.1f}% |")
        L.append("")
    return "\n".join(L + [_limits(out)]) + "\n"


def _limits(out: dict) -> str:
    return "\n".join([
        "## 3. 这能说明什么、不能说明什么 / What this does and does not show", "",
        "能说明：在冻结的 L_E 难题集、81,920 token（80k）上限、这两个由基座自己的作答构造的改动上，相对同时运行的零改动参照，"
        "提升是否大到连“参照的所有截断都被救回”也解释不了（L 的下界），且高于同模块、同秩、同范数的随机改动。",
        "",
        "不能说明：(1) 全题集或其他题集上的提升（全 L_E 数字是估计）；(2) 别的构造、别的秩或别的模型；(3) 未分辨不等于没有"
        "提升空间；否定只针对可检测的效应（ΔC 上界 < +5）；(4) 测试用例少的题可能把错程序判对；(5) 这些题发布于 2023–2025，"
        "基座可能见过一部分，这影响绝对分数，不影响相对零改动参照的比较；(6) 封存集 L_T 没有被读取，最终结论要在 L_T 上再测一次。",
        "",
        "Shows: whether, on the frozen L_E hard set at the 81,920 (80k) cap, either self-produced edit beats contemporaneous "
        "zero adapters by more than all reference truncations could explain, and beats a matched random edit. Does not "
        "show: gains on all items (the full-L_E number is an estimate), other constructions or models, or absence of "
        "headroom (unresolved is not negative; reject only rules out dC >= +5); possible contamination affects absolute "
        "scores, not the comparison; the sealed L_T was not read."])
