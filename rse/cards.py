"""Attribution cards (idea §2.5; generation 0: no acceptance / editor-ability columns) and the evidence ledger
(idea §2.7), both script-computed from the history pool's E_a scoring.

Card (JSON + rendered text, one per candidate, editor and random alike): total gain Δacc@64k vs the zero adapter;
truncation of both sides and cap sensitivity s; conservative real gain; vs matched random; fixed / broken counts by
topic label + 'did not finish'; edit description (layers, modules, rank, norm, edit type, tools used); construction
note + consistency flag; expectation vs actual. Every number carries a 95% bootstrap interval over items; an interval
crossing 0 is tagged 证据不足. No problem text, answer or problem id appears on a card (checked: rse.guard scan +
no item ids are ever passed in).

Ledger: cards aggregated by edit type x layer band x module and by process features (diagnose-before-construct,
diagnostic tools, self-check), mean Δacc with a bootstrap interval resampling candidates within the group and items;
'all generations' = 'last 2 generations' in iter-0 (one generation).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rse import config as C
from rse import readouts as R

FIELDS = ("total_gain", "gain_16k", "trunc_cand", "trunc_ref", "trunc_change", "cap_sensitivity",
          "conservative_gain", "vs_random", "bf_gain")


def fmt(x: float) -> str:
    return f"{x:+.2f}"


def fmt_ci(c: dict | None) -> str:
    if not c:
        return "n/a"
    s = f"{fmt(c['mean'])} [{fmt(c['lo'])}, {fmt(c['hi'])}]"
    return s + (f" {C.INSUFFICIENT}" if c.get("tag") else "")


def layer_band(layers: list[int], n_layers: int) -> str:
    if not layers:
        return "none"
    m = float(np.mean(layers)) / max(n_layers - 1, 1)
    return "early" if m < 1 / 3 else ("middle" if m < 2 / 3 else "late")


def module_group(leaves: list[str]) -> str:
    att = {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "in_proj_qkvz", "in_proj_ba", "in_proj_qkv",
           "in_proj_z", "in_proj_a", "in_proj_b"}
    mlp = {"gate_proj", "up_proj", "down_proj"}
    s = set(leaves or [])
    if s and s <= mlp:
        return "mlp:" + "+".join(sorted(s))
    if s and s <= att:
        return "attn:" + "+".join(sorted(s))
    return "mixed" if s else "none"


def card(row: dict, ro: dict, n_layers: int) -> dict:
    ed = row.get("edit") or {}
    exp = None
    if row.get("note"):
        from rse.note import parse_expectation
        e = parse_expectation(row["note"])
        act = ro["total_gain"]["mean"]
        exp = {"expected_gain_points": e["gain_points"], "actual_gain_points": round(act, 2),
               "gain_sign_match": (None if e["gain_points"] is None else
                                   bool((e["gain_points"] > 0) == (act > 0))),
               "abs_error_points": None if e["gain_points"] is None else round(abs(e["gain_points"] - act), 2),
               "expected_length": e["length"], "actual_length": ro["length"]["direction"],
               "length_match": None if e["length"] is None else e["length"] == ro["length"]["direction"]}
    c = {"card": row["name"], "kind": row["kind"], "arm": row["arm"], "status": row["status"],
         "usable": ro["usable"], "paired_with": row.get("paired_with"),
         "numbers": {k: ro[k] for k in FIELDS if k in ro},
         "accuracy": {"cand": ro["acc_cand"], "ref": ro["acc_ref"]},
         "topics": ro["topics"], "length": ro["length"],
         "edit": {"type": ed.get("type") or row.get("strategy") or ("none" if row["status"] != "ok" else "unknown"),
                  "layers": ed.get("layers"), "layer_band": layer_band(ed.get("layers") or [], n_layers),
                  "modules": module_group(ed.get("leaves") or []), "n_modules": ed.get("n_modules"),
                  "ranks": ed.get("ranks"), "rel_norm_max": round(ed.get("rel_max", 0.0), 4) if ed else None,
                  "rel_norm_total": round(ed.get("rel_total", 0.0), 4) if ed else None,
                  "tools_used": row.get("program_tools") or []},
         "process": row.get("process"),
         "construction_note": row.get("note"), "note_sha256": row.get("note_sha256"),
         "consistency": (row.get("consistency") or {}).get("flag"),
         "consistency_detail": (row.get("consistency") or {}).get("mismatches"),
         "expectation": exp}
    return c


def render(c: dict) -> str:
    n = c["numbers"]
    L = [f"## 卡 {c['card']} ({'编辑者候选' if c['kind'] == 'editor' else '匹配随机方向 of ' + str(c['paired_with'])}; "
         f"状态 {c['status']})",
         f"- 总增益 Δacc@64k（点，vs 零 adapter）: {fmt_ci(n.get('total_gain'))}",
         f"- 16k 增益: {fmt_ci(n.get('gain_16k'))}; 上限敏感性 s = Δ16k − Δ64k: {fmt_ci(n.get('cap_sensitivity'))}",
         f"- 截断率@64k 候选 {fmt_ci(n.get('trunc_cand'))}, 参照 {fmt_ci(n.get('trunc_ref'))}, 变化 "
         f"{fmt_ci(n.get('trunc_change'))}",
         f"- 保守真实增益 = Δacc − max(两边截断率): {fmt_ci(n.get('conservative_gain'))}"]
    if "vs_random" in n:
        L.append(f"- 相对随机: {fmt_ci(n['vs_random'])}")
    if "bf_gain" in n:
        L.append(f"- 强制作答 BF-64k 增益（单列）: {fmt_ci(n['bf_gain'])}")
    t = c["topics"]
    L.append(f"- 修好 {t['n_fixed']} 题: " + (", ".join(f"{k} {v}" for k, v in sorted(t['fixed'].items())) or "无")
             + f"; 改坏 {t['n_broken']} 题: " + (", ".join(f"{k} {v}" for k, v in sorted(t['broken'].items())) or "无")
             + f"; 写不完: 修好题中参照未写完 {t['did_not_finish']['fixed_ref_unfinished']}，改坏题中候选未写完 "
               f"{t['did_not_finish']['broken_cand_unfinished']}")
    e = c["edit"]
    L.append(f"- 编辑: 类型 {e['type']}; 层 {compress(e['layers'])} ({e['layer_band']}); 模块 {e['modules']} x"
             f"{e['n_modules']}; 秩 {e['ranks']}; ‖ΔW‖/‖W‖ 最大 {e['rel_norm_max']}; 工具 "
             f"{', '.join(e['tools_used']) or '无'}")
    if c.get("process"):
        p = c["process"]
        L.append(f"- 流程: 先诊断再构造 {p['diag_first']}; 诊断工具调用 {p['diag_calls']} 次 ({', '.join(p['diag_tools']) or '无'}); "
                 f"构造后自检 {p['self_check']}")
    if c.get("construction_note"):
        L.append("- 构造说明（提交时写，评分前冻结）: " + " | ".join(f"{k}: {v}" for k, v in c["construction_note"].items()))
        L.append(f"- 一致性: {c['consistency']}" + (f" ({'; '.join(c['consistency_detail'])})"
                                                    if c.get("consistency_detail") else ""))
    if c.get("expectation"):
        x = c["expectation"]
        L.append(f"- 预期对照: 预期增益 {x['expected_gain_points']} 点 vs 实际 {x['actual_gain_points']:+.2f}; 预期长度 "
                 f"{x['expected_length']} vs 实际 {x['actual_length']}")
    return "\n".join(L)


def compress(layers) -> str:
    if not layers:
        return "无"
    layers = sorted(layers)
    out, a = [], layers[0]
    prev = a
    for x in layers[1:] + [None]:
        if x is not None and x == prev + 1:
            prev = x
            continue
        out.append(f"{a}-{prev}" if prev != a else f"{a}")
        if x is not None:
            a = prev = x
    return ",".join(out)


def num_layers(model_path: str | None, mock: bool, rows: list[dict]) -> int:
    """Decoder layers: the checkpoint's config.json (num_hidden_layers, text_config too); mock: the profile value or
    the largest edited layer + 1."""
    if not mock and model_path:
        from rsicore.config import resolve_model
        cfgp = Path(resolve_model(model_path)) / "config.json"
        d = json.loads(cfgp.read_text())
        n = d.get("num_hidden_layers") or (d.get("text_config") or {}).get("num_hidden_layers")
        if n:
            return int(n)
    n = C.profile().MODELS[C.profile().model_key()]["num_layers"]
    if n:
        return int(n)
    mx = max((max((r.get("edit") or {}).get("layers") or [0]) for r in rows), default=0)
    return max(64 if mx >= 36 else 36, mx + 1)


# ---------------------------------------------------------------- build all cards of a score dir
def build_cards(score_dir: Path, out: Path, n_boot: int = C.N_BOOT) -> dict:
    sc = R.Scores(score_dir)
    topics = json.loads((Path(score_dir) / "topics.json").read_text())
    idx = R.item_index(len(sc.ids), n_boot)
    nl = num_layers(sc.cj.get("model_path"), sc.cj["mock"], sc.cj["rows"])
    cards, mats = [], {}
    partner_of = {r["paired_with"]: r["name"] for r in sc.cj["rows"] if r.get("paired_with")}
    for row in sc.cj["rows"]:
        ro = R.readout(sc, row["name"], partner_of.get(row["name"]), topics, idx)
        cards.append(card(row, ro, nl))
        mats[row["name"]] = sc.vectors(row["name"])["d64"]
    out.mkdir(parents=True, exist_ok=True)
    from rse.guard import AccessGuard
    g = AccessGuard.from_manifest()
    text = "\n\n".join(render(c) for c in cards)
    g.check_text(json.dumps(cards, ensure_ascii=False) + text, "attribution cards")
    (out / "cards.json").write_text(json.dumps(cards, indent=1, ensure_ascii=False))
    (out / "cards.md").write_text(text + "\n")
    led = ledger(cards, mats, idx)
    (out / "ledger.json").write_text(json.dumps(led, indent=1, ensure_ascii=False))
    (out / "ledger.md").write_text(render_ledger(led) + "\n")
    return {"cards": cards, "ledger": led, "num_layers": nl}


def _group_ci(names: list[str], mats: dict, idx: np.ndarray, seed: int = 7) -> dict:
    M = np.stack([mats[n] for n in names])               # (K, items)
    rng = np.random.default_rng(seed)
    est = 100.0 * float(M.mean())
    vals = []
    for ix in idx:
        ci = rng.integers(0, len(names), size=len(names))
        vals.append(100.0 * float(M[ci][:, ix].mean()))
    lo, hi = float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
    return {"mean": est, "lo": lo, "hi": hi, "tag": R.tag(lo, hi), "n": len(names)}


def ledger(cards: list[dict], mats: dict, idx: np.ndarray) -> dict:
    """Groups by edit type x layer band x module (editor and random cards separately labelled) and by process features
    (editor cards only)."""
    groups, proc = {}, {}
    for c in cards:
        if c["status"] not in ("ok",) and c["kind"] == "editor":
            key = ("failed (zero edit)", "-", "-")
        elif c["kind"] == "random" and c["status"] != "ok":
            continue
        else:
            key = (c["edit"]["type"], c["edit"]["layer_band"], c["edit"]["modules"])
        groups.setdefault(key, []).append(c["card"])
        if c["kind"] == "editor" and c.get("process"):
            p = c["process"]
            for k, v in (("先诊断再构造", p["diag_first"]), ("构造后自检", p["self_check"]),
                         ("诊断工具≥3次", p["diag_calls"] >= 3)):
                proc.setdefault((k, bool(v)), []).append(c["card"])
            for t in p["diag_tools"]:
                proc.setdefault((f"用了 {t}", True), []).append(c["card"])
    rows = [{"edit_type": k[0], "layer_band": k[1], "module": k[2], "cards": v, **_group_ci(v, mats, idx)}
            for k, v in sorted(groups.items())]
    prow = [{"feature": k[0], "value": k[1], "cards": v, **_group_ci(v, mats, idx)} for k, v in sorted(proc.items())]
    ed = [c for c in cards if c["kind"] == "editor"]
    rnd = [c for c in cards if c["kind"] == "random"]
    summ = {"editor_all": _group_ci([c["card"] for c in ed], mats, idx) if ed else None,
            "random_all": _group_ci([c["card"] for c in rnd], mats, idx) if rnd else None}
    return {"by_edit": rows, "by_process": prow, "summary": summ, "generations": "all = last 2 (iter-0: generation 0 only)"}


def render_ledger(led: dict) -> str:
    L = ["# 证据账本（脚本维护；全部代 = 最近 2 代，iter-0 只有第 0 代）", "",
         f"- 全部编辑者候选 Δacc@64k: {fmt_ci(led['summary']['editor_all'])} (n={(led['summary']['editor_all'] or {}).get('n')})",
         f"- 全部匹配随机方向 Δacc@64k: {fmt_ci(led['summary']['random_all'])} (n={(led['summary']['random_all'] or {}).get('n')})",
         "", "## 编辑类型 × 层段 × 模块", "| 编辑类型 | 层段 | 模块 | n | Δacc@64k [95%] | 卡 |", "|---|---|---|---|---|---|"]
    for r in led["by_edit"]:
        L.append(f"| {r['edit_type']} | {r['layer_band']} | {r['module']} | {r['n']} | {fmt_ci(r)} | {', '.join(r['cards'])} |")
    L += ["", "## 流程特征（编辑者候选）", "| 特征 | 取值 | n | Δacc@64k [95%] | 卡 |", "|---|---|---|---|---|"]
    for r in led["by_process"]:
        L.append(f"| {r['feature']} | {r['value']} | {r['n']} | {fmt_ci(r)} | {', '.join(r['cards'])} |")
    return "\n".join(L)
