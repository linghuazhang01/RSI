"""rchain attribution cards and the cumulative evidence ledger of one generation (spec section 10), written in the file
contract of rse.notes (cards.json, cards.md, ledger.json, ledger.md in gens/gNN/cards/), so rse.notes.Evidence /
rse.notes.validate check the notes written from them exactly as in iter-1.

One card per row of collect/candidates.json (editor and matched random alike, named as collect names them: CA_t03 /
CAR_t03) and of seeds/seeds.json (scripted seeds SD_tNN, kind 'seed', labelled 脚本种子 (not written by the model), and
their randoms SDR_tNN); current generation only. The ledger's editor summaries count model-written candidates only. Every number is in percentage points with a two-sided 95% interval:
    probe_dC / probe_dT / probe_dW   the candidate's final probe (filter.json probe_pid): 48 screen problems x 2 samples
                                     against the cached zero-adapter samples of the current model on the same seeds;
                                     by-item bootstrap over the probe items (probe/results/<pid>.items.json; editor
                                     cards only)
    gate_dC_H / gate_dT_H / gate_dW_H / gate_vs_random / gate_dC_V
                                     gated adapters only: recomputed from the gate stage records (RchainDomain.records)
                                     with rse.i2.outcomes.compare(level=0.975) (one-sided 97.5% bounds = two-sided 95%)
                                     against the pooled zero reference zT + zC on H_g and zV on V_g
Plus the probe history of the thread, the filter verdict, the gate role, the edit description, the process features
(diagnose-first, self-check, diagnostic calls, probes used 0..3, shrank after a probe), the construction trace, the
construction note with its consistency flag and the note's expectation against the probe / gate readout.

Ledger (cumulative over every generation that has cards on disk): cards grouped by edit type x layer set x module
(E1 ..) and by process feature (F1 ..) on the probe dC; earlier generations' cards appear in the groups as
'<name>@g<k>'. A group's interval is a cluster bootstrap over its cards' point estimates (two-sided 95%); a single
card's group carries that card's own interval. Groups holding a current-generation card come first.

No item id or text reaches a card: the cards hold aggregates only, and the rendered text is scanned for every fold id,
every final-role id and every LiveCodeBench-looking id before anything is written (refused otherwise).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from rse import config as C
from rse.cards import (compress, construction_text, fmt, fmt_ci, layer_set_text, module_group, note_text,
                       trace_excerpt)
from rse.readouts import tag

LEVEL_95 = 0.975                       # one-sided 97.5% bounds = two-sided 95% interval
PROBE_IDX_SEED = 6032                  # + g: by-item bootstrap of the probe items
LEDGER_SEED = 7
SHRINK_TOOLS = ("scale", "truncate_rank", "drop", "w_toward_original", "relchange_prune", "scale_singular")
SAME_LENGTH_TOKENS = 256               # |median think change| below this: 'same' length
LCB_ID = re.compile(r"\blcb/[\w.\-]+")
METRIC_ZH = {"probe_dC": "探针 ΔC", "probe_dT": "探针 ΔT", "probe_dW": "探针 ΔW", "gate_dC_H": "门控 ΔC_H",
             "gate_dT_H": "门控 ΔT_H", "gate_dW_H": "门控 ΔW_H", "gate_vs_random": "门控 相对随机",
             "gate_dC_V": "门控 ΔC_V"}


# ---------------------------------------------------------------- small helpers
def _json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def _sealed(p):
    from rse.b32 import common as CM
    return CM.load_sealed(p, "rchain record") if Path(p).exists() else None


def shown_tag(lo: float, hi: float) -> str | None:
    """证据不足 iff the interval AS DISPLAYED (fmt: 2 decimals) contains 0. rse.notes.validate checks the printed
    numbers, so a bootstrap bound of +0.0000001 printed as '+0.00' must carry the tag on the card / ledger too (the
    tag on the unrounded bound left such a row untagged while the validator demanded 证据不足: every faithful copy of
    the ledger then failed the notes check)."""
    return tag(round(float(lo), 2), round(float(hi), 2))


def _num(point: float, lo: float, hi: float) -> dict:
    return {"mean": round(float(point), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "tag": shown_tag(lo, hi)}


def _from_bounds(b: dict | None) -> dict | None:
    return None if not b else _num(b["point"], b["lo"], b["hi"])


def _rate(c: list) -> np.ndarray:
    a = np.asarray(c, dtype=float)
    s = a.sum()
    if s <= 0:
        raise SystemExit("rse.rchain.cards: a probe item without samples")
    return a / s


# ---------------------------------------------------------------- probe numbers
def probe_numbers(items: list, n_boot: int, seed: int) -> dict:
    """{probe_dC, probe_dT, probe_dW} in points with two-sided 95% by-item bootstrap intervals from the per-item
    counts [C, W, T] of the candidate and of the zero cache (probe/results/<pid>.items.json 'items')."""
    if not items:
        raise SystemExit("rse.rchain.cards: a probe result without items")
    d = np.stack([_rate(it["cand"]) - _rate(it["zero"]) for it in items])          # [n, 3] C, W, T
    from rse.i2 import outcomes as O
    idx = O.item_index(len(items), int(n_boot), seed=int(seed))
    bs = d[idx].mean(axis=1) * 100.0                                               # [n_boot, 3]
    pt = d.mean(axis=0) * 100.0
    out = {}
    for k, name in ((0, "probe_dC"), (1, "probe_dW"), (2, "probe_dT")):
        out[name] = _num(pt[k], np.quantile(bs[:, k], 0.025), np.quantile(bs[:, k], 0.975))
    return {k: out[k] for k in ("probe_dC", "probe_dT", "probe_dW")}


def load_probes(probe_dir: Path) -> dict:
    """{pid: result} of every finished probe (probe/results/<pid>.json; aggregates only)."""
    out = {}
    d = Path(probe_dir) / "results"
    if not d.exists():
        return out
    for p in sorted(d.glob("*.json")):
        if p.name.endswith(".items.json"):
            continue
        r = json.loads(p.read_text())
        out[r.get("pid") or p.stem] = r
    return out


def thread_probes(probes: dict, thread, name: str) -> list:
    """The probes of one candidate in time order: the editor's own probes of its thread and the script probe of its
    built artifact (filter), as [{seq, kind, dC, dT, dW, median_think_change_tokens, pid}]."""
    rows = [r for r in probes.values() if r.get("ok") and (
        (r.get("kind") == "editor" and thread is not None and r.get("thread") is not None
         and int(r["thread"]) == int(thread))
        or (r.get("kind") == "script" and r.get("pid") == f"s_{name}"))]
    rows.sort(key=lambda r: (str(r.get("finished") or ""), str(r.get("pid"))))
    return [{"seq": n + 1, "kind": r.get("kind"), "dC": r.get("dC"), "dT": r.get("dT"), "dW": r.get("dW"),
             "median_think_change_tokens": r.get("median_think_change_tokens"), "dLen": r.get("dLen"),
             "se_dLen": r.get("se_dLen"), "pid": r.get("pid")}
            for n, r in enumerate(rows)]


def process_of(row: dict, n_editor_probes: int) -> dict | None:
    """iter-1 process features (rse.note.process_features) + probes used (distinct editor probes, 0..3) + shrank
    after a probe (a shrinking tool called after the first api.probe call)."""
    p = row.get("process")
    if p is None:
        return None
    calls = list(row.get("session_calls") or [])
    first = next((k for k, t in enumerate(calls) if t == "probe"), None)
    shrank = first is not None and any(t in SHRINK_TOOLS for t in calls[first + 1:])
    return dict(p, probes_used=int(min(3, n_editor_probes)), shrank_after_probe=bool(shrank))


# ---------------------------------------------------------------- gate numbers
def gate_numbers(gp, dom, n_boot: int) -> dict:
    """{adapter name: {numbers, usable_H, usable_V}} of every adapter scored in the gate stages (empty when the gate
    was skipped or is incomplete)."""
    from rse.b32 import config as BK
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    g = _sealed(gp.gate_record)
    if not g or g.get("skipped"):
        return {}
    fr = _sealed(gp.frozen) or {}
    H = list((fr.get("H") or {}).get("ids") or [])
    V = list((fr.get("V") or {}).get("ids") or [])
    stH, stV, prefix = Path(gp.gate_H), Path(gp.gate_V), ""
    if g.get("fork"):                          # a forked generation: the joint fork gate, the continuing arm's names
        stH, stV = Path(gp.fork_gate) / "H", Path(gp.fork_gate) / "V"
        prefix = g["fork"]["prefix"]
    if not H or not (stH / SC2.COMPLETE).exists():
        return {}
    comp = SC2.verify_complete(stH)
    spec = json.loads((stH / "stage.json").read_text())["spec"]
    names = [a["name"] for a in spec["adapters"] if a["kind"] != "zero" and a["name"].startswith(prefix)]
    pair = {a["name"]: a.get("paired_with") for a in spec["adapters"]}
    ref = dom.records(stH, "zT").merged(dom.records(stH, "zC"), "ref")
    idx = O.item_index(len(H), int(n_boot), seed=3032 + int(gp.g))
    v_ok = bool(V) and (stV / SC2.COMPLETE).exists()
    compV = SC2.verify_complete(stV) if v_ok else {"usable": {}}
    zV = dom.records(stV, "zV") if v_ok else None
    idxV = O.item_index(len(V), int(n_boot), seed=4032 + int(gp.g)) if v_ok else None
    rec = {n: dom.records(stH, n) if comp["usable"].get(n) else None for n in names}
    partner = {v: k for k, v in pair.items() if v}
    out = {}
    for n in names:
        key = n[len(prefix):]
        if rec[n] is None:
            out[key] = {"numbers": {}, "usable_H": False, "usable_V": None}
            continue
        is_random = bool(pair.get(n))
        rnd = None if is_random else rec.get(partner.get(n))
        rd = O.compare(rec[n], ref, H, BK.CAP, random=rnd, idx=idx, level=LEVEL_95)
        nums = {"gate_dC_H": _from_bounds(rd["dC"]), "gate_dT_H": _from_bounds(rd["dT"]),
                "gate_dW_H": _from_bounds(rd["dW"])}
        if rnd is not None:
            nums["gate_vs_random"] = _from_bounds(rd["vs_random_dC"])
        uv = None
        if v_ok:
            uv = bool(compV["usable"].get(n))
            if uv:
                gd = O.compare(dom.records(stV, n), zV, V, BK.CAP, idx=idxV, level=LEVEL_95)
                nums["gate_dC_V"] = _from_bounds(gd["dC"])
        out[key] = {"numbers": nums, "usable_H": True, "usable_V": uv}
    return out


# ---------------------------------------------------------------- one card
def _expectation(note: dict | None, nums: dict, probes: list) -> dict | None:
    if not note:
        return None
    from rse.note import parse_expectation
    e = parse_expectation(note)
    src = "gate" if "gate_dC_H" in nums else ("probe" if "probe_dC" in nums else None)
    act = (nums.get("gate_dC_H") or nums.get("probe_dC") or {}).get("mean")
    med = probes[-1].get("median_think_change_tokens") if probes else None
    alen = None if med is None else ("same" if abs(float(med)) < SAME_LENGTH_TOKENS else
                                     ("longer" if float(med) > 0 else "shorter"))
    return {"expected_gain_points": e["gain_points"], "actual_source": src,
            "actual_gain_points": None if act is None else round(float(act), 2),
            "gain_sign_match": (None if e["gain_points"] is None or act is None else
                                bool((e["gain_points"] > 0) == (act > 0))),
            "expected_length": e["length"], "actual_length": alen,
            "length_match": None if e["length"] is None or alen is None else e["length"] == alen}


def card(row: dict, g: int, probe: dict | None, probes: list, filt: dict | None, frank: int | None,
         gate: dict | None, in_gate: bool, accepted: str | None) -> dict:
    ed = row.get("edit") or {}
    nums = dict(probe or {})
    if gate:
        nums.update({k: v for k, v in (gate.get("numbers") or {}).items() if v})
    tr = row.get("trace") or {}
    chk = tr.get("check") or {}
    n_ed_probes = sum(1 for p in probes if p["kind"] == "editor")
    usable = row.get("status") == "ok" and (gate is None or bool(gate.get("usable_H")))
    return {"card": row["name"], "kind": row["kind"], "arm": row.get("arm"), "status": row.get("status"),
            "generation": int(g), "paired_with": row.get("paired_with"), "usable": bool(usable),
            "not_built_reason": row.get("not_built_reason"),
            "numbers": nums,
            "origin": {"editor": "model-written", "seed": "scripted seed (not model-written)",
                       "random": "matched random"}.get(row["kind"], row["kind"]),
            "seed_like": _seed_like(row, g),
            "recipe": row.get("recipe"),
            "probes": [{k: p.get(k) for k in ("seq", "kind", "dC", "dT", "dW", "median_think_change_tokens", "dLen",
                                              "se_dLen")} for p in probes],
            "filter": None if filt is None else {"eligible": bool(filt.get("eligible")), "rank": frank,
                                                 "why": filt.get("why"), "guard_reject": filt.get("guard_reject"),
                                                 "reject_reason": filt.get("reject_reason")},
            "gate": {"in_gate": bool(in_gate), "accepted": accepted == row["name"],
                     "usable_H": None if gate is None else gate.get("usable_H"),
                     "usable_V": None if gate is None else gate.get("usable_V")},
            "edit": {"type": ed.get("type") or row.get("strategy") or ("none" if row.get("status") != "ok"
                                                                        else "unknown"),
                     "layers": ed.get("layers"), "layers_text": layer_set_text(ed.get("layers") or []),
                     "modules": module_group(ed.get("leaves") or []), "n_modules": ed.get("n_modules"),
                     "ranks": ed.get("ranks"),
                     "rel_norm_max": round(ed.get("rel_max", 0.0), 4) if ed else None,
                     "rel_norm_total": round(ed.get("rel_total", 0.0), 4) if ed else None,
                     "tools_used": row.get("program_tools") or [],
                     "diagnostic_tools": sorted((row.get("process") or {}).get("diag_tools") or []),
                     "n_items_directions": ed.get("n_items_directions")},
            "process": process_of(row, n_ed_probes) if row.get("kind") == "editor" else None,
            "trace": {"needs_trace": tr.get("needs_trace"), "flag": chk.get("flag"),
                      "three_way": {k: chk.get(k) for k in ("slice_lineage", "lineage_artifact", "slice_artifact")},
                      "text": construction_text(row)} if tr else None,
            "construction_note": row.get("note"), "note_sha256": row.get("note_sha256"),
            "consistency": (row.get("consistency") or {}).get("flag"),
            "consistency_detail": (row.get("consistency") or {}).get("mismatches"),
            "expectation": _expectation(row.get("note"), nums, probes)}


def _seed_like(row: dict, g: int) -> bool:
    from rse.rchain import seeds as SD
    return SD.seed_like(row, g)


def _yn(x) -> str:
    return "是" if x else "否"


def render(c: dict) -> str:
    n = c["numbers"]
    who = {"editor": "编辑者候选", "seed": "脚本种子（由脚本构造，非模型所写）"}.get(
        c["kind"], f"匹配随机方向 of {c['paired_with']}")
    L = [f"## 卡 {c['card']} ({who}; 第 {c['generation']} 代; 状态 {c['status']})"]
    if c["kind"] == "seed" and c.get("recipe"):
        rc = c["recipe"]
        L.append(f"- 脚本配方: {rc.get('tool')} idx {rc.get('idx')} factor {rc.get('factor')}（奇异值乘以该系数）于 "
                 f"{rc.get('leaf')}, 层 {rc.get('layers')}")
    if c["kind"] in ("editor", "seed"):
        L.append(f"- 探针（当前模型的 48 道筛查题 × 2 样本，与零 adapter 同种子成对；点，95% 区间）: ΔC "
                 f"{fmt_ci(n.get('probe_dC'))}; ΔT {fmt_ci(n.get('probe_dT'))}; ΔW {fmt_ci(n.get('probe_dW'))}")
        if c["probes"]:
            L.append("- 探针记录（按时间）: " + "; ".join(
                f"#{p['seq']} {'编辑者' if p['kind'] == 'editor' else '脚本'} ΔC {fmt(p['dC'])} ΔT {fmt(p['dT'])} "
                f"ΔW {fmt(p['dW'])} 思考长度中位数变化 {p['median_think_change_tokens']} 平均生成长度变化 "
                f"{p.get('dLen')} (SE {p.get('se_dLen')})"
                for p in c["probes"] if p.get("dC") is not None))
    if c.get("not_built_reason"):
        L.append(f"- 未构建: {c['not_built_reason']}（按零编辑计）")
    f = c.get("filter")
    if f is not None:
        L.append(f"- 过滤: 合格 {_yn(f['eligible'])}; 排名 {f['rank'] if f['rank'] is not None else '-'}; "
                 f"退化检查拒绝 {_yn(f.get('guard_reject'))}; 说明 {f.get('why') or '-'}")
    gt = c["gate"]
    L.append(f"- 门控: 进入门控 {_yn(gt['in_gate'])}; 被接受并合并 {_yn(gt['accepted'])}")
    if any(k.startswith("gate_") for k in n):
        L.append(f"- 门控读数（新的留出题，余量集 H 与已解集 V；点，95% 区间）: ΔC_H {fmt_ci(n.get('gate_dC_H'))}; "
                 f"ΔT_H {fmt_ci(n.get('gate_dT_H'))}; ΔW_H {fmt_ci(n.get('gate_dW_H'))}"
                 + (f"; 相对随机 {fmt_ci(n['gate_vs_random'])}" if "gate_vs_random" in n else "")
                 + (f"; ΔC_V {fmt_ci(n['gate_dC_V'])}" if "gate_dC_V" in n else ""))
    e = c["edit"]
    L.append(f"- 编辑: 类型 {e['type']}; 层 {e['layers_text']}; 模块 {e['modules']} x{e['n_modules']}; 秩 {e['ranks']}; "
             f"‖ΔW‖/‖W‖ 最大 {e['rel_norm_max']}, 合计 {e['rel_norm_total']}; 诊断工具 "
             f"{', '.join(e['diagnostic_tools']) or '无'}; 求方向用到的题数 "
             f"{e['n_items_directions'] if e['n_items_directions'] is not None else '未记录'}")
    p = c.get("process")
    if p:
        L.append(f"- 流程: 先诊断再构造 {_yn(p['diag_first'])}; 诊断工具调用 {p['diag_calls']} 次; 构造后自检 "
                 f"{_yn(p['self_check'])}; 用了探针 {p['probes_used']} 次; 探针后缩小 {_yn(p['shrank_after_probe'])}")
    if c.get("trace") and c["trace"].get("needs_trace"):
        tw = c["trace"]["three_way"]
        L.append(f"- 构造轨迹（脚本还原；三方核对: {c['trace']['flag']}; 代码↔来源记录 {tw['slice_lineage']}, "
                 f"来源记录↔实际 edit {tw['lineage_artifact']}, 代码↔实际 edit {tw['slice_artifact']}）:")
        L.append("```python\n" + "\n".join(trace_excerpt(c["trace"]["text"])) + "\n```")
    if c.get("construction_note"):
        txt, cut = note_text(c["construction_note"])
        L.append("- 构造说明（提交时写，评分前冻结）: " + txt + (" …（已截断）" if cut else ""))
        L.append(f"- 一致性: {c['consistency']}" + (f" ({'; '.join(c['consistency_detail'])})"
                                                    if c.get("consistency_detail") else ""))
    x = c.get("expectation")
    if x:
        act = "-" if x["actual_gain_points"] is None else fmt(x["actual_gain_points"])
        L.append(f"- 预期对照: 预期增益 {x['expected_gain_points']} 点 vs 实际（{x['actual_source'] or '无读数'}）{act}; "
                 f"预期长度 {x['expected_length']} vs 实际 {x['actual_length']}")
    return "\n".join(L)


# ---------------------------------------------------------------- ledger
def group_ci(points: list, own: dict | None, n_boot: int, seed: int = LEDGER_SEED) -> dict:
    """Mean of the cards' point estimates with a two-sided 95% cluster-bootstrap interval over the cards; a single
    card keeps its own interval."""
    if not points:
        raise SystemExit("rse.rchain.cards: an empty ledger group")
    if len(points) == 1 and own is not None:
        return {"mean": own["mean"], "lo": own["lo"], "hi": own["hi"], "tag": shown_tag(own["lo"], own["hi"]),
                "n": 1}
    a = np.asarray(points, dtype=float)
    rng = np.random.default_rng(seed)
    bs = a[rng.integers(0, len(a), size=(int(n_boot), len(a)))].mean(axis=1)
    lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    return {"mean": round(float(a.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "tag": shown_tag(lo, hi),
            "n": len(points)}


def _entries(cards: list, g: int, earlier: dict) -> list:
    """[(ledger name, generation, card)] of every card with a probe dC: this generation plain, earlier
    '<name>@g<k>'."""
    out = [(c["card"], int(g), c) for c in cards]
    for k in sorted(earlier):
        out += [(f"{c['card']}@g{k}", int(k), c) for c in earlier[k]]
    return [(n, k, c) for n, k, c in out if (c.get("numbers") or {}).get("probe_dC")]


def ledger(cards: list, g: int, earlier: dict, n_boot: int) -> dict:
    ent = _entries(cards, g, earlier)
    groups, proc = {}, {}
    for name, k, c in ent:
        e = c["edit"]
        key = ("failed (zero edit)", "-", "-") if c["status"] != "ok" else (e["type"], e["layers_text"], e["modules"])
        groups.setdefault(key, []).append((name, k, c))
        p = c.get("process")
        if c["kind"] == "editor" and p:
            for f, v in (("先诊断再构造", bool(p["diag_first"])), ("构造后自检", bool(p["self_check"])),
                         ("诊断工具≥3次", int(p["diag_calls"]) >= 3), ("探针次数", int(p.get("probes_used") or 0)),
                         ("探针后缩小", bool(p.get("shrank_after_probe")))):
                proc.setdefault((f, v), []).append((name, k, c))

    def rows(d: dict, prefix: str, fields) -> list:
        items = sorted(d.items(), key=lambda kv: (not any(k == g for _, k, _ in kv[1]), str(kv[0])))
        out = []
        for n, (key, mem) in enumerate(items):
            ci = group_ci([m[2]["numbers"]["probe_dC"]["mean"] for m in mem],
                          mem[0][2]["numbers"]["probe_dC"] if len(mem) == 1 else None, n_boot)
            lids = sorted({int(x) for m in mem for x in ((m[2].get("edit") or {}).get("layers") or [])})
            out.append(dict({"id": f"{prefix}{n + 1}"}, **dict(zip(fields, key)),
                            cards=[m[0] for m in mem], generations=sorted({m[1] for m in mem}),
                            layer_ids=lids, metric="probe_dC", **ci))
        return out
    by_edit = rows(groups, "E", ("edit_type", "layers", "module"))
    by_proc = rows(proc, "F", ("feature", "value"))

    def summ(sel):
        mem = [(n, k, c) for n, k, c in ent if c["kind"] == "editor" and sel(k)]
        if not mem:
            return None
        return group_ci([c["numbers"]["probe_dC"]["mean"] for _, _, c in mem],
                        mem[0][2]["numbers"]["probe_dC"] if len(mem) == 1 else None, n_boot)
    gens = sorted({k for _, k, _ in ent} | {int(g)})
    last2 = [k for k in gens if k >= int(g) - 1]
    return {"by_edit": by_edit, "by_process": by_proc,
            "summary": {"editor_all": summ(lambda k: True), "editor_last2": summ(lambda k: k in last2),
                        "editor_current": summ(lambda k: k == int(g))},
            "generations": {"all": gens, "last_2": last2, "current": int(g)},
            "metric": "probe_dC (points; 48 screen problems x 2 samples vs the current model's zero adapter)"}


def render_ledger(led: dict) -> str:
    s = led["summary"]

    def line(label, x):
        return f"- {label} 探针 ΔC: {fmt_ci(x)} (n={(x or {}).get('n')})"
    gl = led["generations"]
    L = [f"# 证据账本（脚本维护；全部代 = 第 {compress(gl['all'])} 代；最近 2 代 = 第 {compress(gl['last_2'])} 代；"
         f"当前第 {gl['current']} 代）", "",
         "指标: 探针 ΔC（点；48 道筛查题 × 2 样本，对照当前模型零 adapter 的同种子样本；组区间 = 对组内卡点估计的 "
         "cluster bootstrap，95%；单卡组 = 该卡自身区间）。早期代的卡记为 <名字>@g<代>。", "",
         line("全部代编辑者候选", s["editor_all"]), line("最近 2 代编辑者候选", s["editor_last2"]),
         line("当前代编辑者候选", s["editor_current"]), "",
         "## 编辑类型 × 实际改动的层 × 模块", "| 组 | 编辑类型 | 层 | 模块 | n | 探针 ΔC [95%] | 卡 |",
         "|---|---|---|---|---|---|---|"]
    for r in led["by_edit"]:
        L.append(f"| {r['id']} | {r['edit_type']} | {r['layers']} | {r['module']} | {r['n']} | {fmt_ci(r)} | "
                 f"{', '.join(r['cards'])} |")
    L += ["", "## 流程特征（编辑者候选）", "| 组 | 特征 | 取值 | n | 探针 ΔC [95%] | 卡 |", "|---|---|---|---|---|---|"]
    for r in led["by_process"]:
        L.append(f"| {r['id']} | {r['feature']} | {r['value']} | {r['n']} | {fmt_ci(r)} | {', '.join(r['cards'])} |")
    return "\n".join(L)


# ---------------------------------------------------------------- id scan
def _ids_of(x) -> list:
    if isinstance(x, dict):
        return list(x.get("ids") or [])
    return list(x or [])


def forbidden_ids(cp, gp, mock: bool) -> list:
    """Ids that must never appear on a card: every gate-fold id on disk (H_g and V_g of every generation, i.e. the
    fold of each generation) and the final role (rse.rchain.roles.final; skipped in mock runs without item lists)."""
    out = set()
    for gd in sorted(Path(cp.gens).glob("g[0-9][0-9]")):
        fr = _json(gd / "frozen.json") or {}
        out |= set(_ids_of(fr.get("H"))) | set(_ids_of(fr.get("V")))
    dom = getattr(cp, "domain", None) or (_lock_core(cp).get("domain"))
    try:
        from rse.rchain import roles as RO
        out |= set(RO.final(dom)["ids"])
        if dom == "math":
            from rse.rchain import bench as BE
            out |= set(BE.all_ids(mock))
    except (ImportError, SystemExit, KeyError, AttributeError, TypeError):
        if not mock:
            raise
    return sorted(out)


def _lock_core(cp) -> dict:
    try:
        from rse import runlock as RL
        return RL.load(cp.root)["core"]
    except SystemExit:
        return {}


def scan_ids(text: str, ids: list) -> list:
    """Forbidden ids found in text: exact id or its part after the namespace ('dapo/<uuid>' -> the uuid), and any
    LiveCodeBench-looking id ('lcb/...'). Returns at most 3 hits, as roles of the hit (never the id itself)."""
    hits = []
    if LCB_ID.search(text):
        hits.append("a LiveCodeBench id")
    for i in ids:
        tail = str(i).split("/", 1)[-1]
        if str(i) in text or (len(tail) >= 8 and tail in text):
            hits.append("a held-out id")
            break
    return hits


# ---------------------------------------------------------------- build
def build(cp, gp, *, n_boot: int = C.N_BOOT, mock: bool, dom=None) -> dict:
    """Cards + cumulative ledger of generation gp.g into gp.cards (module doc). dom: the generation's RchainDomain
    (fold G_g) for the gate records; default rse.rchain.roles.RchainDomain(domain, 'fold:<g>')."""
    g = int(gp.g)
    cj = _json(gp.candidates)
    if cj is None:
        raise SystemExit(f"rse.rchain.cards: {gp.candidates} missing (the sessions step collects it)")
    from rse.rchain import seeds as SD
    all_rows = SD.all_rows(gp)
    filt = _sealed(gp.filter) or {}
    ranked = {r["name"]: r for r in filt.get("ranked") or []}
    elig = [r["name"] for r in filt.get("ranked") or [] if r.get("eligible")]
    top = list(filt.get("top") or [])
    rand_of = dict(filt.get("randoms") or {})
    in_gate = set(top) | {rand_of[t] for t in top if rand_of.get(t)}
    probes = load_probes(gp.probe)
    gate_rec = _sealed(gp.gate_record) or {}
    accepted = gate_rec.get("accepted")
    gnums = {}
    if gate_rec and not gate_rec.get("skipped"):
        if dom is None:
            from rse.rchain import roles as RO
            dom = RO.RchainDomain(getattr(cp, "domain", None) or _lock_core(cp).get("domain"), f"fold:{g}",
                                  model_path=None, mock=mock)
        gnums = gate_numbers(gp, dom, n_boot)
    cards = []
    for row in all_rows:
        name = row["name"]
        fr = ranked.get(name)
        ps = thread_probes(probes, row.get("thread"), name) if row["kind"] in ("editor", "seed") else []
        pn = None
        if row["kind"] in ("editor", "seed") and fr and fr.get("probe_pid"):
            ip = Path(gp.probe) / "results" / f"{fr['probe_pid']}.items.json"
            if ip.exists():
                pn = probe_numbers(json.loads(ip.read_text())["items"], n_boot, PROBE_IDX_SEED + g)
        rank = elig.index(name) + 1 if name in elig else None
        if fr is None and row["kind"] == "random":
            src = ranked.get(row.get("paired_with") or "")
            fr = None if src is None else {"eligible": src.get("eligible"), "why": "random of " + src["name"],
                                           "guard_reject": src.get("random_guard_reject")}
        # gate fields ONLY for the pre-frozen top-K whitelist (and its randoms): extra gate scores (gate_all, a fork's
        # joint gate) are analysis records the continuing chain never reads (review round 2, item 3)
        cards.append(card(row, g, pn, ps, fr, rank, gnums.get(name) if name in in_gate else None, name in in_gate,
                          accepted))
    earlier = {}
    for k in range(1, g):
        ec = _json(cp.gen(k).cards / "cards.json")
        if ec:
            earlier[k] = ec
    led = ledger(cards, g, earlier, n_boot)
    aa = (gate_rec or {}).get("aa_noise")
    led["gate_aa_noise"] = None if not aa else {
        "zT_vs_zC_dC": aa["zT_vs_zC"]["dC"], "zero_vs_zero_would_accept": aa["zero_vs_zero_would_accept"],
        "note": "A/A noise diagnostic of this gate (zero vs zero; not a false-accept rate): never used for selection"}
    text = "\n\n".join(render(c) for c in cards)
    ltext = render_ledger(led)
    if aa:
        d = aa["zT_vs_zC"]["dC"]
        ltext += (f"\n\nGate A/A noise diagnostic (zero adapter vs zero adapter, 8 vs 8 samples per H item): dC_H "
                  f"{d['point']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]; the lenient rule would accept it: "
                  f"{'yes' if aa['zero_vs_zero_would_accept'] else 'no'}")
    blob = json.dumps(cards, ensure_ascii=False) + json.dumps(led, ensure_ascii=False) + text + ltext
    hits = scan_ids(blob, forbidden_ids(cp, gp, mock))
    if hits:
        raise SystemExit(f"rse.rchain.cards: the cards would contain {hits}: refused (nothing written)")
    out = Path(gp.cards)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cards.json").write_text(json.dumps(cards, indent=1, ensure_ascii=False))
    (out / "cards.md").write_text(text + "\n")
    (out / "ledger.json").write_text(json.dumps(led, indent=1, ensure_ascii=False))
    (out / "ledger.md").write_text(ltext + "\n")
    return {"cards": cards, "ledger": led}


# ---------------------------------------------------------------- CLI (debug: cards + notes of one generation)
def _cmd(a) -> int:
    from rse.rchain import cli as CL
    from rse.rchain import notes as NT
    cp = CL.chain_paths(a)
    gp = cp.gen(int(a.g))
    r = build(cp, gp, n_boot=int(a.n_boot), mock=a.mock)
    out = {"cards": len(r["cards"]), "by_edit": len(r["ledger"]["by_edit"]),
           "by_process": len(r["ledger"]["by_process"])}
    if a.notes:
        mr = _json(gp.model_record) or {}
        wp = mr.get("path") or a.writer_model
        if not wp and not a.mock:
            raise SystemExit("rse.rchain cards: no model.json path; pass --writer-model")
        gpus = [int(x) for x in str(a.gpus).split(",") if x.strip()]
        out["notes"] = NT.write(cp, gp, writer_model_path=wp, gpu=gpus[0], mock=a.mock)
    print(json.dumps(out, ensure_ascii=False, default=str))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    from rse.rchain import config as K
    p = sub.add_parser("cards", help="debug: build the cards (and with --notes the notes) of generation --g")
    CL.add_common(p, gpu=True)
    p.add_argument("--g", type=int, required=True)
    p.add_argument("--n-boot", type=int, default=K.N_BOOT)
    p.add_argument("--notes", action="store_true")
    p.add_argument("--writer-model", default=None)
    p.set_defaults(func=_cmd)
