"""Analysis of a finished Paper A run, CPU only (no GPU, no model): everything the paper can say from the files the
run already wrote.

    python -I edit_code/extra/analyze_run.py --run-dir experiment_records/<run> [--solver-scores <scores.json>]
    -> <run>/extra/analysis/report.md and report.json

1. KL trajectory with 95% paired-bootstrap CIs over the 256 traces (each generation's incumbent vs uniform GPTQ Q_0).
2. Selection bias: the acceptance rule replayed on a random half of the traces, the final pick scored on the other
   half (200 random splits): the improvement over Q_0 on traces nothing was selected on. Also the rank agreement
   (Spearman) of all candidates between the two halves.
3. The final configuration: bits per group type and layer quarter (parameter-weighted), bit histogram, quantizers,
   group sizes; agreement with solve_allocation's default answer (the tools without the model).
4. Prompt overlap: how much of each candidate matches the example allocation in the editor prompt's note example
   (down 0-3 and v 40-47 at 8 bit, gate_up 20-35 at 3 bit), how many groups sit at uniform W4 g128 GPTQ, and how
   much it follows llama.cpp's k-quant rule (more bits for down / v on use_more_bits layers: the first and last
   eighth and every third layer between), i.e. whether the model recites a community heuristic.
5. What the programs used: tool calls in the final programs and in the run_python exploration, per generation.
6. Cost: editor rounds, tool calls, prompt / completion tokens and wall time per generation.
7. The accepted lineage with each accepted candidate's note.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import action_space, budget_gib, load_lock, load_spec_tables  # noqa: E402

TOOLS = ["model_info", "profile_table", "profile_summary", "hessian_table", "activation_table", "group_error",
         "bytes_table", "bytes", "solve_allocation"]
EXAMPLE = {"down": (range(0, 4), 8), "v": (range(40, 48), 8), "gate_up": (range(20, 36), 3)}


def kquant_layers(n: int) -> set[int]:
    """llama.cpp use_more_bits(i, n) (src/llama-quant.cpp): the layers whose attn_v / ffn_down get more bits."""
    return {i for i in range(n) if i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2}


def jl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def rj(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def per_trace(path: Path) -> dict[str, float]:
    return {f"{r.get('ds')}:{r['id']}": float(r["kl"]) for r in jl(path)}


def boot_rel(a: dict, b: dict, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """(mean(a)/mean(b) - 1, 2.5%, 97.5%) paired over the common traces."""
    keys = sorted(set(a) & set(b))
    xa, xb = [a[k] for k in keys], [b[k] for k in keys]
    rng = random.Random(seed)
    m = len(keys)
    est = sum(xa) / sum(xb) - 1
    vals = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        sb = sum(xb[i] for i in idx)
        vals.append(sum(xa[i] for i in idx) / sb - 1 if sb > 0 else 0.0)
    vals.sort()
    return est, vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = k
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args(argv)

    from edit_code.allocation import _units, solve_allocation
    from edit_code.quant import schema, sizes
    run = Path(a.run_dir).resolve()
    lk = load_lock(run)
    cfg = lk["paper_cfg"]
    space = action_space(cfg)
    spec, tables = load_spec_tables(run)
    bud = budget_gib(run)
    out_dir = run / "extra" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep: dict = {"run": str(run), "budget_gib": bud}
    md = [f"# Analysis of {run.name}", "", f"Budget {bud:.4f} GiB.", ""]

    # ------------------------------------------------------------------ candidates and per-trace KL
    q0 = per_trace(run / "baseline" / "q0" / "evals" / "q0" / "kl.jsonl")
    gens = sorted(int(d.name.split("_")[1]) for d in run.glob("gen_[0-9][0-9]") if (d / "candidates.jsonl").exists())
    cands = {}          # cid -> {gen, config, kl, traces, note, valid}
    for g in gens:
        gd = run / f"gen_{g:02d}"
        gate = rj(gd / "gate.json", {}) or {}
        gate = gate.get("entries", gate) if isinstance(gate, dict) else {}
        for c in jl(gd / "candidates.jsonl"):
            art = c.get("artifact") or {}
            tr = per_trace(gd / "evals" / c["cid"] / "kl.jsonl")
            cands[c["cid"]] = {"gen": g, "config": art.get("config"), "kl": (sum(tr.values()) / len(tr)) if tr else None,
                               "traces": tr, "note": art.get("note"), "error": c.get("error"), "cost": c.get("cost"),
                               "hash": art.get("config_hash")}
    inc_chain = []
    for g in gens:
        acc = rj(run / f"gen_{g:02d}" / "accepted.json", {}) or {}
        inc = rj(run / f"gen_{g:02d}" / "incumbent.json", {}) or {}
        inc_chain.append({"gen": g, "accepted": bool(acc.get("accepted")), "cid": inc.get("cid"), "kl": inc.get("kl")})

    # 1. KL trajectory with CIs
    md += ["## 1. KL trajectory (paired bootstrap over traces, vs uniform GPTQ Q_0)", "",
           "| gen | incumbent | KL | vs Q_0 | 95% CI | valid |", "|---|---|---|---|---|---|"]
    q0kl = sum(q0.values()) / len(q0) if q0 else None
    rep["q0_kl"] = q0kl
    rows = []
    for ic in inc_chain:
        c = cands.get(ic["cid"]) or {}
        valid = sum(1 for x in cands.values() if x["gen"] == ic["gen"] and x["kl"] is not None)
        n = sum(1 for x in cands.values() if x["gen"] == ic["gen"])
        if c.get("traces") and q0:
            est, lo, hi = boot_rel(c["traces"], q0, a.boot)
            rows.append({"gen": ic["gen"], "cid": ic["cid"], "kl": c["kl"], "rel_vs_q0": est, "ci": [lo, hi],
                         "valid": valid, "n": n})
            md.append(f"| {ic['gen']} | {ic['cid']} | {c['kl']:.6f} | {100 * est:+.1f}% | "
                      f"[{100 * lo:+.1f}%, {100 * hi:+.1f}%] | {valid}/{n} |")
    if q0kl:
        md.append(f"| ref | uniform GPTQ (Q_0) | {q0kl:.6f} | | | |")
    rep["trajectory"] = rows
    md.append("")

    # 2. selection bias: replay the acceptance rule on half the traces, score the pick on the other half
    keys = sorted(set(q0))
    scored = [c for c in cands.values() if c["traces"] and set(c["traces"]) >= set(keys)]
    if scored and keys:
        rng = random.Random(1)
        gains, rhos = [], []
        for _ in range(a.splits):
            ks = keys[:]
            rng.shuffle(ks)
            A, B = ks[: len(ks) // 2], ks[len(ks) // 2:]

            def m(c, part):
                return sum(c["traces"][k] for k in part) / len(part)
            inc = None
            for g in gens:            # loop.start bf16: gen 1 accepts its lowest; later gens must beat the incumbent
                pool = [c for c in scored if c["gen"] == g]
                if not pool:
                    continue
                best = min(pool, key=lambda c: m(c, A))
                if inc is None or m(best, A) < m(inc, A):
                    inc = best
            q0B = sum(q0[k] for k in B) / len(B)
            gains.append(m(inc, B) / q0B - 1)
            rhos.append(spearman([m(c, A) for c in scored], [m(c, B) for c in scored]))
        gains.sort()
        rep["split_half"] = {"splits": a.splits, "final_vs_q0_on_unseen_half_mean": statistics.mean(gains),
                             "p05": gains[int(0.05 * len(gains))], "p95": gains[int(0.95 * len(gains)) - 1],
                             "spearman_candidates_mean": statistics.mean(rhos), "n_candidates": len(scored)}
        s = rep["split_half"]
        md += ["## 2. Selection bias (split-half replay)", "",
               f"Acceptance replayed on a random half of the {len(keys)} traces, the final pick scored on the other "
               f"half ({a.splits} splits): KL vs Q_0 on the unseen half {100 * s['final_vs_q0_on_unseen_half_mean']:+.1f}% "
               f"(5-95%: {100 * s['p05']:+.1f}% .. {100 * s['p95']:+.1f}%). Rank agreement of all "
               f"{len(scored)} scored candidates between halves: Spearman {s['spearman_candidates_mean']:.3f}.", ""]

    # 3. final configuration
    final = next((cands[ic["cid"]] for ic in reversed(inc_chain) if ic["cid"] in cands), None)
    params = {k: sum(mm.numel for mm in ms) for k, ms in spec.groups().items()}
    tot = sum(params.values())

    def breakdown(config):
        norm = schema.normalize(config, spec, space)
        by_type, by_q, hist = defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0.0, 0]), Counter()
        quant, gsz = Counter(), Counter()
        L = spec.num_layers
        for k, s in norm["groups"].items():
            layer, grp = int(k.split(".")[0]), k.split(".", 1)[1]
            b = int(s["bits"])
            by_type[grp][0] += b * params[k]
            by_type[grp][1] += params[k]
            qq = f"L{4 * layer // L * L // 4}-{(4 * layer // L + 1) * L // 4 - 1}"
            by_q[qq][0] += b * params[k]
            by_q[qq][1] += params[k]
            hist[b] += params[k]
            if b < 16:
                quant[s.get("quantizer")] += params[k]
                gsz[s.get("group_size")] += params[k]
        return norm, ({g: v[0] / v[1] for g, v in by_type.items()}, {g: v[0] / v[1] for g, v in sorted(by_q.items())},
                      {b: v / tot for b, v in sorted(hist.items())}, {q: v / tot for q, v in quant.items()},
                      {g: v / tot for g, v in gsz.items()})
    solver = solve_allocation(spec, tables.get("profile") or [], bud, quantizer="gptq", embed="bf16", lm_head="bf16",
                              gs_factor=(cfg.get("solver") or {}).get("group_size_factor"), action_space=space)
    if final and final["config"]:
        nf, (bt, bq, hist, qs, gs) = breakdown(final["config"])
        ns, (sbt, _sbq, shist, _sq, _sg) = breakdown(solver)
        units = _units(spec, bool(space.get("packed")))
        same = sum(1 for u in units if nf["groups"][u[0]]["bits"] == ns["groups"][u[0]]["bits"])
        fb = sizes.config_bytes(nf, spec)
        rep["final"] = {"cid": [ic["cid"] for ic in inc_chain][-1], "gib": fb["gib"],
                        "linear_avg_bits": fb["linear_avg_bits"], "bits_by_type": bt, "bits_by_quarter": bq,
                        "bit_hist_param_frac": hist, "quantizer_frac": qs, "group_size_frac": gs,
                        "solver_default_bits_by_type": sbt, "solver_default_hist": shist,
                        "units_same_bits_as_solver_default": same / len(units)}
        md += ["## 3. The final configuration", "",
               f"{rep['final']['cid']}: {fb['gib']:.3f} GiB, {fb['linear_avg_bits']:.3f} average bits per linear "
               f"weight.", "",
               "| group type | avg bits (final) | avg bits (solver default) |", "|---|---|---|"]
        md += [f"| {g} | {bt[g]:.2f} | {sbt.get(g, float('nan')):.2f} |" for g in sorted(bt)]
        md += ["", "Bits by layer quarter: " + ", ".join(f"{q} {v:.2f}" for q, v in bq.items()),
               "Share of linear parameters per bit width: " + ", ".join(f"{b}b {100 * v:.1f}%" for b, v in hist.items())
               + "  (solver default: " + ", ".join(f"{b}b {100 * v:.1f}%" for b, v in shist.items()) + ")",
               "Quantizers: " + ", ".join(f"{q} {100 * v:.1f}%" for q, v in qs.items()) + "; group sizes: "
               + ", ".join(f"g{g} {100 * v:.1f}%" for g, v in gs.items()),
               f"Units (group keys / tied pairs) with the same bits as solve_allocation's default answer: "
               f"{100 * same / len(units):.1f}%.", ""]

    # 4. prompt overlap
    md += ["## 4. Overlap with the prompt's example allocation and with llama.cpp's k-quant rule", "",
           "match = share of the example's groups (down 0-3 @8, v 40-47 @8, gate_up 20-35 @3) set exactly so; "
           "w4 = share of linear parameters at 4-bit GPTQ g128; kq = share of the down / v groups above 4 bits that "
           "sit on llama.cpp's use_more_bits layers (chance level: the share of those layers among the layers that "
           "have the group, shown in the header); kq hit = share of the k-quant rule's down / v groups set above 4 "
           "bits.", ""]
    kql = kquant_layers(spec.num_layers)
    kq_groups = [k for k in params if k.split(".", 1)[1] in ("down", "v")]
    chance = sum(int(k.split(".")[0]) in kql for k in kq_groups) / max(1, len(kq_groups))
    md += [f"| cid | gen | KL | match | w4 | kq (chance {100 * chance:.0f}%) | kq hit |", "|---|---|---|---|---|---|---|"]
    ov = []
    for cid, c in sorted(cands.items()):
        if not c["config"]:
            continue
        try:
            norm = schema.normalize(c["config"], spec, space)
        except Exception:  # noqa: BLE001
            continue
        hit = tot_ex = 0
        for grp, (layers, b) in EXAMPLE.items():
            for i in layers:
                k = f"{i}.{grp}"
                if k in norm["groups"]:
                    tot_ex += 1
                    hit += int(norm["groups"][k]["bits"]) == b
        w4 = sum(params[k] for k, s in norm["groups"].items() if int(s["bits"]) == 4
                 and s.get("quantizer") == "gptq" and int(s.get("group_size") or 0) == 128) / tot
        up = [k for k in kq_groups if k in norm["groups"] and int(norm["groups"][k]["bits"]) > 4]
        kq = sum(int(k.split(".")[0]) in kql for k in up) / len(up) if up else None
        rule = [k for k in kq_groups if int(k.split(".")[0]) in kql and k in norm["groups"]]
        kq_hit = sum(int(norm["groups"][k]["bits"]) > 4 for k in rule) / max(1, len(rule))
        ov.append({"cid": cid, "gen": c["gen"], "kl": c["kl"], "example_match": hit / max(1, tot_ex), "w4": w4,
                   "kquant_share": kq, "kquant_hit": kq_hit, "kquant_chance": chance})
        md.append(f"| {cid} | {c['gen']} | {c['kl'] if c['kl'] is None else round(c['kl'], 6)} | "
                  f"{100 * hit / max(1, tot_ex):.0f}% | {100 * w4:.0f}% | "
                  f"{'-' if kq is None else f'{100 * kq:.0f}%'} | {100 * kq_hit:.0f}% |")
    rep["prompt_overlap"] = ov
    md.append("")

    # 5. tools used: final programs and exploration
    prog_use, expl_use = defaultdict(Counter), defaultdict(Counter)
    for g in gens:
        gd = run / f"gen_{g:02d}"
        for p in sorted((gd / "programs").glob("*.py")):
            txt = p.read_text()
            for t in TOOLS:
                if re.search(rf"api\.{t}\s*\(", txt):
                    prog_use[g][t] += 1
        for tr in sorted((gd / "editor").glob("thread_*.jsonl")):
            for line in jl(tr):
                if line.get("role") == "tool" and line.get("name") == "run_python":
                    try:
                        calls = (json.loads(line.get("content") or "{}") or {}).get("tool_calls") or {}
                    except (json.JSONDecodeError, TypeError):
                        calls = {}
                    for t, n in calls.items():
                        expl_use[g][t] += int(n)
    rep["tools"] = {"final_programs": {g: dict(v) for g, v in prog_use.items()},
                    "exploration_calls": {g: dict(v) for g, v in expl_use.items()}}
    md += ["## 5. Tools used", "", "Final programs calling each tool (count of programs) / calls made while exploring "
           "(run_python):", "", "| gen | " + " | ".join(TOOLS) + " |", "|---|" + "---|" * len(TOOLS)]
    for g in gens:
        md.append(f"| {g} | " + " | ".join(f"{prog_use[g][t]} / {expl_use[g][t]}" for t in TOOLS) + " |")
    md.append("")

    # 6. cost
    st = rj(run / "state.json", {}) or {}
    md += ["## 6. Cost", "", "| gen | sessions | rounds | tool calls | prompt tok | completion tok | wall (h) |",
           "|---|---|---|---|---|---|---|"]
    cost = []
    prev = None
    for key in ["baseline/start_bf16", "baseline/q0"]:
        if key in st:
            prev = st[key].get("t")
            break
    for g in gens:
        gd = run / f"gen_{g:02d}"
        agg = Counter()
        n = 0
        for tr in sorted((gd / "editor").glob("thread_*.jsonl")):
            for line in jl(tr):
                if line.get("final"):
                    n += 1
                    s = line.get("stats") or {}
                    for k in ("rounds", "tool_calls", "prompt_tokens", "completion_tokens"):
                        agg[k] += int(s.get(k) or 0)
        t = (st.get(f"gen{g:02d}/done") or {}).get("t")
        wall = None
        if t and prev:
            wall = (datetime.fromisoformat(t) - datetime.fromisoformat(prev)).total_seconds() / 3600
        prev = t or prev
        cost.append(dict(agg, gen=g, sessions=n, wall_h=wall))
        md.append(f"| {g} | {n} | {agg['rounds']} | {agg['tool_calls']} | {agg['prompt_tokens']:,} | "
                  f"{agg['completion_tokens']:,} | {'' if wall is None else f'{wall:.2f}'} |")
    rep["cost"] = cost
    md.append("")

    # 7. lineage
    md += ["## 7. Accepted lineage", ""]
    for ic in inc_chain:
        c = cands.get(ic["cid"]) or {}
        flag = "accepted" if ic["accepted"] else "kept"
        md.append(f"- gen {ic['gen']} ({flag}): {ic['cid']}, KL {ic['kl']}. Note: {(c.get('note') or '').strip()[:600]}")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")
    (out_dir / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print("\n".join(md))
    print(f"\n[analyze] wrote {out_dir / 'report.md'} and report.json")


if __name__ == "__main__":
    main()
