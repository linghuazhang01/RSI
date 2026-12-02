"""The final picks of every method, re-scored in fresh evaluations (2026-12-02). A search's recorded KL is the lowest
of its noisy evaluations, so it is biased low (E1: the run's final incumbent re-scored at +0.25%, Q_0 exactly); the
paper's comparison uses these re-scores, the same number of times for every method, in the same batches.

    python -I edit_code/extra/rescore.py picks --run-dir experiment_records/<run>     # -> <run>/extra/configs/picks/ (+ picks_index.json)
    (score_configs.py --name rescore_r1 .. rescore_rN --configs <run>/extra/configs/picks)
    python -I edit_code/extra/rescore.py summary --run-dir experiment_records/<run>   # markdown on stdout

Picks: Q_0; SelfQuant's incumbent after generation 5 (41 evaluations) and after the last generation; solver_default;
evo and tool_random (the searches from Q_0) after generation 5 and after the run's last generation.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def rj(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def gens_of(run: Path) -> int:
    return sum(1 for d in run.glob("gen_[0-9][0-9]") if (d / "incumbent.json").exists())


def picks(run: Path) -> list[dict]:
    """[{name, method, evals, recorded, config}] of the configs to re-score."""
    X = run / "extra"
    n = gens_of(run)
    out = []
    q0 = rj(run / "baseline/q0/record.json") or {}
    if q0.get("config"):
        out.append({"name": "q0_uniform_gptq", "method": "uniform GPTQ (Q_0)", "evals": 1, "recorded": q0.get("kl"),
                    "config": q0["config"]})
    for g in sorted({5, n}):
        inc = rj(run / f"gen_{g:02d}/incumbent.json")
        if g <= n and inc and inc.get("config"):
            out.append({"name": f"selfquant_gen{g:02d}", "method": "SelfQuant", "evals": 1 + 8 * g,
                        "recorded": inc.get("kl"), "config": inc["config"], "cid": inc.get("cid")})
    sd = rj(X / "configs/packed/solver_default.json")
    if sd:
        e1 = {r["cid"]: r for r in (rj(X / "e1_main/scores.json") or {}).get("rows", [])}
        out.append({"name": "solver_default", "method": "solver_default", "evals": 1,
                    "recorded": (e1.get("solver_default") or {}).get("kl"), "config": sd})
    for d, lab, short in (("e2_evo_q0_s0", "evo", "evo"), ("e2_toolrand_q0_s0", "tool_random", "toolrand")):
        for g in sorted({5, n}):
            b = rj(X / d / f"best_gen{g:02d}.json")
            if b and b.get("config"):
                out.append({"name": f"{short}_gen{g:02d}", "method": lab, "evals": 1 + 8 * g, "recorded": b.get("kl"),
                            "config": b["config"]})
    return out


def boot_rel(a: dict, b: dict, n: int = 5000, seed: int = 0):
    keys = sorted(set(a) & set(b))
    xa, xb = [a[k] for k in keys], [b[k] for k in keys]
    rng = random.Random(seed)
    m = len(keys)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        s = sum(xb[i] for i in idx)
        vals.append(sum(xa[i] for i in idx) / s - 1 if s > 0 else 0.0)
    vals.sort()
    return sum(xa) / sum(xb) - 1, vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def summary(run: Path) -> str:
    X = run / "extra"
    idx = rj(X / "configs/picks_index.json")
    if not idx:
        raise SystemExit("no picks (run `rescore.py picks` first)")
    reps = sorted(X.glob("rescore_r*/scores.json"), key=lambda p: int(p.parent.name.split("_r")[-1]))
    if not reps:
        raise SystemExit("no rescore_r*/scores.json yet")
    kl = {p["name"]: [] for p in idx}           # name -> [KL per repeat]
    tr = {p["name"]: {} for p in idx}           # name -> trace -> [KL per repeat]
    for sp in reps:
        rows = {r["cid"]: r for r in rj(sp)["rows"]}
        for p in idx:
            r = rows.get(p["name"])
            if not r or r.get("kl") is None:
                continue
            kl[p["name"]].append(r["kl"])
            for x in jl(Path(r["records"])) if r.get("records") else []:
                tr[p["name"]].setdefault(f"{x.get('ds')}:{x['id']}", []).append(float(x["kl"]))
    avg = {n: {k: statistics.mean(v) for k, v in t.items()} for n, t in tr.items()}
    q0n = "q0_uniform_gptq"
    q0m = statistics.mean(kl[q0n]) if kl.get(q0n) else None
    f = lambda x: "n/a" if x is None else f"{x:.6f}"
    md = ["# Final picks re-scored", "",
          f"{len(reps)} fresh evaluations of each pick (rescore_r1..r{len(reps)}: new output dirs, so nothing is read from a "
          "cache), all in the same batches, on the run's KL set, budget and packed format. Recorded = the KL the "
          "search that picked it measured (the lowest of its evaluations, so biased low).", "",
          "| pick | method | KL evals | recorded | re-scored mean ± sd | recorded - mean | vs Q_0 (mean, paired 95% CI) |",
          "|---|---|---|---|---|---|---|"]
    rows = []
    for p in idx:
        ks = kl[p["name"]]
        m = statistics.mean(ks) if ks else None
        s = statistics.stdev(ks) if len(ks) > 1 else 0.0
        ci = boot_rel(avg[p["name"]], avg[q0n]) if (p["name"] != q0n and avg.get(q0n) and avg[p["name"]]) else None
        rows.append({**{k: p[k] for k in ("name", "method", "evals", "recorded")}, "rescored": ks, "mean": m, "sd": s,
                     "vs_q0": ci})
        md.append(f"| {p['name']} | {p['method']} | {p['evals']} | {f(p['recorded'])} | "
                  + (f"{m:.6f} ± {s:.6f}" if m is not None else "n/a") + " | "
                  + (f"{100 * (p['recorded'] - m) / m:+.2f}%" if m and p.get("recorded") is not None else "") + " | "
                  + (f"{100 * ci[0]:+.2f}% [{100 * ci[1]:+.2f}%, {100 * ci[2]:+.2f}%]" if ci else "") + " |")
    md.append("")
    by = {r["name"]: r for r in rows}
    md.append("Matched evaluation counts (re-scored means; paired over traces, repeats averaged):")
    md.append("")
    for g in sorted({int(n[-2:]) for n in by if n.startswith("selfquant_gen")}):
        sq = by.get(f"selfquant_gen{g:02d}")
        for short, lab in (("evo", "evo"), ("toolrand", "tool_random")):
            b = by.get(f"{short}_gen{g:02d}")
            if not sq or not b or not avg[sq["name"]] or not avg[b["name"]]:
                continue
            e, lo, hi = boot_rel(avg[sq["name"]], avg[b["name"]])
            md.append(f"- {1 + 8 * g} evaluations: SelfQuant {f(sq['mean'])} vs {lab} {f(b['mean'])}: SelfQuant vs {lab} "
                      f"{100 * e:+.2f}% [{100 * lo:+.2f}%, {100 * hi:+.2f}%]"
                      + ("" if hi < 0 else ("  (CI includes 0: not distinguishable)" if lo <= 0 else "  (baseline lower)")))
    sd = by.get("solver_default")
    fin = max((r for r in rows if r["name"].startswith("selfquant_gen")), key=lambda r: r["evals"], default=None)
    if sd and fin and avg[sd["name"]] and avg[fin["name"]]:
        e, lo, hi = boot_rel(avg[fin["name"]], avg[sd["name"]])
        md.append(f"- solver_default (1 evaluation): {f(sd['mean'])}; SelfQuant final vs solver_default {100 * e:+.2f}% "
                  f"[{100 * lo:+.2f}%, {100 * hi:+.2f}%]")
    md.append("")
    if q0m is not None:
        md.append(f"Q_0 re-scored: {', '.join(f(x) for x in kl[q0n])} (run's record {f(by[q0n]['recorded'])}).")
    (X / "rescore_summary.json").write_text(json.dumps(rows, indent=1))
    return "\n".join(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["picks", "summary"])
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    run = Path(a.run_dir).resolve()
    if a.cmd == "picks":
        from edit_code.extra._ctx import write_config
        d = run / "extra" / "configs" / "picks"
        if d.exists():
            for p in d.glob("*.json"):
                p.unlink()
        ps = picks(run)
        for p in ps:
            write_config(d / f"{p['name']}.json", p["config"])
        write_config(d.parent / "picks_index.json", [{k: v for k, v in p.items() if k != "config"} for p in ps])
        for p in ps:
            print(f"  {p['name']:20s} {p['method']:20s} {p['evals']:3d} evals  recorded {p['recorded']}")
        missing = [m for m in ("evo", "tool_random") if not any(p["method"] == m for p in ps)]
        if missing:
            print(f"[rescore] no picks of {missing}: run run_e2.sh first (the searches from Q_0)")
    else:
        print(summary(run))


if __name__ == "__main__":
    main()
