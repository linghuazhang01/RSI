"""E2 summary (markdown on stdout): the incumbent KL after each generation for SelfQuant (the run) and the search
baselines, and the comparison at matched evaluation counts.

    python -I edit_code/extra/e2_summary.py --run-dir experiment_records/<run>

Main table: the searches that start from Q_0 (e2_evo_q0_s0, e2_toolrand_q0_s0). The first E2 searches, which
started from solver_default (e2_evo_s0, e2_toolrand_s0), are listed below as the start-point ablation when present.
Generation 0 differs by design and the table says so: the run started from BF16 (loop.start bf16; Q_0 was scored as
a reference row, not as an incumbent), the searches from their start config, scored as their first evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MAIN = [("e2_evo_q0_s0", "evo"), ("e2_toolrand_q0_s0", "tool_random")]
ABLATION = [("e2_evo_s0", "evo"), ("e2_toolrand_s0", "tool_random")]


def rj(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    run = Path(a.run_dir).resolve()
    X = run / "extra"
    q0 = rj(run / "baseline/q0/record.json")["kl"]
    traj = []
    for d in sorted(run.glob("gen_[0-9][0-9]")):
        inc = rj(d / "incumbent.json")
        if inc and inc.get("kl") is not None:
            traj.append(inc["kl"])
    f = lambda x: "" if x is None else f"{x:.6f}"
    rel = lambda x, ref: "n/a" if x is None or not ref else f"{100 * (x - ref) / ref:+.2f}%"

    def load(name):
        s = rj(X / name / "search.json")
        return None if s is None else {"start": s.get("start"), "traj": {t["gen"]: t for t in s["trajectory"]}}

    def table(runs, title):
        runs = [(n, lab, load(n)) for n, lab in runs]
        runs = [(n, lab, r) for n, lab, r in runs if r]
        if not runs:
            return [f"## {title}", "", "(not run yet)", ""]
        out = [f"## {title}", ""]
        hdr = "| generation | KL evals | SelfQuant (start: BF16) | " + " | ".join(
            f"{lab} (start: {r['start']})" for _, lab, r in runs) + " |"
        out += [hdr, "|" + "---|" * (3 + len(runs))]
        gmax = max([len(traj)] + [max(r["traj"]) for _, _, r in runs])
        for g in range(0, gmax + 1):
            if g == 0:
                sq = f"BF16 (Q_0 reference {q0:.6f})"
                cells = [f"start {f(r['traj'][0]['incumbent_kl'])}" if 0 in r["traj"] else "" for _, _, r in runs]
            else:
                sq = f(traj[g - 1]) if g - 1 < len(traj) else ""
                cells = [f(r["traj"][g]["incumbent_kl"]) if g in r["traj"] else "" for _, _, r in runs]
            out.append(f"| {g} | {1 + 8 * g} | {sq} | " + " | ".join(cells) + " |")
        out.append("")
        out.append("At matched evaluation counts (incumbent after generation g; recorded KL of each search):")
        out.append("")
        for g in sorted({5, len(traj)}):
            if g < 1 or g > len(traj):
                continue
            sq = traj[g - 1]
            for n, lab, r in runs:
                if g not in r["traj"]:
                    continue
                k = r["traj"][g]["incumbent_kl"]
                out.append(f"- {1 + 8 * g} evaluations (gen {g}): {lab} {f(k)} (vs Q_0 {rel(k, q0)}) vs SelfQuant "
                           f"{f(sq)} (vs Q_0 {rel(sq, q0)}): " + ("SelfQuant lower" if sq < k else "baseline lower or equal")
                           + f"; SelfQuant vs {lab} {rel(sq, k)}")
        out.append("")
        return out

    md = ["# E2 summary", "",
          f"Q_0 {q0:.6f}; SelfQuant incumbent after each generation: {', '.join(f(x) for x in traj)}", "",
          "Recorded KLs: each is the lowest of the evaluations its search made, so it is biased low by the measurement "
          "noise; the final picks re-scored in fresh evaluations are in rescore_summary.md (run_rescore.sh).", ""]
    md += table(MAIN, "Searches from Q_0 (main comparison)")
    md += table(ABLATION, "Start-point ablation: searches from solver_default (first E2)")
    print("\n".join(md))


if __name__ == "__main__":
    main()
