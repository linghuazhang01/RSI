"""How many selection-set traces B5's coarse stage needs (2026-12-03, CPU only): for every candidate the run scored, its
per-trace KL (gen_XX/evals/<cid>/kl.jsonl); for each subset size n, random n-trace subsets of the selection set,
Spearman correlation between the candidates' subset mean and their full 256-trace mean.

    python -I edit_code/extra/subset_rank_check.py --run-dir experiment_records/<run> [--sizes 8,16,32,64] [--draws 200]
    -> markdown on stdout and <run>/extra/subset_rank_check.json

Rule used by the plan: the smallest n whose median Spearman is >= 0.8 (and 5th percentile >= 0.6) is the coarse size;
also reported on the close candidates only (within 5% of the best full KL), where the coarse stage has to rank.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path


def spearman(x, y):
    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--sizes", default="8,16,32,64")
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    cands = {}
    for f in sorted(run.glob("gen_[0-9][0-9]/evals/*/kl.jsonl")):
        recs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        cands[f"{f.parent.parent.parent.name}/{f.parent.name}"] = {f"{r.get('ds')}:{r['id']}": float(r["kl"])
                                                                     for r in recs}
    if len(cands) < 5:
        raise SystemExit(f"only {len(cands)} candidates with per-trace KL under {run}/gen_*/evals/")
    common = sorted(set.intersection(*[set(v) for v in cands.values()]))
    names = sorted(cands)
    full = [statistics.mean(cands[n][t] for t in common) for n in names]
    best = min(full)
    close = [i for i, v in enumerate(full) if v <= best * 1.05]
    rng = random.Random(0)
    res = {"n_candidates": len(names), "n_traces": len(common), "n_close": len(close), "sizes": {}}
    md = [f"# Coarse-stage size check ({len(names)} candidates, {len(common)} traces; {len(close)} within 5% of the "
          "best)", "", "| traces | median rho (all) | 5th pct (all) | median rho (close) | 5th pct (close) |",
          "|---|---|---|---|---|"]
    for n in [int(s) for s in a.sizes.split(",")]:
        ra, rc = [], []
        for _ in range(a.draws):
            sub = rng.sample(common, min(n, len(common)))
            m = [statistics.mean(cands[x][t] for t in sub) for x in names]
            ra.append(spearman(m, full))
            if len(close) >= 3:
                rc.append(spearman([m[i] for i in close], [full[i] for i in close]))
        q = lambda v, p: sorted(v)[int(p * (len(v) - 1))] if v else float("nan")
        res["sizes"][n] = {"median_all": statistics.median(ra), "p5_all": q(ra, 0.05),
                           "median_close": statistics.median(rc) if rc else None, "p5_close": q(rc, 0.05)}
        s = res["sizes"][n]
        md.append(f"| {n} | {s['median_all']:.3f} | {s['p5_all']:.3f} | "
                  + (f"{s['median_close']:.3f} | {s['p5_close']:.3f} |" if rc else "n/a | n/a |"))
    ok = [n for n, s in res["sizes"].items() if s["median_all"] >= 0.8 and s["p5_all"] >= 0.6]
    res["coarse_traces"] = min(ok) if ok else None
    md += ["", f"Coarse size by the rule (median >= 0.8, 5th pct >= 0.6): "
           + (f"{res['coarse_traces']} traces" if ok else "none of the sizes: use 64 or more")]
    (run / "extra").mkdir(exist_ok=True)
    (run / "extra" / "subset_rank_check.json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
