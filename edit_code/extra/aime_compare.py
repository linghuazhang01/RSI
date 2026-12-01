"""Accuracy table with uncertainty from per-problem sample scores (CPU only).

    python -I edit_code/extra/aime_compare.py --ref selfquant=eval/results/aime_selfquant_gen5 \
        gptq=eval/results/aime_gptq bf16=eval/results/aime_bf16 [--tasks aime24,aime25] [--boot 10000]

Each directory holds <task>.jsonl as written by eval/run_eval.py (one line per problem with "id" and "sample_scores",
a list of 0/1 per sample; "scores" or "score" lists are accepted too). The first model is the reference: every other
model gets its avg@n difference to it with a 95% hierarchical bootstrap CI (problems resampled, then samples within
each problem), per task and on all problems together, and the share of bootstrap draws in which it is below the
reference.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load(d: Path, task: str) -> dict[str, list[float]]:
    p = d / f"{task}.jsonl"
    if not p.exists():
        raise SystemExit(f"{p} not found")
    out = {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s = r.get("sample_scores") or r.get("scores")
        if s is None:
            s = r.get("score")
        if not isinstance(s, list):
            s = [s]
        out[str(r.get("id", r.get("prompt_id")))] = [float(x or 0) for x in s]
    return out


def avg(m: dict[str, list[float]], ids) -> float:
    return sum(sum(m[i]) / len(m[i]) for i in ids) / len(ids)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", nargs="+", required=True, help="name=dir ... (the first one is the reference)")
    ap.add_argument("--tasks", default="aime24,aime25")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args(argv)
    models = [(x.split("=", 1)[0], Path(x.split("=", 1)[1])) for x in a.ref]
    tasks = a.tasks.split(",")
    data = {name: {t: load(d, t) for t in tasks} for name, d in models}
    ref = models[0][0]
    rng = random.Random(0)
    print(f"{'model':16s} " + " ".join(f"{t:>8s}" for t in tasks) + f" {'all':>8s}   diff vs {ref} (95% CI) [P(below)]")
    for name, _ in models:
        cells = []
        for t in tasks:
            ids = sorted(set(data[name][t]) & set(data[ref][t]))
            cells.append(100 * avg(data[name][t], ids))
        allids = [(t, i) for t in tasks for i in sorted(set(data[name][t]) & set(data[ref][t]))]
        tot = 100 * sum(sum(data[name][t][i]) / len(data[name][t][i]) for t, i in allids) / len(allids)
        line = f"{name:16s} " + " ".join(f"{c:8.2f}" for c in cells) + f" {tot:8.2f}"
        if name != ref:
            diffs = []
            for _ in range(a.boot):
                sm = sr = 0.0
                for _k in range(len(allids)):
                    t, i = allids[rng.randrange(len(allids))]
                    xm, xr = data[name][t][i], data[ref][t][i]
                    sm += sum(xm[rng.randrange(len(xm))] for _ in xm) / len(xm)
                    sr += sum(xr[rng.randrange(len(xr))] for _ in xr) / len(xr)
                diffs.append(100 * (sm - sr) / len(allids))
            diffs.sort()
            est = tot - 100 * sum(sum(data[ref][t][i]) / len(data[ref][t][i]) for t, i in allids) / len(allids)
            below = sum(1 for x in diffs if x < 0) / len(diffs)
            line += (f"   {est:+.2f} [{diffs[int(0.025 * a.boot)]:+.2f}, {diffs[int(0.975 * a.boot) - 1]:+.2f}]"
                     f" [{below:.2f}]")
        print(line)


if __name__ == "__main__":
    main()
