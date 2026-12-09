"""Accuracy table with uncertainty from per-problem sample scores (CPU only).

    python -I edit_code/extra/aime_compare.py --ref selfquant=eval/results/aime_selfquant_gen5 \
        gptq=eval/results/aime_gptq bf16=eval/results/aime_bf16 [--tasks aime24,aime25] [--boot 10000]

Each directory holds <task>.jsonl as written by eval/run_eval.py (one line per problem with "id" and "sample_scores",
a list of 0/1 per sample; "scores" or "score" lists are accepted too). The first model is the reference: every other
model gets its avg@n difference to it with a 95% hierarchical bootstrap CI (problems resampled, then samples within
each problem), per task and on all problems together, and the share of bootstrap draws in which it is below the
reference.

2026-12-05 (F5, judge-03; S4 of plan/prereg/paper_a.json, revision_round3.md:301-307): the pre-registered test is per
data set, so every model also gets, per FAMILY (AIME24 + AIME25 pooled as one, then MATH-500, GPQA-Diamond, IFEval: 4
families), its own paired hierarchical bootstrap CI and two-sided p-value, Holm over the families.
  --write-margins F   (noise step; the reference is BF16, the second model Q_0) per family the BF16 - Q_0 gap and the
                      margin m = gap / 2 (null = descriptive only when the gap is under 1 point), the CI half-width now
                      and projected for other sample counts -> F (JSON) and the table
  --margins F         (final step; the reference is Q_0) W4 non-inferiority per family: one-sided bootstrap p of
                      'difference <= -m', Holm over the families with a margin at alpha 0.025 (one family alone = the
                      95% CI lower bound > -m); families with m = null are descriptive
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


def families(tasks: list[str]) -> dict[str, list[str]]:
    """AIME24 and AIME25 pooled into one family (S4 counts 4 data sets), every other task its own."""
    out = {}
    for t in tasks:
        out.setdefault("aime" if t.startswith("aime") else t, []).append(t)
    return out


def boot_diff(dm: dict, dr: dict, keys: list, rng: random.Random, n: int) -> list[float]:
    """Paired hierarchical bootstrap of the avg@n difference (points): problems resampled, then samples within each."""
    out = []
    for _ in range(n):
        sm = sr = 0.0
        for _k in range(len(keys)):
            t, i = keys[rng.randrange(len(keys))]
            xm, xr = dm[t][i], dr[t][i]
            sm += sum(xm[rng.randrange(len(xm))] for _ in xm) / len(xm)
            sr += sum(xr[rng.randrange(len(xr))] for _ in xr) / len(xr)
        out.append(100 * (sm - sr) / len(keys))
    return sorted(out)


def holm(ps: list[float], alpha: float) -> list[bool]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    for j, i in enumerate(order):
        if ps[i] > alpha / (len(ps) - j):
            break
        rej[i] = True
    return rej


def halfwidth(dm: dict, dr: dict, keys: list, samples: int | None = None) -> float:
    """Normal-approximation 95% CI half-width (points) of the paired difference over problems; with samples, the
    within-problem part rescaled to that many samples per problem (the between-problem part unchanged)."""
    import statistics
    d, w = [], []
    for t, i in keys:
        xm, xr = dm[t][i], dr[t][i]
        d.append(sum(xm) / len(xm) - sum(xr) / len(xr))
        vm = statistics.pvariance(xm) / len(xm) if len(xm) > 1 else 0.0
        vr = statistics.pvariance(xr) / len(xr) if len(xr) > 1 else 0.0
        w.append((vm, vr, len(xm), len(xr)))
    n = len(keys)
    vtot = statistics.pvariance(d) if n > 1 else 0.0
    vwin = sum(vm + vr for vm, vr, _, _ in w) / n
    vbet = max(0.0, vtot - vwin)
    if samples:
        vwin = sum(vm * nm / samples + vr * nr / samples for vm, vr, nm, nr in w) / n
    return 100 * 1.96 * ((vbet + vwin) / n) ** 0.5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", nargs="+", required=True, help="name=dir ... (the first one is the reference)")
    ap.add_argument("--tasks", default="aime24,aime25")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--write-margins", default=None, help="noise step: write the per-family margins (JSON)")
    ap.add_argument("--margins", default=None, help="final step: per-family margins (JSON from --write-margins)")
    ap.add_argument("--project-samples", default="1,2,4,8,16,32", help="noise step: sample counts to project")
    ap.add_argument("--superiority", default=None, help="(2026-12-09, W3 of paper_a_fix1.md) families, e.g. "
                    "aime,math500: per model 'improved' only when every one has a 95%% lower bound > 0 vs the reference "
                    "and is rejected by Holm at 0.025 over the families of --tasks")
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
            diffs = boot_diff(data[name], data[ref], allids, rng, a.boot)
            est = tot - 100 * sum(sum(data[ref][t][i]) / len(data[ref][t][i]) for t, i in allids) / len(allids)
            below = sum(1 for x in diffs if x < 0) / len(diffs)
            line += (f"   {est:+.2f} [{diffs[int(0.025 * a.boot)]:+.2f}, {diffs[int(0.975 * a.boot) - 1]:+.2f}]"
                     f" [{below:.2f}]")
        print(line)

    fams = families(tasks)
    margins = json.loads(Path(a.margins).read_text())["margins"] if a.margins else {}
    print(f"\nPer family (S4: AIME24+25 pooled; paired hierarchical bootstrap, {a.boot} draws; Holm over the families)")
    out = {"reference": ref, "families": {f: ts for f, ts in fams.items()}, "models": {}}
    for name, _ in models:
        if name == ref:
            continue
        rows = {}
        for f, ts in fams.items():
            keys = [(t, i) for t in ts for i in sorted(set(data[name][t]) & set(data[ref][t]))]
            frng = random.Random(f"{name}:{f}")
            diffs = boot_diff(data[name], data[ref], keys, frng, a.boot)
            est = 100 * sum(sum(data[name][t][i]) / len(data[name][t][i]) - sum(data[ref][t][i]) / len(data[ref][t][i])
                            for t, i in keys) / len(keys)
            n = len(diffs)
            p = min(1.0, max(2 * min(sum(1 for x in diffs if x >= 0), sum(1 for x in diffs if x <= 0)) / n, 1 / n))
            r = {"n_problems": len(keys), "est": est, "lo": diffs[int(0.025 * n)], "hi": diffs[int(0.975 * n) - 1],
                 "p_two_sided": p}
            m = margins.get(f) if margins else None
            if m is not None:
                r["margin"] = m
                r["p_noninf"] = max(sum(1 for x in diffs if x <= -m) / n, 1 / n)
            if a.superiority:      # 2026-12-09: one-sided p of 'difference <= 0', from the same draws
                r["p_sup"] = max(sum(1 for x in diffs if x <= 0) / n, 1 / n)
            rows[f] = r
        for key, alpha in (("p_two_sided", 0.05), ("p_noninf", 0.025), ("p_sup", 0.025)):
            fs = [f for f in rows if key in rows[f]]
            if fs:
                for f, rej in zip(fs, holm([rows[f][key] for f in fs], alpha)):
                    rows[f][f"holm_{key}"] = rej
        out["models"][name] = rows
        for f, r in rows.items():
            ni = ""
            if "margin" in r:
                ni = (f"; non-inferior at m={r['margin']:.2f}: {'yes' if r['holm_p_noninf'] else 'no'} "
                      f"(p={r['p_noninf']:.4f}, Holm 0.025)")
            elif margins:
                ni = "; no margin (descriptive)"
            print(f"  {name:14s} {f:13s} {r['est']:+6.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] p={r['p_two_sided']:.4f}"
                  f"{' (Holm: differs)' if r['holm_p_two_sided'] else ''}{ni}")
    if a.superiority:      # 2026-12-09: the W3 accuracy claim (paper_a_fix1.md), read conservatively: every listed
        # family has a 95% lower bound > 0 vs the reference AND its one-sided superiority p is rejected by Holm at
        # 0.025 over ALL the families of --tasks (the S4 sets); both pieces are printed
        fs = [f for f in a.superiority.split(",") if f]
        if not fs:
            raise SystemExit("--superiority needs at least one family")
        out["superiority"] = {}
        print(f"\nSuperiority over {ref} (every one of {', '.join(fs)}: 95% lower bound > 0 and Holm-rejected one-sided "
              f"p at 0.025 over the {len(fams)} families)")
        for name, rows in out["models"].items():
            miss = [f for f in fs if f not in rows]
            lo_ok = {f: rows[f]["lo"] > 0 for f in fs if f in rows}
            holm_ok = {f: bool(rows[f].get("holm_p_sup")) for f in fs if f in rows}
            ok = None if miss else all(lo_ok.values()) and all(holm_ok.values())
            out["superiority"][name] = {"improved": ok, "lower_bound_above_0": lo_ok, "holm_rejected": holm_ok,
                                        "missing": miss}
            parts = "; ".join(f"{f}: lower bound {'> 0' if lo_ok[f] else '<= 0'}, p={rows[f]['p_sup']:.4f} "
                              f"{'Holm-rejected' if holm_ok[f] else 'not rejected after Holm'}" for f in lo_ok)
            verdict = ("n/a (missing " + ", ".join(miss) + ")" if miss else
                       "improved" if ok else "not shown: report the intervals and margins (S4)")
            print(f"  {name:14s} {verdict}" + (f" ({parts})" if parts else ""))
    if a.write_margins:
        if len(models) < 2:
            raise SystemExit("--write-margins needs BF16 first and Q_0 second")
        q0 = models[1][0]
        mg, proj = {}, {}
        for f, ts in fams.items():
            keys = [(t, i) for t in ts for i in sorted(set(data[q0][t]) & set(data[ref][t]))]
            gap = -out["models"][q0][f]["est"]               # BF16 - Q_0, points
            mg[f] = round(gap / 2, 3) if gap >= 1.0 else None
            proj[f] = {"gap_bf16_minus_q0": round(gap, 3), "halfwidth_now": round(halfwidth(data[q0], data[ref], keys), 3),
                       "halfwidth_at": {int(s): round(halfwidth(data[q0], data[ref], keys, int(s)), 3)
                                        for s in a.project_samples.split(",")}}
        Path(a.write_margins).write_text(json.dumps({"reference": ref, "q0": q0, "margins": mg, "detail": proj},
                                                    indent=1))
        print(f"\nMargins (m = (BF16 - Q_0) / 2; null = gap < 1 point, descriptive only) -> {a.write_margins}")
        for f in fams:
            d = proj[f]
            print(f"  {f:13s} gap {d['gap_bf16_minus_q0']:+.2f}  m {mg[f]}  CI half-width now {d['halfwidth_now']:.2f}; "
                  "projected at samples/problem " + ", ".join(f"{k}: {v:.2f}" for k, v in d["halfwidth_at"].items()))


if __name__ == "__main__":
    main()
