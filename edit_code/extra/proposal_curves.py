"""Selection-set diagnostic curves of the method runs and the search baselines (2026-12-11). CPU only; reads the
selection-set records only and refuses any path containing report_kl or report_sets (the blind rule).

    python -I edit_code/extra/proposal_curves.py --run-dir $R --method-runs n1=DIR n2=DIR n3=DIR \
        [--baselines tpe2_s0 arch_s0 ...] [--gens 5] [--tag fix1] [--out DIR] [--pause START/END] [--gen1-start RUN=ISO]
    -> <out>/curves.md, curves.json and curves.png (when matplotlib imports; otherwise no PNG, silently)
       default <out> = $R/extra/proposal_curves[_<tag>]

Per method run and per search baseline present (every <run>/extra/<name>/search.json, or --baselines):
  (a) per generation the selection KL of ALL candidates (min / median / max, the count with a KL and submitted) and the
      incumbent, so "the proposals get better" (the median moves) can be told apart from "best-of-n accumulates" (only
      the minimum moves); the median trend (last generation's median / first's - 1) is printed per run;
  (b) best-so-far KL versus the number of full evaluations;
  (c) best-so-far KL versus charged GPU-hours;
  (d) per baseline seed and method run, the evaluations and GPU-hours the baseline needed to reach the method run's
      final KL (incumbent after --gens generations), or "not reached" with what it spent.
Readers (no new format): a method run's candidate KLs are summary.json's gens[g].candidate_kl, the reader of
final_compare.py preview (run.py gen_summary: the gate outcomes), with analyze_run.py's per-candidate reader
(gen_XX/candidates.jsonl + evals/<cid>/kl.jsonl) when a generation is missing there; the incumbent is
gen_XX/incumbent.json. A search baseline's are search.json's trajectory (search_baseline.py): evo / tool_random /
solver_tpe / archive_evo "candidates", evopress "full" (its coarse scores are on a trace subset and not comparable:
counted, not plotted).
Accounting: method GPU-hours = gpu_hours.run_hours (wall clock x GPUs per generation, the report step excluded; the
same function as S1-G and B5(b)), cumulated per generation; baseline GPU-hours = search.json's charged gpu_hours (the
start not charged). Evaluations: the method's = candidates with a selection KL (its 40 sessions minus the failed ones);
a baseline's = search.json n_evals / n_full, which count its start (generation 0) as one evaluation. The resolution is
one generation: a generation's evaluations run side by side, so "reached" is reported at the end of the generation
in which the best-so-far first falls to or below the target. The method's best-so-far starts at generation 1 (the
method starts from BF16, not from Q_0); a baseline's starts with its start config.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BLIND_PARTS = ("report_kl", "report_sets")


def guard(p) -> Path:
    if any(b in str(p) for b in BLIND_PARTS):
        raise SystemExit(f"[curves] refusing {p}: report-set path (selection set only, blind rule)")
    return Path(p)


def rj(p: Path):
    p = guard(p)
    return json.loads(p.read_text()) if p.is_file() else None


def _stats(kls: list[float]) -> dict:
    return {"min": min(kls) if kls else None, "median": statistics.median(kls) if kls else None,
            "max": max(kls) if kls else None, "n_valid": len(kls)}


def candidate_kls_from_evals(d: Path, g: int) -> dict:
    """analyze_run.py's reader: gen_XX/candidates.jsonl and each candidate's evals/<cid>/kl.jsonl (mean over traces)."""
    from edit_code.extra.analyze_run import jl, per_trace
    gd = guard(d / f"gen_{g:02d}")
    out = {}
    for c in jl(gd / "candidates.jsonl"):
        tr = per_trace(guard(gd / "evals" / c["cid"] / "kl.jsonl"))
        out[c["cid"]] = (sum(tr.values()) / len(tr)) if tr else None
    return out


def method_gpu_by_gen(d: Path, gens: int, pauses=(), idle_min: float = 60.0, gen1_start=None) -> tuple[list, str]:
    """Per generation 1..gens the charged GPU-hours (gpu_hours.run_hours), or ([], why) when not measurable."""
    try:
        from edit_code.extra.gpu_hours import run_hours
        total, rows = run_hours(d, gens, pauses=pauses, idle_min=idle_min, gen1_start=gen1_start)
    except (Exception, SystemExit) as e:   # noqa: BLE001 - a run without done marks: no GPU-hour axis for it
        return [], f"GPU-hours not measured ({e})"
    wall = sum(r["wall_s"] for r in rows)
    ngpu = total / (wall / 3600) if wall > 0 else 0.0
    return [r["wall_s"] / 3600 * ngpu for r in rows], "gpu_hours.run_hours"


def method_series(label: str, d, gens: int, pauses=(), idle_min: float = 60.0, gen1_start=None) -> dict:
    d = guard(Path(d))
    summ = (rj(d / "summary.json") or {}).get("gens") or {}
    rows, best, cum = [], None, 0
    for g in range(1, gens + 1):
        inc = rj(d / f"gen_{g:02d}" / "incumbent.json")
        gs = summ.get(str(g))
        if inc is None and gs is None:
            break
        if gs is not None and gs.get("candidate_kl") is not None:
            ck, src = gs["candidate_kl"], "summary.json"
        else:
            ck, src = candidate_kls_from_evals(d, g), "evals"
        kls = sorted(float(v) for v in ck.values() if v is not None)
        n_sub = ((gs or {}).get("candidates") or {}).get("n", len(ck))
        cum += len(kls)
        if kls:
            best = kls[0] if best is None else min(best, kls[0])
        inc = inc or {}
        rows.append({"gen": g, **_stats(kls), "n_submitted": n_sub, "kls": kls, "source": src,
                     "incumbent_kl": None if inc.get("original") else inc.get("kl"),
                     "cum_evals": cum, "best_so_far": best})
    gh, how = method_gpu_by_gen(d, len(rows), pauses, idle_min, gen1_start) if rows else ([], "no generation")
    acc = 0.0
    for r, h in zip(rows, gh):
        acc += h
        r["cum_gpu_h"] = acc
    for r in rows:
        r.setdefault("cum_gpu_h", None)
    final = rows[-1]["incumbent_kl"] if rows else None
    return {"label": label, "kind": "method", "dir": str(d), "gens": rows, "final_kl": final,
            "final_gen": rows[-1]["gen"] if rows else None, "gpu_note": how}


def baseline_series(name: str, d) -> dict | None:
    d = guard(Path(d))
    sj = rj(d / "search.json")
    if not sj:
        return None
    rows, best = [], None
    for row in sj.get("trajectory") or []:
        if "candidates" in row:
            ck, n_coarse = row["candidates"], 0
        elif "full" in row:                  # evopress: full evaluations only (coarse = a trace subset)
            ck, n_coarse = row["full"], len(row.get("coarse") or {})
        else:                                # evopress generation 0 (the start)
            ck, n_coarse = {"start": row.get("incumbent_kl")}, 0
        kls = sorted(float(v) for v in ck.values() if v is not None)
        cand = kls[:1] + ([row["incumbent_kl"]] if row.get("incumbent_kl") is not None else [])
        if cand:
            best = min(cand) if best is None else min([best] + cand)
        rows.append({"gen": row.get("gen"), **_stats(kls), "n_submitted": len(ck), "n_coarse": n_coarse, "kls": kls,
                     "incumbent_kl": row.get("incumbent_kl"),
                     "cum_evals": row.get("n_evals", row.get("n_full")),
                     "cum_gpu_h": float(row.get("gpu_hours") or 0.0), "best_so_far": best})
    return {"label": name, "kind": "baseline", "family": re.sub(r"_s\d+$", "", name), "dir": str(d),
            "proposer": sj.get("proposer"), "gens": rows, "final_kl": rows[-1]["incumbent_kl"] if rows else None}


def to_match(target: float | None, b: dict) -> dict:
    """Evaluations and GPU-hours baseline b needed to reach the target KL (end of the generation where its best-so-far
    first is <= target), or not reached with what it spent."""
    rows = b["gens"]
    if target is None or not rows:
        return {"reached": None}
    for r in rows:
        if r["best_so_far"] is not None and r["best_so_far"] <= target:
            return {"reached": True, "gen": r["gen"], "evals": r["cum_evals"], "gpu_h": r["cum_gpu_h"]}
    return {"reached": False, "evals": rows[-1]["cum_evals"], "gpu_h": rows[-1]["cum_gpu_h"], "gen": rows[-1]["gen"]}


def discover(X: Path, names: list[str] | None) -> list[tuple[str, Path]]:
    if names:
        return [(n, guard(X / n)) for n in names]
    return [(p.parent.name, p.parent) for p in sorted(X.glob("*/search.json"))
            if not any(b in str(p) for b in BLIND_PARTS)]


def f6(v) -> str:
    return "-" if v is None else f"{v:.6f}"


def build(run: Path, method_runs: list[str], baselines: list[str] | None, gens: int, pauses=(), idle_min=60.0,
          gen1: dict | None = None) -> dict:
    run = guard(run).resolve()
    X = run / "extra"
    gen1 = gen1 or {}
    ms = []
    for i, m in enumerate(method_runs, 1):
        label, d = m.split("=", 1) if "=" in m else (f"n{i}", m)
        ms.append(method_series(label, d, gens, pauses, idle_min, gen1.get(d) or gen1.get(Path(d).name)))
    bs = [s for s in (baseline_series(n, d) for n, d in discover(X, baselines)) if s]
    matches = {b["label"]: {m["label"]: to_match(m["final_kl"], b) for m in ms} for b in bs}
    return {"run_dir": str(run), "gens": gens, "methods": ms, "baselines": bs, "matches": matches}


def markdown(res: dict) -> str:
    md = ["# Proposal curves (selection set only; no report set read)", "",
          f"Run {res['run_dir']}; method runs up to generation {res['gens']}. Evaluations = full selection-set KL "
          "evaluations (baselines count their start); GPU-hours charged as gpu_hours.py / search_baseline.py "
          "(wall clock x GPUs, method report step and baseline start not charged). Resolution: one generation.", "",
          "## (a) Candidates per generation", "",
          "| run | gen | KL min | median | max | with KL / submitted | incumbent |", "|---|---|---|---|---|---|---|"]
    for s in res["methods"] + res["baselines"]:
        for r in s["gens"]:
            md.append(f"| {s['label']} | {r['gen']} | {f6(r['min'])} | {f6(r['median'])} | {f6(r['max'])} | "
                      f"{r['n_valid']}/{r['n_submitted']}{' (+%d coarse)' % r['n_coarse'] if r.get('n_coarse') else ''}"
                      f" | {f6(r['incumbent_kl'])} |")
    md += ["", "Median trend (last generation's candidate median / first's - 1; the first baseline row is its start, "
           "so the baselines' trend starts at generation 1):"]
    for s in res["methods"] + res["baselines"]:
        meds = [r["median"] for r in s["gens"] if r["median"] is not None and (s["kind"] == "method" or r["gen"])]
        md.append(f"- {s['label']}: " + (f"{100 * (meds[-1] / meds[0] - 1):+.2f}% over {len(meds)} generations"
                                         if len(meds) >= 2 and meds[0] else "n/a"))   # 2026-12-12: median 0 -> n/a
    md += ["", "## (b, c) Best-so-far KL vs full evaluations and charged GPU-hours", "",
           "| run | gen | evaluations | GPU-h | best so far |", "|---|---|---|---|---|"]
    for s in res["methods"] + res["baselines"]:
        for r in s["gens"]:
            gh = "-" if r["cum_gpu_h"] is None else f"{r['cum_gpu_h']:.2f}"
            md.append(f"| {s['label']} | {r['gen']} | {r['cum_evals']} | {gh} | {f6(r['best_so_far'])} |")
    for s in res["methods"]:
        if s.get("gpu_note") != "gpu_hours.run_hours":
            md.append(f"\n{s['label']}: {s['gpu_note']}")
    md += ["", "## (d) What each baseline needed to match each method run's final KL", ""]
    ms = res["methods"]
    md += ["| baseline | " + " | ".join(f"{m['label']} (gen {m['final_gen']}: {f6(m['final_kl'])})" for m in ms) + " |",
           "|---|" + "---|" * len(ms)]
    for b in res["baselines"]:
        cells = []
        for m in ms:
            x = res["matches"][b["label"]][m["label"]]
            gh = "-" if x.get("gpu_h") is None else f"{x['gpu_h']:.2f}"
            if x["reached"] is None:
                cells.append("n/a")
            elif x["reached"]:
                cells.append(f"gen {x['gen']}: {x['evals']} evals, {gh} GPU-h")
            else:
                cells.append(f"not reached ({x['evals']} evals, {gh} GPU-h)")
        md.append(f"| {b['label']} | " + " | ".join(cells) + " |")
    fam = {}
    for b in res["baselines"]:
        fam.setdefault(b["family"], []).append(b)
    if fam and ms:
        md += ["", "Per baseline family: seeds that reached each method run's final KL:"]
        for f, bb in sorted(fam.items()):
            md.append(f"- {f}: " + "; ".join(
                f"{m['label']} {sum(1 for b in bb if res['matches'][b['label']][m['label']]['reached'])}/{len(bb)}"
                for m in ms))
    return "\n".join(md) + "\n"


def plot(res: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for s in res["methods"] + res["baselines"]:
        st = "-" if s["kind"] == "method" else "--"
        g = [r for r in s["gens"] if r["median"] is not None]
        if g:
            line, = ax[0].plot([r["gen"] for r in g], [r["median"] for r in g], st, marker="o", label=s["label"])
            ax[0].fill_between([r["gen"] for r in g], [r["min"] for r in g], [r["max"] for r in g],
                               color=line.get_color(), alpha=0.12)
        b = [r for r in s["gens"] if r["best_so_far"] is not None and r["cum_evals"] is not None]
        ax[1].step([r["cum_evals"] for r in b], [r["best_so_far"] for r in b], st, where="post", label=s["label"])
        c = [r for r in b if r["cum_gpu_h"] is not None]
        if c:
            ax[2].step([r["cum_gpu_h"] for r in c], [r["best_so_far"] for r in c], st, where="post", label=s["label"])
    ax[0].set(title="(a) candidates per generation: median, min-max band", xlabel="generation", ylabel="selection KL")
    ax[1].set(title="(b) best so far vs full evaluations", xlabel="full evaluations", ylabel="selection KL")
    ax[2].set(title="(c) best so far vs charged GPU-hours", xlabel="GPU-hours", ylabel="selection KL")
    ax[2].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--method-runs", nargs="*", default=[], help="LABEL=DIR")
    ap.add_argument("--baselines", nargs="*", default=None, help="names under <run>/extra (default: every search.json)")
    ap.add_argument("--gens", type=int, default=5, help="method runs: generations read (final KL = after the last)")
    ap.add_argument("--tag", default="", help="output directory suffix (proposal_curves_<tag>)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pause", action="append", default=[], help="as gpu_hours.py --pause")
    ap.add_argument("--gen1-start", action="append", default=[], help="as gpu_hours.py --gen1-start (RUN=ISO)")
    ap.add_argument("--idle-min", type=float, default=60.0)
    a = ap.parse_args(argv)
    from edit_code.extra.gpu_hours import parse_pause
    run = guard(Path(a.run_dir))
    for m in a.method_runs:
        guard(m)
    out = guard(Path(a.out) if a.out else run / "extra" / ("proposal_curves" + (f"_{a.tag}" if a.tag else "")))
    res = build(run, a.method_runs, a.baselines, a.gens, [parse_pause(p) for p in a.pause], a.idle_min,
                dict(x.split("=", 1) for x in a.gen1_start))
    out.mkdir(parents=True, exist_ok=True)
    md = markdown(res)
    (out / "curves.md").write_text(md)
    (out / "curves.json").write_text(json.dumps(res, indent=1, default=str))
    png = plot(res, out / "curves.png") if (res["methods"] or res["baselines"]) else False
    print(md)
    print(f"[curves] -> {out / 'curves.md'}, curves.json" + (", curves.png" if png else " (no PNG)"))


if __name__ == "__main__":
    main()
