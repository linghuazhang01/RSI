"""GPU-hours of Paper A method runs (2026-12-03): the budget of B5(b), the equal-GPU-hour search.

2026-12-05 (F2, judge-03): one accounting for both arms, wall clock while the run holds its GPUs x the GPU count
(run_config.yaml), summed over generations 1..--gens. search_baseline.py --gpu-hours charges the search the same way.
Per generation g:
  end_g   = the generation's done mark (state.json) minus its report step's seconds: run.py scores the incumbent on the
            report sets (gen{g}/report) before marking done; that scoring is not the method's cost.
  start_g = for g >= 2 the previous generation's done mark. For g = 1 (state.json has no start mark) the first file the
            generation wrote, moved back by the median start-up lag (done mark -> first file) of generations 2..--gens;
            files written before the last baseline/ mark are generation 0's draws (2026-11-19 in every clone) and are
            skipped. --gen1-start RUN=ISO overrides it.
  minus   the --pause START/END intervals given by hand (e.g. N3, stopped 2026-12-04 and resumed later), and, for
          g >= 2, a start-up lag longer than --idle-min minutes (no file for that long after the previous generation:
          the run was stopped between generations; the median lag is kept).
Gaps longer than --idle-min inside a generation are listed but not subtracted unless --subtract-gaps (a long editor
turn also writes nothing for a while); check them against the job logs.

    python -I edit_code/extra/gpu_hours.py --runs <N1> <N2> <N3> [--gens 5] [--pause 2026-12-04T15:00/2026-12-06T09:00]
    python -I edit_code/extra/gpu_hours.py --runs ... --quiet       # only the mean (run_search.sh gpu)
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

import yaml


def ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def fmt(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%dT%H:%M:%S")


def file_times(d: Path) -> list[float]:
    out = []
    for p in d.rglob("*") if d.exists() else []:
        try:
            if p.is_symlink() or not p.is_file():
                continue
            out.append(p.stat().st_mtime)
        except OSError:
            continue
    return sorted(out)


def overlap(a0: float, a1: float, ivs: list[tuple[float, float]]) -> float:
    """Length of [a0, a1] covered by the union of the intervals ivs."""
    cut = sorted((max(a0, s), min(a1, e)) for s, e in ivs if min(a1, e) > max(a0, s))
    tot, cur0, cur1 = 0.0, None, None
    for s, e in cut:
        if cur1 is None or s > cur1:
            if cur1 is not None:
                tot += cur1 - cur0
            cur0, cur1 = s, e
        else:
            cur1 = max(cur1, e)
    if cur1 is not None:
        tot += cur1 - cur0
    return tot


def run_hours(run: Path, gens: int, *, pauses=(), idle_min: float = 60.0, gen1_start: str | None = None,
              subtract_gaps: bool = False) -> tuple[float, list[dict]]:
    """-> (GPU-hours, per-generation rows)."""
    st = json.loads((run / "state.json").read_text())
    lk = yaml.safe_load((run / "run_config.yaml").read_text()) or {}
    ngpu = len(lk.get("gpus") or []) or 8
    idle = idle_min * 60
    done, rep = {}, {}
    for g in range(1, gens + 1):
        d = st.get(f"gen{g:02d}/done") or {}
        if not d.get("t"):
            raise SystemExit(f"{run}: generation {g} not done")
        done[g] = ts(d["t"])
        rep[g] = float((st.get(f"gen{g:02d}/report") or {}).get("seconds") or 0)
    base = [ts(v["t"]) for k, v in st.items() if k.startswith("baseline/") and isinstance(v, dict) and v.get("t")]
    base_t = max(base) if base else 0.0
    files = {}
    for g in range(1, gens + 1):
        lo = done[g - 1] if g > 1 else base_t
        files[g] = [t for t in file_times(run / f"gen_{g:02d}") if lo < t <= done[g] - rep[g]]
    lags = {g: files[g][0] - done[g - 1] for g in range(2, gens + 1) if files[g]}
    normal = [v for v in lags.values() if v <= idle]
    lag = statistics.median(normal) if normal else 0.0
    ivs = list(pauses)
    rows = []
    for g in range(1, gens + 1):
        end = done[g] - rep[g]
        if g == 1:
            if gen1_start:
                start, how = ts(gen1_start), "--gen1-start"
            elif files[1]:
                start, how = files[1][0] - lag, f"first file - median start-up lag ({lag / 60:.1f} min)"
            else:
                raise SystemExit(f"{run}: no file of generation 1 written after generation 0; pass --gen1-start")
        else:
            start, how = done[g - 1], "previous done"
        auto = []
        if g > 1 and g in lags and lags[g] > idle:     # stopped between generations
            auto.append((start, files[g][0] - lag))
        ev = [start] + [t for t in files[g] if start < t < end] + [end]
        gaps = [(a, b) for a, b in zip(ev, ev[1:]) if b - a > idle and not (auto and a == start)]
        cut = overlap(start, end, ivs + auto + (gaps if subtract_gaps else []))
        wall = max(0.0, end - start - cut)
        rows.append({"gen": g, "start": fmt(start), "start_from": how, "end": fmt(end), "report_s": rep[g],
                     "excluded_h": round(cut / 3600, 3), "wall_h": round(wall / 3600, 3), "wall_s": wall,
                     "gaps_over_idle": [(fmt(a), round((b - a) / 3600, 2)) for a, b in gaps]})
    return sum(r["wall_s"] for r in rows) / 3600 * ngpu, rows


def parse_pause(s: str) -> tuple[float, float]:
    a, b = s.split("/", 1)
    return ts(a), ts(b)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--pause", action="append", default=[], help="START/END (ISO, server local time) not counted; "
                    "repeatable; applies to every run it overlaps")
    ap.add_argument("--gen1-start", action="append", default=[], help="RUN=ISO: generation 1's start for that run")
    ap.add_argument("--idle-min", type=float, default=60.0)
    ap.add_argument("--subtract-gaps", action="store_true", help="also subtract gaps > --idle-min inside generations")
    ap.add_argument("--quiet", action="store_true", help="print only the mean GPU-hours")
    a = ap.parse_args(argv)
    pauses = [parse_pause(p) for p in a.pause]
    g1 = dict(x.split("=", 1) for x in a.gen1_start)
    hs = []
    for r in a.runs:
        h, rows = run_hours(Path(r), a.gens, pauses=pauses, idle_min=a.idle_min,
                            gen1_start=g1.get(r) or g1.get(Path(r).name), subtract_gaps=a.subtract_gaps)
        hs.append(h)
        if not a.quiet:
            print(f"{r}: {h:.2f} GPU-h")
            print("  gen | start (from) | end (done - report) | report s | excluded h | wall h | gaps > idle")
            for x in rows:
                print(f"  {x['gen']} | {x['start']} ({x['start_from']}) | {x['end']} | {x['report_s']:.0f} | "
                      f"{x['excluded_h']} | {x['wall_h']} | {x['gaps_over_idle'] or '-'}")
    m = statistics.mean(hs)
    print(f"{m:.3f}" if a.quiet else f"mean {m:.2f} GPU-h over {len(hs)} run(s)")


if __name__ == "__main__":
    main()
