"""GPU-hours of Paper A runs (2026-12-03): the budget of B5(b), the equal-GPU-hour search. A generation's wall time
(state.json: from the previous generation's done mark, or for generation 1 the first file written in gen_01/, to this
generation's done mark) times the run's GPU count (run_config.yaml), summed over generations 1..--gens.

    python -I edit_code/extra/gpu_hours.py --runs <N1> <N2> <N3> [--gens 5]     # prints per run and the mean
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

import yaml


def run_hours(run: Path, gens: int) -> tuple[float, list]:
    st = json.loads((run / "state.json").read_text())
    lk = yaml.safe_load((run / "run_config.yaml").read_text()) or {}
    ngpu = len(lk.get("gpus") or []) or 8
    walls, prev = [], None
    for g in range(1, gens + 1):
        t = (st.get(f"gen{g:02d}/done") or {}).get("t")
        if not t:
            raise SystemExit(f"{run}: generation {g} not done")
        end = datetime.fromisoformat(t)
        if prev is None:
            files = [p for p in (run / f"gen_{g:02d}").rglob("*") if p.is_file()]
            start = datetime.fromtimestamp(min(p.stat().st_mtime for p in files)) if files else end
        else:
            start = prev
        walls.append((end - start).total_seconds() / 3600)
        prev = end
    return sum(walls) * ngpu, walls


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--quiet", action="store_true", help="print only the mean GPU-hours")
    a = ap.parse_args(argv)
    hs = []
    for r in a.runs:
        h, walls = run_hours(Path(r), a.gens)
        hs.append(h)
        if not a.quiet:
            print(f"{r}: {h:.2f} GPU-h (wall per generation h: {', '.join(f'{w:.2f}' for w in walls)})")
    m = statistics.mean(hs)
    print(f"{m:.3f}" if a.quiet else f"mean {m:.2f} GPU-h over {len(hs)} run(s)")


if __name__ == "__main__":
    main()
