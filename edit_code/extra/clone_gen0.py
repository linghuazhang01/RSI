"""Start a new run from a finished run's generation 0: the same draw, the same 256 reference traces and logprobs, the
same calibration answers and the same layer cache / diagnostics, so a second editor run (other prompt, other editor
seed, no tools, 40 sessions, ...) differs from the first only in what it sets. Run BEFORE the new run's first start.

    python -I edit_code/extra/clone_gen0.py --src experiment_records/<run> \
        --dst experiment_records/A_math_s42_single_simple_<tag> [--new-budget]

Copied: draws/, kl_selfgen/, baseline/kl_gate/, report_sets/ (the report KL sets, when written; hard links when possible), and the step marks baseline/draw,
baseline/kl_gate, baseline/prep. prep/ (the layer cache, hundreds of GB) is a symlink to the source's: the new run
reads it and adds lazily computed entries to it, so do not run two runs on one prep/ at the same time.
Without --new-budget also baseline/budget.json and baseline/q0/ (Q_0's record and KL; its model dir symlinked) and the
marks baseline/budget, baseline/q0. With --new-budget (e.g. a W3 run: another budget.reference) the new run computes
its own budget and Q_0 (export + KL on every GPU) from the cloned cache.
Then start the new run with launch.sh / run_rsi.sh and the new --tag; it skips the cloned steps.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def link_tree(src: Path, dst: Path) -> None:
    """Copy a directory, hard-linking files when the file system allows it."""
    for p in src.rglob("*"):
        q = dst / p.relative_to(src)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
            continue
        q.parent.mkdir(parents=True, exist_ok=True)
        if q.exists():
            continue
        try:
            os.link(p, q)
        except OSError:
            shutil.copy2(p, q)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--new-budget", action="store_true", help="do not copy the budget and Q_0 (other budget)")
    a = ap.parse_args(argv)
    src, dst = Path(a.src).resolve(), Path(a.dst).resolve()
    st = json.loads((src / "state.json").read_text())
    need = ["baseline/draw", "baseline/kl_gate", "baseline/prep"] + ([] if a.new_budget else
                                                                       ["baseline/budget", "baseline/q0"])
    miss = [k for k in need if k not in st]
    if miss:
        raise SystemExit(f"{src}: generation 0 not finished ({miss} missing in state.json)")
    if dst.exists() and any(p.name != "run_config.yaml" for p in dst.iterdir()):
        if (dst / "state.json").exists():
            raise SystemExit(f"{dst} already has a state.json: refusing to overwrite a started run")
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("draws", "kl_selfgen", "baseline/kl_gate", "report_sets"):   # report_sets: 2026-12-03
        if (src / sub).exists():
            link_tree(src / sub, dst / sub)
    if not (dst / "prep").exists():
        os.symlink(src / "prep", dst / "prep", target_is_directory=True)
    if not a.new_budget:
        shutil.copy2(src / "baseline" / "budget.json", dst / "baseline" / "budget.json")
        q = dst / "baseline" / "q0"
        q.mkdir(parents=True, exist_ok=True)
        for p in (src / "baseline" / "q0").iterdir():
            if p.name == "model":
                if not (q / "model").exists():
                    os.symlink(p.resolve(), q / "model", target_is_directory=True)
            elif p.is_dir():
                link_tree(p, q / p.name)
            else:
                shutil.copy2(p, q / p.name)
    marks = {k: dict(st[k], cloned_from=str(src)) for k in need}
    (dst / "state.json").write_text(json.dumps(marks, indent=1, sort_keys=True))
    (dst / "CLONED_FROM.txt").write_text(f"{src}\n{time.strftime('%Y-%m-%dT%H:%M:%S')}\nsteps: {', '.join(need)}\n")
    print(f"[clone] {dst}: {', '.join(need)} from {src}; prep -> {src / 'prep'}")


if __name__ == "__main__":
    main()
