#!/usr/bin/env python
"""b32 command line (fixed 32k budget, code + math, generation 1; scripts/rse/b32_*.sh call it).

    ${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py <cmd> --domain code|math --run-dir R [--gpus 0,..,7] [--mock] [...]

--domain defaults to $RSE_B32_DOMAIN. The subcommands are registered by the modules of rse/b32 (register(sub)):

    health     plan, check-items, prepare, guard, health, health-report, health-gate, health-gate-override,
               headroom-freeze, health-state, estimate-health
    build      s-extra, build, build-state, estimate-build, estimate-s-extra
    evaluate   eval, solved, followup, estimate-eval, estimate-solved, estimate-followup
    gate       gate, report, followup-report, gate-state
    calibrate  calibrate

A module that cannot be imported is skipped (one line on stderr), so the parts can be tested alone.

Exit codes: 0 ok; 1 refusal or failure (a SystemExit with a message); 2 a scoring stage ended with errors or
incomplete; 3 environment / preflight refusal (scripts); 4 a required earlier step is missing (scripts); 5 health gate
failed without a valid recorded override; 6 run dir busy (.i2_lock); 7 fewer than 20 mixed S items and no s_extra
(build). `${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py` is the supported form (3.11+ -I implies -P: use the script path).
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if sys.path and os.path.abspath(sys.path[0] or ".") == str(Path(__file__).resolve().parent):
    sys.path.pop(0)                          # rse/b32/ itself must not shadow top-level modules
sys.path[:0] = [str(_ROOT), str(_ROOT / "eval")]

from rse import config as C  # noqa: E402,F401  (sets FW01_MODEL)

MODULES = ("health", "build", "evaluate", "gate", "calibrate")
SKIPPED: dict = {}                           # module -> import error of the last build_parser()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rse/b32/cli.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    SKIPPED.clear()
    for m in MODULES:
        try:
            mod = importlib.import_module(f"rse.b32.{m}")
        except ImportError as e:
            SKIPPED[m] = f"{type(e).__name__}: {e}"
            print(f"[b32] rse.b32.{m} not importable, its commands are skipped ({SKIPPED[m]})", file=sys.stderr)
            continue
        reg = getattr(mod, "register", None)
        if reg is not None:
            reg(sub)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return int(a.func(a) or 0)
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            raise
        print(str(e.code), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
