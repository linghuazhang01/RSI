#!/usr/bin/env python
"""rchain command line (scripts/rse/rchain_*.sh call it).

    ${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/rchain/cli.py <cmd> --domain math|code --chain-dir R [--gpus 0,..,7] [--mock]

--domain defaults to $RSE_RCHAIN_DOMAIN; --chain-dir to $RSE_RCHAIN_OUT or experiment_records/rse_rchain/<domain>/
<model key>. Subcommands are registered by the modules of rse/rchain (register(sub)):

    lock        prepare, folds, export-fold-items                 (Part A)
    driver      gen [--g N] [--until STEP], gen-state, loop, status
    estimate    estimate [--what gen|chain|final]
    pack        pack --g N [--full]
    probe       probe-serve, probe-status                         (Part B)
    final       final, final-state                                (Part C)
    taco_folds  taco-folds (select | refcheck | export-items | verify | mock-manifest)
    cards       cards (debug: cards + notes of --g N)
    seeds       seeds-check --g N --name SD_tNN --artifact F (relative dW difference to an external LoRA)
    fork        fork --g N [--arms B,P,F] [--continue F]: generation N+1 as K sibling arms (one joint gate), fork-state

A module that cannot be imported is skipped (one line on stderr), so the parts can be tested alone.

Exit codes: 0 ok; 1 refusal / failure; 2 a scoring stage ended incomplete or with errors (rerun resumes); 3
environment / preflight refusal; 4 a required earlier step is missing; 5 the probe service did not become ready or
died; 6 chain dir busy (.rchain_lock); 8 the stop rule is reached (no generation left); 9 a GPU-only step in a real
run without visible GPUs.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if sys.path and os.path.abspath(sys.path[0] or ".") == str(Path(__file__).resolve().parent):
    sys.path.pop(0)                          # rse/rchain/ itself must not shadow top-level modules
sys.path[:0] = [str(_ROOT), str(_ROOT / "eval")]

from rse import config as C  # noqa: E402,F401  (sets FW01_MODEL)
from rse.rchain import config as K  # noqa: E402

MODULES = ("lock", "driver", "estimate", "pack", "probe", "final", "taco_folds", "cards", "seeds", "fork", "merge", "bench", "calibrate", "decide", "smoke")
SKIPPED: dict = {}


def default_gpus() -> str:
    return os.environ.get("RSE_GPUS") or "0,1,2,3,4,5,6,7"


def add_common(p, gpu: bool = False, chain: bool = True) -> None:
    """--domain (default $RSE_RCHAIN_DOMAIN), --chain-dir (default section-1 path), --mock, --gpus."""
    env = os.environ.get(K.DOMAIN_ENV)
    if env is not None and env not in K.DOMAINS:
        env = None
    p.add_argument("--domain", choices=K.DOMAINS, default=env, required=env is None,
                   help=f"math | code (default ${K.DOMAIN_ENV})")
    p.add_argument("--chain-dir", default=None, help=f"default ${K.OUT_ENV} or experiment_records/rse_rchain/...")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--gpus", default=default_gpus(),
                   help="physical GPU indices" if gpu else argparse.SUPPRESS)


def chain_paths(a):
    from rse.rchain import paths as P
    root = Path(a.chain_dir) if getattr(a, "chain_dir", None) else P.default_root(a.domain)
    return P.ChainPaths(root, a.domain)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rse/rchain/cli.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    SKIPPED.clear()
    for m in MODULES:
        try:
            mod = importlib.import_module(f"rse.rchain.{m}")
        except ImportError as e:
            SKIPPED[m] = f"{type(e).__name__}: {e}"
            print(f"[rchain] rse.rchain.{m} not importable, its commands are skipped ({SKIPPED[m]})", file=sys.stderr)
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
        msg = getattr(e, "msg", None)
        if isinstance(e.code, int) or e.code is None:
            if msg:
                pass                         # already printed by rse.rchain.driver.die
            return int(e.code or 0)
        print(str(e.code), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
