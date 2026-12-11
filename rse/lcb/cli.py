#!/usr/bin/env python
"""iter-2 v3 LiveCodeBench command line (scripts/rse/lcb_*.sh call it).

    python -I rse/lcb/cli.py split [--write | --verify | --check] [--md]     # the split (rse.lcb.sets)
    python -I rse/lcb/cli.py export-items [--items-dir D] [--verify | --sync] # L_S / L_E item files (CPU, once;
                                                                              # --sync: lcb_00, recovers a rebalance)
    python -I rse/lcb/cli.py grader-selfcheck [--n 20] [--backend docker|local|fake] [--out F]
    python -I rse/lcb/cli.py prepare --run-dir R [--mock]                     # run lock (step A)
    python -I rse/lcb/cli.py guard   --run-dir R --gpus 0,..,7 [--mock]       # guard v3 calibration      GPU
    python -I rse/lcb/cli.py health  --run-dir R --gpus 0,..,7 [--mock]       # step B scoring            GPU
    python -I rse/lcb/cli.py health-report --run-dir R [--mock]               # + <R>/health/gate.json
    python -I rse/lcb/cli.py health-gate --run-dir R [--mock]                 # exit 5 unless the gate passes
    python -I rse/lcb/cli.py health-gate-override --run-dir R --accept W,T,hard --reason TEXT [--mock]
    python -I rse/lcb/cli.py rebalance --run-dir R --k K --direction S_to_E --reason TEXT [--dry-run] [--mock]
    python -I rse/lcb/cli.py set-eval-concurrency --run-dir R --value N --reason TEXT [--mock]
Further subcommands (candidate stages) are added by rse.lcb.stage.register(sub) when that module exists; each sets
func(args) -> exit code. `python3 -I -m rse.lcb.cli ...` works too when the repo root is the working directory and the
interpreter adds it (Python <= 3.10; 3.11+ -I implies -P: use the script path).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if sys.path and os.path.abspath(sys.path[0] or ".") == str(Path(__file__).resolve().parent):
    sys.path.pop(0)                          # rse/lcb/ itself must not shadow top-level modules
sys.path[:0] = [str(_ROOT), str(_ROOT / "eval")]

from rse import config as C  # noqa: E402,F401  (sets FW01_MODEL)


def _gpus(s: str) -> list:
    return [int(x) for x in s.split(",") if x.strip()]


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, default=str, ensure_ascii=False))


def cmd_split(a) -> int:
    from rse.lcb import sets as SE
    if a.write:
        m = SE.write()
        _print({"wrote": str(SE.L.MANIFEST), "sha256": m["sha256"], "n": m["balance"]["n"]})
    if a.verify or a.check:
        v = SE.verify(rederive=bool(a.check))
        _print(v)
        if not v["ok"]:
            return 1
    if a.md:
        m = SE.manifest()
        print(SE.balance_md(m.get("balance_after_rebalance") or m["balance"]))
    return 0


def cmd_export_items(a) -> int:
    from rse.lcb import items as IT
    d = Path(a.items_dir) if a.items_dir else None
    if a.sync:
        r = IT.sync(d)
        _print({"action": r["action"], "stale_roles": r.get("stale_roles"),
                "roles": {k: v.get("ids_sha256") for k, v in (r["manifest"].get("roles") or {}).items()}})
        return 0
    _print(IT.verify(d) if a.verify else IT.export(d))
    return 0


def cmd_grader_selfcheck(a) -> int:
    from rse.lcb import grade as LG
    g = LG.make_grader(False, backend=a.backend or LG.backend_default(False), procs=a.procs)
    if g.backend == "docker":
        g.check_available()
    try:
        r = LG.selfcheck(g, a.n)
    finally:
        g.close()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    _print({k: r[k] for k in ("backend", "n_problems", "cases", "agree", "faults", "all_agree", "by_case",
                              "fault_checks", "hidden_tests_loaded", "seconds", "limits")})
    return 0 if r["all_agree"] else 1


def cmd_prepare(a) -> int:
    from rse.lcb import health as H
    _print(H.prepare(Path(a.run_dir), a.mock, a.model_path))
    return 0


def cmd_guard(a) -> int:
    from rse.lcb import health as H
    r = H.guard(Path(a.run_dir), _gpus(a.gpus), a.mock)
    _print({k: r.get(k) for k in ("calibration", "stability_pass", "skipped", "stopped")})
    return 0 if r.get("stability_pass") else 1


def cmd_health(a) -> int:
    from rse.lcb import health as H
    r = H.health(Path(a.run_dir), _gpus(a.gpus), a.mock)
    return 2 if r.get("errors") else 0


def cmd_health_report(a) -> int:
    from rse.lcb import health as H
    _print(H.report(Path(a.run_dir), a.mock))
    return 0


def cmd_health_gate(a) -> int:
    from rse.lcb import health as H
    H.lock(Path(a.run_dir), a.mock, require_gate=False)
    try:
        g = H.gate_state(Path(a.run_dir))
    except SystemExit as e:
        print(f"[lcb] HEALTH GATE NOT PASSED: {e}", file=sys.stderr)
        return 5
    how = ("recorded override: " + str(g["override"].get("reason"))) if g.get("override") else \
        (g.get("accepted_by_run_lock") or g.get("accepted_by_env") or "?")
    print(f"[lcb] health gate {'passes' if g['pass'] else 'is OVERRIDDEN (' + how + ')'}: "
          f"W {g['W_share']}%, T {g['T_share']}%, {g['n_hard']} hard L_E items")
    return 0


def cmd_health_gate_override(a) -> int:
    from rse.lcb import health as H
    with run_dir_lock(Path(a.run_dir)):
        g = H.override_gate(Path(a.run_dir), a.mock, a.accept.split(","), a.reason)
    _print({"effective_pass": g["effective_pass"], "failed": g["failed"], "override": g["override"]})
    return 0


class run_dir_lock:
    """The per-run-dir lock of the scripts (i2_common.sh: mkdir <run>/.i2_lock), for commands run by hand."""

    def __init__(self, run_dir: Path):
        self.d = Path(run_dir) / ".i2_lock"

    def __enter__(self):
        try:
            self.d.mkdir()
        except FileExistsError:
            raise SystemExit(f"{self.d} exists: a script is running on this run dir (or a killed one left it: check, "
                             "then remove)") from None
        except FileNotFoundError:
            raise SystemExit(f"{self.d.parent} is not a run dir") from None
        (self.d / "owner").write_text(f"{os.getpid()} rse/lcb/cli.py\n")
        return self

    def __exit__(self, *exc):
        import shutil
        shutil.rmtree(self.d, ignore_errors=True)
        return False


def cmd_rebalance(a) -> int:
    """The one-time rebalance with the run-level checks (rse.lcb.health.rebalance_check), in this order: the run
    lock records the new split (lcb_rebalance, deterministic value), the split manifest is written, the item files are
    re-exported, the scripts' health report / gate records are voided. An interrupted run of this command is finished
    by running it again (same arguments)."""
    from rse import runlock as RL
    from rse.lcb import config as L
    from rse.lcb import health as H
    from rse.lcb import items as IT
    from rse.lcb import sets as SE
    rd = Path(a.run_dir)
    with run_dir_lock(rd):
        m = SE.manifest()
        lk = RL.load(rd)
        if m.get("rebalance") and lk.get("lcb_rebalance") == SE.lock_value(m["rebalance"]):
            H.lock(rd, a.mock, require_gate=False)
            r = IT.sync()
            _print({"resumed": "the split manifest already holds this run's rebalance", "items": r["action"],
                    "voided": H.after_rebalance(rd)})
            return 0
        H.rebalance_check(rd, a.mock)
        plan = SE.rebalance(a.k, a.direction, a.reason, rd, dry_run=True)
        if a.dry_run:
            _print(plan)
            return 0
        RL.add(rd, "lcb_rebalance", SE.lock_value(plan))
        rec = SE.rebalance(a.k, a.direction, a.reason, rd, items_dir=L.items_dir())
        if SE.lock_value(rec) != RL.load(rd)["lcb_rebalance"]:
            raise SystemExit("rse.lcb rebalance: the written rebalance differs from the run lock's (not deterministic?)")
        rec["voided"] = H.after_rebalance(rd)
        rec["next"] = ("rerun scripts/rse/lcb_01_health.sh: the complete health stage is skipped, the report and the "
                       "gate are recomputed on the new L_E (the item files are already re-exported)")
    _print(rec)
    return 0


def cmd_set_eval_concurrency(a) -> int:
    from rse.lcb import health as H
    with run_dir_lock(Path(a.run_dir)):
        _print(H.set_eval_concurrency(Path(a.run_dir), a.mock, a.value, a.reason))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("split")
    p.add_argument("--write", action="store_true")
    p.add_argument("--verify", action="store_true", help="stored roles against their hashes")
    p.add_argument("--check", action="store_true", help="re-derive the split from the normalised file")
    p.add_argument("--md", action="store_true", help="print the balance table")
    p.set_defaults(func=cmd_split)
    p = sub.add_parser("export-items")
    p.add_argument("--items-dir")
    p.add_argument("--verify", action="store_true", help="hash check of an existing export only")
    p.add_argument("--sync", action="store_true", help="verify; export when missing / interrupted / stale after the "
                   "recorded rebalance (rse.lcb.items.sync)")
    p.set_defaults(func=cmd_export_items)
    p = sub.add_parser("grader-selfcheck")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--backend", choices=["docker", "local", "fake"])
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--out")
    p.set_defaults(func=cmd_grader_selfcheck)
    for name, fn, gpu in (("prepare", cmd_prepare, False), ("guard", cmd_guard, True), ("health", cmd_health, True),
                          ("health-report", cmd_health_report, False)):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True)
        p.add_argument("--mock", action="store_true")
        if gpu:
            p.add_argument("--gpus", default=os.environ.get("RSE_GPUS", "0,1,2,3,4,5,6,7"))
        if name == "prepare":
            p.add_argument("--model-path")
        p.set_defaults(func=fn)
    p = sub.add_parser("health-gate")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--mock", action="store_true")
    p.set_defaults(func=cmd_health_gate)
    p = sub.add_parser("health-gate-override")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--accept", required=True, help="comma list of the failed rules accepted: W,T,hard")
    p.add_argument("--reason", required=True, help="the user decision, recorded")
    p.add_argument("--mock", action="store_true")
    p.set_defaults(func=cmd_health_gate_override)
    p = sub.add_parser("rebalance")
    p.add_argument("--run-dir", required=True, help="this run's dir (its run lock, a complete health stage and a "
                   "failed hard-count gate are required; refused once construction material exists)")
    p.add_argument("--k", type=int, required=True, help="target number of problems to move (whole contests: the "
                   "objective's closest reachable count)")
    p.add_argument("--direction", choices=["S_to_E", "E_to_S"], default="S_to_E")
    p.add_argument("--reason", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mock", action="store_true")
    p.set_defaults(func=cmd_rebalance)
    p = sub.add_parser("set-eval-concurrency")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--value", type=int, required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--mock", action="store_true")
    p.set_defaults(func=cmd_set_eval_concurrency)
    try:                                           # the candidate-stage subcommands (other module, optional)
        from rse.lcb import stage as ST
    except ImportError:
        ST = None
    if ST is not None and hasattr(ST, "register"):
        ST.register(sub)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.func(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
