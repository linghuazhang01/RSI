#!/usr/bin/env python
"""iter-2 stage-1 command line (scripts/rse/i2_*.sh call it; every GPU subcommand has --mock).

Step 0 (offline, CPU):
    python -I rse/i2/cli.py step0-calibrate --iter1 X/artifacts/qwen35-9b --out DIR [--reps 2000]
    python -I rse/i2/cli.py step0-audit     --iter0 ITER0/candidate_eval --out DIR
    python -I rse/i2/cli.py step0-probe     --iter1 X/artifacts/qwen35-9b --out DIR
Stage 1 (scripts/rse/i2_*.sh): see rse.i2.stage1 and scripts/rse/README.md "iter-2 stage 1".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "eval")]

from rse import config as C  # noqa: E402,F401  (sets FW01_MODEL)


def _dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


def cmd_step0_audit(a) -> int:
    from rse import items as IT
    from rse.i2 import exclusions as X
    from rse.i2 import step0 as S
    items = {}
    for role in ("E_a", "E_b"):
        items.update(IT.load(role))
    rows = S.audit_rows(Path(a.iter0), items)
    rev = X.load_reviewed()
    out = Path(a.out)
    _dump(out / "grading_audit.json", {"rows": rows, "reviewed": rev, "rule_spec": S.rule_spec_from_audit(rows)})
    (out / "grading_audit.md").write_text(S.audit_md(rows, rev))
    print(json.dumps({"n_rows": len(rows), "excluded": sum(1 for it in rev["items"]
                                                        if it["judgement"] in X.EXCLUDE_JUDGEMENTS)}))
    return 0


def _rule_ids(path: str | None):
    """--rule-ids: a JSON list of ids, the rule_spec dict, or grading_audit.json (its rule_spec is used)."""
    if not path:
        return []
    obj = json.loads(Path(path).read_text())
    if isinstance(obj, dict) and "rule_spec" in obj:
        return obj["rule_spec"]
    return obj


def cmd_step0_calibrate(a) -> int:
    from rse.i2 import step0 as S
    out = Path(a.out)
    if a.from_json:                     # re-render from saved simulation results (no re-simulation)
        res = json.loads(Path(a.from_json).read_text())
    else:
        res = S.calibration_suite(Path(a.iter1), reps=a.reps, rule_ids=_rule_ids(a.rule_ids), quick=a.quick,
                                  log=lambda m: print(m, flush=True))
        _dump(out / "calibration.json", res)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.md").write_text(S.calibration_md(res))
    print(json.dumps({"seconds": res.get("seconds")}))
    return 0


def cmd_step0_probe(a) -> int:
    from rse.i2 import report as RP
    from rse.i2 import step0 as S
    res = S.probe(Path(a.iter1), reps=a.reps)
    out = Path(a.out)
    _dump(out / "probe_simulation.json", res)
    (out / "probe_simulation.md").write_text(RP.probe_md(res))
    print(json.dumps({k: res[k].get("p_probe_best_beats_random") for k in ("E_a", "E_b")}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("step0-audit")
    p.add_argument("--iter0", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("step0-calibrate")
    p.add_argument("--iter1", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--rule-ids", help="JSON list of rule-detectable ids, a rule_spec dict, or grading_audit.json from step0-audit")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--from-json", help="calibration.json of an earlier run: re-render, do not re-simulate")
    p = sub.add_parser("step0-probe")
    p.add_argument("--iter1", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=2000)
    from rse.i2 import stage1 as ST
    ST.add_parsers(sub)
    a = ap.parse_args(argv)
    if a.cmd == "step0-audit":
        return cmd_step0_audit(a)
    if a.cmd == "step0-calibrate":
        return cmd_step0_calibrate(a)
    if a.cmd == "step0-probe":
        return cmd_step0_probe(a)
    return ST.dispatch(a)


if __name__ == "__main__":
    sys.exit(main())
