"""Stage gates before GPU is spent on what depends on a scoring stage (iter-1 decision 4).

    python -I rse/cli.py stage-gate --score SCORE_DIR --role E_a|P [--n-boot 2000]

After a reference-bearing scoring stage (E_a history pool; P in the smoke stage) and BEFORE cards / notes are built
from it: the score dir must be complete (rse.readouts.verify_score_dir: role, completion record, exact item and sample
sets, job locks), the reference must pass the full check, and both the A/A (C6: pooled zero adapters minus the parent
x8, interval contains 0 and |point| < 1.5) and the drift check (fresh zero adapter minus the pooled reference, interval
contains 0) must pass. The verdict is written to <score>/stage_gate.json with the completion record's hash; the cards
step (rse.cards.build_cards) refuses unless a PASSING gate of the same completion record exists. A failed gate means
"reference must be re-run" (or engineering repair): no cards, no notes, no main sessions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rse import config as C

NAME = "stage_gate.json"


def _complete_sha(score_dir: Path) -> str | None:
    from rse import readouts as R
    p = Path(score_dir) / R.COMPLETE
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def run(score_dir: Path, role: str, n_boot: int = C.N_BOOT) -> dict:
    from rse import readouts as R
    score_dir = Path(score_dir)
    res = {"role": role, "checks": []}
    try:
        R.verify_score_dir(score_dir, role)
        # R.Scores runs the reference's full check (REF.verify_manifest of the stored manifest) itself, with the same
        # arguments: eval set = the score dir's = `role` (verify_score_dir above refuses another), its mode and model
        # path; the second, identical call that followed here was removed (efficiency, iter-1)
        sc = R.Scores(score_dir)
        aa = R.aa_check(sc, R.item_index(len(sc.ids), n_boot))
        dr = R.drift_check(sc, n_boot)
        res["aa"], res["drift"] = aa, dr
        res["checks"] = [{"name": "A/A", "pass": bool(aa["pass"])}, {"name": "drift", "pass": bool(dr["pass"])}]
    except SystemExit as e:
        res["checks"].append({"name": "complete / reference", "pass": False, "detail": str(e)[:2000]})
    res["pass"] = bool(res["checks"]) and all(c["pass"] for c in res["checks"])
    res["score_complete_sha256"] = _complete_sha(score_dir)
    res["verdict"] = "pass" if res["pass"] else ("FAIL: the reference of this stage must be re-run (A/A or drift) "
                                                 "or the scoring is incomplete; no cards / notes / main sessions")
    (score_dir / NAME).write_text(json.dumps(res, indent=1, default=float))
    return res


def require(score_dir: Path, role: str) -> dict:
    """The passing gate of this exact completion record, else SystemExit."""
    p = Path(score_dir) / NAME
    if not p.exists():
        raise SystemExit(f"rse.gates: {p} missing: run `rse/cli.py stage-gate --score {score_dir} --role {role}` first")
    g = json.loads(p.read_text())
    if g.get("role") != role or not g.get("pass"):
        raise SystemExit(f"rse.gates: the stage gate of {score_dir} did not pass ({g.get('verdict')}); refusing")
    if g.get("score_complete_sha256") != _complete_sha(score_dir) or not g.get("score_complete_sha256"):
        raise SystemExit(f"rse.gates: {score_dir} changed since its stage gate; rerun the gate")
    return g
