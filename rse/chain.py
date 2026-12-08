"""One verified chain from the run lock to what the editor arms actually read (audit round 2 B6).

    run lock -> guard calibration (+ lock binding + passed stability) -> score completion record of the experience's
    stage (E_a; P in the smoke stage) -> its stage gate -> its reference manifest (and the run's current reference
    version of that role) -> the experience publication -> the arms' actual input digests

Each link is checked against the CURRENT files, never against a field that merely exists: completion record hashes
(rse.readouts.verify_score_dir), the completion record's run lock / calibration / reference fields, the gate's hash of
THAT completion record, the publication record's hashes of THAT completion record and gate, and the arm digests
recomputed from the files the session would read. verify() is called by stage 04 and stage 05 (verify-chain), by the
session entry of every main launch (rse.hooks.verify_launch_inputs, on the configured text files and directories) and
by gate 0 (rse.analyze, with the E_b score dir: it must belong to the same run and calibration as the E_a dir).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate_sha(gate: dict) -> str:
    """The hash a publication records for its stage gate (rse.publish)."""
    return hashlib.sha256(json.dumps(gate, sort_keys=True, default=str).encode()).hexdigest()


def arm_inputs_digest(prompt_file: Path, hist_dir: Path) -> str:
    """Digest of exactly what one arm reads: its experience text file and every file of its history directory (keys
    as rse.history.arm_digest: the text file's name and '<dir name>/<relative path>')."""
    from rse.history import _arm_texts, arm_digest
    return arm_digest(_arm_texts(Path(hist_dir), Path(prompt_file)))


def run_rel(out: Path, p: Path) -> str:
    """How a publication records a score dir: relative to the run dir when inside it (a copied / moved run dir keeps
    a verifiable chain), else the resolved absolute path."""
    q, o = Path(p).resolve(), Path(out).resolve()
    try:
        return str(q.relative_to(o))
    except ValueError:
        return str(q)


def run_path(out: Path, recorded: str | None) -> Path:
    """The inverse of run_rel."""
    r = Path(recorded or "")
    return r if r.is_absolute() else Path(out) / r


def score_link(out: Path, score_dir: Path, role: str, lock: dict) -> tuple[dict, list[str]]:
    """The completion record of score_dir and its problems against the run lock."""
    from rse import readouts as R
    from rse import reference as REF
    from rse import runlock as RL
    bad = []
    try:
        comp = R.verify_score_dir(score_dir, role)["complete"] or {}
    except SystemExit as e:
        return {}, [f"{role} score dir {score_dir}: {str(e)[:300]}"]
    if comp.get("run_lock_core_sha") != lock.get("core_sha"):
        bad.append(f"{role} completion record of run lock {comp.get('run_lock_core_sha')}, this run {lock.get('core_sha')}")
    if comp.get("guard_calibration") != lock.get("guard_calibration"):
        bad.append(f"{role} completion record of guard calibration {comp.get('guard_calibration')}, run lock "
                   f"{lock.get('guard_calibration')}")
    mp = Path(score_dir) / "reference" / "reference_manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {}
    if not man or comp.get("reference_manifest_sha256") != man.get("sha256"):
        bad.append(f"{role} completion record names reference {comp.get('reference_manifest_sha256')}, the score dir "
                   f"holds {man.get('sha256')}")
    ver = ((comp.get("contract") or {}).get("reference") or {}).get("version")
    cur = RL.reference_version(out, role)
    if ver is None or ver != cur:
        bad.append(f"{role} scored against reference version {ver!r}, the run's current version is {cur!r}")
    if man and not man.get("fresh"):
        src = ((lock.get("core") or {}).get("references") or {}).get(role) or {}
        if str(man.get("source")) != str(src.get("path")) or \
                {n: f.get("source_records_sha256") for n, f in (man.get("files") or {}).items()} != src.get("source_sha256"):
            bad.append(f"{role} reference was imported from {man.get('source')}, the run lock binds {src.get('path')} "
                       "(or its source hashes differ)")
    try:
        REF.verify_files(man, Path(score_dir) / "reference")
    except (SystemExit, KeyError) as e:
        bad.append(f"{role} reference files: {str(e)[:200]}")
    return comp, bad


def verify(out: Path, score_dir: Path, role: str, card_dir: Path | None = None, binding: dict | None = None,
           arm_inputs: dict | None = None, eb_dir: Path | None = None, need_audit: bool | None = None) -> dict:
    """-> {"ok", "problems", "links": {...}}; never raises for a broken link (callers decide)."""
    from rse import degen as DEG
    from rse import gates as GA
    from rse import publish as PB
    from rse import runlock as RL
    from rse import readouts as R
    out = Path(out)
    bad, links = [], {}
    try:
        lock = RL.load(out)
    except SystemExit as e:
        return {"ok": False, "problems": [str(e)], "links": {}}
    links["run_lock"] = lock["core_sha"]
    st = DEG.state(out / "guard", out)
    links["guard"] = {k: st[k] for k in ("calibration", "lock_binding", "stability", "hash")}
    if not st["complete"]:
        bad.append(f"guard step not complete: {links['guard']}")
    comp, b = score_link(out, Path(score_dir), role, lock)
    bad += b
    cp = Path(score_dir) / R.COMPLETE
    comp_sha = _sha(cp) if cp.exists() else None
    links["score_complete_sha256"] = comp_sha
    gate = None
    try:
        gate = GA.require(Path(score_dir), role)
        links["stage_gate_sha256"] = gate_sha(gate)
    except SystemExit as e:
        bad.append(f"{role} stage gate: {str(e)[:300]}")
    if card_dir is not None:
        try:
            rec_sha = PB.verify(Path(card_dir), need_audit=(role == "E_a") if need_audit is None else need_audit)
            rec = json.loads((Path(card_dir) / PB.RECORD).read_text())
            links["experience"] = rec_sha
            want = {"score_complete_sha256": comp_sha, "stage_gate_sha256": links.get("stage_gate_sha256"),
                    "score_dir": run_rel(out, Path(score_dir)), "eval_set": role,
                    "run_lock_core_sha": lock["core_sha"], "guard_calibration": lock.get("guard_calibration"),
                    "reference_manifest_sha256": comp.get("reference_manifest_sha256")}
            for k, v in want.items():
                if rec.get(k) != v or v is None:
                    bad.append(f"the publication {card_dir} records {k}={str(rec.get(k))[:80]}, the current chain has "
                               f"{str(v)[:80]} (an experience of another scoring / gate / run is never adopted)")
            for arm, d in (rec.get("arm_inputs_sha256") or {}).items():
                got = arm_inputs_digest(Path(card_dir) / "experience" / f"{arm}.txt", Path(card_dir) / "experience" / arm)
                if got != d:
                    bad.append(f"{arm}: the published inputs changed after publication")
            for arm, (txt, hd) in (arm_inputs or {}).items():
                got = arm_inputs_digest(Path(txt), Path(hd))
                if got != (rec.get("arm_inputs_sha256") or {}).get(arm):
                    bad.append(f"{arm}: the text / directory this launch reads ({txt}, {hd}) are not the published "
                               "inputs")
            links["arm_inputs_sha256"] = rec.get("arm_inputs_sha256")
        except SystemExit as e:
            bad.append(f"experience publication {card_dir}: {str(e)[:300]}")
    if binding is not None:
        want = {"run_lock": lock["core_sha"], "guard_calibration": lock.get("guard_calibration")}
        if card_dir is not None:
            want.update(reference=comp.get("reference_manifest_sha256"), experience=links.get("experience"))
        for k, v in want.items():
            if binding.get(k) != v or v is None:
                bad.append(f"launch binding {k}={binding.get(k)} != the current chain's {v}")
    if eb_dir is not None:
        b_comp, b2 = score_link(out, Path(eb_dir), "E_b", lock)
        bad += b2
        if Path(score_dir).resolve().parent.parent != Path(eb_dir).resolve().parent.parent or \
                RL.find_out(Path(score_dir)) != RL.find_out(Path(eb_dir)):
            bad.append(f"the E_a score dir {score_dir} and the E_b score dir {eb_dir} are not of the same run dir")
        for k in ("run_lock_core_sha", "guard_calibration"):
            if comp.get(k) != b_comp.get(k):
                bad.append(f"E_a and E_b completion records differ in {k} ({comp.get(k)} vs {b_comp.get(k)})")
    return {"ok": not bad, "problems": bad, "links": links}


def require(*a, **k) -> dict:
    r = verify(*a, **k)
    if not r["ok"]:
        raise SystemExit("rse.chain: the run's chain does not verify:\n  - " + "\n  - ".join(r["problems"][:20]))
    return r
