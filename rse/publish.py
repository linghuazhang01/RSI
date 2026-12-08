"""Atomic publication of the experience of a history pool (iter-1 decisions 6, 9, 13).

    publish(score_dir, card_dir, writer, mock, n_boot)

1. If <card_dir>/experience_complete.json exists and verifies (every file's SHA-256, no extra file), the locked
   version is kept (resume never rebuilds it). A card_dir WITHOUT a valid record (a crash, an older run) is moved
   aside to <card_dir>.rejected-<time> and never adopted.
2. Otherwise everything is built in <card_dir>.staging: cards + ledger (rse.cards; needs the passing stage gate),
   M_0's notes (rse.notes; the leak loop uses E_a / P / S only), the two arms' experience (rse.history: same
   construction text for both arms; scans of what each arm is sent; per-arm input digests).
3. The completion record (file hashes, the score dir's completion hash, the stage gate, the arm input digests) is
   written INTO the staging dir, which is then renamed to <card_dir> (one rename: either the whole published version
   exists or none). Any failure before (a scan refusal included) leaves no <card_dir>; the staging dir is moved to
   <card_dir>.rejected-<time> for inspection.
4. After a FORMAL publication (the E_a history pool), ONE blind audit of the frozen main-arm inputs against E_b
   (rse.notes.blind_audit) is written to <card_dir>/eb_blind_audit.json. A hit invalidates the round: verify()
   refuses, the main sessions do not start, and nothing is rewritten. The smoke publication (P) is NOT audited
   against E_b (E_b must not decide anything before the formal experience exists); its isolation check is the scan
   of everything each arm is sent (held-out ids, E_a / P texts; rse.history.scan_arm) plus smoke check 2.
The record binds the chain (audit round 2 B6): run lock, guard calibration, the score dir's completion record and
reference manifest, the stage gate, the arm input digests. A kept publication must match the CURRENT completion
record and gate (rse.chain), else it is refused (never rebuilt silently: the main arms may have read it).
verify(card_dir) returns the record's SHA-256 (the main sessions are bound to it: rse.binding.experience).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

RECORD = "experience_complete.json"
AUDIT = "eb_blind_audit.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _files(d: Path) -> dict:
    return {str(p.relative_to(d)): _sha(p) for p in sorted(Path(d).rglob("*"))
            if p.is_file() and p.name not in (RECORD, AUDIT)}


def _aside(d: Path, why: str) -> Path:
    stem = d.name + f".rejected-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    dst, k = d.with_name(stem), 0
    while dst.exists():                          # two rejections within one second never collide
        k += 1
        dst = d.with_name(f"{stem}-{k}")
    os.replace(d, dst)
    (dst / "REJECTED.txt").write_text(why + "\n")
    return dst


def verify(card_dir: Path, need_audit: bool | None = None) -> str:
    """SHA-256 of the completion record when <card_dir> is a complete, unchanged publication (and, for a formal E_a
    publication, its E_b blind audit passed); else SystemExit. need_audit None = by the record's eval set."""
    d = Path(card_dir)
    rp = d / RECORD
    if not rp.exists():
        raise SystemExit(f"rse.publish: {rp} missing: the experience was not published (file existence is not "
                         "completion)")
    rec = json.loads(rp.read_text())
    if need_audit is None:
        need_audit = rec.get("eval_set") != "P"
    have = _files(d)
    if have != rec.get("files"):
        diff = sorted(set(have.items()) ^ set((rec.get("files") or {}).items()))[:5]
        raise SystemExit(f"rse.publish: {d} differs from its completion record ({diff})")
    if need_audit:
        ap = d / AUDIT
        if not ap.exists():
            raise SystemExit(f"rse.publish: {ap} missing: the E_b blind audit did not run")
        a = json.loads(ap.read_text())
        if not a.get("ok") or a.get("record_sha256") != _sha(rp):
            raise SystemExit(f"rse.publish: the E_b blind audit of {d} failed or is stale: the round is invalid "
                             f"({a.get('hits')})")
    return _sha(rp)


def audit(card_dir: Path, mock: bool) -> dict:
    """The one E_b blind audit of the frozen inputs (both arms' prompt texts and every file of their directories)."""
    from rse import notes as NO
    d = Path(card_dir)
    exp = d / "experience"
    texts = {}
    for p in sorted(exp.rglob("*")):
        if p.is_file():
            texts[str(p.relative_to(d))] = p.read_text()
    res = NO.blind_audit(texts, mock)
    res["record_sha256"] = _sha(d / RECORD)
    res["ts"] = time.strftime("%F %T")
    (d / AUDIT).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def publish(score_dir: Path, card_dir: Path, writer_factory, mock: bool, n_boot: int) -> dict:
    from rse import cards as CA
    from rse import gates as GA
    from rse import history as H
    from rse import notes as NO
    from rse import readouts as R
    from rse import chain as CH
    from rse import runlock as RL
    final = Path(card_dir)
    cj0 = json.loads((Path(score_dir) / "candidates.json").read_text())
    formal = cj0["eval_set"] != "P"
    run_dir = RL.find_out(Path(score_dir))
    if run_dir is None:
        raise SystemExit(f"rse.publish: no run lock above {score_dir}")
    if final.exists() and (final / RECORD).exists():
        try:
            verify(final, need_audit=False)
            whole = True
        except SystemExit:
            whole = False
        if whole:
            ch = CH.verify(run_dir, Path(score_dir), cj0["eval_set"], final, need_audit=False)
            stale = [x for x in ch["problems"] if "publication" in x or "inputs" in x]
            if stale:
                raise SystemExit("rse.publish: the existing publication " + str(final) + " does not match the current "
                                 "chain (refused, nothing rebuilt; investigate -- a new versioned card dir is needed):\n  - "
                                 + "\n  - ".join(stale[:8]))
    if final.exists():
        try:
            verify(final, need_audit=False)
            if formal and not (final / AUDIT).exists():
                audit(final, mock)
            sha = verify(final)
            return {"kept": True, "record_sha256": sha}
        except SystemExit as e:
            if (final / RECORD).exists() and (final / AUDIT).exists() and \
                    not json.loads((final / AUDIT).read_text()).get("ok"):
                raise SystemExit(f"rse.publish: the published experience of {final} failed the E_b blind audit; the "
                                 "round is invalid (nothing is rewritten)") from None
            moved = _aside(final, f"not a complete publication: {e}")
            print(json.dumps({"moved_aside": str(moved)}))
    staging = final.with_name(final.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        cj = json.loads((Path(score_dir) / "candidates.json").read_text())
        st = CA.build_cards(Path(score_dir), staging, n_boot)
        writer, srv_stop = writer_factory(staging, st)
        try:
            meta = NO.write_notes(staging, writer, mock)
        finally:
            if srv_stop:
                srv_stop()
        paths = H.build(Path(score_dir), staging, staging / "experience", mock)
        gate = GA.require(score_dir, cj["eval_set"])
        comp = json.loads((Path(score_dir) / R.COMPLETE).read_text())
        lk = RL.load(run_dir)
        rec = {"score_dir": CH.run_rel(run_dir, Path(score_dir)), "eval_set": cj["eval_set"],
               "score_complete_sha256": _sha(Path(score_dir) / R.COMPLETE),
               "stage_gate_sha256": CH.gate_sha(gate),
               "run_lock_core_sha": lk["core_sha"], "guard_calibration": lk.get("guard_calibration"),
               "reference_manifest_sha256": comp.get("reference_manifest_sha256"),
               "eb_blind_audit": "required" if formal else "not applicable (smoke publication on P)",
               "arm_inputs_sha256": {a: v["inputs_sha256"] for a, v in paths.items()},
               "scans": {a: v["scan"] for a, v in paths.items()}, "notes": meta, "published": time.strftime("%F %T")}
        rec["files"] = _files(staging)
        (staging / RECORD).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    except BaseException as e:
        moved = _aside(staging, f"{type(e).__name__}: {e}")
        raise SystemExit(f"rse.publish: experience build / scan failed ({type(e).__name__}: {str(e)[:600]}); nothing "
                         f"published, staging kept at {moved}") from None
    os.replace(staging, final)                 # atomic: the whole version or nothing
    if not formal:
        return {"kept": False, "record_sha256": verify(final), "cards": len(st["cards"]), "notes": meta,
                "experience": {a_: {k: v for k, v in p.items() if k != "scan"} for a_, p in paths.items()}}
    a = audit(final, mock)
    if not a["ok"]:
        raise SystemExit(f"rse.publish: the E_b blind audit found {a['hits']} in the frozen main-arm inputs: the round "
                         "is invalid (stop; nothing is rewritten)")
    return {"kept": False, "record_sha256": verify(final), "cards": len(st["cards"]), "notes": meta,
            "experience": {a_: {k: v for k, v in p.items() if k != "scan"} for a_, p in paths.items()}}
