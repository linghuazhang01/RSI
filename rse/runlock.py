"""The run lock of one iter-1 run: $OUT/run_lock.json (iter-1 decision 5).

    core     created by the preflight of the smoke stage, before any GPU work, and never changed:
             model key and checkpoint fingerprint (real: content fingerprint of the resolved checkpoint; mock:
             'mock:<model>'), mock flag, GDN prefill kernel backend, the role item files' manifest hash, and per iter-0
             reference dir (ea_hist / eb_main / smoke_hist) its source path and the SHA-256 of every source records
             file (the full fingerprint check passed with the grading interpreter, rse.reference.verify_source).
             core_sha = its hash = the 'run_lock' every session launch is bound to (rse.binding.run_lock).
    added    once, by the smoke stage: 'guard_calibration' (calibration hash; the stored 8 x 20 parent runs re-derive the
             stable set, fw01.degeneracy.verify_calibration) and 'runtime' (vLLM version, effective server flags,
             backend of the first server launch). A field that exists must never change.
Every later stage and gate 0 call verify(): same core, and every value it is given equals the locked one.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

NAME = "run_lock.json"


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def path(out: Path) -> Path:
    return Path(out) / NAME


def load(out: Path) -> dict:
    p = path(out)
    if not p.exists():
        raise SystemExit(f"rse.runlock: {p} missing (the preflight of 00_smoke.sh creates it)")
    lk = json.loads(p.read_text())
    if _sha(lk.get("core")) != lk.get("core_sha"):
        raise SystemExit(f"rse.runlock: {p} core was edited (hash mismatch)")
    return lk


def _write(out: Path, lk: dict) -> None:
    p = path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(lk, indent=1, sort_keys=True))
    os.replace(tmp, p)


def create(out: Path, core: dict) -> dict:
    """Create the lock, or verify an existing one has exactly this core."""
    p = path(out)
    if p.exists():
        lk = load(out)
        if lk["core"] != json.loads(json.dumps(core, default=str)):
            diff = sorted(k for k in set(lk["core"]) | set(core) if lk["core"].get(k) != core.get(k))
            raise SystemExit(f"rse.runlock: {p} was created for another run (fields differ: {diff}); use a new RSE_OUT")
        return lk
    lk = {"core": json.loads(json.dumps(core, default=str)), "core_sha": _sha(core)}
    _write(out, lk)
    return lk


def add(out: Path, key: str, value) -> dict:
    """Add field `key` once; an existing value must be equal."""
    lk = load(out)
    v = json.loads(json.dumps(value, default=str))
    if key in lk:
        if lk[key] != v:
            raise SystemExit(f"rse.runlock: {key} is locked to {str(lk[key])[:200]}, got {str(v)[:200]} "
                             "(changed between stages: refused)")
        return lk
    lk[key] = v
    _write(out, lk)
    return lk


def verify(out: Path, **want) -> dict:
    """Every given value equals the locked one (core fields by name, or the added fields); a missing locked field
    is an error."""
    lk = load(out)
    bad = []
    for k, v in want.items():
        v = json.loads(json.dumps(v, default=str))
        have = lk["core"].get(k) if k in lk["core"] else lk.get(k, "<absent>")
        if have != v:
            bad.append(f"{k}: locked {str(have)[:160]}, this stage {str(v)[:160]}")
    if bad:
        raise SystemExit("rse.runlock: this stage does not match the run lock " + str(path(out)) + ":\n  - "
                         + "\n  - ".join(bad))
    return lk


IMPORTED_REFERENCE = "iter0"                # the reference version of an imported iter-0 reference


def reference_version(out: Path, role: str) -> str | None:
    """The CURRENT reference version of `role` (last entry of reference_versions[role]); None before any scoring."""
    v = (load(out).get("reference_versions") or {}).get(role) or []
    return v[-1] if v else None


def add_reference_version(out: Path, role: str, version: str) -> dict:
    """reference_versions[role]: an append-only list; the current version is the last. A new version (a re-run
    reference in a new score dir) is appended once; going back to an earlier version is refused."""
    lk = load(out)
    rv = dict(lk.get("reference_versions") or {})
    cur = list(rv.get(role) or [])
    if cur and cur[-1] == version:
        return lk
    if version in cur:
        raise SystemExit(f"rse.runlock: reference version {version!r} of {role} was superseded by {cur[-1]!r}; going "
                         "back is refused")
    rv[role] = cur + [version]
    lk["reference_versions"] = rv
    _write(out, lk)
    return lk


def check_reference_version(out: Path, role: str, version: str) -> None:
    cur = reference_version(out, role)
    if cur is not None and cur != version:
        raise SystemExit(f"rse.runlock: {role} is scored against reference version {version!r}, but the run's current "
                         f"version is {cur!r} (a score dir of a superseded reference is never used)")


def runtime_key(rt: dict | None, mock: bool) -> dict:
    """The part of a launch's runtime identity that must be the same in every stage (vLLM version, effective server
    flags, GDN backend); mock: the backend only."""
    from rse.reference import backend_of
    rt = rt or {}
    if mock:
        return {"mock": True, "backend": rt.get("gdn_prefill_backend") or backend_of(rt)}
    return {"vllm": rt.get("vllm"), "args": rt.get("args"), "backend": backend_of(rt)}


def find_out(score_dir: Path) -> Path | None:
    """The run dir ($OUT) of a score dir: the nearest parent holding run_lock.json."""
    p = Path(score_dir).resolve()
    for q in [p] + list(p.parents):
        if (q / NAME).exists():
            return q
    return None
