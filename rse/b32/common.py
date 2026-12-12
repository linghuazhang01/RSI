"""b32 shared helpers: run-dir paths, hashing, sealed records, CLI argument helpers, the per-run-dir lock."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from rse.b32 import config as K


class Paths:
    """The layout of one b32 run dir (one domain, one generation)."""

    def __init__(self, run_dir):
        self.run = Path(run_dir)
        self.guard = self.run / "guard"
        self.guard_calib = self.guard / "calibration_v3.json"
        self.health = self.run / "health"
        self.gate = self.health / "gate.json"
        self.gate_override = self.health / "gate_override.json"
        self.headroom = self.run / "headroom" / "frozen.json"
        self.s_extra = self.run / "s_extra"
        self.build = self.run / "build"
        self.eval = self.run / "eval"
        self.solved = self.run / "solved"
        self.followup = self.run / "followup"
        self.calib = self.run / "calibration"
        self.analysis = self.run / "analysis"
        self.done = self.run / "done"
        self.logs = self.run / "logs"


def sha(obj) -> str:
    """Full sha256 of the sorted-key JSON of obj."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def sha_ids(ids) -> str:
    """sha256 of json.dumps(sorted(ids)) (= rse.sets.sha = rse.lcb.sets.sha)."""
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, obj) -> None:
    """Atomic JSON write."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)


def sealed(obj: dict) -> dict:
    """obj + record_sha256 (the hash of everything else)."""
    body = {k: v for k, v in obj.items() if k != "record_sha256"}
    body = json.loads(json.dumps(body, default=str))
    return dict(body, record_sha256=sha(body))


def load_sealed(p, what: str) -> dict:
    """A sealed record; refused when missing or edited after it was written."""
    p = Path(p)
    if not p.exists():
        raise SystemExit(f"rse.b32: {p} missing ({what})")
    d = json.loads(p.read_text())
    if sha({k: v for k, v in d.items() if k != "record_sha256"}) != d.get("record_sha256"):
        raise SystemExit(f"rse.b32: {p} was edited after it was written ({what})")
    return d


def default_gpus() -> str:
    return os.environ.get("RSE_GPUS") or "0,1,2,3,4,5,6,7"


def add_common(p, gpu: bool = False) -> None:
    """--domain (default $RSE_B32_DOMAIN; an error when neither is given), --run-dir (required), --mock, and --gpus
    (default $RSE_GPUS or 0..7). Non-GPU commands accept --gpus too (hidden, ignored) so the scripts can pass one
    argument list (BARGS) to every command."""
    import argparse
    env = os.environ.get(K.DOMAIN_ENV)
    if env is not None and env not in K.DOMAINS:
        env = None                                    # an invalid env value: --domain becomes required
    p.add_argument("--domain", choices=K.DOMAINS, default=env, required=env is None,
                   help=f"code | math (default ${K.DOMAIN_ENV})")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--gpus", default=default_gpus(),
                   help="physical GPU indices, one vLLM replica each" if gpu else argparse.SUPPRESS)


def gpus(s) -> list:
    if isinstance(s, (list, tuple)):
        return [int(x) for x in s]
    return [int(x) for x in str(s).split(",") if x.strip()]


def domain_of(a):
    from rse.b32 import domain as D
    return D.get(a.domain)


class run_dir_lock:
    """The per-run-dir lock of the scripts (i2_common.sh: mkdir <run>/.i2_lock), for commands run by hand."""

    def __init__(self, run_dir):
        self.d = Path(run_dir) / ".i2_lock"

    def __enter__(self):
        try:
            self.d.mkdir()
        except FileExistsError:
            raise SystemExit(f"{self.d} exists: a script is running on this run dir (or a killed one left it: check, "
                             "then remove)") from None
        except FileNotFoundError:
            raise SystemExit(f"{self.d.parent} is not a run dir") from None
        (self.d / "owner").write_text(f"{os.getpid()} rse/b32/cli.py\n")
        return self

    def __exit__(self, *exc):
        import shutil
        shutil.rmtree(self.d, ignore_errors=True)
        return False


def model_key(model: str | None = None) -> str:
    from rse import config as C
    return (model or C.MODEL).replace(".", "")


def default_run_dir(domain: str) -> Path:
    """$RSE_B32_OUT, else experiment_records/rse_b32/<domain>/<model key> (e.g. qwen35-9b)."""
    from rse import config as C
    if domain not in K.DOMAINS:
        raise SystemExit(f"rse.b32: unknown domain {domain!r}")
    v = os.environ.get(K.OUT_ENV)
    if v:
        return Path(v)
    return C.REPO / "experiment_records" / "rse_b32" / domain / model_key()
