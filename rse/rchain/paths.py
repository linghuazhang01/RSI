"""The rchain run-dir layout (spec section 1). One chain per (domain, root).

    R/run_lock.json   chain lock (iteration 'rchain')          R/chain.json   sealed chain record
    R/roles/          screen.json (sorted screen ids), roles.json
    R/view/           session data view (RSI_DATA_VIEW of every session launch)
    R/edits/          g<NN>_<name>.<ext> and g<NN>_<name>__random.<ext> (accepted edit + its matched random)
    R/gens/g<NN>/     one generation = one scoring run dir (GenPaths)
    R/gens/g<NN>/fork.json, arms/<A>/   a forked generation (rse.rchain.fork): K sibling arms; GenPaths(..., arm=A) is
                      one arm (its own lock / experience / probe / sessions / collect / seeds / filter / state, the
                      generation's guard / health / frozen / diagnosis shared); the plain GenPaths of a forked
                      generation resolves those per-arm paths to the CONTINUING arm, so every later step (accept,
                      merge, cards, notes, the next generation's history) reads the continuing arm's records.
    R/final/          the final evaluation (FinalPaths)
    R/logs/, R/gpu_hours.tsv, R/.rchain_lock
"""
from __future__ import annotations

import os
from pathlib import Path

from rse.rchain import config as K


def model_key_nodots() -> str:
    from rse import config as C
    return C.MODEL.replace(".", "")


def default_root(domain: str) -> Path:
    """$RSE_RCHAIN_OUT, else experiment_records/rse_rchain/<domain>/<model key without dots>."""
    from rse import config as C
    if domain not in K.DOMAINS:
        raise SystemExit(f"rse.rchain: unknown domain {domain!r} (domains {K.DOMAINS})")
    v = os.environ.get(K.OUT_ENV)
    if v:
        return Path(v)
    return C.REPO / "experiment_records" / "rse_rchain" / domain / model_key_nodots()


def merged_model_name(domain: str, g: int) -> str:
    """Basename of the merged checkpoint M_{g+1} written by generation g: '<model key>_rchain_<domain>_gNN' (starts
    with the fw01.profile model key, so fw01.profile.model_key resolves the profile of the merged checkpoint)."""
    from rse import config as C
    return f"{C.profile().model_key(C.MODEL)}_rchain_{domain}_g{int(g):02d}"


ARM_RE = r"^[A-Z][A-Za-z0-9]{0,7}$"


def check_arm(arm: str) -> str:
    import re
    if not re.match(ARM_RE, str(arm or "")):
        raise SystemExit(f"rse.rchain: arm label {arm!r} must match {ARM_RE} (e.g. B, P, F)")
    return str(arm)


class GenPaths:
    """gens/g<NN>/: one generation, one scoring run dir (its own run lock and guard calibration on M_g). arm: one arm
    of a forked generation (module doc)."""

    def __init__(self, chain_root, g: int, domain: str | None = None, arm: str | None = None):
        self.g = int(g)
        if self.g < 1:
            raise SystemExit(f"rse.rchain: generation {g} < 1")
        self.chain_root = Path(chain_root)
        self.domain = domain
        self.gen_root = self.chain_root / "gens" / f"g{self.g:02d}"
        self.fork_record = self.gen_root / "fork.json"
        self.arm = check_arm(arm) if arm is not None else None
        g_ = self.gen_root
        self.root = g_ / "arms" / self.arm if self.arm else g_
        r = self.root
        self.lock = r / "run_lock.json"
        self.guard = g_ / "guard"
        self.guard_calib = self.guard / "calibration_v3.json"
        self.health = g_ / "health"
        self.health_s = g_ / "health_s"
        self.frozen = g_ / "frozen.json"
        self.diagnosis = g_ / "diagnosis.json"
        self.diagnosis_delta = g_ / "diagnosis_delta.json"
        # per-arm paths: an arm's own dir; the plain paths of a forked generation -> the continuing arm's dir
        self.continuing_arm = None
        a = r
        if self.arm is None and self.fork_record.exists():
            import json
            try:
                cont = json.loads(self.fork_record.read_text()).get("continue")
            except ValueError:
                cont = None
            if cont:
                self.continuing_arm = check_arm(cont)
                a = g_ / "arms" / self.continuing_arm
        self.arm_root = a
        self.experience = a / "experience"
        self.probe = a / "probe"
        self.sessions = a / "sessions"
        self.session_run = self.sessions / f"rchain_g{self.g:02d}"
        self.collect = a / "collect"
        self.candidates = self.collect / "candidates.json"
        self.seeds = a / "seeds"
        self.seeds_record = self.seeds / "seeds.json"
        self.filter = a / "filter.json"
        self.fork_gate = g_ / "fork_gate"
        self.fork_readout = g_ / "fork_readout.json"
        self.fork_report = g_ / "fork_report.md"
        self.gate = r / "gate"
        self.gate_H = self.gate / "H"
        self.gate_V = self.gate / "V"
        self.gate_record = self.gate / "gate.json"
        self.gate_report = self.gate / "report.md"
        self.accept = r / "accept.json"
        self.model_parent = r / "model"
        self.model_record = r / "model.json"
        self.cards = r / "cards"
        self.notes = self.cards / "notes.md"
        self.state = r / "state.json"
        self.logs = r / "logs"

    @property
    def model_dir(self) -> Path:
        """model/<model key>_rchain_<domain>_g<NN>/ (the merged M_{g+1}; written only if an edit is accepted)."""
        if self.domain is None:
            raise SystemExit("rse.rchain: GenPaths.model_dir needs the domain (ChainPaths.gen(g) sets it)")
        return self.model_parent / merged_model_name(self.domain, self.g)

    def stage(self, name: str) -> Path:
        return self.root / name


class FinalPaths:
    """final/: the final evaluation (once, after the chain stopped)."""

    def __init__(self, chain_root):
        self.chain_root = Path(chain_root)
        self.root = self.chain_root / "final"
        r = self.root
        self.lock = r / "run_lock.json"
        self.guard = r / "guard"
        self.guard_calib = self.guard / "calibration_v3.json"
        self.adapters = r / "adapters"
        self.selection = r / "selection"
        self.frozen = r / "frozen.json"
        self.H = r / "H"
        self.V = r / "V"
        self.record = r / "final.json"
        self.report = r / "report.md"
        self.state = r / "state.json"
        self.logs = r / "logs"


class ChainPaths:
    """R: the chain root."""

    def __init__(self, root, domain: str | None = None):
        self.root = Path(root)
        self.domain = domain
        r = self.root
        self.lock = r / "run_lock.json"
        self.record = r / "chain.json"
        self.roles = r / "roles"
        self.screen_ids = self.roles / "screen.json"
        self.roles_record = self.roles / "roles.json"
        self.view = r / "view"
        self.edits = r / "edits"
        self.gens = r / "gens"
        self.final = r / "final"
        self.logs = r / "logs"
        self.gpu_hours = r / "gpu_hours.tsv"
        self.busy = r / ".rchain_lock"

    def gen(self, g: int, arm: str | None = None) -> GenPaths:
        return GenPaths(self.root, g, self.domain, arm=arm)

    def final_paths(self) -> FinalPaths:
        return FinalPaths(self.root)

    def edit_file(self, g: int, name: str, ext: str, random: bool = False) -> Path:
        return self.edits / f"g{int(g):02d}_{name}{'__random' if random else ''}.{ext.lstrip('.')}"
