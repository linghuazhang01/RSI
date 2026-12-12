"""rchain roles and the domain object every part uses (spec section 3).

Scoring role names:
    math  screen 'E_a' restricted to rse.b32 MathDomain ids('S') (E_a minus the known-defective gold answers, 279);
          fold k 'rchain_math:G_k' (rse/data/sets_rchain_math.json); final 'rchain_math:G_final' (300 never-scored
          items outside G_1..G_5 and Hc_pool, rse.rchain.folds; impl audit 2026-12-12 finding 1: E_b is NOT the final
          role, iter-1 selected the AT_t10 lead / seed family / N_0 on it; E_b is a development set rchain never uses)
    code  screen 'T_S' (600 TACO-Verified, rse.b32 CodeDomain ids('S')); fold k 'rchain_code:G_k'
          (rse/data/sets_rchain_code.json, Part C: rse.rchain.taco_folds); final 'L_E' (282 LiveCodeBench v6).
          LiveCodeBench is used ONLY by the final evaluation.

RchainDomain(domain, e_role) pairs the screen role ('S') with one evaluation role ('E'): e_role 'fold:<k>' (gate fold
G_k of generation k) or 'final'. It never imports rse.taco / rse.lcb on the math path (code imports are inside code
branches). Every scoring stage refuses ids outside its role and a run dir that is not an rchain gen / final run dir of
this domain and model.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from rse.rchain import config as K

CODE_FOLD_PREFIX = "rchain_code:"
MOCK_FOLDS_MANIFEST_ENV = "RSE_RCHAIN_MOCK_FOLDS_MANIFEST"
ROLE_KEYS = ("S", "E")


def _sha_ids(ids) -> str:
    from rse.b32 import common as CM
    return CM.sha_ids(ids)


def _check_domain(domain: str) -> str:
    if domain not in K.DOMAINS:
        raise SystemExit(f"rse.rchain: unknown domain {domain!r} (domains {K.DOMAINS})")
    return domain


def _b32(domain: str):
    from rse.b32 import domain as BD
    return BD.get(domain)


def _pick(d: dict) -> dict:
    ids = sorted(d["ids"])
    return {"role": d["role"], "ids": ids, "sha256": _sha_ids(ids), "n": len(ids)}


# ---------------------------------------------------------------- code fold manifest (built by Part C)
def code_folds_manifest_path() -> Path:
    """rse/data/sets_rchain_code.json, or (RSE_MOCK=1 only) $RSE_RCHAIN_MOCK_FOLDS_MANIFEST."""
    v = os.environ.get(MOCK_FOLDS_MANIFEST_ENV)
    if v:
        if os.environ.get("RSE_MOCK") != "1":
            raise SystemExit(f"rse.rchain: {MOCK_FOLDS_MANIFEST_ENV} is a laptop-only switch (RSE_MOCK=1)")
        return Path(v)
    return K.CODE_FOLDS_MANIFEST


def code_folds_manifest() -> dict:
    p = code_folds_manifest_path()
    if not p.exists():
        raise SystemExit(f"rse.rchain: {p} missing (scripts/rse/rchain_taco_folds.sh on the server)")
    m = json.loads(p.read_text())
    if m.get("mock") and os.environ.get("RSE_MOCK") != "1":
        raise SystemExit("rse.rchain: the code fold manifest is a synthetic mock manifest: refused outside RSE_MOCK=1")
    for k, ids in (m.get("folds") or {}).items():
        if _sha_ids(ids) != (m.get("sha256") or {}).get(k):
            raise SystemExit(f"rse.rchain: {p}: fold {k} does not match its recorded hash")
    if int(m.get("n_folds", -1)) != len(m.get("folds") or {}):
        raise SystemExit(f"rse.rchain: {p}: n_folds {m.get('n_folds')} != {len(m.get('folds') or {})} folds")
    return m


def fold_manifest_sha(domain: str) -> str:
    import hashlib
    p = K.MATH_FOLDS_MANIFEST if domain == "math" else code_folds_manifest_path()
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- role helpers
def screen(domain: str) -> dict:
    return _pick(_b32(_check_domain(domain)).ids("S"))


def final(domain: str) -> dict:
    if _check_domain(domain) == "math":
        from rse.rchain import folds as F
        return F.final_role()
    return _pick(_b32(domain).ids("E"))


def n_folds(domain: str, mock: bool = False) -> int:
    if _check_domain(domain) == "math":
        from rse.rchain import folds as F
        return int(F.load()["n_folds"])
    return int(code_folds_manifest()["n_folds"])


def fold(domain: str, k: int) -> dict:
    if _check_domain(domain) == "math":
        from rse.rchain import folds as F
        return F.fold(k)
    m = code_folds_manifest()
    name = f"G_{int(k)}"
    if name not in m["folds"]:
        raise SystemExit(f"rse.rchain: code fold {name} does not exist (n_folds {m['n_folds']})")
    ids = sorted(m["folds"][name])
    bad = [i for i in ids if not str(i).startswith("taco/")]
    if bad:
        raise SystemExit(f"rse.rchain: code fold {name} holds ids outside the taco/ namespace (e.g. {bad[0]})")
    return {"role": f"{CODE_FOLD_PREFIX}{name}", "ids": ids, "sha256": _sha_ids(ids), "n": len(ids)}


def load_items(role: str) -> dict:
    """Dispatch target of rse.i2.sets2.load_items for 'rchain_math:' and 'rchain_bench:' roles."""
    if role.startswith("rchain_bench:"):
        from rse.rchain import bench as BE
        return BE.load_items(role)
    from rse.rchain import folds as F
    return F.load_items(role)


def parse_e_role(e_role: str) -> tuple[str, int | None]:
    if e_role == "final":
        return "final", None
    if e_role == "bench":
        return "bench", None
    if e_role.startswith("fold:"):
        k = int(e_role.split(":", 1)[1])
        if k < 1:
            raise SystemExit(f"rse.rchain: fold index {k} < 1")
        return "fold", k
    raise SystemExit(f"rse.rchain: e_role {e_role!r} must be 'fold:<k>', 'final' or 'bench'")


def check_run_lock(run_dir, domain: str, mock: bool, model_path=None, bench: bool = False) -> dict:
    """The lock check of every rchain scoring stage: an rchain generation or final run dir of this domain and mock
    mode, served on this model (when given)."""
    from rse import runlock as RL
    lk = RL.load(Path(run_dir))
    core = lk["core"]
    from rse.rchain import bench as BE
    if bench != (core.get("iteration") == BE.ITERATION):
        raise SystemExit(f"rse.rchain: the AIME bench role is scored only in the bench run dir and nothing else is "
                         f"scored there ({run_dir}: iteration {core.get('iteration')!r}): refused")
    if core.get("iteration") not in (K.GEN_ITERATION, K.FINAL_ITERATION, BE.ITERATION):
        raise SystemExit(f"rse.rchain: {run_dir} is not an rchain generation / final run dir "
                         f"(iteration {core.get('iteration')!r})")
    if core.get("domain") != domain:
        raise SystemExit(f"rse.rchain: {run_dir} is of domain {core.get('domain')!r}, not {domain!r}")
    if bool(core.get("mock")) != bool(mock):
        raise SystemExit(f"rse.rchain: {run_dir} has core mock {core.get('mock')!r}, this step mock {bool(mock)!r}")
    if model_path is not None and str(core.get("model_path")) != str(model_path):
        raise SystemExit(f"rse.rchain: {run_dir} serves {core.get('model_path')}, this stage {model_path}: refused")
    return lk


# ---------------------------------------------------------------- the domain object
class RchainDomain:
    """Screen role 'S' + one evaluation role 'E' (a gate fold or the final role) of one domain."""

    def __init__(self, domain: str, e_role: str, *, model_path=None, mock: bool = False):
        self.name = _check_domain(domain)
        self.e_kind, self.k = parse_e_role(e_role)
        self.e_role = e_role
        self.model_path = None if model_path is None else str(model_path)
        self.mock = bool(mock)
        self._ids = {}
        if self.name == "math":
            self.dataset = "simple_math_pool"
            s_name = "E_a"
            e_name = "rchain_math:G_final" if self.e_kind == "final" else f"rchain_math:G_{self.k}"
            if self.e_kind == "bench":
                from rse.rchain import bench as BE
                e_name = BE.ROLE
        else:
            if self.e_kind == "bench":
                raise SystemExit("rse.rchain: the AIME bench is a math-chain readout")
            self.dataset = "taco_verified"
            s_name = "T_S"
            e_name = "L_E" if self.e_kind == "final" else f"{CODE_FOLD_PREFIX}G_{self.k}"
        self.role_names = {"S": s_name, "E": e_name}
        from rse.b32 import config as BK
        self.prompt_tokens = BK.PROMPT_TOKENS[self.name]

    # ---- ids / items
    def ids(self, role: str) -> dict:
        if role not in ROLE_KEYS:
            raise SystemExit(f"rse.rchain: unknown role {role!r} (roles {ROLE_KEYS})")
        if role not in self._ids:
            if role == "S":
                d = screen(self.name)
            elif self.e_kind == "bench":
                from rse.rchain import bench as BE
                d = BE.role()
            elif self.e_kind == "final":
                d = final(self.name)
            else:
                d = fold(self.name, self.k)
            if d["role"] != self.role_names[role]:
                raise SystemExit(f"rse.rchain: role {role} resolved to {d['role']}, expected {self.role_names[role]}")
            self._ids[role] = d
        return dict(self._ids[role])

    def role_ids(self, role: str) -> list:
        out = []
        for p in role.split("+"):
            out += self.ids(p)["ids"]
        return sorted(out)

    def score_role(self, role: str) -> str:
        parts = role.split("+")
        if not parts or any(p not in ROLE_KEYS for p in parts) or len(set(parts)) != len(parts):
            raise SystemExit(f"rse.rchain: unknown role {role!r} (S, E or S+E)")
        if self.name == "code" and len(parts) > 1:
            raise SystemExit("rse.rchain code: one tests source per stage (S and E are separate stages)")
        return "+".join(self.role_names[p] for p in parts)

    def stage_dataset(self, role: str) -> str | None:
        if self.name == "math":
            return None
        return "lcb_v6" if self.score_role(role) == "L_E" else "taco_verified"

    def check_stage_ids(self, role: str, ids: list) -> None:
        allowed = set(self.role_ids(role))
        bad = sorted(set(ids) - allowed)
        if bad:
            raise SystemExit(f"rse.rchain {self.name}: {len(bad)} id(s) outside role {role} in a stage of that role "
                             f"(e.g. {bad[0]}): refused")

    def check_stage_spec(self, spec: dict, role: str, where) -> None:
        want = self.score_role(role)
        if spec.get("role") != want:
            raise SystemExit(f"rse.rchain {self.name}: {where} scored role {spec.get('role')!r}, not {want!r}")
        ds = self.stage_dataset(role)
        if ds is not None and spec.get("dataset") != ds:
            raise SystemExit(f"rse.rchain {self.name}: {where} is of dataset {spec.get('dataset')!r}, not {ds!r}")

    def _source(self, score_role: str):
        """The rse.lcb.score item source of a code role (None = LiveCodeBench)."""
        if score_role == "T_S":
            from rse.b32 import domain as BD
            BD.taco_manifest()
            return BD.TacoSource(BD.taco_manifest_path())
        if score_role.startswith(CODE_FOLD_PREFIX):
            from rse.rchain import taco_folds as TF          # Part C
            return TF.FoldSource()
        if score_role == "L_E":
            return None
        raise SystemExit(f"rse.rchain code: no item source for role {score_role!r}")

    def items(self, role: str) -> dict:
        """{id: row with 'messages'} of 'S', 'E' or 'S+E' (real runs only)."""
        want = self.role_ids(role)
        if self.name == "math":
            from rse.i2 import sets2 as S2
            rows = S2.load_items(self.score_role(role))
        else:
            sr = self.score_role(role)
            src = self._source(sr)
            if src is None:
                from rse.lcb import score as LS
                rows = LS.load_items(sr)
            else:
                rows = src.load_items(sr)
        miss = [i for i in want if i not in rows]
        if miss:
            raise SystemExit(f"rse.rchain {self.name}: {len(miss)} ids of role {role} have no item row (e.g. {miss[0]})")
        return {i: rows[i] for i in want}

    def meta(self, ids: list, mock: bool = False) -> dict:
        if self.name == "math":
            return {}
        taco = [i for i in ids if str(i).startswith("taco/")]
        out = {}
        s_ids = set(self.ids("S")["ids"])
        if taco:
            from rse.b32 import domain as BD
            ts = [i for i in taco if i in s_ids]
            fo = [i for i in taco if i not in s_ids]
            if ts:
                out.update(BD.TacoSource(BD.taco_manifest_path()).meta(ts, mock))
            if fo:
                try:
                    out.update(self._source(self.role_names["E"]).meta(fo, mock))
                except SystemExit:
                    if not mock:
                        raise
        return out

    # ---- health / selection stages
    def health_stages(self) -> list:
        """[(stage dir name, role)]: math one stage on S+E; code health = E, health_s = S (one tests source each)."""
        if self.name == "math":
            return [("health", "S+E")]
        return [("health", "E"), ("health_s", "S")]

    def health_stage(self, role: str) -> str:
        if role not in ROLE_KEYS:
            raise SystemExit(f"rse.rchain: unknown role {role!r}")
        for st, r in self.health_stages():
            if role in r.split("+"):
                return st
        raise SystemExit(f"rse.rchain {self.name}: no health stage holds role {role}")

    # ---- scoring
    def score(self, stage_dir, *, run_dir, label: str, role: str, ids: list, adapters: list, blocks: dict,
              selection: dict | None, keep_tokens: bool, gpus: list, mock: bool, cap: int, concurrency: int,
              max_lora_rank: int = 64, max_loras: int | None = None, priority: dict | None = None) -> dict:
        """One scoring stage (rse.i2.score.run for math, rse.lcb.score.run for code) on self.model_path. priority
        (math): expected generated tokens per item -> longest-expected-first submission (code orders by its own
        health costs)."""
        if bool(mock) != self.mock:
            raise SystemExit("rse.rchain: score() mock flag differs from the domain's")
        check_run_lock(run_dir, self.name, mock, self.model_path, bench=self.e_kind == "bench")
        self.check_stage_ids(role, ids)
        sr = self.score_role(role)
        from rse.b32 import domain as BD
        adapters = BD._with_blocks(list(adapters), dict(blocks))
        if self.name == "math":
            from rse.i2 import score as SC2
            return SC2.run(Path(stage_dir), label=label, role=sr, ids=list(ids), cap=int(cap), adapters=adapters,
                           gpus=list(gpus), mock=mock, guard_calib=Path(run_dir) / "guard" / "calibration_v3.json",
                           run_dir=Path(run_dir), orig_caps=[], bf_caps=[], selection=selection,
                           keep_tokens=keep_tokens, concurrency=int(concurrency), model_path=self.model_path,
                           max_lora_rank=int(max_lora_rank), max_loras=max_loras, priority=priority)
        from rse.lcb import score as LS
        src = self._source(sr)
        return LS.run(Path(stage_dir), label=label, role=sr, ids=list(ids), adapters=adapters, cap=int(cap),
                      blocks_by_adapter={a["name"]: a["blocks"] for a in adapters}, mock=mock,
                      keep_tokens=keep_tokens, gpus=list(gpus), selection=selection, run_dir=Path(run_dir),
                      concurrency=int(concurrency),
                      lock_fn=lambda rd, m: check_run_lock(rd, self.name, m, self.model_path),
                      concurrency_fn=lambda lk, lab: int(concurrency), source=src, model_path=self.model_path,
                      max_lora_rank=int(max_lora_rank), max_loras=max_loras)

    def records(self, stage_dir, adapter: str):
        from rse.i2 import score as SC2
        return SC2.records(Path(stage_dir), adapter)

    def deps(self):
        from rse.lcb import stage as ST
        cfg = {"ROLES": ROLE_KEYS, "TEST_ROLE": None, "CAP_80K": K.CAP, "SEED": K.SEED, "BLOCK_N": K.BLOCK_N,
               "SELECTION_BLOCKS": list(K.HEALTH_BLOCKS), "COMPARISON_FIRST_BLOCK": max(K.HEALTH_BLOCKS) + 1,
               "DATASET": self.dataset}
        return ST.Deps(cfg, self.ids, lambda r, items_dir=None: self.items(r), None, self.records, None,
                       f"rchain:{self.name}:{self.e_role}")

    def view(self, run_dir, stage: str = "health", require_selection: bool = True):
        """The completed health / selection stage of a run dir (rse.lcb.stage.Health over this domain)."""
        from rse.lcb import stage as ST
        return ST.Health(Path(run_dir) / stage, self.deps(), require_selection=require_selection)

    def gen_spec_base(self, cap: int, keep_tokens: bool, grader_identity: dict | None = None) -> dict:
        """fw01.gen job-spec base fields of a scoring stage of this domain (the caller adds runtime / priority)."""
        from rse import config as C
        base = {"dataset": self.dataset, "cap": int(cap), "seed": C.SEED, "orig_caps": [], "bf": [],
                "decoding": dict(C.DECODING), "block_n": K.BLOCK_N, "keep_tokens": bool(keep_tokens)}
        if self.name == "code":
            from rse.lcb import score as LS
            gid = grader_identity or {"backend": "mock (fw01.gen mock generation; nothing graded)"}
            base.update(grader=LS.job_grader(gid), cap_readout=False)
        return base

    def make_grader(self, out, role: str = "S"):
        """Code only: the LCB grader of a role's tests source."""
        if self.name != "code":
            raise SystemExit("rse.rchain: make_grader is code only (math uses rse.grading)")
        sr = self.score_role(role)
        src = self._source(sr)
        if src is None:
            from rse.lcb import grade as LG
            return LG.make_grader(False, Path(out))
        return src.make_grader(Path(out))

    def install_grader(self, G, out, role: str = "S"):
        """Install the domain's grader into fw01.gen -> restore callable (math: rse.grading strict grader with the
        fault log out/grading_faults.jsonl; code: the LCB grader of the role's tests source)."""
        if self.name == "math":
            from rse import grading as GR
            _, restore = GR.install(G, Path(out) / GR.FAULTS)
            return restore
        from rse.lcb import grade as LG
        g = self.make_grader(out, role)
        g.check_available()
        return LG.install(G, g)

    def grading_summary(self, stage_dir) -> dict:
        from rse.b32 import domain as BD
        return BD.get(self.name).grading_summary(Path(stage_dir))
