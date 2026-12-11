"""LiveCodeBench v6 stage after the health check (research-plan/iter-2/plan-v3-livecodebench.md, revision v3.1):
candidate construction on L_S, the frozen L_E hard set, evaluation at the single 80k cap (81,920 tokens), gate G1 for two candidates at 97.5%
(Bonferroni), the offline calibration, and the report. Subcommands (registered into rse/lcb/cli.py by register(), or
standalone: python3 -I rse/lcb/stage.py <cmd> ...):

    hard-check    count the L_E hard items from the health records (no freeze); refuses below MIN_HARD = 80 (plan
                  v3.1: S / E may be re-split once, before any construction) unless --accept-short-hard   CPU
    calibrate     delegated to rse.lcb.calibrate (another owner; lazily imported, absence tolerated)        CPU
    s-extra       optional extra sampling on L_S only (zero adapter, 80k, blocks from 2; token ids kept)       GPU
    build         T1 / C1 + matched randoms from L_S only (rse.lcb.build; F1 as a descriptive extra when
                  RSE_I2_ITER1_RUN is set); stops before any GPU work when there are < 20 mixed L_S items     GPU
    hard-freeze   L_E hard set = items with >= 1 W among the 4 selection samples (health, blocks 0-1, 80k, zero
                  adapter), frozen (ids, selection seeds, record hash); refused once the evaluation has started CPU
    eval          the frozen hard set at 80k: T1,  R-T1, C1, R-C1 (+ F1) and two zero adapters; sample counts
                  recorded in the run lock before the first evaluation trajectory                              GPU
    gate          per candidate dC, dW, dT, L, B, vs random, NI at 80k; 16k / 32k / 64k prefixes (descriptive), G1 at one-sided 97.5%;
                  run verdict; analysis/gate.json + analysis/report.md                                         CPU
    report        re-render analysis/report.md from analysis/gate.json                                          CPU
    eval-rest     OPTIONAL descriptive all-L_E readout (L_E outside the hard set; off by default)           GPU
    estimate      expected GPU-hours of a GPU step from the health stage's measured rate (printed by the scripts)
    health-state / eval-state   for the scripts
    mock-setup    (mock only) a run lock, the mock guard calibration and a mock health stage, so the stage can be
                  tested without the data / health layer (scripts/rse/lcb_mock_e2e.sh)

Sample layout of the evaluation (counts default 8 / 8 / 16, rse.lcb.config seeds: block size 2, selection blocks 0-1,
comparison blocks from 2): two zero adapters zT and zC with ref_samples / 2 samples each on disjoint blocks (zT: 2-5,
zC: 6-9 by default), pooled into ONE reference of 16 samples per item used by both candidates; T1, R-T1 (and the
descriptive F1) use the first cand_samples / 2 blocks of zT, C1 and R-C1 those of zC (common random numbers within each
candidate / random / zero triple). Every (item, sample seed) of the zero adapters is unique; no comparison sample uses a
selection block (checked before any server starts) and the gate refuses any (item, sample seed) shared with a selection
sample. Served per replica: 4-5 adapters + one zero adapter + guard_tiny <= MAX_LORAS = 9.

Gate G1 per candidate (rse.i2 rule, the level changed): pass = L lower bound > 0 AND (cand - matched random) dC lower
bound > 0 AND dT upper bound <= the NI margin; reject = dC upper bound < +5 points; else unresolved (pass checked
first). Every bound is a one-sided 97.5% by-item bootstrap bound (alpha 0.05 split over the two candidates), the
statistic recomputed inside each resample (rse.i2.outcomes.compare). A candidate that was never built (construction
failure, unmatched random pair, over cap) is NOT evaluated: its per-candidate verdict is 'construction_failed' /
'not_built', never a zero-edit 'reject' (2026-12-10 audit). Run verdict: 'pass' if any evaluated candidate passes
(listing which), 'reject' if both were evaluated and reject, 'reject_partial' if the evaluated one rejects and the other
was not built, else 'unresolved'; 'no_usable_candidate' when neither candidate was built (the evaluation is then a
no-op). A built adapter that is unusable at evaluation (guard-rejected) is the zero edit as in rse.i2.

Preconditions in code (2026-12-10 audit): build needs the health gate passed (<run>/health/gate.json) or the recorded
override RSE_LCB_ACCEPT_HEALTH_GATE=1, a hard-check record of this health stage (>= 80 hard items or accepted short),
and item files exported from the current split (else: rerun lcb_00_prepare.sh); eval checks the item files too;
hard-freeze enforces MIN_HARD; the gate checks the counts against the run lock and needs n_boot >= 2000 (real runs).

Data / health contract (owned by the data engineer; coded against, with a mock fallback, see Deps):
rse.lcb.config constants, rse.lcb.sets.load(role), rse.lcb.items.load(role), rse.lcb.score.run / records, and the
completed health stage <run>/health. Everything that reads the health stage goes through Health(stage_dir, deps).
"""
from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":                                 # python3 -I rse/lcb/stage.py: the repo, not this dir
    _here = str(Path(__file__).resolve().parent)
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:] = [p for p in sys.path if p not in (_here, "")]
    sys.path[:0] = [str(_repo), str(_repo / "eval")]

from rse import config as C  # noqa: E402
from rse.i2 import config as K2  # noqa: E402

FALLBACK_CONFIG = {"ROLES": ("L_S", "L_E"), "TEST_ROLE": "L_T", "CAP_80K": 81920, "SEED": 42,
                   "BLOCK_N": 2, "SELECTION_BLOCKS": [0, 1], "COMPARISON_FIRST_BLOCK": 2, "DATASET": "lcb_v6"}
DEFAULT_COUNTS = {"cand_samples": 8, "random_samples": 8, "ref_samples": 16, "ni_margin_points": 3.0}
COUNTS_ENV = "RSE_LCB_COUNTS"
ZERO_OF = {"T1": "zT", "C1": "zC"}
ZEROS = ("zT", "zC")
CANDIDATES = ("T1", "C1")
RANDOM_OF = {"T1": "R-T1", "C1": "R-C1"}
FAMILY = 2
LEVEL = 1 - 0.05 / FAMILY                                  # 0.975: Bonferroni over the two candidates
REJECT_UPPER_POINTS = K2.REJECT_UPPER_POINTS               # +5
MIN_HARD = 80
N_BOOT = 2000
S_EXTRA_SAMPLES = 4
MAX_LORAS = K2.MAX_LORAS
MOCK_ITERATION = "lcb mock setup (rse.lcb.stage)"
FAKE_DEPS_ENV = "RSE_LCB_FAKE_DEPS"
MOCK_FIRST_BLOCK_ENV = "RSE_LCB_MOCK_FIRST_BLOCK"         # mock only: a wrong first comparison block (refusal test)


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)


def _sealed(obj: dict) -> dict:
    body = {k: v for k, v in obj.items() if k != "record_sha256"}
    return dict(body, record_sha256=_sha(body))


def _load_sealed(p: Path, what: str) -> dict:
    if not Path(p).exists():
        raise SystemExit(f"rse.lcb: {p} missing ({what})")
    d = json.loads(Path(p).read_text())
    if _sha({k: v for k, v in d.items() if k != "record_sha256"}) != d.get("record_sha256"):
        raise SystemExit(f"rse.lcb: {p} was edited after it was written ({what})")
    return d


class Paths:
    def __init__(self, run_dir: Path):
        self.run = Path(run_dir)
        self.health = self.run / "health"
        self.s_extra = self.run / "s_extra"
        self.build = self.run / "build"
        self.hard = self.run / "hard"
        self.hard_check = self.hard / "check.json"
        self.frozen = self.hard / "frozen.json"
        self.eval = self.run / "eval"
        self.calib = self.run / "calibration"
        self.analysis = self.run / "analysis"
        self.guard_calib = self.run / "guard" / "calibration_v3.json"


# ---------------------------------------------------------------- the data / scoring contract
class Deps:
    """Access to the data engineer's layer (rse.lcb.config / sets / items / score and the run-lock check). Every
    function of this module takes `deps` so tests inject small fakes; default_deps() builds the real one, or (mock
    only) the in-module fallback."""

    def __init__(self, cfg: dict, sets_load, items_load, score_run, score_records, lock_fn, source: str):
        self.cfg, self.sets_load, self.items_load = dict(cfg), sets_load, items_load
        self.score_run, self.score_records, self.lock_fn, self.source = score_run, score_records, lock_fn, source

    def c(self, k):
        return self.cfg[k]


def default_deps(mock: bool) -> Deps:
    if os.environ.get(FAKE_DEPS_ENV) == "1":
        if not mock:
            raise SystemExit(f"rse.lcb: {FAKE_DEPS_ENV}=1 is a laptop-only switch (mock runs)")
        return mock_deps()
    try:
        from rse.lcb import config as LC
        from rse.lcb import items as LI
        from rse.lcb import score as LSC
        from rse.lcb import sets as LS
    except ImportError as e:
        if mock:
            return mock_deps()
        raise SystemExit(f"rse.lcb: the data / scoring layer (rse.lcb.config, sets, items, score) is not available "
                         f"({e}); it is required for a real run") from e
    cfg = {k: getattr(LC, k) for k in FALLBACK_CONFIG}
    return Deps(cfg, LS.load, LI.load, LSC.run, LSC.records, _contract_lock, "rse.lcb")


def _contract_lock(run_dir: Path, mock: bool) -> dict:
    """The run-lock check of the health layer: rse.lcb.health.lock(run_dir, mock); without it the fallback (the lock
    loads (core hash), its mock flag matches, a 'dataset' core field, when present, is lcb_v6)."""
    try:
        from rse.lcb import health as LH
        fn = getattr(LH, "lock", None)
    except ImportError:
        fn = None
    if fn is not None:
        return fn(Path(run_dir), mock)
    return _fallback_lock(run_dir, mock)


def _fallback_lock(run_dir: Path, mock: bool) -> dict:
    from rse import runlock as RL
    lk = RL.verify(Path(run_dir), mock=bool(mock))
    ds = lk["core"].get("dataset")
    if ds is not None and ds != FALLBACK_CONFIG["DATASET"]:
        raise SystemExit(f"rse.lcb: {run_dir} is a run dir of dataset {ds!r}, not {FALLBACK_CONFIG['DATASET']}")
    return lk


def mock_deps() -> Deps:
    """Laptop fallback of the contract (mock runs only): synthetic L_S / L_E ids (RSE_LCB_MOCK_N_S / _N_E items,
    default 300 each), item rows, and scoring = rse.i2.score.run in mock mode (fw01.gen's synthetic trajectories;
    the run dir = the stage dir's parent)."""
    n = {"L_S": int(os.environ.get("RSE_LCB_MOCK_N_S", "300")), "L_E": int(os.environ.get("RSE_LCB_MOCK_N_E", "300"))}

    def sets_load(role):
        if role not in n:
            raise SystemExit(f"rse.lcb (mock): role {role!r} is sealed or unknown")
        ids = [f"lcbm-{role[-1].lower()}{k:03d}" for k in range(n[role])]
        return {"ids": ids, "sha256": _sha(sorted(ids))}

    def items_load(role, items_dir=None):
        return {i: {"id": i, "prompt": f"mock problem {i}", "messages": [{"role": "user", "content": f"mock {i}"}],
                    "metadata": {"platform": "mock", "difficulty": "medium", "contest_id": "m", "contest_date": "2024",
                                 "starter_code": "", "public_tests": []}} for i in sets_load(role)["ids"]}

    def score_run(stage_dir, *, label, role, ids, adapters, cap, blocks_by_adapter, mock, keep_tokens=False,
                  gpus=None, selection=None):
        from rse.i2 import score as SC2
        if not mock:
            raise SystemExit("rse.lcb: the fallback scorer is mock-only")
        ads = [dict(a, blocks=list(blocks_by_adapter[a["name"]])) for a in adapters]
        run_dir = Path(stage_dir).parent
        return SC2.run(Path(stage_dir), label=label, role=role, ids=list(ids), cap=int(cap), adapters=ads,
                       gpus=list(gpus or [0, 1, 2]), mock=True, guard_calib=run_dir / "guard" / "calibration_v3.json",
                       run_dir=run_dir, selection=selection, keep_tokens=keep_tokens)

    def score_records(stage_dir, adapter):
        from rse.i2 import score as SC2
        return SC2.records(Path(stage_dir), adapter)

    def lock_fn(run_dir, mock):
        lk = _fallback_lock(run_dir, mock)
        if lk["core"].get("iteration") != MOCK_ITERATION:
            raise SystemExit(f"rse.lcb (mock): {run_dir} was not made by mock-setup")
        return lk
    return Deps(FALLBACK_CONFIG, sets_load, items_load, score_run, score_records, lock_fn, "mock fallback")


def _score(deps: Deps, stage_dir: Path, *, selection, **kw):
    """deps.score_run; the selection seed scheme is passed when the scorer accepts it (rse.lcb.score.run and the mock
    fallback both do); this module checks the seed plan itself before calling either way."""
    try:
        params = inspect.signature(deps.score_run).parameters
    except (TypeError, ValueError):
        params = {}
    if "selection" in params:
        kw["selection"] = selection
    return deps.score_run(Path(stage_dir), **kw)


# ---------------------------------------------------------------- run lock
def build_lock_value() -> dict:
    from rse.lcb import build as LB
    return {"config_digest": LB.config_digest(), "min_mixed": LB.MIN_MIXED}


def lock(run_dir: Path, mock: bool, deps: Deps, need_build: bool = False) -> dict:
    """The health layer's run-lock check (every step), then this stage's own fields: 'lcb_build' (construction config
    digest, added by build) must equal this code's when it exists or is required."""
    from rse import runlock as RL
    lk = deps.lock_fn(Path(run_dir), mock)
    lk = RL.load(Path(run_dir))
    if "lcb_build" in lk or need_build:
        if "lcb_build" not in lk:
            raise SystemExit(f"rse.lcb: {run_dir}: no construction recorded in the run lock (run build first)")
        RL.verify(Path(run_dir), lcb_build=build_lock_value())
    return lk


# ---------------------------------------------------------------- preconditions of build / eval (2026-12-10 audit)
HEALTH_GATE_ENV = "RSE_LCB_ACCEPT_HEALTH_GATE"
HEALTH_GATE_FIELDS = ("pass", "W_share", "T_share", "n_hard", "reasons")


def health_gate(run_dir: Path, mock: bool) -> dict | None:
    """The health stage's gate record <run>/health/gate.json (written by the health owner: pass, W_share, T_share,
    n_hard, reasons). None when absent in a mock run (tolerated there only); absent in a real run, or malformed,
    is refused."""
    p = Paths(run_dir).health / "gate.json"
    if not p.exists():
        if mock:
            return None
        raise SystemExit(f"rse.lcb: {p} missing: the health gate (W >= 15%, T <= 5%, >= 80 L_E hard items) has not "
                         "been evaluated (lcb_01_health.sh writes it); build refused")
    try:
        g = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise SystemExit(f"rse.lcb: {p} is not valid JSON ({e})") from e
    miss = [k for k in HEALTH_GATE_FIELDS if k not in g]
    if miss or not isinstance(g.get("pass"), bool):
        raise SystemExit(f"rse.lcb: {p} lacks {miss or ['a boolean pass']} (want {list(HEALTH_GATE_FIELDS)})")
    return g


SHORT_HARD_ENV = "RSE_LCB_ACCEPT_SHORT_HARD"


def short_hard_only(g: dict, env) -> bool:
    """RSE_LCB_ACCEPT_SHORT_HARD=1 accepts a gate that failed on the hard count ONLY (W and T rules passed)."""
    failed = g.get("failed")
    if failed is None:                              # a record without the per-rule list: only n_hard may be short
        failed = ["?"] if any("hard" not in str(r) for r in (g.get("reasons") or [])) else ["hard"]
    return env.get(SHORT_HARD_ENV) == "1" and bool(failed) and set(failed) <= {"hard"}


def recorded_override(run_dir: Path, g: dict) -> dict | None:
    """The health owner's explicit override (rse/lcb/cli.py health-gate-override): gate.json effective_pass with an
    override made for this health stage and split, naming every failed rule, and recorded in the run lock. None when
    absent or invalid."""
    ov = g.get("override")
    if not (g.get("effective_pass") is True and isinstance(ov, dict)):
        return None
    try:
        from rse import runlock as RL
        from rse.lcb import health as H
    except ImportError:
        return None
    st = Paths(run_dir).health / "stage.json"
    if not st.exists():
        return None
    spec = json.loads(st.read_text()).get("spec_sha256")
    try:
        split = H.split_now()
    except SystemExit:
        return None
    if not H._override_ok(ov, g.get("failed") or [], spec, split):
        return None
    try:
        lk = RL.load(Path(run_dir))
    except SystemExit:
        return None
    if lk.get(H.override_key(split)) != H._override_lock_value(ov):
        return None
    return ov


def require_health_gate(run_dir: Path, mock: bool, env: dict | None = None) -> dict:
    """Build refuses unless the health gate passed, or the explicit override RSE_LCB_ACCEPT_HEALTH_GATE=1 is set
    (the user's decision per plan v3.1; recorded in the run lock as 'lcb_health_gate_override' and in
    candidates.json). Returns the record written into the construction provenance."""
    from rse import runlock as RL
    env = os.environ if env is None else env
    g = health_gate(run_dir, mock)
    if g is None:
        return {"status": "absent (mock only)"}
    base = {k: g[k] for k in HEALTH_GATE_FIELDS}
    if g["pass"] is True:
        return dict(base, status="pass")
    ov = recorded_override(run_dir, g)
    if ov is not None:                              # rse/lcb/cli.py health-gate-override (already in the run lock)
        return dict(base, status="failed, accepted by the recorded override", override=ov)
    if short_hard_only(g, env):                     # RSE_LCB_ACCEPT_SHORT_HARD=1 = the override of the hard rule only
        RL.add(Path(run_dir), "lcb_health_gate_override", dict(base, accept=["hard"], env=SHORT_HARD_ENV))
        return dict(base, status="failed on the hard count only, accepted short", override_env=SHORT_HARD_ENV)
    if env.get(HEALTH_GATE_ENV) != "1":
        raise SystemExit("rse.lcb build: the health gate did not pass (" + "; ".join(map(str, g["reasons"] or ["?"]))
                         + f"; W_share {g['W_share']}, T_share {g['T_share']}, n_hard {g['n_hard']}). Plan v3.1: stop "
                         f"and choose another problem set or cap. Proceeding needs the user's explicit decision: "
                         f"{HEALTH_GATE_ENV}=1 (recorded in the run lock). Nothing was built.")
    rec = dict(base, status="failed, accepted by override", override_env=HEALTH_GATE_ENV)
    RL.add(Path(run_dir), "lcb_health_gate_override", base)
    return rec


def require_hard_check(run_dir: Path, deps: Deps, hl: "Health") -> dict:
    """build needs a hard-check record of THIS health stage and L_E list that passed (>= MIN_HARD) or was explicitly
    accepted short (running stage.py build directly must not skip it)."""
    P = Paths(run_dir)
    if not P.hard_check.exists():
        raise SystemExit("rse.lcb build: no hard-check record (hard/check.json): run hard-check first")
    hc = json.loads(P.hard_check.read_text())
    if hc.get("health") != hl.fingerprint() or hc.get("L_E_sha256") != deps.sets_load("L_E")["sha256"]:
        raise SystemExit("rse.lcb build: hard/check.json was made from another health stage or L_E list: rerun "
                         "hard-check")
    if not (hc.get("ok") or hc.get("accepted_short")):
        raise SystemExit(f"rse.lcb build: hard-check found {hc.get('n_hard')} L_E hard items (< {MIN_HARD}) and the short "
                         "hard set was not accepted: nothing is built")
    return hc


PREPARE_HINT = ("rerun `bash scripts/rse/lcb_00_prepare.sh` (it re-exports the item files from the current split) "
                "before build / eval")


def items_check(deps: Deps, roles, mock: bool, items_dir: Path | None = None) -> dict | None:
    """The exported item files ($RSE_LCB_ITEMS_DIR/manifest.json) must be of the current split: each role's
    ids_sha256 equal to rse/data/sets_lcb.json's (a one-time rebalance changes the split; the item files must then be
    re-exported). Checked at the start of build (L_S) and eval (L_E), before any token file or server. Only for the
    real data layer (the in-module fakes have no item files); a missing items manifest is tolerated in mock only."""
    if deps.source != "rse.lcb":
        return None
    if items_dir is None:
        from rse.lcb import config as LC
        items_dir = LC.items_dir()
    mp = Path(items_dir) / "manifest.json"
    if not mp.exists():
        if mock:
            return None
        raise SystemExit(f"rse.lcb: {mp} missing: the item files were never exported; {PREPARE_HINT}")
    man = json.loads(mp.read_text())
    bad = []
    for r in roles:
        want = deps.sets_load(r)["sha256"]
        have = ((man.get("roles") or {}).get(r) or {}).get("ids_sha256")
        if have != want:
            bad.append(f"{r}: item files {str(have)[:16]}, split {str(want)[:16]}")
    if bad:
        raise SystemExit("rse.lcb: the exported item files are not of the current split (rse/data/sets_lcb.json "
                         "changed after the export, e.g. the one-time S/E rebalance): " + "; ".join(bad) + ". "
                         + PREPARE_HINT)
    return {r: man["roles"][r]["ids_sha256"] for r in roles}


# ---------------------------------------------------------------- the health stage (the only reader)
class Health:
    """The completed health scoring stage (contract): one zero adapter, L_S + L_E, blocks SELECTION_BLOCKS, cap 80k.
    records(ids) gives the Records of exactly those ids; tokens(ids) the kept token ids (L_S construction only)."""

    def __init__(self, stage_dir: Path, deps: Deps, require_selection: bool = True):
        self.dir, self.deps = Path(stage_dir), deps
        sp = self.dir / "stage.json"
        if not sp.exists():
            raise SystemExit(f"rse.lcb: {self.dir} has no stage.json (the health stage has not run)")
        self.spec = json.loads(sp.read_text())["spec"]
        zs = [a for a in self.spec["adapters"] if a["kind"] == "zero"]
        if len(zs) != 1 or len(self.spec["adapters"]) != 1:
            raise SystemExit(f"rse.lcb: {self.dir} is not a one-zero-adapter stage ({[a['name'] for a in self.spec['adapters']]})")
        self.zero = zs[0]["name"]
        self.blocks = [int(b) for b in zs[0]["blocks"]]
        self.block_n = int(self.spec.get("block_n", deps.c("BLOCK_N")))
        self.seed = int(self.spec["seed"])
        bad = []
        if int(self.spec["cap"]) != int(deps.c("CAP_80K")):
            bad.append(f"cap {self.spec['cap']} != {deps.c('CAP_80K')}")
        if self.seed != int(deps.c("SEED")) or self.block_n != int(deps.c("BLOCK_N")):
            bad.append(f"seed scheme ({self.seed}, block_n {self.block_n}) != ({deps.c('SEED')}, {deps.c('BLOCK_N')})")
        if require_selection and self.blocks != [int(b) for b in deps.c("SELECTION_BLOCKS")]:
            bad.append(f"blocks {self.blocks} != the selection blocks {deps.c('SELECTION_BLOCKS')}")
        if bad:
            raise SystemExit(f"rse.lcb: {self.dir} is not the declared stage: " + "; ".join(bad))

    def selection(self) -> dict:
        return {"seed": self.seed, "blocks": list(self.blocks), "block_n": self.block_n}

    def fingerprint(self) -> dict:
        from rse.i2 import score as SC2
        return {"stage_sha256": _sha_file(self.dir / "stage.json"), "complete_sha256": _sha_file(self.dir / SC2.COMPLETE)}

    def records(self, ids: list, exact_samples: bool = True):
        from rse.i2 import outcomes as O
        full = self.deps.score_records(self.dir, self.zero)
        miss = [i for i in ids if i not in full.samples]
        if miss:
            raise SystemExit(f"rse.lcb: {self.dir}: {len(miss)} item(s) have no samples (e.g. {miss[0]})")
        want = {self.block_n * b + k for b in self.blocks for k in range(self.block_n)}
        out = O.Records(full.stage, full.model, seed=full.seed, block_n=full.block_n)
        for i in ids:
            out.samples[i] = list(full.samples[i])
            if exact_samples and {k[3] for k, _ in out.samples[i]} != want:
                raise SystemExit(f"rse.lcb: {self.dir}: item {i} holds samples {sorted(k[3] for k, _ in out.samples[i])},"
                                 f" not exactly j in {sorted(want)}")
        return out

    def tokens(self, ids: list) -> dict:
        """{(id, j): completion ids, (id, 'prompt'): prompt ids} of the requested ids from the stage's token files
        (rse.i2.score's job-dir layout <stage>/gen/<adapter>__s<k>/tokens/block*.jsonl.gz, written by fw01.gen with
        keep_tokens; rse.lcb.health keeps them for L_S and L_E)."""
        want, out = set(ids), {}
        for d in sorted((self.dir / "gen").glob(f"{self.zero}__s*")):
            for p in sorted((d / "tokens").glob("block*.jsonl.gz")):
                with gzip.open(p, "rt") as f:
                    for line in f:
                        t = json.loads(line)
                        if t["id"] not in want:
                            continue
                        out[(t["id"], int(t["j"]))] = t["completion"]
                        if t.get("prompt") is not None:
                            out[(t["id"], "prompt")] = t["prompt"]
        return out


def health(run_dir: Path, deps: Deps) -> Health:
    return Health(Paths(run_dir).health, deps)


def records_sha(rec, ids: list) -> str:
    return _sha([(i, int(s["j"]), s.get("finish"), int(s.get("n_tok") or 0), s.get("correct"))
                 for i in sorted(ids) for _, s in sorted(rec.samples[i], key=lambda x: int(x[1]["j"]))])


def hard_ids(rec, ids: list, cap: int) -> list:
    from rse.i2 import outcomes as O
    return O.select_hard(rec, ids, cap, min_w=1)


# ---------------------------------------------------------------- hard-check / hard-freeze
def gate_accepts_short(run_dir: Path) -> bool:
    """A short hard set already accepted at the health gate (a recorded override naming 'hard'): hard-check does not
    ask for it a second time."""
    p = Paths(run_dir).health / "gate.json"
    if not p.exists():
        return False
    try:
        g = json.loads(p.read_text())
    except json.JSONDecodeError:
        return False
    if g.get("pass") is True:
        return False
    ov = recorded_override(run_dir, g)
    return bool(ov and "hard" in (ov.get("accept") or []))


def hard_check(run_dir: Path, mock: bool, deps: Deps, hl: Health | None = None, accept_short: bool = False) -> dict:
    lock(run_dir, mock, deps)
    P = Paths(run_dir)
    hl = hl or health(run_dir, deps)
    e = deps.sets_load("L_E")
    rec = hl.records(e["ids"])
    hard = hard_ids(rec, e["ids"], deps.c("CAP_80K"))
    accept_short = accept_short or gate_accepts_short(run_dir)
    res = {"n_L_E": len(e["ids"]), "n_hard": len(hard), "min_hard": MIN_HARD, "ok": len(hard) >= MIN_HARD,
           "accepted_short": bool(accept_short and len(hard) < MIN_HARD), "L_E_sha256": e["sha256"],
           "health": hl.fingerprint(), "checked": time.strftime("%F %T")}
    _dump(P.hard_check, res)
    if not res["ok"] and not accept_short:
        raise SystemExit(f"rse.lcb hard-check: only {len(hard)} L_E hard items (>= 1 W among the 4 selection samples), "
                         f"below {MIN_HARD}. Plan v3.1: before any candidate construction S and E may be re-split ONCE "
                         "(L_T unchanged; the health stage already covers L_S and L_E, so no re-sampling): rse/lcb/cli.py "
                         "rebalance (the command printed in analysis/health.md), then rerun lcb_00_prepare.sh (item "
                         "files) and lcb_01_health.sh (report and gate only); or accept the short hard set explicitly "
                         "(rse/lcb/cli.py health-gate-override --accept hard, or --accept-short-hard / "
                         "RSE_LCB_ACCEPT_SHORT_HARD=1). Nothing was built.")
    return res


def hard_freeze(run_dir: Path, mock: bool, deps: Deps, hl: Health | None = None) -> dict:
    lock(run_dir, mock, deps)
    P = Paths(run_dir)
    if P.frozen.exists():
        return hard_frozen(run_dir, deps, hl)
    if (P.eval / "stage.json").exists():
        raise SystemExit("rse.lcb hard-freeze: the evaluation stage has started: the hard set can no longer be frozen")
    hl = hl or health(run_dir, deps)
    e = deps.sets_load("L_E")
    rec = hl.records(e["ids"])
    hard = hard_ids(rec, e["ids"], deps.c("CAP_80K"))
    if not hard:
        raise SystemExit("rse.lcb hard-freeze: no L_E item has a W selection sample")
    fp = hl.fingerprint()
    if len(hard) < MIN_HARD:                       # the MIN_HARD rule in code, not only in the scripts
        hc = json.loads(P.hard_check.read_text()) if P.hard_check.exists() else {}
        if not (hc.get("accepted_short") and hc.get("health") == fp and hc.get("n_hard") == len(hard)
                and hc.get("L_E_sha256") == e["sha256"]):
            raise SystemExit(f"rse.lcb hard-freeze: {len(hard)} L_E hard items < {MIN_HARD} and no hard-check record "
                             "of this health stage accepting the short hard set (hard-check --accept-short-hard)")
    from rse.i2 import outcomes as O
    out = _sealed({"ids": hard, "sha256": _sha(sorted(hard)), "n_pool": len(e["ids"]), "n_hard": len(hard),
                   "rule": ">= 1 W among the selection samples (strict at 80k: finish 'stop', n_tok <= 81,920, failing "
                           "a hidden test)", "L_E_sha256": e["sha256"],
                   "selection": dict(hl.selection(), stage_dir=str(hl.dir.relative_to(P.run)), model=hl.zero,
                                     samples_per_item=len(hl.blocks) * hl.block_n, cap=int(deps.c("CAP_80K")),
                                     sample_seeds=sorted({O.sample_seed(hl.seed, hl.block_n * b + k, hl.block_n)
                                                          for b in hl.blocks for k in range(hl.block_n)}), **fp),
                   "records_sha256": records_sha(rec, e["ids"]), "created": time.strftime("%F %T")})
    _dump(P.frozen, out)
    return out


def hard_frozen(run_dir: Path, deps: Deps, hl: Health | None = None) -> dict:
    """The frozen hard set; the selection stage (relative to the run dir) unchanged since the freeze, the L_E list
    unchanged."""
    P = Paths(run_dir)
    rec = _load_sealed(P.frozen, "the frozen L_E hard set (hard-freeze)")
    sd = Path(rec["selection"]["stage_dir"])
    if sd.is_absolute() or ".." in sd.parts:
        raise SystemExit(f"rse.lcb: hard/frozen.json selection stage_dir {sd} must be relative to the run dir")
    hl = hl or Health(P.run / sd, deps)
    fp = hl.fingerprint()
    if {k: rec["selection"][k] for k in fp} != fp:
        raise SystemExit("rse.lcb: the selection (health) stage changed after the hard set was frozen")
    if deps.sets_load("L_E")["sha256"] != rec["L_E_sha256"]:
        raise SystemExit("rse.lcb: the L_E list changed after the hard set was frozen")
    return rec


# ---------------------------------------------------------------- s-extra / build
def s_extra(run_dir: Path, gpus: list, mock: bool, deps: Deps, samples: int = S_EXTRA_SAMPLES) -> dict:
    """Optional extra zero-adapter samples on L_S only (80k, blocks from COMPARISON_FIRST_BLOCK, token ids kept):
    more construction material when the health samples give < MIN_MIXED mixed items. Refused once candidates.json
    exists (the material is fixed by then)."""
    from rse.i2 import score as SC2
    lock(run_dir, mock, deps)
    P = Paths(run_dir)
    if (P.build / "candidates.json").exists():
        if (P.s_extra / SC2.COMPLETE).exists():        # a resumed script: s-extra finished before the build
            SC2.verify_complete(P.s_extra)
            return {"complete": True, "note": "s_extra is complete and the candidates were built from it"}
        raise SystemExit("rse.lcb s-extra: the candidates are already built from the existing material")
    require_health_gate(run_dir, mock)              # a GPU step for construction: the same preconditions as build
    require_hard_check(run_dir, deps, health(run_dir, deps))
    s = deps.sets_load("L_S")
    first = int(deps.c("COMPARISON_FIRST_BLOCK"))
    blocks = SC2.blocks_of(int(samples), first)
    ads = [{"name": "zS", "kind": "zero", "samples": int(samples), "blocks": blocks}]
    return _score(deps, P.s_extra, selection=None, label="s_extra", role="L_S", ids=s["ids"], adapters=ads,
                  cap=int(deps.c("CAP_80K")), blocks_by_adapter={"zS": blocks}, mock=mock, keep_tokens=True, gpus=gpus)


def material_sources(run_dir: Path, deps: Deps, s_ids: list, hl: Health | None = None) -> tuple:
    """[(tag, Records restricted to L_S)], {tag: token map loader}, provenance. The health records are restricted to
    L_S HERE, before anything reaches rse.lcb.build (which refuses any other id)."""
    from rse.i2 import score as SC2
    P = Paths(run_dir)
    hl = hl or health(run_dir, deps)
    src = [("health", hl.records(s_ids))]
    tok = {"health": lambda: hl.tokens(s_ids)}
    info = {"L_S_sha256": _sha(sorted(s_ids)), "health": hl.fingerprint(), "s_extra": None}
    if (P.s_extra / SC2.COMPLETE).exists():
        hx = Health(P.s_extra, deps, require_selection=False)
        if set(hx.blocks) & set(hl.blocks):
            raise SystemExit("rse.lcb: s_extra reuses a health block")
        src.append(("s_extra", hx.records(s_ids)))
        tok["s_extra"] = lambda: hx.tokens(s_ids)
        info["s_extra"] = hx.fingerprint()
    elif (P.s_extra / "stage.json").exists():
        raise SystemExit("rse.lcb build: s_extra was started but is not complete (rerun s-extra to finish it)")
    return src, tok, info


def build(run_dir: Path, mock: bool, deps: Deps, gpus: list | None = None, ids_file: Path | None = None,
          hl: Health | None = None) -> dict:
    from rse import runlock as RL
    from rse.lcb import build as LB
    lock(run_dir, mock, deps)
    P = Paths(run_dir)
    items_check(deps, ["L_S"], mock)
    hl = hl or health(run_dir, deps)
    hg = require_health_gate(run_dir, mock)
    require_hard_check(run_dir, deps, hl)
    s = deps.sets_load("L_S")
    s_ids = list(s["ids"])
    if ids_file is not None:
        sub = json.loads(Path(ids_file).read_text())
        LB.require_ids_in(sub, s_ids, "build --ids-file")
        s_ids = [i for i in s_ids if i in set(sub)]
    src, tok_loaders, info = material_sources(run_dir, deps, s_ids, hl)
    info["ids_file_sha256"] = _sha(sorted(s_ids)) if ids_file is not None else None
    info["health_gate"] = hg
    mat = LB.material(src, s_ids)
    if not (P.build / "candidates.json").exists() and info["s_extra"] is None:
        summ = LB.material_summary(mat)            # the TooFewMixed stop BEFORE the token files load (minutes, GBs)
        if summ["mixed_items"] < LB.MIN_MIXED:      # and before the run lock records a construction
            LB.build_all(P.build, mock, mat, s_ids, have_extra=False, info=info)      # raises TooFewMixed
    RL.add(Path(run_dir), "lcb_build", build_lock_value())
    enc_fn = None
    if not mock:
        token_maps = {t: f() for t, f in tok_loaders.items()}
        if not any(token_maps.values()):
            raise SystemExit("rse.lcb build: the health stage kept no token ids for L_S (keep_tokens); the token ids "
                             "are the construction texts (rse.lcb.health keeps them: was this health stage made by an older "
                             "version?); otherwise run s-extra (keeps them) and rebuild")
        items = deps.items_load("L_S")
        items = {i: items[i] for i in s_ids}

        shared = {}

        def enc_fn(tok):                            # ONE encoder for T1 and C1 (cached prompts / encodings); build_all
            if "e" not in shared:                   # encodes every text with it in the main thread (pre_encode)
                shared["e"] = LB.Encoder(tok, items, token_maps, s_ids)
            return shared["e"]
    cj = LB.build_all(P.build, mock, mat, s_ids, have_extra=info["s_extra"] is not None, info=info,
                      encoder_fn=enc_fn, iter1_run=os.environ.get("RSE_I2_ITER1_RUN"), gpus=gpus,
                      log=lambda m: print(m, flush=True))
    return {r["name"]: r["status"] for r in cj["rows"]}


def _rows(P: Paths) -> dict:
    cj = json.loads((P.build / "candidates.json").read_text())
    out = {}
    for r in cj["rows"]:
        r = dict(r)
        if r.get("path"):
            r["path"] = str(P.build / r["name"] / Path(r["path"]).name)
        out[r["name"]] = r
    return out


# ---------------------------------------------------------------- evaluation
def counts(env: dict | None = None) -> dict:
    out = dict(DEFAULT_COUNTS)
    src = "default 8 / 8 / 16"
    v = (env if env is not None else os.environ).get(COUNTS_ENV)
    if v:
        out.update({k: x for k, x in json.loads(v).items() if k in DEFAULT_COUNTS})
        src = COUNTS_ENV
    for k in ("cand_samples", "random_samples", "ref_samples"):
        if int(out[k]) <= 0 or int(out[k]) % 2:
            raise SystemExit(f"rse.lcb: {k}={out[k]} must be a positive even number (blocks of 2)")
    if int(out["random_samples"]) != int(out["cand_samples"]):
        raise SystemExit("rse.lcb: the matched random must have the candidate's sample count (same seed blocks)")
    if int(out["ref_samples"]) % (2 * len(ZEROS)):
        raise SystemExit(f"rse.lcb: ref_samples={out['ref_samples']} must split evenly over {len(ZEROS)} zero adapters "
                         "in blocks of 2")
    if int(out["cand_samples"]) > int(out["ref_samples"]) // len(ZEROS):
        raise SystemExit("rse.lcb: cand_samples must be <= ref_samples / 2 (a candidate shares its zero adapter's blocks)")
    out = {k: (float(x) if k == "ni_margin_points" else int(x)) for k, x in out.items()}
    out["source"] = src
    return out


def eval_layout(cnt: dict, first: int, block_n: int = 2, f1: bool = False) -> dict:
    """{name: blocks}: zT, zC on disjoint consecutive blocks from `first`; each candidate and its matched random on the
    first cand_samples / block_n blocks of its zero adapter (F1 with T1)."""
    nz = int(cnt["ref_samples"]) // len(ZEROS) // block_n
    nc = int(cnt["cand_samples"]) // block_n
    lay = {z: list(range(first + k * nz, first + (k + 1) * nz)) for k, z in enumerate(ZEROS)}
    for c in CANDIDATES:
        lay[c] = lay[ZERO_OF[c]][:nc]
        lay[RANDOM_OF[c]] = list(lay[c])
    if f1:
        lay["F1"] = list(lay["T1"])
    return lay


def check_layout(lay: dict, selection: dict, seed: int, block_n: int) -> dict:
    """The seed rules before any server starts (rse.i2.score.check_seed_plan: no selection block, zero adapters
    disjoint, random = its candidate) plus: every candidate uses blocks of its own zero adapter, and the (item, sample
    seed) pairs of the zero adapters are all distinct."""
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    ads = [{"name": n, "kind": "zero" if n in ZEROS else "candidate", "samples": len(b) * block_n, "blocks": b,
            "paired_with": next((c for c, r in RANDOM_OF.items() if r == n), None)} for n, b in lay.items()]
    bad = []
    try:
        SC2.check_seed_plan(ads, selection)
    except SystemExit as e:
        bad.append(str(e))
    for c in CANDIDATES:
        if c in lay and not set(lay[c]) <= set(lay[ZERO_OF[c]]):
            bad.append(f"{c} blocks {lay[c]} are not blocks of its zero adapter {ZERO_OF[c]} {lay[ZERO_OF[c]]}")
    if "F1" in lay and not set(lay["F1"]) <= set(lay["zT"]):
        bad.append("F1 must use zT's blocks")
    seeds = [O.sample_seed(seed, block_n * b + k, block_n) for z in ZEROS for b in lay[z] for k in range(block_n)]
    if len(set(seeds)) != len(seeds):
        bad.append("two zero-adapter samples share a sample seed")
    if bad:
        raise SystemExit("rse.lcb: evaluation seed plan refused:\n  - " + "\n  - ".join(bad))
    return {n: list(b) for n, b in lay.items()}


def eval_state(run_dir: Path) -> str:
    P = Paths(run_dir)
    cj = json.loads((P.build / "candidates.json").read_text())
    usable = [r["name"] for r in cj["rows"] if r["name"] in CANDIDATES and r["status"] == "ok"]
    return "candidates" if usable else "no_usable_candidate"


def evaluate(run_dir: Path, gpus: list, mock: bool, deps: Deps, hl: Health | None = None) -> dict:
    from rse import runlock as RL
    from rse.i2 import build as B
    lk = lock(run_dir, mock, deps, need_build=True)
    P = Paths(run_dir)
    items_check(deps, ["L_E"], mock)
    if not P.frozen.exists():
        raise SystemExit("rse.lcb eval: no frozen hard set (hard/frozen.json): run hard-freeze first")
    hf = hard_frozen(run_dir, deps, hl)
    cj = json.loads((P.build / "candidates.json").read_text())
    B.verify_built(P.build, cj, mock)
    rows = _rows(P)
    if eval_state(run_dir) == "no_usable_candidate":
        rec = {"terminal": "no_usable_candidate", "statuses": {n: rows[n]["status"] for n in CANDIDATES},
               "note": "neither T1 nor C1 was built: nothing to evaluate (no server started)"}
        _dump(P.eval / "no_candidate.json", rec)
        print(json.dumps(rec))
        return rec
    cnt = counts()
    core = {k: v for k, v in cnt.items() if k != "source"}
    RL.add(Path(run_dir), "lcb_eval_counts", core)              # before the first trajectory; a change is refused
    sel = {"seed": hf["selection"]["seed"], "blocks": hf["selection"]["blocks"],
           "block_n": hf["selection"]["block_n"]}
    first = int(deps.c("COMPARISON_FIRST_BLOCK"))
    if mock and os.environ.get(MOCK_FIRST_BLOCK_ENV):
        first = int(os.environ[MOCK_FIRST_BLOCK_ENV])
    f1 = "F1" in rows and rows["F1"]["status"] == "ok"
    bn = int(deps.c("BLOCK_N"))
    lay = check_layout(eval_layout(cnt, first, bn, f1), sel, int(deps.c("SEED")), bn)
    names = [n for c in CANDIDATES for n in (c, RANDOM_OF[c])] + (["F1"] if f1 else [])
    ads = [{"name": n, "kind": "candidate", "samples": len(lay[n]) * bn, "path": rows[n].get("path"),
            "art_digest": rows[n].get("art_digest"), "edit": rows[n].get("edit"), "status": rows[n]["status"],
            "paired_with": rows[n].get("paired_with"), "mock_skill": rows[n].get("mock_skill", 0.0)}
           for n in names if n in rows]
    ads += [{"name": z, "kind": "zero", "samples": len(lay[z]) * bn} for z in ZEROS]
    served = sum(1 for a in ads if a["kind"] != "zero") + 1 + 1
    if served > MAX_LORAS:
        raise SystemExit(f"rse.lcb eval: {served} served adapters per replica > MAX_LORAS {MAX_LORAS}")
    calp = P.calib / "calibration.json"
    want = dict(cnt, run_lock_core_sha=lk.get("core_sha"), layout=lay, level=LEVEL, family=FAMILY,
                calibration_sha256=_sha_file(calp) if calp.exists() else None,
                hard_record_sha256=hf["record_sha256"])
    cp = P.eval / "counts.json"
    if cp.exists():
        old = json.loads(cp.read_text())
        skip = ("created", "calibration_sha256")       # descriptive provenance, not a sampling parameter
        if {k: v for k, v in old.items() if k not in skip} != {k: v for k, v in json.loads(json.dumps(want)).items()
                                                               if k not in skip}:
            raise SystemExit(f"rse.lcb eval: {cp} records other counts / layout; a started stage keeps them")
    else:
        _dump(cp, dict(want, created=time.strftime("%F %T")))
    # ONE stage = one server launch serving every adapter on every replica; no token ids kept (no readout uses them)
    return _score(deps, P.eval, selection=sel, label="eval", role="L_E", ids=hf["ids"], adapters=ads,
                  cap=int(deps.c("CAP_80K")), blocks_by_adapter=lay, mock=mock, keep_tokens=False, gpus=gpus)


def evaluate_rest(run_dir: Path, gpus: list, mock: bool, deps: Deps, hl: Health | None = None) -> dict:
    """OPTIONAL, off by default (RSE_LCB_ALL_LE=1 in lcb_03_eval.sh): the same adapters, counts and seed layout on the
    L_E items OUTSIDE the hard set, for a DESCRIPTIVE all-L_E accuracy change (never part of G1). Its own stage
    eval_rest/ after the gated evaluation is complete; its estimated GPU cost is printed by `estimate eval-rest`."""
    from rse.i2 import score as SC2
    lock(run_dir, mock, deps, need_build=True)
    P = Paths(run_dir)
    items_check(deps, ["L_E"], mock)
    hf = hard_frozen(run_dir, deps, hl)
    SC2.verify_complete(P.eval)
    spec = json.loads((P.eval / "stage.json").read_text())["spec"]
    cnt = json.loads((P.eval / "counts.json").read_text())
    e = deps.sets_load("L_E")["ids"]
    rest = [i for i in e if i not in set(hf["ids"])]
    if not rest:
        raise SystemExit("rse.lcb eval-rest: every L_E item is in the hard set")
    rows = _rows(P)
    ads = [{"name": a["name"], "kind": a["kind"], "samples": a["samples"], "path": rows.get(a["name"], {}).get("path"),
            "art_digest": a.get("art_digest"), "edit": rows.get(a["name"], {}).get("edit"),
            "status": rows.get(a["name"], {}).get("status", "ok"), "paired_with": a.get("paired_with"),
            "mock_skill": rows.get(a["name"], {}).get("mock_skill", 0.0)} for a in spec["adapters"]]
    ads = [{k: v for k, v in a.items() if not (a["kind"] == "zero" and k not in ("name", "kind", "samples"))}
           for a in ads]
    return _score(deps, P.run / "eval_rest", selection=spec.get("selection") or {
        "seed": hf["selection"]["seed"], "blocks": hf["selection"]["blocks"], "block_n": hf["selection"]["block_n"]},
        label="eval_rest", role="L_E", ids=rest, adapters=ads, cap=int(deps.c("CAP_80K")),
        blocks_by_adapter=cnt["layout"], mock=mock, keep_tokens=False, gpus=gpus)


def all_le_readout(run_dir: Path, deps: Deps, hard_rd: dict, c: str, usable_rest: dict) -> dict | None:
    """Descriptive all-L_E dC of candidate c = (n_hard * dC_hard + n_rest * dC_rest) / n_L_E (both measured)."""
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    P = Paths(run_dir)
    if not (P.run / "eval_rest" / SC2.COMPLETE).exists() or not usable_rest.get(c):
        return None
    st = P.run / "eval_rest"
    ref = deps.score_records(st, "zT").merged(deps.score_records(st, "zC"), "ref")
    ids = sorted(ref.samples)
    rd = O.compare(deps.score_records(st, c), ref, ids, int(deps.c("CAP_80K")), n_boot=500, level=LEVEL)
    nh = hard_rd["n_items"]
    n = nh + len(ids)
    return {"n_rest": len(ids), "dC_rest": rd["dC"], "dT_rest": rd["dT"],
            "dC_all_points": round((nh * hard_rd["dC"]["point"] + len(ids) * rd["dC"]["point"]) / n, 3),
            "label": "descriptive: measured on all L_E items (hard set + eval_rest); not part of G1"}


# ---------------------------------------------------------------- GPU-hour estimate (printed before any server)
FALLBACK_GPUH_PER_TRAJ = 0.009                             # rse/i2 120k figure, used only without a measurement


def health_rate(P: Paths) -> dict | None:
    """Measured generation rate of the health stage: completion tokens per GPU-hour (its throughput ledger and its
    records), or None when it has no closed attempt."""
    tp = P.health / "throughput.jsonl"
    if not tp.exists():
        return None
    gh = traj = 0.0
    for line in tp.read_text().splitlines():
        x = json.loads(line)
        if x.get("type") == "close":
            gh += float(x.get("gpu_hours") or 0)
            traj += float(x.get("new_trajectories") or 0)
    return {"gpu_hours": gh, "trajectories": traj} if gh > 0 and traj > 0 else None


def concurrency_note(P: Paths, what: str) -> str | None:
    """A caveat for the estimate when the step runs at another per-replica concurrency than the health stage whose
    rate it scales (throughput per GPU-hour is not linear in it; the GPU count does not enter: GPU-h = wall x GPUs)."""
    tp = P.health / "throughput.jsonl"
    rl = P.run / "run_lock.json"
    if not tp.exists() or not rl.exists():
        return None
    hc = next((x.get("concurrency_per_replica") for x in map(json.loads, tp.read_text().splitlines())
               if x.get("type") == "close" and x.get("concurrency_per_replica")), None)
    lk = json.loads(rl.read_text())
    sc = (lk.get("lcb_concurrency_eval") if what in ("eval", "eval-rest") else None) \
        or lk.get("core", {}).get("lcb_concurrency")
    if hc is None or sc is None or int(hc) == int(sc):
        return None
    return (f"health ran at {hc} requests / replica, {what} runs at {sc}: the rate is scaled as measured "
            f"({'likely an over-estimate' if int(sc) > int(hc) else 'likely an under-estimate'})")


def estimate(run_dir: Path, what: str, deps: Deps, hl: Health | None = None) -> dict:
    """Expected GPU-hours of a GPU step: expected completion tokens (per item the mean n_tok of its health samples,
    which are capped at the same 80k, times the samples the step draws) / the health stage's measured tokens per
    GPU-hour. build: not measured (about 2-2.5 h wall on all GPUs on 8 x H800)."""
    P = Paths(run_dir)
    if what == "build":
        return {"what": what, "gpu_hours": None, "note": "T1 training || C1 forward passes: about 2-2.5 h wall x all "
                "GPUs (about 16-20 GPU-h on 8 x H800, an unmeasured estimate; no measurement before the first build)"}
    hl = hl or health(run_dir, deps)
    s_ids, e_ids = deps.sets_load("L_S")["ids"], deps.sets_load("L_E")["ids"]
    rec = hl.records(list(s_ids) + list(e_ids))
    ntok = {i: sum(int(x.get("n_tok") or 0) for _, x in rec.samples[i]) / len(rec.samples[i]) for i in rec.samples}
    cnt = counts()
    if what == "s-extra":
        items, per = list(s_ids), S_EXTRA_SAMPLES
    else:
        hard = hard_frozen(run_dir, deps, hl)["ids"] if P.frozen.exists() else hard_ids(
            hl.records(list(e_ids)), list(e_ids), int(deps.c("CAP_80K")))
        n_cand = 4
        if (P.build / "candidates.json").exists():
            rows = _rows(P)
            n_cand = sum(1 for n in ("T1", "R-T1", "C1", "R-C1", "F1") if rows.get(n, {}).get("status") == "ok")
        per = n_cand * int(cnt["cand_samples"]) + int(cnt["ref_samples"])
        items = hard if what == "eval" else [i for i in e_ids if i not in set(hard)]
    toks = sum(ntok[i] for i in items) * per
    traj = len(items) * per
    rate = health_rate(P)
    if rate:
        htoks = sum(ntok[i] * len(rec.samples[i]) for i in rec.samples)
        gph = toks / (htoks / rate["gpu_hours"]) if htoks else traj * rate["gpu_hours"] / rate["trajectories"]
        src = (f"health stage measurement: {rate['trajectories']:.0f} trajectories in {rate['gpu_hours']:.2f} GPU-h, "
               "scaled by the expected completion tokens")
    else:
        gph = traj * FALLBACK_GPUH_PER_TRAJ
        src = f"no health measurement: {FALLBACK_GPUH_PER_TRAJ} GPU-h per trajectory"
    out = {"what": what, "items": len(items), "samples_per_item": per, "trajectories": traj,
           "expected_tokens": round(toks), "gpu_hours": round(gph, 2), "source": src}
    note = concurrency_note(P, what) if rate else None
    if note:
        out["concurrency_note"] = note
    return out


# ---------------------------------------------------------------- gate
def readouts(cand, rand, ref, ids: list, cap: int, *, sel, idx, margin: float, level: float = LEVEL) -> dict:
    """rse.i2.outcomes.compare at `level` (an unusable candidate = None = the zero edit; an unusable random = the zero
    edit, i.e. the reference)."""
    from rse.i2 import outcomes as O
    rd = O.compare(cand, ref, ids, cap, random=rand if rand is not None else ref, ni_margin=margin, selection=sel,
                   idx=idx, level=level)
    if rand is None:
        rd.update(random_B=0.0, random_dC=0.0, random_usable=False)
    return rd


PREFIX_CAPS = (16384, 32768, 65536)                       # descriptive prefixes of the same 80k trajectories


def prefix_flag(rd64: dict, rd80: dict) -> bool:
    """Descriptive only (no rule): the effect is present at the 64k prefix (dC lower bound > 0) but not at the 80k
    cap (dC lower bound <= 0)."""
    return bool(rd64["dC"]["lo"] > 0 and not rd80["dC"]["lo"] > 0)


G1_VERDICTS = ("pass", "reject", "unresolved")
NOT_EVALUATED = ("construction_failed", "not_built")


def run_verdict(per: dict) -> dict:
    """pass if any evaluated candidate passes (pass first); 'reject' only when EVERY candidate was evaluated and
    rejected; 'reject_partial' when the evaluated ones rejected and another was not built (construction_failed /
    not_built: not a negative result for that construction); else 'unresolved'."""
    ev = [c for c in CANDIDATES if per.get(c, {}).get("verdict") in G1_VERDICTS]
    ne = [c for c in CANDIDATES if c not in ev]
    passed = [c for c in ev if per[c]["verdict"] == "pass"]
    if passed:
        v = "pass"
    elif not ev:
        v = "no_usable_candidate"
    elif all(per[c]["verdict"] == "reject" for c in ev):
        v = "reject" if not ne else "reject_partial"
    else:
        v = "unresolved"
    return {"verdict": v, "passed": passed, "evaluated": ev, "not_evaluated": ne}


def not_built_verdict(row: dict) -> str:
    return "construction_failed" if row.get("status") == "failed" else "not_built"


def gate(run_dir: Path, mock: bool, deps: Deps, n_boot: int = N_BOOT, hl: Health | None = None) -> dict:
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    from rse.i2 import stage1 as ST
    from rse import runlock as RL
    from rse.lcb import report as RP
    if not mock and int(n_boot) < N_BOOT:
        raise SystemExit(f"rse.lcb gate: n_boot {n_boot} < {N_BOOT}: the 97.5% bounds of a real run need at least "
                         f"{N_BOOT} by-item resamples")
    lock(run_dir, mock, deps, need_build=True)
    P = Paths(run_dir)
    hf = hard_frozen(run_dir, deps, hl)
    rows = _rows(P)
    out = {"mock": bool(mock), "hard": {k: hf[k] for k in ("n_pool", "n_hard", "sha256", "rule", "record_sha256")},
           "build": {n: {k: r.get(k) for k in ("status", "art_digest", "usable_build", "not_built_reason", "error")}
                     for n, r in rows.items()},
           "material": json.loads((P.build / "candidates.json").read_text()).get("material"),
           "level": LEVEL, "family": FAMILY, "deps": deps.source}
    if (P.eval / "no_candidate.json").exists() or eval_state(run_dir) == "no_usable_candidate":
        out.update(verdict="no_usable_candidate", passed=[], candidates={},
                   next="neither construction produced an edit: fix the construction within the caps (a construction "
                        "failure is not a negative result), or report it")
        _dump(P.analysis / "gate.json", out)
        (P.analysis / "report.md").write_text(RP.gate_md(out))
        return out
    comp = SC2.verify_complete(P.eval)
    cnt = json.loads((P.eval / "counts.json").read_text())
    # the counts / NI margin the gate uses are the ones locked before the first evaluation trajectory
    RL.verify(Path(run_dir), lcb_eval_counts={k: cnt[k] for k in DEFAULT_COUNTS})
    if cnt.get("hard_record_sha256") != hf["record_sha256"]:
        raise SystemExit("rse.lcb gate: eval/counts.json was made for another frozen hard set: refused")
    spec = json.loads((P.eval / "stage.json").read_text())["spec"]
    for a in spec["adapters"]:
        if a["kind"] != "zero" and a["name"] in rows and a.get("art_digest") != rows[a["name"]].get("art_digest"):
            raise SystemExit(f"rse.lcb gate: eval/stage.json scored {a['name']} with digest {a.get('art_digest')}, "
                             f"build/candidates.json has {rows[a['name']].get('art_digest')}: refused")
    ids = hf["ids"]
    hl = hl or Health(P.run / hf["selection"]["stage_dir"], deps)
    sel = hl.records(ids)
    recs = {z: deps.score_records(P.eval, z) for z in ZEROS}
    ref = recs["zT"].merged(recs["zC"], "ref")
    usable = comp["usable"]
    idx = O.item_index(len(ids), n_boot, seed=2030)
    margin = float(cnt["ni_margin_points"])
    per = {}
    for c in CANDIDATES:
        r = RANDOM_OF[c]
        row = rows.get(c, {})
        if row.get("status") != "ok":
            # never built (construction failure, unmatched random pair, over cap): NOT evaluated, reported as such;
            # not a zero-edit 'reject' (2026-12-10 audit)
            per[c] = {"verdict": not_built_verdict(row), "evaluated": False, "usable": False, "random_usable": False,
                      "build_status": row.get("status"),
                      "not_built_reason": row.get("not_built_reason") or row.get("error"),
                      "note": "not built, so not evaluated: not a negative result for this construction"}
            continue
        cand = deps.score_records(P.eval, c) if usable.get(c) else None
        rand = deps.score_records(P.eval, r) if usable.get(r) else None
        rd = readouts(cand, rand, ref, ids, int(deps.c("CAP_80K")), sel=sel, idx=idx, margin=margin)
        pre = {str(k): readouts(cand, rand, ref, ids, k, sel=sel, idx=idx, margin=margin) for k in PREFIX_CAPS}
        g = ST.g1(rd, margin)
        share = len(ids) / hf["n_pool"]
        per[c] = {"verdict": g["verdict"], "evaluated": True, "g1": g, "readout_80k": rd, "prefix_readouts": pre,
                  "flag_64k_prefix_only": prefix_flag(pre[str(PREFIX_CAPS[-1])], rd),
                  "notes": ST.g1_notes(rd, g["verdict"]), "usable": cand is not None, "random_usable": rand is not None,
                  "build_status": rows.get(c, {}).get("status"),
                  "full_L_E_estimate": {
                      "dC_points": round(rd["dC"]["point"] * share, 3),
                      "dC_bounds": [round(rd["dC"]["lo"] * share, 3), round(rd["dC"]["hi"] * share, 3)],
                      "hard_share": round(share, 4),
                      "label": "ESTIMATE, not a measurement: hard-set dC x hard share, assuming no change on the L_E "
                               "items outside the hard set (they were not evaluated)"}}
        if cand is None:
            per[c]["notes"] = list(per[c]["notes"]) + [
                "built but unusable at evaluation (guard-rejected): judged as the zero edit (rse.i2 rule)"]
    rest_c = P.run / "eval_rest" / SC2.COMPLETE
    usable_rest = json.loads(rest_c.read_text()).get("usable", {}) if rest_c.exists() else {}
    for c in CANDIDATES:
        if not per[c]["evaluated"]:
            continue
        try:                                     # descriptive only: it must never stop G1 from being written
            per[c]["all_L_E_measured"] = all_le_readout(run_dir, deps, per[c]["readout_80k"], c, usable_rest)
        except SystemExit as e:
            per[c]["all_L_E_measured"] = None
            per[c]["all_L_E_error"] = f"descriptive all-L_E readout skipped: {str(e)[:300]}"
    rv = run_verdict(per)
    lens = {"zero_pooled": ST.length_summary(ref, ids)}
    for n in [x for c in CANDIDATES for x in (c, RANDOM_OF[c])] + ["F1"]:
        if usable.get(n):
            lens[n] = ST.length_summary(deps.score_records(P.eval, n), ids)
    out.update(verdict=rv["verdict"], passed=rv["passed"], evaluated=rv["evaluated"],
               not_evaluated=rv["not_evaluated"], candidates=per, counts=cnt,
               lengths={"note": "descriptive: n_tok of every hard-set sample at 80k", "models": lens},
               usable=usable, n_items=len(ids))
    if usable.get("F1"):
        f1 = deps.score_records(P.eval, "F1")
        rd = readouts(f1, None, ref, ids, int(deps.c("CAP_80K")), sel=sel, idx=idx, margin=margin)
        out["F1_descriptive"] = {"readout_80k": {k: rd[k] for k in ("dC", "dW", "dT", "L", "B", "T_ref")},
                                 "note": "iter-1 math candidate, descriptive only: never part of G1"}
    nb = "; ".join(f"{c} was not built ({per[c]['build_status']}: {str(per[c]['not_built_reason'] or '')[:160]}), so "
                   "it was not evaluated: not a negative result for that construction" for c in rv["not_evaluated"])
    nxt = {"pass": "candidate(s) " + ", ".join(rv["passed"]) + " pass G1: stop and ask the user before stage 2 (a T1 "
                   "pass also needs the decision whether self-training may become an editor operation)",
           "reject": "both self-produced edits were evaluated and show no measurable non-truncation gain: report the "
                     "negative result or return to the method design",
           "reject_partial": ", ".join(rv["evaluated"]) + " was evaluated and shows no measurable non-truncation gain; "
                             "fix the other construction within the caps and evaluate it, or report it as a "
                             "construction failure (not as a negative result)",
           "unresolved": "add samples or items only (decide with the calibration), then judge again"}[rv["verdict"]]
    out["next"] = nxt + (f". {nb}" if nb else "")
    if deps.source == "rse.lcb":                    # descriptive: isolated re-runs of time-limit verdicts (grader)
        from rse.lcb import grade as LG
        out["grading_timeout_reruns"] = LG.retry_report(P.eval / LG.LOG_NAME)
    _dump(P.analysis / "gate.json", out)
    (P.analysis / "report.md").write_text(RP.gate_md(out))
    return out


# ---------------------------------------------------------------- calibration (another owner: rse/lcb/calibrate.py)
def calibrate_cmd(run_dir: Path, mock: bool, reps: int, deps: Deps | None = None) -> int:
    """The offline calibration (rse.lcb.calibrate): main(['--health', <run>/health, '--out', <run>/calibration,
    '--reps', n, '--ids-file', <the L_E ids of this run's data layer>]) (the ids file makes the fake / mock data
    layer's ids, not only rse/data/sets_lcb.json's, select the L_E items). Imported lazily; its absence is tolerated
    (message, exit 3)."""
    try:
        from rse.lcb import calibrate as CAL
    except ImportError as e:
        print(f"rse.lcb calibrate: rse.lcb.calibrate is not available ({e}); skipped", file=sys.stderr)
        return 3
    P = Paths(run_dir)
    argv = ["--health", str(P.health), "--out", str(P.calib), "--reps", str(int(reps))]
    if deps is not None:
        idp = P.calib / "L_E_ids.json"
        _dump(idp, list(deps.sets_load("L_E")["ids"]))
        argv += ["--ids-file", str(idp)]
    return int(CAL.main(argv) or 0)


# ---------------------------------------------------------------- mock setup (laptop tests)
def mock_setup(run_dir: Path, gpus: list, deps: Deps) -> dict:
    """Mock only: run lock (core: MOCK_ITERATION, model, mock, backend, dataset), the mock guard calibration and the
    health stage (zero adapter 'z0', L_S + L_E, the selection blocks, 80k) through deps.score_run."""
    from rse import degen as DEG
    from rse import runlock as RL
    P = Paths(run_dir)
    if deps.source == "rse.lcb":                    # the data engineer's layer is installed: use its own steps
        from rse.lcb import health as LH
        LH.prepare(P.run, True)
        LH.guard(P.run, gpus, True)
        return LH.health(P.run, gpus, True)
    RL.create(P.run, {"iteration": MOCK_ITERATION, "model": C.MODEL, "mock": True, "backend": C.gdn_backend(),
                      "dataset": deps.c("DATASET")})
    r = DEG.run_calibration(P.run / "guard", None, gpus, True, run_dir=P.run)
    if not r["stability_pass"]:
        raise SystemExit("rse.lcb mock-setup: mock guard stability failed")
    ids = list(deps.sets_load("L_S")["ids"]) + list(deps.sets_load("L_E")["ids"])
    bl = [int(b) for b in deps.c("SELECTION_BLOCKS")]
    ads = [{"name": "z0", "kind": "zero", "samples": len(bl) * int(deps.c("BLOCK_N")), "blocks": bl}]
    return _score(deps, P.health, selection=None, label="health", role="L_S+L_E", ids=ids, adapters=ads,
                  cap=int(deps.c("CAP_80K")), blocks_by_adapter={"z0": bl}, mock=True, keep_tokens=True, gpus=gpus)


# ---------------------------------------------------------------- CLI
COMMANDS = ("hard-check", "calibrate", "s-extra", "build", "hard-freeze", "eval", "eval-rest", "gate", "report",
            "health-state", "eval-state", "estimate", "mock-setup")


def _gpus(s: str) -> list:
    return [int(x) for x in s.split(",") if x.strip()]


def register(sub) -> None:
    """Add this module's subcommands to an argparse subparsers object (rse/lcb/cli.py); each sets func=dispatch."""
    for name in COMMANDS:
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True)
        p.add_argument("--gpus", default=os.environ.get("RSE_GPUS", "0,1,2,3,4,5,6,7"))
        p.add_argument("--mock", action="store_true")
        p.add_argument("--n-boot", type=int, default=N_BOOT)
        p.add_argument("--reps", type=int, default=2000, help="calibrate: simulation replicates")
        p.add_argument("--ids-file", help="build: restrict construction to these L_S ids (any other id is refused)")
        p.add_argument("--samples", type=int, default=S_EXTRA_SAMPLES, help="s-extra: samples per L_S item")
        p.add_argument("--what", choices=("build", "s-extra", "eval", "eval-rest"), default="eval",
                       help="estimate: which GPU step")
        p.add_argument("--accept-short-hard", action="store_true",
                       default=os.environ.get("RSE_LCB_ACCEPT_SHORT_HARD") == "1")
        p.set_defaults(func=dispatch, lcb_stage_cmd=name)


def dispatch(a) -> int:
    cmd = getattr(a, "lcb_stage_cmd", None) or a.cmd
    rd = Path(a.run_dir)
    deps = default_deps(a.mock)
    if cmd == "calibrate":
        return calibrate_cmd(rd, a.mock, a.reps, deps)
    if cmd == "mock-setup":
        if not a.mock:
            raise SystemExit("rse.lcb mock-setup: mock only")
        m = mock_setup(rd, _gpus(a.gpus), deps)
        return 2 if m.get("errors") else 0
    if cmd == "health-state":
        try:
            lock(rd, a.mock, deps)
            h = health(rd, deps)
            from rse.i2 import score as SC2
            SC2.verify_complete(h.dir)
            print("complete")
            return 0
        except SystemExit as e:
            print(f"incomplete: {e}", file=sys.stderr)
            print("incomplete")
            return 1
    if cmd == "eval-state":
        lock(rd, a.mock, deps, need_build=True)
        print(eval_state(rd))
        return 0
    if cmd == "hard-check":
        print(json.dumps(hard_check(rd, a.mock, deps, accept_short=a.accept_short_hard)))
    elif cmd == "s-extra":
        m = s_extra(rd, _gpus(a.gpus), a.mock, deps, samples=a.samples)
        return 2 if m.get("errors") else 0
    elif cmd == "build":
        from rse.lcb import build as LB
        try:
            print(json.dumps(build(rd, a.mock, deps, _gpus(a.gpus), Path(a.ids_file) if a.ids_file else None)))
        except LB.TooFewMixed as e:
            print(str(e), file=sys.stderr)
            return 7
    elif cmd == "hard-freeze":
        r = hard_freeze(rd, a.mock, deps)
        print(json.dumps({"n_pool": r["n_pool"], "n_hard": r["n_hard"], "sha256": r["sha256"][:16]}))
    elif cmd == "eval":
        m = evaluate(rd, _gpus(a.gpus), a.mock, deps)
        return 2 if m.get("errors") else 0
    elif cmd == "eval-rest":
        m = evaluate_rest(rd, _gpus(a.gpus), a.mock, deps)
        return 2 if m.get("errors") else 0
    elif cmd == "estimate":
        lock(rd, a.mock, deps)
        r = estimate(rd, a.what, deps)
        print(f"[lcb] estimated cost of {a.what}: {r['gpu_hours'] if r['gpu_hours'] is not None else '?'} GPU-h "
              f"({json.dumps({k: v for k, v in r.items() if k not in ('what', 'gpu_hours')})})")
    elif cmd == "gate":
        r = gate(rd, a.mock, deps, a.n_boot)
        print(json.dumps({"verdict": r["verdict"], "passed": r.get("passed"),
                          "per_candidate": {c: v["verdict"] for c, v in (r.get("candidates") or {}).items()}}))
    elif cmd == "report":
        from rse.lcb import report as RP
        P = Paths(rd)
        if (P.analysis / "gate.json").exists():
            (P.analysis / "report.md").write_text(RP.gate_md(json.loads((P.analysis / "gate.json").read_text())))
    return 0


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    register(sub)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    from rse.lcb import stage as _stage             # one module copy (not __main__ next to rse.lcb.stage)
    sys.exit(_stage.main())
