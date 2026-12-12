"""b32 run lock (<run>/run_lock.json, rse.runlock) and the guard calibration of a run dir.

Core (rse.runlock.create, never changes): iteration 'b32', domain, generation (1), base_adapter (None in generation
1), mock, model, model_fingerprint (mock: 'mock:<model>'), backend, tokenizer_sha256 (None in mock; = $RSE_TOKENIZER_SHA,
or, when that is unset (a manual rse/b32/cli.py command outside the scripts), the checkpoint's tokenizer fingerprint
computed as prepare does: tokenizer_sha),
b32_config (rse.b32.config.config_digest(domain)), cap 32768, concurrency {"32768": c, "65536": c64} and
concurrency_source ('plan' | 'env'), sets {S, E: role, n, sha256, excluded_sha256}, and the domain's own fields
(Domain.lock_core: code = L_E split / L_T hash / LCB tests index hash, the T_S block 'taco' (T_S ids, manifest file,
tests index file and manifest value, normalised file, the LCB file its leak check used (= sets_lcb.json's, else
refused), config digest, prompt version, item file), prompt version, grader identity, live: the grader
image id under the key lcb_grader_image_id that rse.lcb.score.run compares; math = sets_v1 hash, exclusion hashes,
prompt version, grader). Added fields: b32_serving_plan (prepare), guard_calibration / runtime (existing mechanisms),
b32_health_gate_override_<spec[:12]>, b32_headroom, b32_build, b32_eval_counts.

A later generation uses a new run dir whose core names its base adapter; recursion is not implemented (prepare refuses
any generation other than 1).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from rse import config as C
from rse.b32 import common as CM
from rse.b32 import config as K

ITERATION = "b32"
GENERATION_ENV = "RSE_B32_GENERATION"
# core keys a later lock() re-derives and compares (model_fingerprint is verified at prepare, as in rse.lcb.health)
LIVE_ONLY = ("lcb_grader_image_id",)
CONC_KEYS = ("concurrency", "concurrency_source")


def _generation(env=None) -> int:
    env = os.environ if env is None else env
    g = int(env.get(GENERATION_ENV) or K.GENERATION)
    if g != K.GENERATION:
        raise SystemExit(f"rse.b32: generation {g} requested; only generation {K.GENERATION} is implemented (a later "
                         "generation names a base adapter in a new run dir; recursion is not implemented)")
    return g


def tokenizer_sha(mock: bool) -> str | None:
    """The tokenizer fingerprint a b32 step compares with the run lock: None in mock; $RSE_TOKENIZER_SHA when set (the
    scripts set it, i2_common.sh); else the checkpoint's own fingerprint, resolved exactly as prepare does
    (rsicore.config.resolve_model(C.MODEL) -> rse.note.tokenizer_fingerprint), so a manual rse/b32/cli.py command
    on a real run dir does not fail the lock for want of the env var."""
    if mock:
        return None
    v = os.environ.get(C.TOKENIZER_SHA_ENV)
    if v:
        return v
    from fw01 import gen as G  # noqa: F401  (eval/ on sys.path for rsicore)
    from rsicore.config import resolve_model

    from rse import note as N
    return N.tokenizer_fingerprint(Path(resolve_model(str(C.MODEL))))


def lock_want(dom, mock: bool, live: bool = False) -> dict:
    """The core fields every b32 step re-derives (live: plus the grader image id of the code domain)."""
    from fw01 import gen as G  # noqa: F401  (FW01_MODEL set by rse.config)
    conc, src, _ = K.concurrency_for(dom.name)
    out = {"iteration": ITERATION, "domain": dom.name, "generation": _generation(), "base_adapter": None,
           "mock": bool(mock), "model": C.MODEL, "backend": C.gdn_backend(),
           "tokenizer_sha256": tokenizer_sha(mock),
           "b32_config": K.config_digest(dom.name), "cap": K.CAP, "concurrency": conc, "concurrency_source": src,
           "sets": dom.sets_core()}
    out.update(dom.lock_core(mock, live))
    return out


def _env_gpus() -> list:
    return [int(x) for x in (os.environ.get("RSE_GPUS") or "").split(",") if x.strip().isdigit()]


def serving_plan(dom, total_gib: float | None, mock: bool, env: dict | None = None) -> dict:
    """The b32_serving_plan record (config module doc): the arithmetic per cap, the locked values and their source,
    the card it was sized for (checked: a card reading exists), the 80k validation. A real run refuses a card that is
    not within CARD_TOLERANCE_GIB of the measured 79.6 GiB H800 (or unreadable) unless RSE_B32_CONCURRENCY is set."""
    env = os.environ if env is None else env
    conc, src, plans = K.concurrency_for(dom.name, env)
    if not mock and not env.get(K.CONC_ENV):
        if total_gib is None:
            raise SystemExit("rse.b32 prepare: cannot read the GPU memory (nvidia-smi missing or failing), so the card "
                             f"the concurrency was sized for ({K.MEASURED_CARD_GIB} GiB, 8 x H800) cannot be checked. "
                             f"Run prepare on the GPU node, or set {K.CONC_ENV} explicitly (recorded)")
        if abs(float(total_gib) - K.MEASURED_CARD_GIB) > K.CARD_TOLERANCE_GIB:
            raise SystemExit(f"rse.b32 prepare: the cards have {total_gib} GiB; the a-priori concurrency uses the KV "
                             f"pool measured on {K.MEASURED_CARD_GIB} GiB H800 cards. Set {K.CONC_ENV} (and "
                             f"{K.CONC64_ENV}) explicitly for this card (recorded in the run lock)")
    return {"checked": total_gib is not None, "total_gib": total_gib, "concurrency": conc[str(K.CAP)],
            "concurrency_by_cap": conc, "source": src, "plans": plans, "measured_card_gib": K.MEASURED_CARD_GIB,
            "measured_pool_tokens": K.MEASURED_POOL_TOKENS, "validation_80k": K.validation_80k(),
            "mock": bool(mock)}


def prepare(run_dir: Path, dom, mock: bool, model_path: str | None = None) -> dict:
    """Run lock of a b32 run dir: sets verified, item files checked (hash only), real runs: tokenizer, checkpoint
    fingerprint, held-out location, card; concurrency locked; then RL.create + b32_serving_plan."""
    from rse import runlock as RL
    run_dir = Path(run_dir)
    _generation()
    if dom.name == "code":
        from rse.lcb import sets as SE
        v = SE.verify(rederive=not mock)
        if not v["ok"]:
            raise SystemExit(f"rse.b32 prepare: the LCB split does not verify: {v['problems']}")
        if not mock:                    # the T_S selection re-derived (leak check against every LCB v6 row included)
            from rse.taco import sets as TS
            tv = TS.verify(rederive=True)
            if not tv["ok"]:
                raise SystemExit(f"rse.b32 prepare: the T_S selection (rse/data/sets_taco.json) does not verify: "
                                 f"{tv['problems'][:5]}")
    else:
        from rse import sets as SE
        v = SE.verify_files()
        if not v["ok"]:
            raise SystemExit(f"rse.b32 prepare: rse/data/sets_v1.json role files do not verify: {v['problems']}")
    items = dom.check_items(mock)
    tok_sha = None
    total = None
    if mock:
        fp = f"mock:{C.MODEL}"
    else:
        from fw01 import gen as G
        from rsicore.config import resolve_model

        from rse import note as N
        ck = Path(resolve_model(str(model_path or C.MODEL)))
        fp = G.model_fingerprint(ck, False)
        tok_sha = N.tokenizer_fingerprint(ck)
        if os.environ.get(C.TOKENIZER_SHA_ENV) != tok_sha:
            raise SystemExit("rse.b32 prepare: RSE_TOKENIZER_SHA is not the checkpoint's tokenizer (i2_common.sh sets it)")
        from rse.cli import _location_problems
        bad, _ = _location_problems({"heldout_items": dom.heldout_dir(), "run_dir": str(run_dir)}, mock)
        if bad:
            raise SystemExit("rse.b32 prepare: held-out material is readable by the sandbox:\n  - " + "\n  - ".join(bad))
        from rse.lcb import config as L
        total = L.gpu_total_gib(_env_gpus())
    plan = serving_plan(dom, total, mock)
    core = dict(lock_want(dom, mock, live=not mock), model_fingerprint=fp, tokenizer_sha256=tok_sha)
    lk = RL.create(run_dir, core)
    if "b32_serving_plan" not in RL.load(run_dir):
        RL.add(run_dir, "b32_serving_plan", plan)
    print(f"[b32] {dom.name}: concurrency {core['concurrency']} requests / replica ({core['concurrency_source']}; "
          f"card {total} GiB)", file=sys.stderr)
    return {"run_lock": str(RL.path(run_dir)), "core_sha": lk["core_sha"], "domain": dom.name, "items": items,
            "sets": core["sets"], "concurrency": core["concurrency"], "concurrency_source": core["concurrency_source"]}


def lock(run_dir: Path, dom, mock: bool, **added) -> dict:
    """The run-lock check of every b32 step: iteration and domain, every non-live core field (concurrency only when
    RSE_B32_CONCURRENCY / _64K is set), and every given added field."""
    from rse import runlock as RL
    run_dir = Path(run_dir)
    lk = RL.load(run_dir)
    core = lk["core"]
    if core.get("iteration") != ITERATION:
        raise SystemExit(f"rse.b32: {run_dir} is not a b32 run dir (iteration {core.get('iteration')!r})")
    if core.get("domain") != dom.name:
        raise SystemExit(f"rse.b32: {run_dir} is a run dir of domain {core.get('domain')!r}, not {dom.name!r}")
    if bool(core.get("mock")) != bool(mock):       # before lock_want: a real step never resolves the tokenizer here
        raise SystemExit(f"rse.b32: {run_dir} has core mock {core.get('mock')!r}, this step mock {bool(mock)!r}")
    want = lock_want(dom, mock)
    if not (os.environ.get(K.CONC_ENV) or os.environ.get(K.CONC64_ENV)):
        for k in CONC_KEYS:
            want.pop(k)
    want.update(added)
    return RL.verify(run_dir, **want)


def guard(run_dir: Path, dom, gpus: list, mock: bool) -> dict:
    """Guard v3 calibration + stability of this run dir (rse.degen.run_calibration); the card is checked first."""
    from rse import degen as DEG
    lk = lock(run_dir, dom, mock)
    if not mock:
        from rse.lcb import config as L
        bad = L.card_mismatch(lk.get("b32_serving_plan"), L.gpu_total_gib(gpus))
        if bad:
            raise SystemExit(f"rse.b32 guard: {bad}")
    P = CM.Paths(run_dir)
    r = DEG.run_calibration(P.guard, None if mock else C.MODEL, list(gpus), mock, run_dir=Path(run_dir))
    if not r["stability_pass"]:
        raise SystemExit(f"rse.b32 guard: the stability check failed ({P.guard}/guard_stability.json)")
    return r
