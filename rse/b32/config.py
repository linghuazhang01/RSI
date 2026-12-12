"""b32 constants (fixed 32k-token budget, code + math, generation 1) and the a-priori serving concurrency.

Concurrency (requests in flight per vLLM replica, one replica per GPU, n = 2 sequences per request) is chosen before
any b32 output exists and locked in the run lock at prepare. rse.lcb.config.serving_plan's lognormal length model
under-predicted the KV use at 80k (about 74% predicted p99 at 24 requests against a measured p95 of 91.6%), so b32
uses an all-truncate upper bound with the KV pool measured on the server (8 x H800, 0.95 utilisation: weights 18.42
GiB, KV pool 54.14 GiB = 1,747,106 tokens per replica):

    every running sequence grows from 0 to the cap, so its time-averaged live context is prompt + cap / 2 with SD
    cap / sqrt(12); p99 demand at c requests = R * mean + Z_P99 * sqrt(R) * SD with R = min(2 c, MAX_NUM_SEQS);
    safe c = the largest c whose p99 demand stays within HEADROOM x pool; locked value = safe rounded down to a
    multiple of CONC_STEP (at least CONC_STEP).

    code 32k (prompt 1,500): safe 38 -> 36 (84.4% of the pool)   math 32k (prompt 500): safe 40 -> 40 (88.6%)
    code 64k: safe 18 -> 16 (77.0%)                               math 64k: safe 19 -> 16 (75.2%)

Validation: the same bound at 80k with 24 requests gives about 138% of the pool, while the measured KV p95 there was
91.6% (max 99.97%): the bound is conservative.

The bound depends on the mean prompt and the cap, not on the item count: the code health check on T_S u L_E (600 + 282
= 882 items x 4 = 3,528 trajectories, about 7.1 GPU-h at the prior rate; it was 582 x 4 on L_S u L_E) keeps 36. The
code prompt prior 1,500 is the LCB value; T_S (TACO statements in the same LCB prompt) is unmeasured: 36 stays within
the bound up to a mean prompt of 2,500 tokens, at 3,000-4,000 the bound gives 32 (RSE_B32_CONCURRENCY=32 in a new run
dir).
"""
from __future__ import annotations

import hashlib
import json
import math
import os

CAP = 32768
FOLLOWUP_CAP = 65536
SEED = 42
BLOCK_N = 2
SELECTION_BLOCKS = [0, 1]
COMPARISON_FIRST_BLOCK = 2
DOMAINS = ("code", "math")
DOMAIN_ENV = "RSE_B32_DOMAIN"
OUT_ENV = "RSE_B32_OUT"
GENERATION = 1                         # only generation 1 is implemented (a later one names a base adapter)
MIN_H = 80
MOCK_MIN_H_ENV = "RSE_B32_MOCK_MIN_H"  # mock only: overrides MIN_H (gate-failure test)
FAMILY = 2
LEVEL = 0.975
GUARD_LEVEL = 0.95
GUARD_MARGIN_POINTS = -3.0
REJECT_UPPER_POINTS = 5.0
N_BOOT = 2000
DEFAULT_COUNTS = {"cand_samples": 8, "random_samples": 8, "ref_samples": 16, "guard_samples": 8}
COUNTS_ENV = "RSE_B32_COUNTS"
GUARD_SAMPLES_ENV = "RSE_B32_GUARD_SAMPLES"
FOLLOWUP_SAMPLES = 4
HEALTH_ADAPTER = "zero"                # = rse.lcb.health.HEALTH_ADAPTER (rse.lcb.score.health_cost reads it)
ZEROS = ("zT", "zC")
GUARD_ZERO = "zV"
FOLLOWUP_ZERO = "zF"
CANDIDATES = ("T1", "C1")
RANDOM_OF = {"T1": "R-T1", "C1": "R-C1"}
# serving (module doc)
MEASURED_POOL_TOKENS = 1_747_106
MEASURED_CARD_GIB = 79.6
CARD_TOLERANCE_GIB = 2.0
HEADROOM = 0.9
Z_P99 = 2.33
MAX_NUM_SEQS = 128
CONC_STEP = 4
PROMPT_TOKENS = {"code": 1500, "math": 500}
CONC_ENV = "RSE_B32_CONCURRENCY"
CONC64_ENV = "RSE_B32_CONCURRENCY_64K"
# estimates
PRIOR_TOKENS_PER_REPLICA_S = 2500.0    # assumption until the health stage is measured
PRIOR_MEAN_TOKENS = {"code": 18000, "math": 14000}

assert SEED == 42 and BLOCK_N == 2


def _demand(r: int, mean: float, sd: float) -> float:
    return r * mean + Z_P99 * math.sqrt(r) * sd


def plan_concurrency(cap: int, prompt_tokens: int, pool_tokens: int = MEASURED_POOL_TOKENS) -> dict:
    """The all-truncate KV bound of one replica (module doc) -> {cap, prompt_tokens, pool_tokens, live_mean, live_sd,
    safe, value, running_seqs, demand_p99, demand_share, rule}."""
    mean = float(prompt_tokens) + cap / 2.0
    sd = cap / math.sqrt(12.0)
    budget = HEADROOM * pool_tokens
    safe = 0
    for c in range(1, MAX_NUM_SEQS + 1):
        if _demand(min(BLOCK_N * c, MAX_NUM_SEQS), mean, sd) <= budget:
            safe = c
    value = max(CONC_STEP, safe // CONC_STEP * CONC_STEP)
    r = min(BLOCK_N * value, MAX_NUM_SEQS)
    d = _demand(r, mean, sd)
    return {"cap": int(cap), "prompt_tokens": int(prompt_tokens), "pool_tokens": int(pool_tokens),
            "live_mean": round(mean, 1), "live_sd": round(sd, 1), "safe": safe, "value": value, "running_seqs": r,
            "demand_p99": int(round(d)), "demand_share": round(d / pool_tokens, 4),
            "rule": (f"all-truncate bound: live context prompt + cap/2 (SD cap/sqrt(12)); p99 demand R*mean + {Z_P99}*"
                     f"sqrt(R)*SD with R = min({BLOCK_N}c, {MAX_NUM_SEQS}) <= {HEADROOM} x pool; locked = safe "
                     f"rounded down to a multiple of {CONC_STEP}")}


def validation_80k() -> dict:
    """The bound at the measured 80k operating point (24 requests, prompt 1,500): demand share of the pool, against
    the measured KV p95 of 91.6% (max 99.97%)."""
    mean, sd = 1500 + 81920 / 2.0, 81920 / math.sqrt(12.0)
    d = _demand(48, mean, sd)
    return {"cap": 81920, "requests": 24, "bound_share": round(d / MEASURED_POOL_TOKENS, 4),
            "measured_kv_p95": 0.916, "measured_kv_max": 0.9997}


def _env_int(env: dict, k: str) -> int | None:
    v = env.get(k)
    if v in (None, ""):
        return None
    x = int(v)
    if x < 1:
        raise SystemExit(f"rse.b32: {k}={v} must be >= 1")
    return x


def concurrency_for(domain: str, env: dict | None = None) -> tuple[dict, str, dict]:
    """({"32768": requests, "65536": requests}, source 'plan' | 'env', {cap: plan}) of a domain. RSE_B32_CONCURRENCY /
    RSE_B32_CONCURRENCY_64K override the plan values (recorded as source 'env')."""
    if domain not in DOMAINS:
        raise SystemExit(f"rse.b32: unknown domain {domain!r} (domains {DOMAINS})")
    env = os.environ if env is None else env
    plans = {str(c): plan_concurrency(c, PROMPT_TOKENS[domain]) for c in (CAP, FOLLOWUP_CAP)}
    out = {k: p["value"] for k, p in plans.items()}
    src = "plan"
    for cap, k in ((CAP, CONC_ENV), (FOLLOWUP_CAP, CONC64_ENV)):
        v = _env_int(env, k)
        if v is not None:
            out[str(cap)] = v
            src = "env"
    return out, src, plans


def config_digest(domain: str) -> str:
    """sha256[:16] of the shared constants, the domain and its prompt prior (run-lock core field b32_config)."""
    if domain not in DOMAINS:
        raise SystemExit(f"rse.b32: unknown domain {domain!r} (domains {DOMAINS})")
    d = {"cap": CAP, "followup_cap": FOLLOWUP_CAP, "seed": SEED, "block_n": BLOCK_N, "selection": SELECTION_BLOCKS,
         "comparison_first": COMPARISON_FIRST_BLOCK, "generation": GENERATION, "min_h": MIN_H, "family": FAMILY,
         "level": LEVEL, "guard_level": GUARD_LEVEL, "guard_margin": GUARD_MARGIN_POINTS,
         "reject_upper": REJECT_UPPER_POINTS, "n_boot": N_BOOT, "followup_samples": FOLLOWUP_SAMPLES,
         "health_adapter": HEALTH_ADAPTER, "zeros": ZEROS, "guard_zero": GUARD_ZERO, "followup_zero": FOLLOWUP_ZERO,
         "candidates": CANDIDATES, "random_of": RANDOM_OF,
         "serving": [MEASURED_POOL_TOKENS, HEADROOM, Z_P99, MAX_NUM_SEQS, CONC_STEP],
         "domain": domain, "prompt_tokens": PROMPT_TOKENS[domain]}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]
