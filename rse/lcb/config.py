"""iter-2 v3 constants: LiveCodeBench release_v6 (research-plan/iter-2/plan-v3-livecodebench.md, revision v3.1).

Roles: L_T (sealed test, the newest ~455 problems cut at a contest boundary; loaded only by the final test step),
L_S (construction, 300), L_E (evaluation, the rest). Seeds: fw01.gen sample_seed(SEED, j, BLOCK_N); the selection
samples of L_E's hard set are the health-check samples (blocks SELECTION_BLOCKS, 80k, zero adapter); every comparison
stage starts at COMPARISON_FIRST_BLOCK so no comparison sample re-draws a selection sample.
Decoding, guard v3 rule and the edit caps are iter-1's (rse.config); MAX_MODEL_LEN / BF_SLACK / MAX_LORAS are
rse.i2.config's (the same served model).
"""
from __future__ import annotations

import os
from pathlib import Path

from rse import config as C
from rse.i2 import config as K

HERE = Path(__file__).resolve().parent

# ---- the contract other modules code against
ROLES = ("L_S", "L_E")                     # roles whose items can be loaded by default
TEST_ROLE = "L_T"                          # sealed: items only through rse.lcb.items.load(..., unseal=...)
ALL_ROLES = ("L_S", "L_E", "L_T")
CAP_80K = 81920                            # the ONE generation cap (health / selection and evaluation stages)
SEED = 42                                  # = rse.config.SEED
BLOCK_N = 2                                # samples per seed block (= rse.i2.config.BLOCK_N)
SELECTION_BLOCKS = [0, 1]                  # 4 selection samples per item (health check of L_S u L_E)
COMPARISON_FIRST_BLOCK = 2                 # first seed block of any comparison stage
DATASET = "lcb_v6"                         # fw01.gen job 'dataset' field of every LCB job

assert SEED == C.SEED and BLOCK_N == K.BLOCK_N and CAP_80K + K.BF_SLACK + 8192 <= K.MAX_MODEL_LEN

PREFIX_CAPS = (16384, 32768, 65536)        # prefix readouts of an 80k trajectory (strict: stop and n_tok <= c)
REPORT_CAPS = PREFIX_CAPS + (CAP_80K,)      # health report: the prefixes and the cap itself
SELECTION = {"seed": SEED, "blocks": list(SELECTION_BLOCKS), "block_n": BLOCK_N,
             "source": "health stage (zero adapter, 80k, blocks 0-1), rse.lcb.health"}

# ---- split (rse.lcb.sets; fixed before any model output exists)
SPLIT_SEED = 42
TEST_MIN = 455                             # L_T = smallest newest set of whole contests with >= TEST_MIN problems
S_SIZE = 300                               # L_S size; L_E = the rest of the non-test problems
REBALANCE_MAX = 1                          # one rebalance between L_S and L_E, before any candidate build record

# ---- health-check gate (plan table, step B; every criterion at CAP_80K)
GATE = {"W_min_pct": 15.0, "T_max_pct": 5.0, "hard_L_E_min": 80}

# ---- data locations
DATA_PROCESSED = C.REPO / "data" / "processed"
NORMALISED = "lcb_v6.jsonl"
TESTS_INDEX = "lcb_v6_tests_index.json"
SOURCES = C.REPO / "data" / "scripts" / "lcb_v6_sources.json"
MANIFEST = C.DATA / "sets_lcb.json"
SEALED_FILE = C.DATA / "sealed" / "lcb_sealed_test_ids.json"
ITEMS_ENV = "RSE_LCB_ITEMS_DIR"
DEFAULT_ITEMS_DIR = C.REPO / "experiment_records" / "rse_lcb_items"
RAW_ENV = "RSE_LCB_RAW_DIR"
OUT_ENV = "RSE_LCB_OUT"
UNSEAL_ENV = "RSE_LCB_UNSEAL_TEST"         # must be '1' in addition to a sealed gate record (rse.lcb.items)

# ---- grader (rse.lcb.grade): the official LiveCodeBench evaluator settings
GRADE_TIMEOUT_S = 6                        # per-test timeout of lcb_runner (codegen_metrics default, --timeout 6)
GRADE_OUTER_MARGIN_S = 120                 # infrastructure limit on top of the official global timeout
SANDBOX_ENV = "RSE_LCB_SANDBOX"            # docker (default on real runs) | local (explicit opt-in)
PROCS_ENV = "RSE_LCB_GRADE_PROCS"
IMAGE = os.environ.get("RSI_SANDBOX_IMAGE", "rsi-eval-sandbox:0.1")
LCB_RUNNER = C.REPO / "eval" / "third_party" / "LiveCodeBench"


# ---- serving
CONCURRENCY_ENV = "RSE_LCB_CONCURRENCY"
# Requests in flight per replica (client side, fw01.gen Endpoint semaphore). Each request is one seed block of n = 2
# sequences and holds its client slot until BOTH children stop (non-streaming), so 64 requests put at most 128
# sequences into vLLM (= --max-num-seqs 128) but on average fewer: the shorter child's scheduler slot stays empty
# until its sibling stops (time-average occupancy E[a + b] / (2 E[max(a, b)]) ~ 0.65-0.75 for 80k-cap lengths).
# More requests would wait in vLLM's queue and back-fill those slots; KV demand is bounded by --max-num-seqs either
# way. Qwen3.5-9B's 8 full-attention layers (1 in 4) DO keep per-token KV (~16-32 KiB / token); only its 24 linear
# layers keep a fixed per-sequence state. 64 is the default for the HEALTH stage (the first launch, before this
# model's KV use is measured): on a B300 its peak (128 running sequences) fits the KV pool with margin (serving_plan:
# ~3.1M tokens p99 demand vs ~6.2M capacity at 32 KiB / token); on an 80 GB card it does NOT (pool ~1.5M tokens), so
# prepare lowers the default to serving_plan()'s safe value when it detects a smaller card. The health stage measures
# running / waiting sequences, KV usage and preemptions (rse.lcb.score probe) and prints a recommendation for the
# eval stages, applied only through the recorded `rse/lcb/cli.py set-eval-concurrency` (run lock).
DEFAULT_CONCURRENCY = 64
PROBE_ENV = "RSE_LCB_PROBE_S"              # seconds between /metrics samples of every replica (0 = off)
PROBE_S = 30
# Assumptions of the a-priori serving plan (printed with it; the health probe replaces them by measurements).
SERVING = {
    "budget_gib": 220, "util_cap": 0.95, "max_num_seqs": 128,     # fw01.profile.server_args / rsicore.servers cap
    "weights_gib": 16.8,                   # Qwen3.5-9B bf16 (fw01.profile weights_gb 18 GB)
    "lora_slots": 10, "lora_gib_per_slot": 0.3,                   # --max-loras 9 + the guard tiny, rank 64 padded
    "workspace_gib": 6.0,                  # activations, CUDA graphs, sampler (vLLM profile run)
    "kv_bytes_per_token": 32768,           # 8 full-attention layers x 4 KV heads x 256 dims x (K, V) x bf16;
                                           # 2 KV heads would halve it (the probe reads the real pool size)
    "state_mib_per_seq": 40,               # Gated-DeltaNet recurrent + conv state of 24 linear layers
    "length_median": 16000, "length_sigma": 0.9,                  # lognormal answer length, capped at CAP_80K:
    "prompt_tokens": 1000,                 # mean 22.5k, 3.5% truncated (inside the T <= 5% gate)
    "headroom": 0.9, "z_p99": 2.33,
}


def concurrency_env() -> int | None:
    v = os.environ.get(CONCURRENCY_ENV)
    return max(1, int(v)) if v else None


def concurrency() -> int:
    """$RSE_LCB_CONCURRENCY, else DEFAULT_CONCURRENCY (prepare may lower the default for a small card; the value a run
    uses is the run lock's lcb_concurrency)."""
    return concurrency_env() or DEFAULT_CONCURRENCY


def live_tokens(median: float | None = None, sigma: float | None = None, cap: int = CAP_80K,
                prompt: int | None = None, n: int = 4000) -> dict:
    """Time-averaged live context of one busy scheduler slot (prompt + tokens generated so far) for lognormal answer
    lengths capped at `cap`: mean = prompt + E[L^2] / (2 E[L]) (a slot holds a length-L sequence for time ~ L with
    mean context L / 2), sd from the length-biased second moment. Deterministic quantile grid."""
    import math
    from statistics import NormalDist
    s = SERVING
    med = float(median if median is not None else s["length_median"])
    sig = float(sigma if sigma is not None else s["length_sigma"])
    pr = float(prompt if prompt is not None else s["prompt_tokens"])
    nd = NormalDist()
    ls = [min(float(cap), med * math.exp(sig * nd.inv_cdf((k + .5) / n))) for k in range(n)]
    e1 = sum(ls) / n
    e2 = sum(x * x for x in ls) / n
    e3 = sum(x ** 3 for x in ls) / n
    mean = pr + e2 / (2 * e1)
    m2 = e3 / (3 * e1) + pr * e2 / e1 + pr * pr
    return {"mean_length": round(e1), "truncated_share": round(sum(1 for x in ls if x >= cap) / n, 4),
            "live_mean": round(mean), "live_sd": round(math.sqrt(max(0.0, m2 - mean * mean)))}


def serving_plan(total_gib: float | None, conc: int | None = None, block_n: int = BLOCK_N, **over) -> dict:
    """A-priori KV check of one replica (fw01.profile.server_args flags; SERVING assumptions, overridable by keyword):
    KV pool = min(budget, util_cap x card) - weights - LoRA slots - workspace - per-sequence state; demand at `conc`
    requests = R = min(n x conc, max_num_seqs) running sequences x live_mean + z_p99 x sqrt(R) x live_sd (p99 of a sum
    of R independent slots). safe_concurrency = the largest request count whose p99 demand stays within headroom x
    pool. total_gib None (no GPU visible): nothing is checked."""
    import math
    s = dict(SERVING, **over)
    lv = live_tokens(s["length_median"], s["length_sigma"], CAP_80K, s["prompt_tokens"])
    out = {"assumptions": s, "live": lv, "total_gib": total_gib, "concurrency": conc, "block_n": block_n}
    if total_gib is None:
        return dict(out, checked=False, note="no GPU memory reading: not checked")
    budget = min(float(s["budget_gib"]), float(s["util_cap"]) * float(total_gib))
    fixed = s["weights_gib"] + s["lora_slots"] * s["lora_gib_per_slot"] + s["workspace_gib"]
    state = s["max_num_seqs"] * s["state_mib_per_seq"] / 1024.0
    pool_gib = max(0.0, budget - fixed - state)
    cap_tok = int(pool_gib * 2 ** 30 / s["kv_bytes_per_token"])

    def demand(c):
        r = min(block_n * c, s["max_num_seqs"])
        return r, int(r * lv["live_mean"] + s["z_p99"] * math.sqrt(r) * lv["live_sd"])
    safe = 0
    for c in range(1, s["max_num_seqs"] + 1):
        if demand(c)[1] <= s["headroom"] * cap_tok:
            safe = c
    out.update(checked=True, budget_gib=round(budget, 1), budget_capped=budget < float(s["budget_gib"]),
               kv_pool_gib=round(pool_gib, 1), kv_capacity_tokens=cap_tok, safe_concurrency=safe)
    if conc is not None:
        r, d = demand(int(conc))
        out.update(running_seqs=r, demand_p99_tokens=d, fits=d <= s["headroom"] * cap_tok)
    return out


def default_concurrency_for(total_gib: float | None) -> int:
    """DEFAULT_CONCURRENCY, lowered to serving_plan's safe value (a multiple of 4, >= 4) on a card too small for it.
    80 GiB H800 (nvidia-smi 81,559 MiB = 79.6 GiB): budget 0.95 x 79.6 = 75.6 GiB, KV pool ~44.8 GiB ~1.47M tokens at
    32 KiB / token -> 24 requests (48 running sequences, p99 demand ~1.29M tokens <= 0.9 x pool)."""
    p = serving_plan(total_gib, DEFAULT_CONCURRENCY)
    if not p.get("checked") or p["fits"]:
        return DEFAULT_CONCURRENCY
    return max(4, p["safe_concurrency"] // 4 * 4)


def prepare_concurrency(env_value: int | None, total_gib: float | None, mock: bool) -> tuple[int, dict | None]:
    """(lcb_concurrency, serving plan) that prepare records in the run lock. Explicit $RSE_LCB_CONCURRENCY wins (the
    plan is still recorded, checked when the card is readable); otherwise the default for the detected card. A real
    run with neither a GPU memory reading nor an explicit value is refused: the B300 default (64) would oversubscribe
    an 80 GB card's KV pool and preempt for the whole run, and the value cannot change after prepare."""
    if mock:
        return (env_value or DEFAULT_CONCURRENCY), None
    if env_value is not None:
        return int(env_value), serving_plan(total_gib, int(env_value))
    if total_gib is None:
        raise SystemExit("rse.lcb prepare: cannot read the GPU memory (nvidia-smi missing or failing), so the "
                         "per-replica concurrency cannot be sized for the card. Run prepare on the GPU server, or set "
                         f"{CONCURRENCY_ENV} explicitly ({default_concurrency_for(79.6)} for 80 GB cards such as H800, "
                         f"{DEFAULT_CONCURRENCY} for B300); the value is fixed in the run lock from then on")
    c = default_concurrency_for(total_gib)
    return c, serving_plan(total_gib, c)


CARD_TOLERANCE_GIB = 2.0                   # nvidia-smi totals of one card model differ by well under this


def card_mismatch(plan: dict | None, total_gib: float | None) -> str | None:
    """Why a scoring launch on cards of `total_gib` may not use the concurrency prepare sized for the card in `plan`
    (the run lock's lcb_serving_plan), or None. Unknown either side: None (nothing to compare)."""
    if not plan or not plan.get("checked") or plan.get("total_gib") is None or total_gib is None:
        return None
    if abs(float(plan["total_gib"]) - float(total_gib)) <= CARD_TOLERANCE_GIB:
        return None
    return (f"the run lock's serving plan was made for {plan['total_gib']} GiB cards (concurrency "
            f"{plan.get('concurrency')} per replica), this launch sees {total_gib} GiB cards: a run stays on one card "
            "model (the request concurrency and the server memory budget were sized for it); use a new run dir")


def gpu_total_gib(gpus: list | None = None) -> float | None:
    """Smallest total memory (GiB) of the GPUs `gpus` (nvidia-smi indices; empty / None = every listed GPU). None when
    nvidia-smi is missing or fails, or a requested GPU is not listed (callers: prepare then refuses without an
    explicit concurrency, the build treats the card as small, the card check has nothing to compare). Allocates
    nothing."""
    import shutil
    import subprocess
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    vals = {}
    for line in r.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            try:
                vals[int(parts[0])] = float(parts[1]) / 1024.0
            except ValueError:
                pass
    if gpus and any(g not in vals for g in gpus):
        return None
    want = list(gpus) if gpus else list(vals)
    return round(min(vals[g] for g in want), 1) if want else None


def processed_dir() -> Path:
    return Path(os.environ.get("RSE_LCB_PROCESSED_DIR") or DATA_PROCESSED)


def raw_dir() -> Path:
    """$RSE_LCB_RAW_DIR, else data/raw/livecodebench, else (a worktree without data/raw) next to where data/processed
    points."""
    v = os.environ.get(RAW_ENV)
    if v:
        return Path(v)
    p = C.REPO / "data" / "raw" / "livecodebench"
    if p.exists():
        return p
    return (C.REPO / "data" / "processed").resolve().parent / "raw" / "livecodebench"


def items_dir() -> Path:
    v = os.environ.get(ITEMS_ENV)
    return Path(v).resolve() if v else DEFAULT_ITEMS_DIR


def grade_procs() -> int:
    v = os.environ.get(PROCS_ENV)
    if v:
        return max(1, int(v))
    try:                                    # the CPUs this process may use (affinity / cpuset), not the host's
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 2
    return max(1, min(48, n // 2))


def config_digest() -> str:
    """Hash of every constant a stage depends on (recorded in the run lock)."""
    import hashlib
    import json
    d = {"roles": ALL_ROLES, "caps": [CAP_80K], "seed": SEED, "block_n": BLOCK_N,
         "selection": SELECTION_BLOCKS, "comparison_first": COMPARISON_FIRST_BLOCK, "dataset": DATASET,
         "split": [SPLIT_SEED, TEST_MIN, S_SIZE], "gate": GATE, "grade_timeout": GRADE_TIMEOUT_S}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]
