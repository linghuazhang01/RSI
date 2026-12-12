"""rchain constants (fixed 32,768-token budget, Qwen3.5-9B on 8 x H800) and config_digest.

Every number that shapes a decision is here and enters config_digest (chain lock core field rchain_config): a chain
started under one set of constants is never continued under another.
"""
from __future__ import annotations

import hashlib
import json
import os

from rse import config as C
from rse.b32 import config as BK

ITERATION = "rchain"
GEN_ITERATION = "rchain_gen"
FINAL_ITERATION = "rchain_final"
DOMAINS = ("math", "code")
DOMAIN_ENV = "RSE_RCHAIN_DOMAIN"
OUT_ENV = "RSE_RCHAIN_OUT"

CAP = 32768
assert CAP == BK.CAP
SEED = 42
BLOCK_N = 2
N_BOOT = 2000

K_SESSIONS = 8
RANK_CAP = 64
TAU = C.TAU                                   # 0.1: ||dW||_F / ||W||_F per module

MAX_GENS = 5
STOP_AFTER_EMPTY = 2
FOLD_N = 300
N_FOLDS = 5

HEALTH_ADAPTER = "zero"
HEALTH_BLOCKS = [0, 1]                        # 4 samples: selection samples of H_g / V_g and the diagnosis

PROBE_N = 48
PROBE_SAMPLES = 2
PROBE_BLOCKS = [2]
PROBE_MAX_PER_SESSION = 3
PROBE_TIMEOUT_S = 2400
PROBE_MAX_CONCURRENT = 2
PROBE_ZERO = "pz"
PROBE_ORDER_SEED = "rchain:probe:g{g:02d}:{id}"

TOP_GATE = 3
FILTER_MIN_EDITOR = 1                         # the top TOP_GATE keep >= 1 editor-written candidate when one is eligible

# Length rule of the pre-gate filter (rse.rchain.filter): a candidate whose probe mean generated length (48 screen
# items x 2 samples at 32k, minus the zero adapter on the same seeds) INCREASES by more than this is rejected with the
# recorded reason 'length_increase'. Arithmetic (UNMEASURED on this probe; iter-1 re-read of 41 scored candidates at
# a 32k prefix with 2 samples per item): neutral edits and matched randoms moved the mean length by about +/-700
# tokens, i.e. a standard error of the paired by-item mean of about 350 tokens (700 ~ 2 SE); the six catastrophic
# edits lengthened generation by +3,700 to +11,000. A threshold of 1,500 = ~4.3 SE above 0 (a neutral edit is
# rejected with probability ~1e-5 under a normal approximation) and 2,200 tokens (~6 SE) below the smallest
# catastrophic increase. The probe reports se_dLen per candidate, so generation 1 checks the 350-token assumption.
LENGTH_INCREASE_MAX_TOKENS = 1500

# Scripted seed candidates (rse.rchain.seeds): RSE_RCHAIN_SEEDS off (default) | gen1 | all, locked at prepare. Seeds
# are a competing SCRIPTED baseline, not part of the method (2026-12-12 decision): off by default.
SEEDS_ENV = "RSE_RCHAIN_SEEDS"
SEED_MODES = ("gen1", "all", "off")
SEEDS_DEFAULT = "off"
SEED_LEAF = "mlp.down_proj"
SEED_IDX = 0
SEED_SVD_K = 8                                # the api.svd default k
SEED_DEVICE = "cpu"
SEED_FAMILY = (
    {"name": "SD_t01", "layers": [10, 19], "factor": 0.40, "note": "AT_t10 layers, stronger shrink"},
    {"name": "SD_t02", "layers": [10, 19], "factor": 0.55, "note": "the iter-1 AT_t10 recipe"},
    {"name": "SD_t03", "layers": [10, 19], "factor": 0.70, "note": "AT_t10 layers, weaker shrink"},
    {"name": "SD_t04", "layers": [4, 9], "factor": 0.55, "note": "AT_t10 factor, earlier layers"},
    {"name": "SD_t05", "layers": [20, 26], "factor": 0.55, "note": "AT_t10 factor, later layers (not 27-31)"},
)
GATE_SLOTS = {0: [2, 3, 4, 5], 1: [6, 7, 8, 9], 2: [2, 3, 4, 5]}   # rank slot -> blocks (candidate and its random)
GATE_ZEROS = {"zT": [2, 3, 4, 5], "zC": [6, 7, 8, 9]}               # pooled reference: 16 samples per H item
GATE_GUARD_ZERO = "zV"
GATE_V_BLOCKS = [2, 3]                                               # 4 samples per V item, every adapter + zV
GATE_COUNTS = {"ref": 16, "cand": 8, "random": 8, "guard": 4}
ACCEPT_H_LEVEL = 0.80
ACCEPT_V_LEVEL = 0.90
ACCEPT_V_MARGIN = -3.0
IDX_SEED_H = 3032                             # + g: the by-item bootstrap resample of the gate on H_g
IDX_SEED_V = 4032                             # + g: on V_g

# final evaluation (rse.rchain.final, Part C): levels of rse.b32.gate.judge
FINAL_SELECTION_BLOCKS = [0, 1]
FINAL_ZEROS = {"zT": [2, 3, 4, 5], "zC": [6, 7, 8, 9]}
FINAL_CAND_BLOCKS = [2, 3, 4, 5]              # M_final and R_final on H
FINAL_V_BLOCKS = [2, 3, 4, 5]                 # M_final, R_final, zV on V (8 per item)
FINAL_LEVEL = BK.LEVEL                        # 0.975
FINAL_GUARD_LEVEL = BK.GUARD_LEVEL            # 0.95
FINAL_GUARD_MARGIN = BK.GUARD_MARGIN_POINTS   # -3

# GPU split of the session phase
GPUS_ENV = "RSE_GPUS"
SESSION_GPUS_ENV = "RSE_RCHAIN_SESSION_GPUS"  # default: the first 5 of RSE_GPUS (4 main replicas + 1 train GPU)
PROBE_GPUS_ENV = "RSE_RCHAIN_PROBE_GPUS"      # default: the last 3
N_SESSION_GPUS_DEFAULT = 5

# Session-replica memory plan (impl audit 2026-12-12, finding 10.1): each main session replica holds a vLLM server and,
# with the tools on the replicas, an HF copy of M_g plus the tool workspace (WeightStore LRU, acts() logits, Gram
# matrices, eigh workspace). Estimated tool peak ~28 GiB (UNMEASURED: 18.4 GiB bf16 weights + ~2 CUDA context + ~2
# acts logits [4, 1024, 248320] bf16 + 0.6 Gram + 1.2 eigh + 1.6 WeightStore + 2-3 activations). Defaults chosen so the
# per-replica peak stays well under the 79.6 GiB H800: tools on the replicas with vLLM 38 GiB (peak ~66 GiB, margin
# ~13 GiB), or tools on the train GPU (RSE_RCHAIN_TOOLS_ON=train) with vLLM 60 GiB. Every value is env-adjustable;
# prepare prints the plan; the session phase refuses (exit 3) a plan whose estimated peak exceeds the card minus the
# margin or whose vLLM budget leaves no KV room. Generation 1 measures the real peak (nvidia-smi lines in the logs).
SESSION_VLLM_GIB_ENV = "RSE_RCHAIN_SESSION_VLLM_GIB"
TOOLS_ON_ENV = "RSE_RCHAIN_TOOLS_ON"          # replicas (default) | train
TOOLS_ON_MODES = ("replicas", "train")
SESSION_VLLM_GIB_DEFAULT = {"replicas": 38, "train": 60}
TOOLS_PEAK_GIB_EST = 28.0                     # UNMEASURED estimate of the tool workspace on a replica GPU
MODEL_WEIGHTS_GIB = 18.4                      # bf16 Qwen3.5-9B
MIN_KV_GIB = 6.0                              # vLLM budget must leave at least this for the KV cache
CARD_MARGIN_GIB = 4.0
H800_GIB = 79.6

# Method switches (2026-12-12): locked into the chain lock at prepare (core 'switches'); a fork arm overrides some of
# them for its own generation (rse.rchain.fork, its arm lock). Every record / report carries the effective switches.
PROBE_ENV = "RSE_RCHAIN_PROBE"                # on (default) | off: off = open loop, no api.probe in the sessions; the
                                              # script probes every built candidate once (filter readout 'script')
EXPERIENCE_ENV = "RSE_RCHAIN_EXPERIENCE"      # notes (default) | raw (raw practice history)
LENGTH_FILTER_ENV = "RSE_RCHAIN_LENGTH_FILTER"  # off (default: recorded flag would_reject_length) | on (reject)
PRIOR_ENV = "RSE_RCHAIN_PRIOR"                # off (default) | on: the iter-1 prior-evidence note N_0 in generation 1
BASELINE_ENV = "RSE_RCHAIN_BASELINE"          # on (default) | off: the frozen recipe SD_t02 scored as its own
                                              # 'baseline' adapter at the generation-1 gate (once), in the final and in
                                              # the AIME bench (never merged, never accepted, never gated after g1)
BASELINE_GATE_GENERATIONS = (1,)              # the gates that score the baseline when it is on
GATE_ALL_ENV = "RSE_RCHAIN_GATE_ALL"          # auto (default) | on | off: score EVERY built guard-passing candidate at
#   the gate (analysis only: acceptance and the experience use the pre-frozen probe top-K). auto = on in generation 1,
#   off afterwards (a fork's joint gate always scores all).
GATE_RANDOMS_ENV = "RSE_RCHAIN_GATE_RANDOMS"  # off (default) | on: score the matched randoms at the generation gates.
#   off: the gate scores the candidates (and the zero reference) only; the matched randoms are still built and stored;
#   the selection-matched control R_sel then uses the PROBE-selected random of each accepted generation (the filter
#   script-probes the gated candidates' randoms on the probe subset). The final always scores both random controls.
SWITCHES = {"probe": (PROBE_ENV, ("on", "off"), "on"),
            "experience": (EXPERIENCE_ENV, ("notes", "raw"), "notes"),
            "length_filter": (LENGTH_FILTER_ENV, ("off", "on"), "off"),
            "seeds": (SEEDS_ENV, SEED_MODES, SEEDS_DEFAULT),
            "prior": (PRIOR_ENV, ("off", "on"), "off"),
            "baseline": (BASELINE_ENV, ("on", "off"), "on"),
            "gate_randoms": (GATE_RANDOMS_ENV, ("off", "on"), "off"),
            "gate_all": (GATE_ALL_ENV, ("auto", "on", "off"), "auto")}
SEL_RANDOM_GATE = "gate-best random (gate-scored matched randoms)"
SEL_RANDOM_PROBE = "probe-selected random (matched randoms of the gated candidates, script probe on the probe subset)"
ARM_SWITCHES = ("probe", "experience", "length_filter", "seeds", "prior", "gate_randoms")   # fork arm overrides
FORK_GATE_RANDOMS_ENV = "RSE_RCHAIN_FORK_GATE_RANDOMS"   # off | on: the joint fork gate's randoms (default: the
#   chain's gate_randoms switch); set for every arm of the fork alike (it is a property of the fork run, not of an arm)
EXPERIENCE_ARMS = {"notes": "attr", "raw": "raw-native"}   # lora_code / rse.hooks arm name of an experience mode
BASELINE_RECIPE = "SD_t02"                    # the frozen scripted recipe of the baseline adapter
BASELINE_NAME = "BL_SD_t02"

HISTORY_ENV = "RSE_RCHAIN_HISTORY"            # DEPRECATED alias of RSE_RCHAIN_EXPERIENCE (attr = notes, raw = raw)
HISTORY_MODES = {"attr": "attr", "raw": "raw-native"}
FINAL_CONCURRENCY_ENV = "RSE_RCHAIN_FINAL_CONCURRENCY"

# Merge fidelity (finding 5): the realised bf16 merge error of an accepted edit (lora_code merge_report
# max_realised_rel_err = ||bf16(W + dW) - W - dW||_F / ||dW||_F, worst module) above this is WARNED and flagged in
# model.json / chain.json / final.json (not refused: the final evaluates the exact stacked adapters on M_0, the chain's
# later generations run on the rounded checkpoint).
PRUNE_ENV = "RSE_RCHAIN_PRUNE"                # 1: cli.py prune deletes the superseded merged checkpoints (logged)
MERGE_REL_ERR_WARN = 0.05
MERGE_MIN_FREE_GIB = 40.0                     # free disk the merge needs (a full bf16 copy ~19 GB + write peak)
MERGE_MIN_FREE_ENV = "RSE_RCHAIN_MERGE_MIN_FREE_GIB"

# Fork (rse.rchain.fork): K sibling arms of one generation, differing only in their switches.
FORK_ARMS_ENV = "RSE_RCHAIN_FORK_ARMS"
FORK_CONTINUE_ENV = "RSE_RCHAIN_FORK_CONTINUE"
SMOKE_N_ITEMS = 20                              # cli.py smoke: the joint multi-LoRA stage's screen items
SMOKE_N_ADAPTERS = 24                           # ... and its LoRAs (the fork gate's plan: 3 arms x 8 candidates)
FORK_PREREGISTERED = ("P-B", "F-P")             # pre-registered arm contrasts of the fork readout
FORK_PRESETS = {"B": {"probe": "off", "experience": "raw"},
                "P": {"probe": "on", "experience": "raw"},
                "F": {"probe": "on", "experience": "notes"}}
FORK_ARMS_DEFAULT = "B,P,F"
FORK_CONTINUE_DEFAULT = "F"
FORK_HARMFUL_POINTS = -3.0                    # a session's gate dC_H below this counts as harmful
FORK_IDX_SEED = 8032                          # + g: by-item bootstrap of the paired arm differences
FORK_MAX_LORAS = 64                           # served adapters per replica in the joint fork gate (refused above)
FORK_CONCURRENCY_ENV = "RSE_RCHAIN_FORK_CONCURRENCY"

SESSIONS_CONFIG = C.REPO / "rse" / "configs" / "rchain_sessions.yaml"
MATH_FOLDS_MANIFEST = C.DATA / "sets_rchain_math.json"
CODE_FOLDS_MANIFEST = C.DATA / "sets_rchain_code.json"
MATH_FOLD_SEED = "rchain:math:folds"
MATH_FOLD_ITEMS = "heldout/rchain_math_folds.jsonl"
MATH_FOLD_ITEMS_MANIFEST = "rchain_math_manifest.json"


def config_digest(domain: str) -> str:
    """sha256[:16] of every rchain constant + the domain (chain lock core field rchain_config)."""
    if domain not in DOMAINS:
        raise SystemExit(f"rse.rchain: unknown domain {domain!r} (domains {DOMAINS})")
    d = {"iteration": ITERATION, "cap": CAP, "seed": SEED, "block_n": BLOCK_N, "n_boot": N_BOOT,
         "k_sessions": K_SESSIONS, "rank_cap": RANK_CAP, "tau": TAU, "max_gens": MAX_GENS,
         "stop_after_empty": STOP_AFTER_EMPTY, "fold_n": FOLD_N, "n_folds": N_FOLDS,
         "health": [HEALTH_ADAPTER, HEALTH_BLOCKS],
         "probe": [PROBE_N, PROBE_SAMPLES, PROBE_BLOCKS, PROBE_MAX_PER_SESSION, PROBE_TIMEOUT_S, PROBE_MAX_CONCURRENT,
                   PROBE_ZERO, PROBE_ORDER_SEED],
         "top_gate": TOP_GATE, "filter_min_editor": FILTER_MIN_EDITOR,
         "length_increase_max_tokens": LENGTH_INCREASE_MAX_TOKENS,
         "seeds": [SEED_LEAF, SEED_IDX, SEED_SVD_K, SEED_DEVICE, [dict(s) for s in SEED_FAMILY]], "gate_slots": {str(k): v for k, v in GATE_SLOTS.items()}, "gate_zeros": GATE_ZEROS,
         "gate_guard_zero": GATE_GUARD_ZERO, "gate_v_blocks": GATE_V_BLOCKS, "gate_counts": GATE_COUNTS,
         "accept": [ACCEPT_H_LEVEL, ACCEPT_V_LEVEL, ACCEPT_V_MARGIN], "idx_seeds": [IDX_SEED_H, IDX_SEED_V],
         "final": [FINAL_SELECTION_BLOCKS, FINAL_ZEROS, FINAL_CAND_BLOCKS, FINAL_V_BLOCKS, FINAL_LEVEL,
                   FINAL_GUARD_LEVEL, FINAL_GUARD_MARGIN],
         "domain": domain}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def switches(env: dict | None = None) -> dict:
    """The method switches from the environment (defaults in SWITCHES). RSE_RCHAIN_HISTORY (deprecated: attr | raw)
    is accepted as an alias of RSE_RCHAIN_EXPERIENCE (notes | raw) when the latter is unset; both set and
    contradicting is refused."""
    env = os.environ if env is None else env
    out = {}
    for k, (name, allowed, default) in SWITCHES.items():
        v = env.get(name) or default
        if v not in allowed:
            raise SystemExit(f"rse.rchain: {name}={v!r} must be one of {list(allowed)}")
        out[k] = v
    old = env.get(HISTORY_ENV)
    if old:
        if old not in HISTORY_MODES:
            raise SystemExit(f"rse.rchain: {HISTORY_ENV}={old!r} must be one of {sorted(HISTORY_MODES)}")
        alias = "notes" if old == "attr" else "raw"
        if env.get(EXPERIENCE_ENV) and env[EXPERIENCE_ENV] != alias:
            raise SystemExit(f"rse.rchain: {HISTORY_ENV}={old} contradicts {EXPERIENCE_ENV}={env[EXPERIENCE_ENV]}")
        out["experience"] = alias
    return out


def check_switches(sw: dict, keys=None) -> dict:
    """Validate a (partial) switch dict -> the same dict."""
    for k, v in sw.items():
        if k not in SWITCHES or (keys is not None and k not in keys):
            raise SystemExit(f"rse.rchain: unknown switch {k!r} (allowed {list(keys or SWITCHES)})")
        if v not in SWITCHES[k][1]:
            raise SystemExit(f"rse.rchain: switch {k}={v!r} must be one of {list(SWITCHES[k][1])}")
    return dict(sw)


def gate_all(sw: dict | None, g: int) -> bool:
    """Whether the gate of generation g scores every built guard-passing candidate (switch gate_all)."""
    v = (sw or {}).get("gate_all", "auto")
    return int(g) == 1 if v == "auto" else v == "on"


def baseline_at_gate(sw: dict | None, g: int) -> bool:
    return (sw or {}).get("baseline", "on") == "on" and int(g) in BASELINE_GATE_GENERATIONS


def history_mode(env: dict | None = None) -> tuple[str, str]:
    """(history_mode 'attr' | 'raw', arm 'attr' | 'raw-native') of the experience switch (default notes = attr)."""
    exp = switches(env)["experience"]
    hm = "attr" if exp == "notes" else "raw"
    return hm, EXPERIENCE_ARMS[exp]


def seeds_mode(env: dict | None = None) -> str:
    """RSE_RCHAIN_SEEDS (default off): the seed mode locked into the chain lock at prepare."""
    return switches(env)["seeds"]


def switches_text(sw: dict) -> str:
    return ", ".join(f"{k}={sw.get(k)}" for k in SWITCHES if k in (sw or {}))


def _int_list(s: str) -> list:
    return [int(x) for x in str(s).split(",") if x.strip()]


def gpu_split(gpus: list | None = None, env: dict | None = None) -> tuple[list, list]:
    """(session GPUs, probe GPUs): RSE_RCHAIN_SESSION_GPUS / RSE_RCHAIN_PROBE_GPUS, default the first 5 / the last 3
    of RSE_GPUS (0..7). Both non-empty, disjoint subsets of RSE_GPUS."""
    env = os.environ if env is None else env
    allg = list(gpus) if gpus is not None else _int_list(env.get(GPUS_ENV) or "0,1,2,3,4,5,6,7")
    n = len(allg)
    ses = _int_list(env[SESSION_GPUS_ENV]) if env.get(SESSION_GPUS_ENV) else allg[:min(N_SESSION_GPUS_DEFAULT, n - 1)]
    prb = _int_list(env[PROBE_GPUS_ENV]) if env.get(PROBE_GPUS_ENV) else [g for g in allg if g not in ses][-3:]
    bad = []
    if not ses or not prb:
        bad.append(f"empty GPU set (session {ses}, probe {prb})")
    if set(ses) & set(prb):
        bad.append(f"session {ses} and probe {prb} GPUs overlap")
    if not (set(ses) | set(prb)) <= set(allg):
        bad.append(f"session {ses} / probe {prb} GPUs are not all in RSE_GPUS {allg}")
    if bad:
        raise SystemExit("rse.rchain: GPU split refused: " + "; ".join(bad))
    return ses, prb


def tools_on(env: dict | None = None) -> str:
    env = os.environ if env is None else env
    v = env.get(TOOLS_ON_ENV) or "replicas"
    if v not in TOOLS_ON_MODES:
        raise SystemExit(f"rse.rchain: {TOOLS_ON_ENV}={v!r} must be one of {list(TOOLS_ON_MODES)}")
    return v


def session_vllm_gib(env: dict | None = None) -> int:
    env = os.environ if env is None else env
    return int(env.get(SESSION_VLLM_GIB_ENV) or SESSION_VLLM_GIB_DEFAULT[tools_on(env)])


def session_plan(card_gib: float | None = None, env: dict | None = None) -> dict:
    """The session-replica memory plan (UNMEASURED estimates; module constants) with its problems (empty = ok)."""
    env = os.environ if env is None else env
    where = tools_on(env)
    gib = session_vllm_gib(env)
    card = float(card_gib) if card_gib is not None else H800_GIB
    tools = TOOLS_PEAK_GIB_EST if where == "replicas" else 0.0
    peak = gib + tools
    bad = []
    if gib < MODEL_WEIGHTS_GIB + MIN_KV_GIB:
        bad.append(f"vLLM budget {gib} GiB < weights {MODEL_WEIGHTS_GIB} + {MIN_KV_GIB} GiB KV: no KV room")
    if peak > card - CARD_MARGIN_GIB:
        bad.append(f"estimated replica peak {peak:.1f} GiB (vLLM {gib} + tools {tools:.1f}) > card {card} - margin "
                   f"{CARD_MARGIN_GIB} GiB: lower {SESSION_VLLM_GIB_ENV} or set {TOOLS_ON_ENV}=train")
    if where == "train" and TOOLS_PEAK_GIB_EST > card - CARD_MARGIN_GIB:
        bad.append(f"the train GPU cannot hold the tool workspace (~{TOOLS_PEAK_GIB_EST} GiB)")
    return {"tools_on": where, "replica_vllm_gib": gib, "tools_peak_gib_est": tools,
            "replica_peak_gib_est": round(peak, 1), "card_gib": card, "card_from": "nvidia-smi" if card_gib else
            f"assumed H800 {H800_GIB}", "margin_gib": CARD_MARGIN_GIB, "unmeasured": True, "problems": bad,
            "env": {SESSION_VLLM_GIB_ENV: env.get(SESSION_VLLM_GIB_ENV), TOOLS_ON_ENV: env.get(TOOLS_ON_ENV)}}


def plan_text(p: dict) -> str:
    return (f"session plan (UNMEASURED): tools on {p['tools_on']}, replica vLLM {p['replica_vllm_gib']} GiB + tools "
            f"~{p['tools_peak_gib_est']:.0f} GiB = peak ~{p['replica_peak_gib_est']} GiB of {p['card_gib']} GiB "
            f"({p['card_from']}); " + ("OK" if not p["problems"] else "REFUSED: " + "; ".join(p["problems"])))
