"""iter-1 constants (research-plan/iter-1/plan.md; iter-0 values kept where the plan keeps them: research-plan/iter-0/plan.md
v3, idea.md, discussion/decisions.md U1-U7). iter-1 changes are marked "iter-1".

Model: RSE_MODEL (default qwen3.5-9b, plan §1.1 / U1); qwen3.8-27b stays selectable (RSE_MODEL=qwen3.8-27b or
--model on the scripts). The value is passed to fw01.profile through FW01_MODEL, which must be set before fw01.profile
is imported (this module does it on import).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_MODEL = "qwen3.5-9b"
MODEL = os.environ.get("RSE_MODEL") or os.environ.get("FW01_MODEL") or DEFAULT_MODEL
os.environ["FW01_MODEL"] = MODEL            # fw01.profile reads it at import
os.environ.pop("FW01_BUDGET", None)        # the FW-01 lite calibration file never applies to iter-0's fixed caps

DATA = REPO / "rse" / "data"
MANIFEST = DATA / "sets_v1.json"
ROLES_DIR = DATA / "roles"
SEALED_FILE = DATA / "sealed" / "sealed_test_ids.json"

# ---- problem sets (plan §1.2): role -> (size, samples per problem)
SET_SEED = "iter0"                          # role seed = f"iter0:{role}"
SET_SIZES = {"sealed": 1000, "E_a": 300, "E_b": 300, "S": 500, "P": 50}
DRAW_ORDER = ("sealed", "E_a", "E_b", "S", "P")
SAMPLES = {"S": 4, "E_a": 2, "E_b": 2, "P": 2}
PARENT_SAMPLES = 8                          # parent base A/A reference (plan §2.3)
EDITOR_VISIBLE = ("S",)                     # the only set the editor may see / train on
FORBIDDEN_ROLES = ("E_a", "E_b", "P", "sealed")

# ---- readouts (idea §2.1; iter-1 plan §2: 16k / 32k / 64k prefixes of one trajectory)
CAP_TIGHT = 16384
CAP_MID = 32768
CAP_WIDE = 65536
PREFIX_CAPS = (CAP_TIGHT, CAP_MID, CAP_WIDE)
S_ANSWER_CAP = CAP_WIDE                     # iter-1 C4: the editor's S diagnostics at 64k (iter-0: 16k)
DECODING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "thinking": True}
SEED = 42                                   # decoding seed of every scored model (candidates block 0 = parent block 0)

# ---- candidates (idea §2.4)
RANK_CAP = 64
TAU = 0.1                                   # ||dW||_F / ||W||_F per module

# ---- sessions (plan §2.2 / §2.3)
HISTORY_SESSIONS = 8
MAIN_SESSIONS_PER_ARM = 12
SMOKE_SESSIONS_PER_ARM = 2
MAIN_ARMS = ("raw-native", "attr")
EDITOR_SEED_OFFSET = {"smoke_history": 300000, "smoke_main": 400000, "history": 100000, "main": 200000}

# ---- candidate names (iter-1: fixed in the launch's allocation manifest, gen_00/rse_allocation.json)
PREFIX = {("history", "none"): "H", ("smoke_history", "none"): "sH", ("main", "raw-native"): "RN",
          ("main", "attr"): "AT", ("smoke_main", "raw-native"): "sRN", ("smoke_main", "attr"): "sAT"}
RANDOM_PREFIX = {"H": "HR", "sH": "sHR", "AT": "RA", "sAT": "sRA"}
RANDOM_ARM = {"H": "random-history", "sH": "random-history", "AT": "random-attr", "sAT": "random-attr"}
# what a session launch must be bound to (rse.binding.<key>, passed by scripts/rse; recorded in the allocation)
BINDING_KEYS = {"smoke_history": ("run_lock",), "history": ("run_lock", "guard_calibration"),
                "smoke_main": ("run_lock", "guard_calibration", "reference", "experience"),
                "main": ("run_lock", "guard_calibration", "reference", "experience")}
# rchain (recursive self-write chain on a fixed 32k budget, rse/rchain): additive entries only; a chain launch is
# dispatched to rse.rchain.hooks by lora_code/rse_bridge.py (rse.stage == 'rchain'), every iter-1 stage is unchanged
PREFIX.update({("rchain", "attr"): "CA", ("rchain", "raw-native"): "CR"})
RANDOM_PREFIX.update({"CA": "CAR", "CR": "CRR"})
RANDOM_ARM.update({"CA": "random-attr", "CR": "random-raw"})
EDITOR_SEED_OFFSET["rchain"] = 600000
BINDING_KEYS["rchain"] = ("run_lock", "guard_calibration")


def cand_name(stage: str, arm: str, th: int) -> str:
    return f"{PREFIX[(stage, arm)]}_t{int(th):02d}"


def random_name(editor_name: str) -> str | None:
    pre, th = editor_name.split("_t", 1)
    return f"{RANDOM_PREFIX[pre]}_t{th}" if pre in RANDOM_PREFIX else None


# ---- scoring layout
N_REPLICAS = 7                              # 7 x B300, one vLLM replica per GPU (TP 1)

# ---- statistics (plan §1.5, §4)
N_BOOT = 2000
LEVEL = 0.95
MIN_EFFECT_POINTS = 1.0                     # smallest meaningful effect (plan §4 / iter-1 §6)
AA_EQUIV_POINTS = 0.5                       # iter-0 A/A equivalence bound (decisions 2c); iter-1 uses AA_MAX_ABS_POINTS
AA_MAX_ABS_POINTS = 1.5                     # iter-1 C6: A/A passes iff the interval contains 0 and |point| < 1.5
VALID_MIN = 8                               # iter-1 §6 gate 0: valid candidates >= 8 of 12 per arm
MAIN_ALLOCATED = 12                         # iter-1 §6: exactly 12 allocated per arm in the main comparison
TOKENIZER_ENV = "RSE_TOKENIZER"            # checkpoint dir whose tokenizer counts note / notes tokens (real runs)
TOKENIZER_SHA_ENV = "RSE_TOKENIZER_SHA"    # its fingerprint = the run checkpoint's (run lock core; another one refused)
REFERENCE_SOURCE_REPLICAS = 7               # iter-1 §2: the iter-0 zero adapters zero_r0..r6 (2 samples each)
DRIFT_ZERO = "zero_drift"                   # iter-1 §2: one fresh zero adapter per scoring stage

# ---- construction note (idea §2.2, U4) and experience notes (idea §2.7)
NOTE_FIELDS = ("诊断", "假设", "构造", "自检", "预期")
NOTE_TOKENS_TARGET = 150
NOTE_TOKENS_MIN = 50
NOTE_TOKENS_MAX = 1000                      # iter-1 C8 (iter-0: 300)
NOTE_CARD_TOKENS = 400                      # iter-1 §3.3: a card shows at most 400 tokens of the note + a pointer
EXP_NOTES_MAX_TOKENS = 1500
EXP_NOTES_RETRIES = 3                       # re-prompts after the first attempt, then fail
INSUFFICIENT = "证据不足"

# ---- compute (iter-1 plan §7: measured in iter-0, 2.2x the iter-0 estimate of 0.0015)
GPU_H_PER_TRAJ_EST = 0.00335
THROUGHPUT_TOLERANCE = 0.30
THROUGHPUT_CONFIRM_ENV = "RSE_CONFIRM_THROUGHPUT"   # iter-1 §4.1: a fresh per-run confirmation names the measured value

# ---- serving (iter-0 server patch, made the default for every rse stage): the GDN prefill kernel backend
GDN_BACKEND_ENV = "RSI_GDN_PREFILL_BACKEND"
GDN_BACKEND_DEFAULT = "triton"


def gdn_backend() -> str:
    """The backend every rse server uses (rsicore.servers passes it as --gdn-prefill-backend); default triton."""
    v = os.environ.get(GDN_BACKEND_ENV)
    if not v:
        os.environ[GDN_BACKEND_ENV] = v = GDN_BACKEND_DEFAULT
    return v


def profile():
    """fw01.profile for MODEL (imported lazily so FW01_MODEL is set first)."""
    from fw01 import profile as P
    return P


def caps() -> tuple[int, int]:
    """(tight, wide) of the profile; iter-0 needs exactly 16k / 64k for both 9B and 27B."""
    c = profile().caps()
    if (c["tight"], c["wide"]) != (CAP_TIGHT, CAP_WIDE):
        raise SystemExit(f"rse: model {MODEL} has caps tight={c['tight']} wide={c['wide']}; iter-0 needs "
                         f"{CAP_TIGHT} / {CAP_WIDE} (plan §1.3)")
    return CAP_TIGHT, CAP_WIDE


def max_model_len() -> int:
    return int(profile().MODELS[profile().model_key()]["max_model_len"])


def describe() -> dict:
    return {"iteration": "iter-1", "model": MODEL, "caps": {"tight": CAP_TIGHT, "mid": CAP_MID, "wide": CAP_WIDE},
            "s_answer_cap": S_ANSWER_CAP, "max_model_len": max_model_len(),
            "decoding": DECODING, "samples": SAMPLES, "parent_samples": PARENT_SAMPLES, "seed": SEED,
            "rank_cap": RANK_CAP, "tau": TAU, "n_replicas": N_REPLICAS, "gdn_prefill_backend": gdn_backend()}
