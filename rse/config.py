"""iter-0 constants (research-plan/iter-0/plan.md v3, idea.md, discussion/decisions.md U1-U7).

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

# ---- readouts (idea §2.1)
CAP_TIGHT = 16384
CAP_WIDE = 65536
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

# ---- scoring layout
N_REPLICAS = 7                              # 7 x B300, one vLLM replica per GPU (TP 1)

# ---- statistics (plan §1.5, §4)
N_BOOT = 2000
LEVEL = 0.95
MIN_EFFECT_POINTS = 1.0                     # smallest meaningful effect (plan §4)
AA_EQUIV_POINTS = 0.5                       # A/A equivalence bound (decisions 2c)

# ---- construction note (idea §2.2, U4) and experience notes (idea §2.7)
NOTE_FIELDS = ("诊断", "假设", "构造", "自检", "预期")
NOTE_TOKENS_TARGET = 150
NOTE_TOKENS_MIN = 50
NOTE_TOKENS_MAX = 300
EXP_NOTES_MAX_TOKENS = 1500
EXP_NOTES_RETRIES = 3                       # re-prompts after the first attempt, then fail
INSUFFICIENT = "证据不足"

# ---- compute (plan §6)
GPU_H_PER_TRAJ_EST = 0.0015
THROUGHPUT_TOLERANCE = 0.30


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
    return {"model": MODEL, "caps": {"tight": CAP_TIGHT, "wide": CAP_WIDE}, "max_model_len": max_model_len(),
            "decoding": DECODING, "samples": SAMPLES, "parent_samples": PARENT_SAMPLES, "seed": SEED,
            "rank_cap": RANK_CAP, "tau": TAU, "n_replicas": N_REPLICAS}
