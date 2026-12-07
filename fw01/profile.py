"""FW-01 model profiles and output-cap ladder (lite design, 02_experiment_plan_lite.md §2; user 2026-12-06: support
several model sizes, 27B / 8B / 4B).

Every module that used to hard-code the 27B ladder (16k gate cap, 32k, 64k readout cap, ~120k B_max) and the 27B
server flags reads them from here. The profile is chosen once per process from the environment:

    FW01_MODEL   model name (qwen3.8-27b | qwen3-8b | qwen3-4b) or a path whose basename is one of them;
                 default qwen3.8-27b, i.e. exactly the iter-00 constants (nothing changes for the 27B design)
    FW01_BUDGET  optional JSON file {"tight": T, "mid": M, "wide": W, "verify": V} written by `fw01/lite.py
                 calibrate` (S0); it overrides the profile's default caps. Without it a small model uses the
                 profile's provisional caps (only valid for the S0 calibration run itself, which reads at many caps).

Names kept from iter-00 (so the pool / ladder / analysis code is shared unchanged):
    K16  = tight cap T   (the gate's cap: Paper B's 16k for 27B)
    K32  = mid cap       (an intermediate reading)
    K64  = wide cap W    (the readout cap verified not to bind: 64k for 27B)
    BMAX = verify cap V  (the residual-budget check: ~120k for 27B; 32k for the 40,960-token Qwen3 small models)
Rule names such as "orig16" / "strict64" therefore mean "tight" / "wide" under a small-model profile; every result
file written by the lite scripts records the actual cap values (describe()).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# num_layers: decoder layers; ctx: max_position_embeddings (no YaRN); hybrid: Gated-DeltaNet + full attention (27B)
MODELS = {
    "qwen3.8-27b": {"num_layers": 64, "ctx": 131072 + 8192, "hybrid": True, "weights_gb": 52,
                    "caps": {"tight": 16384, "mid": 32768, "wide": 65536, "verify": 122880},
                    "max_model_len": 131072},
    "qwen3-8b": {"num_layers": 36, "ctx": 40960, "hybrid": False, "weights_gb": 16,
                 "caps": {"tight": 4096, "mid": 8192, "wide": 16384, "verify": 32768},
                 "max_model_len": 40960},
    "qwen3-4b": {"num_layers": 36, "ctx": 40960, "hybrid": False, "weights_gb": 8,
                 "caps": {"tight": 4096, "mid": 8192, "wide": 16384, "verify": 32768},
                 "max_model_len": 40960},
    # iter-0 of research-plan (rse/; user 2026-12-07: Qwen3.5-9B, there is no official Qwen3.8-9B). From the Hub
    # config.json at c202236: 32 layers, max_position_embeddings 262144, linear + full attention (interval 4).
    # Readouts at 16k and 64k from one 64k trajectory.
    "qwen3.5-9b": {"num_layers": 32, "ctx": 262144, "hybrid": True, "weights_gb": 18,
                   "caps": {"tight": 16384, "mid": 32768, "wide": 65536, "verify": 65536},
                   "max_model_len": None},
}
# Serving context of Qwen3.5-9B: 131,072 (user 2026-12-07), the same as the 27B replicas, so the editor's 30-round
# session compacts its history no earlier than on 27B; it holds a 65,536-token answer plus the prompt and is under
# the model's 262,144. rse/smoke.py check "context" re-checks it against the downloaded checkpoint.
QWEN35_9B_MAX_MODEL_LEN = 131072
MODELS["qwen3.5-9b"]["max_model_len"] = QWEN35_9B_MAX_MODEL_LEN
DEFAULT_MODEL = "qwen3.8-27b"
# candidate caps the S0 calibration chooses from (02-lite §2), small models only
TIGHT_CHOICES = (2048, 4096, 6144, 8192)
WIDE_CHOICES = (16384, 24576, 32768)
PROMPT_ROOM = 2048        # max-model-len must hold the prompt + the verify cap


def model_key(name: str | None = None) -> str:
    """Profile key of a model name or path (basename, lower case); unknown names raise."""
    n = (name if name is not None else os.environ.get("FW01_MODEL") or DEFAULT_MODEL)
    k = Path(str(n).rstrip("/")).name.lower()
    if k in MODELS:
        return k
    for key in MODELS:                       # e.g. a merged checkpoint dir "qwen3-8b_m_end" or "Qwen3-8B"
        if k.startswith(key):
            return key
    raise SystemExit(f"fw01.profile: unknown model {n!r}; known {sorted(MODELS)} (set FW01_MODEL)")


def model() -> dict:
    return dict(MODELS[model_key()], key=model_key())


def caps() -> dict:
    """The cap ladder in force: the profile's default, overridden by FW01_BUDGET (S0's calibration file)."""
    c = dict(MODELS[model_key()]["caps"])
    p = os.environ.get("FW01_BUDGET")
    if p:
        b = json.loads(Path(p).read_text())
        if b.get("model") and model_key(b["model"]) != model_key():
            raise SystemExit(f"fw01.profile: FW01_BUDGET {p} was calibrated for {b['model']}, "
                             f"FW01_MODEL is {model_key()}")
        c.update({k: int(b[k]) for k in ("tight", "mid", "wide", "verify") if b.get(k) is not None})
    if not (c["tight"] < c["mid"] <= c["wide"] <= c["verify"]):
        raise SystemExit(f"fw01.profile: caps must satisfy tight < mid <= wide <= verify, got {c}")
    lim = MODELS[model_key()]["max_model_len"] - PROMPT_ROOM
    if c["verify"] > lim:
        raise SystemExit(f"fw01.profile: verify cap {c['verify']} exceeds {model_key()}'s context "
                         f"({MODELS[model_key()]['max_model_len']} - {PROMPT_ROOM} prompt room)")
    return c


def server_args(gib: int = 220, util: float = 0.81, seqs: int = 128) -> list[str]:
    """vLLM flags of the scoring replicas (iter-00: lora_code/configs/base.yaml hardware.b300 main_args)."""
    return ["--rsi-gpu-memory-gib", str(gib), "--gpu-memory-utilization", str(util),
            "--max-model-len", str(MODELS[model_key()]["max_model_len"]), "--max-num-seqs", str(seqs)]


def session_sets() -> list[str]:
    """--set overrides a Paper B session launch needs for this model and cap ladder (empty for 27B: iter-00 as is).
    Small models: the context of the replicas and the editor (40,960, no YaRN), the screen / gate decoding at the
    tight cap (the editor reads its own answers at the gate's cap, as in Paper B at 16k), and turns that fit."""
    k = model_key()
    if k == DEFAULT_MODEL and not os.environ.get("FW01_BUDGET"):
        return []
    m, c = MODELS[k], caps()
    mml = m["max_model_len"]
    args = json.dumps(["--rsi-gpu-memory-gib", "220", "--gpu-memory-utilization", "0.81", "--max-model-len",
                       str(mml), "--max-num-seqs", "128", "--max-logprobs", "20"])
    # merged keys, not hardware_profiles.*: rsicore.config merges the hardware profile first, then --set wins
    out = [f"server.main_args={args}",
           f"editor.context_tokens={mml}",
           f"decoding.screen.max_tokens={c['tight']}", f"decoding.gate.max_tokens={c['tight']}"]
    # editor.turn_max_tokens stays 16384 (the RP interface check, lora_code/fw01_hooks.py rp_config_checks):
    # editor.context_tokens clamps each turn to what fits next to the (compacted) history
    return out


def layer_map(layer_27b: int) -> int:
    """The 27B script grid's layer (0..63) at the same relative depth of this model."""
    n = MODELS[model_key()]["num_layers"]
    if n is None:
        raise SystemExit(f"fw01.profile: num_layers of {model_key()} is not confirmed yet (read it from config.json "
                         "in the smoke step and set it in MODELS)")
    return int(round(int(layer_27b) * (n - 1) / 63))


def describe() -> dict:
    return {"model": model_key(), "caps": caps(), "budget_file": os.environ.get("FW01_BUDGET"),
            "max_model_len": MODELS[model_key()]["max_model_len"]}


_C = caps()
K16, K32, K64, BMAX = _C["tight"], _C["mid"], _C["wide"], _C["verify"]
SERVER_ARGS = server_args()


if __name__ == "__main__":      # scripts/fw01/lite_common.sh: one --set override per line
    import sys
    if sys.argv[1:] == ["--session-sets"]:
        print("\n".join(session_sets()))
    elif sys.argv[1:] == ["--key"]:
        print(model_key())
    else:
        print(json.dumps(describe()))
