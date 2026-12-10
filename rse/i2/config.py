"""iter-2 stage-1 constants (research-plan/iter-2/plan.md; every number here is fixed before any stage-1 GPU work).

Decoding, seed scheme (fw01.gen sample_seed(42, j, block_n=2)), block size, guard v3 rule and the edit caps (rank <= 64,
per-module ||dW||/||W|| <= 0.1) are the iter-1 values (rse.config) and are not redefined here.

Natural cap of the confirmation stage ("120k", plan §2.1, §3.3). The serving context of Qwen3.5-9B is max_model_len =
131,072 (fw01.profile.QWEN35_9B_MAX_MODEL_LEN). A request needs prompt + max_tokens <= max_model_len; the BF pass at a
cap c re-sends prompt + (c - 1,024) completion tokens + the injected '\\n</think>\\n\\n' and asks for at most 1,024
more, i.e. prompt + c + ~4 tokens. CAP_120K = 122,880 = 120 x 1,024 leaves 8,192 tokens for the prompt and the
injection (the 27B profile uses the same value as its verify cap: fw01.profile MODELS['qwen3.8-27b']['caps']['verify']).
The scoring stage checks prompt + cap + BF_SLACK <= max_model_len for every item before any server starts and refuses
otherwise (rse.i2.score.check_context). The 16k / 32k / 64k readouts of a 120k trajectory are prefixes of the SAME
trajectory: strict at cap c = finish 'stop' with n_tok <= c (fw01.ladder.finished), the original-scorer reading at the
caps in ORIG_CAPS is not generated (no iter-2 readout uses it; see BF_CAPS below).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from rse import config as C

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# ---- caps
CAP_64K = C.CAP_WIDE                        # 65,536: screening (H_dev) and the H_conf base screen
CAP_120K = 122880                           # confirmation natural cap (module doc)
MAX_MODEL_LEN = 131072
BF_SLACK = 16                               # injected '</think>' tokens + rounding, on top of prompt + cap
PREFIX_CAPS = (C.CAP_TIGHT, C.CAP_MID, C.CAP_WIDE)            # 16k / 32k / 64k readouts

# ---- readouts that are generated (impl-audit M2 / opus #21). No iter-2 readout reads the brute-force (BF)
# continuation or the original-scorer grade of a cut answer region (rse.i2.outcomes uses finish / n_tok / correct
# only), so every stage passes bf_caps = [] and orig_caps = [] (fw01.gen still grades the answer region at the cap
# itself; that costs one /detokenize per closed-but-cut sample, no GPU pass). The 16k / 32k / 64k readouts of a
# trajectory are strict prefixes (finish 'stop' and n_tok <= c) and need neither. Token ids are kept where a later
# audit can use them (screen, confirm: e.g. a token-identity check between reference samples); the H_conf selection
# screen keeps none (its only use is '>= 1 W').
BF_CAPS: list = []
ORIG_CAPS: list = []
KEEP_TOKENS = {"screen": True, "hconf": False, "confirm": True}

# ---- decoding seeds (impl-audit B2 / opus #12, #19, #20). fw01.gen: sample j of a job with seed s and block size n
# has the seed s + 1000 * (j // n) + j % n. Rules, checked by rse.i2.score.check_seed_plan before any server starts:
#   1. no comparison sample reuses an (item, sample seed) of the SELECTION samples of its hard set: H_dev was selected
#      on iter-0 zero_r0..r6 block 0 (seed 42), H_conf on its base screen's block 0 (seed 42); every comparison stage
#      therefore starts at block COMPARISON_FIRST_BLOCK = 1;
#   2. the zero adapters pooled into one reference never share a block (each has its own consecutive blocks);
#   3. common random numbers: a candidate uses the blocks of the FIRST zero adapter (z0 / c0) and its matched random
#      uses exactly the candidate's blocks. Sample j of candidate, matched random and z0 then has the same seed: the
#      paired differences (dC per item, cand - random) lose the seed-to-seed part of their variance, and the by-item
#      bootstrap (one resample of items for all arms) stays valid because pairing is within item.
BLOCK_N = 2
SELECTION_BLOCKS = {"H_dev": {"seed": C.SEED, "blocks": [0], "block_n": BLOCK_N,
                              "source": "iter-0 zero_r0..r6, j = 0, 1 (rse/i2/data/h_dev_v1.json)"},
                    "Hc_pool": {"seed": C.SEED, "blocks": [0], "block_n": BLOCK_N,
                                "source": "hconf/screen zsel block 0 (this run)"}}
COMPARISON_FIRST_BLOCK = 1

# ---- statistics (plan §2.5): by-item bootstrap, one-sided 95%
N_BOOT = 2000
ONE_SIDED = 0.95

# ---- screening (plan §3.2): H_dev (105 hard minus the reviewed exclusions = 69, data/h_dev_v1.json) x 4 samples per adapter at 64k, reference 4 zero adapters x 4 samples
SCREEN_SAMPLES = 4                          # = fw01.gen blocks [0, 1] (block_n 2)
SCREEN_ZERO_ADAPTERS = 4
SCREEN_ZERO_SAMPLES = 4
SCREEN_TRUNC_MAX_POINTS = 2.0               # loose rule: truncation point estimate may rise by at most 2 points
CANDIDATES = ("T1", "C1", "F1")             # the three scripted candidates; matched randoms R-T1, R-C1, R-F1
RANDOM_OF = {"T1": "R-T1", "C1": "R-C1", "F1": "R-F1"}

# ---- H_conf (plan §3.3): 1,200 never-used items, base x 2 samples at 64k, hard = >= 1 W, then exclusions by rule
HCONF_ROLE = "Hc_pool"
HCONF_N = 1200
HCONF_SEED = "iter2:Hc_pool"
HCONF_BASE_SAMPLES = 2                      # = blocks [0] of the base screen (the selection samples)

# ---- confirmation (plan §3.3): sample counts from the step-0 recommendation (defaults 16 / 8 / 8)
CONF_DEFAULT = {"ref_samples": 16, "finalist_samples": 8, "random_samples": 8, "ni_margin_points": 3.0}
CONF_ZERO_ADAPTERS = 2                      # reference = CONF_ZERO_ADAPTERS zero adapters x (ref_samples / that)
REJECT_UPPER_POINTS = 5.0                   # G1 'reject': one-sided 95% upper bound of dC < +5 points
RECOMMENDATION = DATA / "step0_recommendation.json"


def confirmation_counts() -> dict:
    """The confirmation sample counts and the truncation non-inferiority margin. The plan delegates the margin to the
    offline calibration (plan §2.4): ni_margin_points = the calibrated 3.0 (CONF_DEFAULT; the recommendation file's
    margin_only). The sample counts are the plan's 16 / 8 / 8 unless the step-0 recommendation
    (rse/i2/data/step0_recommendation.json) is marked approved by the user (it costs more GPU-hours).
    RSE_I2_CONF='{"ref_samples": .., ...}' overrides (recorded in the confirmation stage spec)."""
    out = dict(CONF_DEFAULT)
    src = "plan sample counts + calibrated margin"
    if RECOMMENDATION.exists():
        rec = json.loads(RECOMMENDATION.read_text())
        out.update({k: v for k, v in (rec.get("margin_only") or {}).items() if k in CONF_DEFAULT})
        if rec.get("approved") is True:
            out.update({k: rec["confirmation"][k] for k in CONF_DEFAULT if k in rec.get("confirmation", {})})
            src = str(RECOMMENDATION.relative_to(C.REPO)) + " (approved)"
    env = os.environ.get("RSE_I2_CONF")
    if env:
        out.update({k: v for k, v in json.loads(env).items() if k in CONF_DEFAULT})
        src += " + RSE_I2_CONF"
    for k in ("ref_samples", "finalist_samples", "random_samples"):
        if int(out[k]) % 2 or int(out[k]) <= 0:
            raise SystemExit(f"rse.i2: {k}={out[k]} must be a positive even number (fw01.gen blocks of n = 2)")
    if int(out["ref_samples"]) % (2 * CONF_ZERO_ADAPTERS):
        raise SystemExit(f"rse.i2: ref_samples={out['ref_samples']} must split evenly over {CONF_ZERO_ADAPTERS} zero "
                         "adapters in blocks of 2")
    out["source"] = src
    return out


# ---- T1 self-distillation (plan §3.2): fixed before any hard-set score was looked at
T1 = {"rank": 16, "alpha": 16, "lr": 1e-4, "epochs": 1, "batch_seqs": 8, "warmup_steps": 5, "weight_decay": 0.0,
      "grad_clip": 1.0, "seed": 42, "pick_seed": "iter2:T1:pick", "max_seq_tokens": None, "loss_chunk_tokens": 4096,
      "rel_cap": 0.098}
# max_seq_tokens None = no truncation: every chosen S sample (finish 'stop', < 65,536 completion tokens) is trained on
# whole; the loss is computed in chunks of loss_chunk_tokens over the final hidden states, so the logits of a 64k-token
# sequence are never materialised at once. rel_cap: each module is scaled down to ||dW||/||W|| <= 0.098 (below the 0.1
# cap with room for the bf16 export check of save_peft).

# ---- C1 within-item contrastive direction (plan §3.2)
C1 = {"layers": list(range(10, 22)), "leaf": "mlp.down_proj", "position": "answer_region_mean",
      "construction_seed": "iter2:C1:split", "n_construction": 28, "amplitude_grid": [0.25, 0.5, 1.0, 2.0, 4.0],
      "amplitude_rule": "largest a on the grid (each module projected to ||dW||/||W|| <= 0.098) whose mean "
                        "answer-region NLL on the check items (S items not used for construction, one correct sample "
                        "each) is at most 1% above the zero edit's", "rel_cap": 0.098, "check_items": 64,
      "check_samples": 1, "max_tokens_text": None,
      "amplitude_scale": "alpha_L = a * m_L, m_L = the mean over the construction samples (C and W) of the norm of the "
                         "sample's answer-region MEAN output vector of layers.L.mlp.down_proj (the norm of the "
                         "per-sample mean, not the mean per-token norm)"}
# position 'answer_region_mean': the mean over the tokens of the sample's answer region (the text after </think>,
# i.e. evallib raw_output; the appended eos is not part of it) when the full prompt + reasoning + answer is run through
# the model (teacher forcing); fixed here before any activation was computed. max_tokens_text None = no cut (audit
# 2026-12-10: the former 32,768 cut fell inside the reasoning of the long mixed-S samples, which finished 'stop' under
# the 64k cap, and emptied their answer region); the no-grad forward passes of <= ~66k tokens fit on one GPU.
# amplitude_scale states what rse.i2.build._c1_compute computes (the code is the reference; this text was aligned to it).

# ---- F1 (plan §3.2): iter-1's H_t03, frozen
F1 = {"iter1_name": "H_t03", "cid": "g00_t3_s00", "art_digest": "52c8dbdda88ea9c3",
      "program_sha256": "8e71f7b77575de446e29c74959657964ed9c5d24e329562dac104d0928f730a4",
      "lora_rel": "runs/rse_hist/gen_00/loras/g00_t3_s00.safetensors"}

# ---- serving
MAX_LORAS = 9                               # = rse.score.MAX_LORAS (the guard calibration launch, same compile
                                            # cache): 6 adapters + ONE served zero adapter (every zero-adapter job
                                            # of a stage sends its requests to it) + guard_tiny (+1 spare)
