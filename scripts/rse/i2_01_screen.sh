#!/usr/bin/env bash
# iter-2 stage 1, screening (plan §3.2): build T1 / C1 / F1 + matched randoms (T1 training ~1 h on GPU 0 while C1
# shards its activations / NLL over the other GPUs; ~1 h wall, charged as all GPUs), score H_dev (69 items, 64k) with
# 6 adapters x 4 samples + 4 zero adapters x 4 on 7 replicas (69 x 40 = 2,760 trajectories, ~19 GPU-h at the plan's
# 0.007 GPU-h per 64k hard-item trajectory), then the loose rule -> finalist.json (frozen) or the recorded terminal 'no finalist'.
source "$(dirname "$0")/i2_common.sh"
require_done prepare guard
gpu_point "the candidate builds"
step build timed build "${I2[@]}" build "${ARGS[@]}"     # T1 on GPU 0 + C1 on the others at once: charged all GPUs
step screen timed screen "${I2[@]}" screen "${ARGS[@]}"
step select "${I2[@]}" select "${ARGS[@]}"
