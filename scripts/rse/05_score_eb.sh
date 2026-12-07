#!/usr/bin/env bash
# Stage 5 -- E_b scoring (plan §2.3): 12 raw-native + 12 attr + 12 random-attr (300 x 2), zero adapter on every replica,
# parent base x8, all submitted together (interleaved on every GPU). ~32 + 7/2 + 13/2 GPU-h (plan §6 rows).
source "$(dirname "$0")/common.sh"
require_smoke
collect_once "$OUT/main/score" E_b "$RUNS/rse_main"
timed score_eb "${CLI[@]}" score --out "$OUT/main/score" --gpus "$GPUS" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/score_eb.log"
