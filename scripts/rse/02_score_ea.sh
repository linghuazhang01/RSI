#!/usr/bin/env bash
# Stage 2 -- E_a scoring (plan §2.2): 8 candidates + 8 matched random directions (300 x 2), zero adapter on every
# replica (300 x 2 each), parent base x8; M_0's topic labels of E_a (once). ~14 + 7/2 + 13/2 GPU-h (plan §6 rows).
source "$(dirname "$0")/common.sh"
require_smoke
collect_once "$OUT/hist/score" E_a "$RUNS/rse_hist"
timed score_ea "${CLI[@]}" score --out "$OUT/hist/score" --gpus "$GPUS" --label-topics ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/score_ea.log"
