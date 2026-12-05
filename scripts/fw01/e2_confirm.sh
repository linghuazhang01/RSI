#!/usr/bin/env bash
# FW-01 E2 confirmation (<= ~14 GPU-h): the E_0 candidates of the FROZEN confirm list (e2_score/confirm_list.json,
# written by the first complete E2 analysis; at most 3), B_max × 4 on the pre-drawn 500-item P_dev subset with BF-64k,
# parent re-generated in the same launch; then the analysis again (the Holm family = the frozen list).
#   bash scripts/fw01/e2_confirm.sh
source "$(dirname "$0")/common.sh"
roles
timed e2_confirm "$PY" -I fw01/score.py confirm --out "$OUT/e2_score" --gpus "$GPUS" --model "$MODEL" \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e2_confirm.log"
"$PY" -I fw01/analyze.py e2 --score "$OUT/e2_score" --out "$OUT/results" --n-boot "${FW01_N_BOOT:-2000}" | tee "$OUT/logs/e2_analyze_confirm.log"
