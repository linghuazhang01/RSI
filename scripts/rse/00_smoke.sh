#!/usr/bin/env bash
# Stage 0 -- smoke (plan §2.1; ~1 GPU-h + the S answers ~3 GPU-h, plan §6). On P (50 x 2), 2 sessions per editor arm:
#   2 no-experience sessions (they also answer S once: M_0's diagnostic material for every later launch)
#   -> P scoring (+ matched random, zero adapter per replica, parent x8, M_0 topic labels of P) -> cards, ledger,
#   M_0's notes on P -> 2 raw-native + 2 attr sessions (interleaved) -> P scoring -> the five checks.
# Stops (exit 1) on any failed check; a throughput more than 30% above 0.0015 GPU-h / trajectory asks the user.
source "$(dirname "$0")/common.sh"
SM="$OUT/smoke"
mkdir -p "$SM"
timed smoke_sessions_history sessions rse_smoke_hist smoke_history 2 2>&1 | tee "$OUT/logs/smoke_sessions_history.log"
collect_once "$SM/score_hist" P "$RUNS/rse_smoke_hist"
timed smoke_score_hist "${CLI[@]}" score --out "$SM/score_hist" --gpus "$GPUS" --label-topics ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/smoke_score_hist.log"
[ -f "$SM/cards/experience/attr.txt" ] || timed smoke_cards "${CLI[@]}" cards --score "$SM/score_hist" --out "$SM/cards" --n-boot "$N_BOOT" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/smoke_cards.log"
experience_sets "$SM/cards/experience"
timed smoke_sessions_main sessions rse_smoke_main smoke_main 4 "${EXP_SETS[@]}" --set "rse.adopt_baseline_from=$RUNS/rse_smoke_hist" 2>&1 | tee "$OUT/logs/smoke_sessions_main.log"
collect_once "$SM/score_main" P "$RUNS/rse_smoke_main"
timed smoke_score_main "${CLI[@]}" score --out "$SM/score_main" --gpus "$GPUS" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/smoke_score_main.log"
"${CLI[@]}" smoke --runs "$RUNS/rse_smoke_hist" "$RUNS/rse_smoke_main" --scores "$SM/score_hist" "$SM/score_main" \
  --history-out "$SM/cards/experience" --out "$SM/report" --model-path "$RSE_MODEL" ${MFLAG[@]+"${MFLAG[@]}"} || {
  echo "[rse] smoke FAILED: $SM/report/smoke_report.md"; exit 1; }
echo "[rse] smoke passed: $SM/report/smoke_report.md"
