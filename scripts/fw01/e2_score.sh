#!/usr/bin/env bash
# FW-01 E2 offline scoring (~275 GPU-h for all 6 groups) of every candidate the finished group runs wrote.
# Resumable: rerun after more groups finished (already scored candidates are skipped).
# One look (02 §8; impl-00 round 1): with fewer than 6 group runs this scores what is there and prints the cost
# extrapolation (fw01/score.py cost, reads no score); the E2 analysis runs only once all 6 groups are scored.
source "$(dirname "$0")/common.sh"
roles
RUNS=()
for k in 1 2 3 4 5 6; do
  d="$RUNS_DIR/B_math_s42_fw01_e2_g$k"
  [ -d "$d" ] && RUNS+=("$d")
done
[ ${#RUNS[@]} -gt 0 ] || { echo "no E2 group runs under $RUNS_DIR"; exit 1; }
"$PY" -I fw01/score.py collect --runs "${RUNS[@]}" --out "$OUT/e2_score" | tee "$OUT/logs/e2_collect.log"
timed e2_score "$PY" -I fw01/score.py run --out "$OUT/e2_score" --gpus "$GPUS" --model "$MODEL" \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee -a "$OUT/logs/e2_score.log"
if [ ${#RUNS[@]} -lt 6 ]; then
  rc=0
  "$PY" -I fw01/score.py cost --out "$OUT/e2_score" --gpu-hours "$OUT/gpu_hours.tsv" ${MFLAG[@]+"${MFLAG[@]}"} \
    | tee "$OUT/logs/e2_cost_extrapolation.log" || rc=$?
  if [ "$rc" = 3 ]; then
    echo "[fw01] STOP RULE: the extrapolated E2 cost exceeds 1.2 × plan; tell the author before running more groups" \
      "(advice in $OUT/e2_score/cost_extrapolation.json)"
    exit 3
  elif [ "$rc" != 0 ]; then
    echo "[fw01] cost extrapolation FAILED (exit $rc): see $OUT/logs/e2_cost_extrapolation.log; do not run more groups"
    exit "$rc"
  fi
  echo "[fw01] ${#RUNS[@]} of 6 groups scored; cost within plan. Next: bash scripts/fw01/e2_sessions.sh <remaining groups>"
  exit 0
fi
# null pseudo-candidates from the E2 parent (per rep and item: 2 random blocks parent, the other 2 pseudo-candidates; 0 GPU)
"$PY" -I fw01/stage0.py null --records "$OUT/e2_score/gen/parent" --out "$OUT/e0/null_e2" | tee "$OUT/logs/e0_null_e2.log"
# decision rule v2 (audit-01, 2026-12-05): calibrate the Z rule and the three-arm Holm family on this pool's design
# BEFORE the first analysis (CPU only; reads candidates.json and the parent's own accuracy, no candidate score).
# Without a matching calibration analyze e2 does not allow Z and reports the three-arm differences as exploratory.
CAL_REPS="${FW01_CAL_REPS:-400}"
[ "${FW01_MOCK:-0}" = 1 ] && CAL_REPS="${FW01_CAL_REPS:-3}"      # laptop mock: wiring only, not a calibration
if [ ! -f "$OUT/results/calibration.json" ]; then
  mkdir -p "$OUT/results"
  "$PY" -I fw01/calibrate.py --score "$OUT/e2_score" --out "$OUT/results/calibration.json" \
    --workers "${FW01_CAL_WORKERS:-32}" --reps "$CAL_REPS" --n-boot "${FW01_N_BOOT:-2000}" \
    | tee "$OUT/logs/e2_calibrate.log"
fi
"$PY" -I fw01/analyze.py e2 --score "$OUT/e2_score" --out "$OUT/results" --n-boot "${FW01_N_BOOT:-2000}" | tee "$OUT/logs/e2_analyze.log"
echo "[fw01] confirm list frozen in $OUT/e2_score/confirm_list.json; if it is not empty: bash scripts/fw01/e2_confirm.sh"
