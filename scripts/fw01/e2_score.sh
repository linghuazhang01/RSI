#!/usr/bin/env bash
# FW-01 E2 offline scoring (~275 GPU-h for all 6 groups) of every candidate the finished group runs wrote.
# Resumable: rerun after more groups finished (already scored candidates are skipped).
# One look (02 §8; impl-00 round 1): with fewer than 6 group runs this scores what is there and prints the cost
# extrapolation (fw01/score.py cost, reads no score); after groups 1-2 it writes e2_score/cost_decision.json, bound to
# the run identity, which e2_sessions.sh requires for groups 3-6 (audit-01 #10). The E2 analysis runs only once all 6
# groups are scored, after the calibration (audit-02 R2-2).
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
  if [ "$rc" != 0 ] && [ "$rc" != 3 ]; then
    echo "[fw01] cost extrapolation FAILED (exit $rc): see $OUT/logs/e2_cost_extrapolation.log; do not run more groups"
    exit "$rc"
  fi
  # the cost decision after groups 1-2, bound to the runs (written only when exactly groups 1-2 are scored)
  "$PY" -I fw01/analyze.py e2-cost-decision --score "$OUT/e2_score" ${MFLAG[@]+"${MFLAG[@]}"} \
    | tee "$OUT/logs/e2_cost_decision.log"
  if [ "$rc" = 3 ]; then
    echo "[fw01] STOP RULE: the extrapolated E2 cost exceeds 1.2 × plan; tell the author before running more groups" \
      "(advice in $OUT/e2_score/cost_extrapolation.json; groups 3-6 need FW01_COST_OVERRIDE=<digest in" \
      "$OUT/e2_score/cost_decision.json>)"
    exit 3
  fi
  echo "[fw01] ${#RUNS[@]} of 6 groups scored; cost within plan. Next: bash scripts/fw01/e2_sessions.sh <next groups>"
  exit 0
fi
# null pseudo-candidates from the E2 parent (per rep and item: 2 random blocks parent, the other 2 pseudo-candidates; 0 GPU)
"$PY" -I fw01/stage0.py null --records "$OUT/e2_score/gen/parent" --out "$OUT/e0/null_e2" | tee "$OUT/logs/e0_null_e2.log"
# decision rule v2 (audit-01; audit-02 R2-1..R2-3): calibrate the Z rule and the three-arm Holm family on this pool's
# design BEFORE the first analysis (CPU only; reads candidates.json and the parent's own accuracy, no candidate score).
# An existing calibration.json is reused only if it matches this pool, scorer, mode, spec and code
# (fw01/calibrate.py check); otherwise it is recomputed. After the first analysis (confirm_list.json exists) the
# calibration is frozen and is never recomputed here.
N_BOOT="${FW01_N_BOOT:-2000}"
CAL="$OUT/results/calibration.json"
if [ ! -f "$OUT/e2_score/confirm_list.json" ]; then
  CAL_REPS="${FW01_CAL_REPS:-1000}"
  [ "${FW01_MOCK:-0}" = 1 ] && CAL_REPS="${FW01_CAL_REPS:-3}"      # laptop mock: wiring only, not a calibration
  if ! "$PY" -I fw01/calibrate.py check --score "$OUT/e2_score" --cal "$CAL" --n-boot "$N_BOOT" \
      > "$OUT/logs/e2_calibrate_check.log" 2>&1; then
    echo "[fw01] calibration missing or not matching ($(tr '\n' ' ' < "$OUT/logs/e2_calibrate_check.log" | cut -c1-300)); computing it"
    mkdir -p "$OUT/results"
    "$PY" -I fw01/calibrate.py run --score "$OUT/e2_score" --out "$CAL" --workers "${FW01_CAL_WORKERS:-32}" \
      --reps "$CAL_REPS" --n-boot "$N_BOOT" | tee "$OUT/logs/e2_calibrate.log"
    # the first analysis must not freeze an accidental downgrade: the fresh file has to be usable
    "$PY" -I fw01/calibrate.py check --score "$OUT/e2_score" --cal "$CAL" --n-boot "$N_BOOT" \
      | tee "$OUT/logs/e2_calibrate_check.log" \
      || { echo "[fw01] the new calibration is not usable (see $OUT/logs/e2_calibrate_check.log); stop before the first analysis"; exit 6; }
  fi
fi
"$PY" -I fw01/analyze.py e2 --score "$OUT/e2_score" --out "$OUT/results" --n-boot "$N_BOOT" | tee "$OUT/logs/e2_analyze.log"
echo "[fw01] confirm list and calibration state frozen in $OUT/e2_score/confirm_list.json; if the list is not empty:" \
  "bash scripts/fw01/e2_confirm.sh"
