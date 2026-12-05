#!/usr/bin/env bash
# FW-01 E0 analyses, 0 GPU (02 E0 items 1-3). Run before anything else.
#   PILOT_RUN=experiment_records/B_math_s42_single_simple_r30_nosig  (read-only; default if it exists)
#   PILOT_TEST_M0=DIR PILOT_TEST_MEND=DIR   dirs holding the pilot's test-500 records of M_0 / M_end (optional)
source "$(dirname "$0")/common.sh"
roles
"$PY" -I fw01/stage0.py simulate --out "$OUT/e0" | tee "$OUT/logs/e0_simulate.log"
PILOT_RUN="${PILOT_RUN:-$RUNS_DIR/B_math_s42_single_simple_r30_nosig}"
if [ -d "$PILOT_RUN" ]; then
  T=()
  [ -n "${PILOT_TEST_M0:-}" ] && T+=(--test "m0=$PILOT_TEST_M0")
  [ -n "${PILOT_TEST_MEND:-}" ] && T+=(--test "m_end=$PILOT_TEST_MEND")
  "$PY" -I fw01/stage0.py pilot --run-dir "$PILOT_RUN" --out "$OUT/e0" ${T[@]+"${T[@]}"} | tee "$OUT/logs/e0_pilot.log"
else
  echo "[fw01] no pilot run dir at $PILOT_RUN: reconciliation not done (P_dev marked 历史暴露未核实)" | tee "$OUT/logs/e0_pilot.log"
fi
echo "[fw01] E0 analyses -> $OUT/e0/{simulate,pilot_reconcile}.json"
