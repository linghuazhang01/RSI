#!/usr/bin/env bash
# b32 step 4, one domain (CPU): the 0-GPU calibration of the gate (calibration/calibration.{json,md}: smallest
# detectable dC_H at 80% power for |H| in 80 / 120 / 160 / 200, false pass under null and random-equivalent edits, guard
# false-fail / catch rates at 2 / 4 / 8 guard samples; from this run's health stage; RSE_B32_CALIBRATE=0 skips it,
# RSE_B32_CALIBRATE_REPS sets the replicates, default 2000), then the gate per candidate at one-sided 97.5%
# (Bonferroni over T1, C1) with the solved-item guard at 95%: analysis/gate.json + analysis/report.md.
source "$(dirname "$0")/b32_common.sh"
require_done eval
if [ "${RSE_B32_CALIBRATE:-1}" != 0 ]; then
  step calibrate "${B32[@]}" calibrate "${BARGS[@]}" --reps "${RSE_B32_CALIBRATE_REPS:-2000}"
fi
step gate "${B32[@]}" gate "${BARGS[@]}" --n-boot "$N_BOOT"
PASSED="$("${B32[@]}" gate-state "${BARGS[@]}" 2> "$OUT/logs/gate_state.log")" \
  || { cat "$OUT/logs/gate_state.log" >&2; exit 1; }
echo "[b32] passed: ${PASSED:-none}"
head -n 30 "$OUT/analysis/report.md"
echo "[b32] report: $OUT/analysis/report.md$([ -n "$PASSED" ] && echo "; optional 64k follow-up: b32_05_followup.sh")"
