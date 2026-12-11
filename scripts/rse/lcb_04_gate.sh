#!/usr/bin/env bash
# LiveCodeBench stage, gate (CPU): G1 per candidate at one-sided 97.5% (Bonferroni over T1, C1), run verdict,
# analysis/gate.json + analysis/report.md.
set -euo pipefail
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [ "${RSE_MOCK:-0}" != 1 ]; then
  for v in $(compgen -e | grep -E '^(RSE_LCB_MOCK_|RSE_LCB_FAKE_DEPS)' || true); do
    echo "[lcb] $v is set but RSE_MOCK is not 1: laptop-only switch (unset it)" >&2; exit 3
  done
fi
if [ -f "$_here/lcb_common.sh" ]; then
  # lcb_common.sh sources i2_common.sh: OUT, PY, MFLAG, GPUS, N_BOOT, step / timed / gpu_point / require_done,
  # the per-run-dir lock ($OUT/.i2_lock) and cd to the repo root
  source "$_here/lcb_common.sh"
else
  _m="${RSE_MODEL:-qwen3.5-9b}"
  export RSE_GPUS="${RSE_GPUS:-0,1,2,3,4,5,6,7}"   # as lcb_common.sh (8 x H800); i2_common.sh's own default is 7
  export RSE_I2_OUT="${RSE_LCB_OUT:-$(cd "$_here/../.." && pwd -P)/experiment_records/rse_lcb/${_m//./}}"
  source "$_here/i2_common.sh"
fi
cd "$_here/../.."
LCB=("$PY" -I rse/lcb/stage.py)
LARGS=(--run-dir "$OUT" --gpus "$GPUS" --n-boot "$N_BOOT" ${MFLAG[@]+"${MFLAG[@]}"})
health_ok() {   # the health stage (data engineer's lcb_01_health.sh) is complete and the run lock verifies
  "${LCB[@]}" health-state "${LARGS[@]}" > "$OUT/logs/health_state.log" 2>&1 \
    || { echo "[lcb] the health stage is not complete / the run lock does not verify: $OUT/logs/health_state.log" >&2; exit 4; }
}
health_ok
require_done hard_freeze eval
step gate "${LCB[@]}" gate "${LARGS[@]}"
echo "[lcb] report: $OUT/analysis/report.md"
