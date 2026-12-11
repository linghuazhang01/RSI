#!/usr/bin/env bash
# LiveCodeBench stage, evaluation (plan v3.1 step E): hard-freeze (CPU; the L_E hard set from the health selection
# samples, frozen; refused once eval has started), then eval at the 80k cap (81,920 tokens) on the hard set (~230 items x (T1 8 +
# R-T1 8 + C1 8 + R-C1 8 + zT 8 + zC 8 = 48) ~ 11,000 trajectories at the default counts; RSE_LCB_COUNTS overrides,
# recorded in the run lock before the first trajectory). A clean no-op (exit 0, no server) when neither candidate built.
# The estimated GPU-hours (health stage's measured rate, so already in H800 GPU-hours) are printed before any server;
# RSE_DRY_RUN=1 stops there. Requests per replica: the run lock's lcb_concurrency_eval if set by
# `rse/lcb/cli.py set-eval-concurrency` (the health probe's recommendation, before this step), else lcb_concurrency.
# RSE_LCB_ALL_LE=1 (off by default): also score the L_E items outside the hard set (descriptive all-L_E readout).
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
require_done build
ST="$("${LCB[@]}" eval-state "${LARGS[@]}" 2> "$OUT/logs/eval_state.log")" \
  || { echo "[lcb] eval-state failed: $OUT/logs/eval_state.log" >&2; exit 5; }
if [ "$ST" = no_usable_candidate ]; then
  step hard_freeze "${LCB[@]}" hard-freeze "${LARGS[@]}"
  step eval "${LCB[@]}" eval "${LARGS[@]}"
  echo "[lcb] neither T1 nor C1 was built: no evaluation; next: lcb_04_gate.sh"
  exit 0
fi
"${LCB[@]}" estimate --what eval "${LARGS[@]}"   # the hard set from the health records (frozen next, not in a dry run)
type lcb_gpu_preflight > /dev/null 2>&1 && lcb_gpu_preflight "the evaluation"
gpu_point "the evaluation"
step hard_freeze "${LCB[@]}" hard-freeze "${LARGS[@]}"
step eval timed eval "${LCB[@]}" eval "${LARGS[@]}"
if [ "${RSE_LCB_ALL_LE:-0}" = 1 ]; then      # optional, descriptive only, off by default
  "${LCB[@]}" estimate --what eval-rest "${LARGS[@]}"
  type lcb_gpu_preflight > /dev/null 2>&1 && lcb_gpu_preflight "the optional all-L_E evaluation"
  gpu_point "the optional all-L_E evaluation"
  step eval_rest timed eval_rest "${LCB[@]}" eval-rest "${LARGS[@]}"
fi
