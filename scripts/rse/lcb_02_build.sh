#!/usr/bin/env bash
# LiveCodeBench stage, construction (plan v3.1 step C; rse/lcb/stage.py, rse/lcb/build.py): after the health stage.
#   1. hard-check (CPU): L_E hard count from the health records (no freeze); stops below 80 unless
#      RSE_LCB_ACCEPT_SHORT_HARD=1 (plan v3.1: S / E may be re-split once BEFORE any construction).
#   2. calibrate (CPU, rse.lcb.calibrate, another owner; skipped if absent, never blocking): read
#      calibration/ before lcb_03 and set RSE_LCB_COUNTS if 8 / 8 / 16 is not enough.
#   3. RSE_LCB_S_EXTRA=1: s-extra = 4 more zero-adapter samples per L_S item at 80k (300 x 4 = 1,200 traj; ~0.5 x
#      the health stage's measured GPU-h, the estimate line printed first is the number to use; 6-8 GPU-h was the
#      7 x B300 plan figure, not measured on H800).
#   4. build T1 / C1 + matched randoms on L_S only. T1 trains on the first GPU of $RSE_GPUS -- the first TWO on cards
#      under 120 GiB (8 x H800: GPUs 0-1), the model split evenly layer by layer; RSE_LCB_T1_GPUS=N overrides --
#      while C1 shards over the remaining GPUs (8 x H800: 6). Charged all GPUs. Wall time not measured: ~1 h was the
#      B300 guess; on H800 expect roughly 2 h (~16 GPU-h on 8 cards). T1 starts with a preflight forward + backward
#      pass on its longest text: out of GPU memory there stops the build within minutes (then RSE_LCB_T1_GPUS=3 or
#      4, rerun); a non-finite loss there with a split model -> RSE_LCB_T1_GPUS=1. Exit 7 = fewer than 20 mixed L_S
#      items: rerun with RSE_LCB_S_EXTRA=1. RSE_LCB_BUILD_SERIAL=1: T1 then C1 (fallback if the concurrent build
#      misbehaves; T1 keeps its RSE_LCB_T1_GPUS split, C1 then uses every GPU).
# s-extra and build refuse (in code) unless <run>/health/gate.json says the health gate passed (W >= 15%, T <= 5%,
# >= 80 L_E hard items), or the user explicitly decides to go on: RSE_LCB_ACCEPT_HEALTH_GATE=1 (recorded in the run
# lock); they also refuse when the item files are not of the current split (after the one-time rebalance: rerun
# lcb_00_prepare.sh).
# Resumable: every step is skipped when its record verifies (build keeps finished candidates).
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
# the health gate first (exit 5 with its reasons; build enforces it too). Mock runs without a gate.json (mock-setup)
# are tolerated, as in rse/lcb/stage.py.
if [ "${RSE_LCB_FAKE_DEPS:-0}" != 1 ] && { [ "${RSE_MOCK:-0}" != 1 ] || [ -f "$OUT/health/gate.json" ]; }; then
  "$PY" -I rse/lcb/cli.py health-gate --run-dir "$OUT" ${MFLAG[@]+"${MFLAG[@]}"} || {
    echo "[lcb] STOP: the health gate did not pass ($OUT/health/gate.json): see scripts/rse/RUNBOOK_lcb.md" >&2; exit 5; }
fi
health_ok
step hard_check "${LCB[@]}" hard-check "${LARGS[@]}"
if [ ! -f "$OUT/done/calibrate.json" ]; then
  if "${LCB[@]}" calibrate "${LARGS[@]}" > "$OUT/logs/calibrate.log" 2>&1; then
    printf '{"step": "calibrate", "finished_utc": "%s"}\n' "$(date -u +%FT%TZ)" > "$OUT/done/calibrate.json"
  else
    echo "[lcb] calibration skipped or failed (not blocking): $OUT/logs/calibrate.log"
  fi
fi
if [ "${RSE_LCB_S_EXTRA:-0}" = 1 ]; then
  "${LCB[@]}" estimate --what s-extra "${LARGS[@]}" || true
  type lcb_gpu_preflight > /dev/null 2>&1 && lcb_gpu_preflight "the extra L_S sampling"
  gpu_point "the extra L_S sampling"
  step s_extra timed s_extra "${LCB[@]}" s-extra "${LARGS[@]}"
fi
"${LCB[@]}" estimate --what build "${LARGS[@]}" || true
type lcb_gpu_preflight > /dev/null 2>&1 && lcb_gpu_preflight "the candidate builds"
gpu_point "the candidate builds"
# the build step only: expandable allocator segments limit fragmentation across the 2k-82k-token texts of T1 / C1
# (allocator behaviour only; the numbers do not change). A value already set by the user is kept.
( export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  step build timed build "${LCB[@]}" build "${LARGS[@]}" )
