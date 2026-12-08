#!/usr/bin/env bash
# Stage 2 -- E_a scoring (iter-1 plan §4.2): 8 candidates + 8 matched random directions (300 x 2), each on its own guard
# v3 verdict; reference = the iter-0 parent x8 + zero_r0..r6 on E_a imported from $RSE_REFERENCE_DIR/ea_hist
# (fingerprint-checked; refused on any mismatch) -- or, with RSE_REF_VERSION_E_a=<tag>, a fresh versioned reference in
# hist/score@ref-<tag> (after a failed drift check); one fresh zero adapter (zero_drift, 300 x 2) as the drift check;
# M_0's topic labels of E_a. ~32 + 2 GPU-h (plan §7 rows "历史池" and half of "漂移检查").
source "$(dirname "$0")/common.sh"
require_smoke
require_calibration
ref_check E_a "${RSE_REF_VERSION_E_a:-}" --scoring
ref_args E_a "${RSE_REF_VERSION_E_a:-}" "$REFDIR/ea_hist"
gpu_point "the E_a collection (reads the model weights) and scoring"
collect_once "$EA" E_a "$RUNS/rse_hist"
timed score_ea "${CLI[@]}" score --out "$EA" --gpus "$GPUS" --label-topics --guard-calib "$CALIB" \
  "${REF_ARGS[@]}" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/score_ea.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] E_a scoring incomplete (rerun to resume)" >&2; exit 1; }
