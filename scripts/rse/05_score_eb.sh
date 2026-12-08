#!/usr/bin/env bash
# Stage 5 -- E_b scoring (iter-1 plan §4.3): 12 raw-native + 12 attr + 12 random-attr (300 x 2), every random direction
# on its own guard verdict (zeroed only when its source was not built); reference = the iter-0 parent x8 + zero_r0..r6 on
# E_b from $RSE_REFERENCE_DIR/eb_main (fingerprint-checked) or, with RSE_REF_VERSION_E_b=<tag>, a fresh versioned one;
# zero_drift as the drift check. ~72 + 2 GPU-h (plan §7). The E_a chain and the main launch's binding to it are
# verified first (audit round 2 B6).
source "$(dirname "$0")/common.sh"
require_smoke
require_calibration
ref_check E_a "${RSE_REF_VERSION_E_a:-}"
ref_check E_b "${RSE_REF_VERSION_E_b:-}" --scoring
verify_chain "$EA" E_a "$EA_CARDS" --launch "$RUNS/rse_main"
ref_args E_b "${RSE_REF_VERSION_E_b:-}" "$REFDIR/eb_main"
gpu_point "the E_b collection (reads the model weights) and scoring"
collect_once "$EB" E_b "$RUNS/rse_main"
timed score_eb "${CLI[@]}" score --out "$EB" --gpus "$GPUS" --guard-calib "$CALIB" \
  "${REF_ARGS[@]}" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/score_eb.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] E_b scoring incomplete (rerun to resume)" >&2; exit 1; }
