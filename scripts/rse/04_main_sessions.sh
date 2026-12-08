#!/usr/bin/env bash
# Stage 4 -- main comparison sessions (iter-1 plan §4.3): 12 raw-native + 12 attr sessions in ONE launch, interleaved
# (thread -> arm balanced per replica, seeded), same prompt / tools / rounds / limits except the experience section.
# Audit round 2 B6: the whole chain (run lock -> calibration -> E_a completion -> E_a gate -> reference -> publication
# -> arm inputs) is verified here against the current files, the launch is bound to it, and the session entry verifies
# the texts and directories it actually reads; gate 0 checks it all again.
source "$(dirname "$0")/common.sh"
require_smoke
require_calibration
ref_check E_a "${RSE_REF_VERSION_E_a:-}"
verify_chain "$EA" E_a "$EA_CARDS"
experience_sets "$EA_CARDS/experience"
bindings --guard-calib "$CALIB" --reference "$EA" --experience "$EA_CARDS"
gpu_point "the main sessions"
timed main_sessions sessions rse_main main 24 "${EXP_SETS[@]}" "${BIND_SETS[@]}" \
  --set "rse.adopt_baseline_from=$RUNS/rse_smoke_hist" 2>&1 | tee "$OUT/logs/main_sessions.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] main sessions failed" >&2; exit 1; }
