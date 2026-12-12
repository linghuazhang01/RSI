#!/usr/bin/env bash
# b32 step 5, one domain, OPTIONAL and lowest priority (descriptive, no gate role): the candidates that passed the 32k
# gate and a zero adapter zF on H at a 65,536 cap, 4 samples per item on fresh seed blocks [10, 11] shared by
# candidate and zero; analysis/followup.{json,md} label each candidate 'better' (lower(dC64) > 0), 'faster' (passed at
# 32k, not better at 64k, fewer truncations at 32k) or 'neither'. Exit 0 without a server when nothing passed.
# Requests per replica: the run lock's 64k value (prepare). RSE_DRY_RUN=1 prints the estimate and stops.
source "$(dirname "$0")/b32_common.sh"
require_done gate
PASSED="$("${B32[@]}" gate-state "${BARGS[@]}" 2> "$OUT/logs/gate_state.log")" \
  || { cat "$OUT/logs/gate_state.log" >&2; exit 1; }
if [ -z "$PASSED" ]; then
  echo "[b32] no candidate passed the 32k gate: no follow-up"
  exit 0
fi
echo "[b32] follow-up for: $PASSED"
"${B32[@]}" estimate-followup "${BARGS[@]}" 2> "$OUT/logs/estimate_followup.log" \
  || { cat "$OUT/logs/estimate_followup.log" >&2; exit 1; }
if [ -f "$OUT/followup/score_complete.json" ]; then
  echo "[b32] follow-up stage complete: GPU preflight skipped"
else
  lcb_gpu_preflight "the 64k follow-up"
fi
gpu_point "the 64k follow-up"
step followup timed followup "${B32[@]}" followup "${BARGS[@]}"
step followup_report "${B32[@]}" followup-report "${BARGS[@]}"
echo "[b32] follow-up report: $OUT/analysis/followup.md"
