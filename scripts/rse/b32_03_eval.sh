#!/usr/bin/env bash
# b32 step 3, one domain (RSE_B32_DOMAIN=code|math): the evaluation at the fixed cap of 32,768 generated tokens.
#   eval    the frozen headroom set H (headroom/frozen.json, frozen by b32_01): T1, R-T1, C1, R-C1 (8 samples each) and
#           two zero adapters zT, zC (8 each, pooled into one 16-sample reference); seed blocks 2-9 (no selection block).
#           The sample counts are recorded in the run lock before the first trajectory (RSE_B32_COUNTS overrides,
#           JSON; a change after that is refused).
#   solved  the solved-item guard on V = E minus H: every built candidate, its matched random and the zero adapter zV,
#           guard_samples per item (default 8 = blocks 2-5; RSE_B32_GUARD_SAMPLES=2 restores the frozen 2).
# A clean no-op (exit 0, no server) when neither candidate was built. The estimated GPU-hours (the health stage's
# measured rate) are printed before any server; RSE_DRY_RUN=1 stops there. Requests per replica: the run lock's
# 32k value (prepare). Resumable: a complete stage is verified and skipped (its ledger is not touched).
source "$(dirname "$0")/b32_common.sh"
require_done build
ST="$("${B32[@]}" build-state "${BARGS[@]}" 2> "$OUT/logs/build_state.log")" \
  || { cat "$OUT/logs/build_state.log" >&2; echo "[b32] build-state failed: $OUT/logs/build_state.log" >&2; exit 1; }
if [ "$ST" = no_usable_candidate ]; then
  step eval "${B32[@]}" eval "${BARGS[@]}"
  echo "[b32] neither T1 nor C1 was built: no evaluation (no server started); next: b32_04_gate.sh"
  exit 0
fi
"${B32[@]}" estimate-eval "${BARGS[@]}" 2> "$OUT/logs/estimate_eval.log" \
  || { cat "$OUT/logs/estimate_eval.log" >&2; exit 1; }
"${B32[@]}" estimate-solved "${BARGS[@]}" 2> "$OUT/logs/estimate_solved.log" \
  || { cat "$OUT/logs/estimate_solved.log" >&2; exit 1; }
# solved/empty.json: V is empty (every E item in H), the solved stage finished without any generation
if [ -f "$OUT/eval/score_complete.json" ] && { [ -f "$OUT/solved/score_complete.json" ] || [ -f "$OUT/solved/empty.json" ]; }; then
  echo "[b32] eval and solved are complete: GPU preflight skipped (both stages are verified and skipped)"
else
  lcb_gpu_preflight "the evaluation"
fi
gpu_point "the evaluation"
step eval timed eval "${B32[@]}" eval "${BARGS[@]}"
step solved timed solved "${B32[@]}" solved "${BARGS[@]}"
echo "[b32] evaluation complete; next: b32_04_gate.sh"
