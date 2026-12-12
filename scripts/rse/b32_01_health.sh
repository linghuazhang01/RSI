#!/usr/bin/env bash
# b32 step 1, one domain (RSE_B32_DOMAIN=code|math): guard v3 calibration of this run dir (~1-1.5 GPU-h), then the
# health / selection stage: zero adapter on S u E x 4 samples (seed blocks 0-1, n = 2) fresh at the cap 32,768, one
# vLLM replica per GPU of $RSE_GPUS, at the concurrency locked by prepare (math: one stage <run>/health on S u E; code:
# <run>/health on L_E with the LCB tests index, then <run>/health_s on T_S with the TACO tests index -- one tests
# index per stage; every one must be complete before the report; code = 282 + 600 = 882 items x 4 = 3,528
# trajectories, about 7.1 GPU-h a priori, math 564 x 4 = 2,256, about 3.5 GPU-h); then analysis/health.json + health.md
# (code: by role, T_S by platform / TACO difficulty / test type, the stdin vs functional mix of T_S next to L_E's and
# the stated limitation) and
# health/gate.json, the health gate (|H| >= 80 E items with a non-C selection sample, 0 unresolved grading faults), and
# the frozen headroom set (headroom/frozen.json: H = E items with >= 1 non-C of 4, V = the rest) BEFORE any build or
# evaluation server. EXITS 5 WHEN THE HEALTH GATE FAILS: stop, or record the user's explicit decision with
#   ${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py health-gate-override --domain D --run-dir R --accept H[,faults] --reason TEXT
# and rerun this script. Resumable: a complete stage is verified and skipped; an interrupted one continues its job dirs.
source "$(dirname "$0")/b32_common.sh"
if [ "${RSE_DRY_RUN:-0}" = 1 ] && [ ! -f "$OUT/done/prepare.json" ]; then
  echo "[b32] dry run: no run lock yet (a dry-run b32_00 writes none); step 1 would start with the guard calibration"
  exit 0
fi
require_done prepare
"${B32[@]}" estimate-health "${BARGS[@]}" 2> "$OUT/logs/estimate_health.log" \
  || { cat "$OUT/logs/estimate_health.log" >&2; exit 1; }
if [ -f "$OUT/done/guard.json" ] && [ -f "$OUT/done/health.json" ] \
    && "${B32[@]}" health-state "${BARGS[@]}" > /dev/null 2>&1; then
  echo "[b32] guard and health are complete: GPU preflight skipped (report, gate and freeze run on the CPU)"
else
  lcb_gpu_preflight "the guard calibration"
fi
gpu_point "the guard calibration"
step guard timed guard "${B32[@]}" guard "${BARGS[@]}"
step health timed health "${B32[@]}" health "${BARGS[@]}"
step health_report "${B32[@]}" health-report "${BARGS[@]}"
grep -E '^(\| all |HEALTH GATE|S \(|E \()' "$OUT/analysis/health.md" || true
if ! "${B32[@]}" health-gate "${BARGS[@]}" > "$OUT/logs/health_gate.log" 2>&1; then
  cat "$OUT/logs/health_gate.log" >&2
  echo "[b32] STOP: the health gate failed ($OUT/health/gate.json). Nothing after the health stage may run. Proceeding" \
       "needs the user's explicit decision: \${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py health-gate-override --domain $RSE_B32_DOMAIN" \
       "--run-dir $OUT --accept <failed rules> --reason '...', then rerun this script." >&2
  exit 5
fi
cat "$OUT/logs/health_gate.log"
printf '{"step": "health_gate", "finished_utc": "%s", "mock": %s, "log": "logs/health_gate.log"}\n' \
  "$(date -u +%FT%TZ)" "$([ "${RSE_MOCK:-0}" = 1 ] && echo true || echo false)" > "$OUT/done/health_gate.json"
if [ -f "$OUT/done/headroom_freeze.json" ] && [ -f "$OUT/headroom/frozen.json" ]; then
  echo "[b32] headroom set already frozen ($OUT/headroom/frozen.json)"
else
  step headroom_freeze "${B32[@]}" headroom-freeze "${BARGS[@]}"
fi
"${B32[@]}" health-state "${BARGS[@]}" 2> "$OUT/logs/health_state.log" | sed 's/^/[b32] health stage: /' \
  || { cat "$OUT/logs/health_state.log" >&2; exit 1; }
