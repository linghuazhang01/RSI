#!/usr/bin/env bash
# iter-2 v3 LiveCodeBench, step B: guard v3 calibration of this run (~0.5 GPU-h), then the base-model health check:
# zero adapter on L_S u L_E (582 items) x 4 samples (seed blocks 0-1) at 80k on the 7 replicas (one server launch,
# items dealt by expected length so every replica stays busy) = 2,328 trajectories, graded inline on the CPU (sandboxed
# LiveCodeBench execution), vLLM /metrics sampled throughout (running / waiting sequences, KV usage, preemptions),
# then analysis/health.json + health.md + health_w_audit.jsonl and health/gate.json. The L_E samples are the
# hard-set selection samples. EXITS 5 WHEN THE HEALTH GATE FAILS (W < 15%, T > 5% or < 80 hard L_E items): fix it
# (hard count: the one-time rebalance printed in health.md, then rerun this script) or record the user's explicit
# override (rse/lcb/cli.py health-gate-override). Resumable: a complete stage is verified and skipped; an interrupted
# one continues its job dirs (fw01.gen resumes by (item, seed block)); gpu_hours.tsv charges every GPU step to all GPUs.
source "$(dirname "$0")/lcb_common.sh"
if [ "${RSE_DRY_RUN:-0}" = 1 ] && [ ! -f "$OUT/done/prepare.json" ]; then
  echo "[lcb] dry run: no run lock yet (a dry-run lcb_00 writes none); step B would start with the guard calibration"
  exit 0
fi
require_done prepare
gpu_point "the guard calibration"
step guard timed guard "${LCB_CLI[@]}" guard "${LARGS[@]}"
step health timed health "${LCB_CLI[@]}" health "${LARGS[@]}"
step health_report "${LCB_CLI[@]}" health-report --run-dir "$OUT" ${MFLAG[@]+"${MFLAG[@]}"}
sed -n '/| gate |/,/^$/p' "$OUT/analysis/health.md"
grep -E '^(HEALTH GATE|Serving probe|EVAL CONCURRENCY)' "$OUT/analysis/health.md" || true
if ! "${LCB_CLI[@]}" health-gate --run-dir "$OUT" ${MFLAG[@]+"${MFLAG[@]}"} > "$OUT/logs/health_gate.log" 2>&1; then
  cat "$OUT/logs/health_gate.log" >&2
  echo "[lcb] STOP: the health gate failed ($OUT/health/gate.json). Nothing after step B may run. Hard count short:" \
       "the rebalance command in $OUT/analysis/health.md, then rerun this script. W / T: a user decision" \
       "(rse/lcb/cli.py health-gate-override --run-dir $OUT --accept ... --reason ...)." >&2
  exit 5
fi
cat "$OUT/logs/health_gate.log"
printf '{"step": "health_gate", "finished_utc": "%s", "mock": %s, "log": "logs/health_gate.log"}\n' \
  "$(date -u +%FT%TZ)" "$([ "${RSE_MOCK:-0}" = 1 ] && echo true || echo false)" > "$OUT/done/health_gate.json"
