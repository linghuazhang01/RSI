#!/usr/bin/env bash
# iter-2 v3 LiveCodeBench, step B: guard v3 calibration of this run (~1-1.5 H800 GPU-h), then the base-model health check:
# zero adapter on L_S u L_E (582 items) x 4 samples (seed blocks 0-1) at 80k on one replica per GPU of $RSE_GPUS (8 on
# 8 x H800; one server launch, items dealt by expected length so every replica stays busy; the layout is frozen for
# the ordered GPU list, so a resume needs the same RSE_GPUS) = 2,328 trajectories, graded inline on the CPU (sandboxed
# LiveCodeBench execution), vLLM /metrics sampled throughout (running / waiting sequences, KV usage, preemptions),
# then analysis/health.json + health.md + health_w_audit.jsonl and health/gate.json. The L_E samples are the
# hard-set selection samples. EXITS 5 WHEN THE HEALTH GATE FAILS (W < 15%, T > 5% or < 80 hard L_E items): fix it
# (hard count: the one-time rebalance printed in health.md, then rerun this script) or record the user's explicit
# override (rse/lcb/cli.py health-gate-override). Resumable: a complete stage is verified and skipped; an interrupted
# one continues its job dirs (fw01.gen resumes by (item, seed block)); gpu_hours.tsv charges every GPU step to all GPUs.
# Requests per replica: the run lock's lcb_concurrency (prepare; 24 on an 80 GB card), printed below. Before the
# first GPU step the GPUs are checked (lcb_gpu_preflight: listed, idle, no CUDA_VISIBLE_DEVICES remapping).
source "$(dirname "$0")/lcb_common.sh"
if [ "${RSE_DRY_RUN:-0}" = 1 ] && [ ! -f "$OUT/done/prepare.json" ]; then
  echo "[lcb] dry run: no run lock yet (a dry-run lcb_00 writes none); step B would start with the guard calibration"
  exit 0
fi
require_done prepare
"$PY" -I -c '
import json, sys
c = json.load(open(sys.argv[1]))["core"].get("lcb_concurrency")
n = int(sys.argv[2])
print("[lcb] health: 2,328 trajectories (1,164 requests of n = 2) on %d replicas, %s requests in flight per replica"
      " (run lock): ~%d requests per replica, ~%.1f waves" % (n, c, -(-1164 // n), 1164 / n / max(1, int(c or 1))))
' "$OUT/run_lock.json" "$NGPU" || true
# guard and health both complete (e.g. the rerun after the rebalance): only the CPU report and gate do work, so a busy
# GPU must not stop them
if [ -f "$OUT/done/guard.json" ] && [ -f "$OUT/done/health.json" ] && [ -f "$OUT/health/score_complete.json" ]; then
  echo "[lcb] guard and health are complete: GPU preflight skipped (report and gate run on the CPU)"
else
  lcb_gpu_preflight "the guard calibration"
fi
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
