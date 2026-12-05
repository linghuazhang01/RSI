#!/usr/bin/env bash
# FW-01 E0 smoke (~10 GPU-h on 7 × B300): (o) determinism, (i) recompute calibration, (ii) one editing opportunity.
source "$(dirname "$0")/common.sh"
roles
# sandbox isolation self-check first (CPU; audit-02 #11/#12): a real run stops here if it reports a failure
"$PY" -I fw01/smoke.py sandbox --out "$OUT/e0_smoke" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e0_sandbox.log" \
  || { echo "[fw01] sandbox self-check failed: $OUT/e0_smoke/sandbox/self_check.json"; exit 2; }
timed e0_determinism "$PY" -I fw01/smoke.py determinism --out "$OUT/e0_smoke" --gpus "$GPUS" --model "$MODEL" \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e0_determinism.log"
timed e0_calibrate "$PY" -I fw01/smoke.py calibrate --out "$OUT/e0_smoke" --gpus "$GPUS" --model "$MODEL" \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e0_calibrate.log"
# (ii) 2 RP sessions on group 1's screen + their 2 candidates scored at 64k on P_sel ∪ P_eval (smoke only)
timed e0_cost_sessions sessions B_math_s42_fw01_e0_cost --config fw01/configs/E0_cost.yaml \
  --set fw01.screen_ids_file=fw01/data/roles/screen_1.json 2>&1 | tee "$OUT/logs/e0_cost_sessions.log"
"$PY" -I fw01/score.py collect --runs "$RUNS_DIR/B_math_s42_fw01_e0_cost" --out "$OUT/e0_cost_score" --phase e0_cost
# every LoRA module combination (incl. partial packed groups) and the cost run's own adapters load in vLLM and
# generate (audit-02 #21; mock: recorded as not checked). The verdict is read by analyze smoke below
timed e0_adapters "$PY" -I fw01/smoke.py adapters --out "$OUT/e0_smoke" --gpus "$GPUS" --model "$MODEL" \
  --cost-run "$RUNS_DIR/B_math_s42_fw01_e0_cost" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e0_adapters.log" \
  || echo "[fw01] adapter load probe reported failures (see $OUT/e0_smoke/adapters/adapter_probe.json)"
timed e0_cost_score "$PY" -I fw01/score.py run --out "$OUT/e0_cost_score" --gpus "$GPUS" --model "$MODEL" --no-parent \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e0_cost_score.log"
rc=0
"$PY" -I fw01/analyze.py smoke --dir "$OUT/e0_smoke" --cost-run "$RUNS_DIR/B_math_s42_fw01_e0_cost" \
  | tee "$OUT/logs/e0_smoke_report.log" || rc=$?
[ "$rc" = 0 ] || { echo "[fw01] E0 smoke checks FAILED (exit $rc): see $OUT/e0_smoke/smoke_report.json; E1 refuses to start"; exit "$rc"; }
echo "[fw01] smoke verdicts -> $OUT/e0_smoke/smoke_report.json; GPU-h -> $OUT/gpu_hours.tsv"
