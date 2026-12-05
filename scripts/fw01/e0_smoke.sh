#!/usr/bin/env bash
# FW-01 E0 smoke (~10 GPU-h on 7 × B300): (o) determinism, (i) recompute calibration, (ii) one editing opportunity.
source "$(dirname "$0")/common.sh"
roles
timed e0_determinism "$PY" -I fw01/smoke.py determinism --out "$OUT/e0_smoke" --gpus "$GPUS" --model "$MODEL" \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e0_determinism.log"
timed e0_calibrate "$PY" -I fw01/smoke.py calibrate --out "$OUT/e0_smoke" --gpus "$GPUS" --model "$MODEL" \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e0_calibrate.log"
# (ii) 2 RP sessions on group 1's screen + their 2 candidates scored at 64k on P_sel ∪ P_eval (smoke only)
timed e0_cost_sessions sessions B_math_s42_fw01_e0_cost --config fw01/configs/E0_cost.yaml \
  --set fw01.screen_ids_file=fw01/data/roles/screen_1.json 2>&1 | tee "$OUT/logs/e0_cost_sessions.log"
"$PY" -I fw01/score.py collect --runs "$RUNS_DIR/B_math_s42_fw01_e0_cost" --out "$OUT/e0_cost_score"
timed e0_cost_score "$PY" -I fw01/score.py run --out "$OUT/e0_cost_score" --gpus "$GPUS" --model "$MODEL" --no-parent \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e0_cost_score.log"
rc=0
"$PY" -I fw01/analyze.py smoke --dir "$OUT/e0_smoke" --cost-run "$RUNS_DIR/B_math_s42_fw01_e0_cost" \
  | tee "$OUT/logs/e0_smoke_report.log" || rc=$?
[ "$rc" = 0 ] || { echo "[fw01] E0 smoke checks FAILED (exit $rc): see $OUT/e0_smoke/smoke_report.json; E1 refuses to start"; exit "$rc"; }
echo "[fw01] smoke verdicts -> $OUT/e0_smoke/smoke_report.json; GPU-h -> $OUT/gpu_hours.tsv"
