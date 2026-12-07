#!/usr/bin/env bash
# FW-01 lite S0 (~4 GPU-h on 7 × B300 for Qwen3-8B; estimate): calibration and editor smoke.
#   FW01_MODEL=qwen3-8b bash scripts/fw01/lite_s0.sh        # or FW01_MODEL=qwen3-4b
#   1. M_0 once at the verify cap (32k) on 1,000 P_dev items × 8 samples; every candidate cap read off it
#   2. choose T / mid / W by the rule in fw01/lite.py (-> $OUT/s0/budget.json, calibration.json / .md):
#      A/A noise floor and the pure-release known-answer test are in calibration.md
#   3. editor smoke: 8 RP sessions on screen 1 at T + one script point + one shorten control, degeneracy guard only;
#      pass = at least 3 of 8 E_0 candidates usable ($OUT/s0_editor/editor_smoke.json)
# Rerunning resumes (finished items / sessions are skipped). Exit 2 = editor smoke failed (S1 refuses to start).
source "$(dirname "$0")/lite_common.sh"
roles
"$PY" -I fw01/smoke.py sandbox --out "$OUT/s0_sandbox" --model "$MODEL" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/s0_sandbox.log" \
  || { echo "[fw01-lite] sandbox self-check failed: $OUT/s0_sandbox/sandbox/self_check.json"; exit 2; }
# 1-2. calibration (the budget file must not steer its own generation)
( unset FW01_BUDGET
  timed s0_gen_m0 "$PY" -I fw01/lite.py gen-m0 --out "$OUT/s0" --gpus "$GPUS" --model "$MODEL" ${MFLAG[@]+"${MFLAG[@]}"} \
    2>&1 | tee "$OUT/logs/s0_gen_m0.log"
  "$PY" -I fw01/lite.py calibrate --records "$OUT/s0/m0" --out "$OUT/s0" 2>&1 | tee "$OUT/logs/s0_calibrate.log" )
export FW01_BUDGET="$OUT/s0/budget.json"
[ -f "$FW01_BUDGET" ] || { echo "[fw01-lite] no budget.json written"; exit 1; }
echo "[fw01-lite] caps: $("$PY" -I fw01/profile.py)"
# 3. editor smoke
timed s0_editor_sessions lite_sessions "${RID}_s0_editor" --config fw01/configs/lite_S0_editor.yaml \
  --set fw01.screen_ids_file=fw01/data/roles/screen_1.json 2>&1 | tee "$OUT/logs/s0_editor_sessions.log"
"$PY" -I fw01/score.py collect --runs "$RUNS_DIR/${RID}_s0_editor" --out "$OUT/s0_editor" --phase e0_cost
timed s0_editor_guard "$PY" -I fw01/score.py run --out "$OUT/s0_editor" --gpus "$GPUS" --model "$MODEL" --guard-only \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/s0_editor_guard.log"
rc=0
"$PY" -I fw01/lite.py usable --score "$OUT/s0_editor" | tee "$OUT/logs/s0_usable.log" || rc=$?
echo "[fw01-lite] S0 done: $OUT/s0/calibration.md, $OUT/s0_editor/editor_smoke.json; GPU-h in $OUT/gpu_hours.tsv"
exit "$rc"
