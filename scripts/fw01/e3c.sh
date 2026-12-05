#!/usr/bin/env bash
# FW-01 E3(c) (~9 GPU-h): editor-swap engineering smoke. M_end as the editor = M_0 + the rank-64 sum of the pilot's
# accepted LoRAs (fw01/e1.py sum-adapter; report says whether the truncation makes it a stand-in), interleaved with
# E_0 through a zero adapter in ONE launch; 2 candidates go through the two-block scoring path.
#   PILOT_ADAPTERS="C1.safetensors C2.safetensors C3.safetensors"
source "$(dirname "$0")/common.sh"
roles
mkdir -p "$OUT/e3c"
AD="$OUT/e3c/m_end_r64.safetensors"
if [ "${FW01_MOCK:-0}" != 1 ] && [ ! -f "$AD" ]; then
  read -r -a C <<< "${PILOT_ADAPTERS:?set PILOT_ADAPTERS to the accepted raw LoRAs C_1 C_2 C_3 of the pilot}"
  "$PY" -I fw01/e1.py sum-adapter --adapters "${C[@]}" --rank 64 --out "$AD" | tee "$OUT/logs/e3c_sum_adapter.log"
fi
[ "${FW01_MOCK:-0}" = 1 ] && AD="${E3C_MOCK_ADAPTER:?mock: set E3C_MOCK_ADAPTER to a mock LoRA json}"
timed e3c_sessions sessions B_math_s42_fw01_e3c --config fw01/configs/E3c_swap.yaml \
  --set fw01.screen_ids_file=fw01/data/roles/screen_1.json --set "fw01.editor_adapter=$AD" \
  2>&1 | tee "$OUT/logs/e3c_sessions.log"
"$PY" -I fw01/score.py collect --runs "$RUNS_DIR/B_math_s42_fw01_e3c" --out "$OUT/e3c_score"
# degeneracy guard on every built candidate (V = usable rate per editor), then two usable ones are scored
timed e3c_guard "$PY" -I fw01/score.py run --out "$OUT/e3c_score" --gpus "$GPUS" --model "$MODEL" --guard-only \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e3c_guard.log"
TWO=$("$PY" -I fw01/analyze.py e3c-pick --score "$OUT/e3c_score")
[ -n "$TWO" ] || { echo "[fw01] E3(c): no usable candidate to score (see results after e3c analyze)"; }
if [ -n "$TWO" ]; then
  timed e3c_score "$PY" -I fw01/score.py run --out "$OUT/e3c_score" --gpus "$GPUS" --model "$MODEL" --only "$TWO" \
    --no-parent ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e3c_score.log"
fi
"$PY" -I fw01/analyze.py e3c --run "$RUNS_DIR/B_math_s42_fw01_e3c" --score "$OUT/e3c_score" --out "$OUT/results" \
  | tee "$OUT/logs/e3c_analyze.log"
