#!/usr/bin/env bash
export RSI_API_CONTRACT_V2=1
export RSI_API_CONTRACT_V3=1
export FW01_OUT="${FW01_OUT:-/mnt/tidalfs-awsea01-ren/dataset/pevek/haishan/sz/hz/rsi_fw01/api_contract_v3}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export FW01_GPUS=0,1,2,3,4,5,6
export RUNS_DIR="/mnt/tidalfs-awsea01-ren/dataset/pevek/haishan/sz/hz/rsi_fw01/editor_contract_v3_runs"
source "$(dirname "$0")/lite_common.sh"
roles
export FW01_BUDGET="$OUT/s0/budget.json"
[ -f "$FW01_BUDGET" ] || { echo "[fw01-lite] no budget.json written"; exit 1; }
echo "[fw01-lite] caps: $("$PY" -I fw01/profile.py)"
# 3. editor smoke
timed s0_editor_sessions lite_sessions "${RID}_s0_editor" --config fw01/configs/lite_S0_editor.yaml \
  --set fw01.api_contract_v2=true --set fw01.screen_ids_file=fw01/data/roles/screen_1.json 2>&1 | tee "$OUT/logs/s0_editor_sessions.log"
"$PY" -I fw01/score.py collect --runs "$RUNS_DIR/${RID}_s0_editor" --out "$OUT/s0_editor" --phase e0_cost
timed s0_editor_guard "$PY" -I fw01/score.py run --out "$OUT/s0_editor" --gpus "$GPUS" --model "$MODEL" --guard-only \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/s0_editor_guard.log"
rc=0
"$PY" -I fw01/lite.py usable --score "$OUT/s0_editor" | tee "$OUT/logs/s0_usable.log" || rc=$?
echo "[fw01-lite] S0 done: $OUT/s0/calibration.md, $OUT/s0_editor/editor_smoke.json; GPU-h in $OUT/gpu_hours.tsv"
exit "$rc"
