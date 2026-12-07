#!/usr/bin/env bash
export RSI_API_CONTRACT_V2=1
export RSI_API_CONTRACT_V3=1
export FW01_OUT="${FW01_OUT:-/mnt/tidalfs-awsea01-ren/dataset/pevek/haishan/sz/hz/rsi_fw01/api_contract_v3}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export FW01_GPUS=0,1,2,3,4,5,6
# FW-01 lite S1 (~30 GPU-h on 7 × B300 for Qwen3-8B; estimate): the generation-1 pool -> Q2 and H0.
#   FW01_MODEL=qwen3-8b bash scripts/fw01/lite_s1.sh          # sessions of groups 1-3, scoring, analysis
#   FW01_MODEL=qwen3-8b bash scripts/fw01/lite_s1.sh 2        # sessions of one group only (no scoring)
# Needs S0: $OUT/s0/budget.json and a passed editor smoke. Each group: 8 RP sessions + 4 script + 4 random_like +
# 2 shorten controls; every usable candidate scored once at W on P_sel ∪ P_eval (500 items × 4), the parent with 16
# samples; T / mid readings cut from the same trajectories. Results: $OUT/results/s1.md / s1.json. Resumable.
export RUNS_DIR="${RUNS_DIR:-/mnt/tidalfs-awsea01-ren/dataset/pevek/haishan/sz/hz/rsi_fw01/editor_contract_v3_runs}"
source "$(dirname "$0")/lite_common.sh"
roles
[ -n "${FW01_BUDGET:-}" ] || { echo "[fw01-lite] run scripts/fw01/lite_s0.sh first (no $OUT/s0/budget.json)"; exit 1; }
"$PY" -I -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") else 1)' "$OUT/s0_editor/editor_smoke.json" \
  || { echo "[fw01-lite] S0 editor smoke not passed ($OUT/s0_editor/editor_smoke.json); S1 refuses to start"; exit 1; }
echo "[fw01-lite] caps: $("$PY" -I fw01/profile.py)"
GROUPS_TO_RUN=("$@")
[ ${#GROUPS_TO_RUN[@]} -eq 0 ] && GROUPS_TO_RUN=(1 2 3)
for k in "${GROUPS_TO_RUN[@]}"; do
  case "$k" in 1|2|3) ;; *) echo "lite groups are 1..3, got '$k'"; exit 1 ;; esac
  timed "s1_sessions_g$k" lite_sessions "${RID}_s1_g$k" --config fw01/configs/lite_S1_sessions.yaml \
    --set fw01.api_contract_v2=true --set "fw01.arms.group=$k" --set "fw01.screen_ids_file=fw01/data/roles/screen_$k.json" \
    2>&1 | tee "$OUT/logs/s1_sessions_g$k.log"
done
RUNS=()
for k in 1 2 3; do d="$RUNS_DIR/${RID}_s1_g$k"; [ -d "$d" ] && RUNS+=("$d"); done
if [ ${#RUNS[@]} -lt 3 ]; then
  echo "[fw01-lite] ${#RUNS[@]} of 3 groups have sessions; scoring starts when all 3 are done"; exit 0
fi
"$PY" -I fw01/score.py collect --runs "${RUNS[@]}" --out "$OUT/s1_score" --phase e2 | tee "$OUT/logs/s1_collect.log"
timed s1_score "$PY" -I fw01/score.py run --out "$OUT/s1_score" --gpus "$GPUS" --model "$MODEL" \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee -a "$OUT/logs/s1_score.log"
"$PY" -I fw01/lite.py analyze --score "$OUT/s1_score" --out "$OUT/results" --n-boot "${FW01_N_BOOT:-2000}" \
  | tee "$OUT/logs/s1_analyze.log"
echo "[fw01-lite] S1 done: $OUT/results/s1.md; GPU-h in $OUT/gpu_hours.tsv"
