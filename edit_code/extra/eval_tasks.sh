#!/usr/bin/env bash
# Accuracy of one checkpoint on Paper A's natural-language sets (2026-12-03), with the paper's decoding (thinking on,
# temperature 0.6, top-p 0.95, top-k 20, up to 32768 new tokens). One vLLM server (data parallel over the GPUs; packed
# checkpoints are TP 1 per engine and get their --quantization from the export marker), then eval/run_eval.py per task.
#
#   edit_code/extra/eval_tasks.sh <model_dir> <name> [gpus=0,1,2,3,4,5,6,7] [port=8100]
#   TASKS="aime24:16 aime25:16 math500:4 gpqa_diamond:8 ifeval:1"   (default; task:samples per item; test splits:
#         AIME 30+30, MATH-500 500, GPQA-Diamond 198, IFEval 271)
#   -> eval/results/acc_<name>/<task>.jsonl + summary.json
#   compare: python -I edit_code/extra/aime_compare.py --tasks aime24,aime25,math500,gpqa_diamond,ifeval \
#                --ref q0=eval/results/acc_q0 selfquant=eval/results/acc_n1 ...
# <name> must be unique per model (run_eval caches generations by served model name).
# Python: $RSI_VLLM_PYTHON (vLLM env, default ~/venvs/rsi-gpu/bin/python), $RSI_EVAL_PYTHON (default eval/.venv).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
MODEL="${1:?model_dir}"; NAME="${2:?name}"; GPUS="${3:-0,1,2,3,4,5,6,7}"; PORT="${4:-8100}"
TASKS="${TASKS:-aime24:16 aime25:16 math500:4 gpqa_diamond:8 ifeval:1}"
VPY="${RSI_VLLM_PYTHON:-$HOME/venvs/rsi-gpu/bin/python}"
EPY="${RSI_EVAL_PYTHON:-$ROOT/eval/.venv/bin/python}"
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
EXTRA=$(cd "$ROOT" && "$VPY" -I -c "import sys; sys.path[:0]=['.','eval']
from edit_code.quant.export import server_args; print(' '.join(server_args('$MODEL')))")
OUT="$ROOT/eval/results/acc_${NAME}"
LOG="$OUT/vllm.log"; mkdir -p "$OUT"
echo "[acc] $MODEL as $NAME on GPUs $GPUS (data parallel $NGPU); tasks: $TASKS; extra args: ${EXTRA:-none}"
CUDA_VISIBLE_DEVICES="$GPUS" "$VPY" -m vllm.entrypoints.cli.main serve "$MODEL" --served-model-name "$NAME" \
  --port "$PORT" --data-parallel-size "$NGPU" --tensor-parallel-size 1 --max-model-len 40960 \
  --gpu-memory-utilization 0.85 --max-num-seqs 256 --seed 42 $EXTRA > "$LOG" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true' EXIT
for i in $(seq 1 360); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "[acc] vLLM died, see $LOG"; tail -30 "$LOG"; exit 1; }
  sleep 10
done
for tn in $TASKS; do
  T="${tn%%:*}"; N="${tn##*:}"
  echo "[acc] $T x $N samples"
  "$EPY" -I "$ROOT/eval/run_eval.py" --task "$T" --pool test --endpoint "http://127.0.0.1:$PORT/v1" \
    --model "$NAME" --n "$N" --temperature 0.6 --top-p 0.95 --top-k 20 --max-tokens 32768 --thinking on \
    --seed 42 --concurrency 512 --out "$OUT"
done
echo "[acc] done: $OUT"
