#!/usr/bin/env bash
# AIME24 + AIME25 avg@16 of one checkpoint, with the paper's decoding (thinking on, temperature 0.6, top-p 0.95,
# top-k 20, up to 32768 new tokens, 16 samples per problem). Serves the checkpoint with vLLM data parallel over the
# given GPUs (packed checkpoints are TP 1 per engine; their --quantization humming comes from the export marker), runs
# eval/run_eval.py against it, stops the server.
#
#   edit_code/extra/eval_aime.sh <model_dir> <name> [gpus=0,1,2,3,4,5,6,7] [port=8100]
#   -> eval/results/aime_<name>/{aime24,aime25}.jsonl + summary.json   (compare: edit_code/extra/aime_compare.py)
#
# <name> must be unique per model: run_eval caches generations by served model name.
# If the earlier AIME numbers of the paper came from another harness, use that one instead, with the same settings.
# Python: $RSI_VLLM_PYTHON (vLLM env, default ~/venvs/rsi-gpu/bin/python) and $RSI_EVAL_PYTHON (default eval/.venv).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
MODEL="${1:?model_dir}"; NAME="${2:?name}"; GPUS="${3:-0,1,2,3,4,5,6,7}"; PORT="${4:-8100}"
VPY="${RSI_VLLM_PYTHON:-$HOME/venvs/rsi-gpu/bin/python}"
EPY="${RSI_EVAL_PYTHON:-$ROOT/eval/.venv/bin/python}"
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
EXTRA=$(cd "$ROOT" && "$VPY" -I -c "import sys; sys.path[:0]=['.','eval']
from edit_code.quant.export import server_args; print(' '.join(server_args('$MODEL')))")
OUT="$ROOT/eval/results/aime_${NAME}"
LOG="$OUT/vllm.log"; mkdir -p "$OUT"
echo "[aime] $MODEL as $NAME on GPUs $GPUS (data parallel $NGPU) extra args: ${EXTRA:-none}"
CUDA_VISIBLE_DEVICES="$GPUS" "$VPY" -m vllm.entrypoints.cli.main serve "$MODEL" --served-model-name "$NAME" \
  --port "$PORT" --data-parallel-size "$NGPU" --tensor-parallel-size 1 --max-model-len 40960 \
  --gpu-memory-utilization 0.85 --max-num-seqs 256 --seed 42 $EXTRA > "$LOG" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true' EXIT
for i in $(seq 1 360); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "[aime] vLLM died, see $LOG"; tail -30 "$LOG"; exit 1; }
  sleep 10
done
"$EPY" -I "$ROOT/eval/run_eval.py" --task aime24,aime25 --pool test --endpoint "http://127.0.0.1:$PORT/v1" \
  --model "$NAME" --n 16 --temperature 0.6 --top-p 0.95 --top-k 20 --max-tokens 32768 --thinking on \
  --seed 42 --concurrency 512 --out "$OUT"
echo "[aime] done: $OUT/summary.json"
