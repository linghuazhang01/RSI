#!/usr/bin/env bash
# Accuracy of one checkpoint on Paper A's natural-language sets (2026-12-03), with the paper's decoding (thinking on,
# temperature 0.6, top-p 0.95, top-k 20, up to 32768 new tokens). One vLLM server (data parallel over the GPUs; packed
# checkpoints are TP 1 per engine and get their --quantization from the export marker), then eval/run_eval.py.
#
#   edit_code/extra/eval_tasks.sh <model_dir> <name> [gpus=0,1,2,3,4,5,6,7] [port=8100]
#   TASKS="aime24:16 aime25:16 math500:4 gpqa_diamond:8 ifeval:1"   (default; task:samples per item; test splits:
#         AIME 30+30, MATH-500 500, GPQA-Diamond 198, IFEval 271)
#   -> ${ACC_RESULTS:-eval/results}/acc_<name>/<task>.jsonl + summary.json (+ layout.json, vllm.log)
#   compare: python -I edit_code/extra/aime_compare.py --tasks aime24,aime25,math500,gpqa_diamond,ifeval \
#                --ref q0=eval/results/acc_q0 selfquant=eval/results/acc_n1 ...
# <name> must be unique per model (run_eval caches generations by served model name; 2026-12-12: with ACC_CONFIG_HASH
# set, as run_accuracy.sh's queue does, the cache of a name is bound to that config hash and another config under the
# same name gets a separate cache).
# Python: $RSI_VLLM_PYTHON (vLLM env, default ~/venvs/rsi-gpu/bin/python), $RSI_EVAL_PYTHON (default eval/.venv).
#
# 2026-12-12 (speed; decoding, max tokens, sample counts, prompts and graders unchanged):
#   ACC_TASKS_PARALLEL=1 (default) all tasks in ONE run_eval.py call (--tasks-parallel): their requests in flight
#       together on one client, so the long tail of one task (a few 32k-token AIME samples on a few engines) is
#       filled by the others' work; 0 = one task after the other, as before. Per-task outputs are written by the same
#       code (records, summary entries); summary.json updates are locked (several tasks finish at once).
#   --max-inflight-seqs = data-parallel engines x --max-num-seqs (256): requests weighted by their n, so a server on
#       2 GPUs is never handed thousands of sequences to queue (with 8 GPUs and tasks one after another the cap never
#       binds: at most 2000 sequences per task <= 2048).
#   ACC_REQUEST_TIMEOUT (default 14400 s; was run_eval's 3600): a request queued behind long generations past the
#       timeout was resubmitted from scratch (work lost), not answered faster.
#   ACC_DP_RPC_PORT: --data-parallel-rpc-port of this server (the queue gives every concurrent server its own; vLLM's
#       default 29550 would collide); ACC_CONFIG_HASH -> run_eval --cache-owner.
#   The port must be free (a server already answering there would be evaluated instead) and the started server must
#   list <name>; the layout (GPUs, data-parallel size, tasks in parallel, the vLLM command) goes to layout.json.
#   (2026-12-12, audit) --fail-on-errors: run_eval exits non-zero when any request still failed after its retries
#       (a failed generation would be graded as a wrong answer); only good responses are cached, so the rerun
#       re-sends exactly the failed ones. Read-timeout retries capped (ACC_TIMEOUT_RETRIES, default 1).
#   ACC_CONFIG_HASH -> --cache-owner (the cache tag gets '|cfg=<hash>': no reuse of untagged / other configs'
#       generations); ACC_ADOPT_CACHE: names allowed to reuse the untagged cache ('1' = bf16 q0), ONLY for the already
#       finished BF16 / Q_0 noise-step generations of the same checkpoints.
#   Server stop (audit; audit 2): on exit the vLLM leader, its current descendants and every descendant recorded while
#       it ran (EngineCore / data-parallel workers outlive the leader) get SIGTERM, then SIGKILL after ACC_STOP_GRACE s
#       (default 60) if any is left; only PIDs still alive, not zombies and in this script's own process group are
#       signalled (no stale / reused PID), and a zombie leader no longer stalls the grace wait; on a TERM / INT the
#       server is not sent a second TERM. The queue also ends the job's whole process group and waits for its GPUs
#       to be free before reusing them.
#   Reproducibility (see run_accuracy.sh's header): every request carries seed 42, but outputs are not bit-reproducible
#   across reruns from scratch (batch-dependent logits); the generation cache makes a rerun of the same name identical.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
MODEL="${1:?model_dir}"; NAME="${2:?name}"; GPUS="${3:-0,1,2,3,4,5,6,7}"; PORT="${4:-8100}"
TASKS="${TASKS:-aime24:16 aime25:16 math500:4 gpqa_diamond:8 ifeval:1}"
VPY="${RSI_VLLM_PYTHON:-$HOME/venvs/rsi-gpu/bin/python}"
EPY="${RSI_EVAL_PYTHON:-$ROOT/eval/.venv/bin/python}"
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
MAXSEQS=256                                       # vLLM --max-num-seqs per data-parallel engine (unchanged)
TPAR="${ACC_TASKS_PARALLEL:-1}"
TIMEOUT="${ACC_REQUEST_TIMEOUT:-14400}"
AR="${ACC_RESULTS:-$ROOT/eval/results}"
case "$AR" in /*) ;; *) AR="$ROOT/$AR" ;; esac
EXTRA=$(cd "$ROOT" && "$VPY" -I -c "import sys; sys.path[:0]=['.','eval']
from edit_code.quant.export import server_args; print(' '.join(server_args('$MODEL')))")
OUT="$AR/acc_${NAME}"
LOG="$OUT/vllm.log"; mkdir -p "$OUT"
if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
  echo "[acc] port $PORT already answers (another server?): not evaluated" >&2; exit 1
fi
DPA=()
if [ "$NGPU" -gt 1 ] && [ -n "${ACC_DP_RPC_PORT:-}" ]; then DPA=(--data-parallel-rpc-port "$ACC_DP_RPC_PORT"); fi
# shellcheck disable=SC2206
VCMD=(serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" --data-parallel-size "$NGPU" --tensor-parallel-size 1
      --max-model-len 40960 --gpu-memory-utilization 0.85 --max-num-seqs "$MAXSEQS" --seed 42 ${DPA[@]+"${DPA[@]}"}
      $EXTRA)
"$EPY" -I -c "import json,sys; json.dump({'gpus': sys.argv[2], 'n_gpus': int(sys.argv[3]), 'data_parallel_size':
int(sys.argv[3]), 'tensor_parallel_size': 1, 'max_num_seqs': int(sys.argv[4]), 'tasks_parallel': sys.argv[5] == '1',
'max_inflight_seqs': int(sys.argv[3]) * int(sys.argv[4]), 'request_timeout_s': float(sys.argv[6]), 'port': sys.argv[7],
'tasks': sys.argv[8], 'vllm_args': sys.argv[9:]}, open(sys.argv[1], 'w'), indent=1)" "$OUT/layout.json" "$GPUS" \
  "$NGPU" "$MAXSEQS" "$TPAR" "$TIMEOUT" "$PORT" "$TASKS" "${VCMD[@]}"
echo "[acc] $MODEL as $NAME on GPUs $GPUS (data parallel $NGPU, port $PORT); tasks: $TASKS (in parallel: $TPAR);" \
  "extra args: ${EXTRA:-none}"
CUDA_VISIBLE_DEVICES="$GPUS" "$VPY" -m vllm.entrypoints.cli.main "${VCMD[@]}" > "$LOG" 2>&1 &
SPID=$!
GOT_SIG=0; KIDS=""; MYPG="$(ps -o pgid= -p $$ | tr -d ' ')"
desc() { local p; for p in $(pgrep -P "$1" 2>/dev/null || true); do echo "$p"; desc "$p"; done; }
# 2026-12-12 (audit 2): the PIDs among "$@" that are alive, NOT zombies and still in this script's own process group
# (the queue starts every job in its own session, so a reused PID of another job / user never matches)
live_own() {
  [ $# -gt 0 ] || return 0
  ps -A -o pid=,pgid=,stat= 2>/dev/null |
    awk -v g="$MYPG" -v w=" $* " 'index(w, " " $1 " ") && $2 == g && $3 !~ /^Z/ {print $1}' || true
}
stop_server() {   # 2026-12-12 (audit; audit 2): leader + descendants, TERM then KILL, bounded; zombies do not count
  local pids i
  pids="$(live_own $SPID $KIDS $(desc "$SPID"))"
  if [ -n "$pids" ] && [ "$GOT_SIG" != 1 ]; then kill -TERM $pids 2>/dev/null || true; fi
  for i in $(seq 1 $((${ACC_STOP_GRACE:-60} * 5))); do
    pids="$(live_own $pids)"
    [ -z "$pids" ] && break
    sleep 0.2
  done
  pids="$(live_own $pids)"                      # re-checked right before KILL
  [ -z "$pids" ] || kill -KILL $pids 2>/dev/null || true
  wait "$SPID" 2>/dev/null || true              # reap the leader (dead or zombie by now)
}
trap stop_server EXIT
trap 'GOT_SIG=1; exit 143' TERM
trap 'GOT_SIG=1; exit 130' INT
for i in $(seq 1 360); do
  KIDS="$KIDS $(desc "$SPID" | tr '\n' ' ')"   # (audit 2) cumulative: stop_server signals only live own-group PIDs
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "[acc] vLLM died, see $LOG"; tail -30 "$LOG"; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/v1/models" | "$EPY" -I -c "import json,sys
sys.exit(0 if sys.argv[1] in [m.get('id') for m in json.load(sys.stdin).get('data', [])] else 1)" "$NAME" || {
  echo "[acc] the server on port $PORT does not serve $NAME (or never came up): not evaluated" >&2; exit 1; }
KIDS="$(echo $KIDS $(desc "$SPID") | tr ' ' '\n' | sort -u | tr '\n' ' ')"   # engine / worker processes, for stop_server
CA=(); [ -n "${ACC_CONFIG_HASH:-}" ] && CA=(--cache-owner "$ACC_CONFIG_HASH")
ADOPT="${ACC_ADOPT_CACHE:-}"; [ "$ADOPT" = 1 ] && ADOPT="bf16 q0"
for x in $ADOPT; do if [ "$x" = "$NAME" ] && [ -n "${ACC_CONFIG_HASH:-}" ]; then CA+=(--adopt-cache); fi; done
COMMON=(--pool test --endpoint "http://127.0.0.1:$PORT/v1" --model "$NAME" --temperature 0.6 --top-p 0.95 --top-k 20
        --max-tokens 32768 --thinking on --seed 42 --out "$OUT" --timeout "$TIMEOUT"
        --timeout-retries "${ACC_TIMEOUT_RETRIES:-1}" --fail-on-errors
        --max-inflight-seqs $((NGPU * MAXSEQS)) ${CA[@]+"${CA[@]}"})
if [ "$TPAR" = 1 ]; then
  TL="$(echo "$TASKS" | tr -s ' ' '\n' | grep . | paste -sd, -)"
  echo "[acc] $TL (tasks in parallel)"
  "$EPY" -I "$ROOT/eval/run_eval.py" --task "$TL" --tasks-parallel --concurrency $((NGPU * MAXSEQS)) "${COMMON[@]}"
else
  RC=0
  for tn in $TASKS; do
    T="${tn%%:*}"; N="${tn##*:}"
    echo "[acc] $T x $N samples"
    "$EPY" -I "$ROOT/eval/run_eval.py" --task "$T" --n "$N" --concurrency 512 "${COMMON[@]}" || RC=$?
  done
  [ "$RC" = 0 ] || { echo "[acc] some generations failed (exit $RC): rerun to retry them" >&2; exit "$RC"; }
fi
echo "[acc] done: $OUT"
