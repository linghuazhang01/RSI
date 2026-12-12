#!/usr/bin/env bash
# Shared settings of the rchain scripts (recursive self-write chain at a fixed 32k budget; scripts/rse/RUNBOOK_rchain.md).
# Sourced.
#   RSE_RCHAIN_DOMAIN   math | code (required): the domain of this chain
#   RSE_RCHAIN_OUT      the chain dir (default experiment_records/rse_rchain/<domain>/<model key>, e.g. .../math/qwen35-9b)
#   RSE_GPUS            physical nvidia-smi indices (default 0,1,2,3,4,5,6,7 = 8 x H800); keep it identical for every
#                       command of a chain (a scoring stage's item -> replica layout is frozen)
#   RSE_RCHAIN_SESSION_GPUS / RSE_RCHAIN_PROBE_GPUS  split of the session phase (default first 5 / last 3 of RSE_GPUS)
#   RSE_RCHAIN_SESSION_VLLM_GIB  vLLM memory per session replica (default 38 GiB with the tools on the replicas, 60
#                       with RSE_RCHAIN_TOOLS_ON=train; UNMEASURED; the plan is printed and checked at prepare)
#   method switches, locked at prepare (RUNBOOK_rchain.md section 0): RSE_RCHAIN_PROBE on|off,
#                       RSE_RCHAIN_EXPERIENCE notes|raw (RSE_RCHAIN_HISTORY attr|raw: deprecated alias),
#                       RSE_RCHAIN_LENGTH_FILTER off|on, RSE_RCHAIN_SEEDS off|gen1|all, RSE_RCHAIN_PRIOR off|on,
#                       RSE_RCHAIN_BASELINE off|on, RSE_RCHAIN_GATE_RANDOMS off|on
#   fork (rchain_fork.sh): RSE_RCHAIN_FORK_ARMS, RSE_RCHAIN_FORK_CONTINUE, RSE_RCHAIN_FORK_GATE_RANDOMS
#   RSE_RCHAIN_BENCH_GENS on|off (rchain_bench.sh)   RSE_RCHAIN_PRUNE=1 (cli.py prune deletes superseded checkpoints)
#   RSE_B32_CONCURRENCY explicit requests per replica at 32k (default: the b32 plan, math 40 / code 36; required on
#                       another card than the 79.6 GiB H800), recorded at prepare
#   RSE_MOCK=1          laptop path (mock generation, no GPU)    RSE_DRY_RUN=1  estimates, stop before the first GPU step
#   RSE_RCHAIN_MOCK_*   laptop-only switches (refused unless RSE_MOCK=1)
# One rchain script at a time per chain dir: the exclusive lock dir $OUT/.rchain_lock (exit 6 when busy; a stale one
# from a killed run: remove it after checking that no rchain process is alive).
set -euo pipefail
_rc_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd "$_rc_here/../.." && pwd -P)"
cd "$ROOT"
case "${RSE_RCHAIN_DOMAIN:-}" in
  math|code) ;;
  *) echo "[rchain] RSE_RCHAIN_DOMAIN must be math or code (got '${RSE_RCHAIN_DOMAIN:-}')" >&2; exit 3 ;;
esac
if [ "${RSE_MOCK:-0}" != 1 ]; then
  for v in $(compgen -e | grep -E '^(RSE_RCHAIN_MOCK_|RSE_B32_MOCK_|RSE_I2_MOCK_|RSE_LCB_MOCK_)' || true); do
    echo "[rchain] $v is set but RSE_MOCK is not 1: laptop-only switch (unset it)" >&2; exit 3
  done
fi
export RSE_MODEL="${RSE_MODEL:-qwen3.5-9b}"
export FW01_MODEL="$RSE_MODEL"
export RSI_GDN_PREFILL_BACKEND="${RSI_GDN_PREFILL_BACKEND:-triton}"
unset FW01_BUDGET
export RSE_GPUS="${RSE_GPUS:-0,1,2,3,4,5,6,7}"
GPUS="$RSE_GPUS"
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
MKEY="${RSE_MODEL//./}"
OUT="${RSE_RCHAIN_OUT:-$ROOT/experiment_records/rse_rchain/$RSE_RCHAIN_DOMAIN/$MKEY}"
export RSE_RCHAIN_OUT="$OUT"
export RSE_ITEMS_DIR="${RSE_ITEMS_DIR:-$ROOT/experiment_records/rse_items}"
if [ "${RSE_MOCK:-0}" = 1 ]; then
  PY="${RSI_PYTHON:-$ROOT/eval/.venv/bin/python}"; MFLAG=(--mock)
else
  PY="${RSI_PYTHON:-$HOME/venvs/rsi-gpu/bin/python}"; MFLAG=()
fi
mkdir -p "$OUT"
# exclusive per-chain lock, taken before anything is written into $OUT
if ! mkdir "$OUT/.rchain_lock" 2>/dev/null; then
  echo "[rchain] $OUT/.rchain_lock exists: another rchain script is running on this chain (or a killed one left it:" \
       "check, then remove)" >&2; exit 6
fi
echo "$$ $(basename "$0") $(date -u +%FT%TZ)" > "$OUT/.rchain_lock/owner"
trap 'rm -rf "$OUT/.rchain_lock"' EXIT
mkdir -p "$OUT/logs"
if [ "${RSE_MOCK:-0}" != 1 ]; then
  RES="$("$PY" -I rse/cli.py resolve-model --model "$RSE_MODEL" ${RSE_TOKENIZER:+--tokenizer "$RSE_TOKENIZER"})" \
    || { echo "[rchain] cannot resolve the checkpoint / tokenizer of $RSE_MODEL" >&2; exit 3; }
  RSE_TOKENIZER="$(sed -n 1p <<< "$RES")"; RSE_TOKENIZER_SHA="$(sed -n 2p <<< "$RES")"
  export RSE_TOKENIZER RSE_TOKENIZER_SHA
  if [ "$RSE_RCHAIN_DOMAIN" = math ] && [ -z "${RSE_GRADER_CHECKED:-}" ]; then
    "$PY" -I fw01/grader_check.py > "$OUT/logs/grader_check.json" 2>&1 \
      || { echo "[rchain] math grader preflight failed: $OUT/logs/grader_check.json" >&2; exit 3; }
    export RSE_GRADER_CHECKED=1
  fi
fi
[ -f "$OUT/gpu_hours.tsv" ] || printf "label\tseconds\tgpus\tgpu_hours\tfinished_utc\texit\tmock\tgdn_backend\n" \
  > "$OUT/gpu_hours.tsv"
RC=("$PY" -I rse/rchain/cli.py)
RARGS=(--domain "$RSE_RCHAIN_DOMAIN" --chain-dir "$OUT" ${MFLAG[@]+"${MFLAG[@]}"})
GARGS=("${RARGS[@]}" --gpus "$GPUS")

# gpu_point WHAT: RSE_DRY_RUN=1 stops here (exit 0), after the caller printed its estimates
gpu_point() {
  if [ "${RSE_DRY_RUN:-0}" = 1 ]; then echo "[rchain] dry run: stopping before $1 (first GPU step)"; exit 0; fi
}

# gpu_preflight WHAT: real runs, before a GPU step: nvidia-smi present and every GPU of RSE_GPUS listed (exit 9)
gpu_preflight() {
  [ "${RSE_MOCK:-0}" = 1 ] && return 0
  command -v nvidia-smi > /dev/null || { echo "[rchain] nvidia-smi not found: $1 needs the GPU server" >&2; exit 9; }
  local q g
  q="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>&1)" \
    || { echo "[rchain] nvidia-smi failed before $1: $q" >&2; exit 9; }
  for g in ${GPUS//,/ }; do
    awk -F', *' -v g="$g" '$1 == g { f = 1 } END { exit !f }' <<< "$q" \
      || { echo "[rchain] GPU $g of RSE_GPUS=$GPUS is not listed by nvidia-smi" >&2; exit 9; }
  done
}

# timed LABEL CMD ...: wall time x GPUs appended to $OUT/gpu_hours.tsv (TIMED_GPUS=n charges n GPUs)
timed() {
  local label="$1"; shift
  local t0 t1 rc=0 g="${TIMED_GPUS:-$NGPU}"
  t0=$(date +%s); "$@" || rc=$?; t1=$(date +%s)
  awk -v l="$label" -v s="$((t1 - t0))" -v g="$g" -v d="$(date -u +%FT%TZ)" -v r="$rc" -v m="${RSE_MOCK:-0}" \
    -v b="$RSI_GDN_PREFILL_BACKEND" \
    'BEGIN { printf "%s\t%d\t%d\t%.2f\t%s\t%d\t%d\t%s\n", l, s, g, s * g / 3600, d, r, m, b }' >> "$OUT/gpu_hours.tsv"
  return $rc
}

# step NAME CMD ...: one CLI step with its log; a failing step exits with the step's code
step() {
  local name="$1"; shift
  local rc=0
  "$@" > "$OUT/logs/$name.log" 2>&1 || rc=$?
  tail -3 "$OUT/logs/$name.log"
  if [ "$rc" != 0 ]; then echo "[rchain] step $name failed (exit $rc): $OUT/logs/$name.log" >&2; exit "$rc"; fi
}

require_chain() {
  [ -f "$OUT/run_lock.json" ] || { echo "[rchain] $OUT/run_lock.json missing: run scripts/rse/rchain_00_prepare.sh" \
    "first" >&2; exit 4; }
}
echo "[rchain] domain $RSE_RCHAIN_DOMAIN, chain dir $OUT$([ "${RSE_MOCK:-0}" = 1 ] && echo ' (MOCK)')"
