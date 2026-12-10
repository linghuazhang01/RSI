#!/usr/bin/env bash
# Shared settings of the iter-2 stage-1 scripts (research-plan/iter-2/plan.md §3; 7 x B300 = GPUs 0-6). Sourced.
#   RSE_MODEL     qwen3.5-9b (default)                   RSE_GPUS  default 0,1,2,3,4,5,6 (7 replicas, items spread by shard)
#   RSE_I2_OUT    default experiment_records/rse_iter2/<model>   (the run dir: run_lock.json, guard/, build/, screen/,
#                 finalist.json, hconf/, confirm/, analysis/, gpu_hours.tsv, done/<step>.json, logs/)
#   RSE_I2_ITER1_RUN  the iter-1 run dir on this server (experiment_records/rse_iter1/qwen35-9b): the S baseline file
#                 (T1 / C1 data) and H_t03's LoRA file (F1). Required for real runs (build); F1 fails loudly without it.
#   RSE_I2_HCONF_REVIEW  optional reviewed exclusion list of H_conf items, made from the base selection samples only and
#                 applied by i2_02 BEFORE any confirmation trajectory (rse/i2/exclusions.py format)
#   RSE_I2_CONF   optional JSON override of the confirmation counts / margin (recorded in confirm/counts.json)
#   RSE_ITEMS_DIR per-role item files (default experiment_records/rse_items; built once by rse/cli.py export-items, then
#                 rse/i2/cli.py export-hconf-items adds Hc_pool)
#   RSE_MOCK=1    laptop test (mock servers / generation)      RSE_DRY_RUN=1  stop (exit 0) before the first GPU step
#   RSE_N_BOOT    bootstrap replicates (default 2000)          RSI_PYTHON     python (default ~/venvs/rsi-gpu/bin/python)
# One script at a time per run dir (an exclusive lock dir $OUT/.i2_lock; a stale one from a killed run: remove it after
# checking no i2_*.sh process is alive). Every step is resumable: a complete scoring stage (score_complete.json) is not
# redone, an interrupted one continues its job dirs (fw01.gen resumes by item and block).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$ROOT"
export RSE_MODEL="${RSE_MODEL:-qwen3.5-9b}"
export FW01_MODEL="$RSE_MODEL"
export RSI_GDN_PREFILL_BACKEND="${RSI_GDN_PREFILL_BACKEND:-triton}"
unset FW01_BUDGET
GPUS="${RSE_GPUS:-0,1,2,3,4,5,6}"
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
MKEY="${RSE_MODEL//./}"
OUT="${RSE_I2_OUT:-$ROOT/experiment_records/rse_iter2/$MKEY}"
export RSE_ITEMS_DIR="${RSE_ITEMS_DIR:-$ROOT/experiment_records/rse_items}"
N_BOOT="${RSE_N_BOOT:-2000}"
if [ "${RSE_MOCK:-0}" = 1 ]; then
  PY="${RSI_PYTHON:-$ROOT/eval/.venv/bin/python}"; MFLAG=(--mock)
else
  PY="${RSI_PYTHON:-$HOME/venvs/rsi-gpu/bin/python}"; MFLAG=()
  for v in $(compgen -e | grep -E '^(RSE_SKIP_|RSE_I2_MOCK_)' || true); do
    echo "[i2] $v is set but RSE_MOCK is not 1: laptop-only switch (unset it)" >&2; exit 3
  done
fi
CLI=("$PY" -I rse/cli.py)
I2=("$PY" -I rse/i2/cli.py)
mkdir -p "$OUT"
# exclusive per-run-dir lock (released on exit), taken BEFORE the preflight writes anything into $OUT (logs/,
# gpu_hours.tsv): a second script on a busy run dir exits here without touching the running one's files
if ! mkdir "$OUT/.i2_lock" 2>/dev/null; then
  echo "[i2] $OUT/.i2_lock exists: another i2 script is running on this run dir (or a killed one left it: check, then remove)" >&2; exit 6
fi
echo "$$ $(basename "$0") $(date -u +%FT%TZ)" > "$OUT/.i2_lock/owner"
trap 'rm -rf "$OUT/.i2_lock"' EXIT
mkdir -p "$OUT/logs" "$OUT/done"
if [ "${RSE_MOCK:-0}" != 1 ]; then
  RES="$("${CLI[@]}" resolve-model --model "$RSE_MODEL" ${RSE_TOKENIZER:+--tokenizer "$RSE_TOKENIZER"})" \
    || { echo "[i2] cannot resolve the checkpoint / tokenizer of $RSE_MODEL" >&2; exit 3; }
  RSE_TOKENIZER="$(sed -n 1p <<< "$RES")"; RSE_TOKENIZER_SHA="$(sed -n 2p <<< "$RES")"
  export RSE_TOKENIZER RSE_TOKENIZER_SHA
fi
if [ -z "${RSE_GRADER_CHECKED:-}" ]; then
  "$PY" -I fw01/grader_check.py > "$OUT/logs/grader_check.json" 2>&1 || { echo "[i2] grader preflight failed: $OUT/logs/grader_check.json" >&2; exit 3; }
  export RSE_GRADER_CHECKED=1
fi
"${CLI[@]}" sets --verify > "$OUT/logs/sets_check.txt" || { echo "[i2] problem sets do not match rse/data/sets_v1.json" >&2; exit 3; }
[ -f "$OUT/gpu_hours.tsv" ] || printf "label\tseconds\tgpus\tgpu_hours\tfinished_utc\texit\tmock\tgdn_backend\n" > "$OUT/gpu_hours.tsv"


gpu_point() {
  if [ "${RSE_DRY_RUN:-0}" = 1 ]; then echo "[i2] dry run: stopping before $1 (first GPU / model-weight step)"; exit 0; fi
}

# timed LABEL CMD ...: wall time x GPUs appended to $OUT/gpu_hours.tsv (the stage's own throughput.jsonl has the detail)
# TIMED_GPUS=n timed ...: charge n GPUs instead of all $NGPU (for a step that holds only n GPUs)
timed() {
  local label="$1"; shift
  local t0 t1 rc=0 g="${TIMED_GPUS:-$NGPU}"
  t0=$(date +%s); "$@" || rc=$?; t1=$(date +%s)
  awk -v l="$label" -v s="$((t1 - t0))" -v g="$g" -v d="$(date -u +%FT%TZ)" -v r="$rc" -v m="${RSE_MOCK:-0}" \
    -v b="$RSI_GDN_PREFILL_BACKEND" \
    'BEGIN { printf "%s\t%d\t%d\t%.2f\t%s\t%d\t%d\t%s\n", l, s, g, s * g / 3600, d, r, m, b }' >> "$OUT/gpu_hours.tsv"
  return $rc
}

# step NAME CMD ...: run one CLI step; on success write the completion record done/NAME.json (exit code, time, mode)
step() {
  local name="$1"; shift
  local rc=0
  "$@" > "$OUT/logs/$name.log" 2>&1 || rc=$?
  tail -3 "$OUT/logs/$name.log"
  if [ "$rc" != 0 ]; then echo "[i2] step $name failed (exit $rc): $OUT/logs/$name.log" >&2; exit "$rc"; fi
  printf '{"step": "%s", "finished_utc": "%s", "mock": %s, "log": "logs/%s.log"}\n' "$name" "$(date -u +%FT%TZ)" \
    "$([ "${RSE_MOCK:-0}" = 1 ] && echo true || echo false)" "$name" > "$OUT/done/$name.json"
}

require_done() {   # require_done STEP...: earlier scripts' completion records
  local s
  for s in "$@"; do [ -f "$OUT/done/$s.json" ] || { echo "[i2] step $s has not completed (run its script first)" >&2; exit 4; }; done
}
ARGS=(--run-dir "$OUT" --gpus "$GPUS" --n-boot "$N_BOOT" ${MFLAG[@]+"${MFLAG[@]}"})

# finalist_state: 'finalist' or 'no_finalist' from the VERIFIED finalist record (rse.i2.stage1.finalist: sealed,
# screening record and adapter unchanged); any other outcome stops the script
finalist_state() {
  local st
  st="$("${I2[@]}" finalist-state "${ARGS[@]}" 2> "$OUT/logs/finalist_state.log")" \
    || { echo "[i2] the finalist record does not verify: $OUT/logs/finalist_state.log" >&2; exit 5; }
  echo "$st"
}
