#!/usr/bin/env bash
# Shared settings of the FW-01 iter-00 scripts (7 × B300 = GPUs 0-6). Sourced by the other scripts, not run alone.
#   FW01_GPUS   GPU ids (default 0,1,2,3,4,5,6)          FW01_MODEL  base model name or path (default qwen3.8-27b)
#   FW01_OUT    outputs (default experiment_records/fw01) RUNS_DIR    Paper B run dirs (default experiment_records)
#   FW01_MOCK=1 laptop test: mock servers / mock generation, eval/.venv python
#   RSI_PYTHON  python to use (default ~/venvs/rsi-gpu/bin/python; mock: eval/.venv/bin/python)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$ROOT"
GPUS="${FW01_GPUS:-0,1,2,3,4,5,6}"
MODEL="${FW01_MODEL:-qwen3.8-27b}"
OUT="${FW01_OUT:-$ROOT/experiment_records/fw01}"
RUNS_DIR="${RUNS_DIR:-$ROOT/experiment_records}"
SEED=42
PILOT_CFG=plan/configs/run/B_math_r30_nosig.yaml
if [ "${FW01_MOCK:-0}" = 1 ]; then
  PY="${RSI_PYTHON:-$ROOT/eval/.venv/bin/python}"; MFLAG=(--mock)
else
  PY="${RSI_PYTHON:-$HOME/venvs/rsi-gpu/bin/python}"; MFLAG=()
fi
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
mkdir -p "$OUT/logs"
# grader preflight (audit-02 #1): the interpreter that grades must import math_verify and pass the gold cases before
# any server starts; FW01_SKIP_GRADER_CHECK=1 skips it (only for scripts that do not grade)
if [ "${FW01_SKIP_GRADER_CHECK:-0}" != 1 ] && [ -z "${FW01_GRADER_CHECKED:-}" ]; then
  "$PY" -I fw01/grader_check.py > "$OUT/logs/grader_check.json" 2>&1 || { echo "grader preflight failed: $OUT/logs/grader_check.json" >&2; cat "$OUT/logs/grader_check.json" >&2; exit 3; }
  export FW01_GRADER_CHECKED=1
fi
[ -f "$OUT/gpu_hours.tsv" ] || printf "label\tseconds\tgpus\tgpu_hours\tfinished_utc\texit\tmock\n" > "$OUT/gpu_hours.tsv"

# timed LABEL CMD ...: run CMD, append its wall time × GPUs to $OUT/gpu_hours.tsv (failed runs too; mock runs are
# marked in the last column and are not GPU time), keep its exit code
timed() {
  local label="$1"; shift
  local t0 t1 rc=0
  t0=$(date +%s)
  "$@" || rc=$?
  t1=$(date +%s)
  awk -v l="$label" -v s="$((t1 - t0))" -v g="$NGPU" -v d="$(date -u +%FT%TZ)" -v r="$rc" -v m="${FW01_MOCK:-0}" \
    'BEGIN { printf "%s\t%d\t%d\t%.2f\t%s\t%d\t%d\n", l, s, g, s * g / 3600, d, r, m }' >> "$OUT/gpu_hours.tsv"
  return $rc
}

# session launch of one Paper B sessions-only run (foreground; resumable with the same run id)
sessions() {
  local rid="$1"; shift
  ./run_rsi.sh --paper B --domain math --gens 1 --model "$MODEL" --seed "$SEED" --gpus "$GPUS" --run-id "$rid" \
    --runs-dir "$RUNS_DIR" --config "$PILOT_CFG" "$@" --set hardware=b300 ${MFLAG[@]+"${MFLAG[@]}"}
}

roles() { "$PY" -I fw01/splits.py --check >/dev/null && "$PY" -I fw01/splits.py --export fw01/data/roles >/dev/null; }
