#!/usr/bin/env bash
# Shared settings of the iter-0 scripts (research-plan/iter-0/plan.md; 7 x B300 = GPUs 0-6). Sourced, not run alone.
#   RSE_MODEL   qwen3.5-9b (default, plan §1.1) | qwen3.8-27b          RSE_GPUS  default 0,1,2,3,4,5,6
#   RSE_OUT     default experiment_records/rse_iter0/<model>           RSE_MOCK=1  laptop test (mock servers / generation)
#   RSE_N_BOOT  bootstrap replicates (default 2000)                    RSI_PYTHON  python (default ~/venvs/rsi-gpu/bin/python;
#                                                                                  mock: eval/.venv/bin/python)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$ROOT"
export RSE_MODEL="${RSE_MODEL:-qwen3.5-9b}"
export FW01_MODEL="$RSE_MODEL"
unset FW01_BUDGET
GPUS="${RSE_GPUS:-0,1,2,3,4,5,6}"
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
MKEY="${RSE_MODEL//./}"
OUT="${RSE_OUT:-$ROOT/experiment_records/rse_iter0/$MKEY}"
RUNS="$OUT/runs"
N_BOOT="${RSE_N_BOOT:-2000}"
SEED=42
PILOT_CFG=plan/configs/run/B_math_r30_nosig.yaml
if [ "${RSE_MOCK:-0}" = 1 ]; then
  PY="${RSI_PYTHON:-$ROOT/eval/.venv/bin/python}"; MFLAG=(--mock)
else
  PY="${RSI_PYTHON:-$HOME/venvs/rsi-gpu/bin/python}"; MFLAG=()
fi
mkdir -p "$OUT/logs" "$RUNS"
CLI=("$PY" -I rse/cli.py)
# grader preflight (fw01/grader_check.py): the grading interpreter must import math_verify and pass the gold cases
if [ "${RSE_SKIP_GRADER_CHECK:-0}" != 1 ] && [ -z "${RSE_GRADER_CHECKED:-}" ]; then
  "$PY" -I fw01/grader_check.py > "$OUT/logs/grader_check.json" 2>&1 || { echo "grader preflight failed: $OUT/logs/grader_check.json" >&2; exit 3; }
  export RSE_GRADER_CHECKED=1
fi
"${CLI[@]}" sets --check > "$OUT/logs/sets_check.txt" || { echo "[rse] problem sets do not match rse/data/sets_v1.json" >&2; exit 3; }
[ -f "$OUT/gpu_hours.tsv" ] || printf "label\tseconds\tgpus\tgpu_hours\tfinished_utc\texit\tmock\n" > "$OUT/gpu_hours.tsv"

# timed LABEL CMD ...: wall time x GPUs appended to $OUT/gpu_hours.tsv (mock runs marked in the last column)
timed() {
  local label="$1"; shift
  local t0 t1 rc=0
  t0=$(date +%s); "$@" || rc=$?; t1=$(date +%s)
  awk -v l="$label" -v s="$((t1 - t0))" -v g="$NGPU" -v d="$(date -u +%FT%TZ)" -v r="$rc" -v m="${RSE_MOCK:-0}" \
    'BEGIN { printf "%s\t%d\t%d\t%.2f\t%s\t%d\t%d\n", l, s, g, s * g / 3600, d, r, m }' >> "$OUT/gpu_hours.tsv"
  return $rc
}

# sessions RUN_ID STAGE THREADS [--set k=v ...]: one Paper B sessions-only launch of iter-0 (resumable by run id)
sessions() {
  local rid="$1" stage="$2" threads="$3"; shift 3
  local sets=() line
  while IFS= read -r line; do [ -n "$line" ] && sets+=(--set "$line"); done < <("$PY" -I fw01/profile.py --session-sets)
  ./run_rsi.sh --paper B --domain math --gens 1 --model "$RSE_MODEL" --seed "$SEED" --gpus "$GPUS" --run-id "$rid" \
    --runs-dir "$RUNS" --config "$PILOT_CFG" --config rse/configs/sessions.yaml \
    --set "rse.stage=$stage" --set "search.threads=$threads" --set "search.max_candidates=$threads" \
    --set "mock_overrides.search.threads=$threads" --set "mock_overrides.search.max_candidates=$threads" \
    ${sets[@]+"${sets[@]}"} "$@" --set hardware=b300 ${MFLAG[@]+"${MFLAG[@]}"}
}

# experience_sets DIR: fills EXP_SETS with the --set overrides that point the main arms at the experience in DIR
experience_sets() {
  local e="$1"
  EXP_SETS=(--set 'rse.arms=["raw-native","attr"]'
            --set "rse.history_dir.raw-native=$e/raw-native" --set "rse.history_dir.attr=$e/attr"
            --set "rse.experience.raw-native=$e/raw-native.txt" --set "rse.experience.attr=$e/attr.txt")
}

collect_once() {   # collect_once OUT_DIR EVAL_SET RUN...: skipped when OUT_DIR/candidates.json exists (RSE_RECOLLECT=1 forces)
  local out="$1" es="$2"; shift 2
  if [ -f "$out/candidates.json" ] && [ "${RSE_RECOLLECT:-0}" != 1 ]; then echo "[rse] $out/candidates.json exists (kept)"; return 0; fi
  "${CLI[@]}" collect --runs "$@" --out "$out" --eval-set "$es" ${MFLAG[@]+"${MFLAG[@]}"}
}

require_smoke() {
  [ "${RSE_SKIP_SMOKE_CHECK:-0}" = 1 ] && return 0
  "$PY" -I -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") else 1)' "$OUT/smoke/report/smoke_report.json" \
    || { echo "[rse] smoke not passed ($OUT/smoke/report/smoke_report.md); fix the engineering problem first" >&2; exit 4; }
}
