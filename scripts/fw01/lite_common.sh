#!/usr/bin/env bash
# Shared settings of the FW-01 lite scripts (02_experiment_plan_lite.md). Sourced, not run alone.
#   FW01_MODEL  qwen3-8b (default) | qwen3-4b      (qwen3.8-27b keeps the iter-00 scripts)
#   FW01_OUT    default experiment_records/fw01_lite/<model>
#   FW01_GPUS, RUNS_DIR, FW01_MOCK, RSI_PYTHON as in common.sh
_LITE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export FW01_MODEL="${FW01_MODEL:-qwen3-8b}"
_LITE_PY="${RSI_PYTHON:-}"
if [ -z "$_LITE_PY" ]; then
  if [ "${FW01_MOCK:-0}" = 1 ]; then _LITE_PY="$_LITE_ROOT/eval/.venv/bin/python"; else _LITE_PY="$HOME/venvs/rsi-gpu/bin/python"; fi
fi
MKEY="$(cd "$_LITE_ROOT" && FW01_BUDGET= "$_LITE_PY" -I fw01/profile.py --key)" || exit 1
case "$MKEY" in qwen3.8-27b) echo "FW-01 lite is for the small models (FW01_MODEL=qwen3-8b | qwen3-4b); 27B uses the iter-00 scripts"; exit 1 ;; esac
export FW01_OUT="${FW01_OUT:-$_LITE_ROOT/experiment_records/fw01_lite/$MKEY}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
BUDGET="$OUT/s0/budget.json"
if [ -f "$BUDGET" ]; then export FW01_BUDGET="$BUDGET"; else unset FW01_BUDGET; fi
RID="B_math_s42_fw01lite_${MKEY//./}"

# lite_sessions RUN_ID ARGS...: a Paper B sessions-only launch with the model's context and the screen at T
lite_sessions() {
  local rid="$1"; shift
  local sets=() line
  while IFS= read -r line; do [ -n "$line" ] && sets+=(--set "$line"); done < <("$PY" -I fw01/profile.py --session-sets)
  sessions "$rid" "$@" ${sets[@]+"${sets[@]}"}
}
