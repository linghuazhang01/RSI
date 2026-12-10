#!/usr/bin/env bash
# Shared settings of the iter-2 v3 LiveCodeBench scripts (lcb_0*.sh; research-plan/iter-2/plan-v3-livecodebench.md).
# Sourced. Reuses i2_common.sh (per-run-dir lock, step / timed / gpu_point / require_done, OUT / PY / MFLAG / GPUS /
# NGPU / N_BOOT, model + tokenizer resolution, gpu_hours.tsv ledger) with:
#   RSE_LCB_OUT        the run dir (default experiment_records/rse_lcb/<model>) -> OUT
#   RSE_LCB_ITEMS_DIR  LCB item files (default experiment_records/rse_lcb_items; rse/lcb/cli.py export-items)
#   RSE_LCB_RAW_DIR    raw LiveCodeBench files (default data/raw/livecodebench, or next to data/processed's target)
#   RSE_LCB_SANDBOX    grader sandbox: docker (default, real runs) | local (explicit opt-in) ; mock runs use fake
#   RSE_LCB_GRADE_PROCS  grading worker processes (default min(48, cpu_count / 2))
#   RSE_LCB_CONCURRENCY  requests in flight per replica (default 64, lowered by prepare on a card whose KV pool is
#                      too small: rse.lcb.config.serving_plan; recorded in the run lock at prepare, then fixed; the
#                      eval stages may get the health probe's recommendation via cli.py set-eval-concurrency)
#   RSE_LCB_PROBE_S    seconds between vLLM /metrics samples during generation (default 30; 0 = off)
#   RSE_LCB_REVERIFY=1 re-run the once-only step-A checks (raw-file hashes, normalisation check) that a done/ record
#                      says already passed
# The math grader preflight of i2_common.sh is skipped (RSE_GRADER_CHECKED=1): the LCB grader self-check of
# lcb_00_prepare.sh replaces it. i2_common.sh still verifies the (math) sets_v1 files, which costs nothing.
_lcb_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
_lcb_root="$(cd "$_lcb_here/../.." && pwd -P)"
_lcb_m="${RSE_MODEL:-qwen3.5-9b}"
export RSE_LCB_OUT="${RSE_LCB_OUT:-$_lcb_root/experiment_records/rse_lcb/${_lcb_m//./}}"
export RSE_I2_OUT="$RSE_LCB_OUT"
export RSE_GRADER_CHECKED=1
export RSE_LCB_ITEMS_DIR="${RSE_LCB_ITEMS_DIR:-$_lcb_root/experiment_records/rse_lcb_items}"
if [ "${RSE_MOCK:-0}" != 1 ]; then
  for v in $(compgen -e | grep -E '^(RSE_LCB_MOCK_|RSE_LCB_FAKE_DEPS)' || true); do
    echo "[lcb] $v is set but RSE_MOCK is not 1: laptop-only switch (unset it)" >&2; exit 3
  done
  if [ "${RSE_LCB_SANDBOX:-docker}" = fake ]; then echo "[lcb] RSE_LCB_SANDBOX=fake is mock-only" >&2; exit 3; fi
fi
source "$_lcb_here/i2_common.sh"
cd "$_lcb_root"
LCB_CLI=("$PY" -I rse/lcb/cli.py)
LARGS=(--run-dir "$OUT" --gpus "$GPUS" ${MFLAG[@]+"${MFLAG[@]}"})
"${LCB_CLI[@]}" split --verify > "$OUT/logs/lcb_split_verify.json" 2>&1 \
  || { echo "[lcb] rse/data/sets_lcb.json does not verify: $OUT/logs/lcb_split_verify.json" >&2; exit 3; }
# step_once NAME CMD ...: step, skipped when done/NAME.json exists (RSE_LCB_REVERIFY=1 forces it)
step_once() {
  if [ -f "$OUT/done/$1.json" ] && [ "${RSE_LCB_REVERIFY:-0}" != 1 ]; then
    echo "[lcb] $1: passed before ($OUT/done/$1.json; RSE_LCB_REVERIFY=1 re-runs it)"; return 0
  fi
  step "$@"
}
