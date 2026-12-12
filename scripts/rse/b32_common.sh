#!/usr/bin/env bash
# Shared settings of the b32 scripts (fixed 32k-token budget, code + math; scripts/rse/RUNBOOK_b32.md). Sourced.
#   RSE_B32_DOMAIN   code | math (required): the domain of this run dir
#   RSE_B32_OUT      the run dir (default experiment_records/rse_b32/<domain>/<model key>, e.g. .../code/qwen35-9b);
#                    one dir per (domain, generation)
#   RSE_GPUS         physical nvidia-smi indices, one vLLM replica each (default 0,1,2,3,4,5,6,7 = 8 x H800); keep it
#                    identical for every step of a run dir (a scoring stage's item -> replica layout is frozen)
#   RSE_B32_CONCURRENCY / RSE_B32_CONCURRENCY_64K  explicit requests per replica at 32k / 64k, recorded at prepare
#                    (default: the a-priori plan, code 36 / math 40 at 32k, 16 at 64k; required on another card size)
#   RSE_MOCK=1       laptop path (mock generation, no GPU)       RSE_DRY_RUN=1  estimates, stop before the first GPU step
#   RSE_B32_MOCK_*   laptop-only switches (refused unless RSE_MOCK=1)
# Reuses lcb_common.sh (and through it i2_common.sh): the exclusive per-run-dir lock $OUT/.i2_lock (exit 6 when busy),
# step / timed / gpu_point / require_done / step_once / lcb_gpu_preflight, PY / MFLAG / GPUS / NGPU / N_BOOT, model +
# tokenizer resolution (real runs), gpu_hours.tsv. Math runs (real) also run the math grader preflight once; they skip
# lcb_common.sh's RSE_LCB_GRADE_PROCS warning and LCB split verification (_lcb_code_checks=0).
_b32_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
_b32_root="$(cd "$_b32_here/../.." && pwd -P)"
case "${RSE_B32_DOMAIN:-}" in
  code|math) ;;
  *) echo "[b32] RSE_B32_DOMAIN must be code or math (got '${RSE_B32_DOMAIN:-}')" >&2; exit 3 ;;
esac
if [ "${RSE_MOCK:-0}" != 1 ]; then
  for v in $(compgen -e | grep -E '^RSE_B32_MOCK_' || true); do
    echo "[b32] $v is set but RSE_MOCK is not 1: laptop-only switch (unset it)" >&2; exit 3
  done
fi
_b32_m="${RSE_MODEL:-qwen3.5-9b}"
OUT="${RSE_B32_OUT:-$_b32_root/experiment_records/rse_b32/$RSE_B32_DOMAIN/${_b32_m//./}}"
export RSE_B32_OUT="$OUT"
export RSE_LCB_OUT="$OUT"
# math never grades LiveCodeBench: no RSE_LCB_GRADE_PROCS warning, no LCB split verification (lcb_common.sh)
if [ "$RSE_B32_DOMAIN" = code ]; then _lcb_code_checks=1; else _lcb_code_checks=0; fi
source "$_b32_here/lcb_common.sh"
cd "$_b32_root"
if [ "$RSE_B32_DOMAIN" = math ] && [ "${RSE_MOCK:-0}" != 1 ]; then
  step_once math_grader_check "$PY" -I fw01/grader_check.py
fi
B32=("$PY" -I rse/b32/cli.py)
BARGS=(--domain "$RSE_B32_DOMAIN" --run-dir "$OUT" --gpus "$GPUS" ${MFLAG[@]+"${MFLAG[@]}"})
echo "[b32] domain $RSE_B32_DOMAIN, run dir $OUT$([ "${RSE_MOCK:-0}" = 1 ] && echo ' (MOCK)')"
