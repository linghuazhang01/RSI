# Shared settings of run_e0.sh / run_e1.sh / run_e2.sh (sourced, not run). Override any of them in the environment:
#   PY    python of the vLLM env              (default ~/venvs/rsi-gpu/bin/python)
#   R     the finished Paper A run            (default experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed)
#   GPUS  GPUs for KL evaluations, all of them (default 0,1,2,3,4,5,6,7)
#   NO_GPU_CHECK=1  skip the "GPUs are idle" check (mock tests on a laptop)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$ROOT"
PY="${PY:-$HOME/venvs/rsi-gpu/bin/python}"
R="${R:-experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
X="$R/extra"

die() { echo "[$(basename "$0")] ERROR: $*" >&2; exit 1; }
say() { echo "[$(basename "$0")] $(date +%H:%M:%S) $*"; }

need_run() {
  [ -x "$PY" ] || die "python not found: $PY (set PY=<python of the vLLM env>)"
  [ -f "$R/run_config.yaml" ] && [ -f "$R/state.json" ] || die "$R is not a Paper A run (set R=...)"
  for f in "$R/baseline/budget.json" "$R/baseline/q0/record.json" "$R/baseline/kl_gate/traces.json" \
           "$R/baseline/kl_gate/ref.jsonl" "$R/prep/spec.json"; do
    [ -e "$f" ] || die "missing $f"
  done
}

need_idle_gpus() {
  [ "${NO_GPU_CHECK:-0}" = 1 ] && return 0
  command -v nvidia-smi > /dev/null || die "nvidia-smi not found"
  local busy
  busy=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep -c . || true)
  [ "$busy" -eq 0 ] || { nvidia-smi; die "$busy process(es) on the GPUs: stop them first (this script needs all of $GPUS)"; }
}
