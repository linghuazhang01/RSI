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

# ---- 2026-12-03: Paper A submission experiments (run_report_sets / run_blind / run_method / run_w3 / run_ablation /
# run_search / run_final / run_accuracy). RUNS = where run directories live; MOCK=1 = laptop test (launch.sh --mock).
RUNS="${RSI_RUNS_DIR:-experiment_records}"
HW="${HW:-h20}"
MAIN_CFG="${MAIN_CFG:-plan/configs/run/A_math_kl_8x1_g5_frozen_packed.yaml}"
REPORT_CFG="plan/configs/run/A_report_sets.yaml"
RID_PREFIX="A_math_s42_single_simple"
N_CFG=(plan/configs/run/A_math_kl_8x1_g5_neutral.yaml plan/configs/run/A_math_kl_8x1_g5_neutral_s2.yaml
       plan/configs/run/A_math_kl_8x1_g5_neutral_s3.yaml)
N_TAG=(kl_8x1_g5_neutral kl_8x1_g5_neutral_s2 kl_8x1_g5_neutral_s3)
# (2026-12-07) VER=fix1: the corrected version (plan/configs/run/A_math_fix1.yaml). Its config is appended last and
# every run tag gets the suffix _fix1, so the registered runs (VER unset) are neither resumed nor overwritten.
VER="${VER:-}"
VER_SUF=""; VER_CFG=()
if [ -n "$VER" ]; then
  VER_SUF="_$VER"; VER_CFG=("plan/configs/run/A_math_$VER.yaml")
  [ -f "${VER_CFG[0]}" ] || { echo "VER=$VER: ${VER_CFG[0]} not found" >&2; exit 1; }
fi
method_run() { echo "$RUNS/${RID_PREFIX}_${N_TAG[$(($1 - 1))]}${VER_SUF}"; }   # method run k (1..3) directory
w3_run() { echo "$RUNS/${RID_PREFIX}_kl_8x1_g5_w3_n$1${VER_SUF}"; }   # (2026-12-09) W3 run k, as run_w3.sh names it
# (2026-12-09) run_done <dir> <gen>: generation <gen> finished = its incumbent.json AND the mark genNN/done in
# state.json (run.py writes incumbent.json at the gate, before export, report scoring and the done mark)
run_done() {
  local g; g="$(printf %02d "$2")"
  [ -f "$1/gen_$g/incumbent.json" ] && [ -f "$1/state.json" ] || return 1
  "$PY" -I -c "import json,sys; sys.exit(0 if 'gen%s/done' % sys.argv[2] in json.load(open(sys.argv[1])) else 1)" \
    "$1/state.json" "$g"
}

need_report_sets() {
  local d="${1:-$R}"
  for s in heldout_math ood_code ood_instruction_following; do
    [ -f "$d/report_sets/$s/traces.json" ] && [ -f "$d/report_sets/$s/ref.jsonl" ] || \
      die "missing $d/report_sets/$s (run edit_code/extra/run_report_sets.sh first)"
  done
}

# launch_and_wait <tag> <gens> <config...>: one Paper A run via launch.sh (its usual background process), then wait
# for it to exit; fails if the run did not finish its generations.
launch_and_wait() {
  local tag="$1" gens="$2"; shift 2
  local rid="${RID_PREFIX}_${tag}" cfgs=() extra=()
  for c in "$@"; do cfgs+=(--config "$c"); done
  [ "${MOCK:-0}" = 1 ] && extra+=(--mock --skip-checks)
  ./launch.sh --hw "$HW" --paper A --domains math --gens "$gens" --gpus "$GPUS" "${cfgs[@]}" --tag "$tag" \
    ${extra[@]+"${extra[@]}"}
  local pidf
  pidf="$(ls -t experiment_records/_launch/*/"$rid".pid 2>/dev/null | head -1 || true)"
  [ -n "$pidf" ] || die "no pid file for $rid"
  say "waiting for $rid (pid $(cat "$pidf"); log ${pidf%.pid}.log)"
  while kill -0 "$(cat "$pidf")" 2>/dev/null; do sleep "${POLL:-30}"; done
  "$PY" -I -c "import json,sys; st=json.load(open('$RUNS/$rid/state.json'))
sys.exit(0 if 'gen%02d/done' % $gens in st or 'stopped' in st else 1)" || \
    die "$rid did not finish (see ${pidf%.pid}.log)"
  say "$rid finished"
}
