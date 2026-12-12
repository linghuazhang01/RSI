#!/usr/bin/env bash
# Shared settings of the iter-2 v3 LiveCodeBench scripts (lcb_0*.sh; research-plan/iter-2/plan-v3-livecodebench.md).
# Sourced. Reuses i2_common.sh (per-run-dir lock, step / timed / gpu_point / require_done, OUT / PY / MFLAG / GPUS /
# NGPU / N_BOOT, model + tokenizer resolution, gpu_hours.tsv ledger) with:
#   RSE_LCB_OUT        the run dir (default experiment_records/rse_lcb/<model>) -> OUT
#   RSE_LCB_ITEMS_DIR  LCB item files (default experiment_records/rse_lcb_items; rse/lcb/cli.py export-items)
#   RSE_LCB_RAW_DIR    raw LiveCodeBench files (default data/raw/livecodebench, or next to data/processed's target)
#   RSE_LCB_SANDBOX    grader sandbox: docker (default, real runs) | local (explicit opt-in) ; mock runs use fake
#   RSE_GPUS           physical nvidia-smi indices, one vLLM replica per GPU (default here 0,1,2,3,4,5,6,7 = 8 x H800,
#                      80 GB; exported BEFORE i2_common.sh, whose own default is the old 7-card list). Keep it identical
#                      for every step: a scoring stage's item -> replica layout is frozen for the ordered GPU list.
#   RSE_LCB_GRADE_PROCS  grading worker processes (default min(48, usable CPUs / 2)); part of the grader identity in
#                      the run lock, so PIN it on real runs (a warning is printed when it is unset)
#   RSE_LCB_CONCURRENCY  requests in flight per replica (default 64, lowered by prepare on a card whose KV pool is
#                      too small: rse.lcb.config.serving_plan = 24 on an 80 GB card; recorded in the run lock at
#                      prepare, then fixed: leave it unset, or set exactly the locked value; the eval stages may get
#                      the health probe's recommendation via cli.py set-eval-concurrency)
#   RSE_LCB_T1_GPUS    GPUs the T1 training model is split across in the build (default 2 on cards < 120 GiB, else 1)
#   RSE_LCB_GPU_USED_MAX_MIB  lcb_gpu_preflight: a GPU with more memory already in use is busy (default 2048)
#   RSE_LCB_PROBE_S    seconds between vLLM /metrics samples during generation (default 30; 0 = off)
#   RSE_LCB_REVERIFY=1 re-run the once-only step-A checks (raw-file hashes, normalisation check) that a done/ record
#                      says already passed
# The math grader preflight of i2_common.sh is skipped (RSE_GRADER_CHECKED=1): the LCB grader self-check of
# lcb_00_prepare.sh replaces it. i2_common.sh still verifies the (math) sets_v1 files, which costs nothing.
# _lcb_code_checks (a plain shell variable, never exported): b32_common.sh sets it to 0 for a math run dir, which
# then skips the RSE_LCB_GRADE_PROCS warning and the LCB split verification (math never grades LiveCodeBench). Unset
# (every lcb_0*.sh script) = 1: unchanged behaviour.
_lcb_code_checks="${_lcb_code_checks:-1}"
_lcb_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
_lcb_root="$(cd "$_lcb_here/../.." && pwd -P)"
_lcb_m="${RSE_MODEL:-qwen3.5-9b}"
export RSE_LCB_OUT="${RSE_LCB_OUT:-$_lcb_root/experiment_records/rse_lcb/${_lcb_m//./}}"
export RSE_I2_OUT="$RSE_LCB_OUT"
export RSE_GRADER_CHECKED=1
export RSE_GPUS="${RSE_GPUS:-0,1,2,3,4,5,6,7}"      # 8 x H800 (80 GB); i2_common.sh's own default is 7 cards
export RSE_LCB_ITEMS_DIR="${RSE_LCB_ITEMS_DIR:-$_lcb_root/experiment_records/rse_lcb_items}"
if [ "${RSE_MOCK:-0}" != 1 ]; then
  for v in $(compgen -e | grep -E '^(RSE_LCB_MOCK_|RSE_LCB_FAKE_DEPS)' || true); do
    echo "[lcb] $v is set but RSE_MOCK is not 1: laptop-only switch (unset it)" >&2; exit 3
  done
  if [ "${RSE_LCB_SANDBOX:-docker}" = fake ]; then echo "[lcb] RSE_LCB_SANDBOX=fake is mock-only" >&2; exit 3; fi
  if [ "$_lcb_code_checks" = 1 ] && [ -z "${RSE_LCB_GRADE_PROCS:-}" ]; then
    echo "[lcb] WARNING: RSE_LCB_GRADE_PROCS is not set: the grading pool size is derived from this node's usable" \
         "CPUs and locked in the run lock at prepare; a resume on another node / cpuset then fails. Pin it (e.g. 24)." >&2
  fi
fi
source "$_lcb_here/i2_common.sh"
cd "$_lcb_root"
LCB_CLI=("$PY" -I rse/lcb/cli.py)
LARGS=(--run-dir "$OUT" --gpus "$GPUS" ${MFLAG[@]+"${MFLAG[@]}"})
if [ "$_lcb_code_checks" = 1 ]; then
  "${LCB_CLI[@]}" split --verify > "$OUT/logs/lcb_split_verify.json" 2>&1 \
    || { echo "[lcb] rse/data/sets_lcb.json does not verify: $OUT/logs/lcb_split_verify.json" >&2; exit 3; }
fi
# step_once NAME CMD ...: step, skipped when done/NAME.json exists (RSE_LCB_REVERIFY=1 forces it)
step_once() {
  if [ -f "$OUT/done/$1.json" ] && [ "${RSE_LCB_REVERIFY:-0}" != 1 ]; then
    echo "[lcb] $1: passed before ($OUT/done/$1.json; RSE_LCB_REVERIFY=1 re-runs it)"; return 0
  fi
  step "$@"
}

# lcb_gpu_preflight WHAT: real runs only, called before every GPU step (also in a dry run). Fails in seconds instead
# of minutes into a server launch when: CUDA_VISIBLE_DEVICES remaps the indices (RSE_GPUS are physical nvidia-smi
# indices: the vLLM replicas set CUDA_VISIBLE_DEVICES themselves, the T1 / C1 build uses cuda:<index>); a GPU of
# $RSE_GPUS is missing; or a GPU already holds memory (the replicas ask vLLM for 0.95 of an 80 GB card:
# --rsi-gpu-memory-gib 220 capped at 0.95; T1 / C1 need the whole card too). Prints one line per distinct card model.
lcb_gpu_preflight() {
  [ "${RSE_MOCK:-0}" = 1 ] && return 0
  local what="$1" max="${RSE_LCB_GPU_USED_MAX_MIB:-2048}" q g line used bad=0 ident gl="${GPUS//[[:space:]]/}"
  if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
    ident="0"; for ((g = 1; g < NGPU; g++)); do ident="$ident,$g"; done
    if [ "${CUDA_VISIBLE_DEVICES//[[:space:]]/}" != "$gl" ] || [ "$gl" != "$ident" ]; then
      echo "[lcb] CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' is set and is not the identity list for RSE_GPUS=$GPUS:" \
           "RSE_GPUS are physical nvidia-smi indices. Unset CUDA_VISIBLE_DEVICES and choose the cards with RSE_GPUS." >&2
      exit 3
    fi
  fi
  command -v nvidia-smi > /dev/null || { echo "[lcb] nvidia-smi not found: cannot check the GPUs before $what" >&2; exit 3; }
  q="$(nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits 2>&1)" \
    || { echo "[lcb] nvidia-smi failed before $what: $q" >&2; exit 3; }
  for g in ${gl//,/ }; do
    line="$(awk -F', *' -v g="$g" '$1 == g' <<< "$q")"
    if [ -z "$line" ]; then echo "[lcb] GPU $g of RSE_GPUS=$GPUS is not listed by nvidia-smi" >&2; bad=1; continue; fi
    used="$(awk -F', *' '{ print $4 }' <<< "$line")"; used="${used//[[:space:]]/}"
    if ! [[ "$used" =~ ^[0-9]+$ ]]; then
      echo "[lcb] GPU $g: nvidia-smi gives no memory.used reading ('$used'): cannot tell whether it is idle" >&2; bad=1
    elif [ "$used" -gt "$max" ]; then
      echo "[lcb] GPU $g already has $used MiB in use (> $max MiB): another process holds it" >&2; bad=1
    fi
  done
  if [ "$bad" != 0 ]; then
    echo "[lcb] STOP before $what: free the GPUs of RSE_GPUS=$GPUS (nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory" \
         "--format=csv), or pick other cards with RSE_GPUS (keep the list the same for the whole run)" >&2
    exit 3
  fi
  awk -F', *' -v l=",$gl," 'index(l, "," $1 ",") { n[$2 " (" $3 " MiB)"]++ }
    END { for (k in n) printf "[lcb] GPUs before %s: %d x %s, idle\n", w, n[k], k }' w="$what" <<< "$q"
}
