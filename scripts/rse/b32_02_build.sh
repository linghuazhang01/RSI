#!/usr/bin/env bash
# b32 construction (rse/b32/build.py; runbook scripts/rse/RUNBOOK_b32.md): T1 / C1 + matched randoms from the S samples
# of RSE_B32_DOMAIN (code: T_S, TACO-Verified; math: E_a minus the known defective gold answers) ONLY.
# After b32_01_health.sh (the health gate passed or was overridden, and H / V are frozen).
#   RSE_B32_S_EXTRA=1  first run s-extra: 4 more zero-adapter samples per S item ('zS', blocks 2-3, cap 32,768, token
#                      ids kept); needed when build stopped with exit 7 (fewer than 20 mixed S items). Its estimate
#                      line is printed first.
#   build              T1 trains on the first GPU of $RSE_GPUS (one 80 GiB card at 32k; RSE_B32_T1_GPUS=2 is the
#                      fallback when its preflight runs out of memory), C1 shards over the other GPUs (one replica
#                      each; RSE_LCB_C1_GPUS_PER_REPLICA=2 is C1's fallback); RSE_LCB_BUILD_SERIAL=1 builds T1 then C1.
#                      Charged all GPUs. Exit 7 = fewer than 20 mixed S items and no s_extra: nothing was built, rerun
#                      with RSE_B32_S_EXTRA=1.
# RSE_DRY_RUN=1 prints the estimates and stops before the first GPU step. Resumable: a complete s_extra is not redone,
# build keeps finished candidates (their records re-checked) and returns a verified candidates.json.
set -euo pipefail
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# b32_common.sh: the domain check (exit 3), OUT, PY, MFLAG, GPUS, B32 / BARGS, the per-run-dir lock ($OUT/.i2_lock),
# step / timed / gpu_point / require_done / lcb_gpu_preflight, and cd to the repo root
source "$_here/b32_common.sh"
require_done health_gate headroom_freeze
# a complete build (build/candidates.json verified by build-state) has no GPU work left: build returns the verified
# record and a complete s_extra is only reported, so the GPU preflights are skipped (another job may hold the GPUs)
_built=0
if [ -f "$OUT/build/candidates.json" ] && "${B32[@]}" build-state "${BARGS[@]}" > /dev/null 2>&1; then
  _built=1
  echo "[b32] build is complete (build/candidates.json verified): GPU preflight skipped"
fi
# both estimates BEFORE the first dry-run stop (RSE_DRY_RUN=1 RSE_B32_S_EXTRA=1 stops before the s_extra sampling)
if [ "${RSE_B32_S_EXTRA:-0}" = 1 ]; then
  "${B32[@]}" estimate-s-extra "${BARGS[@]}" || true
fi
"${B32[@]}" estimate-build "${BARGS[@]}" || true
if [ "${RSE_B32_S_EXTRA:-0}" = 1 ]; then
  [ "$_built" = 1 ] || lcb_gpu_preflight "the extra S sampling"
  gpu_point "the extra S sampling"
  step s_extra timed s_extra "${B32[@]}" s-extra "${BARGS[@]}"
fi
[ "$_built" = 1 ] || lcb_gpu_preflight "the candidate builds"
gpu_point "the candidate builds"
# the build step only: expandable allocator segments limit fragmentation across texts of different lengths
# (allocator behaviour only; the numbers do not change). A value already set by the user is kept.
rc=0
( export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  step build timed build "${B32[@]}" build "${BARGS[@]}" ) || rc=$?
if [ "$rc" = 7 ]; then
  echo "[b32] build stopped: fewer than 20 mixed S items and no extra sampling; nothing was built." >&2
  echo "[b32] rerun with RSE_B32_S_EXTRA=1: RSE_B32_DOMAIN=$RSE_B32_DOMAIN RSE_B32_S_EXTRA=1 bash scripts/rse/b32_02_build.sh" >&2
  exit 7
fi
[ "$rc" = 0 ] || exit "$rc"
echo "[b32] build state: $("${B32[@]}" build-state "${BARGS[@]}")"
