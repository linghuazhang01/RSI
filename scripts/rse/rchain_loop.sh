#!/usr/bin/env bash
# rchain: generations 1..5 until the stop rule (5 generations done, 2 consecutive empty generations, or no fold left).
# Each generation runs scripts/rse/rchain_gen.sh (resumable); the loop ends with exit 0 when the stop rule holds and
# stops with the generation's exit code on any failure (rerun this script to resume).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
while true; do
  rc=0
  bash "$here/rchain_gen.sh" || rc=$?
  if [ "$rc" = 8 ]; then echo "[rchain] loop finished: the stop rule holds"; exit 0; fi
  if [ "$rc" != 0 ]; then echo "[rchain] loop stopped: rchain_gen.sh exit $rc" >&2; exit "$rc"; fi
  if [ "${RSE_DRY_RUN:-0}" = 1 ]; then echo "[rchain] dry run: one generation estimated, loop not continued"; exit 0; fi
done
