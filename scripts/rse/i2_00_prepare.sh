#!/usr/bin/env bash
# iter-2 stage 1, step 0 (CPU, then ~0.5 GPU-h): Hc_pool item file (once), run lock, guard v3 calibration + stability
# of THIS run (the iter-1 rule, 7 replicas).
source "$(dirname "$0")/i2_common.sh"
if [ "${RSE_MOCK:-0}" != 1 ] && [ ! -f "$RSE_ITEMS_DIR/i2_manifest.json" ]; then
  step export_hconf_items "${I2[@]}" export-hconf-items
fi
step prepare "${I2[@]}" prepare "${ARGS[@]}"
gpu_point "the guard calibration"
step guard timed guard "${I2[@]}" guard "${ARGS[@]}"
