#!/usr/bin/env bash
# iter-2 stage 1, H_conf (plan §3.3): the 1,200 Hc_pool items (fresh seeded draw, disjoint from every used role, the
# sealed list excluded by hash) x base (zero adapter) x 2 samples at 64k (2,400 trajectories, ~10 GPU-h), hard =
# >= 1 W, exclusions by rule (+ RSE_I2_HCONF_REVIEW if given), frozen with its hash. Refused after the confirmation
# stage has started. Needs the verified finalist record first (the finalist is frozen before H_conf exists; the code
# refuses too); after the terminal 'no finalist' this script is a clean no-op (exit 0, no server, no H_conf).
source "$(dirname "$0")/i2_common.sh"
require_done prepare guard select
FS="$(finalist_state)"     # exits non-zero (set -e) when the record does not verify
if [ "$FS" = no_finalist ]; then
  echo "[i2] the screening ended with 'no finalist' (finalist.json): no H_conf is drawn or scored; next: i2_04_gate.sh"
  exit 0
fi
gpu_point "the H_conf selection scoring"
step hconf_score timed hconf_score "${I2[@]}" hconf-score "${ARGS[@]}"
step hconf_freeze "${I2[@]}" hconf-freeze "${ARGS[@]}" ${RSE_I2_HCONF_REVIEW:+--review "$RSE_I2_HCONF_REVIEW"}
