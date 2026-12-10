#!/usr/bin/env bash
# iter-2 stage 1, confirmation (plan §3.3): H_conf (~110 items) at 120k (122,880 tokens) with the frozen finalist,
# its matched random and 2 zero adapters (counts: rse.i2.config.confirmation_counts: 16 / 8 / 8 unless the step-0
# recommendation is approved). After the terminal 'no finalist' a clean no-op (exit 0, no server).
source "$(dirname "$0")/i2_common.sh"
require_done select
FS="$(finalist_state)"     # exits non-zero (set -e) when the record does not verify
if [ "$FS" = no_finalist ]; then
  echo "[i2] the screening ended with 'no finalist' (finalist.json): no confirmation; next: i2_04_gate.sh"
  exit 0
fi
require_done hconf_freeze
gpu_point "the confirmation scoring"
step confirm timed confirm "${I2[@]}" confirm "${ARGS[@]}"
