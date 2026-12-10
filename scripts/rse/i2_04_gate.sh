#!/usr/bin/env bash
# iter-2 stage 1, gate G1 (CPU): pass / reject / unresolved (or the recorded 'no finalist'), the 64k-only flag,
# analysis/gate.json + analysis/report.md (Chinese).
source "$(dirname "$0")/i2_common.sh"
require_done select
FS="$(finalist_state)"
if [ "$FS" != no_finalist ]; then require_done confirm; fi
step gate "${I2[@]}" gate "${ARGS[@]}"
echo "[i2] report: $OUT/analysis/report.md"
