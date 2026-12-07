#!/usr/bin/env bash
# Stage 3 -- attribution cards, evidence ledger, M_0's experience notes (script-checked, <= 3 re-prompts), and the two
# arms' experience (raw-native history dir / attr notes + ledger). One GPU for the notes server; < 1 GPU-h.
source "$(dirname "$0")/common.sh"
require_smoke
if [ -f "$OUT/hist/cards/experience/attr.txt" ] && [ "${RSE_REDO_CARDS:-0}" != 1 ]; then
  echo "[rse] $OUT/hist/cards done (RSE_REDO_CARDS=1 rebuilds; never after stage 4 started)"; exit 0; fi
timed cards_notes "${CLI[@]}" cards --score "$OUT/hist/score" --out "$OUT/hist/cards" --notes-gpu "${GPUS%%,*}" \
  --n-boot "$N_BOOT" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/cards_notes.log"
