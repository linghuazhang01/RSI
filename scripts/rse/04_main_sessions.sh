#!/usr/bin/env bash
# Stage 4 -- main comparison sessions (plan §2.3): 12 raw-native + 12 attr sessions in ONE launch, interleaved
# (thread -> arm balanced per replica, seeded), same prompt / tools / rounds / limits except the experience section.
source "$(dirname "$0")/common.sh"
require_smoke
[ -f "$OUT/hist/cards/experience/attr.txt" ] || { echo "[rse] run 03_cards_notes.sh first"; exit 1; }
experience_sets "$OUT/hist/cards/experience"
timed main_sessions sessions rse_main main 24 "${EXP_SETS[@]}" --set "rse.adopt_baseline_from=$RUNS/rse_smoke_hist" 2>&1 | tee "$OUT/logs/main_sessions.log"
