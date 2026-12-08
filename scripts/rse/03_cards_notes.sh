#!/usr/bin/env bash
# Stage 3 -- attribution cards, evidence ledger, M_0's experience notes (script-checked incl. the iter-1 rules, <= 3
# re-prompts), and the two arms' experience (raw-native: final program + construction trace; attr: notes + ledger with
# full construction notes and traces). One GPU for the notes server; < 1 GPU-h.
# Decision 4: the E_a stage gate (A/A + drift) must pass first. Decision 9: everything is written to a staging dir and
# published atomically with a completion record bound to the chain (run lock, calibration, E_a completion, gate,
# reference); the E_b blind audit runs on the published notes. A complete publication of the CURRENT chain is kept on
# a rerun; one of another E_a completion / gate is refused (never rebuilt silently); a partial one is moved aside.
source "$(dirname "$0")/common.sh"
require_smoke
require_calibration
ref_check E_a "${RSE_REF_VERSION_E_a:-}"
stage_gate "$EA" E_a
gpu_point "the notes server (cards / notes)"
timed cards_notes "${CLI[@]}" cards --score "$EA" --out "$EA_CARDS" --notes-gpu "${GPUS%%,*}" \
  --n-boot "$N_BOOT" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/cards_notes.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] cards / notes failed" >&2; exit 1; }
verify_chain "$EA" E_a "$EA_CARDS"
"${CLI[@]}" verify-experience --cards "$EA_CARDS" > "$OUT/logs/experience_sha.txt"
