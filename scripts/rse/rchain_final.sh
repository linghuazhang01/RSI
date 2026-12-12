#!/usr/bin/env bash
# rchain final evaluation (once, after the chain stopped): M_final (M_0 + every accepted edit), the selection-matched
# R_sel and the path-matched R_final (M_0 + the matched randoms of the accepted edits), and the recipe baseline when
# switched on, as stacked adapters on M_0 next to the M_0 zero adapters, in one concurrent scoring stage per item set,
# on the final role (math G_final, 300 never-scored items; code L_E, LiveCodeBench used only here),
# judged with the rse.b32 strict rule (rse/rchain/final.py). Resumable: rerun the same command after an interruption.
#   RSE_RCHAIN_FINAL_CONCURRENCY  optional explicit requests per replica (recorded; default: the chain value, reduced
#                                 to max(4, floor(0.75 x value / 4) x 4) when the stacked rank needs --max-lora-rank > 64)
#   RSE_RCHAIN_MOCK_FINAL         mock only: pass | fail (M_final +0.25 / +0.0)
# Exit codes: 0 done (final/final.json written; also when no edit was accepted: no GPU work); 1 refusal; 2 a scoring
# stage incomplete (rerun resumes); 4 the chain has not stopped (rchain_loop.sh first); 6 chain dir busy; 9 no visible
# GPU (real run). RSE_DRY_RUN=1: prints the estimate and the final state, stops before the first GPU step.
source "$(dirname "$0")/rchain_common.sh"
require_chain
"${RC[@]}" estimate --domain "$RSE_RCHAIN_DOMAIN" --what final
"${RC[@]}" final-state "${RARGS[@]}" > "$OUT/logs/final_state.json" 2> "$OUT/logs/final_state.err" \
  || { cat "$OUT/logs/final_state.err" >&2; exit 1; }
read -r STOPPED NACC DONE VERDICT < <("$PY" -I -c 'import json, sys
s = json.load(open(sys.argv[1]))
print(int(bool(s.get("stopped"))), len(s.get("accepted") or []), int(bool(s.get("done"))), s.get("verdict") or "-")' \
  "$OUT/logs/final_state.json")
echo "[rchain] final: chain stopped $STOPPED, accepted generations $NACC, done $DONE, verdict $VERDICT"
if [ "$STOPPED" != 1 ]; then
  echo "[rchain] the chain has not stopped: run scripts/rse/rchain_loop.sh until the stop rule holds" >&2; exit 4
fi
if [ "$NACC" != 0 ] && [ "$DONE" != 1 ]; then
  gpu_point "the final evaluation"
  gpu_preflight "the final evaluation"
fi
rc=0
timed final "${RC[@]}" final "${GARGS[@]}" > "$OUT/logs/final.log" 2>&1 || rc=$?
tail -5 "$OUT/logs/final.log"
if [ "$rc" != 0 ]; then echo "[rchain] final evaluation stopped with exit $rc: $OUT/logs/final.log" >&2; exit "$rc"; fi
echo "[rchain] final record: $OUT/final/final.json, report: $OUT/final/report.md"
