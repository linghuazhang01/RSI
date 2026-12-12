#!/usr/bin/env bash
# rchain: ONE generation end to end (lock -> guard -> health -> freeze -> experience -> sessions -> filter -> gate ->
# accept -> merge -> notes -> done), resumable at every sub-step (rerun the same command after an interruption: done
# steps are verified by hash and skipped; a scoring stage continues its job dirs).
#   RSE_RCHAIN_GEN       the generation (default: the next one of the chain)
#   RSE_RCHAIN_UNTIL     optional: stop after this step (e.g. freeze, to look at the diagnosis first)
# Exit codes: 0 generation complete; 1 refusal; 2 a scoring stage incomplete (rerun resumes); 4 an earlier generation
# is not done; 5 the probe service failed; 8 the stop rule is reached (nothing to run); 9 no visible GPU (real run).
# RSE_DRY_RUN=1: prints the estimate and the chain state, stops before the first GPU step.
source "$(dirname "$0")/rchain_common.sh"
require_chain
"${RC[@]}" gen-state "${RARGS[@]}" > "$OUT/logs/gen_state.json" 2> "$OUT/logs/gen_state.err" \
  || { cat "$OUT/logs/gen_state.err" >&2; exit 1; }
G="${RSE_RCHAIN_GEN:-$("$PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["next_generation"] or "")' \
  "$OUT/logs/gen_state.json")}"
if [ -z "$G" ]; then
  "$PY" -I -c 'import json, sys; s = json.load(open(sys.argv[1]))["stop"]; print("[rchain] stop rule reached: %s after %s'\
' generation(s)" % (s["reason"], s["n_done"]))' "$OUT/logs/gen_state.json"
  exit 8
fi
"${RC[@]}" estimate "${RARGS[@]}" --what gen --g "$G"     # the estimate of THIS generation (g1: all scored)
GG="$(printf '%02d' "$G")"
echo "[rchain] generation $G"
gpu_point "generation $G"
gpu_preflight "generation $G"
rc=0
timed "g${GG}_steps" "${RC[@]}" gen "${GARGS[@]}" --g "$G" ${RSE_RCHAIN_UNTIL:+--until "$RSE_RCHAIN_UNTIL"} \
  > "$OUT/logs/gen_g$GG.log" 2>&1 || rc=$?
tail -5 "$OUT/logs/gen_g$GG.log"
if [ "$rc" != 0 ]; then echo "[rchain] generation $G stopped with exit $rc: $OUT/logs/gen_g$GG.log" >&2; exit "$rc"; fi
"${RC[@]}" gen-state "${RARGS[@]}" --g "$G" | "$PY" -I -c 'import json, sys
s = json.load(sys.stdin); g = s.get("generation") or {}
print("[rchain] generation %s: status %s, next step %s; stop state %s" % (g.get("g"), g.get("status"), g.get("next_step"), s["stop"]))'
