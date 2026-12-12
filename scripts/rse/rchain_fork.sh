#!/usr/bin/env bash
# rchain FORK: the generation after the finished generation RSE_RCHAIN_FORK_FROM (default: the last done one) as K
# sibling arms that differ only in their method switches (rse/rchain/fork.py): shared lock / guard / health / freeze,
# then every arm's experience -> sessions -> seeds -> filter, one arm after another, then ONE joint gate on the fresh
# fold (every built candidate of every arm + its matched random + the shared zero reference), the readout
# (gens/gNN/fork_readout.json, fork_report.md), and the continuing arm's accept -> merge -> notes -> done. Afterwards
# the chain continues from the continuing arm with rchain_gen.sh / rchain_loop.sh. Resumable: rerun the same command.
#   RSE_RCHAIN_FORK_ARMS      default B,P,F  (B: probe off + raw, P: probe on + raw, F: probe on + notes; or
#                             'X:probe=on,experience=raw;Y:...')
#   RSE_RCHAIN_FORK_CONTINUE  default F (the one arm that continues the chain)
#   RSE_RCHAIN_FORK_CONCURRENCY  optional requests per replica of the joint gate (UNMEASURED default)
# Exit codes as rchain_gen.sh. RSE_DRY_RUN=1: the fork estimate, then stop before the first GPU step.
source "$(dirname "$0")/rchain_common.sh"
require_chain
"${RC[@]}" estimate --domain "$RSE_RCHAIN_DOMAIN" --what fork
"${RC[@]}" gen-state "${RARGS[@]}" > "$OUT/logs/gen_state.json" 2> "$OUT/logs/gen_state.err" \
  || { cat "$OUT/logs/gen_state.err" >&2; exit 1; }
FROM="${RSE_RCHAIN_FORK_FROM:-$("$PY" -I -c 'import json, sys; s = json.load(open(sys.argv[1])); print(s["stop"]["n_done"])' \
  "$OUT/logs/gen_state.json")}"
G=$((FROM + 1)); GG="$(printf '%02d' "$G")"
echo "[rchain] fork of generation $G (parent $FROM): arms ${RSE_RCHAIN_FORK_ARMS:-B,P,F}, continue ${RSE_RCHAIN_FORK_CONTINUE:-F}"
gpu_point "fork generation $G"
gpu_preflight "fork generation $G"
rc=0
timed "g${GG}_fork_steps" "${RC[@]}" fork "${GARGS[@]}" --g "$FROM" ${RSE_RCHAIN_UNTIL:+--until "$RSE_RCHAIN_UNTIL"} \
  > "$OUT/logs/fork_g$GG.log" 2>&1 || rc=$?
tail -5 "$OUT/logs/fork_g$GG.log"
if [ "$rc" != 0 ]; then echo "[rchain] fork generation $G stopped with exit $rc: $OUT/logs/fork_g$GG.log" >&2; exit "$rc"; fi
echo "[rchain] fork readout: $OUT/gens/g$GG/fork_report.md"
