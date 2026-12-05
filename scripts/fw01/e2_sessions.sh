#!/usr/bin/env bash
# FW-01 E2 sessions: one sessions-only launch per screen group on all 7 GPUs (6 vLLM replicas + 1 tool GPU), in order.
#   bash scripts/fw01/e2_sessions.sh            # group 1 only (audit-01 #10: the default never runs all six)
#   bash scripts/fw01/e2_sessions.sh 2          # then group 2; then bash scripts/fw01/e2_score.sh scores groups 1-2,
#                                               # extrapolates the cost (02 §8 stop rule), writes the cost decision
#   bash scripts/fw01/e2_sessions.sh 3 4 5 6    # groups 3-6: an explicit list AND e2_score/cost_decision.json bound
#                                               # to the group 1-2 runs (same run configs, model, mode); a fired stop
#                                               # rule also needs FW01_COST_OVERRIDE=<the decision's digest>
#   FW01_RANDOM_LIKE=0 bash scripts/fw01/e2_sessions.sh 4 5 6   # only if the stop rule fired: random 24 -> 12
#                                               # (4 or 0 per group; W_4 needs exactly 4, fw01/score.py cost advice)
# Entry check (audit-01 #10): stops when E1's reproduction is blocking (results/e1.json reproduction.blocking).
# Rerunning a group resumes it. Each group: 8 RP sessions (30 tool rounds) + 4 script + 4 random_like candidates
# (group 1 also one zero_like adapter: the LoRA serving path read against the parent, a diagnostic).
source "$(dirname "$0")/common.sh"
roles
GROUPS_TO_RUN=("$@")
[ ${#GROUPS_TO_RUN[@]} -eq 0 ] && GROUPS_TO_RUN=(1)
for k in "${GROUPS_TO_RUN[@]}"; do
  case "$k" in 1|2|3|4|5|6) ;; *) echo "group ids are 1..6, got '$k'"; exit 1 ;; esac
done
OVR=()
[ -n "${FW01_COST_OVERRIDE:-}" ] && OVR=(--override "$FW01_COST_OVERRIDE")
"$PY" -I fw01/analyze.py e2-gate --score "$OUT/e2_score" --results "$OUT/results" --groups "${GROUPS_TO_RUN[@]}" \
  ${MFLAG[@]+"${MFLAG[@]}"} ${OVR[@]+"${OVR[@]}"}
RL=()
if [ -n "${FW01_RANDOM_LIKE:-}" ]; then
  case "$FW01_RANDOM_LIKE" in 0|4) RL=(--set "fw01.arms.random_like=$FW01_RANDOM_LIKE") ;;
    *) echo "FW01_RANDOM_LIKE must be 4 or 0 (W_4 needs exactly 4 random candidates in a group)"; exit 1 ;; esac
fi
for k in "${GROUPS_TO_RUN[@]}"; do
  Z=()
  [ "$k" = 1 ] && Z=(--set fw01.arms.zero_like=true)    # group 1: one zero_like adapter (LoRA-path A/A diagnostic)
  timed "e2_sessions_g$k" sessions "B_math_s42_fw01_e2_g$k" --config fw01/configs/E2_sessions.yaml \
    --set "fw01.arms.group=$k" --set "fw01.screen_ids_file=fw01/data/roles/screen_$k.json" ${Z[@]+"${Z[@]}"} ${RL[@]+"${RL[@]}"} \
    2>&1 | tee "$OUT/logs/e2_sessions_g$k.log"
done
