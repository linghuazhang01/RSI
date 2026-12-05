#!/usr/bin/env bash
# FW-01 E2 sessions: one sessions-only launch per screen group on all 7 GPUs (6 vLLM replicas + 1 tool GPU), in order.
#   bash scripts/fw01/e2_sessions.sh            # groups 1..6
#   bash scripts/fw01/e2_sessions.sh 1 2        # stop rule (02 §8): run 1-2, score them, extrapolate, then 3-6
#   FW01_RANDOM_LIKE=0 bash scripts/fw01/e2_sessions.sh 4 5 6   # only if the stop rule fired: random 24 -> 12
#                                               # (4 or 0 per group; W_4 needs exactly 4, fw01/score.py cost advice)
# Rerunning a group resumes it. Each group: 8 RP sessions (30 tool rounds) + 4 script + 4 random_like candidates
# (group 1 also one zero_like adapter: the LoRA serving path read against the parent, a diagnostic).
source "$(dirname "$0")/common.sh"
roles
GROUPS_TO_RUN=("$@")
[ ${#GROUPS_TO_RUN[@]} -eq 0 ] && GROUPS_TO_RUN=(1 2 3 4 5 6)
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
