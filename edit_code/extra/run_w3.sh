#!/usr/bin/env bash
# Step 5 (2026-12-03): the W3 budget, method runs W3-1 and W3-2 (neutral prompt; editor seeds of N1 / N2), 5
# generations each, report sets every generation. The clone recomputes the budget and Q_0 (--new-budget).
#   edit_code/extra/run_w3.sh 1        # then 2
# Afterwards, on the W3-1 run: R=<W3-1 run> edit_code/extra/run_blind.sh, and one B5(a) / B6 seed:
#   R=<W3-1 run> SEEDS=0 edit_code/extra/run_search.sh evals
# (2026-12-09) B5(a) is not run: the fix1 round's w3b6 step (run_fix1_round.sh) runs the B6 seed alone; the W3
# judgment is run_w3_final.sh. VER=fix1 gives the tags ..._w3_n<k>_fix1 (w3_run in _common.sh).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
K="${1:?usage: run_w3.sh <1|2|3>}"       # 3 (2026-12-07): a third editor seed (N3's), not in the registered W3 judgment
case "$K" in 1|2|3) ;; *) die "k must be 1, 2 or 3";; esac
need_run
need_report_sets
need_idle_gpus
"$PY" -I edit_code/extra/prereg.py check || die "pre-registration missing or changed"
TAG="kl_8x1_g5_w3_n$K$VER_SUF"
DST="$RUNS/${RID_PREFIX}_$TAG"
[ -f "$DST/state.json" ] || "$PY" -I edit_code/extra/clone_gen0.py --src "$R" --dst "$DST" --new-budget
launch_and_wait "$TAG" 5 "$MAIN_CFG" "${N_CFG[$((K - 1))]}" plan/configs/run/A_math_kl_8x1_g5_w3.yaml "$REPORT_CFG" \
  ${VER_CFG[@]+"${VER_CFG[@]}"}
say "report-set KL written to $DST/report_kl/summary.json (not printed: read it only in run_final)"
