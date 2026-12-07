#!/usr/bin/env bash
# Step 6 (2026-12-03): E4b (no archive: 40 independent sessions in one generation, neutral prompt) or E4c (E4b without
# the measurement tools; descriptive only; NOT in the default plan since 2026-12-03, run it only with spare time). Report sets scored like every run.
#   edit_code/extra/run_ablation.sh b     # or c
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
W="${1:?usage: run_ablation.sh <b|c>}"
case "$W" in b) TAG=kl_40x1_g1_noiter; C=plan/configs/run/A_math_kl_40x1_g1_noiter.yaml ;;
             c) TAG=kl_40x1_g1_notools; C=plan/configs/run/A_math_kl_40x1_g1_notools.yaml ;;
             *) die "argument must be b or c";; esac
need_run
need_report_sets
need_idle_gpus
"$PY" -I edit_code/extra/prereg.py check || die "pre-registration missing or changed"
TAG="$TAG$VER_SUF"
DST="$RUNS/${RID_PREFIX}_$TAG"
[ -f "$DST/state.json" ] || "$PY" -I edit_code/extra/clone_gen0.py --src "$R" --dst "$DST"
launch_and_wait "$TAG" 1 "$MAIN_CFG" "$C" "$REPORT_CFG" ${VER_CFG[@]+"${VER_CFG[@]}"}
say "report-set KL written to $DST/report_kl/summary.json (not printed: read it only in run_final)"
