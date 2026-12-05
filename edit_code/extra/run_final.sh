#!/usr/bin/env bash
# Step 7 (2026-12-03): the final comparison on run $R: every method run's and baseline's final config, scored REPEATS
# times (default 3) on the three report sets (and once on the selection set) in fresh evaluations, each config served
# once per repeat for all its sets, then the pre-registered
# criteria (plan/prereg/paper_a.json) -> $R/extra/final_summary.md
#   edit_code/extra/run_final.sh
# Picks: N1-N3 (their generation-5 incumbents), the main run's generations 5 and 10, Q_0, extra/configs/blind/*,
# the distilled recipe, b5a_s*/b5b_s*/b6_s*, and E4b / E4c when those runs exist.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_report_sets
need_idle_gpus
mkdir -p "$X/logs"
REPEATS="${REPEATS:-3}"
"$PY" -I edit_code/extra/prereg.py check || die "pre-registration missing or changed"
# 2026-12-05 (F1): every pre-registered input must exist (N1-N3, B5(a) / B6 / B5(b) seeds 0-2 at their registered
# endpoints); ALLOW_PARTIAL=1 scores what exists and the summary marks the criteria lacking inputs 'not judgeable'
MR=(); MISS=()
for k in 1 2 3; do d="$(method_run $k)"; [ -f "$d/gen_05/incumbent.json" ] && MR+=("n$k=$d") || MISS+=("N$k ($d)"); done
for s in 0 1 2; do
  [ -f "$X/b5a_s$s/best_full40.json" ] || MISS+=("b5a_s$s/best_full40.json")
  [ -f "$X/b6_s$s/best_gen05.json" ] || MISS+=("b6_s$s/best_gen05.json")
  [ -f "$X/b5b_s$s/best_gpuh.json" ] || MISS+=("b5b_s$s/best_gpuh.json")
done
if [ "${#MISS[@]}" -gt 0 ]; then
  [ "${ALLOW_PARTIAL:-0}" = 1 ] || die "missing pre-registered inputs: ${MISS[*]} (ALLOW_PARTIAL=1 to score anyway)"
  say "ALLOW_PARTIAL=1: missing ${MISS[*]}; the criteria needing them will read 'not judgeable'"
fi
[ "${#MR[@]}" -gt 0 ] || die "no finished method run (run_method.sh)"
E=()
[ -f "$RUNS/${RID_PREFIX}_kl_40x1_g1_noiter/gen_01/incumbent.json" ] && E+=(--e4b-run "$RUNS/${RID_PREFIX}_kl_40x1_g1_noiter")
[ -f "$RUNS/${RID_PREFIX}_kl_40x1_g1_notools/gen_01/incumbent.json" ] && E+=(--e4c-run "$RUNS/${RID_PREFIX}_kl_40x1_g1_notools")
"$PY" -I edit_code/extra/final_compare.py picks --run-dir "$R" --method-runs "${MR[@]}" ${E[@]+"${E[@]}"}
say "scoring: $REPEATS repeats; each config served once per repeat (repeat 1: selection + 3 report sets, then the
report sets only)"
"$PY" -I edit_code/extra/final_compare.py score --run-dir "$R" --gpus "$GPUS" --repeats "$REPEATS" 2>&1 | \
  tee -a "$X/logs/final_score.log"
"$PY" -I edit_code/extra/final_compare.py summary --run-dir "$R" | tee "$X/final_summary.md"
say "done: $X/final_summary.md"
