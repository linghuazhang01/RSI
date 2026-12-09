#!/usr/bin/env bash
# Step 7 (2026-12-03): the final comparison on run $R: every method run's and baseline's final config, scored REPEATS
# times (default 3) on the three report sets (and once on the selection set) in fresh evaluations, each config served
# once per repeat for all its sets, then the pre-registered
# criteria (plan/prereg/paper_a.json) -> $R/extra/final_summary.md
#   edit_code/extra/run_final.sh
# Picks: N1-N3 (their generation-5 incumbents), the main run's generations 5 and 10, Q_0, extra/configs/blind/*,
# the distilled recipe, b5a_s*/b5b_s*/b6_s*, and E4b / E4c when those runs exist.
# (2026-12-09) VER=fix1: the fix1 runs (N1-N3 and E4b with the suffix _fix1); picks, scores and summary go to
# configs/final_fix1/, final_fix1_<set>_r<i>/, final_summary_fix1.{md,json}: the registered final_* stay untouched.
# NO_B5A=1: B5(a) was not run (user decision): b5a_s* not required nor picked, S1-A / S1-S read 'not tested as
# registered'. Solver-TPE (tpe2_s*, tpe_s*) is picked as post hoc and shown in a descriptive section only.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_report_sets
need_idle_gpus
mkdir -p "$X/logs"
REPEATS="${REPEATS:-3}"
"$PY" -I edit_code/extra/prereg.py check || die "pre-registration missing or changed"
FT=(); [ -n "$VER" ] && FT=(--tag "$VER")                       # 2026-12-09: version-tagged outputs
NB=(); [ "${NO_B5A:-0}" = 1 ] && NB=(--no-b5a)
# 2026-12-05 (F1): every pre-registered input must exist (N1-N3, B5(a) / B6 / B5(b) seeds 0-2 at their registered
# endpoints); ALLOW_PARTIAL=1 scores what exists and the summary marks the criteria lacking inputs 'not judgeable'
MR=(); MISS=()
fin() {   # 2026-12-09: a versioned run counts when finished (run_done: genNN/done + incumbent); VER unset: as before
  if [ -n "$VER" ]; then run_done "$1" "$2"; else [ -f "$1/gen_$(printf %02d "$2")/incumbent.json" ]; fi
}
for k in 1 2 3; do d="$(method_run $k)"; fin "$d" 5 && MR+=("n$k=$d") || MISS+=("N$k ($d)"); done
for s in 0 1 2; do
  [ "${NO_B5A:-0}" = 1 ] || [ -f "$X/b5a_s$s/best_full40.json" ] || MISS+=("b5a_s$s/best_full40.json")
  [ -f "$X/b6_s$s/best_gen05.json" ] || MISS+=("b6_s$s/best_gen05.json")
  [ -f "$X/b5b_s$s/best_gpuh.json" ] || MISS+=("b5b_s$s/best_gpuh.json")
done
if [ "${#MISS[@]}" -gt 0 ]; then
  [ "${ALLOW_PARTIAL:-0}" = 1 ] || die "missing pre-registered inputs: ${MISS[*]} (ALLOW_PARTIAL=1 to score anyway)"
  say "ALLOW_PARTIAL=1: missing ${MISS[*]}; the criteria needing them will read 'not judgeable'"
fi
[ "${#MR[@]}" -gt 0 ] || die "no finished method run (run_method.sh)"
E=()
# 2026-12-09: the ablation runs of this version (run_ablation.sh adds $VER_SUF to their tags)
E4B_D="$RUNS/${RID_PREFIX}_kl_40x1_g1_noiter$VER_SUF"; E4C_D="$RUNS/${RID_PREFIX}_kl_40x1_g1_notools$VER_SUF"
if fin "$E4B_D" 1; then E+=(--e4b-run "$E4B_D"); fi
if fin "$E4C_D" 1; then E+=(--e4c-run "$E4C_D"); fi
"$PY" -I edit_code/extra/final_compare.py picks --run-dir "$R" --method-runs "${MR[@]}" ${E[@]+"${E[@]}"} \
  ${FT[@]+"${FT[@]}"} ${NB[@]+"${NB[@]}"}
say "scoring: $REPEATS repeats; each config served once per repeat (repeat 1: selection + 3 report sets, then the
report sets only)"
"$PY" -I edit_code/extra/final_compare.py score --run-dir "$R" --gpus "$GPUS" --repeats "$REPEATS" \
  ${FT[@]+"${FT[@]}"} 2>&1 | tee -a "$X/logs/final_score$VER_SUF.log"
"$PY" -I edit_code/extra/final_compare.py summary --run-dir "$R" ${FT[@]+"${FT[@]}"} ${NB[@]+"${NB[@]}"} | \
  tee "$X/final_summary$VER_SUF.md"
if [ -n "$VER" ]; then   # 2026-12-09 (audit): S1-G under a version: B5(b)'s budget was matched to the REGISTERED runs
  MRD=(); for m in "${MR[@]}"; do MRD+=("${m#*=}"); done
  GH="$("$PY" -I edit_code/extra/gpu_hours.py --runs "${MRD[@]}" --gens 5 --quiet 2>/dev/null | tail -1 || true)"
  BB="$("$PY" -I -c "import json,glob,sys
v=sorted({json.load(open(f)).get('gpu_hours_budget') for f in glob.glob(sys.argv[1] + '/b5[ab]_s*/search.json')} - {None})
print(', '.join(str(x) for x in v))" "$X" 2>/dev/null || true)"
  { echo ""
    if [ -n "$GH" ]; then echo "S1-G note: the $VER runs used ${GH} GPU-h on average (gpu_hours.py, ${#MRD[@]} run(s)); B5(b)'s budget: ${BB:-unknown} GPU-h (matched to the registered N1-N3). State the ratio with every search comparison."
    else echo "S1-G note: the $VER runs' GPU-hours could not be measured here (gpu_hours.py); B5(b)'s budget (${BB:-unknown} GPU-h) was matched to the registered N1-N3: the GPU-hour ratio must be stated."; fi
  } | tee -a "$X/final_summary$VER_SUF.md"
fi
say "done: $X/final_summary$VER_SUF.md"
