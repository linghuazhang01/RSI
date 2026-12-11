#!/usr/bin/env bash
# Step 4 (2026-12-03): the search baselines on run $R, from Q_0.
#   edit_code/extra/run_search.sh evals   # B6 tool_random (5 gens x 8 = 41 evaluations) and B5(a) EvoPress-style with
#                                         # multi-step selection (41 full evaluations), seeds $SEEDS (default 0 1 2)
#   edit_code/extra/run_search.sh gpu     # B5(b): EvoPress-style at the method's GPU-hours (needs N1-N3 finished;
#                                         # GPU_HOURS=<h> overrides the measured mean)
#   edit_code/extra/run_search.sh tpe     # (2026-12-08) Solver-TPE: Optuna's TPE tunes the knapsack's arguments, 5 gens x 8
#                                         # = 40 full evaluations, stopped at GPU_HOURS (default 48, the method's);
#                                         # needs optuna in $PY's environment                         -> tpe2_s*/
#                                         # (tpe2 since 2026-12-08: duplicates ignored + random fill; the first
#                                         # runs stay in tpe_s*/ and are not resumed)
#   edit_code/extra/run_search.sh arch    # (2026-12-11, post hoc, descriptive) archive + non-LLM proposer
#                                         # (archive_search.py): from the BF16 start like the method, 5 gens x 8 = 40
#                                         # full evaluations                                           -> arch_s*/
#                                         # (2026-12-12, review) compared at equal evaluations and rounds (40 = 5 x 8,
#                                         # the method's): no GPU-hour cap by default, like B6 (evals); GPU_HOURS=<h>
#                                         # set explicitly adds --gpu-hours <h> (a seed stopped by it is labelled and
#                                         # left out of the arch seed mean)
#   GPU_HOURS=48 edit_code/extra/run_search.sh gpu     # the equal-GPU-hour EvoPress-style arm at the same 48 GPU-h
#   SEEDS="0 1 2" edit_code/extra/run_search.sh matched   # (2026-12-07) the EvoPress-style search once per seed, stopped at
#                                         # the method's GPU-hours: writes b5b_s*/best_gpuh.json from the b5a_s* run
# Coarse size: $R/extra/subset_rank_check.json (run_report_sets.sh), else COARSE (default 64); 2026-12-05: set COARSE
# by the rule in experiment_method/paper-a__FW-01-selfquant/iterations/iter-03/next_experiments.md (0b). Children per
# generation: LAM (default 32 since 2026-12-05, the design's value; was 16); of these KEEP (default 2) get the full
# evaluation. B5(b)'s budget: gpu_hours.py over N1-N3
# (all three must have finished generation 5); GPU_HOURS_ARGS passes e.g. "--pause START/END" for N3's stop.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
WHAT="${1:?usage: run_search.sh <evals|gpu|matched|tpe|arch>}"
SEEDS="${SEEDS:-0 1 2}"
need_run
need_idle_gpus
mkdir -p "$X/logs"
COARSE="${COARSE:-$("$PY" -I -c "import json,sys
try: v=json.load(open('$X/subset_rank_check.json')).get('coarse_traces')
except Exception: v=None
print(v or 64)")}"
gpu_budget() {   # GPU_HOURS: given, else the measured mean of N1-N3 (all three must have finished generation 5)
  [ -n "${GPU_HOURS:-}" ] && return 0
  RUNS_N=(); for k in 1 2 3; do d="$(method_run $k)"; [ -f "$d/gen_05/incumbent.json" ] && RUNS_N+=("$d"); done
  [ "${#RUNS_N[@]}" -eq 3 ] || die "needs N1-N3 finished (found ${#RUNS_N[@]}): run run_method.sh or set GPU_HOURS"
  # shellcheck disable=SC2086
  "$PY" -I edit_code/extra/gpu_hours.py --runs "${RUNS_N[@]}" --gens 5 ${GPU_HOURS_ARGS:-} | tee "$X/gpu_hours.md"
  # shellcheck disable=SC2086
  GPU_HOURS="$("$PY" -I edit_code/extra/gpu_hours.py --runs "${RUNS_N[@]}" --gens 5 --quiet ${GPU_HOURS_ARGS:-})"
}
same_search() {   # an earlier search under this name must have used the same LAM / KEEP / COARSE (its cache and wall
  # clock are reused): otherwise move the old directory away first, e.g. mv b5a_s0 b5a_s0_lam32
  local f="$X/$1/search.json"; [ -f "$f" ] || return 0
  "$PY" -I -c "import json,sys
d=json.load(open(sys.argv[1])); old=(d.get('lam'),d.get('keep'),d.get('coarse_traces')); new=tuple(int(v) for v in sys.argv[2:5])
sys.exit(0 if old==new else 'search.json has lam/keep/coarse %s, this call %s' % (old,new))" "$f" "${LAM:-32}" "${KEEP:-2}" "$COARSE" \
    || die "$1 was run with other settings: move $X/$1 away (and its log) before starting again"
}
case "$WHAT" in
  evals)
    for s in $SEEDS; do
      say "B6 tool_random seed $s"
      "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer tool_random --start uniform \
        --gens 5 --seed "$s" --name "b6_s$s" 2>&1 | tee -a "$X/logs/b6_s$s.log"
      same_search "b5a_s$s"
      say "B5(a) EvoPress-style seed $s (coarse $COARSE traces, 40 full evaluations after the start)"
      "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer evopress --start uniform \
        --lam "${LAM:-32}" --keep "${KEEP:-2}" --coarse-traces "$COARSE" --full-evals 40 --seed "$s" --name "b5a_s$s" 2>&1 | tee -a "$X/logs/b5a_s$s.log"
    done ;;
  gpu)
    gpu_budget
    for s in $SEEDS; do
      same_search "b5b_s$s"
      say "B5(b) EvoPress-style seed $s at $GPU_HOURS GPU-h"
      "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer evopress --start uniform \
        --lam "${LAM:-32}" --keep "${KEEP:-2}" --coarse-traces "$COARSE" --full-evals 1000000 --gpu-hours "$GPU_HOURS" --seed "$s" --name "b5b_s$s" 2>&1 | \
        tee -a "$X/logs/b5b_s$s.log"
    done ;;
  matched)
    # (2026-12-07) one search per seed for both endpoints. B5(b) with the same seed, LAM and COARSE proposes exactly
    # B5(a)'s children (the proposals depend on the seed and the generation only), so the equal-GPU-hour endpoint is a
    # prefix of the B5(a) run: stop b5a_s$s at $GPU_HOURS (or 40 full evaluations, whichever comes first) and copy its
    # best_gpuh.json to b5b_s$s/. Evaluations already done under b5a_s$s are read from its cache (same LAM and COARSE
    # as before, or the cache does not match). To get the 40-full-evaluation endpoint later, rerun "evals": it
    # continues from the cache. A larger GPU_HOURS later also continues from the cache.
    gpu_budget
    for s in $SEEDS; do
      same_search "b5a_s$s"
      say "EvoPress-style seed $s, stopped at $GPU_HOURS GPU-h (coarse $COARSE traces, lam ${LAM:-32})"
      "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer evopress --start uniform \
        --lam "${LAM:-32}" --keep "${KEEP:-2}" --coarse-traces "$COARSE" --full-evals 40 --gpu-hours "$GPU_HOURS" --seed "$s" --name "b5a_s$s" 2>&1 | \
        tee -a "$X/logs/b5a_s$s.log"
      [ -f "$X/b5a_s$s/best_gpuh.json" ] || die "b5a_s$s wrote no best_gpuh.json"
      # the copy is an equal-GPU-hour endpoint only when the GPU-hours ended the search, not the 40 full evaluations
      "$PY" -I -c "import json,sys
b=json.load(open(sys.argv[1])); sys.exit(0 if float(b.get('gpu_hours') or 0) >= float(sys.argv[2]) else 1)" \
        "$X/b5a_s$s/best.json" "$GPU_HOURS" || die "b5a_s$s ended on 40 full evaluations before $GPU_HOURS GPU-h: not an equal-GPU-hour endpoint, nothing copied (use 'gpu' with the multi-step settings)"
      mkdir -p "$X/b5b_s$s"
      cp "$X/b5a_s$s/best_gpuh.json" "$X/b5b_s$s/best_gpuh.json"
      echo "copied from ../b5a_s$s/best_gpuh.json (run_search.sh matched, budget $GPU_HOURS GPU-h, $(date +%F\ %T))" > "$X/b5b_s$s/SOURCE.txt"
    done ;;
  tpe)
    "$PY" -c "import optuna" 2>/dev/null || die "optuna is not installed for $PY (pip install optuna)"
    # (2026-12-08) tpe2_s$s: the duplicate handling of solver_tpe.py changed after the first server runs (seeds 0 and 1
    # stopped after two generations on duplicates); a new name keeps those records (tpe_s$s) and does not resume them
    for s in $SEEDS; do
      say "Solver-TPE seed $s (5 generations x 8, at most ${GPU_HOURS:-48} GPU-h)"
      "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer solver_tpe --start uniform \
        --gens 5 --per-gen 8 --gpu-hours "${GPU_HOURS:-48}" --seed "$s" --name "tpe2_s$s" 2>&1 | tee -a "$X/logs/tpe2_s$s.log"
    done ;;
  arch)
    # (2026-12-11) archive + non-LLM proposer: archive_search.py (settings and ARCHIVE_VER fixed before its first run;
    # a directory of another version is refused). --start bf16: from BF16 like the method (40 evaluations)
    # (2026-12-12, review) the comparison is at equal evaluations and rounds (5 x 8 = 40): no --gpu-hours unless
    # GPU_HOURS is set explicitly (a default cap below the method's GPU-hours could stop a seed before generation 5)
    GH=(); [ -n "${GPU_HOURS:-}" ] && GH=(--gpu-hours "$GPU_HOURS")
    for s in $SEEDS; do
      say "Archive-evo seed $s (5 generations x 8 from the BF16 start, $([ -n "${GPU_HOURS:-}" ] && echo "at most $GPU_HOURS GPU-h" || echo "no GPU-hour cap"))"
      "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer archive_evo --start bf16 \
        --gens 5 --per-gen 8 ${GH[@]+"${GH[@]}"} --seed "$s" --name "arch_s$s" 2>&1 | tee -a "$X/logs/arch_s$s.log"
    done ;;
  *) die "argument must be evals, gpu, matched, tpe or arch" ;;
esac
say "done"
