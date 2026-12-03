#!/usr/bin/env bash
# Step 4 (2026-12-03): the search baselines on run $R, from Q_0.
#   edit_code/extra/run_search.sh evals   # B6 tool_random (5 gens x 8 = 41 evaluations) and B5(a) EvoPress-style with
#                                         # multi-step selection (41 full evaluations), seeds $SEEDS (default 0 1 2)
#   edit_code/extra/run_search.sh gpu     # B5(b): EvoPress-style at the method's GPU-hours (needs N1-N3 finished;
#                                         # GPU_HOURS=<h> overrides the measured mean)
# Coarse size: $R/extra/subset_rank_check.json (run_report_sets.sh), else COARSE (default 64). Children per
# generation: LAM (default 16).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
WHAT="${1:?usage: run_search.sh <evals|gpu>}"
SEEDS="${SEEDS:-0 1 2}"
need_run
need_idle_gpus
mkdir -p "$X/logs"
COARSE="${COARSE:-$("$PY" -I -c "import json,sys
try: v=json.load(open('$X/subset_rank_check.json')).get('coarse_traces')
except Exception: v=None
print(v or 64)")}"
case "$WHAT" in
  evals)
    for s in $SEEDS; do
      say "B6 tool_random seed $s"
      "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer tool_random --start uniform \
        --gens 5 --seed "$s" --name "b6_s$s" 2>&1 | tee -a "$X/logs/b6_s$s.log"
      say "B5(a) EvoPress-style seed $s (coarse $COARSE traces, 40 full evaluations after the start)"
      "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer evopress --start uniform \
        --lam "${LAM:-16}" --coarse-traces "$COARSE" --full-evals 40 --seed "$s" --name "b5a_s$s" 2>&1 | tee -a "$X/logs/b5a_s$s.log"
    done ;;
  gpu)
    if [ -z "${GPU_HOURS:-}" ]; then
      RUNS_N=(); for k in 1 2 3; do d="$(method_run $k)"; [ -f "$d/state.json" ] && RUNS_N+=("$d"); done
      [ "${#RUNS_N[@]}" -gt 0 ] || die "no method run finished: run run_method.sh first or set GPU_HOURS"
      "$PY" -I edit_code/extra/gpu_hours.py --runs "${RUNS_N[@]}" --gens 5
      GPU_HOURS="$("$PY" -I edit_code/extra/gpu_hours.py --runs "${RUNS_N[@]}" --gens 5 --quiet)"
    fi
    for s in $SEEDS; do
      say "B5(b) EvoPress-style seed $s at $GPU_HOURS GPU-h"
      "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer evopress --start uniform \
        --lam "${LAM:-16}" --coarse-traces "$COARSE" --full-evals 1000000 --gpu-hours "$GPU_HOURS" --seed "$s" --name "b5b_s$s" 2>&1 | \
        tee -a "$X/logs/b5b_s$s.log"
    done ;;
  *) die "argument must be evals or gpu" ;;
esac
say "done"
