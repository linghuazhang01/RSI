#!/usr/bin/env bash
# E2: the two search baselines at the run's evaluation count (all GPUs; about one batch per generation each).
#   edit_code/extra/run_e2.sh            # both: evo, then tool_random
#   edit_code/extra/run_e2.sh evo        # only one of them
# Same loop as the run: per generation 8 candidates scored by KL on the run's KL set, the lowest accepted when it is
# below the incumbent; 1 start + GENS x 8 KL evaluations (the run: Q_0 + 8 programs per generation).
#   evo          EvoPress-style level switches over the editor's own (bits, group size) choices, GPTQ
#   tool_random  the editor's solve_allocation with random arguments (the tools without the model)
# START (default uniform): the searches start from Q_0 (uniform W4 g128 GPTQ), like EvoPress, and keep it as their
#   fallback: a stronger start than the run's, whose first incumbent was BF16 (loop.start bf16, Q_0 only a
#   reference row). START=solver_default reproduces the first E2 (2026-12-02: names e2_evo_s0 / e2_toolrand_s0,
#   kept as the start-point ablation).
# GENS (default: the run's generations): 5 -> 41 evaluations, 10 -> 81. best_gen05.json is the result at 41
#   evaluations, best_genXX.json at the run's last generation. Rerunning resumes from evals.jsonl (proposals are
#   seeded), and a longer GENS under the same name replays the earlier generations from the cache.
# -> $R/extra/e2_evo_q0_s0/, $R/extra/e2_toolrand_q0_s0/ (search.json, best_genXX.json, best.json), $R/extra/e2_summary.md
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_idle_gpus
mkdir -p "$X/logs"
WHICH="${1:-all}"
case "$WHICH" in all|evo|tool_random) ;; *) die "argument must be evo, tool_random or empty (both)";; esac
START="${START:-uniform}"
case "$START" in
  uniform) SUF="_q0" ;;
  solver_default) SUF="" ;;
  *) die "START must be uniform or solver_default" ;;
esac
NGEN=$(find "$R" -maxdepth 2 -path "$R/gen_*/incumbent.json" | wc -l | tr -d ' ')
GENS="${GENS:-$NGEN}"
[ "$GENS" -ge 1 ] || die "GENS must be >= 1 (the run has $NGEN generations)"
if [ "$WHICH" = all ] || [ "$WHICH" = evo ]; then
  say "evo (EvoPress-style), start $START, $GENS generations x 8"
  "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer evo --start "$START" \
    --gens "$GENS" --name "e2_evo${SUF}_s0" 2>&1 | tee -a "$X/logs/e2_evo${SUF}.log"
fi
if [ "$WHICH" = all ] || [ "$WHICH" = tool_random ]; then
  say "tool_random, start $START, $GENS generations x 8"
  "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer tool_random \
    --start "$START" --gens "$GENS" --name "e2_toolrand${SUF}_s0" 2>&1 | tee -a "$X/logs/e2_toolrand${SUF}.log"
fi
"$PY" -I edit_code/extra/e2_summary.py --run-dir "$R" | tee "$X/e2_summary.md"
say "done: $X/e2_summary.md"
