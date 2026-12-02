#!/usr/bin/env bash
# After E2: why the final incumbent's re-score differed, and every method's final pick re-scored in fresh evaluations
# (all GPUs; one export + REPEATS batches of 8 configs).
#   edit_code/extra/run_rescore.sh
# 1. repro_check.py: config hash today vs recorded, per-trace KL of every config scored more than once, a fresh export
#    of the final incumbent vs the run's checkpoint tensor by tensor -> $R/extra/repro/report.md
# 2. rescore.py picks: Q_0, SelfQuant after generation 5 and the last, solver_default, evo and tool_random (from Q_0)
#    after generation 5 and the last -> $R/extra/configs/picks/
# 3. score_configs.py REPEATS times (default 3) into fresh dirs rescore_r1..: nothing comes from a cache
# 4. rescore.py summary -> $R/extra/rescore_summary.md (the numbers for the paper's comparison table)
# Rerunning resumes: finished repeats are read from their evals.jsonl.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_idle_gpus
mkdir -p "$X/logs"
[ -f "$X/e1_main/scores.json" ] || die "run run_e1.sh first ($X/e1_main/scores.json missing)"
REPEATS="${REPEATS:-3}"
say "reproducibility check"
"$PY" -I edit_code/extra/repro_check.py --run-dir "$R" --gpus "$GPUS" 2>&1 | tee "$X/logs/repro_check.log"
say "picks"
"$PY" -I edit_code/extra/rescore.py picks --run-dir "$R" 2>&1 | tee "$X/logs/rescore_picks.log"
for i in $(seq 1 "$REPEATS"); do
  say "re-score $i of $REPEATS"
  "$PY" -I edit_code/extra/score_configs.py --run-dir "$R" --gpus "$GPUS" --name "rescore_r$i" \
    --configs "$X/configs/picks" 2>&1 | tee -a "$X/logs/rescore_r$i.log"
done
"$PY" -I edit_code/extra/rescore.py summary --run-dir "$R" | tee "$X/rescore_summary.md"
say "done: $X/repro/report.md, $X/rescore_summary.md"
