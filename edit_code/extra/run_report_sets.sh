#!/usr/bin/env bash
# Step 1 (2026-12-03): the three report KL sets on the main run, the main run's report scores, and the coarse-size
# check for B5 (CPU). Do this BEFORE cloning any new run (clones link report_sets/).
#   edit_code/extra/run_report_sets.sh
#   -> $R/report_sets/{heldout_math,ood_code,ood_instruction_following}/, $R/report_kl/summary.json (table on stdout),
#      $R/extra/subset_rank_check.json
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_idle_gpus
mkdir -p "$X/logs"
say "report sets (3 generations by M_0)"
"$PY" -I edit_code/extra/heldout_traces.py --run-dir "$R" --gpus "$GPUS" 2>&1 | tee -a "$X/logs/report_sets.log"
"$PY" -I edit_code/extra/heldout_traces.py --run-dir "$R" --gpus "$GPUS" --pool simple_code_pool 2>&1 | \
  tee -a "$X/logs/report_sets.log"
"$PY" -I edit_code/extra/heldout_traces.py --run-dir "$R" --gpus "$GPUS" --pool simple_instruction_following_pool 2>&1 | \
  tee -a "$X/logs/report_sets.log"
need_report_sets
say "main run: Q_0 and every generation's incumbent on the report sets"
"$PY" -I edit_code/extra/report_run.py --run-dir "$R" --gpus "$GPUS" 2>&1 | tee "$X/logs/report_run.log"
say "coarse-stage size for B5 (CPU)"
"$PY" -I edit_code/extra/subset_rank_check.py --run-dir "$R" | tee "$X/subset_rank_check.md"
say "done"
