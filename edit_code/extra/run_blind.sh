#!/usr/bin/env bash
# Step 2 (2026-12-03): the blind fixed-code baselines B1-B4, the tuned grid B4(c) and the distilled recipe on run $R
# (the main run; later also the W3 run and the second model: R=<that run> edit_code/extra/run_blind.sh).
#   1. full_table.py: Hessian error of every group at bits {2,3,4,8} x g {32,64,128} (GPU, cached, resumable)
#   2. make_blind.py build (CPU) -> $R/extra/configs/{blind,b4c_grid,distilled}/
#   3. score blind + distilled, and the 27 grid cells, on the SELECTION set; pick B4(c) = the best cell
#   Held-out / out-of-domain scores come later in run_final.sh (after delta is frozen), never here.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_idle_gpus
mkdir -p "$X/logs"
say "full measured table"
"$PY" -I edit_code/extra/full_table.py --run-dir "$R" --gpus "$GPUS" 2>&1 | tee -a "$X/logs/full_table.log"
"$PY" -I edit_code/extra/make_blind.py build --run-dir "$R" 2>&1 | tee "$X/logs/make_blind.log"
say "score blind + distilled (selection set)"
CF=(); for d in blind distilled; do ls "$X/configs/$d"/*.json > /dev/null 2>&1 && CF+=("$X/configs/$d"); done
[ "${#CF[@]}" -gt 0 ] || die "make_blind wrote no configs (see $X/logs/make_blind.log)"
"$PY" -I edit_code/extra/score_configs.py --run-dir "$R" --gpus "$GPUS" --name blind \
  --configs "${CF[@]}" 2>&1 | tee -a "$X/logs/score_blind.log"
say "score the B4(c) grid (selection set)"
"$PY" -I edit_code/extra/score_configs.py --run-dir "$R" --gpus "$GPUS" --name b4c_grid \
  --configs "$X/configs/b4c_grid" 2>&1 | tee -a "$X/logs/score_b4c.log"
"$PY" -I edit_code/extra/make_blind.py pick-b4c --run-dir "$R" | tee "$X/b4c_pick.md"
say "done: $X/blind/scores.json, $X/b4c_grid/scores.json, $X/configs/blind/b4c_best.json"
