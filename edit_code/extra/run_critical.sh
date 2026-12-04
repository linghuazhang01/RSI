#!/usr/bin/env bash
# The three results that decide Paper A's direction (2026-12-04, experiment_method/paper-a__FW-01-selfquant/
# iterations/iter-01/next_experiments.md), one after the other on run $R (each needs all 8 GPUs):
#   b4c  B4(c), the tuned 27-cell grid: run_blind.sh (resumable; skipped when $R/extra/b4c_pick.md exists)  -> gate G1
#   b6   B6 tool_random, seeds $SEEDS (default 0 1 2): exactly run_search.sh's B6 command, so a later
#        run_search.sh evals reads these evaluations from cache and only adds B5(a)                       -> gate G2a
#   n3   N3: run_method.sh 3 (resumes the started run: launch.sh skips finished steps)                     -> N1-N3 complete
# Run edit_code/extra/run_diagnose.sh first (CPU, minutes): b4c rewrites the files whose timestamps D4 reads.
#   nohup edit_code/extra/run_critical.sh > experiment_records/critical.out 2>&1 &
#   STEPS="b6 n3" edit_code/extra/run_critical.sh      # a subset, in the given order
# Blind rule: N3's output (it ends with N3's report-set KL) goes to $R/extra/logs/critical_n3.log, not to this
# script's output; do not open or send that log, nor N3's launch log. Send back the files listed at the end.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
STEPS="${STEPS:-b4c b6 n3}"
SEEDS="${SEEDS:-0 1 2}"
export PY R GPUS
need_run
mkdir -p "$X/logs"
[ -f "$X/diagnose/iter01/d4_cache.md" ] || [ "${FORCE:-0}" = 1 ] || \
  die "run edit_code/extra/run_diagnose.sh first (it reads timestamps that run_blind.sh rewrites), or set FORCE=1"

wait_idle() {   # the previous step's vLLM servers can take a few seconds to leave the GPUs
  [ "${NO_GPU_CHECK:-0}" = 1 ] && return 0
  for _ in $(seq 1 30); do
    [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)" -eq 0 ] && return 0
    sleep 10
  done
  need_idle_gpus
}

for step in $STEPS; do
  wait_idle
  case "$step" in
    b4c)
      if [ -f "$X/b4c_pick.md" ]; then say "B4(c) already picked ($X/b4c_pick.md): skipped"
      else say "B4(c): run_blind.sh"; bash edit_code/extra/run_blind.sh; fi ;;
    b6)
      for s in $SEEDS; do
        say "B6 tool_random seed $s"
        "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer tool_random --start uniform \
          --gens 5 --seed "$s" --name "b6_s$s" 2>&1 | tee -a "$X/logs/b6_s$s.log"
      done ;;
    n3)
      say "N3: run_method.sh 3 (output in $X/logs/critical_n3.log; it ends with report-set KL: do not open)"
      bash edit_code/extra/run_method.sh 3 >> "$X/logs/critical_n3.log" 2>&1 || \
        die "N3 failed: look at the last lines of $X/logs/critical_n3.log above the report-set summary"
      say "N3 finished" ;;
    *) die "unknown step $step (b4c, b6 or n3)" ;;
  esac
done

say "done. Send back (selection set only):"
for f in "$X/b4c_pick.md" "$X/b4c_grid/scores.json" "$X"/b6_s*/search.json; do [ -e "$f" ] && echo "  $f"; done
N3="$(method_run 3)"
for f in "$N3/state.json" "$N3"/gen_*/incumbent.json; do [ -e "$f" ] && echo "  $f"; done
echo "  then rerun edit_code/extra/run_diagnose.sh (adds N3 to D1/D2) and send $X/diagnose/iter01/"
