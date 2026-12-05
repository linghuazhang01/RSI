#!/usr/bin/env bash
# Paper A iter-03 queue (2026-12-05, experiment_method/paper-a__FW-01-selfquant/iterations/iter-03/next_experiments.md),
# one step after the other on run $R (the GPU steps need all 8 GPUs):
#   check     CPU: post-pull git state, measurement-cache state, prereg check, B5 coarse-size check (16/32/64 traces)
#             -> $X/server_check_20261205/, $X/subset_rank_check.md
#   n3        N3 generations 4-5 (run_method.sh 3; resumes the started run; skipped when gen_05 is done)
#   q0star    Q_0* (run_q0star.sh: GPTQ damping 0.001 / 0.05 / 0.1)                     -> $X/q0star.md
#   e4b       E4b (run_ablation.sh b: no archive, 1 generation x 40 sessions), then its 40 candidates on the selection
#             set (diagnose_levers.py)                                                  -> $X/diagnose/e4b/
#   diag      the mask-swap batch M1-M3 (make_blind.py diag-mask + score_configs.py)    -> $X/diag_mask/scores.json
#   b5a       B5(a) EvoPress-style, seeds $SEEDS, LAM (default 32), COARSE required (set from subset_rank_check.md by
#             the rule written before it was seen), 41 full evaluations each            -> $X/b5a_s*/
#   diagnose  run_diagnose.sh again (D1/D2 with N3, the 2026-12-05 group-type tables, diag_mask rows)
#   pack      the selection-set results above -> experiment_records/paper-a-iter03-results-<time>.tar.gz
#
#   nohup edit_code/extra/run_iter03.sh > experiment_records/iter03.out 2>&1 &                 # check n3 q0star e4b diag
#   nohup env COARSE=<n> STEPS="b5a diagnose pack" edit_code/extra/run_iter03.sh > experiment_records/iter03_b5a.out 2>&1 &
#
# Before the first `git pull` of these scripts, record the server's state (next_experiments.md step 0a); `check`
# adds the post-pull state (ORIG_HEAD = the commit before the pull).
# Blind rule: N3's and E4b's outputs end with their report-set KL; they go to $X/logs/critical_n3.log and
# $X/logs/e4b.log. Do not open or send those logs, nor any report_kl/; `pack` leaves them out.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
STEPS="${STEPS:-check n3 q0star e4b diag}"
SEEDS="${SEEDS:-0 1 2}"
LAM="${LAM:-32}"
FULL_EVALS="${FULL_EVALS:-40}"      # B5(a): 40 full evaluations after the start (41 in all); change only for tests
export PY R GPUS
need_run
mkdir -p "$X/logs"
CHK="$X/server_check_20261205"
E4B="$RUNS/${RID_PREFIX}_kl_40x1_g1_noiter"
N3="$(method_run 3)"

wait_idle() {   # the previous step's vLLM servers can take a few seconds to leave the GPUs
  [ "${NO_GPU_CHECK:-0}" = 1 ] && return 0
  for _ in $(seq 1 30); do
    [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)" -eq 0 ] && return 0
    sleep 10
  done
  need_idle_gpus
}

for step in $STEPS; do
  case "$step" in
    check)
      mkdir -p "$CHK"
      say "check: git state after the pull, cache state, prereg, coarse-size check (CPU)"
      { echo "HEAD $(git log -1 --format='%H %cd')"
        echo "ORIG_HEAD $(git rev-parse -q --verify ORIG_HEAD || echo none)"
        git reflog -n 10; } > "$CHK/post_pull_head.txt" 2>&1 || true
      git status -s > "$CHK/post_pull_status.txt" 2>&1 || true
      git diff > "$CHK/post_pull_local.patch" 2>&1 || true
      { for f in $(find "$R" "$N3" -name herr_cache.json 2>/dev/null || true) "$X/tables/hessian_full.json"; do
          [ -e "$f" ] || continue
          "$PY" -I -c "import json,os,sys,time; p=sys.argv[1]; t=os.stat(p).st_mtime
print(p, time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t)), os.path.getsize(p), 'bytes,',
      len(json.load(open(p))), 'entries')" "$f"
        done; } > "$CHK/cache_state.txt" 2>&1 || say "WARNING: cache state incomplete, see $CHK/cache_state.txt"
      "$PY" -I edit_code/extra/prereg.py check > "$CHK/prereg_check_post_pull.txt" 2>&1 || \
        say "WARNING: prereg check failed, see $CHK/prereg_check_post_pull.txt"
      "$PY" -I edit_code/extra/subset_rank_check.py --run-dir "$R" --sizes 16,32,64 | tee "$X/subset_rank_check.md"
      say "check done: send $CHK/ and $X/subset_rank_check.md; COARSE for b5a comes from the rule in next_experiments.md" ;;
    n3)
      wait_idle
      if [ -f "$N3/gen_05/incumbent.json" ]; then say "N3 already has generation 5: skipped"
      else
        say "N3: run_method.sh 3 (output in $X/logs/critical_n3.log; it ends with report-set KL: do not open)"
        bash edit_code/extra/run_method.sh 3 >> "$X/logs/critical_n3.log" 2>&1 || \
          die "N3 failed: look at the last lines of $X/logs/critical_n3.log above the report-set summary"
        say "N3 finished"
      fi ;;
    q0star)
      wait_idle
      if [ -f "$X/q0star.md" ]; then say "Q_0* done ($X/q0star.md): skipped"
      else say "Q_0*: run_q0star.sh"; bash edit_code/extra/run_q0star.sh; fi ;;
    e4b)
      wait_idle
      if [ -f "$E4B/gen_01/incumbent.json" ]; then say "E4b already ran ($E4B): skipped"
      else
        say "E4b: run_ablation.sh b (output in $X/logs/e4b.log; it ends with report-set KL: do not open)"
        bash edit_code/extra/run_ablation.sh b >> "$X/logs/e4b.log" 2>&1 || \
          die "E4b failed: look at the last lines of $X/logs/e4b.log above the report-set summary"
      fi
      say "E4b candidates on the selection set -> $X/diagnose/e4b/"
      "$PY" -I edit_code/extra/diagnose_levers.py --run "E4b=$E4B" --max-gen 1 --out "$X/diagnose/e4b" ;;
    diag)
      wait_idle
      [ -f "$X/configs/blind/b4c_best.json" ] || die "$X/configs/blind/b4c_best.json missing (make_blind.py pick-b4c)"
      say "mask-swap batch: make_blind.py diag-mask, then score M1-M3 on the selection set"
      "$PY" -I edit_code/extra/make_blind.py diag-mask --run-dir "$R" | tee "$X/logs/diag_mask_build.log"
      "$PY" -I edit_code/extra/score_configs.py --run-dir "$R" --gpus "$GPUS" --name diag_mask \
        --configs "$X/configs/diag_mask" 2>&1 | tee -a "$X/logs/diag_mask.log" ;;
    b5a)
      [ -n "${COARSE:-}" ] || die "set COARSE=<coarse traces> (from subset_rank_check.md by the pre-written rule)"
      for s in $SEEDS; do
        wait_idle
        if [ -f "$X/b5a_s$s/best_full40.json" ] || { [ "$FULL_EVALS" != 40 ] && [ -f "$X/b5a_s$s/best.json" ]; }; then
          say "B5(a) seed $s done: skipped"; continue
        fi
        say "B5(a) EvoPress-style seed $s (lam $LAM, coarse $COARSE traces, $FULL_EVALS full evaluations after the start)"
        "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer evopress --start uniform \
          --lam "$LAM" --coarse-traces "$COARSE" --full-evals "$FULL_EVALS" --seed "$s" --name "b5a_s$s" 2>&1 | \
          tee -a "$X/logs/b5a_s$s.log"
      done ;;
    diagnose)
      say "run_diagnose.sh (CPU)"
      bash edit_code/extra/run_diagnose.sh ;;
    pack)
      T="$(date +%Y%m%d_%H%M)"
      ST="$(mktemp -d)/paper-a-iter03-results-$T"
      mkdir -p "$ST"
      add() { for f in "$@"; do
          [ -e "$f" ] || continue
          case "$f" in *report_kl*|*critical_n3.log|*e4b.log) continue ;; esac
          mkdir -p "$ST/$(dirname "$f")"; cp -R "$f" "$ST/$f"
        done; }
      add "$CHK" "$X/subset_rank_check.md" "$X/subset_rank_check.json" "$X/q0star.md" "$X"/q0star_damp*/scores.json \
          "$X/diagnose/e4b" "$X/diag_mask/scores.json" "$X/configs/diag_mask" "$X/logs/diag_mask_build.log" \
          "$X/diagnose/iter01" "$N3/state.json" "$N3"/gen_*/incumbent.json "$E4B/state.json" "$E4B/gen_01/incumbent.json"
      for s in $SEEDS; do
        add "$X/b5a_s$s/search.json" "$X/b5a_s$s/best_full40.json" "$X/b5a_s$s/best_gen00.json" "$X/b5a_s$s/wall.json" \
            "$X/logs/b5a_s$s.log"
      done
      if find "$ST" -path '*report_kl*' | grep -q .; then die "report_kl in the pack: not written"; fi
      { echo "Paper A iter-03 results (selection set only), packed $T on $(hostname)"
        echo "git HEAD $(git log -1 --format='%H %cd')"
        echo "not included on purpose: report_kl/, $X/logs/critical_n3.log, $X/logs/e4b.log"; } > "$ST/README.txt"
      "$PY" -I -c "import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
lines = [hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + str(p.relative_to(root))
         for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS.txt']
(root / 'SHA256SUMS.txt').write_text('\n'.join(lines) + '\n')" "$ST"
      mkdir -p "$RUNS"
      OUTF="$RUNS/paper-a-iter03-results-$T.tar.gz"
      tar -czf "$OUTF" -C "$(dirname "$ST")" "$(basename "$ST")"
      say "packed $(find "$ST" -type f | wc -l | tr -d ' ') files -> $OUTF (send this file)" ;;
    *) die "unknown step $step (check, n3, q0star, e4b, diag, b5a, diagnose, pack)" ;;
  esac
done
say "done ($STEPS)"
