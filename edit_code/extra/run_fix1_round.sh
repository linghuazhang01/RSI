#!/usr/bin/env bash
# Paper A fix1 round queue (2026-12-09, plan/prereg/paper_a_fix1.md), modelled on run_iter03.sh; one step after the
# other on the main run $R (the GPU steps need all 8 GPUs). Every step skips what is already done and the scripts it
# calls resume their own runs. VER is fixed to fix1 here: the registered runs are never resumed or overwritten.
#   check     CPU: git state, prereg check, the inputs of the steps below                -> $X/fix1_round/check.txt
#   n1 n2 n3  fix1 method runs (VER=fix1 run_method.sh k; skipped when gen_05 exists)       -> <N_k>_fix1/
#   e4b       fix1 no-archive ablation (VER=fix1 run_ablation.sh b: 1 gen x 40 sessions, 5 batches of 8), then its
#             candidates on the selection set (diagnose_levers.py)                         -> $X/diagnose/e4b_fix1/
#   preview   selection set only: fix1 N1-N3 (with the registered N1-N3 for reference) vs Q_0 / B4(c), E4b
#             -> $X/fix1_round/preview_fix1.md. STOP HERE: the user decides before the W3 work package.
#   curves    (2026-12-11, not in the default STEPS) CPU: proposal_curves.py on the fix1 N1-N3 and every search
#             baseline with a search.json (selection set only) -> $X/proposal_curves_fix1/
#   freeze    (2026-12-11, not in the default STEPS) CPU: freeze_manifest.py freeze for VER=fix1 with run_final.sh's
#             inputs (NO_B5A, ACC_N (default "1 2 3" since 2026-12-12), ACC_BASELINES (2026-12-12, default all:
#             which search-baseline seeds run_accuracy.sh evaluates, fixed here before unblinding), REPEATS
#             (default 3, run_final.sh's) from the environment; FREEZE_ARGS e.g.
#             --allow-dirty, --no-accuracy) -> $X/freeze_fix1.json. (2026-12-11, review) It refuses without
#             accuracy_tasks.txt / accuracy_margins.json unless FREEZE_ARGS=--no-accuracy.
#             Run it before run_final.sh, after every baseline seed to be judged has finished: run_final.sh refuses
#             to pick or score without a matching manifest. (2026-12-12, review) It runs prereg.py check first and
#             warns about every registered input that is absent (N1-N3, b6_s0..2, b5b_s0..2, b5a_s0..2 unless
#             NO_B5A=1): run_final.sh would refuse those without ALLOW_PARTIAL=1
#   w3freeze  (2026-12-12, review; not in the default STEPS) CPU: freeze_manifest.py freeze --w3 on W3-1 (needs W3_VER)
#             with run_w3_final.sh's inputs (the finished W3 runs, REPEATS (default 3), W3_VER, $X/accuracy_tasks.txt;
#             FREEZE_ARGS e.g. --allow-dirty) -> <W3-1>/extra/freeze_w3.json. Run it after w3 w3grid w3b6 and before
#             run_w3_final.sh / run_accuracy.sh w3, which refuse without a matching W3 manifest
#   w3        W3-1 and W3-2 (run_w3.sh 1, 2; W3_K="1 2 3" adds the exploratory third). Needs W3_VER=fix1 (W3 runs
#             with the fix1 settings, tags ..._w3_n<k>_fix1) or W3_VER=registered (no suffix, the registered editor
#             settings): paper_a_fix1.md does not say it in so many words, so the user chooses.
#   w3grid    on W3-1: the full table (its values are memoised in the shared prep/ cache), blind baselines and
#             the 27-cell knapsack grid on the selection set, B4(c) (run_blind.sh)
#   w3b6      on W3-1: one random-tool search (B6) seed W3_B6_SEED (default 0), search_baseline.py directly (no
#             EvoPress-style run is started)                                                 -> <W3-1>/extra/b6_s0/
#   pack      the selection-set outputs above -> $RUNS/paper-a-fix1-round-<time>.tar.gz (send this file); W3 outputs
#             only with W3_VER set; README.txt lists VER, W3_VER, what was and was not included
# Skips use run_done (_common.sh): a run counts as finished at genNN/done in state.json, not at incumbent.json.
#
#   nohup edit_code/extra/run_fix1_round.sh > experiment_records/fix1_round.out 2>&1 &     # check n1 n2 n3 e4b preview
#   nohup env W3_VER=fix1 STEPS="w3 w3grid w3b6 pack" edit_code/extra/run_fix1_round.sh > experiment_records/fix1_w3.out 2>&1 &
#
# Blind rule: a method run's log ends with report-set KL lines ([report] ...). The outputs of n1-n3, e4b and w3 go to
# $X/logs/fix1_n<k>.log, $X/logs/e4b_fix1.log, $X/logs/w3_n<k><suffix>.log: do not open or send them, nor any
# report_kl/ or the runs' own log files; on a failure this script prints the last lines WITHOUT the [report] lines.
# The final comparison (report sets) is not part of this queue: run_final.sh / run_w3_final.sh.
if [ -n "${VER:-}" ] && [ "$VER" != fix1 ]; then echo "run_fix1_round.sh: VER=$VER, expected fix1 (or unset)" >&2; exit 1; fi
export VER=fix1
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
STEPS="${STEPS:-check n1 n2 n3 e4b preview}"
W3_K="${W3_K:-1 2}"
export PY R GPUS
need_run
mkdir -p "$X/logs" "$X/fix1_round"
OUT="$X/fix1_round"
E4B="$RUNS/${RID_PREFIX}_kl_40x1_g1_noiter$VER_SUF"
case "${W3_VER:-}" in
  fix1) W3_SUF="_fix1" ;;
  registered) W3_SUF="" ;;
  "") W3_SUF="" ;;
  *) die "W3_VER must be fix1 or registered" ;;
esac
W3_1="$RUNS/${RID_PREFIX}_kl_8x1_g5_w3_n1$W3_SUF"
SCRIPTS="${SCRIPTS:-edit_code/extra}"   # where run_method / run_ablation / run_w3 / run_blind live (tests: fakes)

wait_idle() {   # the previous step's vLLM servers can take a few seconds to leave the GPUs
  # 2026-12-09 (audit): nvidia-smi is required; a failing call counts as 'not idle'; die after the last try
  [ "${NO_GPU_CHECK:-0}" = 1 ] && return 0
  command -v nvidia-smi > /dev/null || die "nvidia-smi not found (NO_GPU_CHECK=1 only for laptop tests)"
  local out
  for _ in $(seq 1 "${IDLE_TRIES:-30}"); do
    if out="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)"; then
      [ "$(printf '%s' "$out" | grep -c . || true)" -eq 0 ] && return 0
    fi
    sleep "${IDLE_SLEEP:-10}"
  done
  die "GPUs not idle, or nvidia-smi failing, after ${IDLE_TRIES:-30} tries"
}
blind_tail() {   # <log>: the last lines of a run log without the report-set lines
  grep -v -i -e '\[report\]' -e 'report_kl' -e 'report-set' -e 'heldout_math' -e 'ood_code' -e 'ood_instruction' "$1" \
    | tail -25 >&2 || true
}
need_w3_ver() { [ -n "${W3_VER:-}" ] || die "set W3_VER=fix1 or W3_VER=registered (which editor settings the W3 runs use)"; }

for step in $STEPS; do
  case "$step" in
    check)
      say "check: git state, prereg, inputs (CPU)"
      { echo "HEAD $(git log -1 --format='%H %cd')"; git status -s | grep -v '^ D ' || true
        "$PY" -I edit_code/extra/prereg.py check 2>&1 || echo "PREREG CHECK FAILED"
        for k in 1 2 3; do d="$(method_run $k)"; echo "N$k fix1: $d $(run_done "$d" 5 && echo done || echo todo)"; done
        echo "E4b fix1: $E4B $(run_done "$E4B" 1 && echo done || echo todo)"
        echo "B4(c) main: $([ -f "$X/configs/blind/b4c_best.json" ] && echo present || echo MISSING)"
        for s in 0 1 2; do echo "b5b_s$s/best_gpuh.json: $([ -f "$X/b5b_s$s/best_gpuh.json" ] && echo present || echo missing)"
          echo "b6_s$s/best_gen05.json: $([ -f "$X/b6_s$s/best_gen05.json" ] && echo present || echo missing)"
          echo "tpe2_s$s/best_gen05.json: $([ -f "$X/tpe2_s$s/best_gen05.json" ] && echo present || echo missing)"
          echo "arch_s$s/best_gen05.json: $([ -f "$X/arch_s$s/best_gen05.json" ] && echo present || echo missing)"; done
        echo "freeze manifest: $([ -f "$X/freeze_$VER.json" ] && echo present || echo 'not written (STEPS=freeze)')"
      } > "$OUT/check.txt" 2>&1
      grep -q "PREREG CHECK FAILED" "$OUT/check.txt" && die "prereg check failed, see $OUT/check.txt"
      say "check done: $OUT/check.txt" ;;
    n1|n2|n3)
      k="${step#n}"; d="$(method_run "$k")"
      wait_idle
      if run_done "$d" 5; then say "N$k fix1 already finished generation 5: skipped"
      else
        say "N$k fix1: run_method.sh $k (output in $X/logs/fix1_n$k.log; it holds report-set KL: do not open)"
        bash "$SCRIPTS/run_method.sh" "$k" >> "$X/logs/fix1_n$k.log" 2>&1 || {
          blind_tail "$X/logs/fix1_n$k.log"; die "N$k fix1 failed (last lines above, report-set lines removed)"; }
        say "N$k fix1 finished"
      fi ;;
    e4b)
      wait_idle
      if run_done "$E4B" 1; then say "E4b fix1 already finished ($E4B): skipped"
      else
        say "E4b fix1: run_ablation.sh b (output in $X/logs/e4b_fix1.log; it holds report-set KL: do not open)"
        bash "$SCRIPTS/run_ablation.sh" b >> "$X/logs/e4b_fix1.log" 2>&1 || {
          blind_tail "$X/logs/e4b_fix1.log"; die "E4b fix1 failed (last lines above, report-set lines removed)"; }
      fi
      say "E4b fix1 candidates on the selection set -> $X/diagnose/e4b_fix1/"
      "$PY" -I edit_code/extra/diagnose_levers.py --run "E4b=$E4B" --max-gen 1 --out "$X/diagnose/e4b_fix1" ;;
    preview)
      MR=(); REF=()
      for k in 1 2 3; do
        d="$(method_run "$k")"; [ -d "$d" ] && MR+=("n${k}_fix1=$d")
        d="$RUNS/${RID_PREFIX}_${N_TAG[$((k - 1))]}"; [ -d "$d" ] && REF+=("n$k=$d")
      done
      EA=(); [ -d "$E4B" ] && EA=(--e4b-run "$E4B")
      "$PY" -I edit_code/extra/final_compare.py preview --run-dir "$R" --method-runs ${MR[@]+"${MR[@]}"} \
        --ref-runs ${REF[@]+"${REF[@]}"} ${EA[@]+"${EA[@]}"} --out "$OUT/preview_fix1.md"
      say "STOP: selection-set preview in $OUT/preview_fix1.md; the W3 work package waits for the user's decision" ;;
    curves)
      # 2026-12-11: selection-set diagnostic curves of the fix1 method runs and every search baseline present (CPU;
      # proposal_curves.py refuses report-set paths) -> $X/proposal_curves_fix1/
      MR=()
      for k in 1 2 3; do d="$(method_run "$k")"; [ -d "$d" ] && MR+=("n${k}_fix1=$d"); done
      "$PY" -I edit_code/extra/proposal_curves.py --run-dir "$R" --method-runs ${MR[@]+"${MR[@]}"} --tag "$VER" \
        > "$OUT/curves.out" 2>&1 || { tail -20 "$OUT/curves.out" >&2; die "curves failed"; }
      say "curves done: $X/proposal_curves_$VER/curves.md" ;;
    freeze)
      # 2026-12-11: the freeze-before-unblinding manifest of the fix1 final comparison, with the inputs run_final.sh
      # derives for VER=fix1 (finished N1-N3 and E4b / E4c, NO_B5A, ACC_N); CPU only, reads no report-set file.
      # Extra flags (e.g. --allow-dirty, --force) via FREEZE_ARGS.
      MR=(); E=(); NB=()
      for k in 1 2 3; do d="$(method_run "$k")"; run_done "$d" 5 && MR+=("n$k=$d"); done
      [ "${#MR[@]}" -gt 0 ] || die "freeze: no finished fix1 method run"
      # 2026-12-12 (review): the pre-registration must check, and every registered input should be there
      "$PY" -I edit_code/extra/prereg.py check || die "freeze: pre-registration missing or changed"
      for k in 1 2 3; do run_done "$(method_run "$k")" 5 || say "WARNING freeze: N$k fix1 not finished ($(method_run "$k"))"; done
      for s in 0 1 2; do
        [ -f "$X/b6_s$s/best_gen05.json" ] || say "WARNING freeze: b6_s$s/best_gen05.json missing"
        [ -f "$X/b5b_s$s/best_gpuh.json" ] || say "WARNING freeze: b5b_s$s/best_gpuh.json missing"
        [ "${NO_B5A:-0}" = 1 ] || [ -f "$X/b5a_s$s/best_full40.json" ] || say "WARNING freeze: b5a_s$s/best_full40.json missing"
      done
      E4C="$RUNS/${RID_PREFIX}_kl_40x1_g1_notools$VER_SUF"
      if run_done "$E4B" 1; then E+=(--e4b-run "$E4B"); fi
      if run_done "$E4C" 1; then E+=(--e4c-run "$E4C"); fi
      [ "${NO_B5A:-0}" = 1 ] && NB=(--no-b5a)
      # shellcheck disable=SC2086
      "$PY" -I edit_code/extra/freeze_manifest.py freeze --run-dir "$R" --method-runs "${MR[@]}" ${E[@]+"${E[@]}"} \
        --tag "$VER" ${NB[@]+"${NB[@]}"} --acc-n "${ACC_N:-1 2 3}" --acc-baselines "${ACC_BASELINES:-all}" \
        --repeats "${REPEATS:-3}" ${FREEZE_ARGS:-} || \
        die "freeze failed (see above)"
      say "freeze done: $X/freeze_$VER.json (run_final.sh verifies it before scoring)" ;;
    w3freeze)
      # 2026-12-12 (review): the freeze-before-unblinding manifest of the W3 judgment, with run_w3_final.sh's inputs
      # (W3 runs of W3_VER that finished generation 5); CPU only, reads no report-set file
      need_w3_ver
      run_done "$W3_1" 5 || die "w3freeze: W3-1 has not finished generation 5 ($W3_1)"
      "$PY" -I edit_code/extra/prereg.py check || die "w3freeze: pre-registration missing or changed"
      [ -f "$W3_1/extra/configs/blind/b4c_best.json" ] || say "WARNING w3freeze: no W3 B4(c) (STEPS=w3grid first)"
      [ -f "$W3_1/extra/b6_s${W3_B6_SEED:-0}/best_gen05.json" ] || say "WARNING w3freeze: no W3 B6 seed (STEPS=w3b6 first)"
      WR=()
      for k in 1 2 3; do
        d="$RUNS/${RID_PREFIX}_kl_8x1_g5_w3_n$k$W3_SUF"
        if run_done "$d" 5; then WR+=("w3n$k=$d"); elif [ "$k" != 3 ]; then say "WARNING w3freeze: W3-$k not finished ($d)"; fi
      done
      # shellcheck disable=SC2086
      "$PY" -I edit_code/extra/freeze_manifest.py freeze --w3 --run-dir "$W3_1" --w3-runs "${WR[@]}" \
        --w3-ver "$W3_VER" --acc-dir "$X" --repeats "${REPEATS:-3}" ${FREEZE_ARGS:-} || die "w3freeze failed (see above)"
      say "w3freeze done: $W3_1/extra/freeze_w3.json (run_w3_final.sh and run_accuracy.sh w3 verify it)" ;;
    w3)
      need_w3_ver
      for k in $W3_K; do
        wait_idle
        d="$RUNS/${RID_PREFIX}_kl_8x1_g5_w3_n$k$W3_SUF"
        if run_done "$d" 5; then say "W3-$k already finished generation 5: skipped"; continue; fi
        say "W3-$k: run_w3.sh $k (W3_VER=$W3_VER; output in $X/logs/w3_n$k$W3_SUF.log: do not open)"
        ( if [ "$W3_VER" = fix1 ]; then export VER=fix1; else unset VER; fi
          bash "$SCRIPTS/run_w3.sh" "$k" ) >> "$X/logs/w3_n$k$W3_SUF.log" 2>&1 || {
          blind_tail "$X/logs/w3_n$k$W3_SUF.log"; die "W3-$k failed (last lines above, report-set lines removed)"; }
      done ;;
    w3grid)
      need_w3_ver
      wait_idle
      run_done "$W3_1" 5 || die "W3-1 has not finished generation 5 ($W3_1)"
      if [ -f "$W3_1/extra/configs/blind/b4c_best.json" ]; then say "W3 B4(c) exists: skipped"
      else
        say "W3 blind baselines and the 27-cell grid on W3-1 (selection set): run_blind.sh"
        ( unset VER; R="$W3_1" bash "$SCRIPTS/run_blind.sh" )
      fi ;;
    w3b6)
      need_w3_ver
      wait_idle
      run_done "$W3_1" 5 || die "W3-1 has not finished generation 5 ($W3_1)"
      s="${W3_B6_SEED:-0}"
      mkdir -p "$W3_1/extra/logs"
      if [ -f "$W3_1/extra/b6_s$s/best_gen05.json" ]; then say "W3 B6 seed $s done: skipped"
      else
        say "W3 B6 (tool_random) seed $s on W3-1 (5 gens x 8, selection set)"
        "$PY" -I edit_code/extra/search_baseline.py --run-dir "$W3_1" --gpus "$GPUS" --proposer tool_random \
          --start uniform --gens 5 --seed "$s" --name "b6_s$s" 2>&1 | tee -a "$W3_1/extra/logs/b6_s$s.log"
      fi ;;
    pack)
      T="$(date +%Y%m%d_%H%M)"
      ST="$(mktemp -d)/paper-a-fix1-round-$T"
      mkdir -p "$ST"
      INC=(); SKIP=()
      add() { for f in "$@"; do
          [ -e "$f" ] || { SKIP+=("$f (absent)"); continue; }
          case "$f" in *report_kl*|*report_sets*|*/logs/*|*.log) SKIP+=("$f (blind rule)"); continue ;; esac
          mkdir -p "$ST/$(dirname "$f")"; cp -R "$f" "$ST/$f"; INC+=("$f")
        done; }
      add "$OUT/check.txt" "$OUT/preview_fix1.md" "$X/diagnose/e4b_fix1" "$E4B/state.json" "$E4B/summary.json" \
          "$E4B/gen_01/incumbent.json" "$X/freeze_$VER.json" "$X/proposal_curves_$VER"   # 2026-12-11
      for k in 1 2 3; do d="$(method_run "$k")"; add "$d/state.json" "$d/summary.json" "$d"/gen_*/incumbent.json; done
      # 2026-12-09 (audit): W3 outputs only when W3_VER says which W3 runs are meant
      if [ -n "${W3_VER:-}" ]; then
        for k in 1 2 3; do
          d="$RUNS/${RID_PREFIX}_kl_8x1_g5_w3_n$k$W3_SUF"
          add "$d/state.json" "$d/summary.json" "$d"/gen_*/incumbent.json "$d/baseline/budget.json" "$d/baseline/q0/record.json"
        done
        add "$W3_1/extra/b4c_pick.md" "$W3_1/extra/b4c_grid/scores.json" "$W3_1/extra/blind/scores.json" \
            "$W3_1/extra/configs/blind" "$W3_1/extra/b6_s${W3_B6_SEED:-0}/search.json" \
            "$W3_1/extra/b6_s${W3_B6_SEED:-0}/best_gen05.json" "$W3_1/extra/freeze_w3.json"   # 2026-12-12
      else
        SKIP+=("every W3 output (W3_VER not set)")
      fi
      # a copied directory may hold such files deeper down: removed and listed
      while IFS= read -r f; do
        SKIP+=("${f#"$ST"/} (blind rule, inside a copied directory)"); rm -rf "$f"
      done < <(find "$ST" -depth \( -path '*report_kl*' -o -path '*report_sets*' -o -path '*/logs' -o -path '*/logs/*' \
                 -o -name '*.log' \))
      if find "$ST" \( -path '*report_kl*' -o -path '*report_sets*' -o -path '*/logs' -o -path '*/logs/*' -o -name '*.log' \) | grep -q .; then
        die "report-set or log files in the pack: not written"
      fi
      { echo "Paper A fix1 round results (selection set only), packed $T on $(hostname)"
        echo "git HEAD $(git log -1 --format='%H %cd')"
        echo "VER=$VER W3_VER=${W3_VER:-unset}"
        echo "not included on purpose: report_kl/, report_sets/, every logs/ file (method runs log report-set KL)"
        echo "included:"; printf '  %s\n' ${INC[@]+"${INC[@]}"}
        echo "not included:"; printf '  %s\n' ${SKIP[@]+"${SKIP[@]}"}; } > "$ST/README.txt"
      say "pack: ${#INC[@]} included, ${#SKIP[@]} not included (W3_VER=${W3_VER:-unset}); the lists are in README.txt:"
      printf '  + %s\n' ${INC[@]+"${INC[@]}"}
      printf '  - %s\n' ${SKIP[@]+"${SKIP[@]}"}
      "$PY" -I -c "import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
lines = [hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + str(p.relative_to(root))
         for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS.txt']
(root / 'SHA256SUMS.txt').write_text('\n'.join(lines) + '\n')" "$ST"
      mkdir -p "$RUNS"
      OUTF="$RUNS/paper-a-fix1-round-$T.tar.gz"
      tar -czf "$OUTF" -C "$(dirname "$ST")" "$(basename "$ST")"
      say "packed $(find "$ST" -type f | wc -l | tr -d ' ') files -> $OUTF (send this file)" ;;
    *) die "unknown step $step (check, n1, n2, n3, e4b, preview, curves, freeze, w3, w3grid, w3b6, w3freeze, pack)" ;;
  esac
done
say "done ($STEPS)"
