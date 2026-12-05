#!/usr/bin/env bash
# Step 8 (2026-12-03): accuracy (MATH-500, AIME24/25, GPQA-Diamond, IFEval; eval_tasks.sh) of the final models.
# 2026-12-05 (F5, judge-03): S4 fixes the sample counts and margins BEFORE any SelfQuant accuracy is seen
# (revision_round3.md:303), so the noise step evaluates BF16 and Q_0 only:
#   edit_code/extra/run_accuracy.sh noise       # BF16 and Q_0 -> $X/accuracy_noise.md, $X/accuracy_margins.json (per
#                                               # family: m = (BF16 - Q_0) / 2, CI half-widths projected per sample count)
#   then write the chosen counts, once, to $X/accuracy_tasks.txt (one line, e.g. "aime24:32 aime25:32 math500:4
#   gpqa_diamond:8 ifeval:1"); the steps below refuse to run without it and use it as TASKS
#   edit_code/extra/run_accuracy.sh noise-orig  # the original-prompt main run's generation 5 (descriptive)
#   edit_code/extra/run_accuracy.sh final       # after run_final.sh: Q_0 again at the frozen counts, N$ACC_N (default 1;
#                                               # ACC_N="1 2 3" for all three, decided before any accuracy is seen),
#                                               # B4(c), the best search seed; per-family non-inferiority with Holm
#   TASKS="aime24:16 aime25:16 math500:4 gpqa_diamond:8 ifeval:1" (default of the noise step)
# Checkpoints: the run's exported models when they exist, else exported to $EXPORT (default /data/selfquant_ckpt).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
WHAT="${1:?usage: run_accuracy.sh <noise|noise-orig|final>}"
EXPORT="${EXPORT:-/data/selfquant_ckpt}"
need_run
need_idle_gpus
BF16="$("$PY" -I -c "import yaml;print(yaml.safe_load(open('$R/run_config.yaml'))['model_path'])")"
inc_model() { "$PY" -I -c "import json;print(json.load(open('$1'))['model_dir'])"; }
export_cfg() {   # <config.json> <name> -> prints the exported checkpoint dir
  "$PY" -I edit_code/extra/score_configs.py --run-dir "$R" --gpus "$GPUS" --name "export_$2" --no-score \
    --export-dir "$EXPORT" --configs "$1" >&2
  echo "$EXPORT/$(basename "$1" .json)"
}
frozen_tasks() {
  [ -f "$X/accuracy_margins.json" ] || die "run 'run_accuracy.sh noise' first ($X/accuracy_margins.json missing)"
  [ -s "$X/accuracy_tasks.txt" ] || die "write the sample counts chosen from $X/accuracy_noise.md to $X/accuracy_tasks.txt first"
  TASKS="$(head -1 "$X/accuracy_tasks.txt")"; export TASKS
  say "frozen TASKS: $TASKS"
}
ACC_TASKS="aime24,aime25,math500,gpqa_diamond,ifeval"
case "$WHAT" in
  noise)
    [ -s "$X/accuracy_tasks.txt" ] && die "$X/accuracy_tasks.txt exists: the counts are already frozen"
    edit_code/extra/eval_tasks.sh "$BF16" bf16 "$GPUS"
    edit_code/extra/eval_tasks.sh "$R/baseline/q0/model" q0 "$GPUS"
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" --write-margins "$X/accuracy_margins.json" \
      --ref bf16=eval/results/acc_bf16 q0=eval/results/acc_q0 | tee "$X/accuracy_noise.md" ;;
  noise-orig)
    frozen_tasks
    edit_code/extra/eval_tasks.sh "$(inc_model "$R/gen_05/incumbent.json")" orig_gen05 "$GPUS"
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" \
      --ref bf16=eval/results/acc_bf16 q0=eval/results/acc_q0 orig_gen05=eval/results/acc_orig_gen05 | \
      tee "$X/accuracy_noise_orig.md" ;;
  final)
    frozen_tasks
    [ -f "$X/final_summary.json" ] || die "run run_final.sh first ($X/final_summary.json missing)"
    edit_code/extra/eval_tasks.sh "$R/baseline/q0/model" q0 "$GPUS"        # Q_0 at the frozen counts
    REFS=(q0=eval/results/acc_q0)
    for k in ${ACC_N:-1}; do
      NK="$(method_run "$k")"
      edit_code/extra/eval_tasks.sh "$(inc_model "$NK/gen_05/incumbent.json")" "n$k" "$GPUS"
      REFS+=("n$k=eval/results/acc_n$k")
    done
    edit_code/extra/eval_tasks.sh "$(export_cfg "$X/configs/final/b4c_best.json" b4c)" b4c_best "$GPUS"
    REFS+=(b4c_best=eval/results/acc_b4c_best)
    BEST="$("$PY" -I -c "import json, glob
rows={}
for f in glob.glob('$X/final_heldout_math_r*/scores.json'):
    for r in json.load(open(f))['rows']:
        if r['cid'].startswith(('b5a_','b6_')) and r['kl'] is not None: rows.setdefault(r['cid'],[]).append(r['kl'])
print(min(rows, key=lambda k: sum(rows[k])/len(rows[k])) if rows else '')")"
    if [ -n "$BEST" ]; then
      edit_code/extra/eval_tasks.sh "$(export_cfg "$X/configs/final/$BEST.json" "$BEST")" "$BEST" "$GPUS"
      REFS+=("$BEST=eval/results/acc_$BEST")
    fi
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" --margins "$X/accuracy_margins.json" \
      --ref "${REFS[@]}" bf16=eval/results/acc_bf16 | tee "$X/accuracy_final.md" ;;
  *) die "argument must be noise, noise-orig or final" ;;
esac
