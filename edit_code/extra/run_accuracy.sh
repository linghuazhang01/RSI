#!/usr/bin/env bash
# Step 8 (2026-12-03): accuracy (MATH-500, AIME24/25, GPQA-Diamond, IFEval; eval_tasks.sh) of the final models.
#   edit_code/extra/run_accuracy.sh noise     # first, in week 1: BF16, Q_0 and the main run's generation 5, to measure
#                                             # the BF16 - Q_0 gaps and the noise that fix the sample counts
#   edit_code/extra/run_accuracy.sh final     # after run_final.sh: N1, the best blind (B4(c)), the best search seed
#   TASKS="aime24:16 aime25:16 math500:4 gpqa_diamond:8 ifeval:1" (default; set the counts from the noise step)
# Checkpoints: the run's exported models when they exist, else exported to $EXPORT (default /data/selfquant_ckpt).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
WHAT="${1:?usage: run_accuracy.sh <noise|final>}"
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
case "$WHAT" in
  noise)
    edit_code/extra/eval_tasks.sh "$BF16" bf16 "$GPUS"
    edit_code/extra/eval_tasks.sh "$R/baseline/q0/model" q0 "$GPUS"
    edit_code/extra/eval_tasks.sh "$(inc_model "$R/gen_05/incumbent.json")" orig_gen05 "$GPUS"
    "$PY" -I edit_code/extra/aime_compare.py --tasks aime24,aime25,math500,gpqa_diamond,ifeval \
      --ref bf16=eval/results/acc_bf16 q0=eval/results/acc_q0 orig_gen05=eval/results/acc_orig_gen05 | \
      tee "$X/accuracy_noise.md" ;;
  final)
    N1="$(method_run 1)"
    edit_code/extra/eval_tasks.sh "$(inc_model "$N1/gen_05/incumbent.json")" n1 "$GPUS"
    edit_code/extra/eval_tasks.sh "$(export_cfg "$X/configs/final/b4c_best.json" b4c)" b4c_best "$GPUS"
    BEST="$("$PY" -I -c "import json
s=json.load(open('$X/final_summary.json'))
import glob
rows={}
for f in glob.glob('$X/final_heldout_math_r*/scores.json'):
    for r in json.load(open(f))['rows']:
        if r['cid'].startswith(('b5a_','b6_')) and r['kl'] is not None: rows.setdefault(r['cid'],[]).append(r['kl'])
print(min(rows, key=lambda k: sum(rows[k])/len(rows[k])) if rows else '')")"
    [ -n "$BEST" ] && edit_code/extra/eval_tasks.sh "$(export_cfg "$X/configs/final/$BEST.json" "$BEST")" "$BEST" "$GPUS"
    "$PY" -I edit_code/extra/aime_compare.py --tasks aime24,aime25,math500,gpqa_diamond,ifeval \
      --ref q0=eval/results/acc_q0 n1=eval/results/acc_n1 b4c_best=eval/results/acc_b4c_best \
      ${BEST:+$BEST=eval/results/acc_$BEST} bf16=eval/results/acc_bf16 | tee "$X/accuracy_final.md" ;;
  *) die "argument must be noise or final" ;;
esac
