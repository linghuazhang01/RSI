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
#                                               # B4(c), the best search seed; per-family non-inferiority with Holm.
#                                               # (2026-12-11) first: freeze_manifest.py verify --accuracy-step (ACC_N,
#                                               # the counts and margins must be the frozen ones)
#                                               # (2026-12-12, review) and the run directories / config files it
#                                               # evaluates (N$ACC_N, B4(c), the best search seed) must be the frozen
#                                               # ones: --acc-runs / --acc-configs
#   TASKS="aime24:16 aime25:16 math500:4 gpqa_diamond:8 ifeval:1" (default of the noise step)
# Checkpoints: the run's exported models when they exist, else exported to $EXPORT (default /data/selfquant_ckpt).
# (2026-12-09) VER=fix1 final: the fix1 runs as n<k>_fix1, the inputs of run_final.sh's fix1 outputs
#   (final_summary_fix1.json, configs/final_fix1/, final_fix1_heldout_math_r*) -> $X/accuracy_final_fix1.md
#   edit_code/extra/run_accuracy.sh w3          # after run_w3_final.sh (R = the main run; VER as for run_w3.sh): W3's Q_0
#                                               # (w3_q0) first, its margins m = (BF16 - W3 Q_0) / 2 written before any
#                                               # W3 method accuracy is evaluated, then W3-1 / W3-2 and W3's B4(c);
#                                               # superiority over W3 Q_0 on aime + math500 -> $X/accuracy_w3$VER_SUF.md
#                                               # (2026-12-12, review) first: freeze_manifest.py verify --w3
#                                               # --accuracy-step on W3-1's freeze_w3.json (W3_VER = VER or registered;
#                                               # the counts, W3-1 / W3-2 and W3's B4(c) must be the frozen ones)
# (2026-12-09, audit) every export goes to $EXPORT/<name>_<config hash> with the exported config kept beside it in
# $EXPORT/_cfg/; an existing export directory without that record, or with another config's, is refused (the export
# reuses any directory holding a checkpoint of the right format, whatever its config). Every accuracy result directory
# gets provenance.json (config hash, TASKS); a directory holding another config's results is never written over.
# VER=fix1 final and w3: the shared baselines (Q_0, B4(c), best search seed; W3's Q_0 / B4(c)) reuse a result of the
# same config and TASKS, else run as <name>_<hash8>, a name (served-model name = generation cache) unique per config.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
WHAT="${1:?usage: run_accuracy.sh <noise|noise-orig|final|w3>}"
EXPORT="${EXPORT:-/data/selfquant_ckpt}"
need_run
need_idle_gpus
BF16="$("$PY" -I -c "import yaml;print(yaml.safe_load(open('$R/run_config.yaml'))['model_path'])")"
inc_model() { "$PY" -I -c "import json;print(json.load(open('$1'))['model_dir'])"; }
EVAL_TASKS="${EVAL_TASKS:-edit_code/extra/eval_tasks.sh}"   # (2026-12-09) overridable for the CPU tests only
ACC_RESULTS="${ACC_RESULTS:-eval/results}"                     # where eval_tasks.sh writes acc_<name>/
hash_of() {   # <config.json | incumbent / Q_0 record> -> its config hash
  "$PY" -I -c "import json,sys; sys.path.insert(0,'.'); from edit_code.common import config_hash
d=json.load(open(sys.argv[1])); print(d.get('config_hash') or config_hash(d['config'] if 'config' in d else d))" "$1"
}
export_cfg() {   # <config.json> <name> [run dir, default $R] -> prints the exported checkpoint dir $EXPORT/<name>_<hash>
  local h c dst
  h="$(hash_of "$1")" || die "no config hash for $1"; c="$EXPORT/_cfg/$2_$h.json"; dst="$EXPORT/$2_$h"
  if [ -e "$dst" ]; then
    [ -f "$c" ] && [ "$(hash_of "$c")" = "$h" ] || die "$dst exists without the record of its config ($c): move it away"
  fi
  mkdir -p "$EXPORT/_cfg"; cp "$1" "$c" || die "cannot write $c"
  "$PY" -I edit_code/extra/score_configs.py --run-dir "${3:-$R}" --gpus "$GPUS" --name "export_$2" --no-score \
    --export-dir "$EXPORT" --configs "$c" >&2 || die "export of $1 failed"
  [ -d "$dst" ] || die "export of $1 did not write $dst"
  echo "$dst"
}
prov() {   # <name> <hash> -> 0: acc_<name> holds this config's complete results at $TASKS; 2: another config's
  # results (provenance.json with another hash); 1: otherwise (absent, same config at other TASKS, no provenance)
  "$PY" -I -c "import json,os,sys; d,h,t=sys.argv[1:4]; p=os.path.join(d,'provenance.json')
r=json.load(open(p)) if os.path.exists(p) else {}
ok=r.get('config_hash')==h and r.get('tasks')==t and os.path.exists(os.path.join(d,'summary.json'))
sys.exit(1 if not os.path.isdir(d) else 0 if ok else 2 if r.get('config_hash') not in (None,h) else 1)" \
    "$ACC_RESULTS/acc_$1" "$2" "$TASKS"
}
acc_eval() {   # <model dir> <name> <hash>: evaluate; refuses a result directory of another config; records provenance
  local rc=0
  prov "$2" "$3" || rc=$?
  [ "$rc" != 2 ] || die "$ACC_RESULTS/acc_$2 holds another config's results: not overwritten"
  "$EVAL_TASKS" "$1" "$2" "$GPUS"
  "$PY" -I -c "import json,sys; json.dump({'name':sys.argv[2],'config_hash':sys.argv[3],'tasks':sys.argv[4],
'model':sys.argv[5],'version':sys.argv[6]}, open(sys.argv[1],'w'), indent=1)" "$ACC_RESULTS/acc_$2/provenance.json" \
    "$2" "$3" "$TASKS" "$1" "${VER:-registered}"
}
use_or_eval() {   # <name> <hash> <model|cfg> <model dir | config.json> [run dir]: sets ACC_NAME (see the header)
  local n="$1" h="$2" c
  for c in "$n" "${n}_${h:0:8}"; do
    if prov "$c" "$h"; then say "$c: results of this config at these TASKS exist: reused"; ACC_NAME="$c"; return 0; fi
  done
  ACC_NAME="${n}_${h:0:8}"
  local m="$4"
  if [ "$3" = cfg ]; then m="$(export_cfg "$4" "$ACC_NAME" "${5:-$R}")" || exit 1; fi   # $(): its die ends a subshell only
  acc_eval "$m" "$ACC_NAME" "$h"
}
FP="final${VER:+_$VER}"      # (2026-12-09) run_final.sh's output prefix for this version (final / final_fix1)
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
      --ref "bf16=$ACC_RESULTS/acc_bf16" "q0=$ACC_RESULTS/acc_q0" | tee "$X/accuracy_noise.md" ;;
  noise-orig)
    frozen_tasks
    edit_code/extra/eval_tasks.sh "$(inc_model "$R/gen_05/incumbent.json")" orig_gen05 "$GPUS"
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" \
      --ref "bf16=$ACC_RESULTS/acc_bf16" "q0=$ACC_RESULTS/acc_q0" "orig_gen05=$ACC_RESULTS/acc_orig_gen05" | \
      tee "$X/accuracy_noise_orig.md" ;;
  final)
    frozen_tasks
    [ -f "$X/final_summary$VER_SUF.json" ] || die "run run_final.sh first ($X/final_summary$VER_SUF.json missing)"
    FT=(); [ -n "$VER" ] && FT=(--tag "$VER")     # 2026-12-12 (review): quoted as in run_final.sh
    # 2026-12-12 (review): what this step evaluates, resolved here and checked against the manifest below
    AR=(); for k in ${ACC_N:-1}; do AR+=("n$k=$(method_run "$k")"); done
    BEST="$("$PY" -I -c "import json, glob
rows={}
for f in glob.glob('$X/${FP}_heldout_math_r*/scores.json'):
    for r in json.load(open(f))['rows']:
        if r['cid'].startswith(('b5a_','b6_')) and r['kl'] is not None: rows.setdefault(r['cid'],[]).append(r['kl'])
print(min(rows, key=lambda k: sum(rows[k])/len(rows[k])) if rows else '')")"
    AC=(); for c in b4c_best $BEST; do AC+=("$c=$X/configs/$FP/$c.json"); done
    # 2026-12-11 (review): the freeze manifest pins ACC_N, accuracy_tasks.txt and accuracy_margins.json; check them
    # (and the picks, the code, REPEATS) before any evaluation, with the inputs recorded in the manifest itself.
    # (2026-12-12, review) --acc-runs / --acc-configs: the method run directories (method_run under this RSI_RUNS_DIR)
    # and the config files evaluated below must be the frozen ones (same directory, same config hash)
    "$PY" -I edit_code/extra/freeze_manifest.py verify --run-dir "$R" ${FT[@]+"${FT[@]}"} --acc-n "${ACC_N:-1}" \
      --accuracy-step --acc-runs ${AR[@]+"${AR[@]}"} --acc-configs ${AC[@]+"${AC[@]}"} || die "the freeze manifest does not match (see \
above): ACC_N, accuracy_tasks.txt, accuracy_margins.json and the evaluated runs / configs must be the ones frozen \
before unblinding"
    if [ -z "$VER" ]; then
      H="$(hash_of "$R/baseline/q0/record.json")"
      acc_eval "$R/baseline/q0/model" q0 "$H"                    # Q_0 at the frozen counts
      REFS=("q0=$ACC_RESULTS/acc_q0")
    else    # 2026-12-09: a shared baseline: reuse the same config's result at these TASKS, never overwrite it
      H="$(hash_of "$R/baseline/q0/record.json")"
      use_or_eval q0 "$H" model "$R/baseline/q0/model"
      REFS=("q0=$ACC_RESULTS/acc_$ACC_NAME")
    fi
    for k in ${ACC_N:-1}; do
      NK="$(method_run "$k")"
      if [ -n "$VER" ]; then run_done "$NK" 5 || die "$NK has not finished generation 5"; fi
      M="$(inc_model "$NK/gen_05/incumbent.json")"; H="$(hash_of "$NK/gen_05/incumbent.json")"
      acc_eval "$M" "n$k$VER_SUF" "$H"
      REFS+=("n$k$VER_SUF=$ACC_RESULTS/acc_n$k$VER_SUF")
    done
    for c in b4c_best $BEST; do
      CF="$X/configs/$FP/$c.json"
      if [ -z "$VER" ]; then
        M="$(export_cfg "$CF" "${c%_best}")"; H="$(hash_of "$CF")"
        acc_eval "$M" "$c" "$H"
        REFS+=("$c=$ACC_RESULTS/acc_$c")
      else
        H="$(hash_of "$CF")"
        use_or_eval "$c" "$H" cfg "$CF"
        REFS+=("$c=$ACC_RESULTS/acc_$ACC_NAME")
      fi
    done
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" --margins "$X/accuracy_margins.json" \
      --ref "${REFS[@]}" "bf16=$ACC_RESULTS/acc_bf16" | tee "$X/accuracy_final$VER_SUF.md" ;;
  w3)
    # 2026-12-09 (paper_a_fix1.md): sample counts of S4 (frozen_tasks), paired by problem, Holm over the families;
    # 'improved' only when AIME24/25 and MATH-500 both have lower bounds > 0 vs W3's own Q_0
    frozen_tasks
    W1="$(w3_run 1)"
    [ -f "$W1/extra/final_summary_w3.json" ] || die "run run_w3_final.sh first ($W1/extra/final_summary_w3.json missing)"
    run_done "$W1" 5 || die "W3-1 has not finished generation 5 ($W1)"
    # 2026-12-12 (review): the W3 freeze manifest (W3-1's extra/freeze_w3.json, written before run_w3_final.sh) must
    # match: the counts, the code, the picks, and the runs / B4(c) config evaluated below
    WAR=(); for k in 1 2; do WK="$(w3_run "$k")"; run_done "$WK" 5 && WAR+=("w3n$k=$WK"); done
    "$PY" -I edit_code/extra/freeze_manifest.py verify --w3 --run-dir "$W1" --w3-ver "${VER:-registered}" \
      --acc-dir "$X" --accuracy-step --acc-runs ${WAR[@]+"${WAR[@]}"} \
      --acc-configs "b4c_best=$W1/extra/configs/final_w3/b4c_best.json" || die "the W3 freeze manifest does not match \
(see above): the counts and the evaluated W3 runs / configs must be the ones frozen before W3 unblinding"
    EXPORT="$EXPORT/w3$VER_SUF"          # W3's exports apart from the W4 ones and from the other version's
    H="$(hash_of "$W1/baseline/q0/record.json")"; M="$(inc_model "$W1/baseline/q0/record.json")"
    use_or_eval "w3_q0$VER_SUF" "$H" model "$M"
    Q="$ACC_NAME"
    [ -f "$X/accuracy_margins_$Q.json" ] || \
      "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" --write-margins "$X/accuracy_margins_$Q.json" \
        --ref "bf16=$ACC_RESULTS/acc_bf16" "$Q=$ACC_RESULTS/acc_$Q" | tee "$X/accuracy_noise_$Q.md"
    REFS=("$Q=$ACC_RESULTS/acc_$Q")
    for k in 1 2; do
      WK="$(w3_run "$k")"
      run_done "$WK" 5 || { say "W3-$k has not finished generation 5: skipped"; continue; }
      M="$(inc_model "$WK/gen_05/incumbent.json")"; H="$(hash_of "$WK/gen_05/incumbent.json")"
      acc_eval "$M" "w3n$k$VER_SUF" "$H"
      REFS+=("w3n$k$VER_SUF=$ACC_RESULTS/acc_w3n$k$VER_SUF")
    done
    CF="$W1/extra/configs/final_w3/b4c_best.json"
    H="$(hash_of "$CF")"
    use_or_eval "w3_b4c_best$VER_SUF" "$H" cfg "$CF" "$W1"
    REFS+=("$ACC_NAME=$ACC_RESULTS/acc_$ACC_NAME")
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" --margins "$X/accuracy_margins_$Q.json" \
      --superiority aime,math500 --ref "${REFS[@]}" "bf16=$ACC_RESULTS/acc_bf16" | tee "$X/accuracy_w3$VER_SUF.md" ;;
  *) die "argument must be noise, noise-orig, final or w3" ;;
esac
