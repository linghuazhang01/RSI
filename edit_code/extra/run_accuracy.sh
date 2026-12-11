#!/usr/bin/env bash
# Step 8 (2026-12-03): accuracy (MATH-500, AIME24/25, GPQA-Diamond, IFEval; eval_tasks.sh) of the final models.
# 2026-12-05 (F5, judge-03): S4 fixes the sample counts and margins BEFORE any SelfQuant accuracy is seen
# (revision_round3.md:303), so the noise step evaluates BF16 and Q_0 only:
#   edit_code/extra/run_accuracy.sh noise       # BF16 and Q_0 -> $X/accuracy_noise.md, $X/accuracy_margins.json (per
#                                               # family: m = (BF16 - Q_0) / 2, CI half-widths projected per sample count)
#   then write the chosen counts, once, to $X/accuracy_tasks.txt (one line, e.g. "aime24:32 aime25:32 math500:4
#   gpqa_diamond:8 ifeval:1"); the steps below refuse to run without it and use it as TASKS
#   edit_code/extra/run_accuracy.sh noise-orig  # the original-prompt main run's generation 5 (descriptive)
#   edit_code/extra/run_accuracy.sh final       # after run_final.sh: Q_0 again at the frozen counts, N$ACC_N (default
#                                               # "1 2 3" since 2026-12-12; was 1), B4(c), the search baselines of
#                                               # ACC_BASELINES (2026-12-12, see below; the old "best search seed" =
#                                               # ACC_BASELINES=best); per-family non-inferiority with Holm.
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
#
# 2026-12-12 (authors' decisions, before anything is frozen or unblinded):
#   ACC_N default "1 2 3" (all three method runs; env override kept; the freeze pins it: run_final.sh, STEPS=freeze).
#   ACC_BASELINES (default all; pinned in the freeze manifest, chosen BEFORE unblinding, verify --accuracy-step
#     refuses another mode) selects which search-baseline seeds also get accuracy, descriptive only (never in S4):
#       all            every seed of b6 (tool_random), b5b (EvoPress, best_gpuh.json endpoint), tpe2 (Solver-TPE v2),
#                      arch (archive search), b5a (when present and NO_B5A unset)
#       best-per-kind  the lowest report-set KL seed of each kind        top:K  the K lowest-KL seeds overall
#       best           the old rule (the lowest-KL b5a_ / b6_ seed)       none   no search baseline
#     The seed configs are configs/final[_VER]/<seed>.json, the files final_compare.py picks wrote from the same
#     endpoints the report-set KL was scored on (b5b_s*: best_gpuh.json, as the report-set pick); KL = mean heldout_math
#     KL over the frozen repeats (final[_VER]_heldout_math_r*/scores.json, the rows the old BEST rule read, written by
#     run_final.sh after the freeze). acc_queue.py select computes the selection mechanically. Absent kinds are listed
#     'not run', seeds the mode left out 'not evaluated (ACC_BASELINES=<mode>)' with their KL, in the final table.
#     The registered S4 block (aime_compare.py, first and unchanged: Q_0, N$ACC_N, B4(c), the old best-seed row when
#     the mode evaluates that seed, BF16; the non-inferiority test of the method runs vs Q_0 with the margins and Holm
#     over the four families) is followed by a labelled post hoc descriptive block: per baseline seed and per kind
#     (mean of seeds) accuracy per family and the paired differences to Q_0 and to the method runs' mean of seeds,
#     with bootstrap CIs, no tests. verify --accuracy-step checks every evaluated config against the frozen candidate
#     (and, under all, that no frozen baseline candidate is left out).
#   Queue (acc_queue.py run): several models at once on disjoint GPU subsets, ACC_GPUS_PER_MODEL (default 2 -> 4
#     models on 8 GPUs; 8 = the old layout), each with its own port / data-parallel RPC port / log / served name; a
#     finished model's GPUs go to the next one at once; registered models first, then the baselines by KL (lowest
#     first). ACC_WIDEN=1 (default): the first jobs mod slots models share all GPUs first (no idle last wave).
#     Resumable: a result directory complete for the frozen TASKS and config hash is skipped (provenance.json status
#     done); provenance.json is written at START ("running") and finalised at the end ("done" / "failed"), with the
#     layout; a failing model does not lose the finished ones and the step exits non-zero (no table). Exports
#     (score_configs.py --export-dir) run first, one after the other, only for the models still to evaluate.
#     Within a model the tasks run concurrently against its server (eval_tasks.sh, ACC_TASKS_PARALLEL=1 default).
#     ACC_STAGGER (s between starts, default 20), ACC_POLL (default 10), ACC_PORT_BASE (8100), ACC_RPC_BASE (29600).
#   Reproducibility (d): eval/run_eval.py sends seed 42 in EVERY request (build_payload; n samples per request). vLLM
#     seeds a per-request generator (n > 1: one child request per sample, seeded from it), so the random draws are
#     fixed, but the logits they are applied to depend on the batch a sequence is computed in (kernels are not
#     batch-invariant; which data-parallel engine gets a request and what it is batched with depends on arrival
#     timing under 512 concurrent requests). Over thousands of sampled tokens one tiny difference flips a token and
#     the sample diverges. So results are NOT bit-reproducible across reruns from scratch today; a rerun of the same
#     served name is identical only through the on-disk generation cache. The new layout (fewer engines per model,
#     tasks mixed in one batch) changes only which batches sequences share, i.e. the same kind of variation as a
#     rerun: every sample is still a draw from the same model with the same decoding parameters, seeds, prompts and
#     graders. The layout is recorded in every provenance.json (and layout.json); aime_compare.py warns when compared
#     results (including the noise step's BF16 / Q_0, layout unrecorded = the old one) differ in layout.
#   edit_code/extra/run_accuracy.sh estimate   CPU only: projected hours of the old and the new layout for every
#     ACC_BASELINES mode (all / best-per-kind / top:3 / none) from the noise step's BF16 / Q_0 results (summary.json
#     generation_seconds and sample counts; output tokens from usage when recorded, else output characters; vLLM
#     start-up from vllm.log); prints its assumptions.
#   (2026-12-12, audit) generation errors: eval_tasks.sh runs run_eval.py --fail-on-errors (a request still failing
#     after its retries makes the model 'failed', never 'done': the graders score a failed generation 0, i.e. as a
#     wrong answer); complete = every task with its sample count, n_generation_errors 0 and its jsonl; a rerun re-sends
#     only the failed requests (only good responses are cached). The code before 2026-12-12 also scored them 0 and
#     exited 0. edit_code/extra/run_accuracy.sh errors [names...]   CPU: count them in existing result directories
#     (default acc_bf16 acc_q0; summary.json n_generation_errors and generation_failed records).
#   (audit) every model run through this script passes its config hash (ACC_CONFIG_HASH; noise / noise-orig too):
#     the generation cache is tagged with it, an untagged cache is not reused unless the name is in ACC_ADOPT_CACHE
#     ('1' = bf16 q0; only for the already finished BF16 / Q_0 noise-step generations of the same checkpoints).
#   (audit) the queue ends a job's whole process group (TERM, then KILL) and gives its GPUs / ports to the next job
#     only when nvidia-smi shows them free (ACC_RELEASE_TIMEOUT, default 600 s); TERM / INT / HUP are forwarded to it.
#     NO_GPU_CHECK=1 only for CPU tests. (audit 2) When a release cannot be confirmed the queue HALTS: no new model
#     starts, the running ones finish, the step exits non-zero naming the GPUs / ports and the models not started;
#     check nvidia-smi, then rerun the same command (complete models are skipped). Zombies do not count as running.
#   (audit 2) A request that keeps failing (the model stays 'failed' rerun after rerun): the honest way out, in order:
#     1. rerun with a larger ACC_REQUEST_TIMEOUT (default 14400 s) and/or ACC_GPUS_PER_MODEL=8 (one model on all GPUs,
#        less queueing behind long generations); only the failed request(s) are re-sent, the rest comes from the cache;
#        `run_accuracy.sh errors <names>` shows which.
#     2. last resort: ACC_ALLOW_FAILED=1. The queue still retries the failed requests once more; when afterwards the
#        only defect left is generation errors (acc_queue.py check --allow-errors), the table is made with
#        aime_compare.py --allow-failed-generations: a failed record is scored 0 (a wrong answer) and the table states
#        the per-model, per-task counts (before and after it, and on stderr). This MUST be reported in the paper.
#   w3 uses the same queue: W3 Q_0 alone first (its margins are written before any W3 method accuracy), then the rest.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
WHAT="${1:?usage: run_accuracy.sh <noise|noise-orig|final|w3|estimate|errors>}"
EXPORT="${EXPORT:-/data/selfquant_ckpt}"
need_run
case "$WHAT" in estimate|errors) ;; *) need_idle_gpus ;; esac   # 2026-12-12: estimate / errors are CPU only
BF16="$("$PY" -I -c "import yaml;print(yaml.safe_load(open('$R/run_config.yaml'))['model_path'])")"
inc_model() { "$PY" -I -c "import json;print(json.load(open('$1'))['model_dir'])"; }
EVAL_TASKS="${EVAL_TASKS:-edit_code/extra/eval_tasks.sh}"   # (2026-12-09) overridable for the CPU tests only
ACC_RESULTS="${ACC_RESULTS:-eval/results}"                     # where eval_tasks.sh writes acc_<name>/
export ACC_RESULTS
ACC_N="${ACC_N:-1 2 3}"                  # 2026-12-12: all three method runs by default (pinned by the freeze)
[ -n "${ACC_N// /}" ] || die "ACC_N is empty"
MODE="${ACC_BASELINES:-all}"             # 2026-12-12: which search baselines get (descriptive) accuracy, pinned too
NB=(); [ "${NO_B5A:-0}" = 1 ] && NB=(--no-b5a)
AF=(); [ "${ACC_ALLOW_FAILED:-0}" = 1 ] && AF=(--allow-failed-generations)   # (audit 2) last resort, see the header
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
  if [ ! -e "$dst" ]; then   # 2026-12-12 (audit): a packed 27B export needs ~15-25 GiB; refuse a nearly full disk
    local free_k; free_k="$(df -Pk "$EXPORT" | awk 'NR==2 {print $4}')"
    [ -z "$free_k" ] || [ "$free_k" -ge $(( ${ACC_EXPORT_MIN_GIB:-40} * 1048576 )) ] || \
      die "only $((free_k / 1048576)) GiB free in $EXPORT (< ACC_EXPORT_MIN_GIB=${ACC_EXPORT_MIN_GIB:-40}): free space first"
  fi
  "$PY" -I edit_code/extra/score_configs.py --run-dir "${3:-$R}" --gpus "$GPUS" --name "export_$2" --no-score \
    --export-dir "$EXPORT" --configs "$c" >&2 || die "export of $1 failed"
  [ -d "$dst" ] || die "export of $1 did not write $dst"
  echo "$dst"
}
prov() {   # <name> <hash> -> 0: acc_<name> holds this config's complete results at $TASKS; 2: another config's
  # results (provenance.json with another hash); 1: otherwise (absent, same config at other TASKS, no provenance,
  # 2026-12-12: status running / failed, or summary.json without every task); acc_queue.py prov_status
  local rc=0
  "$PY" -I edit_code/extra/acc_queue.py prov --results "$ACC_RESULTS" --name "$1" --hash "$2" --tasks "$TASKS" || rc=$?
  return "$rc"
}
# 2026-12-12: jobs are collected first (resolution, refusal of another config's results, exports), then evaluated
# by the queue. job_fixed: the result name is fixed (method runs; every model without VER, as acc_eval did);
# job_shared: VER / w3 shared baselines, reused under <name> or <name>_<hash8> when complete, else run as
# <name>_<hash8> (as use_or_eval did). Both set ACC_NAME; a complete result is not queued (and not exported).
JOBS="$(mktemp "${TMPDIR:-/tmp}/acc_jobs.XXXXXX")"
trap 'rm -f "$JOBS"' EXIT
queue_add() {   # <name> <hash> <model|cfg> <model dir | config.json> [run dir] [export name]
  local m="$4"
  if [ "$3" = cfg ]; then m="$(export_cfg "$4" "${6:-$1}" "${5:-$R}")" || exit 1; fi   # $(): its die ends a subshell only
  printf '%s\t%s\t%s\n' "$1" "$m" "$2" >> "$JOBS"
}
job_fixed() {   # <name> <hash> <model|cfg> <model dir | config.json> [run dir]
  local rc=0
  ACC_NAME="$1"
  prov "$1" "$2" || rc=$?
  [ "$rc" != 2 ] || die "$ACC_RESULTS/acc_$1 holds another config's results: not overwritten"
  if [ "$rc" = 0 ]; then say "$1: results of this config at these TASKS exist: skipped"; return 0; fi
  queue_add "$1" "$2" "$3" "$4" "${5:-$R}" "${1%_best}"
}
job_shared() {   # <name> <hash> <model|cfg> <model dir | config.json> [run dir]
  local n="$1" h="$2" c rc
  for c in "$n" "${n}_${h:0:8}"; do
    rc=0; prov "$c" "$h" || rc=$?
    if [ "$rc" = 0 ]; then say "$c: results of this config at these TASKS exist: reused"; ACC_NAME="$c"; return 0; fi
  done
  ACC_NAME="${n}_${h:0:8}"
  rc=0; prov "$ACC_NAME" "$h" || rc=$?
  [ "$rc" != 2 ] || die "$ACC_RESULTS/acc_$ACC_NAME holds another config's results: not overwritten"
  # (2026-12-12, audit) export as $EXPORT/<name without _best>_<hash>, the registered path's name: an identical
  # config of another version reuses that export instead of a second copy (the hash already tells configs apart)
  queue_add "$ACC_NAME" "$h" "$3" "$4" "${5:-$R}" "${n%_best}"
}
run_queue() {   # evaluate the collected jobs (acc_queue.py run), then start a new list
  # (2026-12-12, audit) the queue runs in the background with TERM / INT / HUP forwarded to it (it stops its jobs'
  # process groups and waits for their GPUs); under nohup HUP stays ignored (bash cannot trap an ignored signal)
  local rc=0 qp
  if [ -s "$JOBS" ]; then
    "$PY" -I edit_code/extra/acc_queue.py run --jobs "$JOBS" --results "$ACC_RESULTS" --tasks "$TASKS" --gpus "$GPUS" \
      --per-model "${ACC_GPUS_PER_MODEL:-2}" --eval-cmd "$EVAL_TASKS" --version "${VER:-registered}" \
      --widen "${ACC_WIDEN:-1}" --stagger "${ACC_STAGGER:-20}" --poll "${ACC_POLL:-10}" \
      --port-base "${ACC_PORT_BASE:-8100}" --rpc-base "${ACC_RPC_BASE:-29600}" \
      --release-timeout "${ACC_RELEASE_TIMEOUT:-600}" &
    qp=$!
    trap 'kill -TERM '"$qp"' 2>/dev/null || true; wait '"$qp"' 2>/dev/null || true; die "stopped by a signal (the queue stopped its jobs; rerun to resume)"' TERM INT HUP
    wait "$qp" || rc=$?
    trap - TERM INT HUP
    if [ "$rc" != 0 ] && [ "${ACC_ALLOW_FAILED:-0}" = 1 ] && [ "$rc" != 130 ] && \
       "$PY" -I edit_code/extra/acc_queue.py check --jobs "$JOBS" --results "$ACC_RESULTS" --tasks "$TASKS" \
         --allow-errors; then   # (audit 2) last resort: only generation errors left, every other part complete
      say "WARNING ACC_ALLOW_FAILED=1: models with failed generations (counts above) go into the table, scored 0 there"
      rc=0
    fi
    [ "$rc" = 0 ] || die "the accuracy queue did not finish every model (exit $rc; see above; finished ones are kept, rerun to resume)"
  fi
  : > "$JOBS"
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
    # 2026-12-12 (audit): owner-tagged caches here too (BF16: a digest of its path)
    ACC_CONFIG_HASH="bf16_$(printf '%s' "$BF16" | "$PY" -I -c "import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest()[:16])")" \
      "$EVAL_TASKS" "$BF16" bf16 "$GPUS"
    ACC_CONFIG_HASH="$(hash_of "$R/baseline/q0/record.json")" "$EVAL_TASKS" "$R/baseline/q0/model" q0 "$GPUS"
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" --write-margins "$X/accuracy_margins.json" \
      --ref "bf16=$ACC_RESULTS/acc_bf16" "q0=$ACC_RESULTS/acc_q0" | tee "$X/accuracy_noise.md" ;;
  noise-orig)
    frozen_tasks
    ACC_CONFIG_HASH="$(hash_of "$R/gen_05/incumbent.json")" \
      "$EVAL_TASKS" "$(inc_model "$R/gen_05/incumbent.json")" orig_gen05 "$GPUS"
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" \
      --ref "bf16=$ACC_RESULTS/acc_bf16" "q0=$ACC_RESULTS/acc_q0" "orig_gen05=$ACC_RESULTS/acc_orig_gen05" | \
      tee "$X/accuracy_noise_orig.md" ;;
  estimate)
    # 2026-12-12: CPU only; the counts of the frozen accuracy_tasks.txt when written, else $TASKS / the default
    if [ -s "$X/accuracy_tasks.txt" ]; then TASKS="$(head -1 "$X/accuracy_tasks.txt")"
    else TASKS="${TASKS:-aime24:16 aime25:16 math500:4 gpqa_diamond:8 ifeval:1}"; fi
    NREG=2; for k in $ACC_N; do NREG=$((NREG + 1)); done        # Q_0, the method runs of ACC_N, B4(c)
    say "registered models: q0, $(for k in $ACC_N; do printf 'n%s%s, ' "$k" "$VER_SUF"; done)b4c_best; ACC_BASELINES=$MODE"
    "$PY" -I edit_code/extra/acc_queue.py estimate --results "$ACC_RESULTS" --refs bf16 q0 --tasks "$TASKS" \
      --gpus "$GPUS" --per-model "${ACC_GPUS_PER_MODEL:-2}" --widen "${ACC_WIDEN:-1}" --models "$NREG" --extra "$X" \
      --prefix "$FP" ${NB[@]+"${NB[@]}"} --current "$MODE" --modes all best-per-kind top:3 none "$MODE" \
      --eff-old "${ACC_EST_EFF_OLD:-0.7}" --eff-new "${ACC_EST_EFF_NEW:-0.9}" --tokens-per-gpu-s "${ACC_EST_TOKS:-1000}" \
      ${ACC_EST_MEASURED_GPUS:+--measured-gpus "$ACC_EST_MEASURED_GPUS"} ;;   # (audit) no report-set KL read or shown
  errors)
    # 2026-12-12 (audit): CPU check of existing result directories (default the noise step's acc_bf16 / acc_q0):
    # per task n_generation_errors of summary.json and the records with status generation_failed (graded 0)
    shift
    NAMES=("$@"); [ "${#NAMES[@]}" -gt 0 ] || NAMES=(bf16 q0)
    "$PY" -I edit_code/extra/acc_queue.py errors --results "$ACC_RESULTS" --names "${NAMES[@]}" ;;
  final)
    frozen_tasks
    [ -f "$X/final_summary$VER_SUF.json" ] || die "run run_final.sh first ($X/final_summary$VER_SUF.json missing)"
    FT=(); [ -n "$VER" ] && FT=(--tag "$VER")     # 2026-12-12 (review): quoted as in run_final.sh
    # 2026-12-12 (review): what this step evaluates, resolved here and checked against the manifest below
    AR=(); for k in $ACC_N; do AR+=("n$k=$(method_run "$k")"); done
    # 2026-12-12: the search baselines of ACC_BASELINES, in queue order (heldout_math KL ascending; see the header)
    SEL="$X/accuracy_baselines$VER_SUF.tsv"; SELT="$(mktemp "${TMPDIR:-/tmp}/acc_sel.XXXXXX")"
    trap 'rm -f "$JOBS" "$SELT"' EXIT
    "$PY" -I edit_code/extra/acc_queue.py select --extra "$X" --prefix "$FP" --mode "$MODE" ${NB[@]+"${NB[@]}"} \
      > "$SELT" || die "baseline selection failed (ACC_BASELINES=$MODE)"
    BL=(); declare -A BCF=()
    while IFS=$'\t' read -r n kind kl st cf note; do
      case "$st" in
        evaluate) BL+=("$n"); BCF[$n]="$cf" ;;
        not_run) say "baseline kind $n: not run ($note)" ;;
        no_pick) say "baseline $n: skipped ($note)" ;;
        excluded) say "baseline $n: not evaluated (ACC_BASELINES=$MODE; heldout_math KL $kl)" ;;
      esac
    done < "$SELT"
    BEST="$("$PY" -I edit_code/extra/acc_queue.py best --extra "$X" --prefix "$FP" ${NB[@]+"${NB[@]}"})"   # old row
    AC=("b4c_best=$X/configs/$FP/b4c_best.json")
    for c in ${BL[@]+"${BL[@]}"}; do AC+=("$c=${BCF[$c]}"); done
    # 2026-12-11 (review): the freeze manifest pins ACC_N, accuracy_tasks.txt and accuracy_margins.json; check them
    # (and the picks, the code, REPEATS) before any evaluation, with the inputs recorded in the manifest itself.
    # (2026-12-12, review) --acc-runs / --acc-configs: the method run directories (method_run under this RSI_RUNS_DIR)
    # and the config files evaluated below must be the frozen ones (same directory, same config hash); (2026-12-12)
    # every baseline config too, and ACC_BASELINES must be the frozen mode
    # (audit) NO_B5A too, and verify recomputes the baseline selection itself (check_selection)
    "$PY" -I edit_code/extra/freeze_manifest.py verify --run-dir "$R" ${FT[@]+"${FT[@]}"} --acc-n "$ACC_N" \
      ${NB[@]+"${NB[@]}"} --acc-baselines "$MODE" --accuracy-step --acc-runs ${AR[@]+"${AR[@]}"} --acc-configs "${AC[@]}" || die "the \
freeze manifest does not match (see above): ACC_N, ACC_BASELINES, accuracy_tasks.txt, accuracy_margins.json and the \
evaluated runs / configs must be the ones frozen before unblinding"
    mv "$SELT" "$SEL"                               # (audit) written only after verify passed
    H="$(hash_of "$R/baseline/q0/record.json")"
    if [ -z "$VER" ]; then job_fixed q0 "$H" model "$R/baseline/q0/model"      # Q_0 at the frozen counts
    else job_shared q0 "$H" model "$R/baseline/q0/model"; fi  # 2026-12-09: shared, never overwritten
    REFS=("q0=$ACC_RESULTS/acc_$ACC_NAME")
    MN=()
    for k in $ACC_N; do
      NK="$(method_run "$k")"
      if [ -n "$VER" ]; then run_done "$NK" 5 || die "$NK has not finished generation 5"; fi
      M="$(inc_model "$NK/gen_05/incumbent.json")"; H="$(hash_of "$NK/gen_05/incumbent.json")"
      job_fixed "n$k$VER_SUF" "$H" model "$M"
      REFS+=("n$k$VER_SUF=$ACC_RESULTS/acc_n$k$VER_SUF"); MN+=("n$k$VER_SUF")
    done
    declare -A ANAME=()
    for c in b4c_best ${BL[@]+"${BL[@]}"}; do
      CF="$X/configs/$FP/$c.json"; H="$(hash_of "$CF")"
      if [ -z "$VER" ]; then job_fixed "$c" "$H" cfg "$CF"; else job_shared "$c" "$H" cfg "$CF"; fi
      ANAME[$c]="$ACC_NAME"
    done
    run_queue
    REFS+=("b4c_best=$ACC_RESULTS/acc_${ANAME[b4c_best]}")
    if [ -n "$BEST" ] && [ -n "${ANAME[$BEST]+x}" ]; then REFS+=("$BEST=$ACC_RESULTS/acc_${ANAME[$BEST]}")
    elif [ -n "$BEST" ]; then say "the old best-seed row ($BEST) is not in the registered block: ACC_BASELINES=$MODE did not evaluate it"; fi
    DESC=(); for c in ${BL[@]+"${BL[@]}"}; do DESC+=("$c=$ACC_RESULTS/acc_${ANAME[$c]}"); done
    DA=(--desc-status "$SEL" --desc-mode "$MODE" --desc-method ${MN[@]+"${MN[@]}"})
    [ "${#DESC[@]}" -gt 0 ] && DA+=(--descriptive "${DESC[@]}")
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" --margins "$X/accuracy_margins.json" \
      --ref "${REFS[@]}" "bf16=$ACC_RESULTS/acc_bf16" "${DA[@]}" ${AF[@]+"${AF[@]}"} | tee "$X/accuracy_final$VER_SUF.md" ;;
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
    # 2026-12-12: the same queue, in two rounds: W3 Q_0 alone (its margins before any W3 method accuracy), the rest
    H="$(hash_of "$W1/baseline/q0/record.json")"; M="$(inc_model "$W1/baseline/q0/record.json")"
    job_shared "w3_q0$VER_SUF" "$H" model "$M"
    Q="$ACC_NAME"
    run_queue
    [ -f "$X/accuracy_margins_$Q.json" ] || \
      "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" --write-margins "$X/accuracy_margins_$Q.json" \
        --ref "bf16=$ACC_RESULTS/acc_bf16" "$Q=$ACC_RESULTS/acc_$Q" ${AF[@]+"${AF[@]}"} | tee "$X/accuracy_noise_$Q.md"
    REFS=("$Q=$ACC_RESULTS/acc_$Q")
    for k in 1 2; do
      WK="$(w3_run "$k")"
      run_done "$WK" 5 || { say "W3-$k has not finished generation 5: skipped"; continue; }
      M="$(inc_model "$WK/gen_05/incumbent.json")"; H="$(hash_of "$WK/gen_05/incumbent.json")"
      job_fixed "w3n$k$VER_SUF" "$H" model "$M" "$W1"
      REFS+=("w3n$k$VER_SUF=$ACC_RESULTS/acc_w3n$k$VER_SUF")
    done
    CF="$W1/extra/configs/final_w3/b4c_best.json"
    H="$(hash_of "$CF")"
    job_shared "w3_b4c_best$VER_SUF" "$H" cfg "$CF" "$W1"
    REFS+=("$ACC_NAME=$ACC_RESULTS/acc_$ACC_NAME")
    run_queue
    "$PY" -I edit_code/extra/aime_compare.py --tasks "$ACC_TASKS" --margins "$X/accuracy_margins_$Q.json" \
      --superiority aime,math500 --ref "${REFS[@]}" "bf16=$ACC_RESULTS/acc_bf16" ${AF[@]+"${AF[@]}"} | tee "$X/accuracy_w3$VER_SUF.md" ;;
  *) die "argument must be noise, noise-orig, final, w3, estimate or errors" ;;
esac
