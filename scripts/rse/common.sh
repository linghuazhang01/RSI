#!/usr/bin/env bash
# Shared settings of the iter-1 scripts (research-plan/iter-1/plan.md; 7 x B300 = GPUs 0-6). Sourced, not run alone.
#   RSE_MODEL   qwen3.5-9b (default) | qwen3.8-27b                     RSE_GPUS  default 0,1,2,3,4,5,6
#   RSE_OUT     default experiment_records/rse_iter1/<model>           RSE_MOCK=1  laptop test (mock servers / generation)
#   RSE_ITEMS_DIR  per-role item files + S view + canary (default experiment_records/rse_items; built ONCE by the CPU
#               step `python -I rse/cli.py export-items`; must lie under the repo or $HOME: scripts/rse/README.md)
#   RSE_REFERENCE_DIR  iter-0 score dirs to reuse (contains ea_hist/ and eb_main/; default
#               experiment_records/rse_iter0_hf/candidate_eval): parent x8 + zero_r0..r6, fingerprint-checked on import
#   RSE_REF_VERSION_P / _E_a / _E_b  a re-run (fresh) reference of that role in a NEW versioned score dir
#               (<dir>@ref-<tag>); RSE_FRESH_P_REFERENCE=1 = RSE_REF_VERSION_P=fresh1. Recorded in the run lock.
#   RSE_N_BOOT  bootstrap replicates (default 2000)                    RSI_PYTHON  python (default ~/venvs/rsi-gpu/bin/python;
#                                                                                  mock: eval/.venv/bin/python)
#   RSI_GDN_PREFILL_BACKEND  vLLM GDN prefill kernel backend of every server (default triton: the iter-0 runtime fix)
#   RSE_TOKENIZER  checkpoint dir whose tokenizer counts note tokens (real runs: resolved from RSE_MODEL by
#               `rse/cli.py resolve-model`; a tokenizer of another model is refused)
#   RSE_DRY_RUN=1  stop (exit 0) right before the first step that needs a GPU or the model weights (real or mock)
#   RSE_SKIP_*  laptop shortcuts; refused unless RSE_MOCK=1
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$ROOT"
export RSE_MODEL="${RSE_MODEL:-qwen3.5-9b}"
export FW01_MODEL="$RSE_MODEL"
export RSI_GDN_PREFILL_BACKEND="${RSI_GDN_PREFILL_BACKEND:-triton}"
unset FW01_BUDGET
GPUS="${RSE_GPUS:-0,1,2,3,4,5,6}"
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
MKEY="${RSE_MODEL//./}"
OUT="${RSE_OUT:-$ROOT/experiment_records/rse_iter1/$MKEY}"
RUNS="$OUT/runs"
GUARD="$OUT/guard"
CALIB="$GUARD/calibration_v3.json"
REFDIR="${RSE_REFERENCE_DIR:-$ROOT/experiment_records/rse_iter0_hf/candidate_eval}"
export RSE_ITEMS_DIR="${RSE_ITEMS_DIR:-$ROOT/experiment_records/rse_items}"
ITEMS="$RSE_ITEMS_DIR"
N_BOOT="${RSE_N_BOOT:-2000}"
SEED=42
S_CAP=65536                     # iter-1 C4: M_0 answers S at 64k (the profile's session sets say 16k; these come after)
PILOT_CFG=plan/configs/run/B_math_r30_nosig.yaml
if [ "${RSE_MOCK:-0}" = 1 ]; then
  PY="${RSI_PYTHON:-$ROOT/eval/.venv/bin/python}"; MFLAG=(--mock)
else
  PY="${RSI_PYTHON:-$HOME/venvs/rsi-gpu/bin/python}"; MFLAG=()
fi
CLI=("$PY" -I rse/cli.py)
if [ "${RSE_MOCK:-0}" != 1 ]; then
  # iter-1 decision 10: no skip switch outside mock mode
  for v in $(compgen -e | grep '^RSE_SKIP_' || true); do
    echo "[rse] $v is set but RSE_MOCK is not 1: skip switches are laptop-only (unset it)" >&2; exit 3
  done
  # iter-1 decision 17 / audit round 2 B1: note token limits are counted with the checkpoint's tokenizer, resolved by
  # the CLI's own model resolution (eval/ on its path); the fingerprint is bound into the run lock by the preflight
  RES="$("${CLI[@]}" resolve-model --model "$RSE_MODEL" ${RSE_TOKENIZER:+--tokenizer "$RSE_TOKENIZER"})" \
    || { echo "[rse] cannot resolve the checkpoint / tokenizer of $RSE_MODEL (see above)" >&2; exit 3; }
  RSE_TOKENIZER="$(sed -n 1p <<< "$RES")"; RSE_TOKENIZER_SHA="$(sed -n 2p <<< "$RES")"
  export RSE_TOKENIZER RSE_TOKENIZER_SHA
fi
mkdir -p "$OUT/logs" "$RUNS" "$GUARD"
# grader preflight (fw01/grader_check.py): the grading interpreter must import math_verify and pass the gold cases
if [ "${RSE_SKIP_GRADER_CHECK:-0}" != 1 ] && [ -z "${RSE_GRADER_CHECKED:-}" ]; then
  "$PY" -I fw01/grader_check.py > "$OUT/logs/grader_check.json" 2>&1 || { echo "grader preflight failed: $OUT/logs/grader_check.json" >&2; exit 3; }
  export RSE_GRADER_CHECKED=1
fi
# role files vs the manifest (hash check only: the draw is not rebuilt and the sealed list is never read)
"${CLI[@]}" sets --verify > "$OUT/logs/sets_check.txt" || { echo "[rse] problem sets do not match rse/data/sets_v1.json" >&2; exit 3; }

# reference versions (audit round 2 MAJOR): imported iter-0 reference unless a fresh, versioned one is asked for
[ "${RSE_FRESH_P_REFERENCE:-0}" = 1 ] && RSE_REF_VERSION_P="${RSE_REF_VERSION_P:-fresh1}"
vdir() { if [ -n "$2" ]; then echo "$1@ref-$2"; else echo "$1"; fi; }   # vdir BASE TAG
SM="$OUT/smoke"
P_HIST="$(vdir "$SM/score_hist" "${RSE_REF_VERSION_P:-}")"
P_MAIN="$(vdir "$SM/score_main" "${RSE_REF_VERSION_P:-}")"
P_CARDS="$(vdir "$SM/cards" "${RSE_REF_VERSION_P:-}")"
EA="$(vdir "$OUT/hist/score" "${RSE_REF_VERSION_E_a:-}")"
EA_CARDS="$(vdir "$OUT/hist/cards" "${RSE_REF_VERSION_E_a:-}")"
EB="$(vdir "$OUT/main/score" "${RSE_REF_VERSION_E_b:-}")"
# ref_args ROLE TAG SOURCE: the --reference / --fresh-reference arguments of a scoring stage
ref_args() {
  if [ -n "$2" ]; then REF_ARGS=(--fresh-reference --reference-version "$2"); else REF_ARGS=(--reference "$3"); fi
}
# ref_check ROLE TAG [--scoring]: the requested version must be the run's current one (a new one only when scoring)
ref_check() {
  [ -f "$OUT/run_lock.json" ] || return 0
  "${CLI[@]}" ref-version --run-dir "$OUT" --role "$1" --version "$2" ${3:+"$3"} > /dev/null \
    || { echo "[rse] reference version of $1 does not match the run lock (see above)" >&2; exit 4; }
}

[ -f "$OUT/gpu_hours.tsv" ] || printf "label\tseconds\tgpus\tgpu_hours\tfinished_utc\texit\tmock\tgdn_backend\n" > "$OUT/gpu_hours.tsv"

# gpu_point LABEL: RSE_DRY_RUN=1 stops here (exit 0): everything before is CPU-only and has run for real
gpu_point() {
  if [ "${RSE_DRY_RUN:-0}" = 1 ]; then echo "[rse] dry run: stopping before $1 (first GPU / model-weight step)"; exit 0; fi
}

# timed LABEL CMD ...: wall time x GPUs appended to $OUT/gpu_hours.tsv (mock runs marked; the GDN backend recorded)
timed() {
  local label="$1"; shift
  local t0 t1 rc=0
  t0=$(date +%s); "$@" || rc=$?; t1=$(date +%s)
  awk -v l="$label" -v s="$((t1 - t0))" -v g="$NGPU" -v d="$(date -u +%FT%TZ)" -v r="$rc" -v m="${RSE_MOCK:-0}" \
    -v b="$RSI_GDN_PREFILL_BACKEND" \
    'BEGIN { printf "%s\t%d\t%d\t%.2f\t%s\t%d\t%d\t%s\n", l, s, g, s * g / 3600, d, r, m, b }' >> "$OUT/gpu_hours.tsv"
  return $rc
}

# sessions RUN_ID STAGE THREADS [--set k=v ...]: one Paper B sessions-only launch (resumable by run id). The launch
# reads S only through the verified S view (RSI_DATA_VIEW, audit round 2 B2); Paper B / FW-01 launches never set it.
sessions() {
  local rid="$1" stage="$2" threads="$3"; shift 3
  local sets=() line
  while IFS= read -r line; do [ -n "$line" ] && sets+=(--set "$line"); done < <("$PY" -I fw01/profile.py --session-sets)
  sets+=(--set "decoding.screen.max_tokens=$S_CAP" --set "decoding.gate.max_tokens=$S_CAP")
  RSI_DATA_VIEW="$ITEMS/s_view" ./run_rsi.sh --paper B --domain math --gens 1 --model "$RSE_MODEL" --seed "$SEED" \
    --gpus "$GPUS" --run-id "$rid" \
    --runs-dir "$RUNS" --config "$PILOT_CFG" --config rse/configs/sessions.yaml \
    --set "rse.stage=$stage" --set "search.threads=$threads" --set "search.max_candidates=$threads" \
    --set "mock_overrides.search.threads=$threads" --set "mock_overrides.search.max_candidates=$threads" \
    ${sets[@]+"${sets[@]}"} "$@" --set hardware=b300 ${MFLAG[@]+"${MFLAG[@]}"}
}

# bindings ARGS...: fills BIND_SETS with the --set rse.binding.* overrides of a session launch (rse/cli.py binding:
# run lock + tokenizer, and as given --guard-calib F / --reference SCORE_DIR / --experience CARD_DIR, each verified)
bindings() {
  local line out
  BIND_SETS=()
  out="$("${CLI[@]}" binding --run-dir "$OUT" "$@")" || { echo "[rse] binding failed ($*)" >&2; exit 4; }
  while IFS= read -r line; do [ -n "$line" ] && BIND_SETS+=(--set "$line"); done <<< "$out"
}

# stage_gate SCORE_DIR ROLE: A/A + drift on ROLE must pass before cards are built from SCORE_DIR (decision 4)
stage_gate() {
  "${CLI[@]}" stage-gate --score "$1" --role "$2" --n-boot "$N_BOOT" > "$OUT/logs/stage_gate_$2.json" \
    || { echo "[rse] stage gate $2 FAILED ($OUT/logs/stage_gate_$2.json): no cards, notes or experience" >&2; exit 5; }
}

# verify_chain SCORE_DIR ROLE CARDS [--launch RUN_DIR] [--eb DIR]: run lock -> calibration -> completion -> gate ->
# reference -> publication -> arm inputs, against the current files (audit round 2 B6)
verify_chain() {
  local sd="$1" role="$2" cards="$3"; shift 3
  "${CLI[@]}" verify-chain --run-dir "$OUT" --score "$sd" --role "$role" --cards "$cards" "$@" \
    > "$OUT/logs/chain_${role}.json" || { echo "[rse] the run's chain does not verify ($OUT/logs/chain_${role}.json)" >&2; exit 4; }
}

# experience_sets DIR: fills EXP_SETS with the --set overrides that point the main arms at the experience in DIR
experience_sets() {
  local e="$1"
  EXP_SETS=(--set 'rse.arms=["raw-native","attr"]'
            --set "rse.history_dir.raw-native=$e/raw-native" --set "rse.history_dir.attr=$e/attr"
            --set "rse.experience.raw-native=$e/raw-native.txt" --set "rse.experience.attr=$e/attr.txt")
}

collect_once() {   # collect_once OUT_DIR EVAL_SET RUN...: skipped when OUT_DIR/candidates.json exists (RSE_RECOLLECT=1 forces)
  local out="$1" es="$2"; shift 2
  if [ -f "$out/candidates.json" ] && [ "${RSE_RECOLLECT:-0}" != 1 ]; then echo "[rse] $out/candidates.json exists (kept)"; return 0; fi
  "${CLI[@]}" collect --runs "$@" --out "$out" --eval-set "$es" ${MFLAG[@]+"${MFLAG[@]}"}
}

# require_calibration: calibration, run-lock binding and a PASSED stability check (audit round 2 B5)
require_calibration() {
  "${CLI[@]}" guard-state --run-dir "$OUT" --guard "$GUARD" > "$OUT/logs/guard_state.json" \
    || { echo "[rse] the guard step is not complete ($OUT/logs/guard_state.json; run 00_smoke.sh)" >&2; exit 4; }
  bindings --guard-calib "$CALIB" > /dev/null    # re-derives the stable set and checks it is the run lock's
}

# require_smoke: the smoke permission of THIS run and mode, bound to both P completion records and the measurement
# (settled throughput ledgers); a mock smoke report never authorizes a real stage (audit round 2 B7)
require_smoke() {
  [ "${RSE_SKIP_SMOKE_CHECK:-0}" = 1 ] && return 0
  "${CLI[@]}" authorize --run-dir "$OUT" ${MFLAG[@]+"${MFLAG[@]}"} > "$OUT/logs/authorize.json" \
    || { echo "[rse] smoke not passed / not authorizing this stage ($OUT/smoke/report/smoke_report.md)" >&2; exit 4; }
}
