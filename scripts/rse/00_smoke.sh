#!/usr/bin/env bash
# Stage 0 -- smoke (iter-1 plan §4.1; ~4 GPU-h incl. the guard calibration + ~7 GPU-h for the S answers at 64k, plan §7).
# On P (50 x 2), 2 sessions per editor arm:
#   2 no-experience sessions (they also answer S once at 64k: M_0's diagnostic material for every later launch)
#   -> guard v3 calibration (parent x8 on the 20 prompts) + check-6 adapters (7 zero, 3 tiny random, 1 broken)
#   -> P scoring (matched random, zero_drift, M_0 topic labels of P; the pooled reference of P = iter-0's smoke_hist
#      parent x8 + zero_r0..r6, imported with the fingerprint check: plan §7 counts ~1,200 smoke trajectories, which
#      leaves no room for a fresh P reference. RSE_REF_VERSION_P=<tag> (or RSE_FRESH_P_REFERENCE=1) generates a fresh,
#      versioned one instead, ~1,100 trajectories each, in score dirs <dir>@ref-<tag>)
#   -> cards, ledger, M_0's notes on P (iter-1 rules) -> 2 raw-native + 2 attr sessions (interleaved) -> P scoring
#   -> the nine checks. Stops (exit 1) on any failed check. Throughput more than 30% above 0.00335 GPU-h / trajectory
#   stops too; continuing needs a fresh confirmation of THIS run's measured value: rerun this script with
#   RSE_CONFIRM_THROUGHPUT=<value>@<hash> as printed in the report (every finished step is skipped on the rerun).
# Before the first run: `python -I rse/cli.py export-items` (CPU, once): role files, the S view, the canary.
source "$(dirname "$0")/common.sh"
ref_check P "${RSE_REF_VERSION_P:-}" --scoring
ref_args P "${RSE_REF_VERSION_P:-}" "$REFDIR/smoke_hist"
mkdir -p "$SM"
# preflight before any GPU work (decisions 5, 15; audit round 2 B1-B3): role files + S view (hash check only),
# held-out locations, the three iter-0 reference dirs fully fingerprint-checked with this interpreter (= the grader),
# the tokenizer binding, then the run lock is created (or verified on a rerun)
FRESH=()
[ -n "${RSE_REF_VERSION_P:-}" ] && FRESH=(--fresh-roles P)
"${CLI[@]}" preflight --run-dir "$OUT" --refdir "$REFDIR" --model-path "$RSE_MODEL" ${FRESH[@]+"${FRESH[@]}"} \
  ${MFLAG[@]+"${MFLAG[@]}"} > "$OUT/logs/preflight.json" || { echo "[rse] preflight FAILED (see above); nothing was started" >&2; exit 3; }
bindings
gpu_point "the smoke history sessions"
timed smoke_sessions_history sessions rse_smoke_hist smoke_history 2 "${BIND_SETS[@]}" 2>&1 | tee "$OUT/logs/smoke_sessions_history.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] smoke history sessions failed" >&2; exit 1; }
collect_once "$P_HIST" P "$RUNS/rse_smoke_hist"
# calibration, run-lock binding and stability each have their own completion state: whichever is missing is done now;
# a failed stability check stands and stops here, before any P scoring or session (audit round 2 B5)
timed guard_calibrate "${CLI[@]}" guard-calibrate --score "$P_HIST" --out "$GUARD" --gpus "$GPUS" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 \
  | tee "$OUT/logs/guard_calibrate.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] guard calibration / stability FAILED: $OUT/logs/guard_calibrate.log" >&2; exit 1; }
require_calibration
timed smoke_score_hist "${CLI[@]}" score --out "$P_HIST" --gpus "$GPUS" --label-topics --guard-calib "$CALIB" \
  "${REF_ARGS[@]}" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/smoke_score_hist.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] smoke P scoring failed" >&2; exit 1; }
stage_gate "$P_HIST" P
# staged + atomic publication (no E_b blind audit for the smoke publication: P has its own isolation check)
timed smoke_cards "${CLI[@]}" cards --score "$P_HIST" --out "$P_CARDS" --n-boot "$N_BOOT" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/smoke_cards.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] smoke cards / notes failed" >&2; exit 1; }
verify_chain "$P_HIST" P "$P_CARDS"
experience_sets "$P_CARDS/experience"
bindings --guard-calib "$CALIB" --reference "$P_HIST" --experience "$P_CARDS"
timed smoke_sessions_main sessions rse_smoke_main smoke_main 4 "${EXP_SETS[@]}" "${BIND_SETS[@]}" \
  --set "rse.adopt_baseline_from=$RUNS/rse_smoke_hist" 2>&1 | tee "$OUT/logs/smoke_sessions_main.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] smoke main sessions failed" >&2; exit 1; }
collect_once "$P_MAIN" P "$RUNS/rse_smoke_main"
timed smoke_score_main "${CLI[@]}" score --out "$P_MAIN" --gpus "$GPUS" --guard-calib "$CALIB" "${REF_ARGS[@]}" \
  ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/smoke_score_main.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] smoke main P scoring failed" >&2; exit 1; }
"${CLI[@]}" smoke --runs "$RUNS/rse_smoke_hist" "$RUNS/rse_smoke_main" --scores "$P_HIST" "$P_MAIN" \
  --history-out "$P_CARDS/experience" --guard "$GUARD" --cards "$P_CARDS" --out "$SM/report" --model-path "$RSE_MODEL" \
  ${MFLAG[@]+"${MFLAG[@]}"} || { echo "[rse] smoke FAILED: $SM/report/smoke_report.md"; exit 1; }
echo "[rse] smoke passed: $SM/report/smoke_report.md"
