#!/usr/bin/env bash
# iter-2 v3 LiveCodeBench, step A (CPU only, 0 GPU-h): raw files verified, normalisation (re)checked, split
# re-derived, item files exported / verified / re-exported after the recorded one-time rebalance (export-items
# --sync), grader self-check, run lock (model, tokenizer, grader + its image id, sets, tests index, prompt format,
# concurrency for the detected card). RSE_DRY_RUN=1: every check, no run lock. Rerunnable: the raw-file hashing and
# the normalisation check run once (done/<step>.json; RSE_LCB_REVERIFY=1 repeats them); the split check, the item
# sync, the grader self-check and prepare (which verifies an existing run lock) run every time.
#   RSE_LCB_SKIP_RAW_VERIFY=1  skip re-hashing the 4.4 GB raw files (mock runs skip it by default)
source "$(dirname "$0")/lcb_common.sh"
RAW="${RSE_LCB_RAW_DIR:-$("$PY" -I -c 'import sys; sys.path[:0]=[".", "eval"]; from rse.lcb import config as L; print(L.raw_dir())')}"
if [ "${RSE_MOCK:-0}" != 1 ] && [ "${RSE_LCB_SKIP_RAW_VERIFY:-0}" != 1 ] || [ "${RSE_LCB_VERIFY_RAW:-0}" = 1 ]; then
  step_once lcb_fetch_verify env LCB_RAW_DIR="$RAW" RSI_PYTHON_CPU="$PY" bash data/scripts/fetch_lcb.sh --verify
fi
if [ -f data/processed/lcb_v6.jsonl ]; then
  step_once lcb_normalise_check "$PY" -I data/scripts/normalize_lcb.py --check --raw-dir "$RAW"
else
  step lcb_normalise "$PY" -I data/scripts/normalize_lcb.py --raw-dir "$RAW"
fi
step lcb_split_check "${LCB_CLI[@]}" split --check
# verify; export when missing or interrupted; re-export when stale only because of the recorded rebalance
step lcb_items "${LCB_CLI[@]}" export-items --sync
mkdir -p "$OUT/analysis"
if [ "${RSE_MOCK:-0}" = 1 ]; then
  # laptop: the real grader on 4 problems with the local sandbox when lcb_runner is present, else the fake grader
  if [ -d eval/third_party/LiveCodeBench/lcb_runner ]; then SC=(--backend local --n 4); else SC=(--backend fake --n 4); fi
else
  SC=(--n 20 ${RSE_LCB_SANDBOX:+--backend "$RSE_LCB_SANDBOX"})
fi
step lcb_grader_selfcheck "${LCB_CLI[@]}" grader-selfcheck "${SC[@]}" --out "$OUT/analysis/grader_selfcheck.json"
if [ "${RSE_DRY_RUN:-0}" = 1 ]; then echo "[lcb] dry run: every step-A check passed; no run lock written"; exit 0; fi
step prepare "${LCB_CLI[@]}" prepare --run-dir "$OUT" ${MFLAG[@]+"${MFLAG[@]}"}
