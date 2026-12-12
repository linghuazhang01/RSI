#!/usr/bin/env bash
# TACO-Verified construction set T_S of the 32k-budget code experiment (server; CPU, plus Docker for the reference
# check). LiveCodeBench release_v6 stays evaluation-only; T_S comes from likaixin/TACO-verified.
#   1. raw file: data/scripts/fetch_taco.sh (resumable download + sha256), or --verify when the file is present
#   2. normalisation: data/scripts/normalize_taco.py, or --check when its outputs exist
#   3. selection: no manifest -> candidates, then up to 3 rounds of (refcheck + select --write) until exit 0;
#      a manifest -> select --verify (re-derived, no code executed)
#   4. items: export-items --sync (export when missing, else verify)
# Needs data/processed/lcb_v6.jsonl (the file rse/data/sets_lcb.json was made from): the leak keys come from it.
# Env: RSE_TACO_RAW_DIR, RSE_TACO_PROCESSED_DIR, RSE_TACO_TESTS_DIR, RSE_TACO_ITEMS_DIR (rse/taco/config.py),
#      RSI_PYTHON_CPU (python), RSE_LCB_SANDBOX (docker default | local), RSE_LCB_GRADE_PROCS,
#      RSE_TACO_ROUNDS (default 3), RSE_MOCK=1 (fake grader allowed), RSE_DRY_RUN=1 (checks only: nothing downloaded,
#      normalised, graded or written).
# Free disk on the server: ~1.9 GB raw + up to ~1.5 GB derived tests.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$ROOT"
PY="${RSI_PYTHON_CPU:-python3}"
DRY="${RSE_DRY_RUN:-0}"
ROUNDS="${RSE_TACO_ROUNDS:-3}"
CLI=("$PY" -I rse/taco/cli.py)
MOCKF=()
[ "${RSE_MOCK:-0}" = 1 ] && MOCKF=(--mock)
cfg() { "$PY" -I -c 'import sys; sys.path[:0] = [".", "eval"]
from rse.taco import config as T
print({"raw": T.raw_dir(), "processed": T.processed_dir(), "tests": T.tests_dir(), "manifest": T.MANIFEST,
       "lcb": T.lcb_normalised_path()}[sys.argv[1]])' "$1"; }
RAW="$(cfg raw)"
PROC="$(cfg processed)"
TESTS="$(cfg tests)"
MANIFEST="$(cfg manifest)"
LCBN="$(cfg lcb)"
log() { echo "[taco] $*"; }

[ -f "$LCBN" ] || { log "STOP: $LCBN missing (python3 -I data/scripts/normalize_lcb.py first)"; exit 3; }

# 1. raw file
if [ -f "$RAW/taco_verified.json" ]; then
  env RSE_TACO_RAW_DIR="$RAW" RSI_PYTHON_CPU="$PY" bash data/scripts/fetch_taco.sh --verify
elif [ "$DRY" = 1 ]; then
  log "dry run: $RAW/taco_verified.json missing (would download: bash data/scripts/fetch_taco.sh)"; exit 3
else
  env RSE_TACO_RAW_DIR="$RAW" RSI_PYTHON_CPU="$PY" bash data/scripts/fetch_taco.sh
fi

# 2. normalisation
if [ -f "$PROC/taco_verified.jsonl" ]; then
  "$PY" -I data/scripts/normalize_taco.py --raw-dir "$RAW" --out-dir "$PROC" --tests-dir "$TESTS" --check
elif [ "$DRY" = 1 ]; then
  log "dry run: $PROC/taco_verified.jsonl missing (would run data/scripts/normalize_taco.py)"; exit 3
else
  "$PY" -I data/scripts/normalize_taco.py --raw-dir "$RAW" --out-dir "$PROC" --tests-dir "$TESTS"
fi

# 3. selection
"${CLI[@]}" lcb-keys-check
if [ -f "$MANIFEST" ]; then
  "${CLI[@]}" select --verify
elif [ "$DRY" = 1 ]; then
  "${CLI[@]}" candidates
  log "dry run: no manifest; the reference check and select --write are skipped"
  exit 0
else
  "${CLI[@]}" candidates
  rc=3
  for r in $(seq 1 "$ROUNDS"); do
    log "reference check round $r / $ROUNDS"
    set +e
    "${CLI[@]}" refcheck --max-rounds 1 ${RSE_LCB_SANDBOX:+--backend "$RSE_LCB_SANDBOX"} \
      ${RSE_LCB_GRADE_PROCS:+--procs "$RSE_LCB_GRADE_PROCS"} ${MOCKF[@]+"${MOCKF[@]}"}
    rc=$?
    set -e
    if [ "$rc" != 0 ] && [ "$rc" != 3 ]; then log "refcheck failed (exit $rc)"; exit "$rc"; fi
    set +e
    "${CLI[@]}" select --write ${MOCKF[@]+"${MOCKF[@]}"}
    rc=$?
    set -e
    [ "$rc" = 0 ] && break
    [ "$rc" = 3 ] || { log "select --write failed (exit $rc)"; exit "$rc"; }
  done
  if [ "$rc" != 0 ]; then
    log "STOP: the selection still needs reference checks after $ROUNDS rounds (rerun; RSE_TACO_ROUNDS=N)"; exit 3
  fi
  "${CLI[@]}" select --verify
fi

# 4. items
if [ "$DRY" = 1 ]; then
  "${CLI[@]}" export-items --verify || log "dry run: item files missing or stale (export-items --sync would fix)"
else
  "${CLI[@]}" export-items --sync
fi
"${CLI[@]}" stats
log "T_S ready"
