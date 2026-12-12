#!/usr/bin/env bash
# rchain code gate folds G_1..G_5 (server, code only; after scripts/rse/taco_00_prepare.sh has written
# rse/data/sets_taco.json and the TACO items): reference check of the eligible TACO problems outside T_S (record
# rse/data/taco_refcheck_rchain.json, separate from T_S's), fold manifest rse/data/sets_rchain_code.json (n_folds may be
# < 5 when the pool is small; recorded, and the chain then stops when the folds run out), fold items in the TACO items
# dir (rchain_folds.jsonl), then a full verify (re-derivation, no code executed). Rerunnable: every step resumes or
# verifies. CPU + the LCB / TACO grader sandbox (Docker) for the reference check; no GPU.
#   RSE_LCB_SANDBOX   grader backend of the reference check (default docker)
#   RSE_MOCK=1        laptop: only writes a synthetic fold manifest to $RSE_RCHAIN_MOCK_FOLDS_MANIFEST
# Exit codes: 0 ok; 1 verification failure / refusal; 3 the reference check is incomplete after its rounds (rerun).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
ROOT="$(cd "$here/../.." && pwd -P)"
cd "$ROOT"
if [ "${RSE_RCHAIN_DOMAIN:-code}" != code ]; then
  echo "[rchain] rchain_taco_folds.sh builds the code folds only (RSE_RCHAIN_DOMAIN=${RSE_RCHAIN_DOMAIN})" >&2; exit 3
fi
export RSE_MODEL="${RSE_MODEL:-qwen3.5-9b}" FW01_MODEL="${RSE_MODEL:-qwen3.5-9b}"
TF=(-I rse/rchain/cli.py taco-folds)
if [ "${RSE_MOCK:-0}" = 1 ]; then
  PY="${RSI_PYTHON:-$ROOT/eval/.venv/bin/python}"
  : "${RSE_RCHAIN_MOCK_FOLDS_MANIFEST:?RSE_MOCK=1: set RSE_RCHAIN_MOCK_FOLDS_MANIFEST to the synthetic manifest path}"
  "$PY" "${TF[@]}" mock-manifest --domain code --mock --out "$RSE_RCHAIN_MOCK_FOLDS_MANIFEST"
  exit 0
fi
for v in $(compgen -e | grep -E '^(RSE_RCHAIN_MOCK_|RSE_B32_MOCK_)' || true); do
  echo "[rchain] $v is set but RSE_MOCK is not 1: laptop-only switch (unset it)" >&2; exit 3
done
PY="${RSI_PYTHON:-$HOME/venvs/rsi-gpu/bin/python}"
[ -f rse/data/sets_taco.json ] || { echo "[rchain] rse/data/sets_taco.json missing: run scripts/rse/taco_00_prepare.sh" \
  "first" >&2; exit 3; }
mkdir -p experiment_records/rse_rchain/logs
LOG=experiment_records/rse_rchain/logs
if [ -f rse/data/sets_rchain_code.json ]; then
  echo "[rchain] fold manifest exists: verify"
else
  rc=0
  "$PY" "${TF[@]}" refcheck --domain code ${RSE_LCB_SANDBOX:+--backend "$RSE_LCB_SANDBOX"} \
    > "$LOG/taco_folds_refcheck.log" 2>&1 || rc=$?
  tail -3 "$LOG/taco_folds_refcheck.log"
  if [ "$rc" = 3 ]; then echo "[rchain] reference check incomplete after its rounds: rerun this script" >&2; exit 3; fi
  [ "$rc" = 0 ] || { echo "[rchain] reference check failed (exit $rc): $LOG/taco_folds_refcheck.log" >&2; exit "$rc"; }
  "$PY" "${TF[@]}" select --domain code --write | tee "$LOG/taco_folds_select.log"
fi
if [ -f "${RSE_TACO_ITEMS_DIR:-experiment_records/rse_taco_items}/rchain_folds_manifest.json" ]; then
  echo "[rchain] fold items exist: verified below"
else
  "$PY" "${TF[@]}" export-items --domain code | tee "$LOG/taco_folds_items.log"
fi
"$PY" "${TF[@]}" verify --domain code | tee "$LOG/taco_folds_verify.log"
echo "[rchain] code folds ready: rse/data/sets_rchain_code.json (commit it with rse/data/taco_refcheck_rchain.json)"
