#!/usr/bin/env bash
# Laptop end-to-end test of every stage in mock mode (no GPU, no model): RSE_OUT defaults to a fresh temp dir.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
export RSE_MOCK=1 RSE_OUT="${RSE_OUT:-$(mktemp -d)/rse_mock}" RSE_N_BOOT="${RSE_N_BOOT:-300}"
mkdir -p "$(dirname "$RSE_OUT")"
for s in 00_smoke 01_history_sessions 02_score_ea 03_cards_notes 04_main_sessions 05_score_eb 06_analyze; do
  echo "== $s"; bash "$here/$s.sh" > "$RSE_OUT.$s.log" 2>&1 || { echo "stage $s failed: $RSE_OUT.$s.log"; tail -30 "$RSE_OUT.$s.log"; exit 1; }
done
echo "mock e2e done: $RSE_OUT/analysis/report.md"
