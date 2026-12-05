#!/usr/bin/env bash
# FW-01 iter-00: regenerate every analysis JSON and the results table from the run outputs (0 GPU).
source "$(dirname "$0")/common.sh"
CR=()
[ -d "$RUNS_DIR/B_math_s42_fw01_e0_cost" ] && CR=(--cost-run "$RUNS_DIR/B_math_s42_fw01_e0_cost")
[ -d "$OUT/e0_smoke" ] && { "$PY" -I fw01/analyze.py smoke --dir "$OUT/e0_smoke" ${CR[@]+"${CR[@]}"} || echo "[fw01] smoke checks FAILED (see smoke_report.json)"; }
R=()
[ -n "${RECORDED_TEST_ORIG:-}" ] && R=(--recorded-test-orig "$RECORDED_TEST_ORIG")
[ -d "$OUT/e1" ] && { "$PY" -I fw01/analyze.py e1 --dir "$OUT/e1" --out "$OUT/results" ${R[@]+"${R[@]}"} || echo "[fw01] E1 analysis exit $? (see results/e1.json)"; }
[ -d "$OUT/e2_score" ] && { "$PY" -I fw01/analyze.py e2 --score "$OUT/e2_score" --out "$OUT/results" --n-boot "${FW01_N_BOOT:-2000}" || echo "[fw01] E2 analysis exit $?"; }
"$PY" -I fw01/analyze.py table --out "$OUT/results"
awk -F'\t' 'NR > 1 && $7 != 1 { s += $4 } END { printf "[fw01] GPU-h so far (mock rows excluded): %.1f (%s)\n", s, FILENAME }' "$OUT/gpu_hours.tsv"
