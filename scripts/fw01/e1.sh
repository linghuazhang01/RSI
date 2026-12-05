#!/usr/bin/env bash
# FW-01 E1 (~72 GPU-h): endpoint reproduction and the budget ladder; one launch per model on all 7 GPUs.
#   M_END=/path/merged_M_end  M_1=/path/merged_M_1   pilot merged weights (rebuild: python -I fw01/e1.py merge ...)
#   BRIDGE_ADAPTERS="C1.safetensors C2.safetensors C3.safetensors"   optional adapter-sum bridge (pilot raw LoRAs)
#   RECORDED_TEST_ORIG=76.30   the server-recorded M_0 16k test score (points), for the reproduction check
#   E1_BMAX_SUBSET=1000        only if the E0 cost rule fired (e0_smoke/smoke_report.json
#                              calibrate.price_ratio_bmax_vs_64k.rule_fires); drawn from the whole 2,000 panel
#   E1_ONLY=m0,m_end,m1        which launches to run (default all)
source "$(dirname "$0")/common.sh"
roles
# A-1 smoke part must have passed (impl-00 round 2, codex); a mock chain only prints it
SMOKE="$OUT/e0_smoke/smoke_report.json"
if ! "$PY" -I -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("A1_smoke_part") else 1)' "$SMOKE" 2>/dev/null; then
  if [ "${FW01_MOCK:-0}" = 1 ]; then
    echo "[fw01] (mock) E0 smoke not passed or missing: $SMOKE; continuing the mock chain"
  else
    echo "[fw01] E0 smoke not passed or missing: $SMOKE (bash scripts/fw01/e0_smoke.sh first)"; exit 1
  fi
fi
ONLY="${E1_ONLY:-m0,m_end,m1}"
SUB=(--bmax-subset "${E1_BMAX_SUBSET:-0}")
run_key() {
  local key="$1" model="$2"; shift 2
  timed "e1_$key" "$PY" -I fw01/e1.py run --key "$key" --model "$model" --out "$OUT/e1" --gpus "$GPUS" "${SUB[@]}" \
    "$@" ${MFLAG[@]+"${MFLAG[@]}"} 2>&1 | tee "$OUT/logs/e1_$key.log"
}
if [[ ",$ONLY," == *",m0,"* ]]; then
  if [ -n "${BRIDGE_ADAPTERS:-}" ]; then
    read -r -a B <<< "$BRIDGE_ADAPTERS"; run_key m0 "$MODEL" --bridge-adapters "${B[@]}"
  else
    run_key m0 "$MODEL"
  fi
fi
[[ ",$ONLY," == *",m_end,"* ]] && run_key m_end "${M_END:?set M_END to the merged M_end weights}"
[[ ",$ONLY," == *",m1,"* ]] && run_key m1 "${M_1:?set M_1 to the merged M_1 weights}"
R=()
[ -n "${RECORDED_TEST_ORIG:-}" ] && R=(--recorded-test-orig "$RECORDED_TEST_ORIG")
rc=0
"$PY" -I fw01/analyze.py e1 --dir "$OUT/e1" --out "$OUT/results" ${R[@]+"${R[@]}"} | tee "$OUT/logs/e1_analyze.log" || rc=$?
[ "$rc" = 0 ] || { echo "[fw01] E1 analysis stopped (exit $rc; 4 = the M_0 16k test reading does not reproduce RECORDED_TEST_ORIG): see $OUT/results/e1.json"; exit "$rc"; }
