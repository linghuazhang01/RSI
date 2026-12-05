#!/usr/bin/env bash
# FW-01 iter-00: regenerate every analysis JSON and the results table from the run outputs (0 GPU).
# audit-01 #10: every failed step is listed at the end and the script exits non-zero; an existing E1 reproduction
# status is never overwritten (the E1 analysis is written to a temporary dir and kept only if the status is
# unchanged; the recorded server value is reused from results/e1.json when RECORDED_TEST_ORIG is not set); the E2
# analysis is only re-run after e2_score.sh made the first (frozen) read, never as the first read itself.
source "$(dirname "$0")/common.sh"
set +e
FAILED=()
step() {        # step NAME CMD ...: run, record a failure (exit code) without stopping the other steps
  local name="$1"; shift
  "$@"
  local rc=$?
  [ "$rc" = 0 ] || { FAILED+=("$name (exit $rc)"); echo "[fw01] step $name FAILED (exit $rc)" >&2; }
  return 0
}
CR=()
[ -d "$RUNS_DIR/B_math_s42_fw01_e0_cost" ] && CR=(--cost-run "$RUNS_DIR/B_math_s42_fw01_e0_cost")
[ -d "$OUT/e0_smoke" ] && step smoke "$PY" -I fw01/analyze.py smoke --dir "$OUT/e0_smoke" ${CR[@]+"${CR[@]}"}

e1_step() {
  local old="$OUT/results/e1.json" tmp rec rc=0
  rec="${RECORDED_TEST_ORIG:-}"
  if [ -z "$rec" ] && [ -f "$old" ]; then
    rec=$("$PY" -I -c 'import json, sys; r = (json.load(open(sys.argv[1])).get("reproduction") or {}).get("recorded"); print("" if r is None else r)' "$old") || return 7
  fi
  mkdir -p "$OUT/results" || return 7
  tmp=$(mktemp -d "$OUT/results/.e1_tmp.XXXXXX") || return 7
  R=()
  [ -n "$rec" ] && R=(--recorded-test-orig "$rec")
  "$PY" -I fw01/analyze.py e1 --dir "$OUT/e1" --out "$tmp" ${R[@]+"${R[@]}"} || rc=$?
  if [ ! -f "$tmp/e1.json" ]; then rm -rf "$tmp"; return $(( rc ? rc : 7 )); fi
  if [ -f "$old" ] && ! "$PY" -I -c '
import json, sys
k = ("passed", "blocking", "recorded")
o, n = ((json.load(open(p)).get("reproduction") or {}) for p in sys.argv[1:3])
# an existing status (passed / blocking / recorded value) must come out the same
sys.exit(0 if o.get("passed") is None and not o.get("blocking") or all(o.get(x) == n.get(x) for x in k) else 1)' "$old" "$tmp/e1.json"; then
    echo "[fw01] E1 re-analysis would change the existing reproduction status in $old; kept the old file" \
      "(new one left in $tmp)" >&2
    return 8
  fi
  mkdir -p "$OUT/results" && mv "$tmp/e1.json" "$old" && rm -rf "$tmp"
  return $rc       # 4 = reproduction blocking (kept and reported)
}
[ -d "$OUT/e1" ] && step e1 e1_step
if [ -d "$OUT/e2_score" ]; then
  if [ -f "$OUT/e2_score/confirm_list.json" ]; then
    step e2 "$PY" -I fw01/analyze.py e2 --score "$OUT/e2_score" --out "$OUT/results" --n-boot "${FW01_N_BOOT:-2000}"
  else
    echo "[fw01] E2: no first read yet (e2_score/confirm_list.json missing); the first read is made by" \
      "scripts/fw01/e2_score.sh after the calibration. Skipped."
  fi
fi
step table "$PY" -I fw01/analyze.py table --out "$OUT/results"
awk -F'\t' 'NR > 1 && $7 != 1 { s += $4 } END { printf "[fw01] GPU-h so far (mock rows excluded): %.1f (%s)\n", s, FILENAME }' "$OUT/gpu_hours.tsv"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "[fw01] analyze_all: ${#FAILED[@]} step(s) failed: ${FAILED[*]}" >&2
  exit 1
fi
echo "[fw01] analyze_all: all steps passed"
