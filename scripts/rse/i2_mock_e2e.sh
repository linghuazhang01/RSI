#!/usr/bin/env bash
# Laptop end-to-end test of the iter-2 stage-1 scripts in mock mode (no GPU, no model).
#   bash scripts/rse/i2_mock_e2e.sh [pass|reject|unresolved|no-finalist|refusals|all]   (default all)
# Synthetic quality per stage via RSE_I2_MOCK_SKILL (accuracy offset of an adapter; zero adapters 0):
#   pass         T1 +0.3 in screening and confirmation, its random 0          -> G1 pass
#   reject       T1 +0.3 in screening, -0.1 in confirmation                    -> G1 reject (dC upper < +5)
#   unresolved   T1 +0.3 in screening and confirmation, R-T1 +0.3 too in confirmation (not above its random, dC
#                upper >= +5)                                                  -> G1 unresolved
#   no-finalist  every candidate -0.2 in screening                             -> terminal 'no finalist' (02 and 03 are
#                clean no-ops: exit 0, no server, no hconf/ or confirm/; 04 reports it)
#   refusals     (copies of the pass run) selection/comparison overlap (H_conf's selection record pointed at the
#                confirmation reference) -> gate refused; H_conf scoring before a finalist record -> refused; the
#                finalist adapter changed after select -> confirm refused;
#                an Hc_pool manifest meeting E_a -> hconf-score refused; a second script on a locked run dir refused;
#                a resumed complete stage leaves its throughput ledger unchanged; RSE_DRY_RUN=1 stops before the GPU.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$(cd "$here/../.." && pwd -P)"
mode="${1:-all}"
base="${RSE_OUT_BASE:-$(mktemp -d)}"; mkdir -p "$base"
PY="${RSI_PYTHON:-$root/eval/.venv/bin/python}"
export RSE_MOCK=1 RSE_N_BOOT="${RSE_N_BOOT:-300}" RSE_GPUS="${RSE_GPUS:-0,1,2}"
export RSE_ITEMS_DIR="${RSE_ITEMS_DIR:-$root/experiment_records/.rse_mock_items}"
if [ ! -f "$RSE_ITEMS_DIR/manifest.json" ]; then
  (cd "$root" && "$PY" -I rse/cli.py export-items --items-dir "$RSE_ITEMS_DIR" > /dev/null) || { echo "export-items failed"; exit 1; }
fi
skill_of() {
  case "$1" in
    pass)        echo '{"screen":{"T1":0.3},"confirm":{"T1":0.3}}' ;;
    reject)      echo '{"screen":{"T1":0.3},"confirm":{"T1":-0.1}}' ;;
    unresolved)  echo '{"screen":{"T1":0.3},"confirm":{"T1":0.3,"R-T1":0.3}}' ;;
    no-finalist) echo '{"screen":{"T1":-0.2,"C1":-0.2,"F1":-0.2}}' ;;
  esac
}
run_one() {
  local scen="$1" s
  export RSE_I2_OUT="$base/$scen" RSE_I2_MOCK_SKILL="$(skill_of "$scen")"
  for s in i2_00_prepare i2_01_screen i2_02_hconf i2_03_confirm i2_04_gate; do
    echo "== [$scen] $s"
    bash "$here/$s.sh" > "$RSE_I2_OUT.$s.log" 2>&1 || { echo "[$scen] $s failed: $RSE_I2_OUT.$s.log"; tail -30 "$RSE_I2_OUT.$s.log"; exit 1; }
  done
  local want; case "$scen" in pass) want=pass ;; reject) want=reject ;; unresolved) want=unresolved ;; no-finalist) want=no_finalist ;; esac
  grep -q "\"verdict\": \"$want\"" "$RSE_I2_OUT/analysis/gate.json" \
    || { echo "[$scen] expected verdict $want: $RSE_I2_OUT/analysis/gate.json"; grep '"verdict"' "$RSE_I2_OUT/analysis/gate.json"; exit 1; }
  grep -q "MOCK 运行" "$RSE_I2_OUT/analysis/report.md" || { echo "[$scen] report lacks the mock banner"; exit 1; }
  if [ "$scen" = no-finalist ]; then
    [ -e "$RSE_I2_OUT/confirm/stage.json" ] && { echo "[$scen] confirmation ran after no finalist"; exit 1; }
    [ -e "$RSE_I2_OUT/hconf" ] && { echo "[$scen] H_conf was scored after no finalist"; exit 1; }
    grep -q "no H_conf is drawn" "$RSE_I2_OUT.i2_02_hconf.log" || { echo "[$scen] i2_02 was not a no-op"; exit 1; }
  fi
  echo "[$scen] verdict $want: $RSE_I2_OUT/analysis/report.md"
}
expect_fail() {   # expect_fail NAME PATTERN LOG CMD...: CMD must exit non-zero and its log contain PATTERN
  local name="$1" pat="$2" log="$3"; shift 3
  if "$@" > "$log" 2>&1; then echo "[refusals] $name: expected a refusal, the command succeeded ($log)"; exit 1; fi
  grep -qE "$pat" "$log" "$RSE_I2_OUT"/logs/*.log 2>/dev/null || { echo "[refusals] $name: refused, but not for '$pat' ($log)"; tail -5 "$log"; exit 1; }
  echo "[refusals] $name: refused as expected"
}
sha_of() { "$PY" -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }
copy_pass() { rm -rf "$base/$1"; cp -R "$base/pass" "$base/$1"; export RSE_I2_OUT="$base/$1"; rm -rf "$RSE_I2_OUT/.i2_lock"; }
refusals() {
  [ -f "$base/pass/analysis/gate.json" ] || run_one pass
  export RSE_I2_MOCK_SKILL="$(skill_of pass)"
  # resume: a complete stage is not redone (ledger unchanged), the gate is reproduced
  export RSE_I2_OUT="$base/pass"
  local t0; t0=$(sha_of "$RSE_I2_OUT/confirm/throughput.jsonl")
  bash "$here/i2_03_confirm.sh" > "$base/resume.log" 2>&1 || { echo "[refusals] resume failed ($base/resume.log)"; exit 1; }
  [ "$t0" = "$(sha_of "$RSE_I2_OUT/confirm/throughput.jsonl")" ] || { echo "[refusals] resume: the ledger changed"; exit 1; }
  echo "[refusals] resume: complete confirmation stage not redone"
  # run lock: a second script while one holds the run dir
  mkdir "$RSE_I2_OUT/.i2_lock"
  local l0; l0=$(cat "$RSE_I2_OUT/logs/sets_check.txt" "$RSE_I2_OUT/logs/grader_check.json" "$RSE_I2_OUT/gpu_hours.tsv" | sha_of /dev/stdin)
  expect_fail concurrent "another i2 script" "$base/concurrent.log" bash "$here/i2_04_gate.sh"
  [ "$l0" = "$(cat "$RSE_I2_OUT/logs/sets_check.txt" "$RSE_I2_OUT/logs/grader_check.json" "$RSE_I2_OUT/gpu_hours.tsv" | sha_of /dev/stdin)" ] \
    || { echo "[refusals] concurrent: the refused script rewrote the running one's preflight logs"; exit 1; }
  rm -rf "$RSE_I2_OUT/.i2_lock"
  # dry run stops before the first GPU step
  rm -rf "$base/dry"; RSE_I2_OUT="$base/dry" RSE_DRY_RUN=1 bash "$here/i2_00_prepare.sh" > "$base/dry.log" 2>&1 \
    && grep -q "dry run: stopping before the guard" "$base/dry.log" && [ ! -e "$base/dry/guard/calibration_v3.json" ] \
    || { echo "[refusals] dry run did not stop before the guard ($base/dry.log)"; exit 1; }
  echo "[refusals] dry run: stopped before the guard calibration"

  copy_pass overlap
  (cd "$root" && "$PY" -I -c '
import json, sys, hashlib
sys.path[:0] = [".", "eval"]
from rse.i2 import stage1 as S
p = sys.argv[1]; d = json.load(open(p)); sd = sys.argv[2]
d["selection"].update(stage_dir="confirm", model="c0", stage_sha256=S._sha_file(sd + "/stage.json"),
                      complete_sha256=S._sha_file(sd + "/score_complete.json"))
json.dump(S._sealed({k: v for k, v in d.items() if k != "record_sha256"}), open(p, "w"))
' "$RSE_I2_OUT/hconf/frozen.json" "$RSE_I2_OUT/confirm")
  rm -f "$RSE_I2_OUT/done/gate.json"
  expect_fail selection-overlap "both selection and comparison samples" "$base/overlap.log" bash "$here/i2_04_gate.sh"

  copy_pass early-hconf
  rm -f "$RSE_I2_OUT/finalist.json"; rm -rf "$RSE_I2_OUT/hconf"
  expect_fail hconf-before-finalist "no finalist record" "$base/early-hconf.log" \
    bash -c "cd '$root' && '$PY' -I rse/i2/cli.py hconf-score --run-dir '$RSE_I2_OUT' --mock --gpus 0,1,2"

  copy_pass digest
  (cd "$root" && "$PY" -I -c '
import json, sys
p = sys.argv[1]; d = json.load(open(p)); d["gain"] = d.get("gain", 0) + 0.01; json.dump(d, open(p, "w"))
' "$RSE_I2_OUT/build/T1/adapter.json")
  rm -rf "$RSE_I2_OUT/confirm" "$RSE_I2_OUT/done/confirm.json"
  expect_fail finalist-digest "changed after it was frozen" "$base/digest.log" bash "$here/i2_03_confirm.sh"

  copy_pass hconf-overlap
  local man="$base/hconf-overlap/sets_i2_bad.json"
  (cd "$root" && "$PY" -I -c '
import json, sys, hashlib
sys.path[:0] = [".", "eval"]
from rse import sets as SE
from rse.i2 import sets2 as S2
d = json.load(open(S2.MANIFEST2)); ea = sorted(SE.role("E_a"))[0]
d["ids"] = sorted(d["ids"][1:] + [ea]); d["sha256"] = S2.sha_ids(d["ids"])
json.dump(d, open(sys.argv[1], "w"))
' "$man")
  rm -rf "$RSE_I2_OUT/hconf" "$RSE_I2_OUT/done/hconf_score.json"
  expect_fail hconf-role-overlap "overlaps a used role" "$base/hconf-overlap.log" \
    bash -c "cd '$root' && RSE_I2_OUT='$RSE_I2_OUT' '$PY' -I rse/i2/cli.py hconf-score --run-dir '$RSE_I2_OUT' --mock --gpus 0,1,2 --sets-i2 '$man'"
  echo "[refusals] all refusals behaved as expected"
}
case "$mode" in
  pass|reject|unresolved|no-finalist) run_one "$mode" ;;
  refusals) refusals ;;
  all) run_one pass; run_one reject; run_one unresolved; run_one no-finalist; refusals ;;
  *) echo "usage: $0 [pass|reject|unresolved|no-finalist|refusals|all]"; exit 2 ;;
esac
echo "[i2 mock e2e] done: $base"
