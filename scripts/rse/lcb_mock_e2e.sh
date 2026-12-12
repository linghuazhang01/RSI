#!/usr/bin/env bash
# Laptop end-to-end test of the LiveCodeBench stage scripts (lcb_02_build, lcb_03_eval, lcb_04_gate) in mock mode, no
# GPU, no model, prepare-less: each scenario starts from `rse/lcb/stage.py mock-setup` (mock run lock, mock guard
# calibration, mock health stage) and, with RSE_LCB_FAKE_DEPS=1 (default here), the in-module fake of the data /
# scoring contract, so it runs before the data engineer's files exist. RSE_LCB_FAKE_DEPS=0 uses rse.lcb.* if present.
#   bash scripts/rse/lcb_mock_e2e.sh [pass|reject|unresolved|build-fail|partial|short-hard|refusals|integration|all]
#   (default all; 'integration' = the pass scenario on the data engineer's real rse.lcb layer, RSE_LCB_FAKE_DEPS=0:
#   mock-setup then runs rse.lcb.health prepare / guard / health)
# Synthetic quality via RSE_I2_MOCK_SKILL (accuracy offset at the 'eval' stage; zero adapters 0):
#   pass        T1 +0.3                               -> run verdict pass, passed [T1] (C1 reject)
#   reject      T1 -0.1, C1 -0.1                      -> both reject -> reject
#   unresolved  T1, R-T1, C1, R-C1 all +0.3           -> not above the matched random, dC upper >= 5 -> unresolved
#   build-fail  RSE_LCB_MOCK_BUILD_FAIL=T1,C1         -> both recorded construction failures; eval a no-op;
#                                                        verdict no_usable_candidate
#   partial     RSE_LCB_MOCK_BUILD_FAIL=C1, T1 -0.1    -> T1 evaluated and rejected, C1 construction_failed (not a
#                                                        zero-edit reject) -> run verdict reject_partial
#   short-hard  RSE_LCB_MOCK_N_E=60 (L_E has 60 items) -> lcb_02 stops at hard-check (< 80), nothing built
#   refusals    (copies of the pass run) eval before hard-freeze; hard-freeze after eval started; an L_E id passed to
#               build; a comparison block that is a selection block (seed overlap); < 20 mixed items -> build exit 7,
#               then s-extra + build -> C1 a recorded failure; a resumed complete eval leaves its ledger unchanged;
#               RSE_DRY_RUN=1 prints the GPU-hour estimate and stops before the evaluation server (no hard-freeze);
#               a failed health gate (health/gate.json pass false) refuses build unless RSE_LCB_ACCEPT_HEALTH_GATE=1
#               (then recorded in the run lock).
# The unresolved scenario also runs the optional all-L_E stage (RSE_LCB_ALL_LE=1); the others check it stays off.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$(cd "$here/../.." && pwd -P)"
mode="${1:-all}"
base="${RSE_OUT_BASE:-$(mktemp -d)}"; mkdir -p "$base"
PY="${RSI_PYTHON:-$root/eval/.venv/bin/python}"
export RSE_MOCK=1 RSE_N_BOOT="${RSE_N_BOOT:-300}" RSE_GPUS="${RSE_GPUS:-0,1,2}" RSE_LCB_FAKE_DEPS="${RSE_LCB_FAKE_DEPS:-1}"
ST=("$PY" -I "$root/rse/lcb/stage.py")
skill_of() {
  case "$1" in
    pass)       echo '{"eval":{"T1":0.3}}' ;;
    reject)     echo '{"eval":{"T1":-0.1,"C1":-0.1}}' ;;
    partial)    echo '{"eval":{"T1":-0.1}}' ;;
    unresolved) echo '{"eval":{"T1":0.3,"R-T1":0.3,"C1":0.3,"R-C1":0.3}}' ;;
    *)          echo '{}' ;;
  esac
}
setup() {   # setup SCEN: fresh run dir with the mock health stage
  export RSE_LCB_OUT="$base/$1" RSE_I2_MOCK_SKILL="$(skill_of "$1")"
  rm -rf "$RSE_LCB_OUT"
  (cd "$root" && "${ST[@]}" mock-setup --run-dir "$RSE_LCB_OUT" --mock --gpus "$RSE_GPUS") > "$RSE_LCB_OUT.setup.log" 2>&1 \
    || { echo "[$1] mock-setup failed: $RSE_LCB_OUT.setup.log"; tail -20 "$RSE_LCB_OUT.setup.log"; exit 1; }
}
want_verdict() {
  grep -q "\"verdict\": \"$2\"" "$RSE_LCB_OUT/analysis/gate.json" \
    || { echo "[$1] expected verdict $2: $RSE_LCB_OUT/analysis/gate.json"; grep '"verdict"' "$RSE_LCB_OUT/analysis/gate.json" | head -3; exit 1; }
  grep -q "MOCK 运行" "$RSE_LCB_OUT/analysis/report.md" || { echo "[$1] report lacks the mock banner"; exit 1; }
}
run_scripts() {
  local s
  for s in lcb_02_build lcb_03_eval lcb_04_gate; do
    echo "== [$1] $s"
    bash "$here/$s.sh" > "$RSE_LCB_OUT.$s.log" 2>&1 || { echo "[$1] $s failed: $RSE_LCB_OUT.$s.log"; tail -30 "$RSE_LCB_OUT.$s.log"; exit 1; }
  done
}
run_one() {
  local scen="$1"
  setup "$scen"
  case "$scen" in
    pass|reject|unresolved)
      [ "$scen" = unresolved ] && export RSE_LCB_ALL_LE=1      # the optional descriptive all-L_E stage, once
      run_scripts "$scen"; want_verdict "$scen" "$scen"; unset RSE_LCB_ALL_LE
      grep -q "estimated cost of eval" "$RSE_LCB_OUT.lcb_03_eval.log" || { echo "[$scen] no GPU-hour estimate printed"; exit 1; }
      if [ "$scen" = unresolved ]; then
        "$PY" -I -c 'import json, sys; d = json.load(open(sys.argv[1]))
assert d["candidates"]["T1"]["all_L_E_measured"]["n_rest"] > 0' "$RSE_LCB_OUT/analysis/gate.json" || { echo "[$scen] no all-L_E readout"; exit 1; }
      else
        [ -e "$RSE_LCB_OUT/eval_rest" ] && { echo "[$scen] the all-L_E stage ran although it is off by default"; exit 1; }
      fi
      if [ "$scen" = pass ]; then
        grep -q '"passed": \[' "$RSE_LCB_OUT/analysis/gate.json" && "$PY" -I -c '
import json, sys; d = json.load(open(sys.argv[1])); assert d["passed"] == ["T1"], d["passed"]
assert d["level"] == 0.975 and d["candidates"]["T1"]["readout_80k"]["level"] == "one-sided 97.5%"' "$RSE_LCB_OUT/analysis/gate.json" \
          || { echo "[pass] passed list / level wrong"; exit 1; }
      fi ;;
    build-fail)
      export RSE_LCB_MOCK_BUILD_FAIL=T1,C1
      run_scripts "$scen"; unset RSE_LCB_MOCK_BUILD_FAIL
      want_verdict "$scen" no_usable_candidate
      [ -e "$RSE_LCB_OUT/eval/stage.json" ] && { echo "[$scen] evaluation ran with no candidate"; exit 1; }
      grep -q '"status": "failed"' "$RSE_LCB_OUT/build/candidates.json" || { echo "[$scen] failures not recorded"; exit 1; } ;;
    partial)
      export RSE_LCB_MOCK_BUILD_FAIL=C1
      run_scripts "$scen"; unset RSE_LCB_MOCK_BUILD_FAIL
      want_verdict "$scen" reject_partial
      "$PY" -I -c 'import json, sys; d = json.load(open(sys.argv[1])); c = d["candidates"]
assert c["C1"]["verdict"] == "construction_failed" and not c["C1"]["evaluated"], c["C1"]
assert c["T1"]["verdict"] == "reject" and c["T1"]["evaluated"] and d["not_evaluated"] == ["C1"]
assert "not a negative result" in d["next"]' "$RSE_LCB_OUT/analysis/gate.json" || { echo "[$scen] wrong per-candidate verdicts"; exit 1; } ;;
    short-hard)
      export RSE_LCB_MOCK_N_E=60
      setup "$scen"
      if bash "$here/lcb_02_build.sh" > "$RSE_LCB_OUT.lcb_02_build.log" 2>&1; then
        echo "[$scen] lcb_02 should have stopped at hard-check"; exit 1; fi
      unset RSE_LCB_MOCK_N_E
      grep -q "below 80" "$RSE_LCB_OUT/logs/hard_check.log" || { echo "[$scen] no hard-check message"; exit 1; }
      [ -e "$RSE_LCB_OUT/build" ] && { echo "[$scen] something was built"; exit 1; } ;;
  esac
  echo "[$scen] ok"
}
expect_fail() {   # expect_fail NAME PATTERN LOG CMD...
  local name="$1" pat="$2" log="$3"; shift 3
  if "$@" > "$log" 2>&1; then echo "[refusals] $name: expected a refusal, the command succeeded ($log)"; exit 1; fi
  grep -qE "$pat" "$log" || { echo "[refusals] $name: refused, but not for '$pat' ($log)"; tail -5 "$log"; exit 1; }
  echo "[refusals] $name: refused as expected"
}
sha_of() { "$PY" -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }
copy_pass() { rm -rf "$base/$1"; cp -R "$base/pass" "$base/$1"; export RSE_LCB_OUT="$base/$1"; rm -rf "$RSE_LCB_OUT/.i2_lock"; }
S() { (cd "$root" && "${ST[@]}" "$@" --run-dir "$RSE_LCB_OUT" --mock --gpus "$RSE_GPUS"); }
refusals() {
  [ -f "$base/pass/analysis/gate.json" ] || run_one pass
  export RSE_I2_MOCK_SKILL="$(skill_of pass)" RSE_LCB_OUT="$base/pass"
  local t0; t0=$(sha_of "$RSE_LCB_OUT/eval/throughput.jsonl")
  bash "$here/lcb_03_eval.sh" > "$base/resume.log" 2>&1 || { echo "[refusals] resume failed ($base/resume.log)"; exit 1; }
  [ "$t0" = "$(sha_of "$RSE_LCB_OUT/eval/throughput.jsonl")" ] || { echo "[refusals] resume: the ledger changed"; exit 1; }
  echo "[refusals] resume: complete evaluation stage not redone"

  copy_pass dry
  rm -rf "$RSE_LCB_OUT/eval" "$RSE_LCB_OUT/done/eval.json"
  RSE_DRY_RUN=1 bash "$here/lcb_03_eval.sh" > "$base/dry.log" 2>&1 && grep -q "estimated cost of eval" "$base/dry.log" \
    && grep -q "dry run: stopping before the evaluation" "$base/dry.log" && [ ! -e "$RSE_LCB_OUT/eval/stage.json" ] \
    || { echo "[refusals] dry run did not print the estimate and stop before the evaluation ($base/dry.log)"; exit 1; }
  echo "[refusals] dry run: estimate printed, stopped before the evaluation"

  copy_pass early-eval
  rm -rf "$RSE_LCB_OUT/hard" "$RSE_LCB_OUT/eval"
  expect_fail eval-before-hard-freeze "no frozen hard set" "$base/early-eval.log" S eval

  copy_pass late-freeze
  rm -f "$RSE_LCB_OUT/hard/frozen.json"
  expect_fail hard-freeze-after-eval "evaluation stage has started" "$base/late-freeze.log" S hard-freeze

  copy_pass leak
  rm -rf "$RSE_LCB_OUT/build"
  (cd "$root" && "$PY" -I -c 'import json, sys; json.dump(["lcbm-s000", "lcbm-e000"], open(sys.argv[1], "w"))' "$base/leak_ids.json")
  expect_fail L_E-id-to-build "outside the construction role" "$base/leak.log" S build --ids-file "$base/leak_ids.json"
  [ -e "$RSE_LCB_OUT/build/candidates.json" ] && { echo "[refusals] leak: something was built"; exit 1; }

  copy_pass seed
  rm -rf "$RSE_LCB_OUT/eval"
  expect_fail seed-overlap "selection block" "$base/seed.log" env RSE_LCB_MOCK_FIRST_BLOCK=1 bash -c \
    "cd '$root' && '$PY' -I rse/lcb/stage.py eval --run-dir '$RSE_LCB_OUT' --mock --gpus '$RSE_GPUS'"

  copy_pass few-mixed
  rm -rf "$RSE_LCB_OUT/build" "$RSE_LCB_OUT/eval" "$RSE_LCB_OUT/analysis"
  (cd "$root" && "$PY" -I -c 'import json, sys; json.dump(["lcbm-s%03d" % k for k in range(6)], open(sys.argv[1], "w"))' "$base/few_ids.json")
  local rc=0; S build --ids-file "$base/few_ids.json" > "$base/few.log" 2>&1 || rc=$?
  [ "$rc" = 7 ] && grep -q "s-extra" "$base/few.log" || { echo "[refusals] few-mixed: expected exit 7 with the s-extra advice ($base/few.log)"; exit 1; }
  [ -e "$RSE_LCB_OUT/build/candidates.json" ] && { echo "[refusals] few-mixed: something was built"; exit 1; }
  S s-extra > "$base/few-extra.log" 2>&1 || { echo "[refusals] s-extra failed ($base/few-extra.log)"; exit 1; }
  S build --ids-file "$base/few_ids.json" > "$base/few2.log" 2>&1 || { echo "[refusals] build after s-extra failed ($base/few2.log)"; exit 1; }
  "$PY" -I -c '
import json, sys; d = json.load(open(sys.argv[1])); r = {x["name"]: x["status"] for x in d["rows"]}
assert r["C1"] == "failed" and r["T1"] == "ok", r
assert d["material"]["s_extra"] is not None' "$RSE_LCB_OUT/build/candidates.json" || { echo "[refusals] few-mixed: wrong rows"; exit 1; }
  echo "[refusals] few-mixed: exit 7 before s-extra; after s-extra C1 is a recorded construction failure"

  copy_pass hgate
  rm -rf "$RSE_LCB_OUT/build" "$RSE_LCB_OUT/eval" "$RSE_LCB_OUT/analysis"
  printf '{"pass": false, "W_share": 0.09, "T_share": 0.02, "n_hard": 120, "reasons": ["W share 9%% < 15%%"]}\n' \
    > "$RSE_LCB_OUT/health/gate.json"
  expect_fail health-gate "health gate did not pass" "$base/hgate.log" env -u RSE_LCB_ACCEPT_HEALTH_GATE bash -c \
    "cd '$root' && '$PY' -I rse/lcb/stage.py build --run-dir '$RSE_LCB_OUT' --mock --gpus '$RSE_GPUS'"
  [ -e "$RSE_LCB_OUT/build/candidates.json" ] && { echo "[refusals] health gate: something was built"; exit 1; }
  RSE_LCB_ACCEPT_HEALTH_GATE=1 S build > "$base/hgate2.log" 2>&1 || { echo "[refusals] override build failed ($base/hgate2.log)"; exit 1; }
  grep -q lcb_health_gate_override "$RSE_LCB_OUT/run_lock.json" || { echo "[refusals] override not in the run lock"; exit 1; }
  echo "[refusals] health gate: refused without the override; with RSE_LCB_ACCEPT_HEALTH_GATE=1 built and recorded"
  echo "[refusals] all refusals behaved as expected"
}
case "$mode" in
  pass|reject|unresolved|build-fail|partial|short-hard) run_one "$mode" ;;
  refusals) refusals ;;
  integration)
    [ -f "$root/rse/lcb/health.py" ] || { echo "[integration] rse/lcb/health.py absent: skipped"; exit 0; }
    # synthetic mock health statistics are meaningless for the W / T health gate: accept it (recorded) unless set
    export RSE_LCB_FAKE_DEPS=0 RSE_LCB_ACCEPT_HEALTH_GATE="${RSE_LCB_ACCEPT_HEALTH_GATE:-1}"
    base="$base/integration"; mkdir -p "$base"; run_one pass ;;
  all) for s in pass reject unresolved build-fail partial short-hard; do run_one "$s"; done; refusals ;;
  *) echo "usage: $0 [pass|reject|unresolved|build-fail|partial|short-hard|refusals|integration|all]"; exit 2 ;;
esac
echo "[lcb mock e2e] done: $base"
