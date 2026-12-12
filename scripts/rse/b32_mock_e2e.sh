#!/usr/bin/env bash
# Laptop end-to-end test of the b32 scripts (b32_00 .. b32_05) in mock mode: no GPU, no model, no item file. Real
# manifests and ids (rse/data/sets_lcb.json for L_E, rse/data/sets_v1.json and the math exclusion files), a synthetic
# mock T_S manifest for the code construction role (rse.b32.domain.write_mock_taco_manifest), fw01.gen mock
# generation, the mock guard calibration, mock adapters, and the real lock / build / gate code.
#   bash scripts/rse/b32_mock_e2e.sh [pass|reject|guard-fail|random-eq|build-fail|refusals|all] [code|math|both]
#   (defaults: all both). RSE_OUT_BASE = the output base dir (default a fresh mktemp -d; delete it afterwards).
# Per domain, b32_00 + b32_01 run once into <base>/<domain>/base (prepare, guard, health, report, health gate,
# headroom freeze); every scenario starts from a copy of it and runs b32_02 .. b32_04. Synthetic quality via
# RSE_I2_MOCK_SKILL (accuracy offset by stage label; zero adapters 0):
#   pass        eval T1 +0.3, solved T1 +0.2        -> run verdict pass, passed [T1]; then b32_05 runs the follow-up
#   reject      eval T1 -0.1, C1 -0.1               -> both reject -> reject
#   guard-fail  eval T1 +0.3, solved T1 -0.4        -> T1 not pass, criterion guard_lo_gt_minus3 false
#   random-eq   eval T1 +0.3, R-T1 +0.3             -> T1 not above its matched random -> unresolved
#   build-fail  RSE_LCB_MOCK_BUILD_FAIL=T1,C1       -> both recorded construction failures; no eval stage;
#                                                      verdict no_usable_candidate
#   refusals    (copies of the pass run) a resumed complete eval leaves its ledgers unchanged; RSE_DRY_RUN=1 b32_03
#               prints the estimate and stops before the evaluation; eval without headroom/frozen.json; a headroom
#               refreeze after eval started; RSE_B32_MOCK_MIN_H=100000 -> b32_01 exit 5, then health-gate-override ->
#               b32_01 proceeds; build --ids-file with 6 S ids -> exit 7, then s-extra + build -> C1 a recorded
#               failure; an E id (code: also an L_S id) in --ids-file -> refused; followup for a candidate that did
#               not pass -> refused. Code base run: health (L_E, lcb_v6) + health_s (T_S, taco_verified), the T_S
#               breakdown and the stdin vs functional mix with the stated limitation in analysis/health.json / .md.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$(cd "$here/../.." && pwd -P)"
mode="${1:-all}"
doms="${2:-both}"
base="${RSE_OUT_BASE:-$(mktemp -d)}"; mkdir -p "$base"; base="$(cd "$base" && pwd -P)"
PY="${RSI_PYTHON:-$root/eval/.venv/bin/python}"
export RSE_MOCK=1 RSE_N_BOOT="${RSE_N_BOOT:-300}" RSE_GPUS="${RSE_GPUS:-0,1,2}"
export RSE_B32_CALIBRATE_REPS="${RSE_B32_CALIBRATE_REPS:-200}"
unset RSE_B32_COUNTS RSE_B32_GUARD_SAMPLES RSE_B32_MOCK_MIN_H RSE_LCB_MOCK_BUILD_FAIL RSE_DRY_RUN RSE_B32_S_EXTRA \
      RSE_B32_CONCURRENCY RSE_B32_CONCURRENCY_64K 2> /dev/null || true
# the code construction role T_S (rse/data/sets_taco.json) exists only on the server: a synthetic mock T_S manifest
# (600 ids, almost all stdin, synthetic per-id metadata; no item file, no tests) stands in, honoured only with RSE_MOCK=1
export RSE_B32_MOCK_TACO_MANIFEST="$base/mock_sets_taco.json"
(cd "$root" && "$PY" -I -c 'import sys; sys.path[:0] = [".", "eval"]
from rse.b32 import domain as DM
DM.write_mock_taco_manifest(sys.argv[1])' "$RSE_B32_MOCK_TACO_MANIFEST") || { echo "could not write the mock T_S manifest"; exit 1; }
case "$doms" in
  both) DOMS=(code math) ;;
  code|math) DOMS=("$doms") ;;
  *) echo "usage: $0 [pass|reject|guard-fail|random-eq|build-fail|refusals|all] [code|math|both]"; exit 2 ;;
esac
skill_of() {
  case "$1" in
    pass)       echo '{"eval":{"T1":0.3},"solved":{"T1":0.2}}' ;;
    reject)     echo '{"eval":{"T1":-0.1,"C1":-0.1}}' ;;
    guard-fail) echo '{"eval":{"T1":0.3},"solved":{"T1":-0.4}}' ;;
    random-eq)  echo '{"eval":{"T1":0.3,"R-T1":0.3}}' ;;
    *)          echo '{}' ;;
  esac
}
fail() { echo "[$D/$1] $2"; [ -n "${3:-}" ] && [ -f "$3" ] && tail -30 "$3"; exit 1; }
use() {   # use DOMAIN DIRNAME SCENARIO: point the scripts at <base>/<domain>/<dirname>
  D="$1"; export RSE_B32_DOMAIN="$1" RSE_B32_OUT="$base/$1/$2" RSE_I2_MOCK_SKILL="$(skill_of "$3")"
  mkdir -p "$base/$1"
}
run_script() {   # run_script TAG SCRIPT
  echo "== [$D/$1] $2"
  bash "$here/$2.sh" > "$RSE_B32_OUT.$2.log" 2>&1 || fail "$1" "$2 failed: $RSE_B32_OUT.$2.log" "$RSE_B32_OUT.$2.log"
}
B() { (cd "$root" && "$PY" -I rse/b32/cli.py "$@" --domain "$D" --run-dir "$RSE_B32_OUT" --mock --gpus "$RSE_GPUS"); }
ensure_base() {   # b32_00 + b32_01 once per domain
  use "$1" base none
  if [ -f "$RSE_B32_OUT/done/headroom_freeze.json" ]; then return 0; fi
  rm -rf "$RSE_B32_OUT"
  run_script base b32_00_prepare
  run_script base b32_01_health
  [ -f "$RSE_B32_OUT/headroom/frozen.json" ] || fail base "no headroom/frozen.json after b32_01"
  if [ "$1" = code ]; then   # T_S on health_s (TACO source), L_E on health; the T_S breakdown and the stated limitation
    "$PY" -I -c 'import json, sys
r = sys.argv[1]
h = json.load(open(r + "/analysis/health.json"))
assert h["stages"] == {"health": {"role": "L_E", "dir": r + "/health"}, "health_s": {"role": "T_S", "dir": r + "/health_s"}}, h["stages"]
assert json.load(open(r + "/health_s/stage.json"))["spec"]["dataset"] == "taco_verified"
assert json.load(open(r + "/health/stage.json"))["spec"]["dataset"] == "lcb_v6"
assert h["roles"]["S"]["n_items"] == 600 and h["roles"]["E"]["n_items"] == 282 and h["n_items"] == 882
assert set(h["S_by_platform"]) == {"atcoder", "codeforces", "codewars"} and len(h["S_by_difficulty"]) == 3
assert set(h["S_by_testtype"]) == {"stdin", "functional"}
m = h["testtype_mix"]; assert m["T_S"]["stdin_pct"] > 95 and 30 < m["L_E"]["functional_pct"] < 55, m
assert h["limitations"] and "Stated limitation" in open(r + "/analysis/health.md").read()
assert set(json.load(open(r + "/headroom/frozen.json"))["health_stages"]) == {"health", "health_s"}' "$RSE_B32_OUT" \
      || fail base "code health report: stages / T_S breakdown / test-type mix wrong ($RSE_B32_OUT/analysis/health.json)"
  fi
}
from_base() {   # from_base DOMAIN SCENARIO [DIRNAME]: a fresh copy of the domain's base run dir
  ensure_base "$1"
  local dn="${3:-$2}"
  rm -rf "$base/$1/$dn" "$base/$1/$dn".*.log
  cp -R "$base/$1/base" "$base/$1/$dn"
  rm -rf "$base/$1/$dn/.i2_lock"
  use "$1" "$dn" "$2"
}
gate_py() {   # gate_py TAG PYTHON-ASSERTIONS (d = analysis/gate.json, c = d["candidates"])
  "$PY" -I -c "import json, sys
d = json.load(open(sys.argv[1])); c = d.get('candidates') or {}
$2" "$RSE_B32_OUT/analysis/gate.json" || fail "$1" "unexpected gate record: $RSE_B32_OUT/analysis/gate.json"
}
run_one() {   # run_one DOMAIN SCENARIO
  local scen="$2"
  from_base "$1" "$scen"
  [ "$scen" = build-fail ] && export RSE_LCB_MOCK_BUILD_FAIL=T1,C1
  run_script "$scen" b32_02_build
  run_script "$scen" b32_03_eval
  run_script "$scen" b32_04_gate
  unset RSE_LCB_MOCK_BUILD_FAIL
  grep -q "MOCK RUN" "$RSE_B32_OUT/analysis/report.md" || fail "$scen" "report.md lacks the MOCK RUN banner"
  case "$scen" in
    pass)
      gate_py pass 'assert d["verdict"] == "pass" and d["passed"] == ["T1"], (d["verdict"], d["passed"])
t = c["T1"]; assert all(t["criteria"][k] for k in ("dC_lo_gt_0", "vs_random_lo_gt_0", "guard_lo_gt_minus3")), t["criteria"]
assert d["level"] == 0.975 and t["readout_H"]["level"] == "one-sided 97.5%" and t["guard_V"]["level"] == "one-sided 95%"
assert abs(t["flows"]["identity_residual"]) < 1e-3 and d["cap"] == 32768'
      grep -q "estimated cost of eval" "$RSE_B32_OUT.b32_03_eval.log" || fail pass "no eval estimate printed"
      grep -q "estimated cost of solved" "$RSE_B32_OUT.b32_03_eval.log" || fail pass "no solved estimate printed"
      "$PY" -I -c 'import json, sys
for st, lo in (("eval", 2), ("solved", 2)):
    spec = json.load(open(sys.argv[1] + "/" + st + "/stage.json"))["spec"]
    assert spec["cap"] == 32768 and min(min(a["blocks"]) for a in spec["adapters"]) >= lo, st
g = json.load(open(sys.argv[1] + "/solved/stage.json"))["spec"]["adapters"]
assert {a["name"]: a["blocks"] for a in g}["zV"] == [2, 3, 4, 5]' "$RSE_B32_OUT" || fail pass "stage layout wrong"
      [ -f "$RSE_B32_OUT/calibration/calibration.md" ] || fail pass "no calibration written"
      run_script pass b32_05_followup
      "$PY" -I -c 'import json, sys
f = json.load(open(sys.argv[1] + "/analysis/followup.json")); assert list(f["candidates"]) == ["T1"], f["candidates"]
assert f["cap"] == 65536 and f["candidates"]["T1"]["label"] in ("better", "faster", "neither")
spec = json.load(open(sys.argv[1] + "/followup/stage.json"))["spec"]
assert spec["cap"] == 65536 and all(a["blocks"] == [10, 11] for a in spec["adapters"]), spec["adapters"]' \
        "$RSE_B32_OUT" || fail pass "follow-up record wrong" ;;
    reject)
      gate_py reject 'assert d["verdict"] == "reject", d["verdict"]
assert c["T1"]["verdict"] == "reject" and c["C1"]["verdict"] == "reject"' ;;
    guard-fail)
      gate_py guard-fail 't = c["T1"]; assert t["verdict"] != "pass" and "T1" not in d["passed"], t["verdict"]
assert t["criteria"]["dC_lo_gt_0"] and not t["criteria"]["guard_lo_gt_minus3"], t["criteria"]' ;;
    random-eq)
      gate_py random-eq 'assert d["verdict"] == "unresolved", d["verdict"]
t = c["T1"]; assert t["verdict"] == "unresolved" and not t["criteria"]["vs_random_lo_gt_0"], t["criteria"]' ;;
    build-fail)
      gate_py build-fail 'assert d["verdict"] == "no_usable_candidate" and d["passed"] == []
assert all(not v["evaluated"] and v["verdict"] == "construction_failed" for v in c.values()), c'
      [ -e "$RSE_B32_OUT/eval/stage.json" ] && fail build-fail "an evaluation stage ran with no candidate"
      [ -e "$RSE_B32_OUT/solved/stage.json" ] && fail build-fail "a solved stage ran with no candidate"
      grep -q '"status": "failed"' "$RSE_B32_OUT/build/candidates.json" || fail build-fail "failures not recorded" ;;
  esac
  echo "[$D/$scen] ok"
}
expect_fail() {   # expect_fail NAME PATTERN LOG CMD...
  local name="$1" pat="$2" log="$3"; shift 3
  if "$@" > "$log" 2>&1; then fail refusals "$name: expected a refusal, the command succeeded ($log)"; fi
  grep -qE "$pat" "$log" || fail refusals "$name: refused, but not for '$pat' ($log)" "$log"
  echo "[$D/refusals] $name: refused as expected"
}
sha_of() { "$PY" -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }
ids_json() {   # ids_json ROLE N OUT: the first N ids of role S / E of this domain (rse.b32.domain)
  (cd "$root" && "$PY" -I -c 'import json, sys; sys.path[:0] = [".", "eval"]
from rse.b32 import domain as DM
json.dump(DM.get(sys.argv[1]).ids(sys.argv[2])["ids"][:int(sys.argv[3])], open(sys.argv[4], "w"))' "$D" "$1" "$2" "$3")
}
copy_pass() {   # copy_pass DOMAIN NAME: a copy of the domain's pass run dir
  rm -rf "$base/$1/$2" "$base/$1/$2".*.log
  cp -R "$base/$1/pass" "$base/$1/$2"
  rm -rf "$base/$1/$2/.i2_lock"
  use "$1" "$2" pass
}
reset_build() {   # drop everything from the build on (refusal tests on a copy)
  rm -rf "$RSE_B32_OUT/build" "$RSE_B32_OUT/s_extra" "$RSE_B32_OUT/eval" "$RSE_B32_OUT/solved" \
         "$RSE_B32_OUT/followup" "$RSE_B32_OUT/analysis/gate.json" "$RSE_B32_OUT/analysis/report.md"
  rm -f "$RSE_B32_OUT"/done/{s_extra,build,eval,solved,calibrate,gate,followup,followup_report}.json
}
refusals() {   # refusals DOMAIN
  local d="$1" rc t0 t1
  [ -f "$base/$d/pass/analysis/gate.json" ] || run_one "$d" pass
  use "$d" pass pass
  t0="$(sha_of "$RSE_B32_OUT/eval/throughput.jsonl")"; t1="$(sha_of "$RSE_B32_OUT/solved/throughput.jsonl")"
  bash "$here/b32_03_eval.sh" > "$base/$d/resume.log" 2>&1 || fail refusals "resume failed ($base/$d/resume.log)"
  [ "$t0" = "$(sha_of "$RSE_B32_OUT/eval/throughput.jsonl")" ] && [ "$t1" = "$(sha_of "$RSE_B32_OUT/solved/throughput.jsonl")" ] \
    || fail refusals "resume: a ledger changed"
  echo "[$D/refusals] resume: complete eval / solved stages not redone"

  copy_pass "$d" followup-refused
  expect_fail followup-not-passed "did not pass" "$base/$d/followup-refused.log" B followup --candidates C1

  copy_pass "$d" dry
  rm -rf "$RSE_B32_OUT/eval" "$RSE_B32_OUT/solved"; rm -f "$RSE_B32_OUT"/done/{eval,solved}.json
  RSE_DRY_RUN=1 bash "$here/b32_03_eval.sh" > "$base/$d/dry.log" 2>&1 && grep -q "estimated cost of eval" "$base/$d/dry.log" \
    && grep -q "dry run: stopping before the evaluation" "$base/$d/dry.log" && [ ! -e "$RSE_B32_OUT/eval/stage.json" ] \
    || fail refusals "dry run did not print the estimate and stop before the evaluation ($base/$d/dry.log)"
  echo "[$D/refusals] dry run: estimate printed, stopped before the evaluation"

  copy_pass "$d" early-eval
  rm -rf "$RSE_B32_OUT/headroom" "$RSE_B32_OUT/eval" "$RSE_B32_OUT/solved"
  expect_fail eval-without-headroom "frozen\.json" "$base/$d/early-eval.log" B eval

  copy_pass "$d" late-freeze
  rm -f "$RSE_B32_OUT/headroom/frozen.json"
  expect_fail headroom-refreeze-after-eval "can no longer be" "$base/$d/late-freeze.log" B headroom-freeze

  copy_pass "$d" leak
  reset_build
  ids_json S 1 "$base/$d/s1.json"; ids_json E 1 "$base/$d/e1.json"
  "$PY" -I -c 'import json, sys; json.dump(json.load(open(sys.argv[1])) + json.load(open(sys.argv[2])), open(sys.argv[3], "w"))' \
    "$base/$d/s1.json" "$base/$d/e1.json" "$base/$d/leak_ids.json"
  expect_fail E-id-to-build "outside|LiveCodeBench L_E" "$base/$d/leak.log" B build --ids-file "$base/$d/leak_ids.json"
  [ -e "$RSE_B32_OUT/build/candidates.json" ] && fail refusals "leak: something was built"
  if [ "$d" = code ]; then   # L_S is kept unused (a fresh evaluation set for later generations): refused by name too
    (cd "$root" && "$PY" -I -c 'import json, sys; sys.path[:0] = [".", "eval"]
from rse.lcb import sets as SE
json.dump(json.load(open(sys.argv[1])) + SE.load("L_S")["ids"][:1], open(sys.argv[2], "w"))' "$base/$d/s1.json" \
      "$base/$d/ls_ids.json")
    expect_fail L_S-id-to-build "LiveCodeBench L_S" "$base/$d/leak-ls.log" B build --ids-file "$base/$d/ls_ids.json"
    [ -e "$RSE_B32_OUT/build/candidates.json" ] && fail refusals "L_S leak: something was built"
  fi

  copy_pass "$d" few-mixed
  reset_build
  ids_json S 6 "$base/$d/few_ids.json"
  rc=0; B build --ids-file "$base/$d/few_ids.json" > "$base/$d/few.log" 2>&1 || rc=$?
  [ "$rc" = 7 ] || fail refusals "few-mixed: expected exit 7, got $rc ($base/$d/few.log)" "$base/$d/few.log"
  [ -e "$RSE_B32_OUT/build/candidates.json" ] && fail refusals "few-mixed: something was built"
  B s-extra > "$base/$d/few-extra.log" 2>&1 || fail refusals "s-extra failed ($base/$d/few-extra.log)" "$base/$d/few-extra.log"
  B build --ids-file "$base/$d/few_ids.json" > "$base/$d/few2.log" 2>&1 \
    || fail refusals "build after s-extra failed ($base/$d/few2.log)" "$base/$d/few2.log"
  "$PY" -I -c 'import json, sys; d = json.load(open(sys.argv[1])); r = {x["name"]: x["status"] for x in d["rows"]}
assert r["C1"] == "failed" and r["T1"] == "ok", r' "$RSE_B32_OUT/build/candidates.json" \
    || fail refusals "few-mixed: wrong rows after s-extra ($RSE_B32_OUT/build/candidates.json)"
  echo "[$D/refusals] few-mixed: exit 7 before s-extra; after s-extra C1 is a recorded construction failure"

  from_base "$d" none min-h
  rm -f "$RSE_B32_OUT/health/gate.json" "$RSE_B32_OUT/done/health_gate.json"
  rc=0; RSE_B32_MOCK_MIN_H=100000 bash "$here/b32_01_health.sh" > "$base/$d/min-h.log" 2>&1 || rc=$?
  [ "$rc" = 5 ] || fail refusals "min-H: b32_01 should exit 5, got $rc ($base/$d/min-h.log)" "$base/$d/min-h.log"
  RSE_B32_MOCK_MIN_H=100000 B health-gate-override --accept H --reason "mock e2e: refusal test" > "$base/$d/min-h-ov.log" 2>&1 \
    || fail refusals "health-gate-override failed ($base/$d/min-h-ov.log)" "$base/$d/min-h-ov.log"
  RSE_B32_MOCK_MIN_H=100000 bash "$here/b32_01_health.sh" > "$base/$d/min-h2.log" 2>&1 \
    || fail refusals "b32_01 after the override failed ($base/$d/min-h2.log)" "$base/$d/min-h2.log"
  grep -q b32_health_gate_override "$RSE_B32_OUT/run_lock.json" || fail refusals "min-H: override not in the run lock"
  echo "[$D/refusals] min-H: exit 5 without the override; with the recorded override b32_01 proceeds"
  echo "[$D/refusals] all refusals behaved as expected"
}
for dm in "${DOMS[@]}"; do
  D="$dm"
  case "$mode" in
    pass|reject|guard-fail|random-eq|build-fail) run_one "$dm" "$mode" ;;
    refusals) refusals "$dm" ;;
    all) for s in pass reject guard-fail random-eq build-fail; do run_one "$dm" "$s"; done; refusals "$dm" ;;
    *) echo "usage: $0 [pass|reject|guard-fail|random-eq|build-fail|refusals|all] [code|math|both]"; exit 2 ;;
  esac
done
echo "[b32 mock e2e] done: $base"
