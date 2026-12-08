#!/usr/bin/env bash
# Laptop end-to-end test of every stage in mock mode (no GPU, no model).
#   bash scripts/rse/mock_e2e.sh [healthy|gate-fail|both|negatives|all]     (default both)
# healthy:   synthetic iter-0 reference dirs are generated and imported (fingerprint-checked), every stage runs, the
#            decision report must show gate 0 passed and a triggered branch.
# gate-fail: the same with RSE_MOCK_GUARD_REJECT='^(AT|RA)_' (every attr / random-attr candidate degenerate in the main
#            comparison): the report must show gate 0 failed and must contain no D1 / D2 reading or branch.
# negatives: (after healthy; works on copies of its output, no stage is rerun from scratch)
#   resume           rerunning 05 on a complete stage: replicas.json and throughput.jsonl unchanged (no new work)
#   missing-cand     an allocated main thread without a terminal state -> collection refused; one allocated
#                    candidate removed from candidates.json -> analysis refused / gate 0 fails
#   incomplete       one sample line removed from a main candidate's records -> analysis refused
#   calib-change     the guard calibration replaced (self-consistent, different hash) -> 05 refused by the run lock
#   drift-fail       E_a re-scored with a drifting zero adapter -> 03 stops at the stage gate, no cards published
#   partial-exp      completion record removed from the published experience -> 04 refused; 03 sets the partial
#                    dir aside (never adopted) and publishes a fresh, verified version
# RSE_OUT (per scenario: $RSE_OUT_BASE/<scenario>) defaults to a fresh temp dir.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$(cd "$here/../.." && pwd -P)"
mode="${1:-both}"
base="${RSE_OUT_BASE:-$(mktemp -d)}"
PY="${RSI_PYTHON:-$root/eval/.venv/bin/python}"
# per-role item files + S view (audit round 2 B2/B3): the explicit CPU export step, once; under the repo so the sandbox
# denies the held-out files (mock runs check that location too). The pool is only read (data/processed is never written).
export RSE_ITEMS_DIR="${RSE_ITEMS_DIR:-$root/experiment_records/.rse_mock_items}"
if [ ! -f "$RSE_ITEMS_DIR/manifest.json" ]; then
  (cd "$root" && "$PY" -I rse/cli.py export-items --items-dir "$RSE_ITEMS_DIR" > /dev/null) \
    || { echo "export-items failed"; exit 1; }
fi
run_one() {
  local scen="$1"
  export RSE_MOCK=1 RSE_OUT="$base/$scen/rse_mock" RSE_N_BOOT="${RSE_N_BOOT:-300}"
  mkdir -p "$RSE_OUT"
  export RSE_REFERENCE_DIR="$base/$scen/mock_iter0_reference"
  if [ "$scen" = gate-fail ]; then export RSE_MOCK_GUARD_REJECT='^(AT|RA)_'; else unset RSE_MOCK_GUARD_REJECT; fi
  (cd "$root" && FW01_MODEL="${RSE_MODEL:-qwen3.5-9b}" "$PY" -I rse/cli.py make-mock-reference --out "$RSE_REFERENCE_DIR/ea_hist" --eval-set E_a >/dev/null \
     && FW01_MODEL="${RSE_MODEL:-qwen3.5-9b}" "$PY" -I rse/cli.py make-mock-reference --out "$RSE_REFERENCE_DIR/eb_main" --eval-set E_b >/dev/null \
     && FW01_MODEL="${RSE_MODEL:-qwen3.5-9b}" "$PY" -I rse/cli.py make-mock-reference --out "$RSE_REFERENCE_DIR/smoke_hist" --eval-set P >/dev/null)
  for s in 00_smoke 01_history_sessions 02_score_ea 03_cards_notes 04_main_sessions 05_score_eb 06_analyze; do
    echo "== [$scen] $s"
    bash "$here/$s.sh" > "$RSE_OUT.$s.log" 2>&1 || { echo "stage $s failed: $RSE_OUT.$s.log"; tail -30 "$RSE_OUT.$s.log"; exit 1; }
  done
  local rep="$RSE_OUT/analysis/report.md"
  if [ "$scen" = healthy ]; then
    grep -q "触发的分支" "$rep" && ! grep -q "第 0 关（有效性）未通过" "$rep" \
      || { echo "[$scen] expected gate 0 to pass and a branch to be reported: $rep"; exit 1; }
  else
    grep -q "第 0 关（有效性）未通过" "$rep" && ! grep -q "触发的分支" "$rep" && ! grep -q "D1 = attr" "$rep" \
      || { echo "[$scen] expected gate 0 to fail with no method conclusion: $rep"; exit 1; }
  fi
  echo "[$scen] mock e2e done: $rep"
}
expect_fail() {   # expect_fail NAME LOG CMD...: CMD must exit non-zero
  local name="$1" log="$2"; shift 2
  if "$@" > "$log" 2>&1; then echo "[negatives] $name: expected a refusal, the command succeeded ($log)"; exit 1; fi
  echo "[negatives] $name: refused as expected ($(grep -m1 -E 'rse[.:]|FAILED|refused|missing|differs|mismatch' "$log" | cut -c1-160))"
}
sha_of() { "$PY" -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }
copy_healthy() {  # copy_healthy NAME: fresh copy of the healthy run as $base/NAME/rse_mock; sets RSE_OUT
  local dst="$base/$1"
  rm -rf "$dst"; mkdir -p "$dst"; cp -R "$base/healthy/rse_mock" "$dst/rse_mock"
  export RSE_MOCK=1 RSE_OUT="$dst/rse_mock" RSE_REFERENCE_DIR="$base/healthy/mock_iter0_reference"
  unset RSE_MOCK_GUARD_REJECT RSE_MOCK_DRIFT_SKILL
}
negatives() {
  [ -f "$base/healthy/rse_mock/analysis/report.md" ] || run_one healthy
  export RSE_N_BOOT="${RSE_N_BOOT:-300}"
  local o
  # resume: a complete stage is not redone; replicas and the throughput ledger stay as they were
  export RSE_MOCK=1 RSE_OUT="$base/healthy/rse_mock" RSE_REFERENCE_DIR="$base/healthy/mock_iter0_reference"
  unset RSE_MOCK_GUARD_REJECT RSE_MOCK_DRIFT_SKILL
  o="$RSE_OUT/main/score"
  local r0 t0; r0=$(sha_of "$o/replicas.json"); t0=$(sha_of "$o/throughput.jsonl")
  bash "$here/05_score_eb.sh" > "$base/resume.log" 2>&1 || { echo "[negatives] resume: 05 failed ($base/resume.log)"; exit 1; }
  [ "$r0" = "$(sha_of "$o/replicas.json")" ] && [ "$t0" = "$(sha_of "$o/throughput.jsonl")" ] \
    || { echo "[negatives] resume: replicas.json or throughput.jsonl changed"; exit 1; }
  echo "[negatives] resume: replicas and throughput ledger unchanged"

  copy_healthy missing-cand
  # (a) an allocated main thread without a terminal state: re-collection is blocked
  "$PY" -I -c 'import sys; p=sys.argv[1]; L=[x for x in open(p).read().splitlines() if x.strip()]; open(p,"w").write("\n".join(L[:-1])+"\n")' \
    "$RSE_OUT/runs/rse_main/gen_00/candidates.jsonl"
  RSE_RECOLLECT=1 expect_fail missing-cand-collect "$base/missing-cand.collect.log" bash "$here/05_score_eb.sh"
  grep -q "no terminal state" "$base/missing-cand.collect.log" || { echo "[negatives] missing-cand: wrong refusal"; exit 1; }
  # (b) an allocated candidate removed from the scored set: analysis refused / gate 0 fails
  "$PY" -I -c 'import json,sys; p=sys.argv[1]; c=json.load(open(p)); c["rows"]=[r for r in c["rows"] if r["name"]!=next(x["name"] for x in c["rows"] if x.get("arm")=="attr")]; json.dump(c,open(p,"w"))' "$RSE_OUT/main/score/candidates.json"
  rm -rf "$RSE_OUT/analysis"
  if bash "$here/06_analyze.sh" > "$base/missing-cand.log" 2>&1 && grep -q "触发的分支" "$RSE_OUT/analysis/report.md"; then
    echo "[negatives] missing-cand: analysis reported a branch with an allocated candidate missing"; exit 1; fi
  echo "[negatives] missing-cand: analysis refused or gate 0 failed"

  copy_healthy incomplete
  local rec; rec=$(ls "$RSE_OUT"/main/score/gen/*/records.jsonl | grep -v zero_drift | head -1)
  "$PY" -I -c 'import sys; p=sys.argv[1]; L=open(p).read().splitlines(True); open(p,"w").write("".join(L[:-1]))' "$rec"
  rm -rf "$RSE_OUT/analysis"
  expect_fail incomplete "$base/incomplete.log" bash "$here/06_analyze.sh"
  [ ! -f "$RSE_OUT/analysis/report.md" ] || ! grep -q "触发的分支" "$RSE_OUT/analysis/report.md" \
    || { echo "[negatives] incomplete: a report with a branch was written"; exit 1; }

  copy_healthy calib-change
  (cd "$root" && "$PY" -I -c '
import json, sys
sys.path[:0] = [".", "eval"]
from fw01 import degeneracy as DG
p = sys.argv[1]; c = json.load(open(p))
runs = c["parent_runs"]; k = c["stable"][0]; runs[0][k] = "cap"
n = DG.calibrate_v3(runs); n["mock"] = c.get("mock")
json.dump(n, open(p, "w"))
' "$RSE_OUT/guard/calibration_v3.json")
  expect_fail calib-change "$base/calib-change.log" bash "$here/05_score_eb.sh"

  copy_healthy drift-fail
  rm -rf "$RSE_OUT/hist/score/gen/zero_drift" "$RSE_OUT/hist/score/score_complete.json" "$RSE_OUT/hist/score/stage_gate.json" \
    "$RSE_OUT/hist/cards"
  RSE_MOCK_DRIFT_SKILL=-0.35 bash "$here/02_score_ea.sh" > "$base/drift-fail.02.log" 2>&1 \
    || { echo "[negatives] drift-fail: 02 failed ($base/drift-fail.02.log)"; exit 1; }
  expect_fail drift-fail "$base/drift-fail.03.log" bash "$here/03_cards_notes.sh"
  [ ! -e "$RSE_OUT/hist/cards" ] || { echo "[negatives] drift-fail: cards were written"; exit 1; }

  copy_healthy partial-exp
  rm -f "$RSE_OUT/hist/cards/experience_complete.json"
  expect_fail partial-exp "$base/partial-exp.04.log" bash "$here/04_main_sessions.sh"
  bash "$here/03_cards_notes.sh" > "$base/partial-exp.03.log" 2>&1 || { echo "[negatives] partial-exp: 03 failed"; exit 1; }
  ls -d "$RSE_OUT"/hist/cards.rejected-* > /dev/null 2>&1 || { echo "[negatives] partial-exp: partial dir not set aside"; exit 1; }
  (cd "$root" && "$PY" -I rse/cli.py verify-experience --cards "$RSE_OUT/hist/cards" > /dev/null) \
    || { echo "[negatives] partial-exp: the republished experience does not verify"; exit 1; }
  echo "[negatives] partial-exp: partial dir set aside, fresh experience published and verified"
  echo "[negatives] all negative scenarios behaved as expected"
}
case "$mode" in
  healthy|gate-fail) run_one "$mode" ;;
  negatives) negatives ;;
  both) run_one healthy; run_one gate-fail ;;
  all) run_one healthy; run_one gate-fail; negatives ;;
  *) echo "usage: $0 [healthy|gate-fail|both|negatives|all]"; exit 2 ;;
esac
