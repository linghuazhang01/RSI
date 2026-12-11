#!/usr/bin/env bash
# (2026-12-09) The W3 judgment of plan/prereg/paper_a_fix1.md, on the W3-1 run's directory: picks = W3's own Q_0, the
# W3 runs' generation-5 incumbents (w3n1, w3n2 registered; w3n3 exploratory when it exists), W3-1's blind baselines
# with B4(c) (run_blind.sh on W3-1 first) and its B6 row(s); each scored REPEATS times (default 3) on the report sets in
# fresh evaluations (final_compare.py score --tag w3), then final_compare.py w3-summary:
#   edit_code/extra/run_w3_final.sh            # R = the main run (default); VER as for run_w3.sh (W3 runs' suffix)
#   -> <W3-1>/extra/configs/final_w3/, <W3-1>/extra/final_w3_<set>_r<i>/, <W3-1>/extra/final_summary_w3.{md,json}
# A missing W3-2 (or missing repeats / traces) leaves the joint criterion 'pending'; nothing is printed but the summary.
# (2026-12-12, review) freeze before W3 unblinding: <W3-1>/extra/freeze_w3.json (freeze_manifest.py freeze --w3, e.g.
# W3_VER=fix1 STEPS=w3freeze run_fix1_round.sh) must match these inputs -- the W3 picks and their config hashes, the
# W3 knapsack grid, the code digest, REPEATS, W3_VER (= VER, or registered when VER is unset), the accuracy counts --
# or nothing is picked or scored.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_idle_gpus
REPEATS="${REPEATS:-3}"
"$PY" -I edit_code/extra/prereg.py check || die "pre-registration missing or changed"
W1="$(w3_run 1)"
run_done "$W1" 5 || die "W3-1 has not finished generation 5 ($W1; genNN/done + incumbent): run_w3.sh 1 first"
need_report_sets "$W1"
[ -f "$W1/extra/configs/blind/b4c_best.json" ] || die "no W3 B4(c): R=$W1 edit_code/extra/run_blind.sh first"
WR=()
for k in 1 2 3; do d="$(w3_run $k)"; run_done "$d" 5 && WR+=("w3n$k=$d") || say "w3n$k: generation 5 not finished ($d)"; done
mkdir -p "$W1/extra/logs"
"$PY" -I edit_code/extra/freeze_manifest.py verify --w3 --run-dir "$W1" --w3-runs ${WR[@]+"${WR[@]}"} \
  --w3-ver "${VER:-registered}" --acc-dir "$X" --repeats "$REPEATS" || \
  die "no matching W3 freeze manifest (see above): create it BEFORE any W3 report-set scoring (W3_VER=${VER:-registered} STEPS=w3freeze edit_code/extra/run_fix1_round.sh, or freeze_manifest.py freeze --w3 with the same arguments)"
"$PY" -I edit_code/extra/final_compare.py w3-picks --run-dir "$W1" --w3-runs "${WR[@]}"
say "scoring: $REPEATS repeats (W3 run directory $W1)"
"$PY" -I edit_code/extra/final_compare.py score --run-dir "$W1" --gpus "$GPUS" --repeats "$REPEATS" --tag w3 2>&1 | \
  tee -a "$W1/extra/logs/final_score_w3.log"
"$PY" -I edit_code/extra/final_compare.py w3-summary --run-dir "$W1" | tee "$W1/extra/final_summary_w3.md"
say "done: $W1/extra/final_summary_w3.md"
