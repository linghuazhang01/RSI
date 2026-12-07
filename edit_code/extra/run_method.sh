#!/usr/bin/env bash
# Step 3 (2026-12-03): method run N<k> (k = 1, 2, 3): neutral prompt, 5 generations x 8 sessions, report sets scored
# every generation. Clones generation 0 of the main run $R (KL set, calibration, layer cache, budget, Q_0, report sets).
#   edit_code/extra/run_method.sh 1      # then 2, then 3 (one at a time: they share the GPUs and the layer cache)
# Refuses to start if plan/prereg/paper_a.json is missing or the prompt changed since it was frozen.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
K="${1:?usage: run_method.sh <1|2|3>}"
case "$K" in 1|2|3) ;; *) die "k must be 1, 2 or 3";; esac
need_run
need_report_sets
need_idle_gpus
"$PY" -I edit_code/extra/prereg.py check || die "pre-registration missing or changed (edit_code/extra/prereg.py)"
DST="$(method_run "$K")"
[ -f "$DST/state.json" ] || "$PY" -I edit_code/extra/clone_gen0.py --src "$R" --dst "$DST"
launch_and_wait "${N_TAG[$((K - 1))]}${VER_SUF}" 5 "$MAIN_CFG" "${N_CFG[$((K - 1))]}" "$REPORT_CFG" \
  ${VER_CFG[@]+"${VER_CFG[@]}"}
# (2026-12-07) blind rule: the report-set KL is not printed any more (it stays in the file)
say "report-set KL written to $DST/report_kl/summary.json (not printed: read it only in run_final)"
