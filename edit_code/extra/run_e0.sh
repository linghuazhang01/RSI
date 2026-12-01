#!/usr/bin/env bash
# E0: analysis of the finished run, CPU only (minutes). -> $R/extra/analysis/report.md (+ report.json)
#   edit_code/extra/run_e0.sh
# Optional, the AIME table with CIs from per-problem outputs (dirs with aime24.jsonl / aime25.jsonl, rows with
# "id" and "sample_scores"; the first one is the reference):
#   AIME_REFS="selfquant=<dir> gptq=<dir> bf16=<dir> rtn=<dir> awq=<dir>" edit_code/extra/run_e0.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
mkdir -p "$X/logs"
say "analysis of $R"
"$PY" -I edit_code/extra/analyze_run.py --run-dir "$R" 2>&1 | tee "$X/logs/e0_analyze.log"
if [ -n "${AIME_REFS:-}" ]; then
  say "AIME CIs: $AIME_REFS"
  # shellcheck disable=SC2086
  "$PY" -I edit_code/extra/aime_compare.py --ref $AIME_REFS 2>&1 | tee "$X/analysis/aime_ci.txt"
fi
say "done: $X/analysis/report.md${AIME_REFS:+ and $X/analysis/aime_ci.txt}"
