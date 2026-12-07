#!/usr/bin/env bash
# Stage 6 -- analysis and the decision report (plan §1.5, §3, §4); CPU only.
source "$(dirname "$0")/common.sh"
"${CLI[@]}" analyze --eb "$OUT/main/score" --ea "$OUT/hist/score" --hist "$OUT/hist/score" --notes "$OUT/hist/cards" \
  --out "$OUT/analysis" --n-boot "$N_BOOT" | tee "$OUT/logs/analyze.log"
echo "[rse] report: $OUT/analysis/report.md"
