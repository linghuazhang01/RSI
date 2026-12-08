#!/usr/bin/env bash
# Stage 6 -- analysis and the decision report (iter-1 plan §2, §5, §6): gate 0 (validity, incl. the whole chain of the
# main launch and that E_a and E_b belong to the same run and calibration) first; D1 / D2 and the pre-registered
# branches only when it passes. CPU only.
source "$(dirname "$0")/common.sh"
ref_check E_a "${RSE_REF_VERSION_E_a:-}"
ref_check E_b "${RSE_REF_VERSION_E_b:-}"
"${CLI[@]}" analyze --eb "$EB" --ea "$EA" --hist "$EA" --notes "$EA_CARDS" \
  --out "$OUT/analysis" --n-boot "$N_BOOT" | tee "$OUT/logs/analyze.log"
echo "[rse] report: $OUT/analysis/report.md"
