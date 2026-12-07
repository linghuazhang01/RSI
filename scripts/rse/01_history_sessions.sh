#!/usr/bin/env bash
# Stage 1 -- history pool sessions (plan §2.2): 8 no-experience editor sessions of M_0 on S, each submitting a
# construction note; M_0's S answers adopted from the smoke launch (S is answered once). ~1-2 GPU-h (editor share).
source "$(dirname "$0")/common.sh"
require_smoke
timed history_sessions sessions rse_hist history 8 --set "rse.adopt_baseline_from=$RUNS/rse_smoke_hist" 2>&1 | tee "$OUT/logs/history_sessions.log"
