#!/usr/bin/env bash
# Stage 1 -- history pool sessions (iter-1 plan §4.2): 8 no-experience editor sessions of M_0 on S (64k S answers adopted
# from the smoke launch), each submitting a construction note (<= 1,000 tokens). Part of the "editor sessions ~8" row.
# The launch is bound to the run lock and the guard calibration (rse.binding.*; checked again by gate 0); it reads S
# only through the verified S view.
source "$(dirname "$0")/common.sh"
require_smoke
require_calibration
bindings --guard-calib "$CALIB"
gpu_point "the history sessions"
timed history_sessions sessions rse_hist history 8 "${BIND_SETS[@]}" --set "rse.adopt_baseline_from=$RUNS/rse_smoke_hist" \
  2>&1 | tee "$OUT/logs/history_sessions.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[rse] history sessions failed" >&2; exit 1; }
