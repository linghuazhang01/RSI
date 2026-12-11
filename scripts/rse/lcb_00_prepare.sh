#!/usr/bin/env bash
# iter-2 v3 LiveCodeBench, step A (CPU only, 0 GPU-h): raw files verified, normalisation (re)checked, split
# re-derived, item files exported / verified / re-exported after the recorded one-time rebalance (export-items
# --sync), grader self-check, run lock (model, tokenizer, grader + its image id, sets, tests index, prompt format,
# concurrency for the detected card). RSE_DRY_RUN=1: every check, no run lock. Rerunnable: the raw-file hashing and
# the normalisation check run once (done/<step>.json; RSE_LCB_REVERIFY=1 repeats them); the split check, the item
# sync, the grader self-check and prepare (which verifies an existing run lock) run every time.
#   RSE_LCB_SKIP_RAW_VERIFY=1  skip re-hashing the 4.4 GB raw files (mock runs skip it by default)
# Serving concurrency (requests per replica, fixed by the run lock from here on): printed before the lock is written
# (also in a dry run) and after it. Run this on the GPU node: with RSE_LCB_CONCURRENCY unset prepare derives it from
# nvidia-smi (64 on a >= ~180 GB card, 24 on an 80 GB H800); without a memory reading this script (and prepare
# itself, rse.lcb.config.prepare_concurrency) refuses (set RSE_LCB_CONCURRENCY explicitly, e.g. 24 for 8 x H800, or
# run where nvidia-smi works).
# Grading pool: RSE_LCB_GRADE_PROCS against this node's usable CPUs and RAM (8 GB Docker memory limit per worker) is
# printed; a warning, not a stop, when it looks too large.
source "$(dirname "$0")/lcb_common.sh"
RAW="${RSE_LCB_RAW_DIR:-$("$PY" -I -c 'import sys; sys.path[:0]=[".", "eval"]; from rse.lcb import config as L; print(L.raw_dir())')}"
if [ "${RSE_MOCK:-0}" != 1 ] && [ "${RSE_LCB_SKIP_RAW_VERIFY:-0}" != 1 ] || [ "${RSE_LCB_VERIFY_RAW:-0}" = 1 ]; then
  step_once lcb_fetch_verify env LCB_RAW_DIR="$RAW" RSI_PYTHON_CPU="$PY" bash data/scripts/fetch_lcb.sh --verify
fi
if [ -f data/processed/lcb_v6.jsonl ]; then
  step_once lcb_normalise_check "$PY" -I data/scripts/normalize_lcb.py --check --raw-dir "$RAW"
else
  step lcb_normalise "$PY" -I data/scripts/normalize_lcb.py --raw-dir "$RAW"
fi
step lcb_split_check "${LCB_CLI[@]}" split --check
# verify; export when missing or interrupted; re-export when stale only because of the recorded rebalance
step lcb_items "${LCB_CLI[@]}" export-items --sync
mkdir -p "$OUT/analysis"
if [ "${RSE_MOCK:-0}" = 1 ]; then
  # laptop: the real grader on 4 problems with the local sandbox when lcb_runner is present, else the fake grader
  if [ -d eval/third_party/LiveCodeBench/lcb_runner ]; then SC=(--backend local --n 4); else SC=(--backend fake --n 4); fi
else
  SC=(--n 20 ${RSE_LCB_SANDBOX:+--backend "$RSE_LCB_SANDBOX"})
fi
step lcb_grader_selfcheck "${LCB_CLI[@]}" grader-selfcheck "${SC[@]}" --out "$OUT/analysis/grader_selfcheck.json"
if [ "${RSE_MOCK:-0}" != 1 ]; then
  # the concurrency prepare will lock (same functions as rse.lcb.health.prepare; nothing written)
  CONC="$("$PY" -I -c '
import os, sys; sys.path[:0] = [".", "eval"]
from rse.lcb import config as L
g = [int(x) for x in os.environ["RSE_GPUS"].split(",") if x.strip().isdigit()]
t, e = L.gpu_total_gib(g), L.concurrency_env()
c = e or (L.default_concurrency_for(t) if t is not None else None)
p = L.serving_plan(t, c) if c else {}
src = "RSE_LCB_CONCURRENCY" if e else "serving_plan default for the detected card"
fit = "; not checked (no GPU memory reading)"
if p.get("checked"):
    fit = "; a-priori KV pool ~%s tokens, p99 demand ~%s, safe <= %s" % (
        p.get("kv_capacity_tokens"), p.get("demand_p99_tokens"), p.get("safe_concurrency"))
print("NONE" if c is None else "%s requests / replica (%s; smallest card %s GiB%s)" % (c, src, t, fit))
')" || { echo "[lcb] could not compute the serving concurrency" >&2; exit 3; }
  if [ "$CONC" = NONE ] && [ ! -f "$OUT/run_lock.json" ]; then
    echo "[lcb] STOP: nvidia-smi gives no memory reading for RSE_GPUS=$GPUS and RSE_LCB_CONCURRENCY is unset: prepare" \
         "would lock the large-card default of 64 requests per replica, too many for an 80 GB card. Run this on the" \
         "GPU node, or set RSE_LCB_CONCURRENCY explicitly (24 for 8 x H800) and keep it for the whole run." >&2
    exit 3
  elif [ "$CONC" = NONE ]; then
    # an existing lock: prepare re-derives the value and would refuse the lock with a misleading "another run" message
    LOCKED="$("$PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["core"].get("lcb_concurrency"))' \
      "$OUT/run_lock.json" 2> /dev/null || echo '?')"
    echo "[lcb] STOP: nvidia-smi gives no memory reading for RSE_GPUS=$GPUS and RSE_LCB_CONCURRENCY is unset, so" \
         "prepare cannot re-derive the locked concurrency ($LOCKED). Run this on the GPU node, or set" \
         "RSE_LCB_CONCURRENCY=$LOCKED (exactly the locked value)." >&2
    exit 3
  fi
  [ "$CONC" = NONE ] || echo "[lcb] serving concurrency prepare will use: $CONC"
  "$PY" -I -c '
import os, sys; sys.path[:0] = [".", "eval"]
from rse.lcb import config as L
n = L.grade_procs()
try:
    cpus = len(os.sched_getaffinity(0))
except (AttributeError, OSError):
    cpus = os.cpu_count() or 0
mem = None
try:
    mem = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 2 ** 20
except (OSError, StopIteration, ValueError):
    pass
src = "pinned" if os.environ.get(L.PROCS_ENV) else "derived, NOT pinned"
print(f"[lcb] grading pool: {n} workers ({src}); usable CPUs {cpus}; RAM " + (f"{mem:.0f} GiB" if mem else "unknown")
      + f"; Docker memory limit {n} x 8 GB")
if cpus and n > cpus:
    print(f"[lcb] WARNING: {n} grading workers > {cpus} usable CPUs: time-limit verdicts become CPU-contended", file=sys.stderr)
if mem and n * 8 > 0.5 * mem:
    print(f"[lcb] WARNING: {n} x 8 GB worker memory limits exceed half of the {mem:.0f} GiB RAM", file=sys.stderr)
' || true
fi
if [ "${RSE_DRY_RUN:-0}" = 1 ]; then echo "[lcb] dry run: every step-A check passed; no run lock written"; exit 0; fi
step prepare "${LCB_CLI[@]}" prepare --run-dir "$OUT" ${MFLAG[@]+"${MFLAG[@]}"}
"$PY" -I -c '
import json, sys
lk = json.load(open(sys.argv[1])); c = lk["core"]; p = lk.get("lcb_serving_plan") or {}
print("[lcb] run lock: lcb_concurrency = %s requests / replica (fixed for this run dir; card %s GiB, a-priori KV pool"
      " ~%s tokens, safe <= %s); grading pool = %s workers" % (c.get("lcb_concurrency"), p.get("total_gib"),
      p.get("kv_capacity_tokens"), p.get("safe_concurrency"), (c.get("lcb_grader") or {}).get("procs", "?")))
' "$OUT/run_lock.json" || true
