#!/usr/bin/env bash
# b32 step 0 (CPU only, 0 GPU-h), one domain (RSE_B32_DOMAIN=code|math): item files checked (hash only; code: the T_S
# manifest and item file of scripts/rse/taco_00_prepare.sh are verified, the LCB item files are verified / exported, as
# lcb_00 does), code: the LCB grader self-check, the a-priori serving
# concurrency printed (rse.b32.config: code 36 / math 40 requests per replica at 32k, 16 at 64k on 8 x H800), then the
# run lock (domain, generation 1, model, tokenizer, sets and exclusions, grader, cap 32,768, concurrency). RSE_DRY_RUN=1:
# every check, no run lock. Rerunnable: prepare verifies an existing run lock (another domain / config is refused).
# Run on the GPU node: a real prepare checks the card (79.6 GiB H800) unless RSE_B32_CONCURRENCY is set explicitly.
# Code: scripts/rse/taco_00_prepare.sh must have run first (rse/data/sets_taco.json + the T_S item file; exit 4
# otherwise). A real prepare re-derives the T_S selection (rse.taco.sets.verify(rederive=True), CPU) and refuses a T_S
# manifest whose leak check used another LCB file than rse/data/sets_lcb.json's. The run lock then records the T_S
# manifest / tests index / normalised file / leak-check LCB file / config digest / item file hashes; L_S is not used
# by generation 1 and L_T stays sealed (only its hash is locked).
source "$(dirname "$0")/b32_common.sh"
if [ "$RSE_B32_DOMAIN" = code ] && [ "${RSE_MOCK:-0}" != 1 ]; then
  # T_S (TACO-Verified, the code construction role) is prepared by scripts/rse/taco_00_prepare.sh BEFORE this script:
  # rse/data/sets_taco.json and the T_S item file must exist; here they are only verified (hash only)
  # the manifest path and the items dir both come from rse.taco.config (MANIFEST, items_dir()), not hardcoded here
  _taco_paths="$("$PY" -I -c 'import sys; sys.path[:0] = [".", "eval"]
from rse.taco import config as T; print(T.MANIFEST); print(T.items_dir())')" \
    || { echo "[b32] cannot resolve the T_S manifest / items dir (rse.taco.config)" >&2; exit 4; }
  _taco_manifest="$(sed -n 1p <<< "$_taco_paths")"; _taco_items="$(sed -n 2p <<< "$_taco_paths")"
  [ -f "$_taco_manifest" ] || { echo "[b32] $_taco_manifest missing: run scripts/rse/taco_00_prepare.sh" \
    "first (the code construction set T_S)" >&2; exit 4; }
  [ -f "$_taco_items/manifest.json" ] && [ -f "$_taco_items/T_S.jsonl" ] || { echo "[b32] the T_S item file is" \
    "missing ($_taco_items/{manifest.json,T_S.jsonl}): run scripts/rse/taco_00_prepare.sh first (it ends with" \
    "rse/taco/cli.py export-items --sync)" >&2; exit 4; }
  step b32_taco_items "$PY" -I rse/taco/cli.py export-items --verify
  step b32_lcb_items "${LCB_CLI[@]}" export-items --sync
fi
step check_items "${B32[@]}" check-items "${BARGS[@]}"
mkdir -p "$OUT/analysis"
if [ "$RSE_B32_DOMAIN" = code ]; then
  if [ "${RSE_MOCK:-0}" = 1 ]; then
    # rse/lcb/cli.py grader-selfcheck refuses the fake backend, and the local one executes LiveCodeBench's runner:
    # the laptop path skips it (mock generation grades nothing); the real run checks 20 problems
    echo "[b32] mock: LCB grader self-check skipped (mock generation grades nothing)"
  else
    step lcb_grader_selfcheck "${LCB_CLI[@]}" grader-selfcheck --n 20 ${RSE_LCB_SANDBOX:+--backend "$RSE_LCB_SANDBOX"} \
      --out "$OUT/analysis/grader_selfcheck.json"
  fi
fi
"${B32[@]}" plan "${BARGS[@]}" || { echo "[b32] could not compute the serving plan" >&2; exit 3; }
if [ "${RSE_DRY_RUN:-0}" = 1 ]; then echo "[b32] dry run: every step-0 check passed; no run lock written"; exit 0; fi
step prepare "${B32[@]}" prepare "${BARGS[@]}"
"$PY" -I -c '
import json, sys
lk = json.load(open(sys.argv[1])); c = lk["core"]; p = lk.get("b32_serving_plan") or {}
print("[b32] run lock: domain %s, generation %s, cap %s, concurrency %s requests / replica (%s; card %s GiB); S %s / E %s"
      " items" % (c.get("domain"), c.get("generation"), c.get("cap"), c.get("concurrency"), c.get("concurrency_source"),
                  p.get("total_gib"), c["sets"]["S"]["n"], c["sets"]["E"]["n"]))
' "$OUT/run_lock.json" || true
