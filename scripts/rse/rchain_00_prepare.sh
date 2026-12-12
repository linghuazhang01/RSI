#!/usr/bin/env bash
# rchain step 00 (CPU only, 0 GPU-h), one domain (RSE_RCHAIN_DOMAIN=math|code): problem sets verified, the gate folds
# re-derived (math: rse/data/sets_rchain_math.json) or verified (code: rse/data/sets_rchain_code.json from
# scripts/rse/rchain_taco_folds.sh), the fold items exported once (math, real: streams data/processed/simple_math_pool.jsonl
# with the id regex) and verified, the item files checked (hash only), the roles written (roles/screen.json, roles.json),
# the session data view built (R/view), then the chain lock (domain, model M_0, tokenizer, roles, folds, history mode,
# config digest, cap 32,768, concurrency) and chain.json. RSE_DRY_RUN=1: every check and the estimates, nothing written.
# Rerunnable: an existing chain lock is verified (another configuration is refused).
# Math never needs TACO or LiveCodeBench files.
source "$(dirname "$0")/rchain_common.sh"
if [ "$RSE_RCHAIN_DOMAIN" = code ] && [ "${RSE_MOCK:-0}" != 1 ]; then
  [ -f rse/data/sets_taco.json ] || { echo "[rchain] rse/data/sets_taco.json missing: run scripts/rse/taco_00_prepare.sh" \
    "first (the code screen T_S)" >&2; exit 4; }
  [ -f rse/data/sets_rchain_code.json ] || { echo "[rchain] rse/data/sets_rchain_code.json missing: run" \
    "scripts/rse/rchain_taco_folds.sh first (the code gate folds)" >&2; exit 4; }
fi
if [ "$RSE_RCHAIN_DOMAIN" = math ] && [ "${RSE_MOCK:-0}" != 1 ]; then
  if [ -f "$RSE_ITEMS_DIR/rchain_math_manifest.json" ]; then
    step fold_items_verify "${RC[@]}" export-fold-items --domain math --verify
  else
    step fold_items_export "${RC[@]}" export-fold-items --domain math
  fi
fi
"${RC[@]}" estimate --domain "$RSE_RCHAIN_DOMAIN" --what gen
"${RC[@]}" estimate --domain "$RSE_RCHAIN_DOMAIN" --what chain
if [ "${RSE_DRY_RUN:-0}" = 1 ]; then
  step prepare_dry "${RC[@]}" prepare "${RARGS[@]}" --dry-run
  echo "[rchain] dry run: every step-00 check passed; no chain lock written"; exit 0
fi
step prepare "${RC[@]}" prepare "${RARGS[@]}"
"$PY" -I -c '
import json, sys
lk = json.load(open(sys.argv[1])); c = lk["core"]
print("[rchain] chain lock: domain %s, model %s, cap %s, concurrency %s, screen %s items, %s folds, final %s items, "
      "history %s, max_gens %s" % (c["domain"], c["model"], c["cap"], c["concurrency"], c["roles"]["screen"]["n"],
      c["roles"]["n_folds"], c["roles"]["final"]["n"], c["history_mode"], c["max_gens"]))
' "$OUT/run_lock.json" || true
