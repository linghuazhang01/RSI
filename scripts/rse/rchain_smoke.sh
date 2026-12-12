#!/usr/bin/env bash
# rchain H800 smoke (review round 2, item 10): BEFORE rchain_00_prepare.sh. Its own chain dir <chain>_smoke (own lock,
# screen items only): session replicas at the planned memory with one acts + svd tool call under load, one editor-style
# probe through the probe service, a joint scoring stage with 24 LoRAs + zeros per replica on 20 screen items.
# Reports peak memory per GPU, KV-cache usage and tokens/s, and copies smoke.json (the measured throughput read by
# `cli.py estimate`) into the main chain dir. Mock: RSE_MOCK=1 RSE_RCHAIN_MOCK_SESSIONS=synthetic.
source "$(dirname "$0")/rchain_common.sh"
SMOKE_OUT="${RSE_RCHAIN_SMOKE_OUT:-${OUT}_smoke}"
mkdir -p "$SMOKE_OUT"
"${RC[@]}" estimate --domain "$RSE_RCHAIN_DOMAIN" --what smoke
gpu_point "the smoke"
SARGS=(--domain "$RSE_RCHAIN_DOMAIN" --chain-dir "$SMOKE_OUT" ${MFLAG[@]+"${MFLAG[@]}"})
[ -f "$SMOKE_OUT/run_lock.json" ] || step smoke_prepare "${RC[@]}" prepare "${SARGS[@]}"
gpu_preflight "the smoke"
if ! timed smoke "${RC[@]}" smoke "${SARGS[@]}" --gpus "$GPUS" --for-chain "$OUT" 2>&1 | tee "$OUT/logs/smoke.log"; then
  echo "[rchain] smoke FAILED: $SMOKE_OUT/smoke.json, $OUT/logs/smoke.log" >&2; exit 1
fi
"${RC[@]}" estimate --domain "$RSE_RCHAIN_DOMAIN" --what gen --chain-dir "$OUT"
echo "[rchain] smoke passed: $SMOKE_OUT/smoke.json (measured throughput copied to $OUT/smoke.json)"
