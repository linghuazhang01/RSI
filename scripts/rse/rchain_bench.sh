#!/usr/bin/env bash
# rchain AIME 2024 + AIME 2025 benchmark (math chain; REPORTING ONLY; once, after rchain_final.sh): M_0, M_final, R_sel,
# R_final (and the recipe baseline when the final scored it; and with RSE_RCHAIN_BENCH_GENS=on every intermediate M_g)
# answer the 30 + 30 problems with 16 samples each at the chain's 32,768-token cap and decoding, all models in ONE
# concurrent scoring stage; readouts avg@16 / pass@16 / truncation / mean tokens per benchmark and pooled, with paired
# by-problem bootstrap intervals vs M_0 and vs R_sel (rse/rchain/bench.py). The strict claim stays on G_final.
# Items: data/splits/aime2X_eval/pool.json + data/processed/aime2X_eval.jsonl (the repository's data pipeline builds
# them; the step refuses with the build command when they are absent). Resumable: rerun the same command.
# Exit codes: 0 done; 1 refusal (no final yet, items absent, an AIME id / text in a chain role); 2 the stage is
# incomplete (rerun resumes); 9 no visible GPU (real run). RSE_DRY_RUN=1: the estimate, then stop before the GPU step.
source "$(dirname "$0")/rchain_common.sh"
require_chain
if [ "$RSE_RCHAIN_DOMAIN" != math ]; then echo "[rchain] the AIME bench is the math chain's readout" >&2; exit 1; fi
"${RC[@]}" estimate --domain math --what bench
if [ ! -f "$OUT/final/final.json" ]; then
  echo "[rchain] $OUT/final/final.json missing: run scripts/rse/rchain_final.sh first" >&2; exit 1
fi
gpu_point "the AIME bench"
gpu_preflight "the AIME bench"
rc=0
timed bench "${RC[@]}" bench "${GARGS[@]}" > "$OUT/logs/bench.log" 2>&1 || rc=$?
tail -5 "$OUT/logs/bench.log"
if [ "$rc" != 0 ]; then echo "[rchain] the AIME bench stopped with exit $rc: $OUT/logs/bench.log" >&2; exit "$rc"; fi
echo "[rchain] bench record: $OUT/bench/bench.json, report: $OUT/bench/report.md"
