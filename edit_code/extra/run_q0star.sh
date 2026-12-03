#!/usr/bin/env bash
# Step 2b (2026-12-03): Q_0* -- uniform W4 g128 GPTQ with other GPTQ dampings (the run used cache.gptq_damp 0.01), on
# the selection set. Each damping gets its own layer cache ($R/extra/prep_damp<d>/, every module re-quantized).
#   edit_code/extra/run_q0star.sh            # DAMPS="0.001 0.05 0.1" by default
# If one is more than 0.5% below Q_0, re-quantize the finalists with it (pre-registered):
#   $PY -I edit_code/extra/score_configs.py --run-dir $R --gpus $GPUS --gptq-damp <d> --name final_damp<d> \
#       --kl-dir $R/report_sets/heldout_math --configs $R/extra/configs/final
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_idle_gpus
mkdir -p "$X/logs"
[ -f "$X/configs/packed/uniform_gptq_w4g128.json" ] || "$PY" -I edit_code/extra/make_configs.py --run-dir "$R"
for d in ${DAMPS:-0.001 0.05 0.1}; do
  say "Q_0 with GPTQ damping $d"
  "$PY" -I edit_code/extra/score_configs.py --run-dir "$R" --gpus "$GPUS" --gptq-damp "$d" --name "q0star_damp$d" \
    --configs "$X/configs/packed/uniform_gptq_w4g128.json" 2>&1 | tee -a "$X/logs/q0star.log"
done
"$PY" -I -c "import json,glob
q0=json.load(open('$R/baseline/q0/record.json'))['kl']
print(f'Q_0 (damp 0.01, the run): {q0}')
for f in sorted(glob.glob('$X/q0star_damp*/scores.json')):
    k=json.load(open(f))['rows'][0]['kl']; print(f'{f.split(\"/\")[-2]}: {k} ({100*(k-q0)/q0:+.2f}% vs Q_0)')" | tee "$X/q0star.md"
