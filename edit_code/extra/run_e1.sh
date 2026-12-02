#!/usr/bin/env bash
# E1: the one-shot baselines and the reference rows, KL only (all GPUs; about one batch + one batch).
#   edit_code/extra/run_e1.sh
# Scored on the run's own KL set, budget, layer cache and packed format, exactly like the run's candidates:
#   packed:  uniform_gptq_w4g128 (Q_0 again: reproducibility), run_final (the final incumbent again: reproducibility),
#            uniform_rtn_w4g128, solver_default (sensitivity knapsack), solver_hessian (Hessian knapsack, HAWQ-like),
#            prompt_example (prompt-hygiene check, not a baseline)
#   dequant: uniform AWQ-lite / GPTQ / RTN W4 g128 as fake-quant BF16 checkpoints (AWQ-lite has no packed form)
# Rerunning resumes: configs already scored are read from evals.jsonl.
# -> $R/extra/e1_main/scores.json, $R/extra/e1_dequant/scores.json, $R/extra/e1_summary.md
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_idle_gpus
mkdir -p "$X/logs"
say "configs (CPU)"
"$PY" -I edit_code/extra/make_configs.py --run-dir "$R" 2>&1 | tee "$X/logs/e1_make_configs.log"
C="$X/configs"
for f in packed/uniform_gptq_w4g128 packed/uniform_rtn_w4g128 packed/solver_default packed/solver_hessian \
         packed/prompt_example final/run_final dequant/uniform_awq_w4g128; do
  [ -f "$C/$f.json" ] || die "config $C/$f.json was not written (see $X/logs/e1_make_configs.log)"
done
say "packed configs on GPUs $GPUS"
"$PY" -I edit_code/extra/score_configs.py --run-dir "$R" --gpus "$GPUS" --name e1_main --configs \
  "$C/packed/uniform_gptq_w4g128.json" "$C/final/run_final.json" "$C/packed/uniform_rtn_w4g128.json" \
  "$C/packed/solver_default.json" "$C/packed/solver_hessian.json" "$C/packed/prompt_example.json" \
  2>&1 | tee "$X/logs/e1_main.log"
say "dequant configs (AWQ-lite like for like)"
"$PY" -I edit_code/extra/score_configs.py --run-dir "$R" --gpus "$GPUS" --name e1_dequant --format dequant \
  --no-budget-check --configs "$C/dequant" 2>&1 | tee "$X/logs/e1_dequant.log"
"$PY" -I - "$R" <<'PYEOF' | tee "$X/e1_summary.md"
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
rd = lambda p: json.loads(Path(p).read_text())
q0 = rd(run / "baseline/q0/record.json")["kl"]
fin = None
for d in sorted(run.glob("gen_*")):
    p = d / "incumbent.json"
    if p.exists() and rd(p).get("kl") is not None:
        fin = rd(p)["kl"]
main = {r["cid"]: r for r in rd(run / "extra/e1_main/scores.json")["rows"]}
deq = {r["cid"]: r for r in rd(run / "extra/e1_dequant/scores.json")["rows"]}
f = lambda x: "n/a" if x is None else f"{x:.6f}"
rel = lambda x, ref: "n/a" if x is None or not ref else f"{100 * (x - ref) / ref:+.2f}%"
print("# E1 summary\n")
print(f"Run: Q_0 KL {f(q0)}, final incumbent KL {f(fin)}\n")
print("## Reproducibility (re-scored vs recorded)\n")
print("Q_0 should match exactly. The final incumbent may come out somewhat higher: it is the lowest of many near-tied, "
      "noisily measured candidates (winner's curse). run_rescore.sh checks the cause and re-scores every method's "
      "final pick.\n")
for cid, ref in (("uniform_gptq_w4g128", q0), ("run_final", fin)):
    k = main.get(cid, {}).get("kl")
    flag = "" if k is not None and ref and abs(k - ref) / ref <= 1e-3 else "   <-- DIFFERS by more than 0.1%"
    if cid == "uniform_gptq_w4g128" and flag:
        flag += " (Q_0: check the setup before anything else)"
    print(f"- {cid}: {f(k)} vs {f(ref)} ({rel(k, ref)}){flag}")
print("\n## Packed (same format as the run)\n")
print("| config | KL | vs Q_0 | vs SelfQuant final | GiB | avg bits |\n|---|---|---|---|---|---|")
for cid, r in sorted(main.items(), key=lambda kv: (kv[1]["kl"] is None, kv[1]["kl"] or 0)):
    print(f"| {cid} | {f(r['kl'])} | {rel(r['kl'], q0)} | {rel(r['kl'], fin)} | {r['bytes_gib']:.3f} | "
          f"{r['linear_avg_bits']:.3f} |")
print("\n## Fake-quant BF16 (AWQ-lite like for like; not comparable to the packed numbers)\n")
print("| config | KL | GiB |\n|---|---|---|")
for cid, r in sorted(deq.items(), key=lambda kv: (kv[1]["kl"] is None, kv[1]["kl"] or 0)):
    print(f"| {cid} | {f(r['kl'])} | {r['bytes_gib']:.3f} |")
sd = main.get("solver_default", {}).get("kl")
if sd is not None and fin:
    print(f"\n**solver_default {f(sd)} vs SelfQuant final {f(fin)}: "
          + ("SelfQuant lower" if fin < sd else "solver_default lower or equal (stop and discuss)") + f" (SelfQuant vs solver_default: {rel(fin, sd)})**")
PYEOF
say "done: $X/e1_summary.md"
