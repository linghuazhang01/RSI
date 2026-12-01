#!/usr/bin/env bash
# E2: the two search baselines at the run's evaluation count (all GPUs; about 6 batches each).
#   edit_code/extra/run_e2.sh            # both: evo, then tool_random
#   edit_code/extra/run_e2.sh evo        # only one of them
# Same loop as the run: per generation 8 candidates scored by KL on the run's KL set, the lowest accepted when it is
# below the incumbent; 1 start + 5 x 8 = 41 KL evaluations (the run: Q_0 + 40 programs). Start: solver_default.
#   evo          EvoPress-style level switches over the editor's own (bits, group size) choices, GPTQ
#   tool_random  the editor's solve_allocation with random arguments (the tools without the model)
# The matched-budget result is best_gen05.json. Rerunning resumes from evals.jsonl (proposals are seeded).
# -> $R/extra/e2_evo_s0/, $R/extra/e2_toolrand_s0/ (search.json, best_genXX.json, best.json), $R/extra/e2_summary.md
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
need_idle_gpus
mkdir -p "$X/logs"
WHICH="${1:-all}"
case "$WHICH" in all|evo|tool_random) ;; *) die "argument must be evo, tool_random or empty (both)";; esac
GENS="${GENS:-5}"
if [ "$WHICH" = all ] || [ "$WHICH" = evo ]; then
  say "evo (EvoPress-style), $GENS generations x 8"
  "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer evo --start solver_default \
    --gens "$GENS" --name e2_evo_s0 2>&1 | tee -a "$X/logs/e2_evo.log"
fi
if [ "$WHICH" = all ] || [ "$WHICH" = tool_random ]; then
  say "tool_random, $GENS generations x 8"
  "$PY" -I edit_code/extra/search_baseline.py --run-dir "$R" --gpus "$GPUS" --proposer tool_random \
    --start solver_default --gens "$GENS" --name e2_toolrand_s0 2>&1 | tee -a "$X/logs/e2_toolrand.log"
fi
"$PY" -I - "$R" <<'PYEOF' | tee "$X/e2_summary.md"
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
rd = lambda p: json.loads(Path(p).read_text())
q0 = rd(run / "baseline/q0/record.json")["kl"]
traj = []                 # SelfQuant: incumbent KL after each generation
for d in sorted(run.glob("gen_*")):
    p = d / "incumbent.json"
    if p.exists() and rd(p).get("kl") is not None:
        traj.append(rd(p)["kl"])
fin = traj[-1] if traj else None
f = lambda x: "n/a" if x is None else f"{x:.6f}"
rel = lambda x, ref: "n/a" if x is None or not ref else f"{100 * (x - ref) / ref:+.2f}%"
print("# E2 summary\n")
print(f"Q_0 {f(q0)}; SelfQuant incumbent after each generation: {', '.join(f(x) for x in traj)}\n")
print("| generation | KL evals | SelfQuant | evo | tool_random |\n|---|---|---|---|---|")
runs = {}
for name in ("e2_evo_s0", "e2_toolrand_s0"):
    p = run / "extra" / name / "search.json"
    runs[name] = {t["gen"]: t for t in rd(p)["trajectory"]} if p.exists() else {}
gmax = max([len(traj)] + [max(r) for r in runs.values() if r])
for g in range(0, gmax + 1):
    sq = "Q_0 " + f(q0) if g == 0 else (f(traj[g - 1]) if g - 1 < len(traj) else "")
    cells = [f(runs[n][g]["incumbent_kl"]) if g in runs[n] else "" for n in ("e2_evo_s0", "e2_toolrand_s0")]
    print(f"| {g} | {1 + 8 * g} | {sq} | {cells[0]} | {cells[1]} |")
print()
for name in ("e2_evo_s0", "e2_toolrand_s0"):
    p = run / "extra" / name / "best_gen05.json"
    if p.exists():
        k = rd(p)["kl"]
        print(f"- {name} after 41 evaluations: {f(k)} (vs Q_0 {rel(k, q0)}, vs SelfQuant final {rel(k, fin)}): "
              + ("SelfQuant lower" if fin is not None and fin < k else "baseline lower or equal"))
PYEOF
say "done: $X/e2_summary.md"
