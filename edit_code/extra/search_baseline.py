"""Non-LLM proposers in the same loop and at the same evaluation budget as the run: --gens generations of --per-gen
candidates (default 5 x 8 = 40 KL evaluations, like the editor's 40 programs), each scored on the run's KL set by
score_configs' machinery; the lowest KL of a generation is accepted when it is below the incumbent's.

    python -I edit_code/extra/search_baseline.py --run-dir experiment_records/<run> --gpus 0,1,2,3,4,5,6,7 \
        --proposer evo --start uniform --name e2_evo_q0_s0
    python -I edit_code/extra/search_baseline.py ... --proposer tool_random --name e2_toolrand_q0_s0

Proposers
  evo          EvoPress-style (Sieberling et al., ICML'25) level-switch mutations of the incumbent at a fixed budget:
               each child raises 1-4 random units (group keys / tied pairs) one level and lowers other random units
               one level each until it fits again. Levels = every packable (bits, group size) of the run's action space
               (bits 2/3/4/8 x group sizes 32/64/128, plus BF16) ordered by size: the editor's own choices, GPTQ
               (--evo-group-sizes 128: bits only). The start (--start) is scored first and counts
               as generation 0, like the run's Q_0 / BF16 start.
  tool_random  the editor's tools without the editor: every candidate is solve_allocation() called with random
               arguments (quantizer, group sizes, allowed bits, 1-4 random selector weights in [1/4, 4]).
--start: solver_default | uniform | a config file. Resumable: rerunning the same command replays the same proposals
(seeded by --seed and the generation) and every evaluation already done is read from evals.jsonl.
Results: <run>/extra/<name>/search.json (trajectory: per generation the candidates' KL, the accepted one, the
incumbent KL), best_genXX.json (the incumbent after generation XX, e.g. best_gen05.json = after 41 evaluations) and
best.json (the final incumbent). A longer search (--gens 25) under the same --name replays generations 1-5 from the
cache and keeps best_gen05.json, so the matched-budget result and the evaluations-to-match curve come from one run.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import BitSpace, make_problem, open_run, read_config  # noqa: E402

GROUP_SELECTORS = ["*.qk", "*.v", "*.o", "*.gdn_qkv", "*.gdn_z", "*.gdn_ba", "*.gdn_out", "*.gate_up", "*.down"]


def tool_random_config(prob, cfg: dict, rng: random.Random) -> dict | None:
    """solve_allocation with random arguments (None when the call fails, e.g. infeasible)."""
    from edit_code.allocation import solve_allocation
    sp = prob.space
    q = rng.choice(list(sp["quantizers"]))
    gss = [g for g in sp["group_sizes"] if rng.random() < 0.5] or [128]
    low = [b for b in sp["bits"] if b < 16]
    bits = sorted({4} | {b for b in low if rng.random() < 0.6} | ({16} if 16 in sp["bits"] and rng.random() < 0.7
                                                                     else set()))
    n = prob.spec.num_layers
    weights = {}
    for _ in range(rng.randint(1, 4)):
        if rng.random() < 0.5:
            sel = rng.choice(GROUP_SELECTORS)
        else:
            a = rng.randrange(n)
            b = min(n - 1, a + rng.randint(0, n // 4))
            sel = f"{a}-{b}.*"
        weights[sel] = round(2 ** rng.uniform(-2, 2), 3)
    try:
        c = solve_allocation(prob.spec, prob.tables["profile"], prob.budget_gib, weights=weights, bits=bits,
                             group_sizes=gss, quantizer=q, embed="bf16", lm_head="bf16",
                             gs_factor=(cfg.get("solver") or {}).get("group_size_factor"), action_space=sp)
    except Exception:  # noqa: BLE001 - e.g. a selector matching no group (v in a model without it), infeasible
        return None
    c["note"] = f"tool_random: quantizer {q}, group_sizes {gss}, bits {bits}, weights {weights}"
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--proposer", choices=["evo", "tool_random"], required=True)
    ap.add_argument("--start", default="uniform", help="uniform (Q_0, the default) | solver_default | <config.json>")
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--per-gen", type=int, default=8)
    ap.add_argument("--max-moves", type=int, default=4, help="evo: level switches per child, 1..max")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evo-group-sizes", default="all",
                    help="evo: group sizes a unit may move through: 'all' (the action space's, like the editor) or "
                         "e.g. '128'")
    a = ap.parse_args(argv)

    from edit_code.allocation import solve_allocation
    from edit_code.common import write_json
    from rsicore.servers import install_exit_handlers
    install_exit_handlers()
    rc, cfg = open_run(a.run_dir, a.gpus)
    logf = Path(rc.run_dir) / "extra" / a.name / "log.txt"
    logf.parent.mkdir(parents=True, exist_ok=True)

    def log(*x):
        msg = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(msg, flush=True)
        with open(logf, "a") as f:
            f.write(msg + "\n")

    prob = make_problem(rc, cfg, a.name, log=log)
    gss = list(prob.space["group_sizes"]) if a.evo_group_sizes == "all" else \
        [int(g) for g in a.evo_group_sizes.split(",")]
    bs = BitSpace(prob.spec, prob.space, prob.budget_gib, group_sizes=gss)
    log(f"[{a.name}] evo levels per unit: bits {sorted(prob.space['bits'])} x group sizes {bs.gss} (packable ones), "
        f"quantizer {bs.q}")

    if a.start == "solver_default":
        start = solve_allocation(prob.spec, prob.tables["profile"], prob.budget_gib, quantizer="gptq", embed="bf16",
                                 lm_head="bf16", gs_factor=(cfg.get("solver") or {}).get("group_size_factor"),
                                 action_space=prob.space)
    elif a.start == "uniform":
        start = bs.to_config(bs.uniform(4), note="uniform W4 g128 gptq")
    else:
        start = read_config(a.start)

    def score(items):
        """[(cid, config)] -> [(cid, art, kl)] evaluated in parallel (one GPU slot each)."""
        def one(it):
            cid, c = it
            art = prob.build(c, cid)
            r = prob.evaluate(art, cid, origin=a.proposer)
            return cid, art, r["kl"]
        with ThreadPoolExecutor(max_workers=max(1, prob.n_slots)) as ex:
            return list(ex.map(one, items))

    (_, inc_art, inc_kl), = score([("g00_start", start)])
    inc_cfg = start
    log(f"[{a.name}] start ({a.start}): KL {inc_kl}")

    def save_best(path):
        write_json(path, {"config": inc_cfg, "kl": inc_kl, "config_hash": inc_art["config_hash"]})
    save_best(prob.out_dir / "best_gen00.json")
    traj = [{"gen": 0, "candidates": {"g00_start": inc_kl}, "accepted": "g00_start", "incumbent_kl": inc_kl,
             "n_evals": 1}]
    n_evals = 1
    for g in range(1, a.gens + 1):
        rng = random.Random(f"{a.seed}:{a.proposer}:{g}")
        seen = {inc_art["config_hash"]}
        items, tries = [], 0
        while len(items) < a.per_gen and tries < 200 * a.per_gen:
            tries += 1
            if a.proposer == "evo":
                st = bs.mutate(bs.from_config(inc_cfg), rng, rng.randint(1, a.max_moves))
                c = None if st is None else bs.to_config(st, note="evo child")
            else:
                c = tool_random_config(prob, cfg, rng)
            if c is None:
                continue
            try:
                h = prob.build(c, "probe")["config_hash"]
            except Exception:  # noqa: BLE001 - invalid / over budget: draw again
                continue
            if h in seen:
                continue
            seen.add(h)
            items.append((f"g{g:02d}_c{len(items):02d}", c))
        res = score(items)
        n_evals += len(res)
        best = min(res, key=lambda r: (r[2] is None, r[2] if r[2] is not None else 0, r[0]))
        acc = best[2] is not None and best[2] < inc_kl
        if acc:
            inc_cfg, inc_art, inc_kl = dict(items)[best[0]], best[1], best[2]
        traj.append({"gen": g, "candidates": {cid: kl for cid, _, kl in res}, "accepted": best[0] if acc else None,
                     "incumbent_kl": inc_kl, "n_evals": n_evals})
        log(f"[{a.name}] gen {g}: best {best[0]} KL {best[2]} -> incumbent KL {inc_kl}"
            + (" (new)" if acc else " (kept)"))
        write_json(prob.out_dir / "search.json", {"proposer": a.proposer, "start": a.start, "seed": a.seed,
                                                  "budget_gib": prob.budget_gib, "trajectory": traj})
        save_best(prob.out_dir / f"best_gen{g:02d}.json")
    save_best(prob.out_dir / "best.json")
    log(f"[{a.name}] done: {n_evals} KL evaluations, final KL {inc_kl}; config {prob.out_dir / 'best.json'}")


if __name__ == "__main__":
    main()
