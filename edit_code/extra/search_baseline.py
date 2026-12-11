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
  solver_tpe   (2026-12-08) Optuna's TPE sampler tunes the arguments of the measurement-only knapsack (the allocator
               of B4(c)) with the KL feedback of this loop; the search space and the sampler settings are in
               edit_code/extra/solver_tpe.py. Needs `optuna` in the environment. Each config is one observation of the
               sampler; a proposal whose config was scored before is ignored by the sampler (FAIL) and replaced, and a
               slot stuck on duplicates is filled at random, so a generation scores --per-gen new configs (dedupe v2,
               2026-12-08; search.json "dedupe"; a directory of an older version is refused, use another --name).
               search.json also records the arguments of every scored config and the sampler's counts.
  evopress     (2026-12-03, B5) EvoPress's multi-step selection on the same level switches: per generation --lam
               children of the incumbent are scored on --coarse-traces random traces of the SELECTION set (one
               served checkpoint each), the --keep best get the full KL evaluation, and the best of those is accepted
               when below the incumbent. Budget: --full-evals full evaluations (default 40, plus the start = 41, like
               the method's 40 sessions), or --gpu-hours, whichever comes first. search.json records n_full, n_coarse,
               gpu_hours. (2026-12-05, F2) GPU-hours = the search's wall clock x its GPU count, generations 1.. (the
               start's evaluation is reported, not charged), the same accounting as gpu_hours.py for the method runs;
               a generation still starts while under --gpu-hours, and best_gpuh.json keeps the incumbent of the last
               generation that ended within it (the B5(b) endpoint; the real total is logged). Wall time of a
               generation interrupted before it finished is lost on resume (counted short, i.e. in the baseline's
               favour). (2026-12-05, F4) the --keep full evaluations of a generation run side by side on the run's
               slots (Problem.kl_parallel, as the method's gate does), not one slot each with six idle.
  archive_evo  (2026-12-11, post hoc, descriptive) an archive + non-LLM proposer: from the BF16 start like the method
               (nothing scored before generation 1; generation 1 = the editor's solver tool, default and random
               arguments), then rank-weighted parents from the archive's top, block crossover and block mutations
               (depth ranges x component families), repair + fill to the exact budget, dedupe against everything
               scored. Settings, the version tag (search.json "archive_ver") and the outputs: edit_code/extra/
               archive_search.py. --start defaults to bf16 for it (the only start it takes); 40 evaluations, not 41.
--start: solver_default | uniform | a config file. uniform (2026-12-05, F3) = the run's own Q_0
(baseline/q0/record.json), so a W3 run starts at its W3 Q_0; on a W4 run this is the same config (same hash) as the
uniform W4 g128 GPTQ start used before; only without a Q_0 record is uniform W4 g128 built. Resumable: rerunning the
same command replays the same proposals (seeded by --seed and the generation) and every evaluation already done is read
from evals.jsonl.
Results: <run>/extra/<name>/search.json (trajectory: per generation the candidates' KL, the accepted one, the
incumbent KL), best_genXX.json (the incumbent after generation XX, e.g. best_gen05.json = after 41 evaluations) and
best.json (the final incumbent). (2026-12-08) evo / tool_random / solver_tpe: --gpu-hours stops the search (no new
generation once the charged GPU-hours reach it) and best_gpuh.json keeps the incumbent of the last generation that ended
within it; charged = wall clock x GPU count of generations 1.. (the start is not charged), as for evopress and the
method runs; wall.json keeps each generation's seconds across resumes. A longer search (--gens 25) under the same --name replays generations 1-5 from the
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


def reference_start(run_dir, bs) -> tuple[dict, str]:
    """--start uniform (2026-12-05, F3): the run's own Q_0 config from baseline/q0/record.json (W3 runs: uniform W3
    with 4-bit gdn_ba), so the search starts inside the run's budget. Only when the record is missing: uniform W4 g128
    GPTQ built from the bit space (the start before 2026-12-05; the same config as a W4 run's Q_0)."""
    from edit_code.common import read_json
    rec = read_json(Path(run_dir) / "baseline" / "q0" / "record.json") or {}
    if rec.get("config"):
        return dict(rec["config"], note="Q_0 (baseline/q0/record.json)"), "the run's Q_0 record"
    return bs.to_config(bs.uniform(4), note="uniform W4 g128 gptq"), "uniform W4 g128 (no baseline/q0/record.json)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--proposer", choices=["evo", "tool_random", "evopress", "solver_tpe", "archive_evo"],
                    required=True)
    ap.add_argument("--start", default=None, help="uniform (Q_0, the default) | solver_default | <config.json>; "
                    "archive_evo: bf16 (its default and only start)")
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--per-gen", type=int, default=8)
    ap.add_argument("--max-moves", type=int, default=4, help="evo: level switches per child, 1..max")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evo-group-sizes", default="all",
                    help="evo: group sizes a unit may move through: 'all' (the action space's, like the editor) or "
                         "e.g. '128'")
    ap.add_argument("--lam", type=int, default=32, help="evopress: children per generation (2026-12-05: 32, the "
                    "Paper A design's value, revision_round3.md:244; EvoPress itself uses 128 for quantization, 32 for "
                    "depth pruning, 16 in its super-fast version, Table 8. Was 16 from 2026-12-03 for cost)")
    ap.add_argument("--keep", type=int, default=2, help="evopress: children per generation given the full evaluation")
    ap.add_argument("--coarse-traces", type=int, default=16, help="evopress: selection-set traces in the coarse stage")
    ap.add_argument("--full-evals", type=int, default=40, help="evopress: full evaluations after the start")
    ap.add_argument("--gpu-hours", type=float, default=None,
                    help="stop when the charged GPU-hours (wall clock x GPUs, generations 1..) reach this; "
                         "best_gpuh.json = the incumbent of the last generation within it")
    a = ap.parse_args(argv)
    if a.start is None:      # (2026-12-11) unset: uniform as before; archive_evo starts like the method (BF16)
        a.start = "bf16" if a.proposer == "archive_evo" else "uniform"
    if a.proposer == "evopress":
        return evopress(a)
    if a.proposer == "archive_evo":                  # (2026-12-11) its own loop: edit_code/extra/archive_search.py
        from edit_code.extra.archive_search import search
        return search(a, open_run=open_run, make_problem=make_problem)

    from edit_code.allocation import solve_allocation
    from edit_code.common import read_json, write_json
    from rsicore.servers import install_exit_handlers
    if a.proposer == "solver_tpe":
        try:
            import optuna  # noqa: F401
        except ImportError:
            raise SystemExit("--proposer solver_tpe needs optuna in this environment (pip install optuna)") from None
    install_exit_handlers()
    rc, cfg = open_run(a.run_dir, a.gpus)
    if a.proposer == "solver_tpe":                       # (2026-12-08) never resume a run of another dedupe version
        from edit_code.extra.solver_tpe import DEDUPE
        old = read_json(Path(rc.run_dir) / "extra" / a.name / "search.json")
        if old is not None and old.get("dedupe") != DEDUPE:
            raise SystemExit(f"{a.name}/search.json was written with dedupe {old.get('dedupe')!r}, this code is "
                             f"{DEDUPE!r}: use another --name (e.g. tpe2_s<seed>) instead of resuming it")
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
        start, how = reference_start(rc.run_dir, bs)
        log(f"[{a.name}] start = {how}")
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
    # (2026-12-08) charged GPU-hours: wall clock x GPUs of generations 1.., kept across resumes (a replayed generation
    # is not timed again)
    ngpu = len([x for x in str(a.gpus).split(",") if x.strip()])
    wall_f = prob.out_dir / "wall.json"
    wall = {int(k): float(v) for k, v in (read_json(wall_f) or {}).items()}

    def gpu_hours(upto):
        return sum(v for k, v in wall.items() if 1 <= k <= upto) * ngpu / 3600

    if a.gpu_hours is not None:
        save_best(prob.out_dir / "best_gpuh.json")
    tpe = None
    if a.proposer == "solver_tpe":
        from edit_code.extra.solver_tpe import DEDUPE as tpe_dedupe, SolverTPE   # dedupe: tells old and new runs apart
        tpe = SolverTPE(prob.spec, prob.space, prob.budget_gib, prob.tables,
                        hfull_rows=read_json(Path(rc.run_dir) / "extra" / "tables" / "hessian_full.json"),
                        seed=a.seed, per_gen=a.per_gen, gs_factor=(cfg.get("solver") or {}).get("group_size_factor"))
        tpe.known[inc_art["config_hash"]] = inc_kl
        log(f"[{a.name}] solver_tpe: unit classes {['+'.join(c) for c in tpe.classes]}, group-size damage from "
            f"{tpe.gs_sources}, {len(tpe.center)} arguments")
    for g in range(1, a.gens + 1):
        if a.gpu_hours is not None and gpu_hours(g - 1) >= a.gpu_hours:
            log(f"[{a.name}] {gpu_hours(g - 1):.2f} GPU-h charged >= {a.gpu_hours}: stopped before generation {g}")
            break
        t0 = time.time()
        rng = random.Random(f"{a.seed}:{a.proposer}:{g}")
        seen = {inc_art["config_hash"]}
        items, tries = [], 0
        props = []
        if tpe is not None:
            props = tpe.ask(lambda c: prob.build(c, "probe")["config_hash"])
            items = [(f"g{g:02d}_c{i:02d}", pr["config"]) for i, pr in enumerate(props)]
        while tpe is None and len(items) < a.per_gen and tries < 200 * a.per_gen:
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
        if not items:
            log(f"[{a.name}] gen {g}: no new config proposed, stopped")
            break
        res = score(items)
        n_evals += len(res)
        if tpe is not None:
            tpe.tell(props, [kl for _, _, kl in res])
        best = min(res, key=lambda r: (r[2] is None, r[2] if r[2] is not None else 0, r[0]))
        acc = best[2] is not None and best[2] < inc_kl
        if acc:
            inc_cfg, inc_art, inc_kl = dict(items)[best[0]], best[1], best[2]
        if g not in wall:
            wall[g] = round(time.time() - t0, 1)
            write_json(wall_f, {str(k): v for k, v in sorted(wall.items())})
        row = {"gen": g, "candidates": {cid: kl for cid, _, kl in res}, "accepted": best[0] if acc else None,
               "incumbent_kl": inc_kl, "n_evals": n_evals, "gpu_hours": round(gpu_hours(g), 3)}
        if tpe is not None:
            row["arguments"] = {cid: pr["params"] for (cid, _), pr in zip(items, props)}
            row["sampler"] = tpe.counts()
        traj.append(row)
        log(f"[{a.name}] gen {g}: best {best[0]} KL {best[2]} -> incumbent KL {inc_kl}"
            + (" (new)" if acc else " (kept)") + f"; {gpu_hours(g):.2f} GPU-h")
        write_json(prob.out_dir / "search.json", {"proposer": a.proposer, "start": a.start, "seed": a.seed,
                                                  "budget_gib": prob.budget_gib, "n_gpus": ngpu,
                                                  "gpu_hours_budget": a.gpu_hours, "trajectory": traj,
                                                  **({"dedupe": tpe_dedupe} if tpe is not None else {})})
        save_best(prob.out_dir / f"best_gen{g:02d}.json")
        if a.gpu_hours is not None and gpu_hours(g) <= a.gpu_hours:
            save_best(prob.out_dir / "best_gpuh.json")
    save_best(prob.out_dir / "best.json")
    log(f"[{a.name}] done: {n_evals} KL evaluations, final KL {inc_kl}; config {prob.out_dir / 'best.json'}")


def evopress(a) -> None:
    """B5: EvoPress-style search with multi-step selection (see the module doc)."""
    import json
    from edit_code.common import read_json, write_json
    from rsicore.kl import token_kl
    from rsicore.servers import install_exit_handlers
    install_exit_handlers()
    rc, cfg = open_run(a.run_dir, a.gpus)
    out = Path(rc.run_dir) / "extra" / a.name
    out.mkdir(parents=True, exist_ok=True)
    logf = out / "log.txt"

    def log(*x):
        msg = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(msg, flush=True)
        with open(logf, "a") as f:
            f.write(msg + "\n")

    prob = make_problem(rc, cfg, a.name, log=log)
    bs = BitSpace(prob.spec, prob.space, prob.budget_gib, group_sizes=list(prob.space["group_sizes"]))
    if a.start == "uniform":
        start, how = reference_start(rc.run_dir, bs)
        log(f"[{a.name}] start = {how}")
    else:
        start = read_config(a.start)
    items = prob.kl_items()
    top_k = int(prob.kl_cfg.get("top_k", 20))
    coarse_f = out / "coarse.jsonl"
    coarse_cache = {}
    if coarse_f.exists():
        for line in coarse_f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                coarse_cache[(r["hash"], r["gen"])] = r

    def evals_seconds(upto):
        tot = 0.0
        for line in (out / "evals.jsonl").read_text().splitlines() if (out / "evals.jsonl").exists() else []:
            if line.strip():
                r = json.loads(line)
                if int(str(r.get("cid", "g00"))[1:3] or 0) <= upto:      # cids are gNN_...
                    tot += float(r.get("seconds") or 0)
        return tot

    def eval_gpu_hours(upto):
        """GPU time summed over the evaluations of generations 0..upto (one slot = one GPU each; the accounting
        before 2026-12-05, reported only)."""
        return (evals_seconds(upto) + sum(float(r.get("seconds") or 0) for r in coarse_cache.values()
                                          if int(r.get("gen") or 0) <= upto)) / 3600

    # (2026-12-05, F2) the budget: wall clock x GPUs, generations 1.. (0 = the start's evaluation, not charged);
    # wall.json keeps each finished generation's wall seconds across resumes (a replayed generation is not re-timed)
    ngpu = len([x for x in str(a.gpus).split(",") if x.strip()])
    wall_f = out / "wall.json"
    wall = {int(k): float(v) for k, v in (read_json(wall_f) or {}).items()}

    def timed(g, t0):
        if g not in wall:
            wall[g] = round(time.time() - t0, 1)
            write_json(wall_f, {str(k): v for k, v in sorted(wall.items())})

    def gpu_hours(upto):
        """The charged GPU-hours after generation upto (wall.json may already hold later ones on a resume)."""
        return sum(v for k, v in wall.items() if 1 <= k <= upto) * ngpu / 3600

    def coarse(g, cid, c, texts):
        art = prob.build(c, cid)
        key = (art["config_hash"], g)
        if key in coarse_cache:
            return cid, art, coarse_cache[key]["kl"]
        t0 = time.time()
        name = f"{rc.run_id}-{a.name}-{art['config_hash']}"
        with prob.serve(art, name) as srv:
            r = token_kl(prob.kl_set_dir / "ref.jsonl", [srv.endpoint], name, texts, top_k=top_k)
        rec = {"hash": art["config_hash"], "gen": g, "cid": cid, "kl": round(float(r["mean"]), 6),
               "n_traces": len(texts), "seconds": round(time.time() - t0, 1)}
        coarse_cache[key] = rec
        with open(coarse_f, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return cid, art, rec["kl"]

    def full(cid, art):
        return prob.evaluate(art, cid, origin="evopress")["kl"]

    def full_batch(arts):
        """[(cid, art)] -> [(cid, art, kl)]: the full evaluations of one step side by side, each on
        ceil(slots / len) slots (F4, 2026-12-05; the traces are spread over a candidate's replicas as in the gate)."""
        prob.kl_parallel = len(arts)
        try:
            with ThreadPoolExecutor(max_workers=max(1, len(arts))) as ex:
                return list(ex.map(lambda r: (r[0], r[1], full(r[0], r[1])), arts))
        finally:
            prob.kl_parallel = None

    t0 = time.time()
    inc_art = prob.build(start, "g00_start")
    (_, _, inc_kl), = full_batch([("g00_start", inc_art)])
    inc_cfg = start
    timed(0, t0)
    n_full, traj = 1, [{"gen": 0, "accepted": "g00_start", "incumbent_kl": inc_kl, "n_full": 1, "n_coarse": 0,
                        "gpu_hours": 0.0, "start_wall_h": round(wall.get(0, 0.0) / 3600, 3),
                        "eval_gpu_hours": round(eval_gpu_hours(0), 3)}]

    def save(path, upto):
        write_json(path, {"config": inc_cfg, "kl": inc_kl, "config_hash": inc_art["config_hash"], "n_full": n_full,
                          "gen": upto, "gpu_hours": round(gpu_hours(upto), 3),
                          "eval_gpu_hours": round(eval_gpu_hours(upto), 3)})
    save(out / "best_gen00.json", 0)
    if a.gpu_hours is not None:
        save(out / "best_gpuh.json", 0)
    log(f"[{a.name}] evopress start ({a.start}) KL {inc_kl}; lam {a.lam}, keep {a.keep}, coarse {a.coarse_traces} "
        f"traces, budget {a.full_evals} full evaluations" + (f" or {a.gpu_hours} GPU-h" if a.gpu_hours else ""))
    g, n_coarse = 0, 0
    while n_full - 1 < a.full_evals and (a.gpu_hours is None or gpu_hours(g) < a.gpu_hours):
        g += 1
        t0 = time.time()
        rng = random.Random(f"{a.seed}:evopress:{g}")
        texts = [it["text"] for it in rng.sample(items, min(a.coarse_traces, len(items)))]
        seen, kids, tries = {inc_art["config_hash"]}, [], 0
        while len(kids) < a.lam and tries < 200 * a.lam:
            tries += 1
            st = bs.mutate(bs.from_config(inc_cfg), rng, rng.randint(1, a.max_moves))
            if st is None:
                continue
            c = bs.to_config(st, note="evopress child")
            try:
                h = prob.build(c, "probe")["config_hash"]
            except Exception:  # noqa: BLE001
                continue
            if h not in seen:
                seen.add(h)
                kids.append((f"g{g:02d}_c{len(kids):02d}", c))
        with ThreadPoolExecutor(max_workers=max(1, prob.n_slots)) as ex:
            cres = list(ex.map(lambda it: coarse(g, it[0], it[1], texts), kids))
        n_coarse += len(cres)
        left = a.full_evals - (n_full - 1)
        top = sorted(cres, key=lambda r: (r[2], r[0]))[:max(1, min(a.keep, left))]
        fres = full_batch([(r[0], r[1]) for r in top])
        n_full += len(fres)
        best = min(fres, key=lambda r: (r[2], r[0]))
        acc = best[2] < inc_kl
        if acc:
            inc_cfg, inc_art, inc_kl = dict(kids)[best[0]], best[1], best[2]
        timed(g, t0)
        traj.append({"gen": g, "coarse": {cid: kl for cid, _, kl in cres}, "full": {cid: kl for cid, _, kl in fres},
                     "accepted": best[0] if acc else None, "incumbent_kl": inc_kl, "n_full": n_full,
                     "n_coarse": n_coarse, "gpu_hours": round(gpu_hours(g), 3),
                     "eval_gpu_hours": round(eval_gpu_hours(g), 3)})
        log(f"[{a.name}] gen {g}: coarse best {top[0][2]}, full best {best[0]} {best[2]} -> incumbent {inc_kl}"
            + (" (new)" if acc else "") + f"; {n_full} full, {n_coarse} coarse, {gpu_hours(g):.2f} GPU-h")
        if a.gpu_hours is not None and gpu_hours(g) <= a.gpu_hours:
            save(out / "best_gpuh.json", g)            # the last incumbent within the GPU-hour budget (B5(b) endpoint)
        write_json(out / "search.json", {"proposer": "evopress", "start": a.start, "seed": a.seed, "lam": a.lam,
                                         "keep": a.keep, "coarse_traces": a.coarse_traces, "n_gpus": ngpu,
                                         "gpu_hours_budget": a.gpu_hours, "budget_gib": prob.budget_gib,
                                         "trajectory": traj})
        if n_full - 1 >= 40 and not (out / "best_full40.json").exists():
            save(out / "best_full40.json", g)       # the incumbent after 41 full evaluations (the matched point)
    save(out / "best.json", g)
    log(f"[{a.name}] done: {n_full} full + {n_coarse} coarse evaluations, {gpu_hours(g):.2f} GPU-h (wall x {ngpu} "
        f"GPUs; {eval_gpu_hours(g):.2f} summed over evaluations), final KL {inc_kl}"
        + (f"; budget {a.gpu_hours} GPU-h, endpoint best_gpuh.json" if a.gpu_hours is not None else ""))


if __name__ == "__main__":
    main()
