"""GPU-hour estimates of rchain (spec section 15). ALL UNMEASURED: priors from rse.b32.config (2,500 completion
tokens / s per replica; mean 14k (math) / 18k (code) generated tokens per sample at the 32k cap); the session phase
is a wall-time prior (8 GPUs x ~3.25 h). Generation 1 measures them (gpu_hours.tsv, each stage's throughput.jsonl).
"""
from __future__ import annotations

import json
import os

from rse.b32 import config as BK
from rse.rchain import config as K

H_SHARE_PRIOR = 0.45          # share of a fold with >= 1 non-C of 4 at 32k (b32 math base: C 72.9 / W 4.0 / T 23.1)
SESSION_WALL_H = 3.25         # 8 sessions with up to 3 probes of <= 40 min each
SESSION_WALL_OFF_H = 2.5      # probe off (open loop): no probe waits, session GPUs only (5)
N_SESSION_GPUS = 5
FIXED = {"guard": 1.5, "filter": 1.5, "merge": 0.3, "notes": 0.5}
PROBE_GPU_H = 0.6             # one script probe: 96 samples at 32k on the 3 probe GPUs, ~12 min wall (long-tail bound)
SEED_BUILD_GPU_H = 0.0        # the seed LoRAs are built on the CPU (17 randomized top-8 SVDs + 5 matched randoms)
N_GPUS = 8
# GPUs a part occupies (machine-reserved hours = 8 x wall clock: the parts run one after another on the node)
PART_GPUS = {"guard": 8, "health": 8, "sessions": 8, "filter": 3, "gate": 8, "merge": 1, "notes": 1, "seeds": 3}
MULTI_LORA_SLOWDOWN = 1.0 / 0.75   # > 9 LoRAs served per replica (gate_all at generation 1, the joint fork gate)
MEASURED: dict = {}                # filled from <chain>/smoke.json (cli.py smoke) by load_measured()


def load_measured(chain_dir) -> dict:
    """The smoke's measured throughput replaces the priors (tokens/s per replica at the planned LoRA load)."""
    MEASURED.clear()
    if chain_dir:
        p = os.path.join(str(chain_dir), "smoke.json")
        if os.path.exists(p):
            with open(p) as fh:
                m = (json.load(fh) or {}).get("measured") or {}
            if not m.get("mock") or os.environ.get("RSE_MOCK") == "1":     # a mock figure never feeds a real plan
                MEASURED.update({k: v for k, v in m.items() if v and k in ("tokens_per_s_per_replica",
                                                                            "tokens_per_s_per_replica_multi_lora")})
    return dict(MEASURED)


def tokens_per_s(multi_lora: bool = False) -> float:
    if multi_lora and MEASURED.get("tokens_per_s_per_replica_multi_lora"):
        return float(MEASURED["tokens_per_s_per_replica_multi_lora"])
    if MEASURED.get("tokens_per_s_per_replica"):
        t = float(MEASURED["tokens_per_s_per_replica"])
        return t / MULTI_LORA_SLOWDOWN if multi_lora else t
    return BK.PRIOR_TOKENS_PER_REPLICA_S / (MULTI_LORA_SLOWDOWN if multi_lora else 1.0)


def traj_gpu_h(domain: str, n_traj: float, multi_lora: bool = False) -> float:
    return n_traj * BK.PRIOR_MEAN_TOKENS[domain] / (tokens_per_s(multi_lora) * 3600.0)


def gen(domain: str, n_screen: int | None = None, n_fold: int = K.FOLD_N, n_gpus: int = N_GPUS,
        n_seeds: int | None = None, probe: str | None = None, baseline: str | None = None,
        gate_randoms: str | None = None, g: int = 1) -> dict:
    """n_seeds: scripted seeds of the generation (default: 5 when the seed switch is gen1 / all, else 0); probe /
    baseline: the switches (default: the environment's); g: the generation (gate_all auto = generation 1 only; the
    baseline is gated at generation 1 only)."""
    sw = K.switches()
    if n_seeds is None:
        n_seeds = len(K.SEED_FAMILY) if sw["seeds"] in ("gen1", "all") else 0
    n_seeds = int(n_seeds)
    probe = probe or sw["probe"]
    baseline = baseline or sw["baseline"]
    gate_randoms = gate_randoms or sw["gate_randoms"]
    nr = 1 if gate_randoms == "on" else 0
    n_screen = n_screen if n_screen is not None else (279 if domain == "math" else 600)
    n_h = round(H_SHARE_PRIOR * n_fold)
    n_v = n_fold - n_h
    s4 = len(K.HEALTH_BLOCKS) * K.BLOCK_N
    health_traj = (n_screen + n_fold) * s4
    nb = 1 if K.baseline_at_gate(dict(sw, baseline=baseline), g) else 0
    ga = K.gate_all(sw, g)
    n_c = K.K_SESSIONS + n_seeds if ga else K.TOP_GATE          # gate_all: every built candidate (prior: all)
    gate_traj = n_h * (K.GATE_COUNTS["ref"] + n_c * K.GATE_COUNTS["cand"] + K.TOP_GATE * nr * K.GATE_COUNTS["random"]
                       + nb * K.GATE_COUNTS["cand"]) + n_v * (n_c + nr * K.TOP_GATE + 1 + nb) * K.GATE_COUNTS["guard"]
    multi = n_c + nr * K.TOP_GATE + nb + 2 > 9
    sessions = n_gpus * SESSION_WALL_H if probe == "on" else N_SESSION_GPUS * SESSION_WALL_OFF_H
    filt = FIXED["filter"] + (K.K_SESSIONS * PROBE_GPU_H if probe == "off" else 0.0)   # open loop: 8 script probes
    filt += (0.0 if nr else K.TOP_GATE * PROBE_GPU_H)          # gate randoms off: the gated randoms are script-probed
    gate_arith = (f"H {n_h} x ({K.GATE_COUNTS['ref']} + {n_c} x {K.GATE_COUNTS['cand']}"
                  + (f" + {K.TOP_GATE} x {K.GATE_COUNTS['random']}" if nr else "")
                  + (f" + {K.GATE_COUNTS['cand']}" if nb else "")
                  + f") + V {n_v} x {n_c + nr * K.TOP_GATE + 1 + nb} x {K.GATE_COUNTS['guard']} = {gate_traj:,} samples"
                  + (f" x {MULTI_LORA_SLOWDOWN:.2f} (> 9 LoRAs)" if multi and not MEASURED else ""))
    parts = {"guard": FIXED["guard"], "health": round(traj_gpu_h(domain, health_traj), 1),
             "sessions": round(sessions, 1), "filter": round(filt, 1),
             "gate": round(traj_gpu_h(domain, gate_traj, multi), 1), "merge": FIXED["merge"], "notes": FIXED["notes"],
             "seeds": round(n_seeds * PROBE_GPU_H * 1.2 + SEED_BUILD_GPU_H, 1)}           # probes + their guard
    wall = {k: v / (N_GPUS if k == "sessions" else PART_GPUS[k]) for k, v in parts.items()}
    if probe == "off":
        wall["sessions"] = SESSION_WALL_OFF_H
    reserved = round(N_GPUS * sum(wall.values()), 1)
    return {"what": f"generation {g}" + (" (all candidates scored)" if ga else ""), "domain": domain, "g": g,
            "machine_reserved_hours": reserved, "wall_hours": round(sum(wall.values()), 1),
            "gate_arithmetic": gate_arith,
            "throughput": "measured (smoke.json)" if MEASURED else "prior", "gpu_hours": round(sum(parts.values()), 1), "parts": parts,
            "trajectories": {"health": health_traj, "gate": gate_traj}, "n_H_prior": n_h, "n_V_prior": n_v,
            "unmeasured": not MEASURED, "switches": {"probe": probe, "baseline": baseline, "n_seeds": n_seeds,
                                                     "gate_randoms": gate_randoms, "gate_all": ga,
                                                     "baseline_gated": bool(nb)},
            "source": f"priors: {BK.PRIOR_TOKENS_PER_REPLICA_S:g} tokens/s per replica, {BK.PRIOR_MEAN_TOKENS[domain]} "
                      f"tokens per sample, H share {H_SHARE_PRIOR}, session wall {SESSION_WALL_H} h x {n_gpus} GPUs "
                      f"(probe off: {SESSION_WALL_OFF_H} h x {N_SESSION_GPUS})"}


def bench(domain: str = "math", n_models: int | None = None, mean_tokens: float = 20000.0) -> dict:
    """The AIME24 + AIME25 bench: 60 problems x 16 samples x (M_0 + M_final, R_sel, R_final [+ baseline])."""
    nb = 1 if K.switches()["baseline"] == "on" else 0
    n_models = int(n_models or 4 + nb)
    traj = 60 * 16 * n_models
    gh = traj * mean_tokens / (BK.PRIOR_TOKENS_PER_REPLICA_S * 3600.0) * 1.3
    per_model = 60 * 16 * mean_tokens / (BK.PRIOR_TOKENS_PER_REPLICA_S * 3600.0) * 1.3
    return {"what": "AIME24 + AIME25 bench", "domain": "math", "trajectories": traj, "gpu_hours": round(gh, 1),
            "unmeasured": True, "note": f"{n_models} models x 60 problems x 16 samples, prior {mean_tokens:g} mean "
                                        "generated tokens per AIME sample at the 32k cap (longer than the fold "
                                        "prior), x1.3 for the stacked-adapter concurrency",
            "per_extra_model_gpu_hours": round(per_model, 2),
            "per_extra_model_note": "each intermediate M_g with RSE_RCHAIN_BENCH_GENS=on: 60 x 16 x 20k tokens x 1.3"}


def fork(domain: str, arms: list | None = None, n_fold: int = K.FOLD_N) -> dict:
    """One forked generation: shared guard + health, per arm sessions + filter, one joint gate scoring every built
    candidate of every arm with its random (prior: all K_SESSIONS built), merge + notes of the continuing arm."""
    from rse.rchain import fork as FK
    arms = arms or FK.parse_arms(None)
    base = gen(domain, n_fold=n_fold, n_seeds=0, g=2)
    n_h, n_v = base["n_H_prior"], base["n_V_prior"]
    per_arm, scored = {}, 0
    from rse.rchain import sessions as SS
    pre = SS.parallel_warmup()
    wall = (base["parts"]["guard"] + base["parts"]["health"]) / N_GPUS
    for k, a in enumerate(arms):
        probe = a["switches"].get("probe", "on")
        g = gen(domain, n_fold=n_fold, n_seeds=0, probe=probe, g=2)
        per_arm[a["arm"]] = round(g["parts"]["sessions"] + g["parts"]["filter"], 1)
        scored += K.K_SESSIONS
        wall += (SESSION_WALL_H if probe == "on" else SESSION_WALL_OFF_H)
        if not pre or k == len(arms) - 1:     # pre-warm: a filter overlaps the next arm's session side
            wall += g["parts"]["filter"] / PART_GPUS["filter"]
    nb = 1 if K.baseline_at_gate(K.switches(), 2) else 0
    nr = 1 if (os.environ.get(K.FORK_GATE_RANDOMS_ENV) or K.switches()["gate_randoms"]) == "on" else 0
    gate_traj = n_h * (K.GATE_COUNTS["ref"] + scored * (K.GATE_COUNTS["cand"] + nr * K.GATE_COUNTS["random"])
                       + nb * K.GATE_COUNTS["cand"]) + n_v * ((1 + nr) * scored + 1 + nb) * K.GATE_COUNTS["guard"]
    multi = (1 + nr) * scored + nb + 2 > 9
    slow = MULTI_LORA_SLOWDOWN if multi else 1.0
    gate = round(traj_gpu_h(domain, gate_traj, multi), 1)
    shared = round(base["parts"]["guard"] + base["parts"]["health"], 1)
    tail = round(base["parts"]["merge"] + base["parts"]["notes"], 1)
    tot = round(shared + sum(per_arm.values()) + gate + tail, 1)
    wall += gate / N_GPUS + base["parts"]["merge"] + base["parts"]["notes"]
    return {"what": f"one forked generation ({len(arms)} arms)", "domain": domain, "gpu_hours": tot,
            "machine_reserved_hours": round(N_GPUS * wall, 1), "wall_hours": round(wall, 1),
            "parallel_warmup": pre,
            "parts": {"shared guard + health": shared, "per arm sessions + filter": per_arm, "joint gate": gate,
                      "merge + notes": tail}, "gate_trajectories": gate_traj,
            "joint_gate_slowdown": round(slow, 2), "unmeasured": True,
            "note": "every built candidate of every arm (prior: all 8 per arm) and its random on the joint gate"}


def chain(domain: str, n_gens: int = K.MAX_GENS) -> dict:
    g1 = gen(domain, g=1)
    gl = gen(domain, n_seeds=len(K.SEED_FAMILY) if K.seeds_mode() == "all" else 0, g=2)
    return {"what": f"chain of up to {n_gens} generations", "domain": domain,
            "gpu_hours": round(g1["gpu_hours"] + gl["gpu_hours"] * (n_gens - 1), 1),
            "per_generation": gl["gpu_hours"], "generation_1": g1["gpu_hours"], "seeds_mode": K.seeds_mode(),
            "unmeasured": True}


def final(domain: str) -> dict:
    """M_final, R_final, R_sel (+ the recipe baseline when on) on the final role (math G_final 300, code L_E 282)."""
    n_e = K.FOLD_N if domain == "math" else 282
    n_h = round(H_SHARE_PRIOR * n_e)
    n_v = n_e - n_h
    nb = 1 if K.switches()["baseline"] == "on" else 0
    n_ad = 3 + nb
    traj = n_e * 4 + n_h * (16 + 8 * n_ad) + n_v * 8 * (n_ad + 1)
    mc = 48 * 4 * 2                       # merged-vs-stacked check: 48 probe items x 4 samples x 2 models
    traj += mc
    return {"what": "final evaluation", "domain": domain, "trajectories": traj,
            "machine_reserved_hours": round(traj_gpu_h(domain, traj) * 1.3 + 0.5, 1),
            "gpu_hours": round(traj_gpu_h(domain, traj) * 1.3 + 0.5, 1), "unmeasured": not MEASURED,
            "merged_check_trajectories": mc, "merged_check_note": "+0.5 GPU-h: the merged checkpoint's own server "
                                                                   "start and guard",
            "note": f"{n_ad} adapters (M_final, R_final, R_sel{', baseline' if nb else ''}) x 8 samples on H and V; "
                    "x1.3 for the reduced concurrency of stacked adapters (padded --max-lora-rank)"}


def smoke(domain: str = "math") -> dict:
    """The H800 smoke (cli.py smoke): session replicas + one acts/svd call, one editor probe, a joint multi-LoRA stage
    of FORK_MAX_LORAS adapters on ~20 screen items x 2 samples."""
    from rse.rchain import smoke as SM
    n_ad = K.SMOKE_N_ADAPTERS
    traj = len(SM.SWEEP) * K.SMOKE_N_ITEMS * 2 * (n_ad + 1) + K.PROBE_N * K.PROBE_SAMPLES
    # + guard 1.5 + the short session launch (8 GPUs x (SMOKE_WALL_S + ~20 min warm-up)) + one scoring cold start
    gh = traj_gpu_h(domain, traj, True) + FIXED["guard"] + 8 * (SM.SMOKE_WALL_S / 3600 + 0.33) + 8 * 0.25
    return {"what": "H800 smoke", "domain": domain, "trajectories": traj, "gpu_hours": round(gh, 1),
            "machine_reserved_hours": round(gh, 1), "unmeasured": True,
            "note": f"{n_ad} LoRAs + zeros on {K.SMOKE_N_ITEMS} screen items x 2 samples at {len(SM.SWEEP)} "
                    f"concurrencies {list(SM.SWEEP)} (one server set), one editor probe ({K.PROBE_N} x "
                    f"{K.PROBE_SAMPLES}), guard, a short session launch (8 sessions, proposal wall "
                    f"{SM.SMOKE_WALL_S} s) with one acts + svd tool call"}


def disk(n_accepted: int = K.MAX_GENS) -> dict:
    return {"merged_checkpoint_gb_max": 19, "merged_total_gb_max_keep_all": 19 * n_accepted,
            "merged_total_gb_max_pruned": 2 * 19, "per_generation_records_gb": "1-2",
            "edits_record_gb_per_accepted": "< 0.3 (fp32 LoRA factors of the edit, its matched random and the "
                                            "selected random)", "unmeasured": True,
            "note": "every checkpoint is bf16(W_0 + sum of the accepted deltas), merged from M_0 and reproducible "
                    "(cli.py rebuild); kept by default (keep_all), with cli.py prune --apply only the newest merged "
                    "checkpoint stays (+ one being written): pruned. Rewritten shards only when the chain dir lies on "
                    "the filesystem of the M_0 checkpoint (hard links); else a full copy (19 GB)"}


def print_estimate(r: dict) -> None:
    print(f"[rchain] estimated cost of {r['what']} ({r['domain']}): {r['gpu_hours']} GPU-h -- UNMEASURED "
          f"({json.dumps({k: v for k, v in r.items() if k not in ('what', 'gpu_hours', 'domain')})})")


def _cmd_estimate(a) -> int:
    if getattr(a, "chain_dir", None) or os.environ.get(K.OUT_ENV):      # the smoke's measured throughput, if any
        from rse.rchain import cli as CL
        load_measured(CL.chain_paths(a).root)
    if a.what == "gen":
        g = a.g
        if g in (None, "next"):                       # the chain's next generation (1 before the chain exists)
            g = 1
            try:
                from rse.rchain import cli as CL
                from rse.rchain import driver as DR
                cp = CL.chain_paths(a)
                if (cp.root / "run_lock.json").exists():
                    g = DR.next_generation(cp) or 1
            except SystemExit:
                g = 1
        print_estimate(gen(a.domain, g=int(g)))
    else:
        fn = {"chain": chain, "final": final, "fork": fork, "bench": bench, "smoke": smoke}[a.what]
        print_estimate(fn(a.domain))
    if a.what == "chain":
        print(f"[rchain] disk: {json.dumps(disk())}")
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("estimate", help="GPU-hour estimates (unmeasured priors)")
    CL.add_common(p, chain=False)
    p.add_argument("--what", choices=("gen", "chain", "final", "fork", "bench", "smoke"), default="gen")
    p.add_argument("--g", default="next", help="the generation (gen; default: the chain's next one, 1 before the "
                                                "chain exists): 1 = all scored + baseline gated")
    p.set_defaults(func=_cmd_estimate)
