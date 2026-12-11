"""Archive-evo (2026-12-11): an archive + non-LLM proposer, the search-baseline answer to "is the method's archive just
plain black-box search?". Same loop shape as the method: 5 generations x 8 proposals = 40 full KL evaluations on the
run's KL set (search_baseline.py's evaluation path: QuantProblem.build + evaluate, cached in evals.jsonl), the exact-size
byte gate (QuantProblem.build refuses a config over budget_gib on the exact size, fix1), and the deployable config space
of the method's sessions: per unit (group key, or tied pair qk + v / gdn_qkv + gdn_z under the packed format) every
packable (bits, group size) of the action space plus BF16 when the action space has 16 (BitSpace, the levels evo uses).

Added 2026-12-11, POST HOC: after the selection-set results of the method and of the other search baselines had been
seen. Every setting below (the module constants) was fixed before this baseline's first run and is never tuned on its
results; ARCHIVE_VER is written to search.json and a directory of another version is refused. Its comparison with the
method is DESCRIPTIVE: it is not one of the registered criteria (S1..S6 of final_compare.py / plan/prereg).

Information (the same as the method's sessions, nothing more):
  start        the method runs from the BF16 original (loop.start bf16 in base.yaml; the fix1 method runs
               A_math_kl_8x1_g5_neutral*.yaml + A_math_fix1.yaml do not change it): generation 1's editor sees no scored
               config (the incumbent is M_0 with KL 0, the archive is empty, Q_0's KL is not shown to it), only the
               measurement tables and the solver. So nothing is scored here before generation 1 (no g00 start, 40
               evaluations in all, not 41) and --start must be bf16 (the default of this proposer).
  generation 1 slot 0 = solve_allocation() with its default arguments, the call the editor's tool makes with no
               arguments (profile table, every bit width, group size 128, GPTQ, BF16 embed / head; the run's
               solver.group_size_factor); slots 1-7 = solve_allocation with random arguments (search_baseline's
               tool_random_config, B6's proposal). These are configs the editor's own tools return from the same
               profile table the editor reads, with no KL (none exists yet for the method either). Not weaker than the
               editor's information: the editor has exactly these tables and this solver and no score; what it adds is
               its own judgement, which is what the comparison measures.
  generation g >= 2  every config scored in generations < g with its KL (the full archive, failures excluded from
               the parents but never proposed again), as the editor's archive / search_history shows every earlier
               candidate. The measurement tables enter through the generation-1 seeds and the random fallback
               (tool_random_config). No KL of this generation is used before all its proposals are made.

Proposals (generation >= 2), each a coordinated multi-unit edit, not a 1-4 unit tweak:
  parents      the TOP_K lowest-KL configs of the archive (ties: the earlier cid), rank-weighted (weight TOP_K - rank)
  crossover    (P_CROSSOVER) two distinct parents p1, p2; 1..MAX_CROSS_BLOCKS structured blocks of p2 replace p1's
               settings; with P_MUTATE_AFTER_CROSSOVER a block mutation follows (op "crossover+block_mutation")
  block_mutation  otherwise: one parent; 1..MAX_MUT_BLOCKS blocks each moved up or down by one level (two with
               P_TWO_LEVELS) as a whole, units at the end of their level list stay
  block        a component family (all units | attention: qk + v, o, gdn_* | mlp: gate_up, down | one unit class) in a
               contiguous depth range; its size is drawn log-uniformly from MIN_BLOCK_UNITS units to MAX_BLOCK_FRAC of
               all units (on the 27B: 4 to 152 of 304 units), clipped to the family
  repair       evo's fit logic (BitSpace sizes and level steps, exact bytes): while over the budget, lower a random unit
               outside the edited blocks one level (inside only when nothing outside can go down); then fill: raise random
               units outside the edited blocks one level while the step still fits, until no step fits (the slack left is
               below every unit's next step), so a proposal uses the budget as the knapsack's configs do.
               (2026-12-12, review) Known limit, kept as fixed before the first run (changing it would change the
               design): the fill never raises a unit inside the edited blocks, so when the blocks cover nearly every
               unit (up to MAX_CROSS_BLOCKS / MAX_MUT_BLOCKS blocks of up to MAX_BLOCK_FRAC each, "all" family) the
               proposal can stay well under the budget. search.json records per proposal unused_budget_bytes (the
               byte budget minus the built config's exact size, QuantProblem.build's total_bytes) so that slack is
               visible
  dedupe       against every config scored (config hash, the gate's) and the generation's earlier proposals; a slot
               re-draws up to SLOT_TRIES times, then takes seeded tool_random draws (op "fallback", up to
               FALLBACK_DRAWS); a slot still empty leaves the generation short (counted)
Quantizer (2026-12-11, review; v2): every proposal uses the BitSpace's one quantizer (bs.q, GPTQ). tool_random_config
               draws the quantizer from the action space (rtn / gptq, + awq under dequant inference), but the archive
               keeps a config as its BitSpace state (BitSpace.from_config drops the quantizer) and children are built
               as GPTQ: an RTN / AWQ seed would rank parents by the KL of a config outside the search space and pass
               on a GPTQ projection that was never scored. So the generation-1 tool seeds and the fallback call
               tool_random_config with the action space's quantizers restricted to [bs.q] (the same solver, arguments
               and random draws otherwise); solve_allocation() default (slot 0) was already GPTQ.
Deterministic and resumable: slot i of generation g draws from random.Random(f"{seed}:archive_evo:{g}:{i}") (fallback:
"...:archive_evo_fallback:..."), and the archive it reads is replayed from the evaluation cache, so rerunning the same
command replays the same proposals and scores nothing again. (2026-12-11, review) search.json records the resume key
(ARCHIVE_VER, every module setting incl. MLP_CLASSES, --seed, --per-gen, the BitSpace quantizer and group sizes);
resuming a directory whose key differs in any of them is refused (the archive of generations 1..k would otherwise be
replayed under other settings and search.json would report the new settings for the whole trajectory). --gens and
--gpu-hours are not in the key: they only decide where the search stops.

search.json (per generation): every candidate's KL, the accepted one (the first quantization in generation 1, as the
method's gate: the lowest KL whatever it is; then the lowest of the round when below the incumbent's, so the incumbent
is always the archive's best), per candidate the operator, parents, blocks, units changed vs the first parent (all of
them, repair and fill included) and units in the edited blocks, the generation's counts (tries, invalid, duplicate,
unsolvable, fallback, short), n_evals and the charged GPU-hours. Wall / GPU-hour accounting as evo: wall.json, the
charged GPU-hours = wall clock x GPUs of generations 1.. (every generation is charged here: there is no start), --gpu-hours
stops before a generation once reached, best_gpuh.json = the incumbent of the last generation that ended within it;
best_genXX.json after each generation and best.json at the end.

    python -I edit_code/extra/search_baseline.py --run-dir <run> --gpus 0,1,2,3,4,5,6,7 --proposer archive_evo \
        --gens 5 --per-gen 8 --seed 0 --name arch_s0          (run_search.sh arch; 2026-12-12: no --gpu-hours by
                                                              default, equal evaluations and rounds)
"""
from __future__ import annotations

import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ---------------------------------------------------------------------- settings (fixed 2026-12-11, never tuned)
TOP_K = 8                          # parents: the 8 lowest-KL configs of the archive (one generation's worth)
P_CROSSOVER = 0.5                  # crossover vs block mutation
P_MUTATE_AFTER_CROSSOVER = 0.3     # a crossover child also gets a block mutation
MAX_CROSS_BLOCKS = 3               # blocks taken from the second parent: 1..3
MAX_MUT_BLOCKS = 2                 # blocks moved by a mutation: 1..2
P_TWO_LEVELS = 0.25                # a mutated block moves two levels instead of one
MIN_BLOCK_UNITS = 4                # block size drawn log-uniformly in [MIN_BLOCK_UNITS, MAX_BLOCK_FRAC x units]
MAX_BLOCK_FRAC = 0.5
BLOCK_DRAWS = 20                   # draws for one block before the proposal counts as unsolvable
SLOT_TRIES = 50                    # proposals for one slot before the random fallback
FALLBACK_DRAWS = 200               # tool_random draws for one slot before the generation is left short
MLP_CLASSES = (("gate_up",), ("down",))
ARCHIVE_VER = (f"v2 2026-12-11: GPTQ-only tool seeds / fallback; top{TOP_K} rank-weighted parents, crossover {P_CROSSOVER} (+mutation "
               f"{P_MUTATE_AFTER_CROSSOVER}), blocks {MIN_BLOCK_UNITS}..{MAX_BLOCK_FRAC} of units, repair + fill, "
               f"dedupe {SLOT_TRIES} tries then tool_random fallback; gen 1 = solver default + tool_random")
SETTINGS = {"top_k": TOP_K, "p_crossover": P_CROSSOVER, "p_mutate_after_crossover": P_MUTATE_AFTER_CROSSOVER,
            "max_cross_blocks": MAX_CROSS_BLOCKS, "max_mut_blocks": MAX_MUT_BLOCKS, "p_two_levels": P_TWO_LEVELS,
            "min_block_units": MIN_BLOCK_UNITS, "max_block_frac": MAX_BLOCK_FRAC, "block_draws": BLOCK_DRAWS,
            "slot_tries": SLOT_TRIES, "fallback_draws": FALLBACK_DRAWS, "mlp_classes": [list(c) for c in MLP_CLASSES]}


def resume_key(a, bs) -> dict:
    """(2026-12-11, review) Everything that decides the proposals, compared on resume: the version, every setting
    (read at call time, so a changed module constant is seen), --seed, --per-gen, the BitSpace quantizer and group
    sizes."""
    settings = {"top_k": TOP_K, "p_crossover": P_CROSSOVER, "p_mutate_after_crossover": P_MUTATE_AFTER_CROSSOVER,
                "max_cross_blocks": MAX_CROSS_BLOCKS, "max_mut_blocks": MAX_MUT_BLOCKS, "p_two_levels": P_TWO_LEVELS,
                "min_block_units": MIN_BLOCK_UNITS, "max_block_frac": MAX_BLOCK_FRAC, "block_draws": BLOCK_DRAWS,
                "slot_tries": SLOT_TRIES, "fallback_draws": FALLBACK_DRAWS,
                "mlp_classes": [list(c) for c in MLP_CLASSES]}
    return {"archive_ver": ARCHIVE_VER, "settings": settings, "seed": int(a.seed), "per_gen": int(a.per_gen),
            "quantizer": bs.q, "group_sizes": [int(g) for g in bs.gss]}


def finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def unit_layer(u: tuple[str, ...]) -> int:
    return int(u[0].split(".", 1)[0])


def unit_class(u: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(k.split(".", 1)[1] for k in u)


class ArchiveEvo:
    """The proposer: ask(gen, config_hash) -> proposals, tell(proposals, kls). bs: a BitSpace (levels, exact unit
    bytes, budget). seed_fn(slot, attempt, rng) -> config | None: the generation-1 proposals (the editor's tools);
    fallback_fn(rng) -> config | None: one seeded random draw (tool_random). config_hash(cfg) raises when the config is
    invalid or over the budget (QuantProblem.build: the gate's exact size)."""

    def __init__(self, bs, *, seed: int = 0, per_gen: int = 8, seed_fn=None, fallback_fn=None):
        self.bs, self.seed, self.per_gen = bs, int(seed), int(per_gen)
        self.seed_fn, self.fallback_fn = seed_fn, fallback_fn
        self.units = list(bs.units)
        self.idx = {u: {lv: i for i, lv in enumerate(bs.levels[u])} for u in self.units}
        self.archive: list[dict] = []          # {"cid", "gen", "config", "hash", "state", "kl"} of every scored config
        self.scored: set[str] = set()          # hashes of everything scored (failed evaluations included)
        classes = []
        for u in self.units:
            if unit_class(u) not in classes:
                classes.append(unit_class(u))
        fam = {"all": list(self.units),
               "attention": [u for u in self.units if unit_class(u) not in MLP_CLASSES],
               "mlp": [u for u in self.units if unit_class(u) in MLP_CLASSES]}
        for c in classes:
            fam["+".join(c)] = [u for u in self.units if unit_class(u) == c]
        self.families = {k: sorted(v, key=lambda u: (unit_layer(u), self.units.index(u))) for k, v in fam.items()
                         if len(v) >= min(MIN_BLOCK_UNITS, len(self.units))}
        self.fam_names = list(self.families)
        self.n_max = max(MIN_BLOCK_UNITS, int(MAX_BLOCK_FRAC * len(self.units)))

    # ------------------------------------------------------------------------------------------ levels and bytes
    def step(self, u, lv, d: int):
        """The level d steps from lv (clipped to the unit's level list)."""
        levels = self.bs.levels[u]
        return levels[min(max(self.idx[u][lv] + d, 0), len(levels) - 1)]

    def repair(self, st: dict, rng: random.Random, protect: set) -> dict | None:
        """evo's fit logic on exact unit bytes: lower random units outside `protect` one level until the config fits
        (units inside only when nothing outside can go down), then fill: raise random units outside `protect` one level
        while the step fits, until none does. None when no fitting config exists."""
        bs = self.bs
        ub = bs.ubytes
        tot = bs.total(st)
        while tot > bs.budget:
            down = [u for u in self.units if u not in protect and self.idx[u][st[u]] > 0]
            if not down:
                down = [u for u in self.units if self.idx[u][st[u]] > 0]
            if not down:
                return None
            u = rng.choice(down)
            new = self.step(u, st[u], -1)
            tot += ub[(u, new)] - ub[(u, st[u])]
            st[u] = new
        while True:
            slack = bs.budget - tot
            up = []
            for u in self.units:
                if u in protect:
                    continue
                i = self.idx[u][st[u]]
                lv = bs.levels[u]
                if i + 1 < len(lv) and ub[(u, lv[i + 1])] - ub[(u, st[u])] <= slack:
                    up.append(u)
            if not up:
                break
            u = rng.choice(up)
            new = self.step(u, st[u], +1)
            tot += ub[(u, new)] - ub[(u, st[u])]
            st[u] = new
        return st if bs.fits(st) else None

    # ------------------------------------------------------------------------------------------ operators
    def block(self, rng: random.Random) -> dict | None:
        """A family in a contiguous depth range, size log-uniform in [MIN_BLOCK_UNITS, n_max] (clipped to the
        family): {"family", "layers": [lo, hi], "units": [...]}."""
        for _ in range(BLOCK_DRAWS):
            fam = rng.choice(self.fam_names)
            pool = self.families[fam]
            lo_n = min(MIN_BLOCK_UNITS, len(pool))
            n = int(round(math.exp(rng.uniform(math.log(lo_n), math.log(max(lo_n, min(self.n_max, len(pool))))))))
            layers = sorted({unit_layer(u) for u in pool})
            per_layer = len(pool) / len(layers)
            span = min(len(layers), max(1, int(math.ceil(n / per_layer))))
            i = rng.randrange(len(layers) - span + 1)
            lo, hi = layers[i], layers[i + span - 1]
            units = [u for u in pool if lo <= unit_layer(u) <= hi]
            if len(units) >= lo_n:
                return {"family": fam, "layers": [lo, hi], "units": units}
        return None

    def parents(self) -> list[dict]:
        ok = sorted((e for e in self.archive if finite(e["kl"])), key=lambda e: (float(e["kl"]), e["cid"]))
        return ok[:TOP_K]

    @staticmethod
    def pick(rng: random.Random, top: list[dict], exclude=None) -> dict:
        cand = [(e, len(top) - r) for r, e in enumerate(top) if e is not exclude]
        x = rng.uniform(0, sum(w for _, w in cand))
        for e, w in cand:
            x -= w
            if x <= 0:
                return e
        return cand[-1][0]

    def mutate_blocks(self, st: dict, rng: random.Random, protect: set, desc: list) -> bool:
        for _ in range(rng.randint(1, MAX_MUT_BLOCKS)):
            b = self.block(rng)
            if b is None:
                return False
            d = rng.choice((-1, 1)) * (2 if rng.random() < P_TWO_LEVELS else 1)
            for u in b["units"]:
                st[u] = self.step(u, st[u], d)
                protect.add(u)
            desc.append({"family": b["family"], "layers": b["layers"], "n_units": len(b["units"]), "move": d})
        return True

    def child(self, rng: random.Random, top: list[dict]) -> dict | None:
        """One proposal from the archive's top: {"state", "op", "parents", "blocks", "n_block"}; None = unsolvable."""
        p1 = self.pick(rng, top)
        st, protect, desc, parents = dict(p1["state"]), set(), [], [p1["cid"]]
        if len(top) >= 2 and rng.random() < P_CROSSOVER:
            p2 = self.pick(rng, top, exclude=p1)
            parents.append(p2["cid"])
            op = "crossover"
            for _ in range(rng.randint(1, MAX_CROSS_BLOCKS)):
                b = self.block(rng)
                if b is None:
                    return None
                for u in b["units"]:
                    st[u] = p2["state"][u]
                    protect.add(u)
                desc.append({"family": b["family"], "layers": b["layers"], "n_units": len(b["units"]),
                             "from": p2["cid"]})
            if rng.random() < P_MUTATE_AFTER_CROSSOVER:
                op = "crossover+block_mutation"
                if not self.mutate_blocks(st, rng, protect, desc):
                    return None
        else:
            op = "block_mutation"
            if not self.mutate_blocks(st, rng, protect, desc):
                return None
        st = self.repair(st, rng, protect)
        if st is None:
            return None
        return {"state": st, "op": op, "parents": parents, "blocks": desc, "n_block": len(protect),
                "n_changed": sum(st[u] != p1["state"][u] for u in self.units)}

    # ------------------------------------------------------------------------------------------ one generation
    def ask(self, gen: int, config_hash) -> tuple[list[dict], dict]:
        """per_gen new proposals [{"cid", "config", "hash", "op", "parents", "blocks", "n_changed", "n_block"}] and the
        generation's counts. Generation 1 (or no finite KL in the archive yet): the editor's tools (seed_fn)."""
        top = self.parents()
        cnt = {"tries": 0, "invalid": 0, "duplicate": 0, "unsolvable": 0, "fallback": 0, "fallback_draws": 0,
               "short": 0}
        out, pending = [], set()

        def take(c, meta) -> bool:
            if c is None:
                cnt["invalid"] += 1
                return False
            try:
                h = config_hash(c)
            except Exception:  # noqa: BLE001 - not valid / over the budget (the gate's exact size)
                cnt["invalid"] += 1
                return False
            if h in self.scored or h in pending:
                cnt["duplicate"] += 1
                return False
            pending.add(h)
            out.append(dict(meta, cid=f"g{gen:02d}_c{len(out):02d}", config=c, hash=h))
            return True

        for slot in range(self.per_gen):
            rng = random.Random(f"{self.seed}:archive_evo:{gen}:{slot}")
            got = False
            for attempt in range(SLOT_TRIES):
                cnt["tries"] += 1
                if not top:
                    c = self.seed_fn(slot, attempt, rng) if self.seed_fn else None
                    meta = {"op": "solver_default" if (slot == 0 and attempt == 0) else "tool_seed",
                            "parents": [], "blocks": [], "n_changed": None, "n_block": None}
                else:
                    ch = self.child(rng, top)
                    if ch is None:
                        cnt["unsolvable"] += 1
                        continue
                    st = ch.pop("state")
                    c = self.bs.to_config(st, note=f"archive_evo {ch['op']} of {'+'.join(ch['parents'])}")
                    meta = ch
                if take(c, meta):
                    got = True
                    break
            if got:
                continue
            frng = random.Random(f"{self.seed}:archive_evo_fallback:{gen}:{slot}")
            for _ in range(FALLBACK_DRAWS if self.fallback_fn else 0):
                cnt["fallback_draws"] += 1
                if take(self.fallback_fn(frng), {"op": "fallback", "parents": [], "blocks": [], "n_changed": None,
                                                  "n_block": None}):
                    cnt["fallback"] += 1
                    got = True
                    break
            if not got:
                cnt["short"] += 1
        return out, cnt

    def tell(self, props: list[dict], kls: list) -> None:
        """Every proposal enters the archive with its KL (None / non-finite = failed: never a parent, never proposed
        again)."""
        if len(props) != len(kls):                      # (not zip(strict=True): the server's Python may be < 3.10)
            raise ValueError(f"{len(props)} proposals but {len(kls)} scores")
        for p, kl in zip(props, kls):
            self.scored.add(p["hash"])
            # (2026-12-12, review) the generation is the whole number after 'g' (g100_c00 -> 100), not two characters
            self.archive.append({"cid": p["cid"], "gen": int(p["cid"].split("_", 1)[0][1:]), "config": p["config"],
                                 "hash": p["hash"],
                                 "state": self.bs.from_config(p["config"]),
                                 "kl": float(kl) if finite(kl) else None})


# ---------------------------------------------------------------------------------------------- the search loop
def editor_tool_seeders(prob, cfg: dict, quantizer: str = "gptq", group_sizes: list | None = None):
    """(seed_fn, fallback_fn) from the editor's solver: slot 0's first attempt = solve_allocation() with its default
    arguments (the tool called with none), everything else = tool_random_config (random arguments). (2026-12-11,
    review) tool_random_config sees the action space with quantizers [quantizer] (the BitSpace's, see the module
    docstring), so every seed is a config of the search space; the problem itself is not changed.
    (2026-12-12, review) slot 0 uses the BitSpace's quantizer and lm_head "bf16" (BitSpace's configs keep the head in
    BF16; lm_head=None would pick 8 when the action space offers it), and group_sizes (the BitSpace's bs.gss) restricts
    the group sizes tool_random_config draws from, in the action space's order. On Paper A's packed space (GPTQ,
    lm_head [bf16], --evo-group-sizes all = every group size) these are the values used before, so the proposals do not
    change and ARCHIVE_VER is not bumped."""
    from types import SimpleNamespace
    from edit_code.allocation import solve_allocation
    from edit_code.extra.search_baseline import tool_random_config
    gsf = (cfg.get("solver") or {}).get("group_size_factor")
    if quantizer not in list(prob.space["quantizers"]):
        raise SystemExit(f"archive_evo: the BitSpace quantizer {quantizer!r} is not in the action space's quantizers "
                         f"{list(prob.space['quantizers'])}")
    space = dict(prob.space, quantizers=[quantizer])
    if group_sizes is not None:
        keep = {int(g) for g in group_sizes}
        space["group_sizes"] = [g for g in prob.space["group_sizes"] if int(g) in keep]
    qprob = SimpleNamespace(spec=prob.spec, tables=prob.tables, budget_gib=prob.budget_gib, space=space)

    def seed_fn(slot, attempt, rng):
        if slot == 0 and attempt == 0:
            try:
                c = solve_allocation(prob.spec, prob.tables["profile"], prob.budget_gib, quantizer=quantizer,
                                     embed="bf16", lm_head="bf16", gs_factor=gsf, action_space=prob.space)
            except Exception:  # noqa: BLE001
                return None
            c["note"] = "archive_evo seed: solve_allocation() default arguments"
            return c
        return tool_random_config(qprob, cfg, rng)

    return seed_fn, (lambda rng: tool_random_config(qprob, cfg, rng))


def search(a, *, open_run, make_problem) -> None:
    """--proposer archive_evo (search_baseline.main passes its open_run / make_problem)."""
    from edit_code.common import read_json, write_json
    from edit_code.extra._ctx import BitSpace
    from rsicore.servers import install_exit_handlers
    if a.start != "bf16":
        raise SystemExit("--proposer archive_evo starts like the method (loop.start bf16: nothing scored before "
                         f"generation 1); --start {a.start!r} is not supported")
    install_exit_handlers()
    rc, cfg = open_run(a.run_dir, a.gpus)
    out = Path(rc.run_dir) / "extra" / a.name
    old = read_json(out / "search.json")
    if old is not None and old.get("archive_ver") != ARCHIVE_VER:
        raise SystemExit(f"{a.name}/search.json was written with archive_ver {old.get('archive_ver')!r}, this code is "
                         f"{ARCHIVE_VER!r}: use another --name instead of resuming it")
    out.mkdir(parents=True, exist_ok=True)
    logf = out / "log.txt"

    def log(*x):
        msg = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(msg, flush=True)
        with open(logf, "a") as f:
            f.write(msg + "\n")

    prob = make_problem(rc, cfg, a.name, log=log)
    gss = list(prob.space["group_sizes"]) if a.evo_group_sizes == "all" else \
        [int(g) for g in a.evo_group_sizes.split(",")]
    bs = BitSpace(prob.spec, prob.space, prob.budget_gib, group_sizes=gss)
    key = resume_key(a, bs)
    if old is not None and old.get("resume_key") != key:        # (2026-12-11, review) see the module docstring
        was = old.get("resume_key") or {}
        what = sorted(k for k in set(was) | set(key) if was.get(k) != key.get(k))
        raise SystemExit(f"{a.name}/search.json was written with another resume key (differs in {', '.join(what)}: "
                         f"{ {k: was.get(k) for k in what} } vs now { {k: key.get(k) for k in what} }): use another "
                         "--name instead of resuming it")
    seed_fn, fallback_fn = editor_tool_seeders(prob, cfg, quantizer=bs.q, group_sizes=bs.gss)
    ae = ArchiveEvo(bs, seed=a.seed, per_gen=a.per_gen, seed_fn=seed_fn, fallback_fn=fallback_fn)
    log(f"[{a.name}] archive_evo {ARCHIVE_VER}; {len(ae.units)} units, levels: bits {sorted(prob.space['bits'])} x "
        f"group sizes {bs.gss} (packable ones), quantizer {bs.q}; families {ae.fam_names}; start bf16 (nothing scored "
        "before generation 1)")

    def score(items):
        """[(cid, config)] -> [(cid, art, kl)] evaluated in parallel (one GPU slot each), as evo."""
        def one(it):
            cid, c = it
            art = prob.build(c, cid)
            r = prob.evaluate(art, cid, origin="archive_evo")
            return cid, art, r["kl"]
        with ThreadPoolExecutor(max_workers=max(1, prob.n_slots)) as ex:
            return list(ex.map(one, items))

    ngpu = len([x for x in str(a.gpus).split(",") if x.strip()])
    wall_f = prob.out_dir / "wall.json"
    wall = {int(k): float(v) for k, v in (read_json(wall_f) or {}).items()}

    def gpu_hours(upto):
        return sum(v for k, v in wall.items() if 1 <= k <= upto) * ngpu / 3600

    inc = None                                           # (cid, config, art, kl): None = still the BF16 original

    def save_best(path, g):
        if inc is not None:
            write_json(path, {"config": inc[1], "kl": inc[3], "config_hash": inc[2]["config_hash"], "cid": inc[0],
                              "gen": g, "gpu_hours": round(gpu_hours(g), 3)})

    traj, n_evals, g = [], 0, 0
    for g in range(1, a.gens + 1):
        if a.gpu_hours is not None and gpu_hours(g - 1) >= a.gpu_hours:
            log(f"[{a.name}] {gpu_hours(g - 1):.2f} GPU-h charged >= {a.gpu_hours}: stopped before generation {g}")
            g -= 1
            break
        t0 = time.time()
        props, cnt = ae.ask(g, lambda c: prob.build(c, "probe")["config_hash"])
        if not props:
            log(f"[{a.name}] gen {g}: no new config proposed, stopped")
            g -= 1
            break
        res = score([(p["cid"], p["config"]) for p in props])
        # (2026-12-12, review) the budget a proposal leaves unused (exact bytes; see repair() in the module docstring)
        budget_bytes = int(math.floor(float(prob.budget_gib) * 2 ** 30))
        unused = {cid: (budget_bytes - int(art["total_bytes"]) if isinstance(art, dict) and
                        art.get("total_bytes") is not None else None) for cid, art, _ in res}
        n_evals += len(res)
        kls = [kl for _, _, kl in res]
        ae.tell(props, kls)
        ok = [r for r in res if finite(r[2])]
        best = min(ok, key=lambda r: (float(r[2]), r[0])) if ok else None
        first = inc is None
        acc = best is not None and (first or float(best[2]) < float(inc[3]))
        if acc:
            inc = (best[0], dict((p["cid"], p["config"]) for p in props)[best[0]], best[1], float(best[2]))
        if g not in wall:
            wall[g] = round(time.time() - t0, 1)
            write_json(wall_f, {str(k): v for k, v in sorted(wall.items())})
        row = {"gen": g, "candidates": {cid: kl for cid, _, kl in res}, "accepted": best[0] if acc else None,
               **({"first_quantization": True} if first else {}),
               "incumbent_kl": None if inc is None else inc[3], "n_evals": n_evals, "gpu_hours": round(gpu_hours(g), 3),
               "proposals": {p["cid"]: dict({k: p[k] for k in ("op", "parents", "blocks", "n_changed", "n_block")},
                                            unused_budget_bytes=unused.get(p["cid"]))
                             for p in props},
               "counts": cnt}
        traj.append(row)
        ops = {}
        for p in props:
            ops[p["op"]] = ops.get(p["op"], 0) + 1
        log(f"[{a.name}] gen {g}: {len(props)} proposals {ops}, counts {cnt}; best {None if best is None else best[0]} "
            f"KL {None if best is None else best[2]} -> incumbent KL {None if inc is None else inc[3]}"
            + (" (new)" if acc else " (kept)") + f"; {gpu_hours(g):.2f} GPU-h")
        write_json(prob.out_dir / "search.json", {"proposer": "archive_evo", "archive_ver": ARCHIVE_VER,
                                                  "resume_key": key, "settings": key["settings"], "start": "bf16",
                                                  "seed": a.seed,
                                                  "per_gen": a.per_gen, "budget_gib": prob.budget_gib,
                                                  "n_gpus": ngpu, "gpu_hours_budget": a.gpu_hours,
                                                  "trajectory": traj})
        save_best(prob.out_dir / f"best_gen{g:02d}.json", g)
        if a.gpu_hours is not None and gpu_hours(g) <= a.gpu_hours:
            save_best(prob.out_dir / "best_gpuh.json", g)
    save_best(prob.out_dir / "best.json", g)
    log(f"[{a.name}] done: {n_evals} KL evaluations, final KL {None if inc is None else inc[3]}; config "
        f"{prob.out_dir / 'best.json'}")
