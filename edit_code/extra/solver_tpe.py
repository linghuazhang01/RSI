"""Solver-TPE (2026-12-08): a standard sample-efficient optimizer (Optuna's TPE sampler) tunes the arguments of the
measurement-only knapsack (allocators.allocate, the allocator of the tuned grid B4(c)) with the KL feedback of the
search loop: 5 generations x 8 configs = 40 full evaluations, like the method's 5 x 8 sessions. No model in the loop.

What it controls for: the method against a no-model optimizer that has the same measurement tables, the same number of
full evaluations and the same five rounds of feedback (tool_random has the tables and the evaluations but learns nothing
between rounds; the tuned grid has no feedback at all).

The search space is fixed here, before any result of this baseline was seen. It contains every cell of the B4(c) grid
(3 bit sets x 3 proxies x 3 group-size sets on the measured table) and adds weights; nothing in it names a layer.
  proxy      hessian | profile | hessian_norm                       (allocators.make_damage)
  min_bits   2 | 3 | 4      max_bits  4 | 8 | 16   -> the action space's bit widths in [min_bits, max_bits]
  min_gs     32 | 64 | 128                         -> the action space's group sizes >= min_gs
  gs_source  measured | factor   measured: the damage of g32 / g64 from the full measured table (extra/tables/
             hessian_full.json, what B4(c) uses; only when the run has it). factor: the g128 table (the one the editor
             gets) x a factor per group size, r64 = factor[64] in [0.5, 1], r32 = factor[32] = r64 x q, q in [0.5, 1]
  w_<class>  log2 of a weight in [1/4, 4] (tool_random's range) for each class of knapsack units (group names, tied
             pairs as one class); the last class is fixed at 1 (the knapsack is invariant to a common factor)
  depth_a, depth_b   a smooth weight over depth: 2 ** (a x + b x^2), x = layer / (L - 1) - 1/2, both in [-2, 2]
The quantizer is GPTQ (as in B1-B4); embed and lm_head stay BF16.

Sampler: optuna.samplers.TPESampler(seed, multivariate=True, group=True, constant_liar=True, n_startup_trials=8), the
library's documented settings for batches; everything else is its default. The first trial is the solver's default
(CENTER: profile proxy, every bit width and group size, the configured group-size factors, all weights 1), the other
seven of the first generation are the sampler's random start-up trials. A proposal whose config was already scored is
told its known KL at once and replaced (CPU only), so every generation sends per_gen new configs to the GPUs; a proposal
the knapsack cannot solve is told as failed. Resuming replays the same trials: the sampler is seeded and the scores come
from the evaluation cache.
"""
from __future__ import annotations

PROXIES = ["hessian", "profile", "hessian_norm"]
MIN_BITS, MAX_BITS, MIN_GS = [2, 3, 4], [4, 8, 16], [32, 64, 128]
LOG2_W = 2.0                       # weights in [2 ** -2, 2 ** 2]
DEPTH = 2.0
MAX_ASKS_PER_SLOT = 50             # proposals drawn for one slot before the generation is left short


def unit_classes(spec, packed: bool) -> list[tuple[str, ...]]:
    """The classes of knapsack units in first-seen order: the group names of a unit, e.g. ('qk', 'v') or ('down',)."""
    from edit_code.allocation import _units
    out = []
    for u in _units(spec, packed):
        c = tuple(k.split(".", 1)[1] for k in u)
        if c not in out:
            out.append(c)
    return out


class SolverTPE:
    def __init__(self, spec, space: dict, budget_gib: float, tables: dict, *, hfull_rows=None, seed: int = 0,
                 per_gen: int = 8, gs_factor: dict | None = None):
        import optuna
        from edit_code.extra import allocators as A
        self.A, self.optuna = A, optuna
        self.spec, self.space, self.budget = spec, space, float(budget_gib)
        self.prof = A.profile_lookup(tables.get("profile") or [])
        self.h128 = {k: v for k, v in A.herr_lookup(tables.get("hessian") or []).items() if k[2] == 128}
        if not self.prof or not self.h128:
            raise SystemExit("solver_tpe needs the run's profile table and g128 Hessian table (prep/diagnostics)")
        self.hfull = A.herr_lookup(hfull_rows) if hfull_rows else None
        self.gs_sources = (["measured"] if self.hfull else []) + ["factor"]
        self.classes = unit_classes(spec, bool(space.get("packed")))
        self.free = self.classes[:-1]                       # the last class has weight 1
        self.layers = max(1, int(spec.num_layers))
        f = dict(A.PILOT_GS_FACTOR, **{int(k): float(v) for k, v in (gs_factor or {}).items()})
        self.center = {"proxy": "profile", "min_bits": MIN_BITS[0], "max_bits": MAX_BITS[-1], "min_gs": MIN_GS[0],
                       "gs_source": "factor", "r64": min(1.0, max(0.5, f[64] / f[128])),
                       "r32_q": min(1.0, max(0.5, f[32] / f[64])), "depth_a": 0.0, "depth_b": 0.0,
                       **{self.wname(c): 0.0 for c in self.free}}
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=int(seed), multivariate=True, group=True, constant_liar=True,
                                             n_startup_trials=int(per_gen))
        self.study = optuna.create_study(direction="minimize", sampler=sampler)
        self.study.enqueue_trial(self.center)
        self.per_gen = int(per_gen)
        self.known: dict[str, float] = {}                   # config hash -> KL (scored)
        self.n_asked = self.n_dup = self.n_failed = 0

    @staticmethod
    def wname(cls: tuple[str, ...]) -> str:
        return "w_" + "+".join(cls)

    # ---------------------------------------------------------------------------------------------- one proposal
    def suggest(self, trial) -> dict:
        p = {"proxy": trial.suggest_categorical("proxy", PROXIES),
             "min_bits": trial.suggest_categorical("min_bits", MIN_BITS),
             "max_bits": trial.suggest_categorical("max_bits", MAX_BITS),
             "min_gs": trial.suggest_categorical("min_gs", MIN_GS),
             "gs_source": trial.suggest_categorical("gs_source", self.gs_sources)}
        if p["gs_source"] == "factor":
            p["r64"] = trial.suggest_float("r64", 0.5, 1.0)
            p["r32_q"] = trial.suggest_float("r32_q", 0.5, 1.0)
        for c in self.free:
            p[self.wname(c)] = trial.suggest_float(self.wname(c), -LOG2_W, LOG2_W)
        p["depth_a"] = trial.suggest_float("depth_a", -DEPTH, DEPTH)
        p["depth_b"] = trial.suggest_float("depth_b", -DEPTH, DEPTH)
        return p

    def weight(self, p: dict, key: str) -> float:
        layer, name = key.split(".", 1)
        w = 0.0
        for c in self.free:
            if name in c:
                w = float(p[self.wname(c)])
        x = int(layer) / max(1, self.layers - 1) - 0.5
        return 2.0 ** (w + float(p["depth_a"]) * x + float(p["depth_b"]) * x * x)

    def config(self, p: dict) -> dict:
        """The knapsack's config for one set of arguments (ValueError when it has no solution)."""
        A = self.A
        if p["gs_source"] == "measured":
            base = A.make_damage(p["proxy"], self.hfull, self.prof)
        else:
            r64 = float(p["r64"])
            base = A.make_damage(p["proxy"], self.h128, self.prof,
                                 gs_factor={128: 1.0, 64: r64, 32: r64 * float(p["r32_q"])})

        def dmg(key, b, g):
            d = base(key, b, g)
            return None if d is None else d * self.weight(p, key)
        bits = [b for b in self.space["bits"] if p["min_bits"] <= b <= p["max_bits"]]
        gss = [g for g in self.space["group_sizes"] if g >= p["min_gs"]]
        if not bits or not gss:
            raise ValueError("no allowed bit width / group size")
        show = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()}
        return A.allocate(self.spec, self.space, self.budget, dmg, bits=bits, group_sizes=gss, note=f"solver_tpe {show}")

    # ---------------------------------------------------------------------------------------------- one generation
    def ask(self, config_hash) -> list[dict]:
        """per_gen proposals with configs not scored before: [{"trial", "params", "config", "hash"}]. config_hash(cfg)
        -> the hash, raising when the config is invalid or over the budget. Fewer than per_gen only when the sampler
        keeps returning scored or unsolvable proposals."""
        St = self.optuna.trial.TrialState
        out, pending = [], {}
        for _ in range(self.per_gen * MAX_ASKS_PER_SLOT):
            if len(out) >= self.per_gen:
                break
            trial = self.study.ask()
            self.n_asked += 1
            p = self.suggest(trial)
            try:
                c = self.config(p)
                h = config_hash(c)
            except Exception:  # noqa: BLE001 - the knapsack has no solution for these arguments / config not valid
                self.study.tell(trial, state=St.FAIL)
                self.n_failed += 1
                continue
            if h in self.known:                              # scored before: its KL is known without a GPU
                self.study.tell(trial, self.known[h])
                self.n_dup += 1
            elif h in pending:                               # the same config twice in this generation
                pending[h]["twins"].append(trial)
                self.n_dup += 1
            else:
                pending[h] = {"trial": trial, "params": p, "config": c, "hash": h, "twins": []}
                out.append(pending[h])
        return out

    def tell(self, proposals: list[dict], kls: list) -> None:
        """The KL of each proposal of ask() (None = the evaluation failed)."""
        St = self.optuna.trial.TrialState
        for pr, kl in zip(proposals, kls):
            for t in [pr["trial"]] + pr["twins"]:
                if kl is None:
                    self.study.tell(t, state=St.FAIL)
                else:
                    self.study.tell(t, float(kl))
            if kl is not None:
                self.known[pr["hash"]] = float(kl)

    def counts(self) -> dict:
        return {"asked": self.n_asked, "already_scored": self.n_dup, "unsolvable": self.n_failed}
