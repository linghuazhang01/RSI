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
seven of the first generation are the sampler's random start-up trials. Many argument sets solve to the same config, so
each distinct config enters the study as a COMPLETE observation at most once: the trial sent to the GPUs is told its
(finite) KL; the first proposal that solves to a config scored outside the study (the start config, registered by
search_baseline.py in `known`) is told that known KL; every later duplicate (a config scored before, or a twin within the
generation) is told as FAIL and replaced at once (CPU only). TPE ignores FAIL trials entirely (TPESampler._sample reads
COMPLETE, PRUNED and RUNNING trials only), so the sampler's model is exactly TPE over the distinct evaluated configs and
n_startup_trials counts real observations only. Duplicates therefore do not steer the sampler away from a plateau: what
gets a stuck slot moving is the random fill. If a slot gets no new config after FILL_AFTER consecutive proposals, it is
filled from a seeded uniform draw over the same search space; a draw is solved and hashed first and retried (at most
FILL_DRAWS) until its config is solvable and new, and only that accepted draw enters the study (enqueue_trial + ask), so
the sampler learns from its score like any other trial; counts() reports these as random_fill. A proposal the knapsack
cannot solve is told as FAIL. So every generation sends per_gen new configs to the GPUs. Resuming replays the same
trials: the sampler and the fill draws are seeded and the scores come from the evaluation cache.

Note (2026-12-08): the duplicate handling above was changed AFTER the first server results of this baseline were seen.
Before, every duplicate was told its known KL as a COMPLETE trial; when the best config sat on a large plateau of argument
sets solving to it (about a third of random argument sets solve to the uniform start), TPE piled best-valued observations
onto it and proposed only duplicates: seeds 0 and 1 stopped after two generations (13 and 12 evaluations instead of
41), seed 2 finished 5 x 8. Now duplicates are ignored by the sampler (FAIL) and a stuck slot is filled at random. The
search space, the sampler and its settings, the first (CENTER) trial and the per-generation size are unchanged; those
runs are kept under tpe_s*, the new ones go to tpe2_s* (run_search.sh tpe).
"""
from __future__ import annotations

import math
import random

PROXIES = ["hessian", "profile", "hessian_norm"]
MIN_BITS, MAX_BITS, MIN_GS = [2, 3, 4], [4, 8, 16], [32, 64, 128]
LOG2_W = 2.0                       # weights in [2 ** -2, 2 ** 2]
DEPTH = 2.0
FILL_AFTER = 16                    # (2026-12-08) sampler proposals for one slot before it is filled at random
FILL_DRAWS = 200                   # random draws for one slot before the generation is left short
DEDUPE = f"v2: one observation per config, later duplicates ignored (FAIL), random fill after {FILL_AFTER} asks"


def finite(x) -> bool:
    """A usable KL: a real number, not None / NaN / inf."""
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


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
        self.seed = int(seed)
        self.fill_after = FILL_AFTER
        self.known: dict[str, float] = {}                   # config hash -> KL (scored)
        self.observed: set[str] = set()                     # config hashes with a COMPLETE trial in the study
        self.n_asked = self.n_dup = self.n_failed = self.n_told_known = self.n_fill = self.n_fill_draws = 0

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

    def random_params(self) -> dict:
        """One uniform draw over the search space of suggest(), seeded from the run seed and a counter (replays)."""
        rng = random.Random(f"{self.seed}:solver_tpe_fill:{self.n_fill_draws}")
        self.n_fill_draws += 1
        p = {"proxy": rng.choice(PROXIES), "min_bits": rng.choice(MIN_BITS), "max_bits": rng.choice(MAX_BITS),
             "min_gs": rng.choice(MIN_GS), "gs_source": rng.choice(self.gs_sources)}
        if p["gs_source"] == "factor":
            p["r64"] = rng.uniform(0.5, 1.0)
            p["r32_q"] = rng.uniform(0.5, 1.0)
        for c in self.free:
            p[self.wname(c)] = rng.uniform(-LOG2_W, LOG2_W)
        p["depth_a"] = rng.uniform(-DEPTH, DEPTH)
        p["depth_b"] = rng.uniform(-DEPTH, DEPTH)
        return p

    # ---------------------------------------------------------------------------------------------- one generation
    def _propose(self, trial, config_hash, pending: dict, out: list) -> bool:
        """Suggest, solve and file one sampler trial; True when it is a new config (appended to out). Every other trial
        is finished here (COMPLETE once for a config scored outside the study, FAIL otherwise), none stays RUNNING."""
        St = self.optuna.trial.TrialState
        try:
            p = self.suggest(trial)
            c = self.config(p)
            h = config_hash(c)
        except Exception:  # noqa: BLE001 - the knapsack has no solution for these arguments / config not valid
            self.study.tell(trial, state=St.FAIL)
            self.n_failed += 1
            return False
        if h in self.known and h not in self.observed and finite(self.known[h]):
            self.study.tell(trial, float(self.known[h]))     # scored outside the study (the start): observed once
            self.observed.add(h)
            self.n_told_known += 1
        elif h in self.known or h in pending:               # a later duplicate: ignored by the sampler
            self.study.tell(trial, state=St.FAIL)
            self.n_dup += 1
        else:
            pending[h] = {"trial": trial, "params": p, "config": c, "hash": h}
            out.append(pending[h])
            return True
        return False

    def _fill(self, config_hash, pending: dict, out: list) -> bool:
        """One random draw for a stuck slot: solved and hashed first; only a solvable new config enters the study."""
        p = self.random_params()
        try:
            c = self.config(p)
            h = config_hash(c)
        except Exception:  # noqa: BLE001 - no solution / not valid: draw again, the study is not touched
            return False
        if h in self.known or h in pending:
            return False
        self.study.enqueue_trial(p, user_attrs={"random_fill": True})
        trial = self.study.ask()
        self.n_asked += 1
        assert trial.user_attrs.get("random_fill"), "the enqueued random draw was not the trial asked"
        q = self.suggest(trial)                              # registers the fixed values with the trial
        assert q == p, (q, p)
        pending[h] = {"trial": trial, "params": p, "config": c, "hash": h}
        out.append(pending[h])
        self.n_fill += 1
        return True

    def ask(self, config_hash) -> list[dict]:
        """per_gen proposals with configs not scored before: [{"trial", "params", "config", "hash"}]. config_hash(cfg)
        -> the hash, raising when the config is invalid or over the budget. A slot that gets no new config from
        fill_after sampler proposals is filled by a seeded uniform draw (enqueued, so the sampler sees it); fewer than
        per_gen only when FILL_DRAWS random draws in a row are scored or unsolvable."""
        if int(self.fill_after) < 1:
            raise ValueError("fill_after must be >= 1")
        out, pending = [], {}
        for _ in range(self.per_gen):
            got = False
            for _ in range(int(self.fill_after)):
                trial = self.study.ask()
                self.n_asked += 1
                if self._propose(trial, config_hash, pending, out):
                    got = True
                    break
            for _ in range(0 if got else FILL_DRAWS):
                if self._fill(config_hash, pending, out):
                    break
        return out

    def tell(self, proposals: list[dict], kls: list) -> None:
        """The KL of each proposal of ask(); None or a non-finite value = the evaluation failed (FAIL, not remembered,
        so the config can be proposed again)."""
        St = self.optuna.trial.TrialState
        if len(proposals) != len(kls):                       # (not zip(strict=True): the server's Python may be < 3.10)
            raise ValueError(f"{len(proposals)} proposals but {len(kls)} scores")
        for pr, kl in zip(proposals, kls):
            if finite(kl):
                self.study.tell(pr["trial"], float(kl))
                self.known[pr["hash"]] = float(kl)
                self.observed.add(pr["hash"])
            else:
                self.study.tell(pr["trial"], state=St.FAIL)

    def counts(self) -> dict:
        """asked: trials asked from the study (accepted random fills included); already_scored: sampler duplicates
        told as FAIL; known_told: configs scored outside the study told once as COMPLETE; unsolvable: sampler proposals
        without a solution (FAIL); random_fill: slots filled by a random draw; fill_draws: random draws made (rejected
        ones never enter the study)."""
        return {"asked": self.n_asked, "already_scored": self.n_dup, "known_told": self.n_told_known,
                "unsolvable": self.n_failed, "random_fill": self.n_fill, "fill_draws": self.n_fill_draws}
