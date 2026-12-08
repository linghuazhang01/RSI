"""CPU tests of the Solver-TPE search baseline (edit_code/extra/solver_tpe.py, 2026-12-08): the search space contains
the tuned grid's cells, every proposal fits the budget, scored configs are not sent again, and a seeded search replays.
Dedupe v2 (2026-12-08): one COMPLETE observation per config, later duplicates ignored, random fill of a slot that gets no
new config (the server's collapse on the start config's plateau is reproduced in test_plateau_...). Duplicates are
told as FAIL (TPE ignores them), so the study holds exactly the distinct scored configs.
Needs optuna (skipped without it).

Run:  python -m pytest edit_code/tests/test_solver_tpe.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
pytest.importorskip("optuna")

from edit_code.extra import allocators as A  # noqa: E402
from edit_code.extra.solver_tpe import SolverTPE, unit_classes  # noqa: E402
from edit_code.quant import schema, sizes  # noqa: E402
from edit_code.quant.spec import synthetic_spec  # noqa: E402

SPACE = dict(schema.DEFAULT_ACTION_SPACE, packed=True, quantizers=["rtn", "gptq"], embed=["bf16"], lm_head=["bf16"])
SPEC = synthetic_spec()
GROUPS = SPEC.groups()


def uniform(bits):
    return {"default": {"bits": bits, "group_size": 128, "quantizer": "gptq"}, "groups": {}, "embed": "bf16",
            "lm_head": "bf16"}


def gib(cfg) -> float:
    return sizes.config_bytes(schema.normalize(cfg, SPEC, SPACE), SPEC)["gib"]


BUDGET = gib(uniform(4))


def herr(key, b, g):
    n = sum(m.shape[0] * m.shape[1] for m in GROUPS[key])
    return n * 4.0 ** -b * (1 + 0.5 * g / 128) * (1 + int(key.split(".")[0]) / 8)


def tables(full=False):
    gss = (32, 64, 128) if full else (128,)
    hrows = [{"key": k, "bits": b, "group_size": g, "quantizer": "gptq", "herr_per_token": herr(k, b, g)}
             for k in GROUPS for b in (2, 3, 4, 8) for g in gss]
    prows = [{"key": k, "bits": b, "group_size": 128, "dkl_mean": 3 * herr(k, b, 128) ** 0.9}
             for k in GROUPS for b in (2, 3, 4, 8)]
    return {"profile": prows, "hessian": [r for r in hrows if r["group_size"] == 128]}, (hrows if full else None)


def make(seed=0, full=True, per_gen=8):
    t, hf = tables(full)
    return SolverTPE(SPEC, SPACE, BUDGET, t, hfull_rows=hf, seed=seed, per_gen=per_gen)


def config_hash(cfg) -> str:
    norm = schema.normalize(cfg, SPEC, SPACE)
    assert sizes.config_bytes(norm, SPEC)["gib"] <= BUDGET + 1e-9
    return repr(sorted((k, tuple(sorted(v.items()))) for k, v in norm["groups"].items()))


def fake_kl(cfg) -> float:
    """A deterministic score: the Hessian damage of the config (so better arguments exist and can be found)."""
    norm = schema.normalize(cfg, SPEC, SPACE)
    return sum(0.0 if int(s["bits"]) >= 16 else herr(k, int(s["bits"]), int(s["group_size"]))
               for k, s in norm["groups"].items())


def run(seed, gens=5):
    t = make(seed)
    hist = []
    for _ in range(gens):
        props = t.ask(config_hash)
        kls = [fake_kl(p["config"]) for p in props]
        t.tell(props, kls)
        hist.append([(p["hash"], k) for p, k in zip(props, kls)])
    return t, hist


def test_unit_classes_tie_the_pairs():
    cl = unit_classes(SPEC, True)
    names = {n for c in cl for n in c}
    assert names == {k.split(".", 1)[1] for k in GROUPS}
    assert len(cl) < len(names) or not any(f"0.{a}" in GROUPS and f"0.{b}" in GROUPS
                                           for a, b in (("qk", "v"), ("gdn_qkv", "gdn_z")))


def test_space_contains_the_tuned_grid_cells():
    """Weights 1 + measured table = exactly the B4(c) grid cell with the same proxy, bit set and group-size set."""
    t = make()
    _, hf = tables(True)
    hfull, prof = A.herr_lookup(hf), A.profile_lookup(tables(True)[0]["profile"])
    for proxy in ("hessian", "profile", "hessian_norm"):
        for lo, hi, bits in ((3, 4, [3, 4]), (3, 8, [3, 4, 8]), (2, 8, [2, 3, 4, 8])):
            for mg, gss in ((128, [128]), (64, [64, 128]), (32, [32, 64, 128])):
                p = dict(t.center, proxy=proxy, min_bits=lo, max_bits=hi, min_gs=mg, gs_source="measured")
                want = A.allocate(SPEC, SPACE, BUDGET, A.make_damage(proxy, hfull, prof), bits=bits, group_sizes=gss)
                assert config_hash(t.config(p)) == config_hash(want), (proxy, bits, gss)


def test_generations_send_new_configs_within_budget():
    t, hist = run(0)
    assert [len(h) for h in hist] == [8] * 5
    hashes = [h for gen in hist for h, _ in gen]
    assert len(set(hashes)) == 40                      # config_hash also checked the budget of each
    assert t.counts()["asked"] >= 40


def test_first_trial_is_the_solver_default():
    t = make()
    props = t.ask(config_hash)
    assert {k: props[0]["params"][k] for k in t.center} == t.center


def test_seeded_search_replays_and_seeds_differ():
    _, a = run(3)
    _, b = run(3)
    _, c = run(4)
    assert a == b
    assert a != c


def test_scored_config_is_told_without_a_new_evaluation():
    t = make()
    props = t.ask(config_hash)
    t.tell(props, [fake_kl(p["config"]) for p in props])
    n = len(t.study.trials)
    t.study.enqueue_trial(t.center)                    # the first trial again: its config is already scored
    more = t.ask(config_hash)
    assert props[0]["hash"] not in {p["hash"] for p in more}
    assert t.counts()["already_scored"] >= 1
    # (2026-12-08, dedupe v2) the duplicate is told as FAIL (ignored by TPE), not as a second COMPLETE observation
    St = t.optuna.trial.TrialState
    dup = t.study.trials[n]                            # the enqueued CENTER again
    assert dup.params == {k: t.center[k] for k in dup.params} and dup.state == St.FAIL and dup.value is None
    assert sum(x.state == St.COMPLETE and x.value == t.known[props[0]["hash"]] for x in t.study.trials) == 1


def test_feedback_is_used():
    """The scores told to the sampler steer it: the same seeds are run twice, once told the score and once told its
    negative. From generation 2 on, the mean TRUE score of what is proposed must be lower when the true score was told.
    A sampler that ignores tell() shows no difference. (2026-12-08: replaces a comparison of the best of generations
    2-5 with the best of generation 1, which a blind sampler passes most of the time just by drawing more trials.)"""
    def later_mean(seed, sign):
        t = make(seed)
        vals = []
        for g in range(5):
            props = t.ask(config_hash)
            true = [fake_kl(p["config"]) for p in props]
            t.tell(props, [sign * k for k in true])
            if g:
                vals += true
        return sum(vals) / len(vals)
    plus = [later_mean(seed, 1.0) for seed in range(4)]
    minus = [later_mean(seed, -1.0) for seed in range(4)]
    assert sum(plus) < sum(minus), (plus, minus)
    assert sum(a < b for a, b in zip(plus, minus)) >= 3, (plus, minus)


def test_factor_only_without_the_full_table():
    t = make(full=False)
    assert t.gs_sources == ["factor"]
    props = t.ask(config_hash)
    assert len(props) == 8 and all(p["params"]["gs_source"] == "factor" for p in props)


def test_failed_evaluation_is_not_remembered():
    t = make()
    props = t.ask(config_hash)
    t.tell(props, [None] + [fake_kl(p["config"]) for p in props[1:]])
    assert props[0]["hash"] not in t.known and props[1]["hash"] in t.known


class FakeProblem:
    """What search_baseline.main uses of a QuantProblem, scored by fake_kl (no GPU, no server)."""
    n_slots = 2

    def __init__(self, out_dir, full=True):
        self.spec, self.space, self.budget_gib, self.out_dir = SPEC, SPACE, BUDGET, Path(out_dir)
        self.tables, self.hfull = tables(full)
        self.n_scored = 0
        self.cache = {}

    def build(self, c, cid):
        return {"config_hash": config_hash(c), "config": c}

    def evaluate(self, art, cid, origin="candidate"):
        h = art["config_hash"]
        if h not in self.cache:
            self.n_scored += 1
            self.cache[h] = fake_kl(art["config"])
        return {"kl": self.cache[h]}


def run_main(tmp_path, monkeypatch, prob, *extra):
    import json
    from types import SimpleNamespace
    from edit_code.extra import search_baseline as SB
    run = tmp_path / "run"
    (run / "extra" / "tables").mkdir(parents=True, exist_ok=True)
    (run / "extra" / "t").mkdir(parents=True, exist_ok=True)
    if prob.hfull:
        (run / "extra" / "tables" / "hessian_full.json").write_text(json.dumps(prob.hfull))
    monkeypatch.setattr(SB, "open_run", lambda run_dir, gpus: (SimpleNamespace(run_dir=str(run)), {}))
    monkeypatch.setattr(SB, "make_problem", lambda rc, cfg, name, log=print: prob)
    import rsicore.servers as RS
    monkeypatch.setattr(RS, "install_exit_handlers", lambda: None)
    SB.main(["--run-dir", str(run), "--gpus", "0,1", "--name", "t", "--proposer", "solver_tpe", "--seed", "0",
             *extra])
    return json.loads((prob.out_dir / "search.json").read_text())


def test_main_loop_five_generations(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / "eval"))
    prob = FakeProblem(tmp_path / "run" / "extra" / "t")
    sj = run_main(tmp_path, monkeypatch, prob)
    traj = sj["trajectory"]
    assert [r["n_evals"] for r in traj] == [1, 9, 17, 25, 33, 41]
    assert prob.n_scored == 41
    assert all(len(r["arguments"]) == 8 and "gpu_hours" in r for r in traj[1:])
    assert sj["dedupe"].startswith("v2")                      # (2026-12-08) tells the runs apart from tpe_s*
    assert {"asked", "already_scored", "unsolvable", "random_fill"} <= set(traj[-1]["sampler"])
    assert traj[-1]["incumbent_kl"] <= traj[0]["incumbent_kl"]
    assert (prob.out_dir / "best_gen05.json").exists() and (prob.out_dir / "wall.json").exists()
    # a rerun replays the same trials from the cache: nothing is scored again
    sj2 = run_main(tmp_path, monkeypatch, prob)
    assert prob.n_scored == 41
    assert [r["candidates"] for r in sj2["trajectory"]] == [r["candidates"] for r in traj]


def test_main_loop_stops_at_the_gpu_hours(tmp_path, monkeypatch):
    import json
    sys.path.insert(0, str(REPO / "eval"))
    prob = FakeProblem(tmp_path / "run" / "extra" / "t")
    prob.out_dir.mkdir(parents=True, exist_ok=True)
    # 2 GPUs: generation 1 took 20 h, generation 2 took 6 h -> 40 and 52 GPU-h charged
    (prob.out_dir / "wall.json").write_text(json.dumps({"1": 72000, "2": 21600}))
    sj = run_main(tmp_path, monkeypatch, prob, "--gpu-hours", "48")
    traj = sj["trajectory"]
    assert [r["gen"] for r in traj] == [0, 1, 2]            # generation 3 is not started
    assert traj[1]["gpu_hours"] == 40.0 and traj[2]["gpu_hours"] == 52.0
    best = json.loads((prob.out_dir / "best_gpuh.json").read_text())
    assert best["kl"] == traj[1]["incumbent_kl"]            # the last generation that ended within 48 GPU-h


# ---------------------------------------------------------------------------------- (2026-12-08) dedupe v2
from edit_code.extra import solver_tpe as STPE  # noqa: E402


def plateau_run(seed=0, gens=5):
    """The server's collapse: most argument sets solve to the start config (here ~8/9 of the space), and the start is
    the best config known (KL 0), registered in `known` as search_baseline.py does. Outside the plateau the score has
    structure (1 + the Hessian damage)."""
    t = make(seed)
    start = uniform(4)
    h0 = config_hash(start)
    real = t.config
    t.config = lambda p: start if (p["proxy"] != "hessian" or p["min_bits"] != 2) else real(p)
    t.known[h0] = 0.0
    hist = []
    for _ in range(gens):
        props = t.ask(config_hash)
        kls = [1.0 + fake_kl(p["config"]) for p in props]
        t.tell(props, kls)
        hist.append([(p["hash"], k) for p, k in zip(props, kls)])
    return t, hist, h0


def check_params(t, p):
    """r64 / r32_q present iff gs_source == factor, and every parameter inside its domain."""
    assert p["proxy"] in STPE.PROXIES and p["min_bits"] in STPE.MIN_BITS and p["max_bits"] in STPE.MAX_BITS
    assert p["min_gs"] in STPE.MIN_GS and p["gs_source"] in t.gs_sources
    assert (("r64" in p) and ("r32_q" in p)) == (p["gs_source"] == "factor")
    if p["gs_source"] == "factor":
        assert 0.5 <= p["r64"] <= 1.0 and 0.5 <= p["r32_q"] <= 1.0
    for c in t.free:
        assert -STPE.LOG2_W <= p[t.wname(c)] <= STPE.LOG2_W
    assert -STPE.DEPTH <= p["depth_a"] <= STPE.DEPTH and -STPE.DEPTH <= p["depth_b"] <= STPE.DEPTH
    assert set(p) == {"proxy", "min_bits", "max_bits", "min_gs", "gs_source", "depth_a", "depth_b",
                      *(t.wname(c) for c in t.free), *(("r64", "r32_q") if p["gs_source"] == "factor" else ())}


def test_plateau_of_the_best_config_does_not_stop_the_search(capsys):
    """Before dedupe v2 the duplicates of the start were told KL 0 as COMPLETE trials and TPE proposed only duplicates
    (generations came back short or empty). Now: 5 x 8 new configs, one observation per config, duplicates FAIL, and
    stuck slots are filled by random draws (triggered here by duplicates, not by unsolvable arguments)."""
    t, hist, h0 = plateau_run(0)
    assert [len(h) for h in hist] == [8] * 5
    hashes = [h for gen in hist for h, _ in gen]
    assert len(set(hashes)) == 40 and h0 not in hashes
    St = t.optuna.trial.TrialState
    trials = t.study.trials
    assert not [x for x in trials if x.state == St.PRUNED]
    assert not [x for x in trials if x.state in (St.RUNNING, St.WAITING)]
    complete = [x for x in trials if x.state == St.COMPLETE]
    assert sum(x.value == 0.0 for x in complete) == 1         # the start: exactly one COMPLETE observation
    assert len(complete) == len(set(hashes)) + 1              # one per distinct scored config (+ the start)
    c = t.counts()
    assert c["known_told"] == 1 and c["unsolvable"] == 0       # nothing unsolvable here: every fill is from duplicates
    assert c["already_scored"] == sum(x.state == St.FAIL for x in trials) > 0
    assert c["random_fill"] > 0
    filled = [x for x in complete if x.user_attrs.get("random_fill")]
    assert len(filled) == c["random_fill"]
    for x in filled:
        check_params(t, x.params)
    with capsys.disabled():
        print(f"\n[plateau seed 0] counts {c}")


def test_startup_counts_only_real_observations():
    """Duplicates in generation 1 do not count toward n_startup_trials: at the end of generation 1 the study holds 8
    COMPLETE new configs (+ the start, if it was hit) and only FAIL besides."""
    t, hist, h0 = plateau_run(1, gens=1)
    St = t.optuna.trial.TrialState
    trials = t.study.trials
    assert t.counts()["already_scored"] > 0                   # there were duplicates in generation 1
    complete = [x for x in trials if x.state == St.COMPLETE]
    assert len(complete) == 8 + t.counts()["known_told"]
    assert all(x.state in (St.COMPLETE, St.FAIL) for x in trials)


def fixed_config_solver(monkeypatch, per_gen=2, draws=5):
    """Every argument set (sampler or random draw) solves to the same config X."""
    monkeypatch.setattr(STPE, "FILL_DRAWS", draws)
    t = make(per_gen=per_gen)
    t.fill_after = 2
    x = uniform(2)                                            # packs, under the W4 budget
    t.config = lambda p: x
    return t, config_hash(x)


def test_within_generation_twin_is_one_proposal(monkeypatch):
    t, hx = fixed_config_solver(monkeypatch)
    props = t.ask(config_hash)
    assert [p["hash"] for p in props] == [hx]                 # one GPU proposal
    St = t.optuna.trial.TrialState
    twins = [x for x in t.study.trials if x.number != props[0]["trial"].number]
    assert len(twins) == 2 and all(x.state == St.FAIL for x in twins)      # fill_after = 2 twins, both FAIL
    assert t.counts()["already_scored"] == 2


def test_fill_draws_exhausted_leaves_a_short_generation_and_a_clean_study(monkeypatch):
    t, hx = fixed_config_solver(monkeypatch, per_gen=2, draws=5)
    props = t.ask(config_hash)
    assert len(props) == 1                                    # short: slot 2 found nothing new in 2 asks + 5 draws
    c = t.counts()
    assert c["fill_draws"] == 5 and c["random_fill"] == 0
    t.tell(props, [0.5])
    St = t.optuna.trial.TrialState
    assert not [x for x in t.study.trials if x.state in (St.RUNNING, St.WAITING)]
    assert not [x for x in t.study.trials if x.user_attrs.get("random_fill")]   # rejected draws never entered


def test_failed_kl_can_be_proposed_and_scored_again():
    t = make()
    props = t.ask(config_hash)
    h = props[0]["hash"]                                      # the CENTER's config
    t.tell(props, [None] + [fake_kl(p["config"]) for p in props[1:]])
    assert h not in t.known and h not in t.observed
    t.study.enqueue_trial(t.center)
    more = t.ask(config_hash)
    assert more[0]["hash"] == h                               # proposed again as a new config
    t.tell(more, [float("nan")] + [fake_kl(p["config"]) for p in more[1:]])
    assert h not in t.known                                   # a non-finite KL is not remembered either
    t.study.enqueue_trial(t.center)
    third = t.ask(config_hash)
    assert third[0]["hash"] == h
    t.tell(third, [fake_kl(p["config"]) for p in third])
    St = t.optuna.trial.TrialState
    assert h in t.known and sum(x.state == St.COMPLETE and x.value == t.known[h] for x in t.study.trials) == 1
    with pytest.raises(ValueError):                           # zip(strict=True): one KL per proposal
        t.tell(t.ask(config_hash), [1.0])


def test_random_params_domain_and_conditional_keys():
    for full in (True, False):
        t = make(full=full)
        for _ in range(300):
            check_params(t, t.random_params())


def test_fill_after_must_be_positive():
    t = make()
    t.fill_after = 0
    with pytest.raises(ValueError):
        t.ask(config_hash)


def test_random_fill_when_the_sampler_only_proposes_unsolvable_arguments():
    """Force the safety net: every argument set from the sampler is unsolvable except CENTER and the random draws; each
    slot is then filled by a seeded uniform draw that goes through the study, and a rerun replays it exactly."""
    def go():
        t = make(5)
        t.fill_after = 2
        drawn = []
        real_draw, real_cfg = t.random_params, t.config

        def draw():
            p = real_draw()
            drawn.append(dict(p))
            return p

        def cfg(p):
            if p == t.center or any(p == d for d in drawn):
                return real_cfg(p)
            raise ValueError("forced: no solution")
        t.random_params, t.config = draw, cfg
        hist = []
        for _ in range(3):
            props = t.ask(config_hash)
            kls = [fake_kl(p["config"]) for p in props]
            t.tell(props, kls)
            hist.append([(p["hash"], k, tuple(sorted(p["params"].items()))) for p, k in zip(props, kls)])
        return t, hist

    t, a = go()
    assert [len(h) for h in a] == [8] * 3
    assert len({h for gen in a for h, _, _ in gen}) == 24
    c = t.counts()
    assert c["random_fill"] == 23                             # all but the CENTER trial of generation 1
    St = t.optuna.trial.TrialState
    filled = [x for x in t.study.trials if x.user_attrs.get("random_fill")]
    assert len(filled) == 23 and all(x.state == St.COMPLETE for x in filled)   # only accepted draws are in the study
    for x in filled:
        check_params(t, x.params)
    _, b = go()
    assert a == b                                             # the fill draws replay with the seed


def test_main_refuses_a_directory_of_another_dedupe_version(tmp_path, monkeypatch):
    import json
    sys.path.insert(0, str(REPO / "eval"))
    prob = FakeProblem(tmp_path / "run" / "extra" / "t")
    prob.out_dir.mkdir(parents=True, exist_ok=True)
    (prob.out_dir / "search.json").write_text(json.dumps({"proposer": "solver_tpe", "trajectory": []}))   # v1: none
    with pytest.raises(SystemExit, match="another --name"):
        run_main(tmp_path, monkeypatch, prob)
    assert prob.n_scored == 0
