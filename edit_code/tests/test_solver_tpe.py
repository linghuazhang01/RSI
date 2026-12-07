"""CPU tests of the Solver-TPE search baseline (edit_code/extra/solver_tpe.py, 2026-12-08): the search space contains
the tuned grid's cells, every proposal fits the budget, scored configs are not sent again, and a seeded search replays.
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
    done = [x for x in t.study.trials[n:] if x.params.get("proxy") == "profile" and x.value == t.known[props[0]["hash"]]]
    assert done


def test_feedback_is_used():
    """With a learnable score the later generations are better than the random first one on average over seeds."""
    first, last = [], []
    for seed in range(4):
        _, hist = run(seed)
        first.append(min(k for _, k in hist[0]))
        last.append(min(k for gen in hist for _, k in gen))
    assert sum(last) < sum(first)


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
