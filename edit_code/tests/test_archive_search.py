"""CPU tests of the archive + non-LLM proposer (edit_code/extra/archive_search.py, 2026-12-11) on a synthetic problem
(the Qwen3.8-27B-like synthetic spec, packed action space, W4 g128 budget; no GPU, no server): every proposal fits the
budget and is new, a seeded search replays and resumes from the evaluation cache without new evaluations, the archive's
KL steers the proposals (sign-flip and constant-score controls with the same seeds, on a score with a hidden block
structure the measurement tables do not show), the edits are multi-unit, a directory of another version is refused,
and the existing proposers (evo, tool_random, solver_tpe) propose exactly what they proposed before archive_evo was
added (digests recorded on 2026-12-11 from the code before search_baseline.py was edited).

Run:  python -m pytest edit_code/tests/test_archive_search.py -q
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

from edit_code.extra import archive_search as AS  # noqa: E402
from edit_code.extra._ctx import BitSpace  # noqa: E402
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


def tables():
    """The measurement tables the editor's solver reads (they do NOT show the hidden block of hidden_kl)."""
    prows = [{"key": k, "bits": b, "group_size": 128, "dkl_mean": 3 * herr(k, b, 128) ** 0.9}
             for k in GROUPS for b in (2, 3, 4, 8)]
    hrows = [{"key": k, "bits": b, "group_size": 128, "quantizer": "gptq", "herr_per_token": herr(k, b, 128)}
             for k in GROUPS for b in (2, 3, 4, 8)]
    return {"profile": prows, "hessian": hrows}


def config_hash(cfg) -> str:
    norm = schema.normalize(cfg, SPEC, SPACE)
    assert sizes.config_bytes(norm, SPEC)["gib"] <= BUDGET + 1e-9          # the exact-size gate
    return repr(sorted((k, tuple(sorted(v.items()))) for k, v in norm["groups"].items()))


HIDDEN_LAYERS = range(36, 52)                     # a contiguous depth range ...
HIDDEN_GROUPS = {"gate_up", "down"}               # ... of one component family (MLP)


def hidden_kl(cfg) -> float:
    """A synthetic KL with a hidden block structure: the Hessian damage, x 30 on the MLP of layers 36-51 (the solver's
    tables weight them like their neighbours), so feedback on the archive is needed to find it."""
    norm = schema.normalize(cfg, SPEC, SPACE)
    tot = 0.0
    for k, s in norm["groups"].items():
        if int(s["bits"]) >= 16:
            continue
        layer, name = k.split(".", 1)
        w = 30.0 if (int(layer) in HIDDEN_LAYERS and name in HIDDEN_GROUPS) else 1.0
        tot += w * herr(k, int(s["bits"]), int(s["group_size"]))
    return tot / 1e9


def fake_prob():
    return SimpleNamespace(spec=SPEC, space=SPACE, budget_gib=BUDGET, tables=tables())


BS = BitSpace(SPEC, SPACE, BUDGET, group_sizes=list(SPACE["group_sizes"]))


def make(seed=0):
    seed_fn, fallback_fn = AS.editor_tool_seeders(fake_prob(), {})
    return AS.ArchiveEvo(BS, seed=seed, per_gen=8, seed_fn=seed_fn, fallback_fn=fallback_fn)


def run(seed, gens=5, sign=1.0, const=False):
    """-> (proposer, [[proposal dict + true KL]] per generation). sign -1: the archive is told the negative KL (its
    ranking reversed); const: every proposal is told the same KL (no information)."""
    ae = make(seed)
    hist = []
    for g in range(1, gens + 1):
        props, cnt = ae.ask(g, config_hash)
        true = [hidden_kl(p["config"]) for p in props]
        ae.tell(props, [1.0 if const else sign * k for k in true])
        hist.append([dict(p, kl=k, counts=cnt) for p, k in zip(props, true)])
    return ae, hist


@pytest.fixture(scope="module")
def run0():
    return run(0)


def test_every_proposal_fits_and_is_new(run0):
    ae, hist = run0
    assert [len(h) for h in hist] == [8] * 5
    hashes = [p["hash"] for h in hist for p in h]
    assert len(set(hashes)) == 40
    for h in hist:
        for p in h:
            assert gib(p["config"]) <= BUDGET + 1e-9                    # exact size within the budget
            assert config_hash(p["config"]) == p["hash"]
            norm = schema.normalize(p["config"], SPEC, SPACE)           # deployable: the packed rules hold
            for i in range(SPEC.num_layers):
                for a, b in (("qk", "v"), ("gdn_qkv", "gdn_z")):
                    if f"{i}.{a}" in norm["groups"]:
                        assert norm["groups"][f"{i}.{a}"] == norm["groups"][f"{i}.{b}"]


def next_steps(st, skip=()):
    return [BS.ubytes[(u, BS.levels[u][BS.levels[u].index(st[u]) + 1])] - BS.ubytes[(u, st[u])]
            for u in BS.units if u not in skip and BS.levels[u].index(st[u]) + 1 < len(BS.levels[u])]


def test_repair_fits_exactly_and_fills_to_the_budget():
    """Repair lowers an over-budget state until it fits and fills an under-budget one until no unit outside the
    protected set has a next level that still fits; protected units are not touched while others can move."""
    import random
    ae = make(0)
    for start_bits, protect_n in ((3, 0), (8, 0), (3, 40), (8, 40)):
        st = BS.uniform(start_bits)
        protect = set(BS.units[:protect_n])
        before = {u: st[u] for u in protect}
        out = ae.repair(dict(st), random.Random(1), protect)
        assert out is not None and BS.fits(out)
        assert gib(BS.to_config(out)) <= BUDGET + 1e-9
        slack = BS.budget - BS.total(out)
        assert all(d > slack for d in next_steps(out, skip=protect))      # filled: no further step fits
        assert {u: out[u] for u in protect} == before


def test_generation_one_is_the_editor_tools(run0):
    ae, hist = run0
    g1 = hist[0]
    assert g1[0]["op"] == "solver_default"
    assert {p["op"] for p in g1[1:]} <= {"tool_seed", "fallback"}
    assert all(p["parents"] == [] for p in g1)
    later = [p["op"] for h in hist[1:] for p in h]
    assert set(later) <= {"crossover", "crossover+block_mutation", "block_mutation", "fallback"}
    assert {"crossover", "block_mutation"} <= set(later)


def test_parents_come_from_earlier_generations(run0):
    ae, hist = run0
    gen_of = {p["cid"]: g for g, h in enumerate(hist, 1) for p in h}
    for g, h in enumerate(hist, 1):
        for p in h:
            assert all(gen_of[q] < g for q in p["parents"])


def test_edits_are_multi_unit(run0):
    ae, hist = run0
    changed = [p["n_changed"] for h in hist[1:] for p in h if p["n_changed"] is not None]
    block = [p["n_block"] for h in hist[1:] for p in h if p["n_block"] is not None]
    assert len(changed) >= 30
    assert statistics.median(changed) >= 12, sorted(changed)
    assert statistics.median(block) >= 12, sorted(block)
    assert min(block) >= AS.MIN_BLOCK_UNITS
    assert max(block) >= 0.3 * len(BS.units)                 # wide range of block sizes


def test_seeded_search_replays_and_seeds_differ():
    def key(hist):
        return [[(p["cid"], p["hash"], p["op"], tuple(p["parents"])) for p in h] for h in hist]
    _, a = run(3, gens=3)
    _, b = run(3, gens=3)
    _, c = run(4, gens=3)
    assert key(a) == key(b)
    assert key(a) != key(c)


def later_mean(seed, **kw):
    _, hist = run(seed, **kw)
    vals = [p["kl"] for h in hist[1:] for p in h]
    return sum(vals) / len(vals)


def test_archive_feedback_is_used():
    """Same seeds, true KL vs the sign-flipped KL (the archive's ranking reversed) and vs a constant KL (no
    information): from generation 2 on, the mean TRUE KL of the proposals must be lower when the archive was told the
    truth. A proposer that ignores the archive's KL shows no difference. Generation 1 is identical in all three."""
    seeds = range(4)
    plus = [later_mean(s) for s in seeds]
    minus = [later_mean(s, sign=-1.0) for s in seeds]
    const = [later_mean(s, const=True) for s in seeds]
    assert sum(plus) < sum(minus) and sum(plus) < sum(const), (plus, minus, const)
    assert sum(a < b for a, b in zip(plus, minus)) >= 3, (plus, minus)
    assert sum(a < b for a, b in zip(plus, const)) >= 3, (plus, const)
    _, h1 = run(0, gens=1)
    _, h2 = run(0, gens=1, sign=-1.0)
    assert [p["hash"] for p in h1[0]] == [p["hash"] for p in h2[0]]


def test_dedupe_redraws_and_falls_back(monkeypatch):
    """A proposer whose children are all duplicates: every slot uses SLOT_TRIES tries, then the seeded tool_random
    fallback; counts record it."""
    monkeypatch.setattr(AS, "SLOT_TRIES", 3)
    ae = make(0)
    props, _ = ae.ask(1, config_hash)
    ae.tell(props, [hidden_kl(p["config"]) for p in props])
    first = props[0]
    ae.child = lambda rng, top: {"state": BS.from_config(first["config"]), "op": "block_mutation",
                                 "parents": [first["cid"]], "blocks": [], "n_block": 0, "n_changed": 0}
    more, cnt = ae.ask(2, config_hash)
    assert len(more) == 8 and all(p["op"] == "fallback" for p in more)
    assert cnt["duplicate"] >= 3 * 8 and cnt["fallback"] == 8 and cnt["short"] == 0
    assert not {p["hash"] for p in more} & {p["hash"] for p in props}


def test_failed_evaluation_is_no_parent_and_not_proposed_again():
    ae = make(0)
    props, _ = ae.ask(1, config_hash)
    ae.tell(props, [None] + [hidden_kl(p["config"]) for p in props[1:]])
    assert props[0]["hash"] in ae.scored
    assert props[0]["cid"] not in {e["cid"] for e in ae.parents()}
    more, _ = ae.ask(2, config_hash)
    assert props[0]["hash"] not in {p["hash"] for p in more}
    with pytest.raises(ValueError):
        ae.tell(more, [1.0])


# ---------------------------------------------------------------------------------- search_baseline.main
class FakeProblem:
    """What the search loops use of a QuantProblem, scored by hidden_kl (no GPU, no server)."""
    n_slots = 2

    def __init__(self, out_dir):
        self.spec, self.space, self.budget_gib, self.out_dir = SPEC, SPACE, BUDGET, Path(out_dir)
        self.tables = tables()
        self.n_scored = 0
        self.cache = {}
        self.scored_cids = []

    def build(self, c, cid):
        return {"config_hash": config_hash(c), "config": c}

    def evaluate(self, art, cid, origin="candidate"):
        h = art["config_hash"]
        self.scored_cids.append((cid, h))
        if h not in self.cache:
            self.n_scored += 1
            self.cache[h] = hidden_kl(art["config"])
        return {"kl": self.cache[h]}


def run_main(tmp_path, monkeypatch, prob, proposer="archive_evo", *extra):
    from edit_code.extra import search_baseline as SB
    run_dir = tmp_path / "run"
    (run_dir / "extra" / "t").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(SB, "open_run", lambda run_dir_, gpus: (SimpleNamespace(run_dir=str(run_dir)), {}))
    monkeypatch.setattr(SB, "make_problem", lambda rc, cfg, name, log=print: prob)
    import rsicore.servers as RS
    monkeypatch.setattr(RS, "install_exit_handlers", lambda: None)
    SB.main(["--run-dir", str(run_dir), "--gpus", "0,1", "--name", "t", "--proposer", proposer, "--seed", "0",
             *extra])
    return json.loads((prob.out_dir / "search.json").read_text())


def test_main_loop_five_generations_and_resume(tmp_path, monkeypatch):
    prob = FakeProblem(tmp_path / "run" / "extra" / "t")
    sj = run_main(tmp_path, monkeypatch, prob)
    traj = sj["trajectory"]
    assert sj["archive_ver"] == AS.ARCHIVE_VER and sj["start"] == "bf16" and sj["settings"]["top_k"] == AS.TOP_K
    assert [r["gen"] for r in traj] == [1, 2, 3, 4, 5]
    assert [r["n_evals"] for r in traj] == [8, 16, 24, 32, 40]          # no g00 start: 40 evaluations, like the method
    assert prob.n_scored == 40
    assert traj[0]["first_quantization"] and traj[0]["accepted"] is not None
    assert traj[0]["incumbent_kl"] == min(traj[0]["candidates"].values())
    allkl = [kl for r in traj for kl in r["candidates"].values()]
    assert traj[-1]["incumbent_kl"] == min(allkl)                        # the incumbent is the archive's best
    for r in traj:
        assert len(r["candidates"]) == 8 and set(r["proposals"]) == set(r["candidates"])
        assert {"tries", "invalid", "duplicate", "unsolvable", "fallback", "short"} <= set(r["counts"])
        assert "gpu_hours" in r
        for p in r["proposals"].values():
            assert {"op", "parents", "blocks", "n_changed", "n_block"} <= set(p)
    for f in ("best_gen01.json", "best_gen05.json", "best.json", "wall.json"):
        assert (prob.out_dir / f).exists()
    best = json.loads((prob.out_dir / "best.json").read_text())
    assert best["kl"] == traj[-1]["incumbent_kl"]
    # a rerun replays the same proposals from the cache: nothing is scored again
    sj2 = run_main(tmp_path, monkeypatch, prob)
    assert prob.n_scored == 40
    assert [r["candidates"] for r in sj2["trajectory"]] == [r["candidates"] for r in traj]
    assert [r["proposals"] for r in sj2["trajectory"]] == [r["proposals"] for r in traj]


def test_main_loop_stops_at_the_gpu_hours(tmp_path, monkeypatch):
    prob = FakeProblem(tmp_path / "run" / "extra" / "t")
    prob.out_dir.mkdir(parents=True, exist_ok=True)
    (prob.out_dir / "wall.json").write_text(json.dumps({"1": 72000, "2": 21600}))   # 2 GPUs: 40 and 52 GPU-h
    sj = run_main(tmp_path, monkeypatch, prob, "archive_evo", "--gpu-hours", "48")
    traj = sj["trajectory"]
    assert [r["gen"] for r in traj] == [1, 2]
    assert traj[0]["gpu_hours"] == 40.0 and traj[1]["gpu_hours"] == 52.0
    best = json.loads((prob.out_dir / "best_gpuh.json").read_text())
    assert best["kl"] == traj[0]["incumbent_kl"] and best["gen"] == 1


def test_main_refuses_another_version_and_other_starts(tmp_path, monkeypatch):
    prob = FakeProblem(tmp_path / "run" / "extra" / "t")
    prob.out_dir.mkdir(parents=True, exist_ok=True)
    (prob.out_dir / "search.json").write_text(json.dumps({"proposer": "archive_evo", "archive_ver": "v0",
                                                          "trajectory": []}))
    with pytest.raises(SystemExit, match="another --name"):
        run_main(tmp_path, monkeypatch, prob)
    (prob.out_dir / "search.json").unlink()
    with pytest.raises(SystemExit, match="bf16"):
        run_main(tmp_path, monkeypatch, prob, "archive_evo", "--start", "uniform")
    assert prob.n_scored == 0


# ---------------------------------------------------------------------------------- existing proposers unchanged
# Recorded on 2026-12-11 from the code BEFORE search_baseline.py was edited: search_baseline.main with --start
# solver_default --seed 0 on test_solver_tpe.FakeProblem (its fake_kl, profile + g128 Hessian + full Hessian tables),
# 5 x 8; digest = sha256 of repr(sorted((cid, config_hash) of every evaluate() call)).
BEFORE = {"evo": ("9f25f8b7b862dc43e0fa617c968a95f37931f9952eec7e627135e4c1a098b7db", 41, 704882971.171875),
          "tool_random": ("99ba0d58457898274b6463e3e59deb8604569c2f23308317e52df2b4c3e46ecd", 41, 663883480.0),
          "solver_tpe": ("92d26f3e9ed8a338ef1a2e5e23b850a2092d93ed7a629d7860047b9a58bd3834", 41, 663698090.0)}


@pytest.mark.parametrize("proposer", ["evo", "tool_random", "solver_tpe"])
def test_existing_proposers_unchanged(tmp_path, monkeypatch, proposer):
    if proposer == "solver_tpe":
        pytest.importorskip("optuna")
    from edit_code.tests import test_solver_tpe as T                   # its FakeProblem, as recorded
    from edit_code.extra import search_baseline as SB
    run_dir = tmp_path / "run"
    (run_dir / "extra" / "t").mkdir(parents=True)
    prob = T.FakeProblem(run_dir / "extra" / "t")
    calls = []
    real = prob.evaluate

    def ev(art, cid, origin="candidate"):
        calls.append((cid, art["config_hash"]))
        return real(art, cid, origin)
    prob.evaluate = ev
    monkeypatch.setattr(SB, "open_run", lambda run_dir_, gpus: (SimpleNamespace(run_dir=str(run_dir)), {}))
    monkeypatch.setattr(SB, "make_problem", lambda rc, cfg, name, log=print: prob)
    import rsicore.servers as RS
    monkeypatch.setattr(RS, "install_exit_handlers", lambda: None)
    SB.main(["--run-dir", str(run_dir), "--gpus", "0,1", "--name", "t", "--proposer", proposer, "--seed", "0",
             "--start", "solver_default"])
    sj = json.loads((prob.out_dir / "search.json").read_text())
    digest = hashlib.sha256(repr(sorted(calls)).encode()).hexdigest()
    assert (digest, len(calls), sj["trajectory"][-1]["incumbent_kl"]) == BEFORE[proposer]
    assert sj["start"] == "solver_default" and "archive_ver" not in sj


def test_unset_start_is_still_uniform_for_the_other_proposers(tmp_path, monkeypatch):
    """--start unset: 'uniform' for evo as before (search.json 'start'), 'bf16' only for archive_evo."""
    from edit_code.tests import test_solver_tpe as T
    from edit_code.extra import search_baseline as SB
    run_dir = tmp_path / "run"
    (run_dir / "extra" / "t").mkdir(parents=True)
    prob = T.FakeProblem(run_dir / "extra" / "t")
    monkeypatch.setattr(SB, "open_run", lambda run_dir_, gpus: (SimpleNamespace(run_dir=str(run_dir)), {}))
    monkeypatch.setattr(SB, "make_problem", lambda rc, cfg, name, log=print: prob)
    import rsicore.servers as RS
    monkeypatch.setattr(RS, "install_exit_handlers", lambda: None)
    SB.main(["--run-dir", str(run_dir), "--gpus", "0,1", "--name", "t", "--proposer", "evo", "--gens", "1"])
    assert json.loads((prob.out_dir / "search.json").read_text())["start"] == "uniform"


# ---------------------------------------------------------------------------------- review fixes (2026-12-11)
def quantizers_of(cfg) -> set:
    norm = schema.normalize(cfg, SPEC, SPACE)
    return {s.get("quantizer") for s in norm["groups"].values() if int(s["bits"]) < 16}


def test_tool_seeds_and_fallback_use_the_bitspace_quantizer(run0):
    """(2026-12-11, review) SPACE offers rtn and gptq; every generation-1 seed and every fallback draw is GPTQ (the
    BitSpace's quantizer), so the archive ranks parents by the KL of configs inside its own search space; the
    problem's action space is left as it was."""
    import random
    ae, hist = run0
    for h in hist:
        for p in h:
            assert quantizers_of(p["config"]) == {BS.q}, (p["cid"], p["op"], quantizers_of(p["config"]))
    prob = fake_prob()
    seed_fn, fallback_fn = AS.editor_tool_seeders(prob, {}, quantizer=BS.q)
    got = [c for c in (fallback_fn(random.Random(i)) for i in range(40)) if c]
    got += [c for c in (seed_fn(1, i, random.Random(100 + i)) for i in range(20)) if c]
    assert len(got) >= 20
    assert all(quantizers_of(c) == {"gptq"} for c in got)
    assert all("quantizer gptq" in c["note"] for c in got)
    assert list(prob.space["quantizers"]) == ["rtn", "gptq"]
    with pytest.raises(SystemExit, match="not in the action space"):
        AS.editor_tool_seeders(prob, {}, quantizer="awq")


def test_resume_key_refuses_other_settings(tmp_path, monkeypatch):
    """(2026-12-11, review) search.json records the resume key; a resume with another --per-gen, --seed or module
    setting is refused before anything is proposed or scored; --gens (where the search stops) is not in the key."""
    prob = FakeProblem(tmp_path / "run" / "extra" / "t")
    sj = run_main(tmp_path, monkeypatch, prob, "archive_evo", "--gens", "2")
    key = sj["resume_key"]
    assert key["archive_ver"] == AS.ARCHIVE_VER and key["per_gen"] == 8 and key["seed"] == 0
    assert key["quantizer"] == "gptq" and key["settings"]["p_two_levels"] == AS.P_TWO_LEVELS
    assert key["settings"]["mlp_classes"] == [["gate_up"], ["down"]]
    assert sj["settings"] == key["settings"]
    n = prob.n_scored
    with pytest.raises(SystemExit, match="per_gen"):
        run_main(tmp_path, monkeypatch, prob, "archive_evo", "--gens", "3", "--per-gen", "6")
    monkeypatch.setattr(AS, "P_TWO_LEVELS", 0.5)
    with pytest.raises(SystemExit, match="settings"):
        run_main(tmp_path, monkeypatch, prob, "archive_evo", "--gens", "3")
    monkeypatch.setattr(AS, "P_TWO_LEVELS", 0.25)
    assert prob.n_scored == n                                            # nothing scored by a refused resume
    sj3 = run_main(tmp_path, monkeypatch, prob, "archive_evo", "--gens", "3")     # same key: resumes
    assert [r["gen"] for r in sj3["trajectory"]] == [1, 2, 3]
    assert prob.n_scored == n + 8


# ---------------------------------------------------------------------------------- review fixes (2026-12-12)
def test_tell_parses_generations_of_three_digits():
    """(2026-12-12, review) the generation of a cid is the whole number after 'g' (g100_c00 -> 100)."""
    ae = make(0)
    props, _ = ae.ask(1, config_hash)
    p = dict(props[0], cid="g100_c00")
    ae.tell([p], [1.0])
    assert ae.archive[-1]["gen"] == 100


def test_seeders_restrict_group_sizes_and_keep_the_head_bf16():
    """(2026-12-12, review) group_sizes restricts tool_random_config's group sizes (in the action space's order) and
    slot 0 is GPTQ with a BF16 head; with every group size (Paper A's --evo-group-sizes all) the draws are unchanged."""
    import random
    prob = fake_prob()
    seed_fn, fallback_fn = AS.editor_tool_seeders(prob, {}, quantizer=BS.q, group_sizes=[128])
    got = [c for c in (fallback_fn(random.Random(i)) for i in range(30)) if c]
    assert got
    for c in got:
        norm = schema.normalize(c, SPEC, SPACE)
        assert {int(s["group_size"]) for s in norm["groups"].values() if int(s["bits"]) < 16} <= {128}
    c0 = seed_fn(0, 0, random.Random(0))
    assert c0 is not None and c0["lm_head"] == "bf16" and quantizers_of(c0) <= {BS.q}
    s_all, f_all = AS.editor_tool_seeders(prob, {}, quantizer=BS.q, group_sizes=list(SPACE["group_sizes"]))
    s_none, f_none = AS.editor_tool_seeders(prob, {}, quantizer=BS.q)
    for i in range(10):
        assert f_all(random.Random(i)) == f_none(random.Random(i))
