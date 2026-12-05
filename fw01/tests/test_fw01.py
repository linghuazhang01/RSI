"""FW-01 iter-00 unit tests (no GPU, no server).

    python3 -m pytest -q fw01/tests          # numpy + pyyaml; torch-only cases skip without torch
"""
import ast
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import arms as AR  # noqa: E402
from fw01 import degeneracy as DG  # noqa: E402
from fw01 import gen as G  # noqa: E402
from fw01 import ladder as LD  # noqa: E402
from fw01 import pool as PL  # noqa: E402
from fw01 import splits as S  # noqa: E402
from fw01 import stage0 as S0  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_DATA = (REPO / "simple_data" / "math" / "pool_ids.json").exists() and (REPO / "data" / "splits").exists()


def smp(j, n_tok, finish, think_end, correct, orig=None, bf=None):
    return {"j": j, "n_tok": n_tok, "finish": finish, "think_end": think_end, "correct": correct,
            "orig": orig or {}, "bf": bf or {}}


# ---------------------------------------------------------------- ladder
def test_columns_per_sample():
    done = smp(0, 9000, "stop", 8000, 1)
    late = smp(1, 30000, "stop", 29000, 1)                     # finishes after 16k, thinking open at 16k
    answering = smp(2, 20000, "stop", 15000, 1, orig={"16384": 1})   # thinking closed before 16k, answer cut there
    loop = smp(3, LD.K64, "length", None, None, bf={"65536": 1})
    assert LD.strict(done, LD.K16) == 1 and LD.orig(done, LD.K16) == 1
    assert LD.strict(late, LD.K16) == 0 and LD.orig(late, LD.K16) == 0 and LD.strict(late, LD.K32) == 1
    assert LD.strict(answering, LD.K16) == 0 and LD.orig(answering, LD.K16) == 1
    assert LD.bf_triggered(loop) and LD.bf(loop) == 1 and LD.strict(loop, LD.K64) == 0
    assert not LD.bf_triggered(done) and LD.bf(done) == 1
    with pytest.raises(KeyError):
        LD.bf(smp(4, LD.K64, "length", None, None))           # triggered but BF not materialised
    assert LD.bf_trigger(LD.K64) == 64512 and LD.bf_trigger(LD.K16) == 15360


def _rand_recs(rng, ids, n=4, skill=0.6, scale=12000, cap=LD.K64):
    out = {}
    for i in ids:
        ss = []
        for j in range(n):
            L = int(rng.lognormvariate(0, 0.7) * scale)
            fin = L <= cap
            te = int(min(L, cap) * 0.8) if fin else None
            # the cut grade at every cap reached after </think> and before the end (fw01.gen materialises these;
            # ladder.orig raises on a missing one since audit-02 #16)
            orig = {str(c): int(rng.random() < skill) for c in (LD.K16, LD.K32, LD.K64, 122880)
                    if te is not None and te <= c < L}
            ss.append(smp(j, min(L, cap), "stop" if fin else "length", te,
                          int(rng.random() < skill) if fin else None, orig=orig,
                          bf={} if fin else {"65536": int(rng.random() < .3)}))
        out[i] = ss
    return out


def test_identity_and_report():
    rng = random.Random(0)
    ids = [f"x{k}" for k in range(120)]
    cand, par = _rand_recs(rng, ids, skill=0.65, scale=9000), _rand_recs(rng, ids, skill=0.6, scale=14000)
    rep = LD.Pair(cand=cand, parent=par, ids=ids).report(n_boot=200)
    assert rep["identity_residual"] < 1e-12                     # Δ_tight − Δ_H = L_parent − L_cand, per item
    assert set(rep["cells"]) == {"gains", "losses", "pairs"} and rep["cells"]["pairs"] == 480
    assert rep["verdict"]["improved"] in (True, False)
    tc = LD.two_column({"lo": -0.4, "hi": 0.4}, {"lo": -0.6, "hi": 0.6}, 0.5)
    assert tc.startswith("equivalent")


def test_cross_seed_identical_and_same_trajectory():
    rng = random.Random(1)
    ids = [f"x{k}" for k in range(80)]
    m = _rand_recs(rng, ids)
    cs = LD.cross_seed_test(m, m, n_boot=200)
    assert cs["pass"]["aa_delta_16k"] and cs["pass"]["aa_delta_H"] and cs["pass"]["aa_L"]
    st = LD.same_trajectory_check(m)
    assert st["early_flips"] == 0 and (st["recovery_rate"] in (None, 1.0))


def test_delta_B_points():
    rng = random.Random(2)
    ids = [f"x{k}" for k in range(60)]
    m = _rand_recs(rng, ids, cap=122880)
    r = LD.delta_B_check(m, ids, lo=LD.K64, hi=122880, n_boot=200)
    assert r["increment_points"]["mean"] >= 0 and r["hi"] == 122880


# ---------------------------------------------------------------- pool / branches / simulation
def test_winner_strictly_positive_and_wk():
    g = np.array([0.0, -1.0, np.nan, 0.5, 0.5])
    assert PL.Pool._winner(g, [0, 1, 2]) is None
    assert PL.Pool._winner(g, [0, 1, 2, 3, 4]) == 3             # ties: the earlier member


@pytest.mark.parametrize("kind", list(S0.EXPECTED))
def test_constructed_inputs_land_in_one_branch(kind):
    pool, confirmed = S0.constructed(kind, seed=0)
    pool.n_boot = 200
    b = pool.bootstrap()
    up = PL.conservative_upper(b["W8_E0_strict64"], [x["W8_strict64"] for x in pool.per_group()], 200)
    d = PL.decide_branch(b["W8_E0_strict64"], 0.5, b["W8_E0_strict64_bf"]["lo1"], confirmed, upper=up,
                         calib={"Z_ok": True}, any_pass=S0._any_pass(pool))
    assert d["branch"] == S0.EXPECTED[kind]
    assert {"p_gt0", "p_lt0", "p_two", "lo90", "hi90"} <= set(b["W8_E0_strict64"])


def test_reselection_and_holm():
    r = S0.reselection_check(seed=3, reps=150)
    assert r["non_point_winner_seen"] and r["all_winners_have_readout"]
    h = PL.holm({"a": 0.01, "b": 0.04})
    assert h["a"]["reject"] and h["b"]["reject"]
    h = PL.holm({"a": 0.03, "b": 0.04})
    assert not h["a"]["reject"] and not h["b"]["reject"]


def test_three_arm_family_and_unusable_rows():
    parent, sel, ev, rng = S0.synth(n_items=200, seed=5)
    ids = sel + ev
    cands = []
    for arm, n in (("E0", 8), ("script", 4), ("random", 4)):
        for o in range(n):
            c = S0.cand_from(parent, ids, 1.0 if arm == "E0" else -1.0, rng, f"{arm}{o}", 1, o)
            c["arm"] = arm
            cands.append(c)
    cands[1]["usable"] = False
    pool = PL.Pool(parent=parent, cands=cands, sel_ids=sel, eval_ids=ev, n_boot=100)
    assert np.isnan(pool.D[("readout", "eval")][1]).all()
    b = pool.bootstrap()
    fam = PL.three_arm_family(b)["family"]
    assert set(fam) == {"E0_minus_script_W4", "E0_minus_random_W4"}
    for arm in ("script", "random"):           # the small-sample sensitivity is wider and never in the family
        ss, raw = b[f"E0_minus_{arm}_W4_small_sample"], b[f"E0_minus_{arm}_W4"]
        assert ss["hi"] - ss["lo"] >= raw["hi"] - raw["lo"] - 1e-9 and ss["est"] == raw["est"]
    u = pool.usability()
    assert u["E0"]["usable"] == 7 and u["script"]["V"] == 1.0


# ---------------------------------------------------------------- splits
@pytest.mark.skipif(not HAVE_DATA, reason="simple_data / data/splits not present")
def test_splits_disjoint_and_hashed():
    d = S.load()
    S.assert_disjoint(d["roles"])
    sizes = {r: len(v) for r, v in d["roles"].items()}
    assert sizes["P_dev"] == 1500 and sizes["P_final"] == 1000 and sizes["smoke"] == 200
    assert all(sizes[f"screen_{k}"] == 500 for k in range(1, 7))
    built = S.build()
    assert built["sha256"] == d["sha256"]                       # deterministic, file unedited
    ev, te = set(S._ids("simple_math_eval")), set(S._ids("simple_math_test"))
    used = {i for v in d["roles"].values() for i in v}
    assert not used & ev and not used & te
    assert len(S.panel_test_ids()) == 500


# ---------------------------------------------------------------- arms
def test_rotation_balanced_and_program_parses():
    cnt = {}
    for g, tags in AR.ROTATION.items():
        assert len(tags) == 4
        for t in tags:
            cnt[t] = cnt.get(t, 0) + 1
    assert cnt == {t: 3 for t in AR.TUPLES}
    for t in AR.TUPLES:
        ast.parse(AR.script_program(t))
    assert AR.grid_hash() == AR.grid_hash() and len(AR.grid_hash()) == 16


@pytest.mark.skipif(not HAVE_TORCH, reason="torch not installed")
def test_random_like_norms_and_zero_like():
    import torch

    from lora_code.primitives.lora import LoRA
    lo = LoRA({"layers.3.mlp.down_proj": (torch.randn(8, 64), torch.randn(32, 8)),
               "layers.5.self_attn.o_proj": (torch.randn(4, 48), torch.randn(16, 4))})
    rl = AR.random_like(lo, seed=7)
    for m in lo.modules():
        assert abs(rl.fro_norm(m) - lo.fro_norm(m)) / lo.fro_norm(m) < 1e-4
        assert rl.factors[m][0].shape == lo.factors[m][0].shape
    assert AR.random_like(lo, seed=7).digest() == rl.digest()   # same seed, same output
    z = AR.zero_like(lo)
    assert all(float(z.fro_norm(m)) == 0.0 for m in z.modules())


# ---------------------------------------------------------------- degeneracy guard
def test_degeneracy_rules():
    assert DG.classify("", "thinking", "stop") == "empty"
    assert DG.classify("x", "", "length") == "cap"
    assert DG.classify("The answer is 42.", "short", "stop") is None
    assert DG.classify("ok " + "and then " * 200, "", "stop") == "loop"
    assert DG.verdict(["loop", "cap", None], [None] * 3)["reject"]
    assert not DG.verdict(["loop", None, None], [None] * 3)["reject"]            # one is not enough
    assert not DG.verdict(["loop", "cap", None], ["loop", "cap", None])["reject"]  # no worse than the parent
    assert len(DG.PROMPTS) == 20 and len(DG.guard_hash()) == 16


# ---------------------------------------------------------------- generation records
def test_find_sub_and_mock_jobs(tmp_path):
    assert G.find_sub([5, 1, 2, 3, 9], [2, 3]) == 4 and G.find_sub([1, 2], [3]) is None
    specs = [{"model": "m0", "ids": ["a", "b"], "out": str(tmp_path / "p"), "cap": LD.K64, "blocks": [0, 1],
              "orig_caps": [16384, 32768], "bf": [65536]},
             {"model": "c1", "ids": ["a", "b"], "out": str(tmp_path / "c"), "cap": LD.K64, "blocks": [0],
              "bf": [65536], "endpoints": [3]}]
    jobs = G.build_jobs(specs, mock=True)
    assert jobs[1].ep_idx == [3] and jobs[0].ep_idx is None
    G.mock_jobs(jobs)
    recs = {json.loads(x)["id"]: json.loads(x)["samples"] for x in (tmp_path / "p" / "records.jsonl").read_text().split("\n") if x}
    assert sorted(s["j"] for s in recs["a"]) == list(range(8))
    for ss in recs.values():
        for s in ss:
            LD.bf(s)                                            # every triggered sample has its BF grade


@pytest.mark.skipif(not (HAVE_DATA and (REPO / "data" / "processed").exists()), reason="processed data not present")
def test_items_get_the_project_math_prompt():
    ids = S.role("smoke")[:2]
    items = G.load_items("simple_math_pool", ids)
    for i in ids:
        msg = items[i]["messages"]
        assert len(msg) == 1 and msg[0]["role"] == "user" and "\\boxed{}" in msg[0]["content"]


# ---------------------------------------------------------------- RP interface (prompt rewrites apply to the real prompt)
def _e2_cfg():
    import yaml

    def merge(a, b):
        for k, v in b.items():
            a[k] = merge(a.get(k) or {}, v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return a
    cfg = yaml.safe_load((REPO / "lora_code" / "configs" / "base.yaml").read_text())
    for f in ("lora_code/configs/domains/math.yaml", "plan/configs/run/B_math_r30_nosig.yaml",
              "fw01/configs/E2_sessions.yaml"):
        if (REPO / f).exists():
            merge(cfg, yaml.safe_load((REPO / f).read_text()) or {})
    cfg["fw01"]["screen_ids_file"] = "fw01/data/roles/screen_1.json"
    cfg["fw01"]["arms"]["group"] = 1
    return cfg


def test_rp_system_prompt_and_checks():
    from lora_code import fw01_hooks as FW
    from lora_code.prompts import system_prompt
    cfg = _e2_cfg()
    assert FW.rp_on(cfg) and FW.sessions_only(cfg)
    assert FW.rp_config_checks(cfg) == []
    txt = system_prompt(cfg, budget={"gpu_seconds": 300}, mode="scratch", gate_n=500)
    assert "held-out problems you never see" in txt and "forced to answer" in txt
    assert "train_loss" not in txt and "earlier candidates' gate results" not in txt
    plain = dict(cfg, fw01={})
    assert "held-out problems you never see" not in system_prompt(plain, budget={"gpu_seconds": 300}, mode="scratch",
                                                                  gate_n=500)
    bad = dict(cfg, fw01=dict(cfg["fw01"], screen_ids_file=None))
    assert FW.fw01_config_checks(bad)


def test_rp_replace_fails_loudly_on_upstream_change():
    from lora_code import fw01_hooks as FW
    with pytest.raises(ValueError):
        FW.rp_system("a prompt without the expected sentences")


# ---------------------------------------------------------------- impl-00 round 1 fixes
def test_seed_blocks_never_share_a_sample_seed():
    s42 = {G.sample_seed(42, j) for j in range(16)}
    assert len(s42) == 16                                       # blocks 0..3 of one seed: 16 distinct streams
    assert not s42 & {G.sample_seed(542, j) for j in range(16)}   # the E1 A/A seed shares none of them
    assert G.block_seed(42, 1) - G.block_seed(42, 0) == G.SEED_STRIDE >= G.BLOCK_N


@pytest.mark.parametrize("kind", list(S0.RULE_CASES))
def test_branch_priority_rule_cases(kind):
    w, bf, conf, up, cal, want = S0.RULE_CASES[kind]
    d = PL.decide_branch(w, 0.5, bf, conf, upper=up, calib=cal)
    assert d["branch"] == want, d
    if kind == "strict_pos_bf_fails_right_tail":
        assert d.get("flag") == "strict_positive_bf_fails"
    if kind == "confirmed_wide_upper":
        assert d["mean_small"] is False
    if kind == "small_but_uncalibrated":
        assert d.get("flag") == "Z_not_calibrated"


def test_conservative_upper_and_three_arm_status():
    up = PL.conservative_upper({"hi1": 0.3}, [0.1, 0.2, 0.0, 0.4, 0.1, 0.3], 2000)
    assert up["max_hi1"] == max(up["nested_hi1"], up["group_resample_hi1"], up["t_hi1"])
    assert up["t_hi1"] > up["group_resample_hi1"] > 0.15         # t_5 is wider than the percentile of 6 groups
    assert PL.conservative_upper({"hi1": 0.3}, [0.1], 100)["max_hi1"] == float("inf")
    b = {k: {"p_two": p} for k, p in (("E0_minus_script_W4", 0.001), ("E0_minus_random_W4", 0.2))}
    assert PL.three_arm_family(b)["family"]["E0_minus_script_W4"]["status"] == "exploratory"
    f = PL.three_arm_family(b, calib={"holm_ok": True})["family"]
    assert f["E0_minus_script_W4"]["status"] == "confirmed" and f["E0_minus_random_W4"]["status"] == "not rejected"


def test_calibration_runs_real_code_and_binds_design(tmp_path):
    from fw01 import calibrate as CAL
    cands = [{"group": g, "arm": a, "name": f"g{g}{a}{k}", "order": k, "usable": True}
             for g in (1, 2) for a, n in (("E0", 8), ("script", 4), ("random", 4)) for k in range(n)]
    (tmp_path / "candidates.json").write_text(json.dumps({"candidates": cands}))
    spec = CAL.default_spec()          # a tiny spec for the test (the real check requires the default one)
    spec["Z"].update(kinds=["normal"], normal={"se": [20.0], "su": [10.0]}, hetero={"sg": [], "se": 5.0, "su": 10.0})
    spec["boundary"].update(kinds=[], normal=[])
    spec["holm"].update(kinds=["null"], normal=[[20.0, 10.0]])
    spec["truth"].update(m_normal=400, steps=12)
    rep = CAL.calibrate(tmp_path, tmp_path / "cal.json", reps=3, n_boot=50, workers=1, spec=spec, n_sel=250,
                        n_eval=250)
    assert {c["check"] for c in rep["cells"]} == {"Z", "holm"} and all(c["n"] == 3 for c in rep["cells"])
    for c in rep["cells"]:
        if c["check"] == "Z":
            # the shift hits the target W_8 truth within Monte Carlo error (solve and check: independent seeds)
            assert abs(c["theta_check"] - 0.55) < 4 * 1.5 * c["theta_check_se"]
    pool = PL.Pool.from_matrices(CAL._cands(rep["design"], PL.ARMS), {}, [f"s{i}" for i in range(250)],
                                 [f"e{i}" for i in range(250)])
    ok, why = CAL.check_calibration(rep, pool, 50, spec=spec, min_reps=3)
    assert ok is not None and why is None
    assert CAL.check_calibration(rep, pool, 51, spec=spec, min_reps=3)[0] is None     # n_boot must match
    assert CAL.check_calibration(dict(rep, rule_version="old"), pool, 50, spec=spec, min_reps=3)[0] is None
    assert CAL.check_calibration(rep, pool, 50, min_reps=3)[0] is None                # not the pre-registered spec
    assert CAL.check_calibration(rep, pool, 50, spec=spec)[0] is None                 # reps < 1000 (non-mock)
    # audit-02 R2-2: a calibration made for another panel size is no longer accepted
    small = PL.Pool.from_matrices(pool.cands, {}, [f"s{i}" for i in range(20)], [f"e{i}" for i in range(20)])
    assert "n_sel" in CAL.check_calibration(rep, small, 50, spec=spec, min_reps=3)[1]
    pool.cands = [c for c in pool.cands if not (c["group"] == 2 and c["arm"] == "random")]
    assert "design" in CAL.check_calibration(rep, pool, 50, spec=spec, min_reps=3)[1]   # the budget cut


def test_two_column_size_column_and_improvement_bound():
    assert LD.two_column({"lo": 0.7, "hi": 1.5}, {"lo": 0.6, "hi": 1.6}, 0.5).startswith("positive, beyond")
    assert "practically small" in LD.two_column({"lo": 0.1, "hi": 0.4}, {"lo": 0.05, "hi": 0.45}, 0.5)
    assert "size unresolved" in LD.two_column({"lo": 0.2, "hi": 0.9}, {"lo": 0.1, "hi": 1.0}, 0.5)
    assert LD.two_column({"lo": -0.3, "hi": 0.9}, {"lo": -0.4, "hi": 1.0}, 0.5) == "unresolved"
    rep = {"improvement": {"lo": 0.01, "lo1": 0.02}, "bf": {"lo": -0.01, "lo1": 0.005}}
    v = LD.improvement_verdict(rep)               # two-sided 95% lower ends: BF does not agree
    assert v["residual_rule"] and not v["bf_agrees"] and not v["improved"]


def test_job_lock_resume_and_truncated_tail(tmp_path):
    spec = {"model": "m0", "ids": ["a", "b"], "out": str(tmp_path / "j"), "cap": LD.K64, "blocks": [0]}
    job = G.build_jobs([spec], mock=True)[0]
    G.mock_jobs([job])
    with pytest.raises(SystemExit):
        G.build_jobs([dict(spec, seed=7)], mock=True)          # same dir, different seed: refused
    p = tmp_path / "j" / "records.jsonl"
    p.write_text(p.read_text() + '{"id": "a", "samp')          # a killed writer's half line
    again = G.build_jobs([spec], mock=True)[0]
    assert set(again.recs) == {"a", "b"} and again.todo() == []
    again.recs["a"]["samples"] = again.recs["a"]["samples"][:3]   # a block with 3 of its 4 samples is redone
    assert again.todo() == [("a", 0)]


def test_y_fixed_split_ycf_pfloor_zero_arm_and_same_view():
    parent, sel, ev, rng = S0.synth(n_items=200, seed=9)
    ids = sel + ev
    cands = [S0.cand_from(parent, ids, 1.0, rng, f"e{o}", 1, o) for o in range(8)]
    z = S0.cand_from(parent, ids, 0.0, rng, "z", 1, 99)
    z["arm"] = "zero"
    pool = PL.Pool(parent=parent, cands=cands + [z], sel_ids=sel, eval_ids=ev, n_boot=60)
    m = pool._means()
    mem = pool.idx(1, "E0")
    want = np.mean([m[("readout", "eval")][k] if m[("strict64", "sel")][k] > 0 else 0.0 for k in mem])
    assert abs(pool._Y(m, mem) - want) < 1e-12                 # main Y: P_sel selects, P_eval reads
    st = pool.stats(m)
    assert {"Ycf_E0", "H2_scoring_aligned", "H2_scoring_all16", "W8_E0_strict64_fold_sel"} <= set(st)
    assert len(pool.idx(1, "zero")) == 1 and pool.idx(1, "zero")[0] not in mem
    zc = pool.zero_check()
    assert zc and zc[0]["contains_zero"]
    b = pool.bootstrap()
    assert b["W8_E0_strict64"]["p_gt0"] >= 1 / (b["W8_E0_strict64"]["n_boot"] + 1)


def test_one_look_gate_and_must_replace():
    from fw01 import analyze as AN
    from lora_code import fw01_hooks as FW
    rows = [{"group": g, "arm": "E0"} for g in (1, 2) for _ in range(8)]
    with pytest.raises(SystemExit):
        AN.check_complete_pool({"candidates": rows, "expected": {"1": {"E0": 8}, "2": {"E0": 8}}})
    rows = [{"group": g, "arm": "E0"} for g in range(1, 7) for _ in range(8)]
    exp = {str(g): {"E0": 8} for g in range(1, 7)}
    AN.check_complete_pool({"candidates": rows, "expected": exp})
    with pytest.raises(SystemExit):
        AN.check_complete_pool({"candidates": rows[:-1], "expected": exp})
    with pytest.raises(ValueError):
        FW.must_replace("abc", "zzz", "y")


def test_script_program_follows_paper_program_sampling():
    prog = AR.script_program("P1")
    assert 'ids=wrong, source="own", sample=0' in prog and 'ids=right, source="own", sample="all"' in prog
    assert f"if rel <= {AR.TAU}" in prog and AR.SCRIPT_GPU_S == 1500
    assert not AR._infra("sandbox checks failed: rel norm 0.2 > 0.1")
    # audit-01 #15: the same classes as E_0 candidates: the program's own timeout and budget exhaustion are candidate
    # outcomes; server / GPU failures are infrastructure
    assert not AR._infra("program failed: TimeoutError: timed out after 1800 s")
    assert AR._infra("program failed: RuntimeError: CUDA error: device-side assert triggered")


@pytest.mark.skipif(not HAVE_DATA, reason="simple_data / data/splits not present")
def test_bmax_subset_drawn_from_the_whole_panel():
    from fw01 import e1 as E1
    sp = E1.bmax_split(1000)
    hi = sum(len(v[0]) for v in sp.values())
    assert hi == 1000 and sum(len(v[0]) + len(v[1]) for v in sp.values()) == 2000
    assert 0 < len(sp["simple_math_test"][0]) < 500             # the test items take part in the draw


def test_bf_never_revives_an_early_stop_and_sign_flip():
    early = smp(0, 800, "stop", None, 0)                      # stopped at 800 tokens without </think>
    assert not LD.bf_triggered(early) and LD.bf(early) == 0
    at = smp(1, LD.K64, "length", None, None, bf={"65536": 1})    # still thinking at the cap: triggered
    assert LD.bf_triggered(at)
    closed_late = smp(2, LD.K64, "length", 64600, None, bf={"65536": 0})   # closed after the trigger point
    assert LD.bf_triggered(closed_late)
    closed_early = smp(3, LD.K64, "length", 60000, None)        # answering at the trigger point: not triggered
    assert not LD.bf_triggered(closed_early)
    r = LD.sign_flip(np.r_[np.ones(30), -np.ones(30)], n_perm=500)
    assert r["p_two"] > 0.5
    r = LD.sign_flip(np.ones(40), n_perm=500)
    assert r["p_two"] <= 2 / 501


# ---------------------------------------------------------------- impl-00 round 1 (agy) fixes
def test_cost_extrapolation_at_plan_prices(tmp_path):
    """At the plan's unit prices the stop rule must not fire (agy CRITICAL-1); mock rows are ignored in GPU mode and
    repeated session rows of one label are summed."""
    from fw01 import score as SC
    out = tmp_path / "e2_score"
    (out / "gen" / "parent").mkdir(parents=True)
    (out / "gen" / "parent" / "records.jsonl").write_text("")
    cands = []
    for g in (1, 2):
        for arm, n, n_ok in (("E0", 8, 7 if g == 1 else 6), ("script", 4, 4), ("random", 4, 4)):
            cands += [{"group": g, "arm": arm, "name": f"g{g}{arm}{k}", "usable": k < n_ok} for k in range(n)]
    cands.append({"group": 1, "arm": "zero", "name": "zero", "usable": True})
    (out / "candidates.json").write_text(json.dumps({"candidates": cands}))
    usable = sum(1 for c in cands if c["usable"])           # 30 main + 1 zero
    tsv = tmp_path / "gpu_hours.tsv"
    rows = ["label\tseconds\tgpus\tgpu_hours\tfinished_utc\texit\tmock",
            "e2_sessions_g1\t0\t7\t3.0\tx\t1\t0", "e2_sessions_g1\t0\t7\t2.0\tx\t0\t0",   # a resumed group
            "e2_sessions_g2\t0\t7\t5.0\tx\t0\t0",
            f"e2_score\t0\t7\t{12 + 3.0 * (usable)}\tx\t0\t0",                          # parent 12 + 3 per candidate
            "e2_score\t0\t7\t999\tx\t0\t1"]                                            # a mock row: not GPU time
    tsv.write_text("\n".join(rows) + "\n")
    rep = SC.cost(out, tsv)
    assert rep["sessions_gpu_h"]["e2_sessions_g1"] == 5.0 and abs(rep["est_sessions_6"] - 30.0) < 1e-9
    assert abs(rep["unit_gpu_h_per_candidate"] - 3.0) < 1e-9
    assert rep["est_score_6"] < SC.PLAN_GPU_H["e2_score"] * SC.STOP_FACTOR and not rep["over_1p2x"]
    assert SC.cost(out, tsv, mock=True)["score_gpu_h"] == 999


def _bare_pool(effects: dict) -> tuple:
    """A Pool whose per-candidate gains are given directly (no items): effects = {(g, arm): [gain, ...]}."""
    pool = PL.Pool.__new__(PL.Pool)
    pool.cands, vals = [], []
    for (g, arm), es in effects.items():
        for o, e in enumerate(es):
            pool.cands.append({"group": g, "arm": arm, "order": o, "usable": True, "cid": f"{g}{arm}{o}"})
            vals.append(e)
    pool.groups = sorted({g for g, _ in effects})
    v = np.array(vals, dtype=float)
    means = {(r, b): v for r in list(PL.RULES) + list(PL.SAME_VIEW) + ["readout", "readout_bf"] for b in ("sel", "eval")}
    return pool, means


def test_bootstrap_resampling_keeps_session_variance_and_is_unshifted():
    """impl-00 round 2 (codex CRITICAL-2, claude N1, agy R2-M1): E0's W_4 subsets come from the replicate's single
    8-from-8 draw (4 distinct sessions each), so a lone good session is missed in ~(7/8)^8 of the replicates; the
    locked script points are never resampled; neither three-arm difference is shifted on average when the arms
    share one candidate distribution; an arm with 2 candidates is refused."""
    # (a) codex's counterexample: one E0 session +2 on both folds, the other seven never pass
    pool, means = _bare_pool({(1, "E0"): [2.0] + [-1.0] * 7, (1, "random"): [-1.0] * 4,
                              (1, "script"): [-1.0] * 4})
    base = {(1, a): pool.idx(1, a) for a in PL.ARMS}
    assert abs(pool._W4(means, "strict64", 1, "E0", None) - 1.0) < 1e-12
    rs = np.random.default_rng(0)
    zero = 0
    for _ in range(3000):
        mm = pool._resample_members(base, rs)
        assert mm[(1, "script")] == base[(1, "script")]
        m8 = mm[(1, "E0")]
        assert all(set(t) <= set(m8) for t in mm[(1, "E0", 4)])
        if len(set(m8)) >= 4:          # fewer than 4 distinct sessions (~2%): falls back to all position subsets
            assert all(len(set(t)) == 4 for t in mm[(1, "E0", 4)])
        assert all(set(t) <= set(m8) for t in mm[(1, "E0", "4r")])
        zero += pool._W4(means, "strict64", 1, "E0", mm) == 0.0
    assert abs(zero / 3000 - (7 / 8) ** 8) < 0.03, zero / 3000
    # (b) no average shift of E0 − random or E0 − script when all arms share one distribution
    rng, rs = np.random.default_rng(3), np.random.default_rng(4)
    sh = {"random": [], "script": []}
    for _ in range(300):
        eff = {(1, a): list(np.where(rng.random(n) < 0.25, 2.0, -2.0)) for a, n in (("E0", 8), ("random", 4),
                                                                                    ("script", 4))}
        pool, means = _bare_pool(eff)
        base = {(1, a): pool.idx(1, a) for a in PL.ARMS}
        point = pool.stats(means)
        draws = [pool.stats(means, pool._resample_members(base, rs)) for _ in range(20)]
        for arm in sh:
            k = f"E0_minus_{arm}_W4"
            sh[arm].append(np.mean([d[k] for d in draws]) - point[k])
    for arm, v in sh.items():
        assert abs(np.mean(v)) < 0.06, (arm, np.mean(v))
    # (c) exactly 4 members per baseline arm
    pool, means = _bare_pool({(1, "E0"): [0.0] * 8, (1, "random"): [0.0, 1.0], (1, "script"): [0.0] * 4})
    with pytest.raises(ValueError):
        pool._W4(means, "strict64", 1, "random", None)


def test_three_arm_differences_use_common_groups():
    """A budget cut that runs random only in groups 1-3: E0 − random averages over groups 1-3 only."""
    eff = {}
    for g in range(1, 7):
        eff[(g, "E0")] = [float(g)] * 8
        eff[(g, "script")] = [0.0] * 4
        if g <= 3:
            eff[(g, "random")] = [0.0] * 4
    pool, means = _bare_pool(eff)
    st = pool.stats(means)
    assert abs(st["E0_minus_random_W4"] - 2.0) < 1e-12        # mean of 1, 2, 3
    assert abs(st["E0_minus_script_W4"] - 3.5) < 1e-12        # mean of 1..6


def test_token_files_repaired_on_resume(tmp_path):
    """agy MAJOR-4: a damaged gzip member is cut back to its readable prefix and blocks whose token ids were lost
    are regenerated."""
    import gzip
    out = tmp_path / "j"
    # a real (non-mock) job needs its serving runtime for the lock since audit-02 #16
    spec = {"model": "m", "ids": ["a", "b"], "out": str(out), "cap": LD.K64, "blocks": [0], "bf": [LD.K64],
            "runtime": {"vllm": "test", "args": []}}
    G.Job(spec, {"a": {}, "b": {}})                            # a fresh directory: writes its job_lock.json
    (out / "tokens").mkdir(parents=True, exist_ok=True)
    good = [{"id": "a", "j": j, "prompt": [1] if j == 0 else None, "completion": [5, 6]} for j in range(4)]
    with gzip.open(out / "tokens" / "block0.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(x) + "\n" for x in good)
    raw = gzip.compress(b"".join((json.dumps({"id": "b", "j": j, "completion": [7]}) + "\n").encode() for j in range(4)))
    with open(out / "tokens" / "block0.jsonl.gz", "ab") as f:
        f.write(raw[: len(raw) // 2])                           # a member cut by a kill
    # every sample ran to the cap with thinking open: its BF is still to run, so it needs its token ids
    recs = [{"id": i, "samples": [smp(j, LD.K64, "length", None, None) for j in range(4)]} for i in ("a", "b")]
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    job = G.Job(spec, {"a": {}, "b": {}})
    assert job.todo() == [("b", 0)]                            # b lost its ids: regenerated; a kept
    with gzip.open(out / "tokens" / "block0.jsonl.gz", "rt") as f:
        assert [json.loads(x)["id"] for x in f] == ["a"] * 4    # the file is clean again (appends stay readable)


def test_rp_tool_docs_isolation_and_first_turn():
    """agy MAJOR-5: no candidate handles, no 'evaluated on these items' / gate wording, no first-program line."""
    from lora_code import fw01_hooks as FW
    from lora_code.prompts import ContextRenderer, system_prompt
    from lora_code.tools import tools_for_mode
    cfg = _e2_cfg()
    assert FW.fw01_config_checks(cfg) == []
    docs = tools_for_mode("scratch", cfg=cfg)
    assert "candidate" not in docs and "screen_results" in docs
    blob = "\n".join(docs.values())
    assert "evaluated on" not in blob and "api.candidate" not in blob
    txt = system_prompt(cfg, budget={"gpu_seconds": 300}, mode="scratch", gate_n=500)
    assert "search_history" not in txt and "gate outcome" not in txt and "evaluated on" not in txt
    bad = json.loads(json.dumps(cfg))
    bad["tools"]["candidate"] = True
    assert any("candidate" in m for m in FW.fw01_config_checks(bad))
    ctx = ContextRenderer(task_text="t", diag_text="d", archive_text="", budget_fn=lambda: {}, timeout_s=60,
                          sessions=8, history_tool=False, rp=True)
    assert "Write your first program" not in ctx([], 0)


def test_isolated_sessions_cannot_use_each_others_handles(tmp_path):
    """codex MAJOR-7: with fw01.sessions_only, a session's own exploration and final program share its handles; a
    concurrently running session cannot resolve them."""
    from lora_code.mock import MockStore
    from lora_code.primitives.train import TrainData
    from lora_code.tools import Workspace
    train = TrainData({f"t/{i}": {"messages": [{"role": "user", "content": "q"}], "target": "a", "source": "gold"}
                       for i in range(4)})
    cfg = {"lora": {"rank_cap": 64, "norm_cap_tau": 0.1}, "fw01": {"sessions_only": True}}
    ws = Workspace(mock=True, store=MockStore(), train=train, cfg=cfg, out_dir=tmp_path, budget={"gpu_seconds": 50},
                   mode="scratch")
    ws.build_api()
    ws.begin_program("g01_t1_s00~x")
    h = ws._new("L", ws._empty())
    assert ws._get(h) is not None                       # its own exploration
    ws._local.cid = "g01_t1_s00"
    assert ws._get(h) is not None                       # its own final program
    ws._local.cid = "g01_t2_s00~x"
    with pytest.raises(KeyError):
        ws._get(h)                                      # another session
    open_ws = Workspace(mock=True, store=MockStore(), train=train, cfg={"lora": cfg["lora"]}, out_dir=tmp_path / "o",
                        budget={"gpu_seconds": 50}, mode="scratch")
    open_ws.build_api()
    open_ws.begin_program("g01_t1_s00~x")
    h2 = open_ws._new("L", open_ws._empty())
    open_ws._local.cid = "g01_t2_s00~x"
    assert open_ws._get(h2) is not None                 # Paper B runs (not isolated) keep their sharing


def test_analysis_guards_exact_j_prefixes_and_mode(tmp_path):
    """impl-00 round 2: exact sample ids and BF completeness (codex MAJOR-9), the seed-independence prefix check
    (claude #1), and the run mode read from job locks, mixed modes refused (codex MAJOR-8)."""
    from fw01 import analyze as AN
    ok = {"a": [smp(j, 10, "stop", 3, 1) for j in range(4)]}
    dup_j = {"a": [smp(j % 2, 10, "stop", 3, 1) for j in range(4)]}             # j 0, 1, 0, 1: not 0..3
    cut = {"a": [smp(j, LD.K64, "length", None, None) for j in range(4)]}       # BF-64k triggered, no grade
    assert AN.gaps(ok, ["a"], 4) == ([], 0)
    assert AN.gaps(dup_j, ["a"], 4)[0] == ["a"]
    assert AN.gaps(cut, ["a"], 4, (LD.K64,)) == ([], 4)
    a = {("x", 0): [1, 2, 3], ("x", 1): [1, 2, 4], ("y", 0): [5, 6]}
    assert AN.shared_prefixes(a, None, 2) == {"pairs": 1, "shared_prefix": 1, "prefix_tokens": 2, "passed": False}
    assert AN.shared_prefixes(a, {("x", 9): [9]}, 2)["passed"]
    for name, mock in (("m", True), ("r", False)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "job_lock.json").write_text(json.dumps({"mock": mock}))
    assert AN._mode([tmp_path / "m"]) is True and AN._mode([tmp_path / "none"]) is None
    with pytest.raises(SystemExit):
        AN._mode([tmp_path / "m", tmp_path / "r"])


def test_endpoint_semaphore_survives_several_event_loops():
    """codex r2 CRITICAL-1: smoke.determinism runs one asyncio.run per cap over the same endpoints; with queued
    waiters a single asyncio.Semaphore would be bound to the first loop and fail in the second."""
    import asyncio
    ep = G.Endpoint("http://127.0.0.1:1/v1", 1)

    async def task():
        async with ep.sem:
            await asyncio.sleep(0.001)

    async def burst():
        await asyncio.gather(*(task() for _ in range(4)))      # 4 tasks on concurrency 1: waiters queue
    for _ in range(2):
        asyncio.run(burst())


def test_pass_at_k_and_summary_tokens():
    s = [smp(j, 100 * (j + 1), "stop", 10, int(j == 3)) for j in range(4)]
    assert LD.pass_at_k(s, LD.K16, 4) == 1.0 and LD.pass_at_k([smp(0, 5, "stop", 1, 0)] * 4, LD.K16) == 0.0
    sixteen = [smp(j, 10, "stop", 1, int(j < 2)) for j in range(16)]          # 2 right of 16
    assert abs(LD.pass_at_k(sixteen, LD.K16, 4) - (1 - 1001 / 1820)) < 1e-12
    out = LD.summary({"x": s}, caps=(LD.K16,))
    assert out["caps"][str(LD.K16)]["avg_tokens"] == 250.0


def test_script_program_reads_each_modules_own_direction():
    """agy MAJOR-6: acts / direction / unit are computed per projected module (PAPER_PROGRAM per module)."""
    prog = AR.script_program("P1")
    loop = prog.index("for mod in down[:1] + attn[:1]:")
    assert prog.index("api.acts(module=mod") > loop and "api.acts(module=down[0]" not in prog


def test_e3c_recipient_wording_both_arms_and_e2_unchanged():
    """audit-01 #23 (user 2026-12-05): E3(c) arms get the same recipient wording; E2 keeps the RP text verbatim."""
    import copy
    import yaml
    from lora_code import fw01_hooks as FW
    from lora_code.prompts import screen_text, system_prompt
    e2 = _e2_cfg()
    t2 = system_prompt(e2, budget={"gpu_seconds": 300}, mode="scratch", gate_n=500)
    assert "YOUR OWN weights" in t2 and "You are editing yourself." in t2          # E2: RP text untouched
    e3 = copy.deepcopy(e2)
    e3["fw01"].update((yaml.safe_load((REPO / "fw01/configs/E3c_swap.yaml").read_text()) or {})["fw01"])
    e3["fw01"]["screen_ids_file"] = "fw01/data/roles/screen_1.json"
    assert FW.recipient_on(e3)
    t3 = system_prompt(e3, budget={"gpu_seconds": 300}, mode="scratch", gate_n=500)
    assert "RECIPIENT model's weights" in t3 and "You are editing the recipient model." in t3
    assert not [w for w in FW.RECIPIENT_FORBIDDEN if w in t3]
    sm = {"n_items": 3, "samples_per_item": 4, "accuracy": 0.5, "correct_counts": {"0": 1}, "truncation_rate": 0.1,
          "truncated_thinking": 0, "failing": [{"id": "x"}]}
    s3 = screen_text(sm, rp=True, recipient=True)
    assert s3.startswith("The recipient model's answers") and "the recipient = the current model" in s3
    assert screen_text(sm, rp=True).startswith("Your own answers")                  # E2 unchanged
    assert "RECIPIENT model's score" in FW.RECIPIENT_DIAGNOSIS_FIRST
    with pytest.raises(ValueError):                 # audit-02 R2-5: templates are checked, no word replacement
        FW.check_recipient("an upstream text that still says YOUR OWN weights in new words: YOUR OWN")
    bad = copy.deepcopy(e3)
    bad["fw01"]["recipient_prompt"] = False
    assert any("recipient_prompt" in m for m in FW.fw01_config_checks(bad))
