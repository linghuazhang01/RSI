"""audit-02 E2 statistics fixes (calibration truth, binding / freezing, DGP cells, speed, strength of conclusions,
confirmation identity, session readouts, entry gates). No GPU, no server.

    python3 -m pytest -q fw01/tests/test_audit02_e2.py
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import analyze as AN  # noqa: E402
from fw01 import calibrate as CAL  # noqa: E402
from fw01 import pool as PL  # noqa: E402
from fw01 import stage0 as S0  # noqa: E402

DESIGN6 = {"groups": {str(g): {"E0": [True] * 8 if g != 2 else [True, False, True, True, False, True, True, True],
                               "script": [True] * 4, "random": [True] * 4 if g <= 3 else []}
                      for g in range(1, 7)}}
for _g in DESIGN6["groups"].values():
    if not _g["random"]:
        del _g["random"]


def tiny_spec(**truth) -> dict:
    spec = CAL.default_spec()
    spec["truth"].update(dict(dict(m_normal=1500, m_bern=300, chunk=100, steps=16), **truth))
    return spec


# ---------------------------------------------------------------- R2-1 / V2-M2: the truth θ
def _theta_independent(cell, shift, design, n_sel, n_eval, p, m, seed):
    """θ re-implemented without the Pool / calibrate code paths: vectorized selection (strictly positive maximum,
    first index on ties, unusable never), true gain of the winner on the other block, 0 if none; mean over groups."""
    rng = np.random.default_rng(seed)
    groups = [(g, np.array(a["E0"], dtype=bool)) for g, a in design["groups"].items()]
    K = sum(len(u) for _, u in groups)
    usable = np.concatenate([u for _, u in groups])
    z, u = rng.standard_normal((m, K)), rng.random((m, K))
    if cell["kind"] == "normal":
        mu = -0.5 + shift + 1.5 * z
    elif cell["kind"] == "twopoint":
        mu = np.where(u < 0.25, 2.0, -2.0) + shift
    else:
        mu = np.where(u < 1 / 16, 6.0, -0.3) + shift
    S, T = {}, {}
    if cell["noise"] == "normal":
        for b, n in (("sel", n_sel), ("eval", n_eval)):
            S[b] = mu + cell["su"] / math.sqrt(n) * rng.standard_normal((m, 1)) + \
                cell["se"] / math.sqrt(n) * rng.standard_normal((m, K))
            T[b] = mu
    else:
        rho = cell["rho"]
        for b in ("sel", "eval"):
            pb = p[b]
            par_u = rng.random((m, pb.size, 16))
            par = (par_u < pb[None, :, None]).mean(axis=2)
            q = np.clip(pb[None, None] + mu[..., None] / 100, 0, 1)
            own = rng.random((m, K, pb.size, 4))
            use_par = rng.random((m, K, pb.size, 4)) < rho
            lat = np.where(use_par, par_u[:, None, :, :4], own)
            S[b] = (((lat < q[..., None]).mean(axis=3)) - par[:, None]).mean(axis=2) * 100
            T[b] = (q - pb[None, None]).mean(axis=2) * 100
    W = np.zeros(m)
    start = 0
    for _, us in groups:
        sl = slice(start, start + len(us))
        start += len(us)
        for s, e in (("sel", "eval"), ("eval", "sel")):
            G = np.where(usable[sl][None], S[s][:, sl], -np.inf)
            w = np.argmax(G, axis=1)
            ok = G[np.arange(m), w] > 0
            W += 0.5 * np.where(ok, T[e][:, sl][np.arange(m), w], 0.0) / len(groups)
    return W


@pytest.mark.parametrize("kind", ["normal", "rare"])
def test_solved_theta_hits_target_on_the_actual_design_normal(kind):
    cell = {"check": "Z", "kind": kind, "noise": "normal", "se": 10.0, "su": 10.0, "theta": 0.55}
    spec = tiny_spec()
    sh = CAL.solve_shift(cell, 0.55, DESIGN6, 250, 250, None, spec, (1, 2, 3))
    th = _theta_independent(cell, sh, DESIGN6, 250, 250, None, 6000, 99)
    se_ind = th.std(ddof=1) / math.sqrt(th.size)
    se_solve = th.std(ddof=1) / math.sqrt(spec["truth"]["m_normal"])
    assert abs(th.mean() - 0.55) < 4 * math.hypot(se_ind, se_solve)
    # the usable mask matters: the same shift on an all-usable design gives a different θ (Codex R2-1)
    full = {"groups": {g: dict(a, E0=[True] * 8) for g, a in DESIGN6["groups"].items()}}
    assert abs(_theta_independent(cell, sh, full, 250, 250, None, 6000, 99).mean() - th.mean()) > 2 * se_ind


def test_solved_theta_hits_target_bern_with_seed_coupling():
    rng = np.random.default_rng(4)
    p = {b: np.round(rng.beta(3, 1.5, 60) * 16) / 16 for b in ("sel", "eval")}
    cell = {"check": "Z", "kind": "normal", "noise": "bern", "rho": 0.5, "theta": 0.55}
    spec = tiny_spec(m_bern=400)
    sh = CAL.solve_shift(cell, 0.55, DESIGN6, 60, 60, p, spec, (5, 6, 7))
    th = _theta_independent(cell, sh, DESIGN6, 60, 60, p, 1500, 11)
    se = th.std(ddof=1)
    assert abs(th.mean() - 0.55) < 4 * math.hypot(se / math.sqrt(th.size), se / math.sqrt(400))


def test_bern_truth_is_the_opposite_block_conditional_truth():
    """Codex counterexample: P_sel all p = 0, P_eval all p = 1 -> the opposite-block truth is never positive (a winner
    selected on P_sel reads q = 1 = p on P_eval; P_eval never selects anyone), so θ <= 0 and θ = 0.55 is unreachable."""
    p = {"sel": np.zeros(40), "eval": np.ones(40)}
    cell = {"check": "Z", "kind": "normal", "noise": "bern", "rho": 0.0, "theta": 0.55}
    for shift in (0.0, 3.0, 9.0):
        th = CAL.theta_mc(cell, shift, DESIGN6, 40, 40, p, 60, (1,), 30)
        assert th.max() <= 1e-12
    with pytest.raises(CAL.Unreachable):
        CAL.solve_shift(cell, 0.55, DESIGN6, 40, 40, p, tiny_spec(m_bern=60, chunk=30), (1,))


def test_truth_uses_real_pool_selection_ties_and_order():
    """Discrete ties go to the earlier session, unusable rows are never selected, nothing positive -> 0."""
    cands = CAL._cands({"groups": {"1": {"E0": [True, False, True, True]}}}, ("E0",))
    sk = CAL._skeleton(cands, 4, 4)
    S = np.array([[1.0, 5.0, 1.0, 0.5]])          # session 1 unusable; sessions 0 and 2 tie -> session 0
    T = np.array([[10.0, 99.0, 20.0, 30.0]])
    th = CAL.truth_w8(sk, S, S, T, T, np.array([False, True, False, False]))
    assert th[0] == pytest.approx(10.0)
    th0 = CAL.truth_w8(sk, -S, -S, T, T, np.array([False, True, False, False]))
    assert th0[0] == 0.0


def test_bern_block0_coupling_keeps_marginals_and_lowers_noise():
    rng = np.random.default_rng(0)
    p = {b: rng.uniform(0.2, 0.8, 200) for b in ("sel", "eval")}
    out = {}
    for rho in (0.0, 0.8):
        dgp = CAL.DGP({"noise": "bern", "rho": rho}, 200, 200, p)
        S, T = dgp.draw("null", 0.0, np.random.default_rng(1), 1, 400, items=True)
        out[rho] = S["sel"][0]
        assert np.allclose(T["sel"], 0.0)
    assert abs(out[0.0].mean()) < 2.5 and abs(out[0.8].mean()) < 2.5          # unbiased (shared parent noise)
    assert out[0.8].var() < 0.8 * out[0.0].var()                               # shared block-0 seeds


# ---------------------------------------------------------------- V2-m2: the fast paths equal the real ones
def _old_resample(base, rng):
    """The list implementation of Pool._resample_members before audit-02 (reference)."""
    mm = {}
    for g in sorted({g for g, _ in base}):
        idx4 = rng.integers(0, 4, 4)
        for arm in ("script", "random"):
            mem = list(base.get((g, arm), []))
            if arm == "script" or not mem:
                mm[(g, arm)] = mem
                continue
            mm[(g, arm)] = [mem[i] for i in idx4]
        for arm in [a for (gg, a) in base if gg == g and a not in ("script", "random")]:
            mem = list(base[(g, arm)])
            if not mem:
                mm[(g, arm)] = []
                continue
            n = len(mem)
            i8 = rng.integers(0, n, n)
            m8 = [mem[i] for i in i8]
            mm[(g, arm)] = m8
            if arm != "E0":
                continue
            pos = list(itertools.combinations(range(n), 4)) if n > 4 else [tuple(range(n))]
            dist = [c for c in pos if len({int(i8[p]) for p in c}) == 4] or pos
            mm[(g, arm, 4)] = [[m8[p] for p in c] for c in dist]
            if mm.get((g, "random")):
                perm = np.argsort(rng.random((len(dist), 4)), axis=1)
                mm[(g, arm, "4r")] = [[m8[c[int(perm[t][i])]] for i in idx4] for t, c in enumerate(dist)]
    return mm


def test_vectorized_resampling_and_subset_W_equal_the_reference():
    base = {(1, "E0"): list(range(8)), (1, "script"): [8, 9, 10, 11], (1, "random"): [12, 13, 14, 15],
            (2, "E0"): list(range(16, 24)), (2, "script"): [24, 25, 26, 27], (2, "random"): []}
    for seed in range(20):
        a = PL.Pool._resample_members(base, np.random.default_rng(seed))
        b = _old_resample(base, np.random.default_rng(seed))
        assert set(a) == set(b)
        for k in b:
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
    rng = np.random.default_rng(3)
    v = np.round(rng.normal(0, 1, 28), 0)            # many ties and zeros
    v[[3, 17]] = np.nan                              # unusable
    means = {(r, bl): v.copy() if bl == "sel" else rng.normal(0, 1, 28) for r in ("strict64", "readout")
             for bl in ("sel", "eval")}
    means[("strict64", "eval")][[3, 17]] = np.nan
    subs = list(itertools.combinations(range(8), 4)) + list(itertools.combinations(range(14, 22), 4))
    loop = float(np.mean([PL.Pool.__new__(PL.Pool)._W(means, "strict64", list(s)) for s in subs]))
    assert PL.Pool._W_subsets(means, "strict64", subs) == loop


def test_bootstrap_only_equals_full_bootstrap_and_group_W8():
    parent, sel, ev, rng = S0.synth(n_items=120, seed=8)
    cands = []
    for g in (1, 2):
        for arm, n in (("E0", 8), ("script", 4), ("random", 4)):
            for o in range(n):
                c = S0.cand_from(parent, sel + ev, float(rng.normal(0, 2)), rng, f"g{g}{arm}{o}", g, o)
                c["arm"] = arm
                cands.append(c)
    cands[2]["usable"] = False
    pool = PL.Pool(parent=parent, cands=cands, sel_ids=sel, eval_ids=ev, n_boot=60, seed=5)
    full = pool.bootstrap()
    only = pool.bootstrap(only=PL.Pool.ONLY)
    w8 = pool.bootstrap(only=("W8_E0_strict64",))
    for k in PL.Pool.ONLY:
        assert only[k] == full[k]
    assert w8["W8_E0_strict64"] == full["W8_E0_strict64"]
    assert pool.group_W8() == [r["W8_strict64"] for r in pool.per_group()]


def test_one_rep_runs_the_real_decision_code_for_each_check():
    p = {b: np.full(30, 0.6) for b in ("sel", "eval")}
    for cell in ({"check": "Z", "kind": "rare", "noise": "hetero", "se": 5.0, "su": 10.0, "sg": 5.0, "theta": 0.55},
                 {"check": "Z", "kind": "normal", "noise": "bern", "rho": 0.8, "theta": 0.55},
                 {"check": "holm", "kind": "twopoint", "noise": "normal", "se": 0.0, "su": 10.0, "theta": None},
                 {"check": "holm", "kind": "null", "noise": "bern", "rho": 0.5, "theta": None}):
        if cell["check"] == "holm":
            cell["grid_effects"] = CAL.grid_effects(DESIGN6, cell["kind"], 0, 1)
        r = CAL.one_rep((0, 0, cell, 0.3, DESIGN6, 30, 30, p if cell["noise"] == "bern" else None, 40, 1))
        assert isinstance(r["event"], bool)
        if cell["check"] != "holm":
            assert math.isfinite(r["theta_r"])


def test_default_cells_cover_the_audit_grid():
    cells = CAL.make_cells(CAL.default_spec(), have_bern=True)
    z = [c for c in cells if c["check"] == "Z"]
    assert {c["se"] for c in z if c["noise"] == "normal"} == {0.0, 3.0, 5.0, 10.0, 20.0, 30.0}
    assert {c["su"] for c in z if c["noise"] == "normal"} == {5.0, 10.0, 20.0}
    assert {c["rho"] for c in z if c["noise"] == "bern"} == {0.0, 0.5, 0.8}
    assert any(c["noise"] == "hetero" for c in z) and all(c["theta"] == 0.55 for c in z)
    assert {c["theta"] for c in cells if c["check"] == "boundary"} == {0.5}
    holm = [c for c in cells if c["check"] == "holm"]
    assert {c["kind"] for c in holm} == {"normal", "twopoint", "rare", "null"}      # composite nulls + all-zero
    assert {c["grid"] for c in holm if c["kind"] != "null"} == {0, 1, 2} and len(holm) == 3 * 3 * 5 + 5
    assert all(c["theta"] == 0.0 for c in holm)
    assert len(z) == 69 and CAL.default_spec()["truth"]["m_normal"] >= 1000 and CAL.MIN_REPS == 1000
    zz, uu = np.random.default_rng(0).standard_normal(5000), np.random.default_rng(1).random(5000)
    for kind in ("normal", "twopoint", "rare"):                                      # Var(mu) > 0 at shift 0
        assert CAL._effects(kind, 0.0, zz, uu).var() > 0.1


# ---------------------------------------------------------------- R2-2: binding
def _score_dir(tmp: Path, usable_flip: bool = False, mock: bool = False, grader: str = "g1") -> Path:
    rows = []
    for g in (1, 2):
        for arm, n in (("E0", 8), ("script", 4), ("random", 4)):
            for k in range(n):
                rows.append({"group": g, "arm": arm, "name": f"g{g}{arm}{k}", "order": k,
                             "usable": not (usable_flip and g == 1 and arm == "E0" and k == 3)})
    rows.append({"group": 1, "arm": "zero", "name": "zero", "order": 0, "usable": True})
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "candidates.json").write_text(json.dumps({"candidates": rows[::-1]}))      # order must not matter
    pdir = tmp / "gen" / "parent"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "records.jsonl").write_text('{"id": "x", "samples": []}\n')
    (pdir / "job_lock.json").write_text(json.dumps({"grader": grader, "mock": mock}))
    return tmp


def _fake_cal(ctx, n_boot=50, reps=1000, **kw):
    spec = CAL.default_spec()
    cells = [{"check": "Z", "n": reps, "false_Z": 0.01}, {"check": "holm", "n": reps, "fwer": 0.02}]
    cal = dict(CAL.expected_binding(ctx, n_boot, spec), reps=reps, cells=cells, **CAL.summarize(cells, 0.05))
    cal.update(kw)
    return cal


def test_check_calibration_binds_every_key(tmp_path):
    sd = _score_dir(tmp_path / "a")
    ctx = CAL.context(sd, None, 250, 250)
    pool = PL.Pool.from_matrices(CAL._cands(ctx["design"], PL.ARMS), {}, [f"s{i}" for i in range(250)],
                                 [f"e{i}" for i in range(250)])
    assert CAL.context(sd, pool) == ctx                     # the shell check and the analysis see the same context
    cal = _fake_cal(ctx)
    ok, why = CAL.check_calibration(cal, ctx, 50)
    assert ok is not None and ok["Z_ok"] and ok["holm_ok"], why
    flipped = CAL.context(_score_dir(tmp_path / "b", usable_flip=True), None, 250, 250)
    assert "design" in CAL.check_calibration(cal, flipped, 50)[1]           # same shape, other usable mask
    other = dict(ctx, parent_digest="ffff")
    assert "parent_digest" in CAL.check_calibration(cal, other, 50)[1]
    assert "scorer" in CAL.check_calibration(cal, dict(ctx, scorer="g2"), 50)[1]
    assert "mock" in CAL.check_calibration(cal, dict(ctx, mock=True), 50)[1]
    assert "reps" in CAL.check_calibration(dict(cal, reps=999, cells=[dict(c, n=999) for c in cal["cells"]]),
                                           ctx, 50)[1]
    assert "spec" in CAL.check_calibration(dict(cal, spec=dict(cal["spec"], seed=1)), ctx, 50)[1]
    assert "code" in CAL.check_calibration(dict(cal, code="0"), ctx, 50)[1]
    assert "theta" in CAL.check_calibration(dict(cal, theta=0.6), ctx, 50)[1]
    assert "Z_ok" in CAL.check_calibration(dict(cal, cells=[dict(cal["cells"][0], false_Z=0.07), cal["cells"][1]]),
                                           ctx, 50)[1]                     # a hand-set Z_ok is recomputed
    assert "incomplete" in CAL.check_calibration(dict(cal, cells=[dict(cal["cells"][0], n=10), cal["cells"][1]]),
                                                 ctx, 50)[1]
    mctx = CAL.context(_score_dir(tmp_path / "m", mock=True), None, 250, 250)   # mock: 3 reps are allowed
    mcal = _fake_cal(mctx, reps=3)
    assert CAL.check_calibration(mcal, mctx, 50)[0] is not None
    assert CAL.check_calibration(dict(cal, Z_ok=True, cells=[dict(cal["cells"][0], unreachable="x", false_Z=None),
                                                             cal["cells"][1]]), ctx, 50)[0] is None


# ---------------------------------------------------------------- R2-2: freezing at the first formal read
def _small_pool(seed=1):
    parent, sel, ev, rng = S0.synth(n_items=80, seed=seed)
    cands = []
    for o in range(8):
        c = S0.cand_from(parent, sel + ev, 3.0 if o == 0 else -1.0, rng, f"c{o}", 1, o)
        c["row"] = {"name": f"c{o}", "digest": f"d{o}"}
        cands.append(c)
    return PL.Pool(parent=parent, cands=cands, sel_ids=sel, eval_ids=ev, n_boot=50)


def test_freeze_absent_calibration_is_a_frozen_downgrade(tmp_path):
    pool = _small_pool()
    cpath = tmp_path / "calibration.json"
    frozen, cal = AN.freeze_e2(tmp_path, pool, 50, False, cpath, None, "no file")
    assert frozen["calibration"]["state"] == "absent_or_invalid" and cal is None
    assert AN.freeze_e2(tmp_path, pool, 50, False, cpath, None, "no file")[1] is None      # same state: fine
    cpath.write_text("{}")                                    # a calibration appearing after the first read
    with pytest.raises(SystemExit, match="refused"):
        AN.freeze_e2(tmp_path, pool, 50, False, cpath, {"Z_ok": True, "holm_ok": True}, None)
    with pytest.raises(SystemExit, match="real"):
        AN.freeze_e2(tmp_path, pool, 50, True, tmp_path / "none.json", None, "no file")


def test_freeze_valid_calibration_binds_its_digest(tmp_path):
    pool = _small_pool()
    cpath = tmp_path / "calibration.json"
    cpath.write_text('{"a": 1}')
    good = {"Z_ok": True, "holm_ok": False}
    frozen, cal = AN.freeze_e2(tmp_path, pool, 50, False, cpath, good, None)
    assert frozen["calibration"]["state"] == "valid" and cal is good
    assert set(frozen["identities"]) == {c["cid"] for c in frozen["confirm_list"]}
    assert AN.freeze_e2(tmp_path, pool, 50, False, cpath, good, None)[1] is good
    with pytest.raises(SystemExit):                            # now invalid (e.g. code changed): refused
        AN.freeze_e2(tmp_path, pool, 50, False, cpath, None, "code changed")
    cpath.write_text('{"a": 2}')
    with pytest.raises(SystemExit):                            # another calibration file: refused
        AN.freeze_e2(tmp_path, pool, 50, False, cpath, good, None)
    old = json.loads((tmp_path / "confirm_list.json").read_text())
    old.pop("calibration")
    (tmp_path / "confirm_list.json").write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="older code"):
        AN.freeze_e2(tmp_path, pool, 50, False, cpath, good, None)


# ---------------------------------------------------------------- R2-4 / V2-m1: strength of conclusions
def test_three_arm_rows_carry_raw_reject_and_status():
    b = {k: {"p_two": p} for k, p in (("E0_minus_script_W4", 0.001), ("E0_minus_random_W4", 0.2))}
    for cal, want in ((None, "exploratory"), ({"holm_ok": False}, "exploratory"), ({"holm_ok": True}, "confirmed")):
        r = PL.three_arm_family(b, calib=cal)["family"]["E0_minus_script_W4"]
        assert "reject" not in r and r["raw_reject"] is True and r["status"] == want
        assert r["confirmed"] == (want == "confirmed")


def test_r_prime_mean_small_needs_the_calibration():
    conf = [{"cid": "c", "strict_lo": 0.3, "bf_lo": 0.2}]
    up = {"nested_hi1": 0.3, "group_resample_hi1": 0.3, "t_hi1": 0.3, "max_hi1": 0.3}
    w = {"lo1": -0.2, "hi1": 0.3}
    d = PL.decide_branch(w, 0.5, None, conf, upper=up, calib=None)
    assert d["branch"] == "R'" and d["mean_small"] is False
    assert "exploratory, not calibrated" in d["why"] and d["upper_below_delta_uncalibrated"]
    d = PL.decide_branch(w, 0.5, None, conf, upper=up, calib={"Z_ok": True})
    assert d["mean_small"] is True and "mean small" in d["why"]


def test_size_labels_gated_by_calibration():
    lab = "equivalent within ±0.5"
    small = "positive, within ±0.5 (practically small)"
    up_ok, up_wide = {"max_hi1": 0.4}, {"max_hi1": 0.6}
    assert "not calibrated" in AN.gate_size_label("W8_E0_strict64", lab, None, up_ok)
    assert "not calibrated" in AN.gate_size_label("W8_E0_strict64", lab, {"Z_ok": True}, up_wide)
    assert AN.gate_size_label("W8_E0_strict64", lab, {"Z_ok": True}, up_ok) == lab
    assert "not calibrated" in AN.gate_size_label("E0_minus_script_W4", small, {"Z_ok": True})
    assert AN.gate_size_label("E0_minus_script_W4", small, {"holm_ok": True}) == small
    for k in ("H2_main", "W8_E0_orig16", "W4_E0_strict64", "W8_E0_strict64_fold_sel"):
        assert "not calibrated" in AN.gate_size_label(k, lab, {"Z_ok": True, "holm_ok": True}, up_ok)
    assert AN.gate_size_label("Y_E0", lab, None) == lab                      # Y rows are not W readings
    assert AN.gate_size_label("W8_E0_strict64", "unresolved", None) == "unresolved"


# ---------------------------------------------------------------- audit-01 #6: confirmation identity
def _lock(d: Path, **kw):
    d.mkdir(parents=True, exist_ok=True)
    (d / "job_lock.json").write_text(json.dumps(kw))


def _confirm_dir(tmp: Path) -> Path:
    base = {"mock": False, "grader": "g1", "seed": 42, "seed_stride": 1000, "decoding": {"t": 0.6}}
    _lock(tmp / "gen" / "parent", cap=65536, identity="m0:abc", **base)
    _lock(tmp / "gen" / "c1", cap=65536, identity="d1", model="c1", **base)
    _lock(tmp / "confirm" / "parent", cap=AN.BMAX, identity="m0:abc", items="h", orig_caps=[1, 2], dataset="x",
          model="base", **base)
    _lock(tmp / "confirm" / "c1", cap=AN.BMAX, identity="d1", items="h", orig_caps=[1, 2], dataset="x", model="c1",
          **base)
    (tmp / "confirm" / "c1" / "records.jsonl").write_text("")
    (tmp / "candidates.json").write_text(json.dumps({"candidates": [{"name": "c1", "digest": "d1"}]}))
    return tmp


@pytest.mark.parametrize("where,key,value", [
    ("confirm/c1", "cap", 65536), ("confirm/c1", "identity", "d9"), ("confirm/c1", "mock", True),
    ("confirm/c1", "grader", "g2"), ("confirm/c1", "items", "other"), ("confirm/parent", "identity", "m0:zzz"),
    ("confirm/parent", "cap", 65536), ("gen/c1", "identity", "d9"), ("confirm/c1", "model", "c2")])
def test_confirmation_locks_must_match(tmp_path, where, key, value):
    sd = _confirm_dir(tmp_path)
    assert AN.check_confirm_locks(sd, ["c1"], {"c1": "d1"})["candidates"] == {"c1": "d1"}
    p = sd / where / "job_lock.json"
    lk = json.loads(p.read_text())
    lk[key] = value
    p.write_text(json.dumps(lk))
    with pytest.raises(SystemExit):
        AN.check_confirm_locks(sd, ["c1"], {"c1": "d1"})


def test_confirmation_identity_frozen_with_the_list(tmp_path):
    sd = _confirm_dir(tmp_path)
    with pytest.raises(SystemExit):
        AN.check_confirm_locks(sd, ["c1"], {"c1": "d-other"})


# ---------------------------------------------------------------- audit-01 #9 / #13: readouts and groups
def test_session_readouts_and_parent_finished(tmp_path):
    pool = _small_pool(3)
    costs = [{"explore_gpu_s": 100.0, "build_gpu_s": 50.0, "budget_exhausted": False, "editor_completion_tokens": 900,
              "editor_stop": "forced:rounds", "editor_diagnosis": {"empty": True}},
             {"editor_completion_tokens": 1000, "editor_stop": "stop", "editor_diagnosis": {}}]
    for k, c in enumerate(pool.cands):
        c["row"] = {"name": c["cid"], "buildable": k != 7, "cost": costs[k % 2] if k < 7 else {},
                    "error": "no ```python block in the reply" if k == 7 else None}
    pool.cands[6]["usable"] = False
    r = AN.session_readouts(pool)
    assert r["n_sessions"] == 8 and r["forced_final"] == 4 and r["diagnosis_empty"] == 4
    assert r["missing_fields"]["explore_gpu_s"] == 4 and r["explore_gpu_s"]["sum"] == 400.0
    assert r["failure_classes"] == {"usable": 6, "guard_rejected": 1, "no_program": 1}
    pool.cands[0]["row"]["failure_class"] = "infrastructure"
    assert AN.session_readouts(pool)["failure_classes"]["infrastructure"] == 1
    i0 = pool.sel_ids[0]
    pool.parent[i0][0] = dict(pool.parent[i0][0], finish="length", n_tok=AN.K64)
    pf = AN.parent_finished_64k(pool)
    n = 16 * (len(pool.sel_ids) + len(pool.eval_ids))
    assert pf["share_samples"] == pytest.approx(1 - 1 / n) and pf["items_all16"]["sel"] == len(pool.sel_ids) - 1
    assert math.isfinite(pf["W8_E0_strict64_on_parent_finished_items"])


def test_reading_groups_are_the_common_groups():
    pool = PL.Pool.from_matrices(CAL._cands(DESIGN6, PL.ARMS), {}, ["s"], ["e"])
    assert AN.reading_groups(pool, "E0_minus_random_W4") == [1, 2, 3]
    assert AN.reading_groups(pool, "E0_minus_random_W4_small_sample") == [1, 2, 3]
    assert AN.reading_groups(pool, "E0_minus_script_Y") == [1, 2, 3, 4, 5, 6]
    assert AN.reading_groups(pool, "W4_random_strict64") == [1, 2, 3]
    assert AN.reading_groups(pool, "W8_E0_strict64") == [1, 2, 3, 4, 5, 6]


# ---------------------------------------------------------------- audit-01 #10: entry gates
def _gate_dirs(tmp: Path, groups=(1, 2)):
    out = tmp / "out"
    score, results = out / "e2_score", out / "results"
    score.mkdir(parents=True)
    results.mkdir(parents=True)
    runs = []
    for g in groups:
        rd = tmp / f"run_g{g}"
        rd.mkdir()
        (rd / "run_config.yaml").write_text(f"group: {g}\n")
        runs.append(str(rd))
    (score / "candidates.json").write_text(json.dumps({"model_path": "/m", "runs": runs,
                                                       "candidates": [{"group": g} for g in groups]}))
    (score / "cost_extrapolation.json").write_text(json.dumps({"mode": "gpu", "over_1p2x": [], "advice": "ok"}))
    return score, results, runs


def test_e2_gate_e1_blocking_and_cost_decision(tmp_path):
    score, results, runs = _gate_dirs(tmp_path)
    assert AN.e2_gate(score, results, [1], False)[0] == 0
    assert AN.e2_gate(score, results, [3, 4], False)[0] == 5                  # no cost decision yet
    dec = AN.e2_cost_decision(score, False)
    assert dec["decision"] == "continue" and (score / "cost_decision.json").exists()
    assert AN.e2_gate(score, results, [3, 4, 5, 6], False)[0] == 0
    assert AN.e2_gate(score, results, [3], True)[0] == 5                      # other mode
    Path(runs[0], "run_config.yaml").write_text("group: 1\nchanged: true\n")
    assert AN.e2_gate(score, results, [3], False)[0] == 5                     # run identity changed
    Path(runs[0], "run_config.yaml").write_text("group: 1\n")
    (results / "e1.json").write_text(json.dumps({"reproduction": {"passed": False, "blocking": True}}))
    assert AN.e2_gate(score, results, [1], False)[0] == 4                     # E1 blocking stops even group 1
    (results / "e1.json").unlink()
    (score / "cost_extrapolation.json").write_text(json.dumps({"mode": "gpu", "over_1p2x": ["e2_score"],
                                                               "advice": "cut"}))
    assert AN.e2_gate(score, results, [3], False)[0] == 5                     # extrapolation changed
    dec = AN.e2_cost_decision(score, False)
    assert dec["decision"] == "stop_rule_fired"
    assert AN.e2_gate(score, results, [3], False)[0] == 3
    assert AN.e2_gate(score, results, [3], False, override=dec["digest"])[0] == 0
    d = json.loads((score / "cost_decision.json").read_text())
    d["decision"] = "continue"
    (score / "cost_decision.json").write_text(json.dumps(d))
    assert AN.e2_gate(score, results, [3], False)[0] == 5                     # edited after writing


def test_cost_decision_only_on_groups_1_2(tmp_path):
    score, _, _ = _gate_dirs(tmp_path, groups=(1,))
    assert AN.e2_cost_decision(score, False)["decision"] is None
    assert not (score / "cost_decision.json").exists()
    with pytest.raises(SystemExit):
        AN.e2_cost_decision(score, True)                                       # mode mismatch with the file
    score3, _, _ = _gate_dirs(tmp_path / "g123", groups=(1, 2, 3))
    assert AN.e2_cost_decision(score3, False)["decision"] is None             # never rewritten after group 3


def test_shell_scripts_default_and_failure_propagation():
    sess = (REPO / "scripts/fw01/e2_sessions.sh").read_text()
    assert "GROUPS_TO_RUN=(1)" in sess and "e2-gate" in sess
    score = (REPO / "scripts/fw01/e2_score.sh").read_text()
    assert "calibrate.py check" in score and "e2-cost-decision" in score and "confirm_list.json" in score
    allsh = (REPO / "scripts/fw01/analyze_all.sh").read_text()
    assert "|| echo" not in allsh and "exit 1" in allsh and "reproduction" in allsh


# ---------------------------------------------------------------- conditional Holm null (moderator, 2026-12-05)
def test_holm_grid_is_fixed_and_shift_zeroes_the_true_script_difference():
    g0, g1 = (CAL.grid_effects(DESIGN6, "rare", d, 2026) for d in (0, 1))
    assert len(g0) == 24 and g0 != g1 and g0 == CAL.grid_effects(DESIGN6, "rare", 0, 2026)
    assert CAL.grid_effects(DESIGN6, "null", None, 2026) == [0.0] * 24
    cands = CAL._cands(DESIGN6, PL.ARMS)
    fx = CAL._fixed_vector(cands, g0)
    dgp = CAL.DGP({"noise": "normal", "se": 10.0, "su": 10.0}, 250, 250, None)
    ks = [k for k, c in enumerate(cands) if c["arm"] == "script"]
    for seed in (1, 2):                            # every data set: the same script truths, fresh E0 / random draws
        S, T = dgp.draw("rare", 0.7, np.random.default_rng(seed), 1, len(cands), items=True, fixed=fx)
        assert np.allclose(T["sel"][0, ks], g0)
    cell = {"check": "holm", "kind": "rare", "noise": "normal", "se": 10.0, "su": 10.0, "grid": 0,
            "grid_effects": g0, "theta": 0.0}
    spec = tiny_spec(m_holm=800)
    sh = CAL.solve_shift(cell, 0.0, DESIGN6, 250, 250, None, spec, (3, 4))
    chk = CAL.theta_holm_mc(cell, sh, DESIGN6, 250, 250, None, 3000, (8, 9))          # independent seeds
    se = chk.std(ddof=1)
    assert abs(chk.mean()) < 4 * math.hypot(se / math.sqrt(3000), se / math.sqrt(800))
    r = CAL.one_rep((0, 0, cell, sh, DESIGN6, 250, 250, None, 30, 1))
    assert set(r["raw"]) == {"E0_minus_script_W4", "E0_minus_random_W4"} and math.isfinite(r["truth_diff"])


def test_truth_diff_uses_the_analysis_readout():
    """One group, E0 of 4 and script of 4: the true difference is W_4 of the E0 winners' true gains minus W_4 of the
    script winners' true gains, selection on the observed block means."""
    design = {"groups": {"1": {"E0": [True] * 4, "script": [True] * 4}}}
    cands = CAL._cands(design, ("E0", "script"))
    sk = CAL._skeleton(cands, 3, 3)
    S = np.array([[1.0, 2.0, -1.0, 0.5, -1.0, -2.0, 3.0, 0.0]])
    T = np.array([[5.0, 7.0, 9.0, 1.0, 4.0, 4.0, 2.0, 8.0]])
    d = CAL.truth_diff_w4(sk, S, S, T, T, np.zeros(8, dtype=bool))
    assert d[0] == pytest.approx(7.0 - 2.0)      # E0 picks session 1 (true 7), script picks point 2 (true 2)
