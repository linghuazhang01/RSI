"""rse.lcb.calibrate: offline G1 calibration of the two-candidate LiveCodeBench design (single 80k cap; no GPU, no
data layer)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rse.lcb import calibrate as CAL

REPO = Path(__file__).resolve().parents[2]
REPS = 1200
PARAMS = {"pW": 0.25, "pT": 0.03, "n_items": 282}


def _mc(p: float, n: int) -> float:
    return 3 * math.sqrt(p * (1 - p) / n)


@pytest.fixture(scope="module")
def cal():
    return CAL.calibrate(PARAMS, layouts=[(8, 8, 16)], item_counts=(60, 150), couplings=(0.0,),
                         gains=(4.0, 8.0, 12.0, 16.0), reps=REPS, seed=11)


def _cell(res, items, rho=0.0):
    return next(c for c in res["psets"][0]["cells"] if c["items"] == items and c["coupling"] == rho)


def test_deterministic():
    kw = dict(layouts=[(8, 8, 16)], item_counts=(60,), couplings=(0.0, 0.5), gains=(8.0,), reps=150, seed=3,
              include_natural=False)
    a, b = CAL.calibrate(PARAMS, **kw), CAL.calibrate(PARAMS, **kw)
    assert json.dumps(CAL._jsonable(a["psets"]), sort_keys=True) == json.dumps(CAL._jsonable(b["psets"]), sort_keys=True)
    c = CAL.calibrate(PARAMS, **dict(kw, seed=4))
    assert c["psets"][0]["cells"][0]["power"] != a["psets"][0]["cells"][0]["power"]


def test_null_family_wise_false_pass(cal):
    for c in cal["psets"][0]["cells"]:
        assert c["scenarios"]["both_null"]["97.5"]["run"]["pass"] <= 0.05 + _mc(0.05, REPS)
        assert c["fw_false_pass"]["97.5"] <= 0.05 + _mc(0.05, REPS)
        # the L = 0 boundary (both candidates exactly at the null boundary): the Bonferroni family size
        assert c["boundary_fw_pass"]["97.5"] <= 0.05 + _mc(0.05, REPS)


def test_power_increases_with_gain_and_items(cal):
    for items in ("60", "150", "natural"):
        p = _cell(cal, items)["power"]["97.5"]
        pw = dict(zip(p["gains"], p["power"]))
        assert pw[5.0] < pw[8.0] < pw[12.0] + 1e-9 and pw[16.0] >= pw[12.0] - _mc(0.02, REPS)
        assert pw[16.0] > 0.8
    p60 = dict(zip(*[_cell(cal, "60")["power"]["97.5"][k] for k in ("gains", "power")]))
    p150 = dict(zip(*[_cell(cal, "150")["power"]["97.5"][k] for k in ("gains", "power")]))
    assert p150[8.0] > p60[8.0] + 0.1
    assert _cell(cal, "150")["power"]["97.5"]["min_gain_interp"] < _cell(cal, "60")["power"]["97.5"]["min_gain_interp"]


def test_shorter_only_does_not_pass(cal):
    for c in cal["psets"][0]["cells"]:
        for s in ("shorter_all", "shorter_half", "mix", "harmful"):
            assert c["scenarios"][s]["97.5"]["effect"]["pass"] <= 0.025 + _mc(0.025, REPS)
        assert c["scenarios"]["harmful"]["97.5"]["effect"]["reject"] > 0.95


def test_bonferroni_level_used(cal):
    assert cal["design"]["primary_level"] == "97.5"
    assert abs(CAL.Z["97.5"] - 1.959964) < 1e-5 and abs(CAL.Z["95"] - 1.644854) < 1e-5
    # a statistic with lower bound between the two levels passes at 95% only
    st = {"L": (np.array([1.8]), np.array([1.0])), "vr": (np.array([5.0]), np.array([1.0])),
          "dT": (np.array([0.0]), np.array([0.5])), "dC": (np.array([4.0]), np.array([1.0]))}
    assert CAL.gate_verdict(st, CAL.Z["95"])[0] == 0
    assert CAL.gate_verdict(st, CAL.Z["97.5"])[0] != 0
    # with the same draws, 95% passes at least as often everywhere and strictly more at the boundary
    for c in cal["psets"][0]["cells"]:
        assert all(a >= b for a, b in zip(c["power"]["95"]["power"], c["power"]["97.5"]["power"]))
        assert c["boundary_fw_pass"]["95"] > c["boundary_fw_pass"]["97.5"]
        assert c["power"]["95"]["min_gain_interp"] <= c["power"]["97.5"]["min_gain_interp"]


def test_gate_precedence_and_run_verdict():
    st = {"L": (np.array([2.0]), np.array([0.5])), "vr": (np.array([3.0]), np.array([0.5])),
          "dT": (np.array([2.9]), np.array([0.5])), "dC": (np.array([1.0]), np.array([0.5]))}
    assert CAL.gate_verdict(st, CAL.Z["97.5"])[0] == 1          # NI upper 3.88 > 3: not pass; dC upper < 5: reject
    st["dT"] = (np.array([0.0]), np.array([0.5]))
    assert CAL.gate_verdict(st, CAL.Z["97.5"])[0] == 0          # pass checked before reject
    v = CAL.run_verdict(np.array([0, 1, 1, 2]), np.array([2, 1, 2, 1]))
    assert v.tolist() == [0, 1, 2, 2]


def test_effect_models():
    rng = np.random.default_rng(0)
    th = CAL.population_params(rng, dict(PARAMS, precision=1.0), 20, 50)["theta"]
    assert np.allclose(th.sum(-1), 1)
    c, real = CAL.effect(th, "gain", 8.0)
    assert np.allclose(real, np.minimum(8.0, th[..., 1].mean(1) * 100))
    assert np.allclose(c[..., 2], th[..., 2])                   # gain leaves truncation alone
    c, real = CAL.effect(th, "shorter", 1.0)
    assert np.allclose(c[..., 1], th[..., 1])                   # shorter-only leaves W alone
    assert np.all(real <= th[..., 2].mean(1) * 100 + 1e-9)      # dC <= T_ref: L <= 0 in expectation
    c, real = CAL.effect(th, "mix", 0.6)
    assert np.allclose(c.sum(-1), 1) and np.all(real <= th[..., 2].mean(1) * 100 + 1e-9)


def test_single_cap_contract():
    assert CAL.CAP_80K == 81920 and max(CAL.PREFIX_CAPS) < CAL.CAP_80K
    assert not hasattr(CAL, "CAP_64K") and not hasattr(CAL, "CAP_120K") and not hasattr(CAL, "to120")
    try:
        from rse.lcb import config as LC
    except (Exception, SystemExit):  # noqa: BLE001
        return
    assert CAL.CAP_80K == LC.CAP_80K and tuple(CAL.PREFIX_CAPS) == tuple(LC.PREFIX_CAPS)
    # a health sample past 64k but finished within 80k is C (or W), not T: selection uses the 80k cap
    h = CAL.load_health({"a": [{"finish": "stop", "n_tok": 70000, "correct": 1}] * 2
                         + [{"finish": "stop", "n_tok": 70000, "correct": 0}] * 2}, ids=["a"])
    assert h["counts"].tolist() == [[2.0, 2.0, 0.0]] and h["hard"].tolist() == [True]
    assert h["prefix_all"]["T64k"] == 1.0 and h["prefix_all"]["T80k"] == 0.0


def test_layout_matches_stage():
    """The simulated sample layout is rse.lcb.stage's: defaults, zero halves, candidate on its zero's seeds, pooled
    reference."""
    S = pytest.importorskip("rse.lcb.stage")
    dc = S.DEFAULT_COUNTS
    assert CAL.DEFAULT_LAYOUT == (dc["cand_samples"], dc["random_samples"], dc["ref_samples"])
    assert CAL.MARGIN == dc["ni_margin_points"] and CAL.N_ZEROS == len(S.ZEROS)
    assert abs(S.LEVEL - 0.975) < 1e-12 and CAL.PRIMARY == "97.5" and CAL.REJECT_UPPER == S.REJECT_UPPER_POINTS
    for lay in CAL.LAYOUTS:
        cnt = S.counts({S.COUNTS_ENV: json.dumps(dict(zip(("cand_samples", "random_samples", "ref_samples"), lay)))})
        el = S.eval_layout(cnt, 2, 2)
        h = lay[2] // 2
        assert [len(el[z]) * 2 for z in S.ZEROS] == [h, h]
        for c in S.CANDIDATES:      # candidate and random on the FIRST n_cand seeds of their own zero adapter
            assert el[c] == el[S.ZERO_OF[c]][:lay[0] // 2] == el[S.RANDOM_OF[c]]
        CAL.check_layout(lay)
    for bad in ((8, 6, 16), (10, 10, 16), (8, 8, 18), (7, 7, 16)):
        with pytest.raises(SystemExit):
            CAL.check_layout(bad)
    rng = np.random.default_rng(3)
    th = CAL.population_params(rng, dict(PARAMS, precision=1.0), 4, 30)["theta"]
    L = CAL.Layout(rng, th, (8, 8, 16), 1.0)
    assert L.ref.sum(-1).max() == 16 and L.U["zT"].shape[-1] == 8 and L.U["zC"].shape[-1] == 8
    # rho = 1: a null candidate on zT's seeds reproduces zT exactly; its matched random too (vs random = 0 per item)
    zt = CAL.icdf_counts(th, L.U["zT"])
    assert np.array_equal(L.draw(th, "zT"), zt) and np.array_equal(L.draw(th, "zT"), L.draw(th, "zT"))
    L0 = CAL.Layout(np.random.default_rng(3), th, (8, 8, 16), 0.0)
    assert not np.array_equal(L0.draw(th, "zT"), CAL.icdf_counts(th, L0.U["zT"]))


def test_coupling_size_and_power():
    res = CAL.calibrate(PARAMS, layouts=[(8, 8, 16)], item_counts=(90,), couplings=(0.0, 1.0),
                        gains=(4.0, 8.0, 12.0), reps=600, seed=5, include_natural=False)
    c0, c1 = _cell(res, "90", 0.0), _cell(res, "90", 1.0)
    for c in (c0, c1):
        assert c["fw_false_pass"]["97.5"] <= 0.05 + _mc(0.05, 600)
        assert c["boundary_fw_pass"]["97.5"] <= 0.05 + _mc(0.05, 600)
    p0 = dict(zip(c0["power"]["97.5"]["gains"], c0["power"]["97.5"]["power"]))
    p1 = dict(zip(c1["power"]["97.5"]["gains"], c1["power"]["97.5"]["power"]))
    assert p1[8.0] >= p0[8.0] - _mc(0.5, 600)                   # common random numbers never cost power
    assert res["summary"]["headline"]["coupling"] == 0.0


def test_bootstrap_agreement():
    bc = CAL.bootstrap_check(PARAMS, n_rep=24, n_boot=600, seed=5)
    assert bc["agreement"]["verdict"] >= 0.8
    for x in ("L_lo", "vr_lo", "ni_hi", "dC_hi"):
        assert bc["abs_diff_points"][x]["mean"] < 0.5


def test_health_records_path(tmp_path):
    rng = np.random.default_rng(1)
    items = {}
    for n in range(200):
        pc, pt = rng.beta(1, 0.5), 0.04
        ss = []
        for j in range(4):
            u = rng.random()
            if u < pt:
                ss.append({"j": j, "finish": "length", "n_tok": 81920, "correct": None})
            else:
                ok = int(rng.random() < pc)
                ss.append({"j": j, "finish": "stop", "n_tok": int(rng.choice([9000, 20000, 40000, 60000])),
                           "correct": ok})
        items[f"lcb{n:03d}"] = ss
    p = tmp_path / "health.json"
    p.write_text(json.dumps({"items": items}))
    h = CAL.load_health(p, ids=sorted(items))
    assert h["counts"].sum() == 800 and h["hard"].sum() > 20
    ph = h["prefix_hard"]
    assert ph["T16k"] >= ph["T32k"] >= ph["T64k"] >= ph["T80k"]
    res = CAL.calibrate(h, layouts=[(8, 8, 16)], item_counts=(60,), gains=(8.0, 16.0), reps=100, seed=2)
    ps = res["psets"][0]
    assert ps["source"] == "health" and ps["n_hard_observed"] == int(h["hard"].sum())
    assert {c["coupling"] for c in ps["cells"]} == {0.0}
    assert {c["items"] for c in ps["cells"]} == {"natural", "60"}
    md = CAL.to_markdown(res)
    assert "Health fit" in md and "Modelling assumptions" in md


def test_cli_params(tmp_path):
    out = tmp_path / "o"
    r = subprocess.run([sys.executable, "-I", str(REPO / "rse" / "lcb" / "calibrate.py"), "--params",
                        "pW=0.25,pT=0.03,n_items=282", "--out", str(out), "--reps", "60", "--layouts", "8/8/16",
                        "--items", "60", "--couplings", "0,1", "--boot-reps", "4", "--compact"], capture_output=True, text=True,
                       timeout=600, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads((out / "calibration.json").read_text())
    assert d["source"] == "params" and d["bootstrap_check"]["replicates"] == 4
    md = (out / "calibration.md").read_text()
    assert "Smallest true W->C gain" in md and "single 80k cap" in md
    assert d["design"]["cap"] == 81920 and d["design"]["couplings"] == [0.0, 1.0]


def test_parse_params_grid():
    p = CAL.parse_params("pW=0.15|0.25,pT=0.01|0.03|0.05|0.08,n_items=282")
    assert len(CAL.param_sets(p)) == 8 and p["pT"] == [0.01, 0.03, 0.05, 0.08]
    assert all(s["n_items"] == 282 for s in CAL.param_sets(CAL.parse_params("pW=0.2,pT=0.03")))
    for old in ("pW=0.2,pT=0.03,tau=0.01", "pW=0.2,pT=0.03,S32=0.1"):     # the old 64k -> 120k axes are refused
        with pytest.raises(SystemExit):
            CAL.parse_params(old)
    with pytest.raises(SystemExit):
        CAL.parse_params("pW=0.2,foo=1,pT=0.1")


def test_cli_ids_file_selects_the_run_L_E(tmp_path):
    """stage.calibrate_cmd passes its data layer's L_E ids (--ids-file): only those items are fitted (the mock data
    layer's ids are not in rse/data/sets_lcb.json, which silently fell back to every item, L_S included)."""
    rng = np.random.default_rng(4)
    items = {f"lcbm-e{k:03d}": [{"j": j, "finish": "stop", "n_tok": 1000, "correct": int(j == 0 or rng.random() < 0.4)}
                                for j in range(4)] for k in range(40)}
    for k in range(40):                                  # >= 1 W each: every L_E item is hard
        items[f"lcbm-e{k:03d}"][1]["correct"] = 0
    items.update({f"lcbm-s{k:03d}": [{"j": j, "finish": "stop", "n_tok": 1000, "correct": 1} for j in range(4)]
                  for k in range(40)})
    hp, idp = tmp_path / "health.json", tmp_path / "ids.json"
    hp.write_text(json.dumps({"items": items}))
    idp.write_text(json.dumps(sorted(i for i in items if "-e" in i)))
    out = tmp_path / "o"
    assert CAL.main(["--health", str(hp), "--ids-file", str(idp), "--out", str(out), "--reps", "40", "--layouts",
                     "8/8/16", "--items", "30", "--boot-reps", "0", "--compact"]) == 0
    ps = json.loads((out / "calibration.json").read_text())["psets"][0]
    assert ps["n_items"] == 40 and ps["n_hard_observed"] == 40 and not ps["notes"]


def test_config_constants_are_used_not_a_silent_fallback():
    from rse.lcb import config as LC
    assert CAL.LC is LC and CAL.CAP_80K == LC.CAP_80K == 81920
