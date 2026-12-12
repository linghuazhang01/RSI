"""rse.b32.calibrate: the 0-GPU calibration of the b32 gate (fixed 32k budget). Precision fit of the math prior,
the null false pass (Bonferroni family of two), the guard false-fail at 2 vs 8 samples, the smallest detectable gain
falling with |H|, the random-equivalent edit not passing, the health input path and the CLI outputs."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.b32 import calibrate as CA  # noqa: E402

REPS = 600


def _mc(p: float, n: int = REPS) -> float:
    return 3 * math.sqrt(p * (1 - p) / n)


@pytest.fixture(scope="module")
def math_cal():
    return CA.calibrate("math", h_sizes=(80, 200), reps=REPS, seed=5)


def _cell(res, items, pi=0):
    return next(c for c in res["psets"][pi]["cells"] if c["items"] == items)


def test_beta_moment_and_precision_fit():
    rng = np.random.default_rng(0)
    x = rng.beta(0.7 * 2.0, 0.3 * 2.0, size=400000)
    assert abs(CA.beta_moment(0.7, 2.0, 3) - float((x ** 3).mean())) < 3e-3
    ps = CA.prior_psets("math")
    assert len(ps) == 1
    s = ps[0]["precision"]
    assert abs(CA.p_all_c(0.729, 0.231, s, 14) - 272 / 600) < 1e-9 and 0.1 < s < 10
    # decreasing in the precision: pC at s -> 0, pC^k at s -> inf
    assert CA.p_all_c(0.729, 0.231, 0.1, 14) > CA.p_all_c(0.729, 0.231, 1.0, 14) > CA.p_all_c(0.729, 0.231, 50, 14)
    with pytest.raises(SystemExit):
        CA.fit_precision(0.729, 0.231, 14, 0.9)                # above pC: unreachable
    labels = [p["label"] for p in CA.prior_psets("code")]
    assert [p["precision"] for p in CA.prior_psets("code")] == [1.0, 0.5, 2.0] and len(labels) == 3
    with pytest.raises(SystemExit):
        CA.prior_psets("chemistry")


def test_population_selection_rule():
    rng = np.random.default_rng(1)
    ps = dict(CA.prior_psets("math")[0])
    pop = CA.population_prior(rng, ps, 50, 80, 100)
    assert pop["H"].shape == (50, 80, 3) and pop["V"].shape == (50, 100, 3)
    # H items are selected on >= 1 non-C of 4: lower C on average than V items (all 4 C)
    assert pop["H"][..., 0].mean() < pop["V"][..., 0].mean() - 0.2
    assert np.allclose(pop["H"].sum(-1), 1.0)


def test_null_false_pass_within_bonferroni_family(math_cal):
    for c in math_cal["psets"][0]["cells"]:
        assert c["false_pass"]["null_run"] <= 0.05 + _mc(0.05)
        assert c["scenarios"]["null"]["effect"]["pass"] <= 0.025 + _mc(0.025)
    assert math_cal["summary"]["max_null_run_false_pass"] <= 0.05 + _mc(0.05)


def test_random_equivalent_does_not_pass(math_cal):
    for c in math_cal["psets"][0]["cells"]:
        for g, v in c["false_pass"]["random_equivalent_run"].items():
            assert v <= 0.05 + _mc(0.05), (g, v)
        # the same gain on a candidate alone (random null) is detected far more often
        assert c["scenarios"]["gain_T+15"]["effect"]["pass"] > 0.5


def test_guard_false_fail_two_vs_eight(math_cal):
    for c in math_cal["psets"][0]["cells"]:
        ff = c["guard"]["false_fail"]
        # V items are all-C on 4 samples (pC ~ 0.96): at 2 samples per item the one-sided 95% bound misses -3 points
        # for a no-effect candidate far more often than at the default 8 (spec flag F2)
        assert ff["2"] > max(0.1, 3 * ff["8"]) and ff["4"] <= ff["2"], ff
        assert ff["8"] <= 0.1, ff
        catch = c["guard"]["catch"]
        assert catch["8"]["8"] > catch["3"]["8"] and catch["8"]["8"] > 0.8
        assert c["guard"]["combined_pass"]["8"] < c["guard"]["combined_pass_no_harm"]


def test_min_detectable_decreases_with_h(math_cal):
    p80, p200 = (_cell(math_cal, n)["power"]["gain_T"] for n in ("80", "200"))
    assert p200["min_gain_interp"] is not None and p80["min_gain_interp"] is not None
    assert p200["min_gain_interp"] < p80["min_gain_interp"]
    pw = dict(zip(p200["gains"], p200["power"]))
    assert pw[2.0] < pw[10.0] <= pw[30.0] + 1e-9
    nat = _cell(math_cal, "natural")
    ps = math_cal["psets"][0]
    assert nat["n_H"] == ps["natural_H"] and 100 < ps["natural_H"] < 160     # ~43% of 285 E items
    assert nat["n_V"] == 285 - ps["natural_H"]
    assert _cell(math_cal, "80")["n_V"] == round(80 * (1 - ps["p_H"]) / ps["p_H"])


def test_deterministic_and_code_prior():
    kw = dict(h_sizes=(80,), reps=80, seed=3, include_natural=False, gains=(5.0, 10.0))
    a, b = CA.calibrate("code", **kw), CA.calibrate("code", **kw)
    assert json.dumps(a["psets"], sort_keys=True, default=str) == json.dumps(b["psets"], sort_keys=True, default=str)
    assert len(a["psets"]) == 3 and a["source"] == "prior:code"
    assert "OPTIMISTIC" in a["psets"][0]["note"]


def test_health_input_and_vacuous_guard():
    rng = np.random.default_rng(4)
    samples = {}
    for k in range(120):
        p = rng.uniform(0.2, 1.0)
        ss = []
        for j in range(4):
            u = rng.random()
            o = "C" if u < p else ("T" if u < p + (1 - p) * 0.8 else "W")
            ss.append({"j": j, "finish": "length" if o == "T" else "stop", "n_tok": 32768 if o == "T" else 9000,
                       "correct": None if o == "T" else int(o == "C")})
        samples[f"e{k:03d}"] = ss
    hin = CA.load_health(samples, ids=sorted(samples))
    nH = int(hin["H"].sum())
    res = CA.calibrate(hin, h_sizes=(80,), reps=100, seed=1, gains=(5.0, 10.0, 20.0))
    nat = _cell(res, "natural")
    assert res["source"] == "health" and nat["n_H"] == nH and nat["n_V"] == 120 - nH
    assert _cell(res, "80")["n_H"] == 80
    # every item has a non-C sample: V is empty, the guard is vacuous
    allbad = {i: [dict(s, finish="length", n_tok=32768, correct=None) for s in ss] for i, ss in samples.items()}
    res = CA.calibrate(CA.load_health(allbad), h_sizes=(80,), reps=50, seed=1, gains=(5.0,))
    g = _cell(res, "natural")["guard"]
    assert g["vacuous"] and g["false_fail"]["8"] is None and _cell(res, "natural")["n_V"] == 0


def test_cli_writes_outputs(tmp_path):
    r = subprocess.run([sys.executable, "-I", str(REPO / "rse" / "b32" / "calibrate.py"), "--prior", "math",
                        "--reps", "60", "--sizes", "80", "--out", str(tmp_path)], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads((tmp_path / "calibration.json").read_text())
    md = (tmp_path / "calibration.md").read_text()
    assert d["design"]["h_sizes"] == [80] and d["design"]["guard_samples"] == [2, 4, 8]
    assert "Smallest detectable dC_H" in md and "Solved-item guard" in md and "random-eq" in md
