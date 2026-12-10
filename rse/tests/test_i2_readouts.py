"""iter-2 readouts, hard-set selection, exclusions, Hc_pool and step-0 helpers (CPU only).

The regression fixture rse/tests/data/i2_iter1_outcomes.json holds only the iter-1 outcomes at 64k (one letter C / W / T
per sample, in j order) of the 7 zero-adapter reference replicas on E_a and E_b and of H_t03 on E_a, with the ids
replaced by sha256(id)[:12]; no problem text.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.i2 import config as K  # noqa: E402
from rse.i2 import outcomes as O  # noqa: E402

FIX = Path(__file__).parent / "data" / "i2_iter1_outcomes.json"
CAP = K.CAP_64K


def _sample(j: int, o: str) -> dict:
    if o == "T":
        return {"j": j, "finish": "length", "n_tok": CAP, "correct": None}
    return {"j": j, "finish": "stop", "n_tok": 1000, "correct": 1 if o == "C" else 0}


def _records(stage: str, model: str, enc: dict) -> O.Records:
    r = O.Records(stage, model)
    for i, s in enc.items():
        r.add(i, [_sample(j, o) for j, o in enumerate(s)], model)
    return r


@pytest.fixture(scope="module")
def fix():
    return json.loads(FIX.read_text())


def _zero(fix, st):
    return [_records(f"iter0:{st}", f"zero_r{k}", fix["sets"][st][f"zero_r{k}"]) for k in range(7)]


def _pool(recs, model="ref"):
    p = recs[0]
    for r in recs[1:]:
        p = p.merged(r, model)
    return p


def test_fixture_small_and_textless():
    assert FIX.stat().st_size < 1_000_000
    d = json.loads(FIX.read_text())
    for st in d["sets"].values():
        for m in st.values():
            assert all(len(i) == 12 and set(v) <= set("CWT") for i, v in m.items())


def test_regression_eb_reference(fix):
    pool = _pool(_zero(fix, "E_b"))
    ids = sorted(pool.samples)
    s = O.summary(pool, ids, CAP)
    assert (s["C"], s["W"], s["T"]) == (82.19, 6.5, 11.31)
    assert s["samples_per_item"] == 14 and s["n_items"] == 300


@pytest.mark.parametrize("st,n", [("E_b", 33), ("E_a", 41)])
def test_regression_hard_sizes(fix, st, n):
    z = _zero(fix, st)
    sel = z[0].merged(z[1], "sel")            # the first 4 reference samples (2 replicas x 2)
    assert len(O.select_hard(sel, sorted(sel.samples), CAP)) == n


def test_regression_h_t03_on_ea_hard(fix):
    z = _zero(fix, "E_a")
    sel = z[0].merged(z[1], "sel")
    comp = _pool(z[2:])
    ids = sorted(sel.samples)
    hard = O.select_hard(sel, ids, CAP)
    cand = _records("iter1:E_a", "H_t03", fix["sets"]["E_a"]["H_t03"])
    with pytest.raises(O.ReferenceStage):     # iter-1's reference is imported: not contemporaneous
        O.compare(cand, comp, hard, CAP, selection=sel)
    r = O.compare(cand, comp, hard, CAP, selection=sel, policy="iter1-regression")
    assert round(r["dC"]["point"], 2) == 5.37 and round(r["dT"]["point"], 2) == 0.0
    assert r["dC"]["lo"] <= r["dC"]["point"] <= r["dC"]["hi"]
    # L = dC - T_ref, B = min(dC, -dW) at the point estimate
    assert abs(r["L"]["point"] - (r["dC"]["point"] - r["T_ref"]["point"])) < 1e-3
    assert abs(r["B"]["point"] - min(r["dC"]["point"], -r["dW"]["point"])) < 1e-3
    # selection and comparison overlap: refused
    with pytest.raises(O.SampleOverlap):
        O.compare(cand, _pool(z), hard, CAP, selection=sel, policy="iter1-regression")


def test_outcome_truncation_wins_over_grade():
    assert O.outcome({"finish": "length", "n_tok": 10, "correct": 1}, CAP) == "T"
    assert O.outcome({"finish": "stop", "n_tok": CAP + 1, "correct": 1}, CAP) == "T"
    assert O.outcome({"finish": "stop", "n_tok": 5, "correct": 1}, CAP) == "C"
    with pytest.raises(SystemExit):
        O.outcome({"finish": "stop", "n_tok": 5, "correct": None}, CAP)


def test_unusable_candidate_is_zero_edit(fix):
    z = _zero(fix, "E_b")
    ref = _pool(z)
    ids = sorted(ref.samples)
    r = O.compare(None, ref, ids, CAP, n_boot=200)
    assert r["dC"]["point"] == 0 and r["dT"]["point"] == 0 and r["usable"] is False
    assert r["L"]["point"] == -r["T_ref"]["point"]


def test_vs_random_and_ni():
    ref, cand, rnd = O.Records("s", "ref"), O.Records("s", "c"), O.Records("s", "r")
    for n in range(40):
        i = f"i{n}"
        ref.add(i, [_sample(j, "W") for j in range(4)], "z")
        cand.add(i, [_sample(j, "C") for j in range(2)], "c")
        rnd.add(i, [_sample(j, "W") for j in range(2)], "r")
    r = O.compare(cand, ref, sorted(ref.samples), CAP, random=rnd, n_boot=200, ni_margin=3.0)
    assert r["dC"]["point"] == 100 and r["vs_random_dC"]["lo"] == 100 and r["ni"]["pass"]
    assert r["random_B"] == 0.0


def test_pooling_other_stage_refused():
    a, b = O.Records("s1", "a"), O.Records("s2", "b")
    with pytest.raises(O.ReferenceStage):
        a.merged(b)


# ---------------------------------------------------------------- exclusions
def test_exclusion_rules():
    from rse.i2 import exclusions as X
    w = {"finish": "stop", "correct": 0, "answer_text": "so \\boxed{1,000}"}
    assert [h["rule"] for h in X.rule_hits({"id": "a", "prompt": "Find n.", "reference": "1000"}, [w])] == \
        ["R1_format_mismatch"]
    # a 20-digit gold that a float64 round trip CHANGES is not the float signature (R2 needs it unchanged)
    assert int(float(12345678901234567890)) != 12345678901234567890
    assert X.rule_hits({"id": "b", "prompt": "p", "reference": "12345678901234567890"}, []) == []
    fig = {"id": "c", "prompt": "In the figure shown below, find x.", "reference": "3"}
    assert [h["rule"] for h in X.rule_hits(fig, [{"finish": "stop", "correct": 0}])] == ["R3_figure_missing"]
    assert X.rule_hits(fig, [{"finish": "stop", "correct": 1}]) == []          # solved from the text: kept
    assert X.rule_hits(dict(fig, prompt=fig["prompt"] + " [asy]draw(...);[/asy]"), [{"finish": "stop", "correct": 0}]) == []


def test_r2_gold_float_signature():
    from rse.i2 import exclusions as X
    v = int(float(10 ** 18))
    assert X.rule_hits({"id": "x", "prompt": "", "reference": str(v)}, [])[0]["rule"] == "R2_gold_float"
    assert X.rule_hits({"id": "x", "prompt": "", "reference": str(10 ** 18 + 1)}, []) == []


def test_reviewed_list_hash_and_hdev(tmp_path):
    from rse.i2 import exclusions as X
    from rse.i2 import sets2 as S2
    rev = X.load_reviewed()
    bad = {it["id"] for it in rev["items"] if it["judgement"] in X.EXCLUDE_JUDGEMENTS}
    assert len(rev["items"]) == 39 and len(bad) == 36          # revision 2: first audit + second opinion + resolution
    assert rev["revision"] == 2
    keep = {it["id"] for it in rev["items"] if it["judgement"] == "genuinely_hard"}
    assert {i[5:13] for i in keep} == {"b216438a", "82328e3a", "d1e6ecfb"}
    for it in rev["items"]:
        assert it["second_verdict"] and it["first_judgement"] and isinstance(it["agreement"], bool)
    assert sum(not it["agreement"] for it in rev["items"]) == 10
    hd = S2.load_hdev()
    assert len(hd["ids"]) == 69 and not (set(hd["ids"]) & bad) and hd["n_hard"] == 105
    assert keep <= set(hd["ids"])
    d = json.loads(X.REVIEWED.read_text())
    d["items"][0]["judgement"] = "genuinely_hard" if d["items"][0]["judgement"] != "genuinely_hard" else "unclear"
    p = tmp_path / "edited.json"
    p.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited after review"):
        X.load_reviewed(p)


def test_apply_records_reasons():
    from rse.i2 import exclusions as X
    items = {"a": {"id": "a", "prompt": "Find n.", "reference": "5"},
             "b": {"id": "b", "prompt": "Find n.", "reference": "7"}}
    sel = {"a": [{"finish": "stop", "correct": 0, "answer_text": "\\boxed{5}"}], "b": []}
    rev = {"items": [{"id": "b", "judgement": "problem_or_gold", "reason": "gold wrong"}], "items_sha256": "h"}
    r = X.apply(["a", "b"], items, sel, rev)
    assert r["kept"] == [] and [e["id"] for e in r["excluded"]] == ["a", "b"]
    assert r["excluded"][1]["reasons"][0]["source"] == "reviewed"


def test_exclusion_policy_unresolved_excluded_unclear_refused(tmp_path):
    """Revision 2 policy: 'unresolved' is excluded (a hard set must not hold an untrusted gold); the revision-1 keep
    judgement 'unclear' is no longer accepted."""
    from rse.i2 import exclusions as X
    items = {i: {"id": i, "prompt": "Find n.", "reference": "5"} for i in ("a", "b", "c")}
    rev = {"items": [{"id": "a", "judgement": "unresolved", "reason": "?"},
                     {"id": "b", "judgement": "genuinely_hard", "reason": "gold right"}], "items_sha256": "h"}
    r = X.apply(["a", "b", "c"], items, {}, rev)
    assert r["kept"] == ["b", "c"] and [e["id"] for e in r["excluded"]] == ["a"]
    p = tmp_path / "rev.json"
    X.write_reviewed([{"id": "a", "judgement": "unclear", "reason": "?"}], p, {"version": "t"})
    with pytest.raises(SystemExit, match="unknown judgement"):
        X.load_reviewed(p)
    X.write_reviewed([{"id": "a", "judgement": "unresolved", "reason": "?"}], p, {"version": "t"})
    assert X.load_reviewed(p)["items"][0]["judgement"] == "unresolved"


# ---------------------------------------------------------------- O.compare: bootstrap internals and caps (real path)
def _recs_rates(stage, model, rates_per_item, n):
    """Records with exactly round(rate * n) C / W / T samples per item (deterministic)."""
    r = O.Records(stage, model)
    for i, (c, w, t) in rates_per_item.items():
        nc, nw = round(c * n), round(w * n)
        out = ["C"] * nc + ["W"] * nw + ["T"] * (n - nc - nw)
        r.add(i, [_sample(j, o) for j, o in enumerate(out)], model)
    return r


def test_compare_recomputes_B_and_L_inside_each_resample():
    """B = min(dC, -dW) and L = dC - T_ref are computed INSIDE every bootstrap resample (one shared item index), not
    from the marginal bounds: with dC and -dW anti-correlated across items the two differ."""
    ids = [f"i{n}" for n in range(30)]
    ref = _recs_rates("s", "ref", {i: (0.25, 0.5, 0.25) for i in ids}, 4)
    # half the items: T -> C (dC = +25, dW = 0); the other half: W -> T (dC = 0, dW = -25). dC and -dW are
    # anti-correlated over items, so min(dC, -dW) per resample is below both marginal upper bounds
    cand = {}
    for n, i in enumerate(ids):
        cand[i] = (0.5, 0.5, 0.0) if n % 2 else (0.25, 0.25, 0.5)
    cand = _recs_rates("s", "c", cand, 4)
    idx = O.item_index(len(ids), 500, 3)
    r = O.compare(cand, ref, ids, CAP, idx=idx)
    rr = O.rates(ref.counts(ids, CAP))
    rc = O.rates(cand.counts(ids, CAP))
    d = (rc - rr) * 100
    dCb, dWb = d[idx, 0].mean(1), d[idx, 1].mean(1)
    Bb = np.minimum(dCb, -dWb)
    assert r["B"]["lo"] == round(float(np.quantile(Bb, 0.05)), 4)
    assert r["B"]["hi"] == round(float(np.quantile(Bb, 0.95)), 4)
    Lb = dCb - rr[idx, 2].mean(1) * 100
    assert r["L"]["lo"] == round(float(np.quantile(Lb, 0.05)), 4)
    # not the min of the marginal bounds
    naive_hi = min(r["dC"]["hi"], -r["dW"]["lo"])
    assert r["B"]["hi"] < naive_hi - 1.0
    assert r["B"]["point"] == 12.5 and r["dC"]["point"] == 12.5 and r["dW"]["point"] == -12.5


def test_prefix_readouts_64k_from_120k_trajectories():
    """A 120k trajectory read at 64k: finished after 65,536 tokens = T at 64k, C / W at 120k; exactly 65,536 = finished."""
    def s(j, n_tok, finish="stop", correct=1):
        return {"j": j, "finish": finish, "n_tok": n_tok, "correct": correct}
    ref, cand = O.Records("s", "ref"), O.Records("s", "c")
    for n in range(20):
        i = f"i{n}"
        ref.add(i, [s(0, 1000), s(1, 1000, correct=0), s(2, K.CAP_120K, "length", None), s(3, 1000)], "z")
        cand.add(i, [s(0, 90000), s(1, K.CAP_64K)], "c")         # long but finished: C at 120k; 64k: T and C
    ids = sorted(ref.samples)
    r120 = O.compare(cand, ref, ids, K.CAP_120K, n_boot=100)
    r64 = O.compare(cand, ref, ids, K.CAP_64K, n_boot=100)
    assert r120["C_cand"] == 100.0 and r120["T_cand"]["point"] == 0.0
    assert r64["C_cand"] == 50.0 and r64["T_cand"]["point"] == 50.0
    assert r64["T_ref"]["point"] == r120["T_ref"]["point"] == 25.0
    assert r120["dC"]["point"] == 50.0 and r64["dC"]["point"] == 0.0
    assert abs(r64["L"]["point"] - (r64["dC"]["point"] - 25.0)) < 1e-9
    assert O.outcome(s(0, 90000), K.CAP_64K) == "T" and O.outcome(s(0, 90000), K.CAP_120K) == "C"


# ---------------------------------------------------------------- Hc_pool and shards
def test_hconf_manifest_disjoint_and_overlap_refused(tmp_path):
    from rse import sets as SE
    from rse.i2 import sets2 as S2
    hc = S2.load_hconf(extra_used={"H_dev": S2.load_hdev()["ids"]})
    assert hc["n"] == 1200 and len(set(hc["ids"])) == 1200
    for r in ("S", "P", "E_a", "E_b"):
        assert not set(hc["ids"]) & set(SE.role(r))
    d = json.loads(S2.MANIFEST2.read_text())
    d["ids"] = sorted(d["ids"][1:] + [sorted(SE.role("E_b"))[0]])
    d["sha256"] = S2.sha_ids(d["ids"])
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="overlaps a used role"):
        S2.load_hconf(p)
    with pytest.raises(SystemExit, match="overlaps a used role"):
        S2.check_disjoint(hc["ids"][:3], {"H_dev": hc["ids"][:1]})


def test_shards_balanced_and_stable():
    from rse.i2 import score as SC2
    ids = [f"x{n}" for n in range(75)]
    a, b = SC2.shard_of(ids, 7), SC2.shard_of(list(reversed(ids)), 7)
    assert a == b
    sizes = np.bincount(list(a.values()), minlength=7)
    assert sizes.max() - sizes.min() <= 1
    assert SC2.blocks_of(4) == [0, 1]
    with pytest.raises(SystemExit):
        SC2.blocks_of(3)


def test_context_check_refuses_overlong(monkeypatch):
    from rse.i2 import score as SC2
    assert SC2.check_context(["a"], "H_dev", K.CAP_120K, mock=True)["need"] <= K.MAX_MODEL_LEN
    with pytest.raises(SystemExit, match="max_model_len"):
        SC2.check_context(["a"], "H_dev", K.MAX_MODEL_LEN, mock=True)


# ---------------------------------------------------------------- step 0 helpers
def test_dirichlet_prior_mean():
    from rse.i2 import step0 as S
    c = np.array([[10, 2, 2], [14, 0, 0], [0, 7, 7], [12, 1, 1]], dtype=float)
    p = S.fit_dirichlet(c)
    a = np.array(p["alpha"])
    assert np.allclose(a / a.sum(), c.sum(0) / c.sum(), atol=1e-6)


def test_effect_models():
    from rse.i2 import step0 as S
    th = np.array([[0.6, 0.2, 0.2], [0.3, 0.5, 0.2]])
    q = th[:, 0] / (th[:, 0] + th[:, 1])
    g = S.apply_effect(th, np.ones(2), q, None, "gain", 8.0)
    assert abs((g[:, 0] - th[:, 0]).mean() * 100 - 8.0) < 1e-9 and np.allclose(g.sum(1), 1)
    sh = S.apply_effect(th, np.ones(2), q, None, "shorter", 0.5)
    assert np.allclose(sh[:, 1], th[:, 1]) and (sh[:, 2] < th[:, 2]).all()
    # 'shorter' never has positive expected L (dC <= T_ref)
    assert ((sh[:, 0] - th[:, 0]) <= th[:, 2] + 1e-12).all()
    t120 = S.to120(th, 0.4, q)
    assert np.allclose(t120.sum(1), 1) and np.allclose(t120[:, 2], 0.4 * th[:, 2])


def test_step0_gate_and_screen_rule():
    from rse.i2 import step0 as S
    n = 120
    ref = np.tile([0.6, 0.3, 0.1], (n, 1))
    good = np.tile([0.85, 0.05, 0.1], (n, 1))
    rng = np.random.default_rng(0)
    noisy = lambda m: np.clip(m + rng.normal(0, 0.01, m.shape), 0, 1)  # noqa: E731
    assert S.gate(ref, noisy(good), ref, 3.0)["verdict"] == "pass"
    assert S.gate(ref, noisy(ref), ref, 3.0)["verdict"] == "reject"
    sr = S.screen_rule(ref, [good, ref], [ref, ref])
    assert sr["finalist"] == 0 and sr["eligible"] == [True, False]
    long = np.tile([0.85, 0.0, 0.15], (n, 1))      # truncation +5 points: blocked by the loose rule
    assert S.screen_rule(ref, [long], [ref])["finalist"] is None


def test_recommendation_file_not_applied_until_approved(monkeypatch, tmp_path):
    rec = json.loads(K.RECOMMENDATION.read_text())
    assert rec["approved"] is False
    monkeypatch.delenv("RSE_I2_CONF", raising=False)
    c = K.confirmation_counts()
    assert (c["ref_samples"], c["finalist_samples"], c["random_samples"], c["ni_margin_points"]) == (16, 8, 8, 3.0)
    p = tmp_path / "rec.json"
    p.write_text(json.dumps(dict(rec, approved=True, confirmation={"ref_samples": 24, "finalist_samples": 12,
                                                                    "random_samples": 12, "ni_margin_points": 3.0})))
    monkeypatch.setattr(K, "RECOMMENDATION", p)
    monkeypatch.setattr(K.C, "REPO", tmp_path)
    c = K.confirmation_counts()
    assert (c["ref_samples"], c["finalist_samples"], c["random_samples"]) == (24, 12, 12)
    monkeypatch.setenv("RSE_I2_CONF", '{"ref_samples": 6}')
    with pytest.raises(SystemExit, match="split evenly"):
        K.confirmation_counts()


def test_cap_constant():
    assert K.CAP_120K == 122880 and K.CAP_64K == 65536
    assert K.CAP_120K + K.BF_SLACK + 8000 <= K.MAX_MODEL_LEN


# ---------------------------------------------------------------- step 0, revision 2 (CPU, real code paths)
def test_screen_rule_random_tiebreak():
    from rse.i2 import step0 as S
    n = 50
    ref = np.tile([0.6, 0.3, 0.1], (n, 1))
    good = np.tile([0.8, 0.1, 0.1], (n, 1))
    assert S.screen_rule(ref, [good, good], [ref, ref])["finalist"] == 0            # no rng: first in order
    rng = np.random.default_rng(0)
    picks = {S.screen_rule(ref, [good, good, ref], [ref, ref, ref], rng=rng)["finalist"] for _ in range(60)}
    assert picks == {0, 1}                                                         # ties at random, never the null
    better = np.tile([0.85, 0.05, 0.1], (n, 1))
    assert {S.screen_rule(ref, [good, better], [ref, ref], rng=rng)["finalist"] for _ in range(20)} == {1}


def test_gate_equals_bounds_and_verdict():
    from rse.i2 import step0 as S
    rng = np.random.default_rng(1)
    th = rng.dirichlet([3, 1, 1], size=80)
    ref, fin, rnd = (S.rates_of(S.draw_outcomes(rng, th, k)) for k in (16, 8, 8))
    g = S.gate(ref, fin, rnd, 3.0)
    b = S.gate_bounds(ref, fin, rnd)
    assert g["verdict"] == S.verdict(b, 3.0) and all(g[k] == b[k] for k in b)
    assert S.verdict({"L_lo": 1, "vr_lo": 1, "ni_hi": 2.9, "dC_hi": 9}, 3.0) == "pass"
    assert S.verdict({"L_lo": 1, "vr_lo": 1, "ni_hi": 3.1, "dC_hi": 4.9}, 3.0) == "reject"
    assert S.verdict({"L_lo": -1, "vr_lo": 1, "ni_hi": 0, "dC_hi": 5.0}, 3.0) == "unresolved"


def test_gain_is_mean_over_all_items_defective_included():
    from rse.i2 import step0 as S
    th = np.array([[0.6, 0.3, 0.1], [0.3, 0.6, 0.1], [0.2, 0.7, 0.1], [0.5, 0.4, 0.1]])
    valid = np.array([1.0, 1.0, 0.0, 0.0])                     # the last two are defective: never fixed
    q = th[:, 0] / (th[:, 0] + th[:, 1])
    g = S.apply_effect(th, valid, q, None, "gain", 10.0)
    d = (g[:, 0] - th[:, 0]) * 100
    assert abs(d.mean() - 10.0) < 1e-9 and d[2] == 0 and d[3] == 0
    g = S.apply_effect(th, valid, q, None, "gain", 40.0)        # more than the valid W mass (22.5): capped, g = 1
    assert np.allclose(g[:2, 1], 0) and abs((g[:, 0] - th[:, 0]).mean() * 100 - 22.5) < 1e-9


def test_rule_detection_from_two_selection_samples():
    from rse.i2 import step0 as S
    pd = {"r_always": np.array([True, False, False, False]), "r3": np.array([False, True, False, False]),
          "r1": np.array([False, False, True, False]), "p_w": np.array([0.0, 0.0, 1.0, 0.0])}
    rng = np.random.default_rng(0)
    idx = np.array([0, 1, 1, 2, 2, 3])
    selc = np.array([[2, 0, 0], [0, 1, 1], [1, 1, 0], [1, 1, 0], [1, 0, 1], [0, 2, 0]], dtype=float)
    d = S.detected(rng, pd, idx, selc)
    # R2 always; R3 only without a C; R1 only with a W sample (p_w = 1); no rule: never
    assert d.tolist() == [True, True, False, True, False, False]
    pd["p_w"][2] = 0.5
    hits = np.mean([S.detected(rng, pd, np.array([2]), np.array([[0, 2, 0]], dtype=float))[0] for _ in range(4000)])
    assert abs(hits - 0.75) < 0.03                              # 1 - (1 - 0.5)^2


def test_rule_spec_from_audit():
    from rse.i2 import step0 as S
    rows = [{"id": "a", "gold": "1", "n_finished": 4, "answers": [["1:00", 3], ["2", 1]], "rules": ["R1_format_mismatch"]},
            {"id": "b", "gold": "7", "n_finished": 2, "answers": [["8", 2]], "rules": []},
            {"id": "c", "gold": "12345678901234567168", "n_finished": 0, "answers": [], "rules": ["R2_gold_float"]}]
    sp = S.rule_spec_from_audit(rows)
    assert set(sp) == {"a", "c"} and sp["a"]["p_w"] == 0.75 and sp["c"] == {"rules": ["R2_gold_float"], "p_w": 0.0}


@pytest.fixture(scope="module")
def iter1_tree(tmp_path_factory, fix):
    """The regression fixture written in the iter-1 score layout read by step0.zero_records (T = truncated at every
    cap, C / W finished at 1,000 tokens)."""
    root = tmp_path_factory.mktemp("iter1")
    for st, sub in (("E_a", "hist"), ("E_b", "main")):
        for k in range(7):
            d = root / sub / "score" / "reference" / "gen" / f"zero_r{k}"
            d.mkdir(parents=True)
            d.joinpath("records.jsonl").write_text("".join(
                json.dumps({"id": i, "samples": [_sample(j, o) for j, o in enumerate(v)]}) + "\n"
                for i, v in fix["sets"][st][f"zero_r{k}"].items()))
    return root


def test_tau_extrapolation_hconf_rule_regression(iter1_tree):
    """H_conf's rule (2 samples of one replica select, the other 12 measure): 222 + 182 = 404 item-replica pairs,
    T64 = 18.58% (the reviewer's re-derivation); H_dev's rule (same 14): 56 + 49 items, T64 20.0% / 25.8%."""
    from rse.i2 import step0 as S
    te = S.tau_extrapolation(iter1_tree)
    assert te["E_a_hconf_rule"]["items"] == 222 and te["E_b_hconf_rule"]["items"] == 182
    assert te["all_hconf_rule"]["items"] == 404 and te["all_hconf_rule"]["samples"] == 404 * 12
    assert abs(te["all_hconf_rule"]["S64"] - 0.1858) < 1e-4
    assert te["E_a_hdev_rule"]["items"] == 56 and te["E_b_hdev_rule"]["items"] == 49
    assert te["E_a_hdev_rule"]["S64"] == 0.2003 and te["E_b_hdev_rule"]["S64"] == 0.258
    assert "E_a_hard" not in te


def test_hconf_draw_replica_rotation(iter1_tree):
    """Replica mode: an H_conf item is selected on ITS replica's 2 actual samples; theta comes from the posterior of
    the other 12 (alpha + n - n_k)."""
    from rse.i2 import step0 as S
    pd = S.pool_data(iter1_tree, {"items": []})
    assert pd["rep"].shape == (600, 7, 3) and (pd["rep"].sum(2) == 2).all() and len(pd["hdev"]) == 105
    alpha = np.array(S.fit_dirichlet(pd["counts"])["alpha"])
    hc = S.hconf_draw(np.random.default_rng(0), pd, alpha, 3000, "replica")
    sel = pd["rep"][hc["idx"], hc["replica"]]
    assert (hc["selection_counts"] == sel).all() and (hc["hard"] == (sel[:, 1] >= 1)).all()
    assert abs(hc["hard"].mean() - 404 / 4200) < 0.02
    # items whose other 12 samples are all C get theta concentrated on C
    allc = (pd["counts"][hc["idx"]] - sel)[:, 0] == 12
    assert hc["theta"][allc, 0].mean() > 0.85
    hf = S.hconf_draw(np.random.default_rng(0), pd, alpha, 3000, "fresh")
    assert hf["replica"] is None and (hf["selection_counts"].sum(1) == 2).all()


def test_calibration_end_to_end_on_cpu(iter1_tree):
    """calibrate / recommend / gain_threshold / hconf_t64_check / bootstrap_check / calibration_md on the fixture
    tree (few replicates): the real code path, no mock."""
    from rse.i2 import step0 as S
    ids = sorted(json.loads(FIX.read_text())["sets"]["E_a"]["zero_r0"])
    rev = {"items": [{"id": ids[0], "judgement": "problem_or_gold", "reason": "t"}]}
    spec = {ids[1]: {"rules": ["R2_gold_float"], "p_w": 0.0}}
    cfg = {"plan_16/8/8": S.CONFIGS["plan_16/8/8"], "2xitems_16/8/8": S.CONFIGS["2xitems_16/8/8"]}
    cal = S.calibrate(iter1_tree, reps=6, configs=cfg, margins=(3.0,), taus=(0.03, 0.07), reviewed=rev, rule_ids=spec)
    assert cal["n_broken"] == 1 and cal["n_rule"] == 1 and cal["hconf_selection"] == "replica"
    row = next(r for r in cal["rows"] if r["scenario"] == "gain+8" and r["tau"] == 0.03 and r["config"] == "plan_16/8/8")
    assert row["screen_select"] == row["finalist_effect"]
    if row["finalist_effect"]:
        assert row["conditional_power"] == pytest.approx(row["pass_effect"] / row["finalist_effect"])
    assert row["pass_effect"] <= row["pass"] + 1e-12 and 0 < row["tau_real"] <= 0.03 + 1e-9
    assert set(cal["gain_realised"]) == {"gain+4", "gain+8", "gain+12", "gain+16", "gain+20"}
    rc, re2 = S.recommend(cal), S.recommend(cal, criterion="end_to_end")
    for t in ("0.03", "0.07"):
        for a, b in zip(rc[t]["all"], re2[t]["all"]):
            assert a["power"] == a["conditional_power"] and b["power"] == b["end_to_end"]
            assert b["end_to_end"] <= a["screen_select"] + 1e-12
    gt = S.gain_threshold(iter1_tree, reps=4, taus=(0.03,), gains=(4.0, 8.0, 30.0), reviewed=rev, rule_ids=spec)
    assert len(gt["rows"]) == 2 and all(len(r["power"]) == 3 for r in gt["rows"])
    w = gt["plan_16/8/8"]["hconf_W_valid_points"]
    assert gt["plan_16/8/8"]["realised_delta"][2] <= max(w, 30.0) and gt["plan_16/8/8"]["realised_delta"][0] <= 4.0
    chk = S.hconf_t64_check(iter1_tree, reps=5, rule_ids=spec)
    assert chk["empirical_hconf_rule"] == 0.1858 and 0 < chk["replica"]["T64_no_rule_removal"] < 1
    bc = S.bootstrap_check(n=4, root=iter1_tree, n_boot=200)
    assert set(bc["agreement"]) == {"L_lo", "vr_lo", "ni_hi", "dC_hi", "verdict"}
    res = {"main": cal, "recommendation": {"main": rc}, "recommendation_end_to_end": re2, "gain_threshold": gt,
           "tau_extrapolation": S.tau_extrapolation(iter1_tree), "hconf_t64_check": chk, "bootstrap_check": bc,
           "seconds": 0}
    md = S.calibration_md(res)
    assert "条件功效" in md and "H_conf 规则" in md and md.rstrip().splitlines()[-1].startswith("**结论（直白）**")


def test_audit_md_renders_reviewed_list():
    from rse.i2 import exclusions as X
    from rse.i2 import step0 as S
    rev = X.load_reviewed()
    rows = [{"role": it["role"], "id": it["id"], "gold": it["gold"], "n_finished": 1, "n_truncated": 13,
             "answers": [["x|y", 1]], "rules": []} for it in rev["items"]]
    md = S.audit_md(rows, rev)
    assert "剔除 **36 题**" in md and "**69 题**" in md and "不一致 10 题" in md
    assert "\\|3OA+4OB\\|" in md                     # a '|' inside a reason does not break the table
