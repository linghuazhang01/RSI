"""b32 evaluation, gate and follow-up (rse/b32/evaluate.py, rse/b32/gate.py): sample counts, the H / V / follow-up
seed layouts (blocks, CRN, no selection block), known-answer gate verdicts on synthetic Records (pass / reject /
unresolved / guard fail / vacuous V / not built), the flow identity dC = -dT - dW, the n_boot refusal, and the
orchestration of eval / solved / followup / gate with the data, scoring and lock layers replaced by small fakes."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.b32 import config as K  # noqa: E402
from rse.b32 import evaluate as EV  # noqa: E402
from rse.b32 import gate as G  # noqa: E402
from rse.i2 import outcomes as O  # noqa: E402

SEL = {"seed": 42, "blocks": [0, 1], "block_n": 2}


# ---------------------------------------------------------------- counts
def test_counts_default_and_overrides():
    c = EV.counts({})
    assert EV.counts_core(c) == {"cand_samples": 8, "random_samples": 8, "ref_samples": 16, "guard_samples": 8}
    assert "ni_margin_points" not in c
    c = EV.counts({K.GUARD_SAMPLES_ENV: "2"})
    assert c["guard_samples"] == 2 and K.GUARD_SAMPLES_ENV in c["source"]
    c = EV.counts({K.COUNTS_ENV: json.dumps({"cand_samples": 12, "random_samples": 12, "ref_samples": 24})})
    assert (c["cand_samples"], c["ref_samples"], c["guard_samples"]) == (12, 24, 8) and c["source"] == K.COUNTS_ENV
    c = EV.counts({K.COUNTS_ENV: json.dumps({"guard_samples": 4}), K.GUARD_SAMPLES_ENV: "4"})
    assert c["guard_samples"] == 4


@pytest.mark.parametrize("env", [
    {K.GUARD_SAMPLES_ENV: "3"},                                            # odd
    {K.GUARD_SAMPLES_ENV: "0"},                                            # < 2
    {K.COUNTS_ENV: json.dumps({"ni_margin_points": 3.0})},                 # the lcb NI margin is not part of b32
    {K.COUNTS_ENV: json.dumps({"random_samples": 6})},                     # random != candidate (lcb rule)
    {K.COUNTS_ENV: json.dumps({"cand_samples": 10, "random_samples": 10})},  # cand > ref / 2 (lcb rule)
    {K.COUNTS_ENV: json.dumps({"ref_samples": 18})},                       # ref does not split over zT / zC in 2s
    {K.COUNTS_ENV: json.dumps({"guard_samples": 4}), K.GUARD_SAMPLES_ENV: "6"},   # the two overrides disagree
    {K.COUNTS_ENV: "not json"},
])
def test_counts_refusals(env):
    with pytest.raises(SystemExit):
        EV.counts(env)


# ---------------------------------------------------------------- layouts
def test_eval_layout_default_and_custom():
    lay = EV.eval_layout(EV.counts({}), SEL)
    assert lay["zT"] == [2, 3, 4, 5] and lay["zC"] == [6, 7, 8, 9]
    assert lay["T1"] == lay["R-T1"] == [2, 3, 4, 5] and lay["C1"] == lay["R-C1"] == [6, 7, 8, 9]
    big = EV.eval_layout(EV.counts({K.COUNTS_ENV: json.dumps({"cand_samples": 12, "random_samples": 12,
                                                              "ref_samples": 24})}), SEL)
    assert big["zT"] == list(range(2, 8)) and big["zC"] == list(range(8, 14)) and big["C1"] == list(range(8, 14))
    small = EV.eval_layout(EV.counts({K.COUNTS_ENV: json.dumps({"cand_samples": 4, "random_samples": 4})}), SEL)
    assert small["T1"] == [2, 3] and small["C1"] == [6, 7]
    assert all(min(b) >= K.COMPARISON_FIRST_BLOCK for b in lay.values())


def test_layouts_refuse_a_selection_block():
    bad = dict(SEL, blocks=[0, 1, 2])
    with pytest.raises(SystemExit, match="selection block"):
        EV.eval_layout(EV.counts({}), bad)
    with pytest.raises(SystemExit, match="selection block"):
        EV.guard_layout(EV.counts({}), ["T1", "R-T1"], bad)
    with pytest.raises(SystemExit):
        EV.followup_layout(EV.counts({}), ["T1"], dict(SEL, blocks=[10]))


def test_guard_and_followup_layouts():
    cnt = EV.counts({})
    g = EV.guard_layout(cnt, ["T1", "R-T1", "C1", "R-C1"], SEL)
    assert set(g) == {"T1", "R-T1", "C1", "R-C1", "zV"} and all(b == [2, 3, 4, 5] for b in g.values())   # CRN
    assert EV.guard_blocks(EV.counts({K.GUARD_SAMPLES_ENV: "2"})) == [2]
    f = EV.followup_layout(cnt, ["T1", "C1"], SEL)
    assert f == {"T1": [10, 11], "C1": [10, 11], "zF": [10, 11]}
    used = {b for bl in EV.eval_layout(cnt, SEL).values() for b in bl}
    assert not used & set(f["zF"])                                   # fresh blocks: no evaluation seed reused
    big = EV.counts({K.COUNTS_ENV: json.dumps({"ref_samples": 24})})
    assert EV.followup_blocks(big) == [14, 15]


def test_built_names_and_rows():
    rows = {"T1": {"status": "ok", "path": "/a", "art_digest": "d", "mock_skill": 0.0},
            "R-T1": {"status": "ok", "paired_with": "T1"}, "C1": {"status": "failed"},
            "R-C1": {"status": "pair_unmatched", "paired_with": "C1"}}
    assert EV.built_names(rows) == ["T1", "R-T1"]
    r = EV.adapter_row(rows, "R-T1", [2, 3])
    assert r["samples"] == 4 and r["paired_with"] == "T1" and r["kind"] == "candidate"
    assert EV.zero_row("zV", [2, 3, 4, 5]) == {"name": "zV", "kind": "zero", "samples": 8}


# ---------------------------------------------------------------- synthetic Records
def _rec(stage, model, outcomes_by_item, j0=0, n_tok=1000):
    r = O.Records(stage, model, seed=42, block_n=2)
    for i, oc in outcomes_by_item.items():
        r.add(i, [{"j": j0 + k, "finish": "length" if o == "T" else "stop", "n_tok": K.CAP if o == "T" else n_tok,
                   "correct": None if o == "T" else int(o == "C")} for k, o in enumerate(oc)], model)
    return r


def _world(nH=40, nV=30, cand="CCCCCCCT", rand="CTCTCTCT", cand_v="CCCCCCCC", ref="CTCTCTCTCTCTCTCW"):
    H = [f"h{k:03d}" for k in range(nH)]
    V = [f"v{k:03d}" for k in range(nV)]
    w = {"H": H, "V": V,
         "ref": _rec("eval:x", "ref", {i: ref for i in H}, j0=4),
         "cand": _rec("eval:x", "T1", {i: cand for i in H}, j0=4),
         "rand": _rec("eval:x", "R-T1", {i: rand for i in H}, j0=4),
         "selH": _rec("health:y", "zero", {i: "CTWC" for i in H}, j0=0),
         "selV": _rec("health:y", "zero", {i: "CCCC" for i in V}, j0=0),
         "zV": _rec("solved:z", "zV", {i: "CCCCCCCC" for i in V}, j0=4),
         "candV": _rec("solved:z", "T1", {i: cand_v for i in V}, j0=4),
         "randV": _rec("solved:z", "R-T1", {i: "CCCCCCCC" for i in V}, j0=4)}
    w["idxH"] = O.item_index(nH, 400, seed=1)
    w["idxV"] = O.item_index(nV, 400, seed=2) if nV else None
    return w


def _judge(w, cand=True, V=True):
    return G.judge(w["cand"] if cand else None, w["rand"], w["ref"], w["H"], w["selH"], w["idxH"],
                   w["candV"] if V else None, w["randV"], w["zV"], w["V"] if V else [], w["selV"], w["idxV"])


def test_gate_pass_with_levels():
    r = _judge(_world())
    assert r["verdict"] == "pass" and all(r["criteria"][k] for k in ("dC_lo_gt_0", "vs_random_lo_gt_0",
                                                                     "guard_lo_gt_minus3"))
    assert r["readout_H"]["level"] == "one-sided 97.5%" and r["guard_V"]["level"] == "one-sided 95%"
    assert r["readout_H"]["cap"] == K.CAP == 32768
    # ref 16 samples: 8 C + 7 T + 1 W per item; candidate 7 C of 8 -> dC = 87.5 - 50
    assert abs(r["readout_H"]["dC"]["point"] - (87.5 - 50.0)) < 1e-6


def test_gate_reject_unresolved_guard_fail_vacuous():
    w = _world(cand="CTCTCTCT", ref="CTCTCTCTCTCTCTCT")                     # = the reference: dC 0 -> reject
    assert _judge(w)["verdict"] == "reject"
    w = _world(rand="CCCCCCCT")                                              # random as good as the candidate
    r = _judge(w)
    assert r["verdict"] == "unresolved" and not r["criteria"]["vs_random_lo_gt_0"] and r["criteria"]["dC_lo_gt_0"]
    w = _world(cand_v="CCCCTTTT")                                            # solved items lost: guard fails
    r = _judge(w)
    assert r["verdict"] == "unresolved" and not r["criteria"]["guard_lo_gt_minus3"]
    assert r["guard_V"]["dC"]["point"] == -50.0
    r = _judge(_world(nV=0, cand_v="CCCCTTTT"), V=False)                     # V empty: the guard is vacuous
    assert r["verdict"] == "pass" and r["guard_vacuous"] and r["guard_V"] is None
    r = _judge(_world(), cand=False)                                         # unusable candidate = the zero edit
    assert r["verdict"] == "reject" and r["readout_H"]["dC"]["point"] == 0 and not r["usable"]
    w = _world()                                                             # usable on H, guard-rejected on V:
    r = G.judge(w["cand"], w["rand"], w["ref"], w["H"], w["selH"], w["idxH"], None, w["randV"], w["zV"], w["V"],
                w["selV"], w["idxV"])                                        # no free guard pass
    assert r["verdict"] == "unresolved" and not r["criteria"]["guard_lo_gt_minus3"] and r["guard_unusable_on_V"]


def test_verdict_rule_order_and_thresholds():
    def rd(lo, hi, vr):
        return {"dC": {"point": (lo + hi) / 2, "lo": lo, "hi": hi}, "vs_random_dC": {"point": vr, "lo": vr, "hi": vr}}
    gd = {"dC": {"point": 0.0, "lo": -2.9, "hi": 1.0}}
    assert G.verdict_of(rd(0.1, 4.0, 0.1), gd, False)[0] == "pass"          # pass is checked before reject
    assert G.verdict_of(rd(0.0, 4.0, 0.1), gd, False)[0] == "reject"         # lo must be > 0, strictly
    assert G.verdict_of(rd(-1, 5.0, 0.1), gd, False)[0] == "unresolved"       # hi < 5 strictly for reject
    assert G.verdict_of(rd(1, 9, 1), {"dC": {"point": -2, "lo": -3.0, "hi": 0}}, False)[0] == "unresolved"
    assert G.verdict_of(rd(1, 9, 1), None, True)[0] == "pass"


def test_flows_identity():
    w = _world(cand="CCCCCWTT")
    r = _judge(w)
    rd, fl = r["readout_H"], r["flows"]
    assert abs(rd["dC"]["point"] + rd["dT"]["point"] + rd["dW"]["point"]) < 1e-6
    assert abs(fl["identity_residual"]) < 1e-3
    assert fl["T_to_C"] == {"point": -rd["dT"]["point"], "lo": -rd["dT"]["hi"], "hi": -rd["dT"]["lo"]}
    assert fl["W_to_C"]["point"] == -rd["dW"]["point"]
    assert r["mean_tokens_finished"]["cand"] == 1000.0


def test_judge_refuses_selection_overlap():
    w = _world()
    w["selH"] = _rec("health:y", "zero", {i: "CTWC" for i in w["H"]}, j0=4)    # same seeds as the comparison
    with pytest.raises(O.SampleOverlap):
        _judge(w)


def test_followup_label():
    assert G.followup_label({"lo": 0.5}, False, None) == "better"
    assert G.followup_label({"lo": -0.5}, True, -3.0) == "faster"
    assert G.followup_label({"lo": -0.5}, True, 1.0) == "neither"
    assert G.followup_label({"lo": -0.5}, False, -3.0) == "neither"


def test_n_boot_refusal(tmp_path):
    with pytest.raises(SystemExit, match="n_boot"):
        G.gate(tmp_path, types.SimpleNamespace(name="math"), mock=False, n_boot=500)


# ---------------------------------------------------------------- orchestration with fakes
class FakeDom:
    name, dataset = "math", "simple_math_pool"

    def __init__(self, recs):
        self.recs = recs

    def records(self, stage_dir, adapter):
        return self.recs[(Path(stage_dir).name, adapter)]

    def grading_summary(self, stage_dir):
        return {"fault_units": 0, "unresolved": 0}

    def check_items(self, mock):
        return None

    def health_stage(self, role):
        return "health"


def _wire(tmp_path, monkeypatch, w, rows, hf_V=True):
    from rse import runlock as RL
    from rse.b32 import build as BD
    from rse.b32 import common as CM
    from rse.b32 import health as HL
    from rse.b32 import lock as LK
    from rse.i2 import score as SC2
    P = CM.Paths(tmp_path)
    V = w["V"] if hf_V else []
    hf = {"H": {"ids": w["H"], "sha256": "hH", "n": len(w["H"])}, "V": {"ids": V, "sha256": "hV", "n": len(V)},
          "n_E": len(w["H"]) + len(V), "rule": "test", "record_sha256": "REC", "selection": dict(SEL)}
    monkeypatch.setattr(LK, "lock", lambda *a, **k: {"core_sha": "c"})
    monkeypatch.setattr(RL, "verify", lambda *a, **k: {})
    monkeypatch.setattr(HL, "headroom", lambda *a, **k: hf)
    monkeypatch.setattr(BD, "rows", lambda rd: rows)
    monkeypatch.setattr(BD, "build_lock_value", lambda dom: {"config_digest": "x", "min_mixed": 20})
    monkeypatch.setattr(BD, "build_state", lambda rd: "candidates" if any(
        rows.get(c, {}).get("status") == "ok" for c in K.CANDIDATES) else "no_usable_candidate")
    usable = {n: r.get("status") == "ok" for n, r in rows.items()}
    monkeypatch.setattr(SC2, "verify_complete", lambda p: {"usable": usable})
    sel = w["selH"].merged(w["selV"], "zero") if hf_V else w["selH"]

    def view_records(ids):
        out = O.Records(sel.stage, sel.model, seed=42, block_n=2)
        out.samples = {i: sel.samples[i] for i in ids}
        return out
    monkeypatch.setattr(HL, "view", lambda *a, **k: types.SimpleNamespace(records=view_records))
    return P, hf


def _stage_files(P, w, rows, V=True):
    from rse.b32 import common as CM
    cnt = EV.counts({})
    lay = EV.eval_layout(cnt, SEL)
    CM.dump(P.build / "candidates.json", {"rows": [dict(r, name=n) for n, r in rows.items()], "material": {"n": 1}})
    CM.dump(P.eval / "counts.json", dict(EV.counts_core(cnt), source="default", layout=lay,
                                         hard_record_sha256="REC"))
    names = [n for n in ("T1", "R-T1", "C1", "R-C1") if n in rows] + list(K.ZEROS)
    CM.dump(P.eval / "stage.json", {"spec": {"adapters": [
        {"name": n, "kind": "zero" if n in K.ZEROS else "candidate", "blocks": lay[n],
         "art_digest": rows.get(n, {}).get("art_digest")} for n in names]}})
    (P.eval / "score_complete.json").write_text("{}")
    if V:
        gl = EV.guard_layout(cnt, EV.built_names(rows), SEL)
        CM.dump(P.solved / "stage.json", {"spec": {"adapters": [
            {"name": n, "kind": "zero" if n == K.GUARD_ZERO else "candidate", "blocks": b,
             "art_digest": rows.get(n, {}).get("art_digest")} for n, b in gl.items()]}})
        (P.solved / "score_complete.json").write_text("{}")


ROWS = {"T1": {"status": "ok", "art_digest": "d1"}, "R-T1": {"status": "ok", "art_digest": "d2", "paired_with": "T1"},
        "C1": {"status": "failed", "error": "C1: fewer than 20 mixed items"},
        "R-C1": {"status": "pair_unmatched", "paired_with": "C1"}}


def _recs(w):
    return {("eval", "zT"): _rec("eval:x", "zT", {i: "CTCTCTCT" for i in w["H"]}, j0=4),
            ("eval", "zC"): _rec("eval:x", "zC", {i: "CTCTCTCW" for i in w["H"]}, j0=12),
            ("eval", "T1"): w["cand"], ("eval", "R-T1"): w["rand"], ("solved", "zV"): w["zV"],
            ("solved", "T1"): w["candV"], ("solved", "R-T1"): w["randV"]}


def test_gate_orchestration_pass_and_not_built(tmp_path, monkeypatch):
    w = _world()
    P, hf = _wire(tmp_path, monkeypatch, w, ROWS)
    _stage_files(P, w, ROWS)
    g = G.gate(tmp_path, FakeDom(_recs(w)), mock=True, n_boot=300)
    assert g["verdict"] == "pass" and g["passed"] == ["T1"] and g["not_evaluated"] == ["C1"]
    assert g["candidates"]["C1"] == {**g["candidates"]["C1"], "verdict": "construction_failed", "evaluated": False}
    assert g["candidates"]["T1"]["criteria"]["guard_lo_gt_minus3"] and g["headroom"]["n_V"] == len(w["V"])
    assert g["eval_complete_sha256"] and json.loads((P.analysis / "gate.json").read_text())["verdict"] == "pass"
    md = (P.analysis / "report.md").read_text()
    assert md.startswith("> **MOCK RUN**") and "| T1 | pass |" in md and "construction failed" in md
    # the follow-up reads the current gate; a candidate that did not pass is refused
    assert EV.passed_candidates(tmp_path) == ["T1"]
    EV.check_gate_current(tmp_path)


def test_gate_refusals(tmp_path, monkeypatch):
    from rse.b32 import common as CM
    w = _world()
    P, hf = _wire(tmp_path, monkeypatch, w, ROWS)
    _stage_files(P, w, ROWS)
    dom = FakeDom(_recs(w))
    cj = json.loads((P.eval / "counts.json").read_text())
    CM.dump(P.eval / "counts.json", dict(cj, hard_record_sha256="OTHER"))
    with pytest.raises(SystemExit, match="another frozen headroom"):
        G.gate(tmp_path, dom, mock=True, n_boot=200)
    CM.dump(P.eval / "counts.json", cj)
    st = json.loads((P.eval / "stage.json").read_text())
    st["spec"]["adapters"][0]["art_digest"] = "changed"
    CM.dump(P.eval / "stage.json", st)
    with pytest.raises(SystemExit, match="digest"):
        G.gate(tmp_path, dom, mock=True, n_boot=200)
    _stage_files(P, w, ROWS)
    sv = json.loads((P.solved / "stage.json").read_text())
    for a in sv["spec"]["adapters"]:
        a["blocks"] = [2]
    CM.dump(P.solved / "stage.json", sv)
    with pytest.raises(SystemExit, match="guard blocks"):
        G.gate(tmp_path, dom, mock=True, n_boot=200)


def test_gate_vacuous_v_and_no_candidate(tmp_path, monkeypatch):
    w = _world(nV=0, cand_v="CCCCTTTT")
    P, _ = _wire(tmp_path, monkeypatch, w, ROWS, hf_V=False)
    _stage_files(P, w, ROWS, V=False)
    g = G.gate(tmp_path, FakeDom(_recs(w)), mock=True, n_boot=200)
    assert g["verdict"] == "pass" and g["candidates"]["T1"]["guard_vacuous"] and g["solved_complete_sha256"] is None
    rows = {"T1": {"status": "failed"}, "C1": {"status": "failed"}, "R-T1": {"status": "pair_unmatched"},
            "R-C1": {"status": "pair_unmatched"}}
    t2 = tmp_path / "nc"
    t2.mkdir()
    P2, _ = _wire(t2, monkeypatch, w, rows, hf_V=False)
    from rse.b32 import common as CM
    CM.dump(P2.build / "candidates.json", {"rows": [dict(r, name=n) for n, r in rows.items()]})
    g = G.gate(t2, FakeDom({}), mock=True, n_boot=200)
    assert g["verdict"] == "no_usable_candidate" and g["passed"] == []
    assert all(v["verdict"] == "construction_failed" for v in g["candidates"].values())
    assert "no usable candidate" in (P2.analysis / "report.md").read_text()


def test_evaluate_solved_followup_orchestration(tmp_path, monkeypatch):
    from rse.b32 import build as BD
    from rse.b32 import common as CM
    from rse.b32 import health as HL
    w = _world()
    P = CM.Paths(tmp_path)
    rows = {"T1": {"status": "ok", "art_digest": "d1", "path": "/x/T1.json"},
            "R-T1": {"status": "ok", "art_digest": "d2", "paired_with": "T1"},
            "C1": {"status": "failed"}, "R-C1": {"status": "pair_unmatched", "paired_with": "C1"}}
    hf = {"H": {"ids": w["H"], "sha256": "hH"}, "V": {"ids": w["V"], "sha256": "hV"}, "record_sha256": "REC",
          "selection": dict(SEL, stage_dir="health", cap=K.CAP)}
    monkeypatch.setattr(EV, "preconditions", lambda rd, dom, mock: {"P": P, "headroom": hf, "rows": rows,
                                                                    "lock": {"core_sha": "c"}})
    monkeypatch.setattr(BD, "build_state", lambda rd: "candidates")
    locked = []
    monkeypatch.setattr(EV, "lock_counts", lambda rd, cnt: locked.append(EV.counts_core(cnt)))
    calls = []

    def run_stage(run_dir, dom, stage, **kw):
        calls.append((stage, kw))
        return {"errors": 0}
    monkeypatch.setattr(HL, "run_stage", run_stage)
    monkeypatch.delenv(K.COUNTS_ENV, raising=False)
    monkeypatch.delenv(K.GUARD_SAMPLES_ENV, raising=False)
    EV.evaluate(tmp_path, FakeDom({}), [0, 1], True)
    st, kw = calls[-1]
    assert st == "eval" and kw["label"] == "eval" and kw["role"] == "E" and kw["ids"] == w["H"]
    assert kw["selection"] == SEL and kw["keep_tokens"] is False and kw.get("cap", K.CAP) == K.CAP
    assert kw["blocks"] == {"T1": [2, 3, 4, 5], "R-T1": [2, 3, 4, 5], "C1": [6, 7, 8, 9], "R-C1": [6, 7, 8, 9],
                            "zT": [2, 3, 4, 5], "zC": [6, 7, 8, 9]}
    assert [a["name"] for a in kw["adapters"]] == ["T1", "R-T1", "C1", "R-C1", "zT", "zC"]
    assert locked[-1]["guard_samples"] == 8
    cj = json.loads((P.eval / "counts.json").read_text())
    assert cj["hard_record_sha256"] == "REC" and cj["layout"]["zC"] == [6, 7, 8, 9]
    monkeypatch.setenv(K.GUARD_SAMPLES_ENV, "4")                          # another count after the start: refused
    with pytest.raises(SystemExit, match="counts"):
        EV.evaluate(tmp_path, FakeDom({}), [0, 1], True)
    monkeypatch.delenv(K.GUARD_SAMPLES_ENV)
    # solved: built candidates + their randoms + zV on the guard blocks, V ids
    from rse.i2 import score as SC2
    monkeypatch.setattr(SC2, "verify_complete", lambda p: {"usable": {}})
    EV.solved(tmp_path, FakeDom({}), [0, 1], True)
    st, kw = calls[-1]
    assert st == "solved" and kw["ids"] == w["V"] and kw["label"] == "solved"
    assert kw["blocks"] == {"T1": [2, 3, 4, 5], "R-T1": [2, 3, 4, 5], "zV": [2, 3, 4, 5]}
    # followup: passed candidates only
    CM.dump(P.analysis / "gate.json", {"verdict": "pass", "passed": ["T1"]})
    monkeypatch.setattr(EV, "check_gate_current", lambda rd: {})
    with pytest.raises(SystemExit, match="did not pass"):
        EV.followup(tmp_path, FakeDom({}), [0, 1], True, ["C1"])
    EV.followup(tmp_path, FakeDom({}), [0, 1], True)
    st, kw = calls[-1]
    assert st == "followup" and kw["cap"] == K.FOLLOWUP_CAP and kw["blocks"] == {"T1": [10, 11], "zF": [10, 11]}
    assert json.loads((P.followup / "plan.json").read_text())["candidates"] == ["T1"]
    CM.dump(P.analysis / "gate.json", {"verdict": "reject", "passed": []})
    n = len(calls)
    assert EV.followup(tmp_path, FakeDom({}), [0, 1], True)["skipped"] and len(calls) == n


def test_eval_no_candidate_writes_record_without_server(tmp_path, monkeypatch):
    from rse.b32 import build as BD
    from rse.b32 import common as CM
    from rse.b32 import health as HL
    P = CM.Paths(tmp_path)
    rows = {"T1": {"status": "failed"}, "C1": {"status": "failed"}}
    monkeypatch.setattr(EV, "preconditions", lambda *a: {"P": P, "headroom": {}, "rows": rows, "lock": {}})
    monkeypatch.setattr(BD, "build_state", lambda rd: "no_usable_candidate")
    monkeypatch.setattr(HL, "run_stage", lambda *a, **k: pytest.fail("a server would start"))
    r = EV.evaluate(tmp_path, FakeDom({}), [0], True)
    assert r["terminal"] == "no_usable_candidate" and (P.eval / "no_candidate.json").exists()


def test_register_commands():
    import argparse
    from rse.b32 import calibrate as CA
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    EV.register(sub)
    G.register(sub)
    CA.register(sub)
    for c in EV.COMMANDS + G.COMMANDS + ("calibrate",):
        a = ap.parse_args([c, "--domain", "math", "--run-dir", "/tmp/x", "--gpus", "0,1", "--mock"])
        assert callable(a.func)
    a = ap.parse_args(["followup", "--domain", "code", "--run-dir", "r", "--candidates", "T1"])
    assert a.candidates == "T1"
    assert ap.parse_args(["gate", "--domain", "code", "--run-dir", "r", "--n-boot", "300"]).n_boot == 300


def test_estimate_and_calibrate_use_the_locked_counts(tmp_path, monkeypatch):
    """Audit b32 #8: once b32_eval_counts is in the run lock, the estimates and the calibration use those counts,
    whatever RSE_B32_COUNTS / RSE_B32_GUARD_SAMPLES the current shell sets (or does not set)."""
    import argparse

    from rse import runlock as RL
    from rse.b32 import calibrate as CA
    from rse.b32 import health as HL
    from rse.b32 import lock as LK
    for k in (K.COUNTS_ENV, K.GUARD_SAMPLES_ENV):
        monkeypatch.delenv(k, raising=False)
    rd = tmp_path / "run"
    assert EV.run_counts(rd) == EV.counts({})                          # no lock: what the evaluation would lock
    RL.create(rd, {"iteration": "b32"})
    assert EV.run_counts(rd)["guard_samples"] == 8                      # lock without counts yet: env / default
    locked = {"cand_samples": 12, "random_samples": 12, "ref_samples": 24, "guard_samples": 4}
    RL.add(rd, EV.LOCK_COUNTS, locked)
    monkeypatch.setenv(K.GUARD_SAMPLES_ENV, "2")                        # a shell value is ignored once locked
    c = EV.run_counts(rd)
    assert EV.counts_core(c) == locked and "run lock" in c["source"]
    seen = []
    monkeypatch.setattr(HL, "headroom", lambda run_dir, dom: {"H": {"ids": ["h1", "h2"]}, "V": {"ids": ["v1"]}})
    monkeypatch.setattr(EV, "_n_built", lambda run_dir: 2)
    monkeypatch.setattr(HL, "estimate", lambda run_dir, dom, ids, spi, **kw: seen.append((kw["what"], spi)) or {})
    EV.estimate(rd, None, "eval")
    EV.estimate(rd, None, "solved")
    assert seen == [("eval", 2 * 12 + 24), ("solved", 3 * 4)]
    got = {}
    monkeypatch.setattr(LK, "lock", lambda *a, **k: {})
    monkeypatch.setattr(CA, "calibrate", lambda src, **kw: got.update(kw) or {"summary": {}})
    monkeypatch.setattr(CA, "write_outputs", lambda res, out: {})
    a = argparse.Namespace(domain="math", run_dir=str(rd), mock=True, prior="math", reps=10, rho="0")
    assert CA._cmd(a) == 0 and EV.counts_core(got["counts"]) == locked
    monkeypatch.undo()
    res = CA.calibrate("math", h_sizes=(80,), reps=20, seed=1, include_natural=False, gains=(5.0,),
                       counts=locked)
    assert res["design"]["layout"] == "12/12/24" and res["design"]["default_guard_samples"] == 4
    assert all(c["default_guard_samples"] == 4 for ps in res["psets"] for c in ps["cells"])
