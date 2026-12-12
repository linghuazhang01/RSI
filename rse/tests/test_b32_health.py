"""rse.b32.health: report and health gate on synthetic records (H = any non-C, truncation included), the recorded
override, the frozen headroom set, require_gate, estimates, and the mock health chain through the scripts. CPU only."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.b32 import common as CM  # noqa: E402
from rse.b32 import config as K  # noqa: E402
from rse.b32 import domain as D  # noqa: E402
from rse.b32 import health as H  # noqa: E402
from rse.b32 import lock as LK  # noqa: E402


@pytest.fixture(autouse=True)
def _mock_taco(tmp_path_factory, monkeypatch):
    """rse/data/sets_taco.json exists only on the server: the code domain's T_S comes from a synthetic mock manifest
    (rse.b32.domain.write_mock_taco_manifest), honoured only with RSE_MOCK=1."""
    from rse.b32 import domain as _D
    p = tmp_path_factory.getbasetemp() / "mock_sets_taco.json"
    if not p.exists():
        _D.write_mock_taco_manifest(p)
    monkeypatch.setenv("RSE_MOCK", "1")
    monkeypatch.setenv(_D.MOCK_TACO_MANIFEST_ENV, str(p))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (K.CONC_ENV, K.CONC64_ENV, K.MOCK_MIN_H_ENV, LK.GENERATION_ENV, K.OUT_ENV, "RSE_TOKENIZER_SHA",
              "RSE_I2_MOCK_SKILL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RSI_GDN_PREFILL_BACKEND", "triton")


# ---------------------------------------------------------------- synthetic records
def _s(j, o):
    """A sample of outcome o at 32k: C, W, T (cut at the cap), L (finished but longer than the cap = T)."""
    if o == "C":
        return {"j": j, "finish": "stop", "n_tok": 1000 + j, "correct": 1}
    if o == "W":
        return {"j": j, "finish": "stop", "n_tok": 2000 + j, "correct": 0}
    if o == "L":
        return {"j": j, "finish": "stop", "n_tok": K.CAP + 5, "correct": 1}
    return {"j": j, "finish": "length", "n_tok": K.CAP, "correct": None}


def _records(spec: dict):
    from rse.i2 import outcomes as O
    r = O.Records("health:x", "zero", seed=42, block_n=2)
    for i, outs in spec.items():
        r.add(i, [_s(j, o) for j, o in enumerate(outs)], "zero__s0")
    return r


class FakeDomain:
    name = "math"
    dataset = "simple_math_pool"
    role_names = {"S": "E_a", "E": "E_b"}

    def __init__(self, s_ids, e_ids, unresolved=0):
        self._ids = {"S": sorted(s_ids), "E": sorted(e_ids)}
        self.unresolved = unresolved

    def ids(self, role):
        ids = self._ids[role]
        return {"role": self.role_names[role], "ids": ids, "sha256": CM.sha_ids(ids), "n": len(ids),
                "n_source": len(ids), "excluded": [], "excluded_sha256": None}

    def meta(self, ids, mock=False):
        return {}

    def health_stages(self):
        return [("health", "S+E")]

    health_stage = D.Domain.health_stage
    score_role = D.Domain.score_role
    check_stage_spec = D.Domain.check_stage_spec
    stage_dataset = D.Domain.stage_dataset

    def grading_summary(self, stage):
        return {"fault_units": self.unresolved + 1, "unresolved": self.unresolved, "parser_exceptions": 0,
                "timeout_reruns": None}


class FakeView:
    def __init__(self, d: Path, rec, ids, role="E_a+E_b", dataset=None):
        self.dir, self.rec = d, rec
        self.spec = {"ids_sha256": CM.sha(sorted(ids)), "n_items": len(ids), "role": role, "dataset": dataset}
        self.zero, self.blocks, self.seed, self.block_n = "zero", [0, 1], 42, 2

    def records(self, ids):
        return self.rec

    def fingerprint(self):
        return {"stage_sha256": "s", "complete_sha256": "c"}

    def selection(self):
        return {"seed": 42, "blocks": [0, 1], "block_n": 2}


def _synthetic(tmp_path, monkeypatch, n_h_extra=0, unresolved=0):
    from rse.i2 import score as SC2
    spec = {"s1": "CCWT", "s2": "CCCC", "s3": "TTTT",
            "e1": "CCCC", "e2": "CCCT", "e3": "CCCL", "e4": "WWWW", "e5": "CCCC"}
    for k in range(n_h_extra):
        spec[f"h{k:03d}"] = "CTCC"
    s_ids = [i for i in spec if i.startswith("s")]
    e_ids = [i for i in spec if not i.startswith("s")]
    dom = FakeDomain(s_ids, e_ids, unresolved)
    rd = tmp_path / "run"
    (rd / "health").mkdir(parents=True)
    (rd / "health" / "stage.json").write_text(json.dumps({"spec": {}, "spec_sha256": "spec-1"}))
    fv = FakeView(rd / "health", _records(spec), s_ids + e_ids)
    monkeypatch.setattr(H, "view", lambda run_dir, d, stage="health", require_selection=True: fv)
    monkeypatch.setattr(LK, "lock", lambda run_dir, d, mock, **a: {"core": {}})
    monkeypatch.setattr(SC2, "verify_complete", lambda out: {})
    return rd, dom, fv


def test_headroom_rule_any_non_c_including_truncation():
    rec = _records({"a": "CCCC", "b": "CCCT", "c": "CCCW", "d": "CCCL", "e": "TTTT"})
    h, v = H.headroom_split(rec, ["e", "d", "c", "b", "a"])
    assert h == ["b", "c", "d", "e"] and v == ["a"]                     # a finished-too-long sample is T at 32k
    assert H.gate_eval(80, 0, 80) == ([], [])
    assert H.gate_eval(79, 2, 80)[0] == ["H", "faults"]


def test_report_and_gate_synthetic(tmp_path, monkeypatch):
    rd, dom, _ = _synthetic(tmp_path, monkeypatch)
    r = H.report(rd, dom, True)
    h = json.loads((rd / "analysis" / "health.json").read_text())
    assert h["overall"]["n"] == 32 and h["by_role"]["S"]["T"] == 5 and h["by_role"]["E"]["W"] == 4
    assert h["roles"]["S"]["mixed"] == 1 and h["roles"]["S"]["items_any_C"] == 2
    assert h["roles"]["E"]["n_H"] == 3 and h["roles"]["E"]["n_V"] == 2
    assert h["prefix"]["16384"]["n"] == 32 and "by_difficulty" not in h
    g = r["gate_record"]
    assert g["n_H"] == 3 and g["failed"] == ["H"] and not g["pass"] and not g["effective_pass"]
    assert json.loads((rd / "health" / "gate.json").read_text())["sets_sha256"] == {
        "S": dom.ids("S")["sha256"], "E": dom.ids("E")["sha256"]}
    assert "HEALTH GATE: FAIL" in (rd / "analysis" / "health.md").read_text()
    monkeypatch.setenv(K.MOCK_MIN_H_ENV, "3")                          # mock knob: the same records pass
    assert H.report(rd, dom, True)["gate_record"]["pass"]
    assert H.gate_state(rd, dom, True)["pass"]
    with pytest.raises(SystemExit, match="laptop-only"):
        H.min_h(False)


def test_report_gate_faults_rule(tmp_path, monkeypatch):
    rd, dom, _ = _synthetic(tmp_path, monkeypatch, n_h_extra=80, unresolved=2)
    g = H.report(rd, dom, True)["gate_record"]
    assert g["n_H"] == 83 and g["failed"] == ["faults"] and g["faults_unresolved"] == 2 and g["fault_units"] == 3


def test_report_refuses_wrong_item_list(tmp_path, monkeypatch):
    rd, dom, fv = _synthetic(tmp_path, monkeypatch)
    fv.spec["ids_sha256"] = "other"
    with pytest.raises(SystemExit, match="exactly S u E"):
        H.report(rd, dom, True)


def test_override_validity_synthetic(tmp_path, monkeypatch):
    from rse import runlock as RL
    rd, dom, _ = _synthetic(tmp_path, monkeypatch)
    RL.create(rd, {"iteration": "b32", "domain": "math", "mock": True})
    with pytest.raises(SystemExit, match="has not been evaluated"):
        H.require_gate(rd, dom, True)
    H.report(rd, dom, True)
    with pytest.raises(SystemExit, match="FAILED"):
        H.gate_state(rd, dom, True)
    with pytest.raises(SystemExit, match="every failed rule"):
        H.override(rd, dom, True, ["faults"], "x")
    with pytest.raises(SystemExit, match="unknown gate rule"):
        H.override(rd, dom, True, ["W"], "x")
    with pytest.raises(SystemExit, match="reason"):
        H.override(rd, dom, True, ["H"], " ")
    g = H.override(rd, dom, True, ["H"], "user decision: proceed with a short H")
    assert g["effective_pass"] and RL.load(rd)[H.override_key("spec-1")]["accept"] == ["H"]
    rq = H.require_gate(rd, dom, True)
    assert rq["status"].startswith("failed, accepted") and rq["override"]["reason"].startswith("user decision")
    H.report(rd, dom, True)                                            # a re-report keeps the valid override
    assert H.gate_state(rd, dom, True)["effective_pass"]
    # a new health stage spec: the override is stale and ignored
    (rd / "health" / "stage.json").write_text(json.dumps({"spec": {}, "spec_sha256": "spec-2"}))
    with pytest.raises(SystemExit, match="stale"):
        H.gate_state(rd, dom, True)
    g = H.report(rd, dom, True)["gate_record"]
    assert not g["effective_pass"] and g["override_ignored"]
    with pytest.raises(SystemExit, match="FAILED"):
        H.gate_state(rd, dom, True)
    # a gate.json whose override is not in the run lock is not honoured
    (rd / "health" / "stage.json").write_text(json.dumps({"spec": {}, "spec_sha256": "spec-1"}))
    H.report(rd, dom, True)
    lk = json.loads((rd / "run_lock.json").read_text())
    lk.pop(H.override_key("spec-1"))
    (rd / "run_lock.json").write_text(json.dumps(lk))
    with pytest.raises(SystemExit, match="FAILED"):
        H.gate_state(rd, dom, True)


class TwoStageDomain(FakeDomain):
    """The code layout: E on <run>/health, S on <run>/health_s (one tests index per stage)."""
    name = "code"
    dataset = "lcb_v6"
    role_names = {"S": "T_S", "E": "L_E"}

    def health_stages(self):
        return [("health", "E"), ("health_s", "S")]

    stage_dataset = D.CodeDomain.stage_dataset


def _synthetic2(tmp_path, monkeypatch):
    from rse.i2 import score as SC2
    spec_s = {"taco/a/1": "CCWT", "taco/a/2": "CCCC", "taco/a/3": "TTTT"}
    spec_e = {"e1": "CCCC", "e2": "CCCT", "e3": "CCCL", "e4": "WWWW", "e5": "CCCC"}
    dom = TwoStageDomain(list(spec_s), list(spec_e))
    rd = tmp_path / "run"
    views = {"health": FakeView(rd / "health", _records(spec_e), list(spec_e), "L_E", "lcb_v6"),
             "health_s": FakeView(rd / "health_s", _records(spec_s), list(spec_s), "T_S", "taco_verified")}
    for st in views:
        (rd / st).mkdir(parents=True)
        (rd / st / "stage.json").write_text(json.dumps({"spec": {}, "spec_sha256": f"{st}-1"}))
    monkeypatch.setattr(H, "view", lambda run_dir, d, stage="health", require_selection=True: views[stage])
    monkeypatch.setattr(LK, "lock", lambda run_dir, d, mock, **a: {"core": {}})
    monkeypatch.setattr(SC2, "verify_complete", lambda out: {})
    return rd, dom, views


def test_two_stage_report_gate_and_staleness(tmp_path, monkeypatch):
    """Code layout: the report merges health (E) and health_s (S); each stage must hold exactly its role; the gate's
    stage spec covers BOTH stages, so a rerun of health_s alone makes the gate stale; faults are summed."""
    rd, dom, views = _synthetic2(tmp_path, monkeypatch)
    monkeypatch.setenv(K.MOCK_MIN_H_ENV, "3")
    r = H.report(rd, dom, True)
    h = json.loads((rd / "analysis" / "health.json").read_text())
    assert h["roles"]["S"]["mixed"] == 1 and h["roles"]["E"]["n_H"] == 3 and h["overall"]["n"] == 32
    assert set(h["stages"]) == {"health", "health_s"} and h["stages"]["health_s"]["role"] == "T_S"
    assert r["grading"]["fault_units"] == 2 and set(r["grading"]["by_stage"]) == {"health", "health_s"}
    spec = r["gate_record"]["health_stage_spec_sha256"]
    assert spec == CM.sha({"health": "health-1", "health_s": "health_s-1"})
    assert H.gate_state(rd, dom, True)["pass"]
    (rd / "health_s" / "stage.json").write_text(json.dumps({"spec": {}, "spec_sha256": "health_s-2"}))
    with pytest.raises(SystemExit, match="stale"):
        H.gate_state(rd, dom, True)
    # a stage holding the other role's items is refused (check_covers per stage)
    views["health"].spec["ids_sha256"] = CM.sha(sorted(dom.ids("S")["ids"] + dom.ids("E")["ids"]))
    with pytest.raises(SystemExit, match="did not score exactly"):
        H.report(rd, dom, True)


def test_two_stage_report_code_breakdown_and_testtype_mix(tmp_path, monkeypatch):
    """Code report: by role, T_S by platform / TACO difficulty / test type, role x test type, and the stdin vs
    functional mix of T_S next to L_E's with the stated limitation (json and md)."""
    rd, dom, _ = _synthetic2(tmp_path, monkeypatch)
    monkeypatch.setenv(K.MOCK_MIN_H_ENV, "3")
    meta = {"taco/a/1": {"difficulty": "medium", "platform": "atcoder", "testtype": "stdin"},
            "taco/a/2": {"difficulty": "medium_hard", "platform": "codeforces", "testtype": "stdin"},
            "taco/a/3": {"difficulty": "hard", "platform": "codewars", "testtype": "functional"},
            "e1": {"difficulty": "easy", "platform": "leetcode", "testtype": "functional"},
            "e2": {"difficulty": "hard", "platform": "atcoder", "testtype": "stdin"},
            "e3": {"difficulty": "medium", "platform": "leetcode", "testtype": "functional"},
            "e4": {"difficulty": "hard", "platform": "codeforces", "testtype": "stdin"},
            "e5": {"difficulty": "easy", "platform": "atcoder", "testtype": "stdin"}}
    monkeypatch.setattr(dom, "meta", lambda ids, mock=False: {i: meta[i] for i in ids})
    H.report(rd, dom, True)
    h = json.loads((rd / "analysis" / "health.json").read_text())
    assert set(h["by_role"]) == {"S", "E"} and h["by_role"]["S"]["n"] == 12
    assert set(h["S_by_platform"]) == {"atcoder", "codeforces", "codewars"}
    assert set(h["S_by_difficulty"]) == {"medium", "medium_hard", "hard"} and h["S_by_difficulty"]["hard"]["T"] == 4
    assert set(h["S_by_testtype"]) == {"stdin", "functional"} and h["S_by_testtype"]["stdin"]["n"] == 8
    assert "E|functional" in h["by_role_testtype"] and "S|stdin" in h["by_role_testtype"]
    mix = h["testtype_mix"]
    assert (mix["T_S"]["stdin"], mix["T_S"]["functional"]) == (2, 1)
    assert (mix["L_E"]["stdin"], mix["L_E"]["functional"], mix["L_E"]["functional_pct"]) == (3, 2, 40.0)
    assert h["limitations"] == [H.testtype_limitation(mix, "T_S", "L_E")]
    assert "(33.33% functional)" in h["limitations"][0] and "L_E (LiveCodeBench v6) is 40.0% functional" in h["limitations"][0]
    md = (rd / "analysis" / "health.md").read_text()
    assert "Test-type mix (items): T_S 3 items: stdin 2" in md and "Stated limitation" in md
    assert "T_S platform: codewars" in md and "T_S TACO difficulty: medium_hard" in md


def test_two_stage_unresolved_fault_in_either_stage_fails_gate(tmp_path, monkeypatch):
    rd, dom, _ = _synthetic2(tmp_path, monkeypatch)
    monkeypatch.setenv(K.MOCK_MIN_H_ENV, "3")
    calls = {"health": 0, "health_s": 1}
    monkeypatch.setattr(dom, "grading_summary", lambda st: {"fault_units": calls[Path(st).name],
                                                             "unresolved": calls[Path(st).name],
                                                             "parser_exceptions": None, "timeout_reruns": None})
    g = H.report(rd, dom, True)["gate_record"]
    assert g["failed"] == ["faults"] and g["faults_unresolved"] == 1


def test_two_stage_completeness_required(tmp_path, monkeypatch):
    """Without the verify_complete stub: a missing / incomplete health_s refuses the report, the freeze and
    health-state, even with a complete health (E) stage."""
    rd, dom, _ = _synthetic2(tmp_path, monkeypatch)
    from rse.i2 import score as SC2
    real = {"health": True, "health_s": False}

    def vc(out):
        if not real[Path(out).name]:
            raise SystemExit(f"{out}: incomplete")
        return {}
    monkeypatch.setattr(SC2, "verify_complete", vc)
    with pytest.raises(SystemExit, match="health_s: incomplete"):
        H.report(rd, dom, True)
    with pytest.raises(SystemExit, match="health_s: incomplete"):
        H.verify_health_complete(rd, dom)
    assert not H._health_complete(rd, dom)


# ---------------------------------------------------------------- mock health chain (real code path)
@pytest.fixture(scope="module")
def math_run(tmp_path_factory):
    os.environ.setdefault("RSI_GDN_PREFILL_BACKEND", "triton")
    for k in (K.CONC_ENV, K.CONC64_ENV, K.MOCK_MIN_H_ENV, "RSE_I2_MOCK_SKILL"):
        os.environ.pop(k, None)
    rd = tmp_path_factory.mktemp("b32_math") / "run"
    dom = D.get("math")
    LK.prepare(rd, dom, True)
    est0 = H.estimate(rd, dom, H.health_ids(dom), 4, what="health")
    LK.guard(rd, dom, [0, 1, 2], True)
    m = H.health(rd, dom, [0, 1, 2], True)
    assert m["errors"] == 0
    return rd, est0


def _copy(rd: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "run"
    shutil.copytree(rd, dst)
    return dst


def test_mock_health_stage_layout(math_run):
    rd, _ = math_run
    st = json.loads((rd / "health" / "stage.json").read_text())["spec"]
    assert st["cap"] == K.CAP and st["role"] == "E_a+E_b" and st["n_items"] == 279 + 285 and st["keep_tokens"]
    assert st["adapters"] == [{"name": "zero", "kind": "zero", "samples": 4, "art_digest": None, "blocks": [0, 1],
                               "paired_with": None}]
    hv = H.view(rd, D.get("math"))
    assert hv.selection() == {"seed": 42, "blocks": [0, 1], "block_n": 2}


def test_mock_report_gate_freeze(math_run, tmp_path):
    from rse import runlock as RL
    rd = _copy(math_run[0], tmp_path)
    dom = D.get("math")
    with pytest.raises(SystemExit, match="has not been evaluated"):
        H.headroom_freeze(rd, dom, True)
    r = H.report(rd, dom, True)
    g = r["gate_record"]
    assert g["pass"] and g["n_E"] == 285 and g["n_H"] + g["n_V"] == 285 and g["faults_unresolved"] == 0
    assert H.require_gate(rd, dom, True)["status"] == "pass"
    hf = H.headroom_freeze(rd, dom, True)
    assert hf["H"]["n"] == g["n_H"] and hf["selection"]["sample_seeds"] == [42, 43, 1042, 1043]
    assert hf["selection"]["stage_dir"] == "health" and hf["selection"]["cap"] == K.CAP
    assert set(hf) == {"H", "V", "n_E", "E_sha256", "rule", "selection", "records_sha256", "health_stages", "created",
                       "record_sha256"}
    assert set(hf["health_stages"]) == {"health"}
    assert RL.load(rd)["b32_headroom"]["record_sha256"] == hf["record_sha256"]
    rec = H.view(rd, dom).records(dom.ids("E")["ids"])
    hh, vv = H.headroom_split(rec, dom.ids("E")["ids"])
    assert hf["H"]["ids"] == hh and hf["V"]["ids"] == vv
    assert H.headroom_freeze(rd, dom, True)["record_sha256"] == hf["record_sha256"]      # idempotent
    assert H.headroom(rd, dom)["record_sha256"] == hf["record_sha256"]
    d = json.loads((rd / "headroom" / "frozen.json").read_text())
    d["H"]["ids"] = d["H"]["ids"][1:]
    (rd / "headroom" / "frozen.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited"):
        H.headroom(rd, dom)
    CM.dump(rd / "headroom" / "frozen.json", hf)
    (rd / "eval").mkdir()
    (rd / "eval" / "stage.json").write_text("{}")
    with pytest.raises(SystemExit, match="can no longer"):
        H.headroom_freeze(rd, dom, True)
    assert H.headroom(rd, dom)["H"]["n"] == hf["H"]["n"]               # reading stays possible


def test_mock_freeze_refused_on_failed_gate_until_override(math_run, tmp_path, monkeypatch):
    rd = _copy(math_run[0], tmp_path)
    dom = D.get("math")
    monkeypatch.setenv(K.MOCK_MIN_H_ENV, "100000")
    assert not H.report(rd, dom, True)["gate_record"]["pass"]
    with pytest.raises(SystemExit, match="FAILED"):
        H.headroom_freeze(rd, dom, True)
    H.override(rd, dom, True, ["H"], "test")
    assert H.headroom_freeze(rd, dom, True)["H"]["n"] > 0


def test_estimate_with_and_without_health(math_run, tmp_path):
    rd, est0 = math_run
    dom = D.get("math")
    assert est0["source"].startswith(f"tokens: prior {K.PRIOR_MEAN_TOKENS['math']}")
    assert est0["expected_tokens"] == K.PRIOR_MEAN_TOKENS["math"] * 564 * 4
    assert est0["gpu_hours"] == round(est0["expected_tokens"] / (K.PRIOR_TOKENS_PER_REPLICA_S * 3600), 2)
    e = H.estimate(rd, dom, dom.ids("E")["ids"], 32, what="eval")
    assert e["source"].startswith("tokens: health mean n_tok") and e["trajectories"] == 285 * 32
    rec = dom.records(rd / "health", "zero")
    want = sum(sum(s["n_tok"] for _, s in rec.samples[i]) / 4 for i in dom.ids("E")["ids"]) * 32
    assert abs(e["expected_tokens"] - want) <= 1
    f = H.estimate(rd, dom, dom.ids("E")["ids"], 32, cap=K.FOLLOWUP_CAP, what="followup")
    assert f["expected_tokens"] >= e["expected_tokens"] and "counted at 65536" in f["source"]


def test_run_stage_refuses_unlocked_cap(math_run, tmp_path):
    rd = _copy(math_run[0], tmp_path)
    with pytest.raises(SystemExit, match="no concurrency for cap 81920"):
        H.run_stage(rd, D.get("math"), "x", label="x", role="E", ids=["a"], adapters=[], blocks={}, selection=None,
                    keep_tokens=False, gpus=[0], mock=True, cap=81920)


def test_cli_health_gate_exit_5(math_run, tmp_path, monkeypatch):
    from rse.b32 import cli
    rd = _copy(math_run[0], tmp_path)
    monkeypatch.setenv(K.MOCK_MIN_H_ENV, "100000")
    base = ["--domain", "math", "--run-dir", str(rd), "--mock"]
    assert cli.main(["health-report"] + base) == 0
    assert cli.main(["health-gate"] + base) == 5
    assert cli.main(["health-gate-override"] + base + ["--accept", "H", "--reason", "test"]) == 0
    assert cli.main(["health-gate"] + base) == 0
    assert cli.main(["headroom-freeze"] + base) == 0
    assert cli.main(["health-state"] + base) == 0


def test_mock_code_health_two_stages_real_path(tmp_path):
    """Code, real code path (mock generation): health = L_E only (dataset lcb_v6), health_s = T_S only (dataset
    taco_verified); no stage holds an L_S id; H is frozen from the L_E stage; a rerun of health is resumable (both
    complete -> skipped); the frozen record refuses another selection stage."""
    from rse.lcb import sets as SE
    rd = tmp_path / "run"
    dom = D.get("code")
    LK.prepare(rd, dom, True)
    LK.guard(rd, dom, [0, 1, 2], True)
    m = H.health(rd, dom, [0, 1, 2], True)
    assert m["errors"] == 0 and list(m["stages"]) == ["health", "health_s"]
    e = json.loads((rd / "health" / "stage.json").read_text())["spec"]
    s = json.loads((rd / "health_s" / "stage.json").read_text())["spec"]
    assert (e["role"], e["dataset"], e["n_items"]) == ("L_E", "lcb_v6", 282)
    assert (s["role"], s["dataset"], s["n_items"]) == ("T_S", "taco_verified", 600)
    assert s["ids_sha256"] == CM.sha(dom.ids("S")["ids"]) and e["ids_sha256"] == CM.sha(dom.ids("E")["ids"])
    ls = set(SE.load("L_S")["ids"])
    from rse.i2 import score as SC2
    for st in ("health", "health_s"):
        assert not ls & set(SC2.records(rd / st, "zero").samples)
    m2 = H.health(rd, dom, [0, 1, 2], True)
    assert all(v.get("skipped_complete") for v in m2["stages"].values())
    g = H.report(rd, dom, True)["gate_record"]
    assert g["n_E"] == 282 and g["n_H"] + g["n_V"] == 282
    if not g["pass"]:
        H.override(rd, dom, True, g["failed"], "test")
    hf = H.headroom_freeze(rd, dom, True)
    assert hf["selection"]["stage_dir"] == "health" and set(hf["H"]["ids"]) <= set(dom.ids("E")["ids"])
    d = json.loads((rd / "headroom" / "frozen.json").read_text())
    d["selection"]["stage_dir"] = "health_s"
    d = CM.sealed(d)
    CM.dump(rd / "headroom" / "frozen.json", d)
    lk = json.loads((rd / "run_lock.json").read_text())                # even with a consistent (forged) lock entry
    lk["b32_headroom"] = H.headroom_lock_value(d)
    (rd / "run_lock.json").write_text(json.dumps(lk))
    with pytest.raises(SystemExit, match="not the E health stage"):
        H.headroom(rd, dom)


def test_mock_code_lock_refuses_changed_taco_manifest(tmp_path, monkeypatch):
    """A changed T_S manifest after prepare (other ids, other tests index) is refused by every later lock()."""
    rd = tmp_path / "run"
    dom = D.get("code")
    LK.prepare(rd, dom, True)
    LK.lock(rd, dom, True)
    p = Path(os.environ[D.MOCK_TACO_MANIFEST_ENV])
    m = json.loads(p.read_text())
    q = tmp_path / "other_taco.json"
    m2 = dict(m, source=dict(m["source"], tests_index={"sha256": "0" * 64}))
    q.write_text(json.dumps(m2))
    monkeypatch.setenv(D.MOCK_TACO_MANIFEST_ENV, str(q))
    with pytest.raises(SystemExit, match="taco"):
        LK.lock(rd, dom, True)
    D.write_mock_taco_manifest(q, n=599)
    with pytest.raises(SystemExit, match="sets|taco"):
        LK.lock(rd, dom, True)


def test_code_lock_refuses_changed_taco_item_file(tmp_path, monkeypatch):
    """With a T_S item file present, its hash is in the run lock: a re-export with other content is refused."""
    from rse.taco import config as TC
    from rse.taco import items as TI
    idir = tmp_path / "items"
    monkeypatch.setenv(TC.ITEMS_ENV, str(idir))
    m = json.loads(Path(os.environ[D.MOCK_TACO_MANIFEST_ENV]).read_text())
    idir.mkdir()

    def write_items(tag):
        rows = "".join(json.dumps({"id": i, "messages": [{"role": "user", "content": tag + i}]}) + "\n"
                       for i in m["roles"]["T_S"])
        (idir / "T_S.jsonl").write_text(rows)
        man = {"version": TI.PROMPT_VERSION, "tests_index_sha256": m["source"]["tests_index"]["sha256"],
               "source_sha256": m["source"]["normalised"]["sha256"],
               "roles": {"T_S": {"file": "T_S.jsonl", "sha256": CM.sha_file(idir / "T_S.jsonl"),
                                 "ids_sha256": m["sha256"]["T_S"], "n": len(m["roles"]["T_S"])}}}
        (idir / "manifest.json").write_text(json.dumps(man))
    write_items("a")
    rd = tmp_path / "run"
    dom = D.get("code")
    LK.prepare(rd, dom, True)
    assert json.loads((rd / "run_lock.json").read_text())["core"]["taco"]["items_sha256"] is not None
    LK.lock(rd, dom, True)
    write_items("b")                                                   # re-exported, consistent, other content
    with pytest.raises(SystemExit, match="taco"):
        LK.lock(rd, dom, True)
    (idir / "T_S.jsonl").write_text("{}\n")                            # edited without its manifest
    with pytest.raises(SystemExit):
        LK.lock(rd, dom, True)


def test_two_stage_stage_of_other_role_or_source_refused(tmp_path, monkeypatch):
    """Review fix: a health stage holding the right ids but recorded under another role or item source (e.g. T_S ids
    graded through the LCB source, dataset lcb_v6) is refused before its samples are read."""
    rd, dom, views = _synthetic2(tmp_path, monkeypatch)
    monkeypatch.setenv(K.MOCK_MIN_H_ENV, "3")
    H.report(rd, dom, True)
    views["health_s"].spec["dataset"] = "lcb_v6"
    with pytest.raises(SystemExit, match="dataset 'lcb_v6', not 'taco_verified'"):
        H.report(rd, dom, True)
    views["health_s"].spec.update(dataset="taco_verified", role="L_E")
    with pytest.raises(SystemExit, match="scored role 'L_E', not 'T_S'"):
        H.report(rd, dom, True)
    views["health_s"].spec["role"] = "T_S"
    views["health"].spec["dataset"] = "taco_verified"
    with pytest.raises(SystemExit, match="not 'lcb_v6'"):
        H.report(rd, dom, True)


def test_two_stage_freeze_fixes_health_s(tmp_path, monkeypatch):
    """Review fix: the frozen record fixes the fingerprint of EVERY health stage; a T_S health stage redrawn after the
    freeze (same spec, other samples) is refused by headroom() and so by build / eval / gate."""
    from rse import runlock as RL
    rd, dom, views = _synthetic2(tmp_path, monkeypatch)
    RL.create(rd, {"iteration": "b32", "domain": "code", "mock": True})
    monkeypatch.setenv(K.MOCK_MIN_H_ENV, "3")
    H.report(rd, dom, True)
    hf = H.headroom_freeze(rd, dom, True)
    assert set(hf["health_stages"]) == {"health", "health_s"}
    assert H.headroom(rd, dom)["record_sha256"] == hf["record_sha256"]
    views["health_s"].fingerprint = lambda: {"stage_sha256": "s", "complete_sha256": "redrawn"}
    with pytest.raises(SystemExit, match="health stage health_s changed after H / V were frozen"):
        H.headroom(rd, dom)


def test_code_lock_tests_index_file_and_leak_check_source(tmp_path, monkeypatch):
    """Review fixes: (1) the T_S tests index file hash is in the run lock whenever the file exists (mock included), so a
    changed tests index after prepare is refused; (2) a (non-mock) T_S manifest whose leak check used another
    LiveCodeBench file than rse/data/sets_lcb.json's is refused, as is a tests index that is not the manifest's."""
    from rse.lcb import sets as SE
    from rse.taco import config as TC
    proc = tmp_path / "proc"
    proc.mkdir()
    monkeypatch.setenv(TC.PROCESSED_ENV, str(proc))
    tip = proc / TC.TESTS_INDEX
    tip.write_text(json.dumps({"version": TC.TESTS_VERSION, "tests": {}}))
    rd = tmp_path / "run"
    dom = D.get("code")
    LK.prepare(rd, dom, True)
    assert json.loads((rd / "run_lock.json").read_text())["core"]["taco"]["tests_index_file_sha256"] == \
        CM.sha_file(tip)
    LK.lock(rd, dom, True)
    tip.write_text(json.dumps({"version": TC.TESTS_VERSION, "tests": {"x": {}}}))
    with pytest.raises(SystemExit, match="taco"):
        LK.lock(rd, dom, True)
    # a manifest that is not marked mock: its leak-check LCB file and its tests index are checked
    m = json.loads(Path(os.environ[D.MOCK_TACO_MANIFEST_ENV]).read_text())
    m.pop("mock")
    lcb_norm = SE.manifest()["source"]["normalised"]["sha256"]
    m["source"] = dict(m["source"], lcb_normalised_sha256="0" * 64, tests_index={"sha256": CM.sha_file(tip)})
    q = tmp_path / "real_like_taco.json"
    q.write_text(json.dumps(m))
    monkeypatch.setenv(D.MOCK_TACO_MANIFEST_ENV, str(q))
    with pytest.raises(SystemExit, match="leak check was made against another LiveCodeBench file"):
        dom.lock_core(True, False)
    m["source"]["lcb_normalised_sha256"] = lcb_norm
    q.write_text(json.dumps(m))
    core = dom.lock_core(True, False)
    assert core["taco"]["leak_check_lcb_normalised_sha256"] == lcb_norm
    m["source"]["tests_index"] = {"sha256": "1" * 64}
    q.write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="not the tests index of the T_S manifest"):
        dom.lock_core(True, False)


def test_real_code_prepare_rederives_t_s_selection(tmp_path, monkeypatch):
    """Review fix: a real code prepare re-derives the T_S selection (rse.taco.sets.verify(rederive=True): leak check
    against every LCB v6 row, refcheck record, tests lines), as it re-derives the LCB split; a failure is refused
    before any run lock is written. Mock prepare does not (no TACO files on the laptop)."""
    from rse.lcb import sets as SE
    from rse.taco import sets as TS
    seen = []
    monkeypatch.setattr(SE, "verify", lambda rederive=True: {"ok": True, "problems": []})
    monkeypatch.setattr(TS, "verify", lambda path=None, rederive=True: seen.append(rederive) or
                        {"ok": False, "problems": ["funnel: rederived value differs from the manifest"]})
    with pytest.raises(SystemExit, match="T_S selection .* does not verify"):
        LK.prepare(tmp_path / "real", D.get("code"), False)
    assert seen == [True] and not (tmp_path / "real" / "run_lock.json").exists()
    LK.prepare(tmp_path / "mock", D.get("code"), True)
    assert seen == [True]


# ---------------------------------------------------------------- scripts (mock, both domains' health path)
def _script(name, env):
    return subprocess.run(["bash", str(REPO / "scripts" / "rse" / name)], env=env, capture_output=True, text=True,
                          timeout=600)


@pytest.mark.parametrize("domain", ["code", "math"])
def test_scripts_prepare_health_gate_override(tmp_path, domain):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RSE_B32_", "RSE_LCB_", "RSE_I2_"))}
    env.update(RSE_MOCK="1", RSI_PYTHON=sys.executable, RSE_B32_DOMAIN=domain, RSE_B32_OUT=str(tmp_path / "run"),
               RSE_GPUS="0,1,2", RSI_GDN_PREFILL_BACKEND="triton")
    D.write_mock_taco_manifest(tmp_path / "mock_sets_taco.json")
    env[D.MOCK_TACO_MANIFEST_ENV] = str(tmp_path / "mock_sets_taco.json")
    env.pop("RSE_TOKENIZER_SHA", None)
    r = _script("b32_00_prepare.sh", dict(env, RSE_DRY_RUN="1"))
    assert r.returncode == 0 and "no run lock written" in r.stdout and not (tmp_path / "run" / "run_lock.json").exists()
    r = _script("b32_00_prepare.sh", env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    want = {"code": 36, "math": 40}[domain]
    assert json.loads((tmp_path / "run" / "run_lock.json").read_text())["core"]["concurrency"]["32768"] == want
    r = _script("b32_01_health.sh", dict(env, RSE_DRY_RUN="1"))
    assert r.returncode == 0 and "[b32] estimated cost of health:" in r.stdout and "dry run" in r.stdout
    assert not (tmp_path / "run" / "health").exists()
    r = _script("b32_01_health.sh", dict(env, RSE_B32_MOCK_MIN_H="100000"))
    assert r.returncode == 5, r.stdout[-2000:] + r.stderr[-2000:]
    assert not (tmp_path / "run" / "headroom").exists()
    sub = subprocess.run([sys.executable, "-I", str(REPO / "rse" / "b32" / "cli.py"), "health-gate-override",
                          "--domain", domain, "--run-dir", str(tmp_path / "run"), "--mock", "--accept", "H",
                          "--reason", "test"], env=dict(env, RSE_B32_MOCK_MIN_H="100000"), capture_output=True,
                         text=True)
    assert sub.returncode == 0, sub.stderr[-2000:]
    r = _script("b32_01_health.sh", dict(env, RSE_B32_MOCK_MIN_H="100000"))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "[b32] health stage: complete |H|" in r.stdout and (tmp_path / "run" / "done" / "headroom_freeze.json").exists()
    if domain == "code":                                               # two health stages, one per tests index
        assert (tmp_path / "run" / "health_s" / "score_complete.json").exists()
    r = _script("b32_01_health.sh", dict(env, RSE_B32_MOCK_MIN_H="100000"))
    assert r.returncode == 0 and "GPU preflight skipped" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    r = _script("b32_00_prepare.sh", dict(env, RSE_MOCK="0"))         # a mock switch on a real run: refused
    assert r.returncode == 3
    r = _script("b32_01_health.sh", dict(env, RSE_B32_DOMAIN="chess"))
    assert r.returncode == 3
