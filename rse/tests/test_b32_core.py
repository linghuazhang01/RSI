"""rse.b32 foundation (config, common, domain, lock) and the two edits to existing code (rse.lcb.score.run hooks,
rse.i2.sets2 union roles). CPU only; the mock runs are laptop runs in a temp dir."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.b32 import common as CM  # noqa: E402
from rse.b32 import config as K  # noqa: E402
from rse.b32 import domain as D  # noqa: E402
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
    for k in (K.CONC_ENV, K.CONC64_ENV, K.MOCK_MIN_H_ENV, LK.GENERATION_ENV, K.OUT_ENV, "RSE_TOKENIZER_SHA"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RSI_GDN_PREFILL_BACKEND", "triton")


def _mock_run(rd: Path, name: str = "math", guard: bool = True) -> Path:
    dom = D.get(name)
    LK.prepare(rd, dom, True)
    if guard:
        LK.guard(rd, dom, [0, 1, 2], True)
    return rd


# ---------------------------------------------------------------- config (section 11)
def test_serving_plan_numbers_exact():
    want = {("code", "32768"): (38, 36, 0.8441), ("math", "32768"): (40, 40, 0.886),
            ("code", "65536"): (18, 16, 0.7704), ("math", "65536"): (19, 16, 0.7521)}
    for d in K.DOMAINS:
        conc, src, plans = K.concurrency_for(d, {})
        assert src == "plan"
        for cap in ("32768", "65536"):
            safe, val, share = want[(d, cap)]
            assert plans[cap]["safe"] == safe and plans[cap]["value"] == val and conc[cap] == val
            assert plans[cap]["demand_share"] == share
            assert plans[cap]["demand_p99"] <= K.HEADROOM * K.MEASURED_POOL_TOKENS
    p = K.plan_concurrency(32768, 1500)
    assert p["running_seqs"] == 72 and p["live_mean"] == 1500 + 16384
    v = K.validation_80k()
    assert v["bound_share"] > 1.3 > v["measured_kv_p95"]            # the bound is conservative at the measured point


def test_concurrency_env_override_and_digest():
    conc, src, _ = K.concurrency_for("code", {K.CONC_ENV: "20"})
    assert conc == {"32768": 20, "65536": 16} and src == "env"
    conc, src, _ = K.concurrency_for("math", {K.CONC64_ENV: "8"})
    assert conc == {"32768": 40, "65536": 8} and src == "env"
    with pytest.raises(SystemExit):
        K.concurrency_for("code", {K.CONC_ENV: "0"})
    with pytest.raises(SystemExit):
        K.concurrency_for("chess", {})
    assert K.config_digest("code") != K.config_digest("math") and len(K.config_digest("code")) == 16


# ---------------------------------------------------------------- common
def test_common_hashing_sealed_paths(tmp_path, monkeypatch):
    assert CM.sha_ids(["b", "a"]) == CM.sha_ids(["a", "b"])
    from rse import sets as SE
    assert CM.sha_ids(["x", "y"]) == SE.sha(["y", "x"])
    rec = CM.sealed({"a": 1, "b": [1, 2]})
    CM.dump(tmp_path / "r.json", rec)
    assert CM.load_sealed(tmp_path / "r.json", "t") == rec
    d = json.loads((tmp_path / "r.json").read_text())
    d["a"] = 2
    (tmp_path / "r.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited"):
        CM.load_sealed(tmp_path / "r.json", "t")
    P = CM.Paths(tmp_path)
    assert P.headroom == tmp_path / "headroom" / "frozen.json" and P.gate == tmp_path / "health" / "gate.json"
    assert CM.gpus("0, 1,2") == [0, 1, 2]
    assert CM.default_run_dir("code").parts[-3:-1] == ("rse_b32", "code")
    monkeypatch.setenv(K.OUT_ENV, str(tmp_path / "o"))
    assert CM.default_run_dir("math") == tmp_path / "o"


def test_add_common_domain_from_env(monkeypatch):
    import argparse
    monkeypatch.setenv(K.DOMAIN_ENV, "math")
    p = argparse.ArgumentParser()
    CM.add_common(p)
    a = p.parse_args(["--run-dir", "R", "--gpus", "1,2"])            # --gpus accepted by a non-GPU command too
    assert a.domain == "math" and a.gpus == "1,2" and not a.mock
    monkeypatch.delenv(K.DOMAIN_ENV)
    p = argparse.ArgumentParser()
    CM.add_common(p, gpu=True)
    with pytest.raises(SystemExit):
        p.parse_args(["--run-dir", "R"])                               # neither --domain nor the env
    assert p.parse_args(["--run-dir", "R", "--domain", "code"]).domain == "code"


def test_run_dir_lock(tmp_path):
    with CM.run_dir_lock(tmp_path):
        with pytest.raises(SystemExit, match="exists"):
            with CM.run_dir_lock(tmp_path):
                pass
    assert not (tmp_path / ".i2_lock").exists()


# ---------------------------------------------------------------- domains
def test_math_ids_apply_exclusions():
    dom = D.get("math")
    s, e = dom.ids("S"), dom.ids("E")
    assert (s["role"], s["n"], s["n_source"]) == ("E_a", 279, 300)
    assert (e["role"], e["n"], e["n_source"]) == ("E_b", 285, 300)
    ex, info = D.math_exclusions()
    assert len(ex) == 36 and len(s["excluded"]) == 21 and len(e["excluded"]) == 15
    assert not (set(s["ids"]) | set(e["ids"])) & ex and not set(s["ids"]) & set(e["ids"])
    assert set(s["excluded"]) | set(e["excluded"]) == ex
    assert s["sha256"] == CM.sha_ids(s["ids"]) and s["ids"] == sorted(s["ids"])
    assert set(info) == {"h_dev_sha256", "reviewed_sha256", "ids_sha256"}
    assert dom.score_role("S+E") == "E_a+E_b" and dom.score_role("E") == "E_b"
    with pytest.raises(SystemExit):
        dom.score_role("S+S")
    with pytest.raises(SystemExit):
        dom.ids("T")


def test_code_ids():
    """Code: S = T_S (TACO-Verified, 600), E = L_E (282); L_S is not a b32 role; one stage per role."""
    from rse.lcb import sets as SE
    dom = D.get("code")
    s, e = dom.ids("S"), dom.ids("E")
    assert (s["role"], e["role"]) == ("T_S", "L_E")
    assert (s["n"], e["n"]) == (600, 282) and s["excluded"] == [] and s["excluded_sha256"] is None
    assert all(i.startswith("taco/") for i in s["ids"]) and not set(s["ids"]) & set(e["ids"])
    assert e["sha256"] == SE.load("L_E")["sha256"]
    lsids = set(SE.load("L_S")["ids"])
    assert not lsids & (set(s["ids"]) | set(e["ids"]))                 # L_S is reserved: in no b32 role
    with pytest.raises(SystemExit, match="mixes T_S and L_E"):
        dom.score_role("S+E")
    assert dom.score_role("S") == "T_S" and dom.score_role("E") == "L_E"
    assert dom.health_stages() == [("health", "E"), ("health_s", "S")]
    assert dom.health_stage("E") == "health" and dom.health_stage("S") == "health_s"
    assert D.get("math").health_stages() == [("health", "S+E")] and D.get("math").health_stage("S") == "health"
    lc = dom.lock_core(True, False)
    assert lc["dataset"] == "lcb_v6" and lc["construction_dataset"] == "taco_verified"
    assert "lcb_grader_image_id" not in lc and set(lc["lcb_split_sha256"]) == {"L_E"}
    assert lc["lcb_unused_roles"] == ["L_S", "L_T"]
    assert lc["taco"]["T_S_sha256"] == s["sha256"] and lc["taco"]["mock_manifest"] is True
    assert D.get("math").lock_core(True, False)["grader"]["name"] == "rse.grading.strict_grade"
    with pytest.raises(SystemExit):
        D.get("chess")


def test_mock_taco_manifest_only_in_mock(monkeypatch, tmp_path):
    dom = D.get("code")
    monkeypatch.setenv("RSE_MOCK", "0")
    with pytest.raises(SystemExit, match="laptop-only"):
        dom.ids("S")
    # a manifest marked mock at the real location is refused outside RSE_MOCK=1 as well
    monkeypatch.delenv(D.MOCK_TACO_MANIFEST_ENV)
    from rse.taco import config as TC
    p = tmp_path / "sets_taco.json"
    D.write_mock_taco_manifest(p)
    monkeypatch.setattr(TC, "MANIFEST", p)
    with pytest.raises(SystemExit, match="synthetic mock manifest"):
        dom.ids("S")


def test_code_construction_ids_t_s_only():
    """Construction material comes from T_S only: an L_E or L_S id is refused by name (LeakRefused), any other id
    outside S as well; math keeps the generic S check."""
    from rse.lcb import build as LB
    from rse.lcb import sets as SE
    dom = D.get("code")
    s_ids = dom.ids("S")["ids"]
    dom.check_construction_ids(s_ids[:3], s_ids, "t")
    for r in ("L_E", "L_S"):
        with pytest.raises(LB.LeakRefused, match=f"LiveCodeBench {r} id"):
            dom.check_construction_ids(s_ids[:1] + SE.load(r)["ids"][:1], s_ids, "t")
    with pytest.raises(LB.LeakRefused, match="outside"):
        dom.check_construction_ids(["taco/atcoder/1"], s_ids, "t")
    m = D.get("math")
    with pytest.raises(LB.LeakRefused):
        m.check_construction_ids(m.ids("E")["ids"][:1], m.ids("S")["ids"], "t")


def test_mock_taco_meta_and_testtype_mix():
    """The mock T_S manifest carries synthetic per-id metadata (almost all stdin, a few functional) that the code
    domain's meta returns in mock runs; L_E metadata comes from the real LCB file with its test type."""
    dom = D.get("code")
    s, e = dom.ids("S")["ids"], dom.ids("E")["ids"]
    m = dom.meta(s + e, mock=True)
    assert {m[i]["platform"] for i in s} == {"atcoder", "codeforces", "codewars"}
    assert {m[i]["difficulty"] for i in s} == set(D.MOCK_TACO_DIFFICULTIES)
    fn = sum(1 for i in s if m[i]["testtype"] == "functional")
    assert fn == 600 // D.MOCK_TACO_FUNCTIONAL_EVERY
    from rse.b32 import health as H
    mix = H.testtype_mix(m, e)
    assert mix["n"] == 282 and 30 < mix["functional_pct"] < 55 and mix["other"] == 0
    assert H.testtype_mix(m, s)["stdin_pct"] > 95


def test_domain_score_dispatch(tmp_path, monkeypatch):
    from rse.i2 import score as SC2
    from rse.lcb import score as LS
    seen = {}
    monkeypatch.setattr(LS, "run", lambda stage, **kw: seen.setdefault(kw["role"], (stage, kw)) and {"errors": 0})
    monkeypatch.setattr(SC2, "run", lambda stage, **kw: seen.setdefault("i2", (stage, kw)) and {"errors": 0})
    monkeypatch.setattr(LK, "lock", lambda rd, dom, mock, **a: {"core": {}})
    ads = [{"name": "zero", "kind": "zero", "samples": 4}]
    code, math = D.get("code"), D.get("math")
    s_ids, e_ids = code.ids("S")["ids"][:2], code.ids("E")["ids"][:2]
    kw0 = dict(run_dir=tmp_path, label="health", adapters=ads, blocks={"zero": [0, 1]}, selection=None,
               keep_tokens=True, gpus=[0], mock=True, cap=32768)
    code.score(tmp_path / "health", role="E", ids=e_ids, concurrency=36, **kw0)
    code.score(tmp_path / "health_s", role="S", ids=s_ids, concurrency=36, **kw0)
    math.score(tmp_path / "st", role="S+E", ids=math.ids("S")["ids"][:1] + math.ids("E")["ids"][:1], concurrency=40,
               **kw0)
    _, kw = seen["L_E"]
    assert kw["concurrency"] == 36 and kw["blocks_by_adapter"] == {"zero": [0, 1]} and kw["source"] is None
    assert kw["concurrency_fn"]({}, "health") == 36 and callable(kw["lock_fn"])
    _, kw = seen["T_S"]                                                # T_S: the TACO items, index and grader
    assert isinstance(kw["source"], D.TacoSource) and kw["source"].dataset == "taco_verified"
    _, kw = seen["i2"]
    assert kw["role"] == "E_a+E_b" and kw["concurrency"] == 40 and kw["orig_caps"] == [] and kw["bf_caps"] == []
    assert kw["adapters"][0]["blocks"] == [0, 1] and kw["adapters"][0]["samples"] == 4
    # an id of the other role (or of L_S) never reaches a stage: S stage with an L_E id, E stage with a T_S id
    from rse.lcb import sets as SE
    for role, bad in (("S", e_ids[:1]), ("E", s_ids[:1]), ("E", SE.load("L_S")["ids"][:1]),
                      ("S", SE.load("L_S")["ids"][:1])):
        with pytest.raises(SystemExit, match="outside role"):
            code.score(tmp_path / "x", role=role, ids=bad, concurrency=36, **kw0)
    with pytest.raises(SystemExit, match="outside role"):
        math.score(tmp_path / "x", role="S", ids=math.ids("E")["ids"][:1], concurrency=40, **kw0)
    with pytest.raises(SystemExit, match="mixes"):
        code.score(tmp_path / "x", role="S+E", ids=s_ids + e_ids, concurrency=36, **kw0)


def test_lcb_score_source_never_grades_lcb_roles(tmp_path, monkeypatch):
    """rse.lcb.score.run with an injected source refuses an LCB role; T_S items come from the source (not
    rse.lcb.items), the grader from source.make_grader (the TACO index), the stage dataset tag is the source's."""
    from rse.lcb import score as LS
    rd = _mock_run(tmp_path / "run", "code")
    kw = dict(label="health", ids=["x"], adapters=[{"name": "zero", "kind": "zero"}], cap=32768,
              blocks_by_adapter={"zero": [0, 1]}, mock=True, gpus=[0], run_dir=rd,
              lock_fn=lambda r, m: None, concurrency_fn=lambda lk, lab: 36)
    for role in ("L_E", "L_S", "L_T", "T_S+L_E"):
        with pytest.raises(SystemExit, match="never grades it"):
            LS.run(rd / "x", role=role, source=D.TacoSource(), **kw)
    assert not (rd / "x" / "stage.json").exists()

    class Src:
        dataset = "taco_verified"
        calls = []

        def load_items(self, role):
            self.calls.append(("items", role))
            return {}

        def make_grader(self, out):
            self.calls.append(("grader", str(out)))
            raise SystemExit("stop: grader requested from the source")

        def meta(self, ids, mock=False):
            return {}
    src = Src()
    from rse import degen as DEG
    from rse import runlock as RL
    from rse.lcb import config as L
    monkeypatch.setattr(RL, "verify", lambda *a, **k: {"core": {}, "core_sha": "x"})
    monkeypatch.setattr(DEG, "require_state", lambda *a, **k: None)
    monkeypatch.setattr(L, "card_mismatch", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="grader requested from the source"):
        LS.run(rd / "y", role="T_S", source=src, **dict(kw, mock=False))
    assert src.calls[0] == ("items", "T_S") and src.calls[1][0] == "grader"


# ---------------------------------------------------------------- existing-code edits
def test_sets2_union_roles(monkeypatch):
    from rse import items as IT
    from rse.i2 import sets2 as S2
    rows = {"E_a": {"a1": {"id": "a1"}, "a2": {"id": "a2"}}, "E_b": {"b1": {"id": "b1"}}, "S": {"a1": {"id": "a1"}}}
    monkeypatch.setattr(IT, "load", lambda role, items_dir=None: dict(rows[role]))
    assert sorted(S2.load_items("E_a+E_b")) == ["a1", "a2", "b1"]
    assert sorted(S2.load_items("E_b")) == ["b1"]
    with pytest.raises(SystemExit, match="two parts"):
        S2.load_items("E_a+S")


def test_lcb_score_run_lock_hooks(tmp_path, monkeypatch):
    """Default: rse.lcb.health.lock is called; injected lock_fn / concurrency_fn replace it (stopped before any
    generation by a concurrency mismatch)."""
    from rse.lcb import health as LH
    from rse.lcb import score as LS
    rd = _mock_run(tmp_path / "run", "code")

    class Called(Exception):
        pass

    def boom(*a, **k):
        raise Called()
    monkeypatch.setattr(LH, "lock", boom)
    kw = dict(label="health", role="L_S+L_E", ids=["x"], adapters=[{"name": "zero", "kind": "zero"}], cap=32768,
              blocks_by_adapter={"zero": [0, 1]}, mock=True, gpus=[0], run_dir=rd)
    with pytest.raises(Called):
        LS.run(rd / "health", **kw)
    calls = []
    with pytest.raises(SystemExit, match="concurrency 5 per replica, the run lock gives 7"):
        LS.run(rd / "health", concurrency=5, lock_fn=lambda r, m: calls.append((r, m)),
               concurrency_fn=lambda lk, lab: 7, **kw)
    assert calls == [(rd, True)] and not (rd / "health" / "stage.json").exists()


# ---------------------------------------------------------------- run lock
def test_prepare_lock_core_and_refusals(tmp_path, monkeypatch):
    rd = _mock_run(tmp_path / "m", "math", guard=False)
    lk = json.loads((rd / "run_lock.json").read_text())
    c = lk["core"]
    assert (c["iteration"], c["domain"], c["generation"], c["base_adapter"], c["cap"]) == ("b32", "math", 1, None, 32768)
    assert c["concurrency"] == {"32768": 40, "65536": 16} and c["concurrency_source"] == "plan"
    assert c["sets"]["S"]["n"] == 279 and c["sets"]["E"]["n"] == 285 and c["model_fingerprint"].startswith("mock:")
    assert set(c["exclusions"]) == {"h_dev_sha256", "reviewed_sha256", "ids_sha256"}
    assert lk["b32_serving_plan"]["concurrency"] == 40 and lk["b32_serving_plan"]["checked"] is False
    LK.lock(rd, D.get("math"), True)
    LK.prepare(rd, D.get("math"), True)                               # idempotent
    with pytest.raises(SystemExit, match="domain 'math', not 'code'"):
        LK.lock(rd, D.get("code"), True)
    with pytest.raises(SystemExit, match="mock"):
        LK.lock(rd, D.get("math"), False)
    monkeypatch.setenv(K.CONC_ENV, "12")                               # an env value must equal the locked one
    with pytest.raises(SystemExit, match="concurrency"):
        LK.lock(rd, D.get("math"), True)
    monkeypatch.delenv(K.CONC_ENV)
    with pytest.raises(SystemExit, match="b32_build"):
        LK.lock(rd, D.get("math"), True, b32_build={"x": 1})
    monkeypatch.setenv(LK.GENERATION_ENV, "2")
    with pytest.raises(SystemExit, match="generation 2"):
        LK.prepare(tmp_path / "g2", D.get("math"), True)
    monkeypatch.delenv(LK.GENERATION_ENV)
    with pytest.raises(SystemExit, match="another run"):
        LK.prepare(rd, D.get("code"), True)


def test_prepare_card_refusal(tmp_path, monkeypatch):
    dom = D.get("code")
    with pytest.raises(SystemExit, match="79.6"):
        LK.serving_plan(dom, 139.8, mock=False, env={})
    with pytest.raises(SystemExit, match="cannot read the GPU memory"):
        LK.serving_plan(dom, None, mock=False, env={})
    p = LK.serving_plan(dom, 80.4, mock=False, env={})
    assert p["checked"] and p["concurrency"] == 36 and p["source"] == "plan"
    p = LK.serving_plan(dom, 139.8, mock=False, env={K.CONC_ENV: "48"})
    assert p["concurrency"] == 48 and p["source"] == "env" and p["total_gib"] == 139.8
    from rse.lcb import config as L
    assert L.card_mismatch(p, 79.6) and not L.card_mismatch(p, 139.0)


def test_env_concurrency_recorded_at_prepare(tmp_path, monkeypatch):
    monkeypatch.setenv(K.CONC_ENV, "24")
    rd = _mock_run(tmp_path / "c", "code", guard=False)
    c = json.loads((rd / "run_lock.json").read_text())["core"]
    assert c["concurrency"] == {"32768": 24, "65536": 16} and c["concurrency_source"] == "env"
    LK.lock(rd, D.get("code"), True)
    monkeypatch.delenv(K.CONC_ENV)
    LK.lock(rd, D.get("code"), True)                                   # unset: the locked value stands


def test_real_lock_resolves_tokenizer_when_env_unset(tmp_path, monkeypatch):
    """Audit b32 #1: a manual rse/b32/cli.py command on a real run dir has no RSE_TOKENIZER_SHA (only the scripts set
    it); LK.lock(mock=False) then resolves the checkpoint's tokenizer fingerprint as prepare does instead of
    comparing None with the locked value."""
    import rsicore.config as RC

    from rse import note as N
    from rse import runlock as RL
    ck = tmp_path / "ckpt"
    ck.mkdir()
    (ck / "tokenizer.json").write_text('{"v": 1}')
    seen = []
    monkeypatch.setattr(RC, "resolve_model", lambda m: seen.append(m) or ck)
    sha = N.tokenizer_fingerprint(ck)
    dom = D.get("math")
    monkeypatch.setenv("RSE_TOKENIZER_SHA", sha)
    core = dict(LK.lock_want(dom, False), model_fingerprint="fp")
    assert core["tokenizer_sha256"] == sha and not seen                 # env set: used as is, nothing resolved
    rd = tmp_path / "real"
    RL.create(rd, core)
    monkeypatch.delenv("RSE_TOKENIZER_SHA")
    assert LK.tokenizer_sha(True) is None and not seen                 # mock: never resolved
    LK.lock(rd, dom, False)                                            # env unset: fingerprint of C.MODEL's checkpoint
    assert seen and seen[-1] == LK.C.MODEL
    (ck / "tokenizer.json").write_text('{"v": 2}')                     # another tokenizer is still refused
    with pytest.raises(SystemExit, match="tokenizer_sha256"):
        LK.lock(rd, dom, False)
