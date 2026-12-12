"""rchain core (Part A): constants, paths, math fold manifest (determinism, disjointness incl. sealed by hash), roles,
locks, the rse.i2.sets2 dispatch, the scorer's default stage spec unchanged, the export's tau_cap."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rse import config as C  # noqa: F401  (sys.path, FW01_MODEL)
from rse.rchain import config as K
from rse.rchain import paths as P


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("RSE_RCHAIN_") or k in ("RSE_I2_MOCK_SKILL", "RSE_B32_CONCURRENCY"):
            monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------- config / paths
def test_constants_and_digest():
    assert K.CAP == 32768 and K.TOP_GATE == 3 and K.PROBE_N == 48 and K.FOLD_N == 300 and K.N_FOLDS == 5
    assert K.ACCEPT_H_LEVEL == 0.80 and K.ACCEPT_V_LEVEL == 0.90 and K.ACCEPT_V_MARGIN == -3.0
    assert K.GATE_SLOTS[0] == K.GATE_ZEROS["zT"] and K.GATE_SLOTS[1] == K.GATE_ZEROS["zC"]
    assert K.config_digest("math") == K.config_digest("math") != K.config_digest("code")
    with pytest.raises(SystemExit):
        K.config_digest("vision")


def test_gpu_split(monkeypatch):
    assert K.gpu_split([0, 1, 2, 3, 4, 5, 6, 7], {}) == ([0, 1, 2, 3, 4], [5, 6, 7])
    assert K.gpu_split([0, 1, 2], {}) == ([0, 1], [2])
    assert K.gpu_split(None, {"RSE_GPUS": "0,1,2,3", "RSE_RCHAIN_SESSION_GPUS": "0,1",
                              "RSE_RCHAIN_PROBE_GPUS": "2,3"}) == ([0, 1], [2, 3])
    with pytest.raises(SystemExit, match="overlap"):
        K.gpu_split([0, 1, 2, 3], {"RSE_RCHAIN_SESSION_GPUS": "0,1", "RSE_RCHAIN_PROBE_GPUS": "1,2"})
    with pytest.raises(SystemExit, match="not all in"):
        K.gpu_split([0, 1, 2, 3], {"RSE_RCHAIN_SESSION_GPUS": "0,1", "RSE_RCHAIN_PROBE_GPUS": "7"})
    assert K.history_mode({}) == ("attr", "attr") and K.history_mode({K.HISTORY_ENV: "raw"}) == ("raw", "raw-native")
    with pytest.raises(SystemExit):
        K.history_mode({K.HISTORY_ENV: "both"})


def test_paths(tmp_path):
    cp = P.ChainPaths(tmp_path / "R", "math")
    gp = cp.gen(3)
    assert gp.root == tmp_path / "R" / "gens" / "g03" and gp.session_run == gp.sessions / "rchain_g03"
    assert gp.notes == gp.cards / "notes.md" and gp.gate_record == gp.gate / "gate.json"
    assert gp.model_dir.name == "qwen3.5-9b_rchain_math_g03" and gp.model_dir.parent == gp.root / "model"
    from fw01 import profile as FP
    assert FP.model_key(str(gp.model_dir)) == "qwen3.5-9b"
    fp = cp.final_paths()
    assert fp.record == tmp_path / "R" / "final" / "final.json" and fp.lock.name == "run_lock.json"
    assert cp.edit_file(2, "CA_t03", "safetensors", random=True).name == "g02_CA_t03__random.safetensors"
    for a in ("g", "root", "lock", "guard", "guard_calib", "health", "health_s", "frozen", "diagnosis", "experience",
              "probe", "sessions", "session_run", "collect", "candidates", "filter", "gate", "gate_H", "gate_V",
              "gate_record", "accept", "model_dir", "model_record", "cards", "notes", "state", "logs"):
        assert hasattr(gp, a), a
    for a in ("root", "lock", "record", "roles", "screen_ids", "view", "edits", "gens", "final", "logs", "gpu_hours",
              "busy"):
        assert hasattr(cp, a), a
    monkeypatch_root = P.default_root("math")
    assert monkeypatch_root.parts[-3:] == ("rse_rchain", "math", "qwen35-9b")


# ---------------------------------------------------------------- math folds
def test_fold_manifest_is_the_deterministic_draw():
    from rse.rchain import folds as F
    stored = F.load()
    again = F.derive()
    assert stored["folds"] == again["folds"] and stored["sha256"] == again["sha256"]
    assert stored["n_folds"] == 5 and stored["fold_n"] == 300 and stored["n_candidates"] == 2224
    allids = [i for v in stored["folds"].values() for i in v]
    assert len(allids) == len(set(allids)) == 1500
    F.verify_rederive()
    from rse.i2 import sets2 as S2
    from rse import sets as SE
    man = SE.load()
    used = set().union(*(set(man["roles"][r]) for r in ("S", "P", "E_a", "E_b")))
    assert not used & set(allids)
    assert not {S2.id_hash(i) for i in allids} & set(man["sealed"]["id_sha256"])
    assert set(S2.load_hconf()["ids"]) & set(allids)            # Hc_pool is part of the candidate pool


def test_fold_disjointness_refuses_sealed_by_hash(monkeypatch):
    from rse import sets as SE
    from rse.i2 import sets2 as S2
    from rse.rchain import folds as F
    folds = F.load()["folds"]
    real = SE.load()

    def fake_load(*a, **k):
        d = json.loads(json.dumps(real))
        d["sealed"]["id_sha256"] = list(d["sealed"]["id_sha256"]) + [S2.id_hash(folds["G_2"][7])]
        return d
    monkeypatch.setattr(SE, "load", fake_load)
    with pytest.raises(SystemExit, match="sealed"):
        F.check_disjoint(folds)


def test_fold_disjointness_refuses_overlaps():
    from rse import sets as SE
    from rse.rchain import folds as F
    folds = json.loads(json.dumps(F.load()["folds"]))
    folds["G_3"][0] = folds["G_1"][0]
    with pytest.raises(SystemExit, match="G_1 and G_3"):
        F.check_disjoint(folds)
    folds = json.loads(json.dumps(F.load()["folds"]))
    folds["G_1"][0] = SE.load()["roles"]["E_b"][0]
    with pytest.raises(SystemExit, match="E_b"):
        F.check_disjoint(folds)


def test_fold_items_export_and_sets2_dispatch(tmp_path, monkeypatch):
    from rse.i2 import sets2 as S2
    from rse.rchain import folds as F
    man = F.load()
    pool = tmp_path / "pool.jsonl"
    want = sorted({i for v in man["folds"].values() for i in v} | set(man["final"]["ids"]))
    with open(pool, "w") as f:
        f.write(json.dumps({"id": "unrelated-1", "prompt": "x"}) + "\n")
        for i in want:
            f.write(json.dumps({"id": i, "prompt": f"problem {i}", "answer": "1"}) + "\n")
    items = tmp_path / "items"
    rec = F.export_items(items, pool)
    assert rec["n"] == 1800 and (items / K.MATH_FOLD_ITEMS).exists()
    fin = S2.load_items("rchain_math:G_final") if False else None
    monkeypatch.setenv("RSE_ITEMS_DIR", str(items))
    assert sorted(S2.load_items("rchain_math:G_final")) == man["final"]["ids"]
    monkeypatch.setenv("RSE_ITEMS_DIR", str(items))
    rows = S2.load_items("rchain_math:G_2")
    assert sorted(rows) == man["folds"]["G_2"] and rows[man["folds"]["G_2"][0]]["messages"][0]["role"] == "user"
    both = S2.load_items("rchain_math:G_1+rchain_math:G_3")
    assert len(both) == 600
    (items / K.MATH_FOLD_ITEMS).write_text((items / K.MATH_FOLD_ITEMS).read_text() + "\n")
    with pytest.raises(SystemExit, match="changed"):
        S2.load_items("rchain_math:G_2")
    with pytest.raises(SystemExit, match="data/"):
        from rse import config as RC
        F.export_items(RC.REPO / "data" / "x", pool)


# ---------------------------------------------------------------- roles
def test_roles_math():
    from rse.rchain import roles as RR
    d = RR.RchainDomain("math", "fold:2", model_path="mock:x", mock=True)
    s, e = d.ids("S"), d.ids("E")
    assert s["role"] == "E_a" and s["n"] == 279 and e["role"] == "rchain_math:G_2" and e["n"] == 300
    assert d.score_role("S+E") == "E_a+rchain_math:G_2" and d.health_stages() == [("health", "S+E")]
    assert d.health_stage("E") == "health"
    f = RR.RchainDomain("math", "final", mock=True).ids("E")
    assert f["role"] == "rchain_math:G_final" and f["n"] == 300
    assert not set(f["ids"]) & set(e["ids"]) and not set(s["ids"]) & set(e["ids"])
    with pytest.raises(SystemExit, match="outside role"):
        d.check_stage_ids("E", e["ids"][:3] + s["ids"][:1])
    with pytest.raises(SystemExit):
        RR.RchainDomain("math", "fold:9", mock=True).ids("E")
    with pytest.raises(SystemExit):
        RR.parse_e_role("G_1")
    b = d.gen_spec_base(K.CAP, True)
    assert b["dataset"] == "simple_math_pool" and b["cap"] == K.CAP and "grader" not in b
    assert RR.n_folds("math") == 5


def test_roles_code_mock_manifest(tmp_path, monkeypatch):
    """Code roles from the mock T_S manifest and a synthetic fold manifest (RSE_MOCK=1 only)."""
    from rse.b32 import domain as BD
    from rse.rchain import roles as RR
    monkeypatch.setenv("RSE_MOCK", "1")
    monkeypatch.setenv("RSE_B32_MOCK_TACO_MANIFEST", str(tmp_path / "taco.json"))
    BD.write_mock_taco_manifest(tmp_path / "taco.json")
    ids = [f"taco/atcoder/{200000 + k}" for k in range(600)]
    from rse.rchain import folds as F
    fm = {"version": "rchain-code-v1", "mock": True, "n_folds": 2, "fold_n": 300,
          "folds": {"G_1": ids[:300], "G_2": ids[300:]}, "sha256": {"G_1": F.sha_ids(ids[:300]),
                                                                     "G_2": F.sha_ids(ids[300:])}}
    (tmp_path / "folds.json").write_text(json.dumps(fm))
    monkeypatch.setenv(RR.MOCK_FOLDS_MANIFEST_ENV, str(tmp_path / "folds.json"))
    d = RR.RchainDomain("code", "fold:1", mock=True)
    assert d.ids("S")["role"] == "T_S" and d.ids("S")["n"] == 600 and d.ids("E")["role"] == "rchain_code:G_1"
    assert d.health_stages() == [("health", "E"), ("health_s", "S")] and d.health_stage("S") == "health_s"
    assert d.stage_dataset("E") == "taco_verified" and RR.RchainDomain("code", "final", mock=True).stage_dataset("E") \
        == "lcb_v6"
    with pytest.raises(SystemExit, match="one tests source"):
        d.score_role("S+E")
    assert RR.n_folds("code", True) == 2
    monkeypatch.setenv("RSE_MOCK", "0")
    with pytest.raises(SystemExit, match="laptop-only"):
        RR.code_folds_manifest_path()


def test_math_path_does_not_import_code_modules():
    """The math roles, folds, locks and health never import rse.taco / rse.lcb item modules at import time."""
    import subprocess
    import sys
    code = ("import sys; sys.path[:0] = ['.', 'eval']\n"
            "from rse.rchain import roles, folds, lock, health, gate, merge, driver\n"
            "d = roles.RchainDomain('math', 'fold:1', mock=True); d.ids('S'); d.ids('E')\n"
            "bad = [m for m in sys.modules if m.startswith(('rse.taco', 'rse.lcb.items', 'rse.lcb.sets'))]\n"
            "assert not bad, bad\n")
    repo = Path(__file__).resolve().parents[2]
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


# ---------------------------------------------------------------- locks
def make_chain(tmp_path, monkeypatch, domain="math", max_gens=None, n_folds=None):
    """A mock chain lock (views stubbed: view_sha None) and chain.json."""
    from rse.rchain import lock as LK
    from rse.rchain import record as RC
    monkeypatch.setenv("RSE_MOCK", "1")
    if max_gens is not None:
        monkeypatch.setenv("RSE_RCHAIN_MOCK_MAX_GENS", str(max_gens))
    cp = P.ChainPaths(tmp_path / "R", domain)
    lk = LK.create_chain(cp, domain, True, view_sha=None)
    if n_folds is not None:                   # rewrite the core (tests of the folds_exhausted rule)
        from rse import runlock as RL
        core = dict(lk["core"], roles=dict(lk["core"]["roles"], n_folds=n_folds))
        cp.lock.unlink()
        RL.create(cp.root, core)
        lk = RL.load(cp.root)
    RC.init(cp, domain, lk["core_sha"])
    return cp


def test_chain_and_gen_locks(tmp_path, monkeypatch):
    from rse import runlock as RL
    from rse.rchain import lock as LK
    cp = make_chain(tmp_path, monkeypatch)
    lk = RL.load(cp.root)
    c = lk["core"]
    assert c["iteration"] == "rchain" and c["cap"] == 32768 and c["concurrency"] == {"32768": 40}
    assert c["roles"]["screen"]["n"] == 279 and c["roles"]["n_folds"] == 5 and c["roles"]["final"]["n"] == 300
    assert c["history_mode"] == "attr" and c["arm"] == "attr" and c["max_gens"] == 5 and c["k_sessions"] == 8
    assert "rchain_serving_plan" in lk
    LK.verify_chain(cp, True)
    with pytest.raises(SystemExit, match="mock"):
        LK.verify_chain(cp, False)
    LK.create_chain(cp, "math", True, view_sha=None)          # idempotent
    monkeypatch.setenv(K.HISTORY_ENV, "raw")
    with pytest.raises(SystemExit, match="another run"):
        LK.create_chain(cp, "math", True, view_sha=None)
    monkeypatch.delenv(K.HISTORY_ENV)
    g = LK.create_gen(cp, 1, c["model_path"], True)
    gc = g["core"]
    assert gc["iteration"] == "rchain_gen" and gc["generation"] == 1 and gc["parent_generation"] is None
    assert gc["chain_core_sha"] == lk["core_sha"] and gc["sets"]["E"]["role"] == "rchain_math:G_1"
    gp = cp.gen(1)
    LK.verify_gen(gp, True)
    RL.add(gp.root, "rchain_filter", {"record_sha256": "x"})
    with pytest.raises(SystemExit):
        LK.verify_gen(gp, True, rchain_filter={"record_sha256": "y"})
    d = json.loads(gp.lock.read_text())
    d["core"]["model_path"] = "elsewhere"
    gp.lock.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited"):
        LK.verify_gen(gp, True)


def test_chain_record_seal(tmp_path, monkeypatch):
    from rse.rchain import record as RC
    cp = make_chain(tmp_path, monkeypatch)
    RC.update_generation(cp, 1, {"status": "in_progress"})
    RC.update_generation(cp, 1, {"status": "empty"})
    assert RC.generation(cp, 1)["status"] == "empty"
    d = json.loads(cp.record.read_text())
    d["generations"]["1"]["status"] = "accepted"
    cp.record.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited"):
        RC.load(cp)


def test_mock_switches(monkeypatch):
    from rse.rchain import mock as MK
    monkeypatch.setenv("RSE_MOCK", "0")
    monkeypatch.setenv(MK.PLAN_ENV, '{"1": "accept"}')
    with pytest.raises(SystemExit, match="laptop-only"):
        MK.refuse_outside_mock()
    with pytest.raises(SystemExit):
        MK.plan()
    monkeypatch.setenv("RSE_MOCK", "1")
    MK.refuse_outside_mock()
    assert MK.plan() == {1: "accept"}
    assert MK.gate_skills(["A", "B"], 1) == {"A": 0.25, "B": 0.0}
    assert MK.gate_skills({"candidates": ["A"], "randoms": ["AR"]}, 1) == {"A": 0.25, "AR": 0.0}
    assert MK.gate_skills(["A"], 2) is None
    monkeypatch.setenv(MK.PLAN_ENV, '{"1": "empty"}')
    assert MK.gate_skills(["A", "B"], 1) == {"A": -0.05, "B": -0.05}
    with MK.mock_skill_env("lab", ["A"], 1):
        assert json.loads(os.environ["RSE_I2_MOCK_SKILL"]) == {"lab": {"A": -0.05}}
    assert "RSE_I2_MOCK_SKILL" not in os.environ
    monkeypatch.setenv(MK.FINAL_ENV, "pass")
    with MK.mock_skill_env("rchain_final_H", ["M_final", "R_final"]):
        assert json.loads(os.environ["RSE_I2_MOCK_SKILL"])["rchain_final_H"] == {"M_final": 0.25, "R_final": 0.0}
    monkeypatch.setenv(MK.MAX_GENS_ENV, "9")
    with pytest.raises(SystemExit):
        MK.max_gens(True)


# ---------------------------------------------------------------- existing scorers: default spec unchanged
def _mock_run_dir(tmp_path):
    from rse import degen as DEG
    from rse import runlock as RL
    rd = tmp_path / "run"
    RL.create(rd, {"iteration": "test", "mock": True, "backend": C.gdn_backend()})
    DEG.run_calibration(rd / "guard", None, [0], True, run_dir=rd)
    return rd


def test_i2_score_default_spec_unchanged_and_nondefault_keys(tmp_path):
    from rse.i2 import score as SC2
    assert SC2.nondefault_spec(None, 64, None) == {} and SC2.nondefault_spec(None, 64, 9) == {}
    assert SC2.nondefault_spec("fp", 128, 4) == {"base_model_fingerprint": "fp", "max_lora_rank": 128,
                                                  "max_loras": 4}
    rd = _mock_run_dir(tmp_path)
    from rse import sets as SE
    ids = SE.role("E_a")[:6]
    zero = [{"name": "z", "kind": "zero", "samples": 2, "blocks": [0]}]
    kw = dict(label="t", role="E_a", ids=ids, cap=K.CAP, adapters=zero, gpus=[0], mock=True,
              guard_calib=rd / "guard" / "calibration_v3.json", run_dir=rd, orig_caps=[], bf_caps=[])
    SC2.run(tmp_path / "s1", **kw)
    spec = json.loads((tmp_path / "s1" / "stage.json").read_text())["spec"]
    assert set(spec) == {"label", "role", "ids_sha256", "n_items", "cap", "orig_caps", "bf_caps", "decoding", "seed",
                         "block_n", "keep_tokens", "selection", "adapters", "run_lock_core_sha", "guard_calibration",
                         "mock"}
    SC2.run(tmp_path / "s2", **kw, model_path="mock:M1", max_lora_rank=128, max_loras=4)
    spec2 = json.loads((tmp_path / "s2" / "stage.json").read_text())["spec"]
    assert spec2["base_model_fingerprint"] == "mock:mock:M1" and spec2["max_lora_rank"] == 128 \
        and spec2["max_loras"] == 4
    assert {k: v for k, v in spec2.items() if k not in ("base_model_fingerprint", "max_lora_rank", "max_loras")} \
        == spec
    # a stage started with the defaults cannot be resumed with another base model
    with pytest.raises(SystemExit, match="another spec"):
        SC2.run(tmp_path / "s1", **kw, model_path="mock:M2")


def test_export_tau_cap(tmp_path):
    from rse import score as SC
    rows = [{"name": "a", "status": "ok", "art_digest": "d1", "edit": {"rel_max": 0.15}},
            {"name": "b", "status": "ok", "art_digest": "d2", "edit": {"rel_max": 0.15}, "tau_cap": 0.21},
            {"name": "c", "status": "ok", "art_digest": "d3", "edit": {"rel_max": 0.05}, "tau_cap": None}]
    ads = SC.export(rows, tmp_path, None, True, 0)
    assert rows[0]["status"] == "over_cap_deployed" and "a" not in ads
    assert rows[1]["status"] == "ok" and "b" in ads and rows[2]["status"] == "ok"
    assert SC.row_tau({}) == C.TAU and SC.row_tau({"tau_cap": 0.4641}) == 0.4641
