"""rchain scripted seeds, length filter, editor guarantee and the integration fixes (CPU only):
scale_singular semantics on a tiny real checkpoint (factor = multiplier of the singular value), seed rows with matched
randoms and the cap check, the mock seed record (sealed, bound in the lock, resumed), the seed modes, the filter's
rank with the editor guarantee, the shown-interval tag of the cards, the merge's chain.json repair on resume, the
freeze's lock-binding repair, and the M_g fingerprint check of the next generation."""
from __future__ import annotations

import importlib.util
import json
import os

import pytest

from rse import config as C  # noqa: F401
from rse.rchain import config as K
from rse.rchain import seeds as SD

TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("RSE_RCHAIN_") or k in ("RSE_I2_MOCK_SKILL", "RSE_MOCK_GUARD_REJECT", "RSI_DATA_VIEW"):
            monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------- family / modes
def test_family_and_modes(monkeypatch):
    fam = {s["name"]: s for s in K.SEED_FAMILY}
    assert list(fam) == ["SD_t01", "SD_t02", "SD_t03", "SD_t04", "SD_t05"]
    assert [(fam[n]["layers"], fam[n]["factor"]) for n in fam] == [
        ([10, 19], 0.40), ([10, 19], 0.55), ([10, 19], 0.70), ([4, 9], 0.55), ([20, 26], 0.55)]
    assert SD.modules_of(fam["SD_t02"]) == [f"layers.{k}.mlp.down_proj" for k in range(10, 20)]
    assert SD.random_name("SD_t02") == "SDR_t02"
    assert SD.enabled("gen1", 1) and not SD.enabled("gen1", 2) and SD.enabled("all", 4) and not SD.enabled("off", 1)
    assert K.seeds_mode({}) == "off" and K.seeds_mode({K.SEEDS_ENV: "all"}) == "all"
    with pytest.raises(SystemExit):
        K.seeds_mode({K.SEEDS_ENV: "yes"})
    assert K.LENGTH_INCREASE_MAX_TOKENS == 1500 and K.FILTER_MIN_EDITOR == 1
    # the seed constants and the length threshold enter the chain's config digest
    d0 = K.config_digest("math")
    monkeypatch.setattr(K, "LENGTH_INCREASE_MAX_TOKENS", 2000)
    assert K.config_digest("math") != d0


# ---------------------------------------------------------------- scale_singular on a real (tiny) checkpoint
def _store(tmp_path):
    from lora_code.primitives.weights import WeightStore
    from lora_code.tests.test_wedit import _write_ckpt
    return WeightStore(_write_ckpt(tmp_path / "m0", sharded=False, seed=3))


@pytest.mark.skipif(not TORCH, reason="torch / safetensors missing")
def test_scale_singular_shrinks_the_leading_singular_value(tmp_path):
    import torch
    st = _store(tmp_path)
    spec = {"name": "SD_t09", "layers": [0, 0], "factor": 0.9}
    lo, facts = SD.build_lora(spec, st, mock=False)
    m = "layers.0.mlp.down_proj"
    W = st.weight(m)
    S0 = torch.linalg.svdvals(W)
    S1 = torch.linalg.svdvals(W + lo.delta(m))
    assert lo.rank(m) == 1 and facts["sigma0"][m] == pytest.approx(float(S0[0]), rel=1e-4)
    # factor 0.9 multiplies the leading singular value by 0.9 (a SHRINK for factor < 1); the rest stay
    want = sorted([0.9 * float(S0[0])] + S0[1:].tolist(), reverse=True)
    assert sorted(S1.tolist(), reverse=True) == pytest.approx(want, rel=1e-4)
    assert lo.fro_norm(m) / float(W.norm()) == pytest.approx(0.1 * float(S0[0]) / float(W.norm()), rel=1e-4)
    assert SD.delta_diff(lo, lo)[m] == pytest.approx(0.0, abs=1e-6)
    lo2 = lo.copy()
    A, B = lo2.factors[m]
    lo2.factors[m] = (A, B * 1.01)
    assert SD.delta_diff(lo2, lo)[m] == pytest.approx(0.01, rel=1e-3)


@pytest.mark.skipif(not TORCH, reason="torch / safetensors missing")
def test_seed_rows_real_random_and_cap(tmp_path):
    st = _store(tmp_path)
    out = tmp_path / "seeds"
    out.mkdir()
    s, r = SD.seed_rows({"name": "SD_t09", "layers": [0, 0], "factor": 0.9}, 1, out, st, mock=False)
    assert s["kind"] == "seed" and s["origin"] == SD.ORIGIN and s["status"] == "ok" and s["edit"]["type"] == SD.EDIT_TYPE
    assert s["recipe"]["factor"] == 0.9 and s["recipe"]["idx"] == 0 and s["random_partner"] == "SDR_t09"
    assert r["kind"] == "random" and r["paired_with"] == "SD_t09" and r["status"] == "ok"
    assert r["deployed_match"]["ok"] and r["edit"]["modules"] == s["edit"]["modules"]
    # a strong shrink of this (random, flat-spectrum) matrix exceeds ||dW||/||W|| <= 0.1: not built, random not built
    s2, r2 = SD.seed_rows({"name": "SD_t08", "layers": [0, 0], "factor": 0.4}, 1, out, st, mock=False)
    assert s2["status"] == "over_cap" and r2["status"] == "source_over_cap"


# ---------------------------------------------------------------- the mock record on a chain
def test_build_mock_record_resume_and_off(tmp_path, monkeypatch):
    from rse import runlock as RL
    from rse.tests.test_rchain_sessions import make_gen
    monkeypatch.setenv(K.SEEDS_ENV, "gen1")
    cp, gp = make_gen(tmp_path, monkeypatch)
    rec = SD.build(cp, gp, mock=True)
    assert rec["enabled"] and rec["mode"] == "gen1"
    seeds = [x for x in rec["rows"] if x["kind"] == "seed"]
    rnds = [x for x in rec["rows"] if x["kind"] == "random"]
    assert [x["name"] for x in seeds] == [s["name"] for s in K.SEED_FAMILY] and len(rnds) == 5
    assert all(x["status"] == "ok" and x["origin"] == SD.ORIGIN for x in seeds)
    assert {x["paired_with"] for x in rnds} == {x["name"] for x in seeds}
    assert RL.load(gp.root)["rchain_seeds"]["record_sha256"] == rec["record_sha256"]
    assert SD.build(cp, gp, mock=True)["record_sha256"] == rec["record_sha256"]          # resumed, not rebuilt
    assert SD.origin_of(seeds[0]) == "scripted seed" and SD.origin_of({"kind": "editor"}) == "model-written"
    d = json.loads(gp.seeds_record.read_text())
    d["rows"] = d["rows"][:2]
    gp.seeds_record.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited"):
        SD.build(cp, gp, mock=True)


def test_build_off_mode(tmp_path, monkeypatch):
    from rse.tests.test_rchain_sessions import make_gen
    monkeypatch.setenv(K.SEEDS_ENV, "off")
    cp, gp = make_gen(tmp_path, monkeypatch)
    rec = SD.build(cp, gp, mock=True)
    assert not rec["enabled"] and rec["rows"] == [] and rec["mode"] == "off"


# ---------------------------------------------------------------- filter: rank with the editor guarantee
def _row(name, dC, kind="editor", rel=0.05, eligible=True):
    return {"name": name, "dC": dC, "rel_total": rel, "eligible": eligible, "kind": kind}


def test_rank_keeps_an_editor():
    from rse.rchain import filter as FL
    rows = [_row("SD_t01", 9.0, "seed"), _row("SD_t02", 8.0, "seed"), _row("SD_t03", 7.0, "seed"),
            _row("CA_t00", 1.0), _row("CA_t01", 3.0), _row("CA_t02", 5.0, eligible=False)]
    ranked, top = FL.rank(rows, 3, 1)
    assert top == ["SD_t01", "SD_t02", "CA_t01"]          # the last seed of the top gave way to the best editor
    assert next(r for r in ranked if r["name"] == "CA_t01").get("editor_kept")
    _, top0 = FL.rank([dict(r) for r in rows], 3, 0)
    assert top0 == ["SD_t01", "SD_t02", "SD_t03"]
    # no eligible editor: the top stays seeds only; an editor already in the top: unchanged
    _, t2 = FL.rank([_row("SD_t01", 9.0, "seed"), _row("CA_t00", 1.0, eligible=False)], 3, 1)
    assert t2 == ["SD_t01"]
    _, t3 = FL.rank([_row("SD_t01", 9.0, "seed"), _row("CA_t00", 8.0), _row("SD_t02", 7.0, "seed"),
                     _row("CA_t01", 6.0)], 3, 1)
    assert t3 == ["SD_t01", "CA_t00", "SD_t02"]


def test_filter_length_rule_and_seeds(tmp_path, monkeypatch):
    """The real filter on a synthetic mock generation with seeds: an editor thread whose outputs grow is rejected
    with reason 'length_increase'; the seeds are probed by the script, kind 'seed', and SD_t02 (mock gain) ranks
    first; the top keeps an editor."""
    from rse.rchain import filter as FL
    from rse.rchain import sessions as SS
    from rse.tests.test_rchain_sessions import make_experience, make_gen
    monkeypatch.setenv(SD.K.SEEDS_ENV, "gen1")
    monkeypatch.setenv(SD.K.LENGTH_FILTER_ENV, "on")
    monkeypatch.setenv("RSE_RCHAIN_MOCK_LENGTH", json.dumps({"1": {"t03": 0.6, "CA_t03": 0.6}}))
    cp, gp = make_gen(tmp_path, monkeypatch)
    make_experience(cp, gp)
    monkeypatch.setenv(SS.MOCK_SESSIONS_ENV, "synthetic")
    SS.run_phase(cp, gp, session_gpus=[0, 1, 2, 3, 4], probe_gpus=[5, 6, 7], mock=True)
    SD.build(cp, gp, mock=True)
    try:
        rec = FL.run(cp, gp, mock=True, probe_gpus=[5, 6, 7])
    finally:
        SS.stop_service(gp, wait_s=60)
    by = {r["name"]: r for r in rec["ranked"]}
    assert rec["n_editor"] == 8 and rec["n_seed"] == 5 and rec["length_increase_max_tokens"] == 1500
    assert by["CA_t03"]["reject_reason"] == "length_increase" and by["CA_t03"]["dLen"] > 1500
    assert "length_increase" in by["CA_t03"]["why"] and not by["CA_t03"]["eligible"]
    assert all(by[n]["dLen"] == 0.0 for n in by if n not in ("CA_t03", "SD_t02") and by[n]["dLen"] is not None)
    assert by["SD_t02"]["dLen"] < 0 and by["SD_t02"]["probe_kind"] == "script"
    assert all(by[n]["kind"] == "seed" and by[n]["random"] == SD.random_name(n) for n in by if n.startswith("SD_"))
    assert rec["top"][0] == "SD_t02" and "editor" in rec["top_kinds"].values()
    assert rec["n_length_increase"] == 1


# ---------------------------------------------------------------- cards: the tag follows the shown interval
def test_shown_tag():
    from rse.rchain import cards as CD
    assert CD.shown_tag(1e-9, 10.0) == C.INSUFFICIENT            # printed '+0.00': must say 证据不足
    assert CD.shown_tag(0.004, 10.0) == C.INSUFFICIENT
    assert CD.shown_tag(0.006, 10.0) is None                     # printed '+0.01'
    assert CD.shown_tag(-10.0, -0.004) == C.INSUFFICIENT
    assert CD.group_ci([5.0, 5.0 + 1e-12], None, 50)["tag"] is None
    g = CD.group_ci([0.0, 0.0, 10.0], None, 200)
    assert (g["lo"] <= 0.005) == (g["tag"] == C.INSUFFICIENT)


# ---------------------------------------------------------------- merge / freeze repairs, M_g fingerprint check
def test_merge_repairs_chain_record_on_resume(tmp_path, monkeypatch):
    from rse.rchain import gate as GT
    from rse.rchain import merge as MG
    from rse.rchain import record as RC
    from rse.tests.test_rchain_gate import chain_until_freeze, fabricate_candidates, write_filter
    monkeypatch.setenv("RSE_RCHAIN_MOCK_PLAN", '{"1": "accept"}')
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    fabricate_candidates(gp)
    top = ["CA_t01", "CA_t00"]
    write_filter(gp, top, {c: c.replace("CA_", "CAR_") for c in top})
    GT.run(cp, gp, [0, 1, 2], True, n_boot=200)
    a = GT.decide(gp)
    assert a["kind"] == "editor" and a["origin"] == "model-written"
    m = MG.run(cp, gp, [0], True)
    want = RC.generation(cp, 1)
    assert want["accepted"]["kind"] == "editor"
    # a crash after model.json and before the chain.json update: the rerun repairs the record (no second merge)
    RC.update_generation(cp, 1, {"accepted": None, "model_out": None, "model_out_fingerprint": None})
    m2 = MG.run(cp, gp, [0], True)
    assert m2 == m and RC.generation(cp, 1)["accepted"] == want["accepted"]
    assert RC.generation(cp, 1)["model_out_fingerprint"] == m["fingerprint"]


def test_freeze_rebinds_after_a_crash_before_the_lock(tmp_path, monkeypatch):
    from rse import runlock as RL
    from rse.rchain import health as HL
    from rse.tests.test_rchain_gate import chain_until_freeze
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    rec = json.loads(gp.frozen.read_text())
    lk = json.loads(gp.lock.read_text())
    lk.pop("rchain_frozen")
    gp.lock.write_text(json.dumps(lk))                       # frozen.json written, the lock binding lost
    with pytest.raises(SystemExit):
        HL.load_frozen(gp)
    from rse.rchain import driver as D
    again = HL.freeze(gp, D._domain(cp, gp, True), True)
    for k in ("H", "V", "probe"):
        assert again[k]["sha256"] == rec[k]["sha256"]
    assert RL.load(gp.root)["rchain_frozen"]["H_sha256"] == rec["H"]["sha256"]


def test_next_generation_refuses_a_changed_checkpoint(tmp_path, monkeypatch):
    from rse.rchain import driver as D
    from rse.tests.test_rchain_driver import chain
    cp, st = chain(tmp_path, monkeypatch, {1: "accept"})
    D.run_generation(cp, 1, gpus=[0], mock=True)
    mr = json.loads(cp.gen(1).model_record.read_text())
    mr["fingerprint"] = "mock:something-else"
    cp.gen(1).model_record.write_text(json.dumps(mr))
    with pytest.raises(SystemExit) as e:
        D.run_generation(cp, 2, gpus=[0], mock=True, until="lock")
    assert e.value.code == 1 and "fingerprint" in e.value.msg
