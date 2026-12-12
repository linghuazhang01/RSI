"""Item 12 (throughput on 8 x H800): server reuse decision, request order, cached stage verification, the session
barrier, the measured fork concurrency, the estimate of the actual generation, the smoke's replay check. CPU only."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from rse.rchain import config as K


def test_reuse_decision():
    from rse.i2 import score as SC2
    key = SC2.pool_key("fp0", [{"index": 0, "uuid": "u0"}], 26, 64, ["--x"])
    assert SC2.reuse_decision(None, {}, key, {"a": "d1"}) == (False, "no pooled servers")
    assert SC2.reuse_decision(key, {"a": "d1"}, dict(key), {"a": "d1", "b": "d2"})[0]
    for k, v in (("model_fingerprint", "fp1"), ("max_lora_rank", 128), ("max_loras", 9), ("server_args", []),
                 ("gpu_identity", [{"index": 1, "uuid": "u1"}]), ("tokenizer", "t2")):
        ok, why = SC2.reuse_decision(key, {}, dict(key, **{k: v}), {})
        assert not ok and k in why
    ok, why = SC2.reuse_decision(key, {"a": "d1"}, dict(key), {"a": "dX"})
    assert not ok and "digest" in why


def test_server_pool_switch(monkeypatch):
    from rse.i2 import score as SC2
    monkeypatch.setenv(SC2.REUSE_ENV, "off")
    with SC2.server_pool():
        assert not SC2.pool_active()
    monkeypatch.setenv(SC2.REUSE_ENV, "on")
    with SC2.server_pool():
        with SC2.server_pool():
            assert SC2.pool_active()
        assert SC2.pool_active()
    assert not SC2.pool_active()
    monkeypatch.setenv(SC2.REUSE_ENV, "maybe")
    with pytest.raises(SystemExit):
        SC2.server_pool().__enter__()


def _gate(tmp_path, monkeypatch, order="on"):
    from rse.rchain import gate as GT
    from rse.tests.test_rchain_gate import chain_until_freeze, fabricate_candidates, write_filter
    monkeypatch.setenv("RSE_RCHAIN_MOCK_PLAN", '{"1": "accept"}')
    monkeypatch.setenv("RSE_RCHAIN_LENGTH_ORDER", order)
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    fabricate_candidates(gp)
    write_filter(gp, ["CA_t01"], {"CA_t01": "CAR_t01"})
    GT.run(cp, gp, [0, 1, 2], True, n_boot=100)
    return cp, gp


def test_order_policy_reuse_and_cached_records(tmp_path, monkeypatch):
    from rse.i2 import score as SC2
    from rse.rchain import health as HL
    from rse.rchain import roles as RR
    cp, gp = _gate(tmp_path / "on", monkeypatch)
    spec = json.loads((gp.gate_H / "stage.json").read_text())["spec"]
    assert spec["order_policy"]["policy"] == "longest_expected_first"
    mH = json.loads((gp.gate_H / "score_meta.json").read_text())
    mV = json.loads((gp.gate_V / "score_meta.json").read_text())
    assert mH["order_policy"].startswith("longest") and mH["servers"]["reused"] is False
    assert mV["servers"]["reused"] is True and mV["servers"]["previous_stage"] == str(gp.gate_H)
    # the priority = mean generated tokens of the frozen selection samples, every H id
    dom = RR.RchainDomain("math", "fold:1", model_path=json.loads((gp.root / "run_lock.json").read_text())["core"][
        "model_path"], mock=True)
    H = list(HL.load_frozen(gp)["H"]["ids"])
    pr = HL.fold_priority(gp, dom, H)
    assert set(pr) == set(H) and all(v >= 0 for v in pr.values())
    # order only: the item -> shard map and the records equal those of a run without the order policy
    cp2, gp2 = _gate(tmp_path / "off", monkeypatch, order="off")
    assert "order_policy" not in json.loads((gp2.gate_H / "stage.json").read_text())["spec"]
    assert json.loads((gp.gate_H / "shards.json").read_text())["shard"] == \
        json.loads((gp2.gate_H / "shards.json").read_text())["shard"]
    a, b = SC2.records(gp.gate_H, "zT"), SC2.records(gp2.gate_H, "zT")
    assert {i: [s["n_tok"] for _, s in v] for i, v in a.samples.items()} == \
        {i: [s["n_tok"] for _, s in v] for i, v in b.samples.items()}
    # cached verification: one full hash per snapshot; a touched file forces a re-verification
    n = {"k": 0}
    real = SC2._verify_complete

    def counting(out, p):
        n["k"] += 1
        return real(out, p)
    monkeypatch.setattr(SC2, "_verify_complete", counting)
    SC2._VERIFIED.clear()
    SC2._RECORDS.clear()
    r1 = SC2.records(gp.gate_H, "zT")
    SC2.records(gp.gate_H, "zC")
    r3 = SC2.records(gp.gate_H, "zT")
    assert n["k"] == 1 and r1.samples == r3.samples and r1.samples is not r3.samples
    rp = next((gp.gate_H / "gen").glob("*/records.jsonl"))
    st = rp.stat()
    os.utime(rp, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    SC2.records(gp.gate_H, "zT")
    assert n["k"] == 2
    rp.write_text(rp.read_text() + "\n")                     # a changed records file is refused, never served cached
    with pytest.raises(SystemExit):
        SC2.records(gp.gate_H, "zT")


def test_barrier_waits_for_the_probe_service(tmp_path, monkeypatch):
    from rse.rchain import hooks as HK
    from rse.rchain import sessions as SE
    from rse.tests.test_rchain_sessions import make_gen
    cp, gp = make_gen(tmp_path, monkeypatch)
    cfg = {"rse": {"stage": "rchain", "generation": 1, "chain_dir": str(cp.root), "mock": True,
                   "switches": {"probe": "on"}}}
    probe = Path(gp.probe)
    probe.mkdir(parents=True, exist_ok=True)

    def later():
        time.sleep(0.3)
        (probe / "service.pid").write_text(json.dumps({"pid": os.getpid()}))
        time.sleep(0.3)
        (probe / "ready").write_text("ok")
    th = threading.Thread(target=later)
    th.start()
    rec = HK.before_proposals(cfg)
    th.join()
    assert rec["waited_s"] >= 0.5 and json.loads((Path(gp.sessions) / "barrier.json").read_text())["proposals_start"]
    (probe / "ready").unlink()
    (probe / "service.pid").write_text(json.dumps({"pid": 2 ** 22 + 12345}))      # a dead service
    with pytest.raises(SystemExit):
        SE.wait_ready(gp, True, timeout_s=5)
    cfg["rse"]["switches"]["probe"] = "off"
    assert "waited_s" not in HK.before_proposals(cfg)
    monkeypatch.setenv(SE.WARMUP_ENV, "bad")
    with pytest.raises(SystemExit):
        SE.parallel_warmup()


def test_measured_fork_concurrency(tmp_path, monkeypatch):
    from rse.rchain import fork as FK
    env = {K.FORK_CONCURRENCY_ENV: "measured"}
    with pytest.raises(SystemExit):
        FK.fork_concurrency(40, 26, env=env, chain_root=tmp_path)
    (tmp_path / "smoke.json").write_text(json.dumps({"measured": {"recommended_fork_concurrency": 32,
                                                                   "mock": False}}))
    assert FK.fork_concurrency(40, 26, env=env, chain_root=tmp_path) == (32, f"measured (smoke {tmp_path / 'smoke.json'})")
    assert FK.fork_concurrency(40, 26, env={}, chain_root=tmp_path)[0] == 28          # not read without the switch
    (tmp_path / "smoke.json").write_text(json.dumps({"measured": {"recommended_fork_concurrency": 32, "mock": True}}))
    monkeypatch.delenv("RSE_MOCK", raising=False)
    with pytest.raises(SystemExit):
        FK.fork_concurrency(40, 26, env=env, chain_root=tmp_path)


def test_estimate_reserved_hours_and_arithmetic(monkeypatch):
    from rse.rchain import estimate as ES
    for v in (K.BASELINE_ENV, K.GATE_ALL_ENV, K.GATE_RANDOMS_ENV, K.SEEDS_ENV, K.PROBE_ENV):
        monkeypatch.delenv(v, raising=False)
    ES.MEASURED.clear()
    g1 = ES.gen("math", g=1)
    assert g1["gpu_hours"] == pytest.approx(73.5, abs=0.11) and "18,480 samples" in g1["gate_arithmetic"]
    assert g1["machine_reserved_hours"] >= g1["gpu_hours"]
    assert ES.gen("math", g=3)["gpu_hours"] == pytest.approx(47.7, abs=0.11)
    assert ES.bench("math")["per_extra_model_gpu_hours"] == pytest.approx(2.77, abs=0.01)
    assert ES.final("math")["gpu_hours"] == pytest.approx(30.2, abs=0.11)
    f_on = ES.fork("math")
    monkeypatch.setenv("RSE_RCHAIN_PARALLEL_WARMUP", "off")
    assert ES.fork("math")["wall_hours"] > f_on["wall_hours"]


def test_replay_check():
    from rse.rchain import smoke as SM
    a = {("M", "i1", 4): {"finish": "stop", "correct": 1, "n_tok": 100},
         ("M", "i2", 4): {"finish": "length", "n_tok": 32768}}
    b = {("M", "i1", 4): {"finish": "stop", "correct": 1, "n_tok": 110},
         ("M", "i2", 4): {"finish": "length", "n_tok": 32768}}
    r = SM.replay_check(a, b)
    assert r["comparable"] and r["outcome_agreement"] == 1.0 and r["mean_abs_dtok"] == 5.0
    assert not SM.replay_check(a, {("M", "i1", 4): a[("M", "i1", 4)]})["comparable"]
    b[("M", "i1", 4)] = {"finish": "stop", "correct": 0, "n_tok": 90}
    assert not SM.replay_check(a, b)["comparable"]
