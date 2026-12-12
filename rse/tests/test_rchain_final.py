"""rchain final evaluation (rse/rchain/final.py): stacking (ranks, digests, padded --max-lora-rank, tau_cap), the
reduced concurrency rule, the judge on synthetic Records (pass / reject), the no-accepted-edit path (no GPU work), the
refusal of a chain that has not stopped (exit 4), and a mock chain through the real mock scoring stack (selection,
frozen H / V, H and V stages, judge) with RSE_RCHAIN_MOCK_FINAL pass and fail."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse import config as C  # noqa: E402
from rse import runlock as RL  # noqa: E402
from rse.b32 import common as CM  # noqa: E402
from rse.i2 import outcomes as O  # noqa: E402
from rse.rchain import config as K  # noqa: E402
from rse.rchain import final as F  # noqa: E402
from rse.rchain import paths as PA  # noqa: E402
from rse.rchain import record as RC  # noqa: E402

M0 = f"mock:{C.MODEL}"


# ---------------------------------------------------------------- pure helpers
def test_tau_rank_concurrency():
    assert F.tau_cap(1) == pytest.approx(0.1)
    assert F.tau_cap(5) == pytest.approx(1.1 ** 5 - 1)
    assert [F.padded_max_rank(r) for r in (8, 64, 65, 128, 192, 320)] == [64, 64, 128, 128, 256, 320]
    with pytest.raises(SystemExit, match="> 512"):
        F.padded_max_rank(513)
    assert F.final_concurrency(40, 64, {}) == (40, "chain")
    assert F.final_concurrency(40, 320, {})[0] == 28
    assert F.final_concurrency(36, 128, {})[0] == 24
    assert F.final_concurrency(4, 320, {})[0] == 4
    assert F.final_concurrency(40, 320, {K.FINAL_CONCURRENCY_ENV: "12"}) == (12, "env")


def test_stack_mock_and_real(tmp_path):
    import torch
    from lora_code.mock import MockLoRA
    from lora_code.primitives.lora import LoRA
    a = MockLoRA({"layers.3.mlp.down_proj": {"rank": 64, "rel": 0.05}}, gain=0.02)
    b = MockLoRA({"layers.3.mlp.down_proj": {"rank": 64, "rel": 0.04}, "layers.5.mlp.up_proj": {"rank": 8, "rel": 0.01}})
    s = F.stack([a, b], True, {"x": 1})
    assert s.modules_["layers.3.mlp.down_proj"] == {"rank": 128, "rel": 0.09} and F.max_rank_of(s) == 128
    la, lb = LoRA(), LoRA()
    la.add("layers.3.mlp.down_proj", torch.randn(4, 16), torch.randn(8, 4))
    lb.add("layers.3.mlp.down_proj", torch.randn(2, 16), torch.randn(8, 2))
    lb.add("layers.4.mlp.down_proj", torch.randn(2, 16), torch.randn(8, 2))
    t = F.stack([la, lb], False, {"x": 1})
    assert t.rank("layers.3.mlp.down_proj") == 6 and t.max_rank() == 6
    want = la.delta("layers.3.mlp.down_proj") + lb.delta("layers.3.mlp.down_proj")
    assert torch.allclose(t.delta("layers.3.mlp.down_proj"), want, atol=1e-5)


def _rec(stage, model, by_item, j0=0):
    r = O.Records(stage, model, seed=42, block_n=2)
    for i, oc in by_item.items():
        r.add(i, [{"j": j0 + k, "finish": "length" if o == "T" else "stop", "n_tok": 32768 if o == "T" else 900,
                   "correct": None if o == "T" else int(o == "C")} for k, o in enumerate(oc)], model)
    return r


class _View:
    def __init__(self, rec):
        self.rec = rec

    def records(self, ids):
        out = O.Records(self.rec.stage, self.rec.model, seed=42, block_n=2)
        for i in ids:
            out.samples[i] = list(self.rec.samples[i])
        return out

    def selection(self):
        return {"seed": 42, "blocks": [0, 1], "block_n": 2}


class _Dom:
    def __init__(self, cand, V=True):
        H = [f"h{k}" for k in range(60)]
        Vi = [f"v{k}" for k in range(30)] if V else []
        self.H, self.V = H, Vi
        self.r = {("H", "zT"): _rec("H", "zT", {i: "CTCWCTCT" for i in H}, 4),
                  ("H", "zC"): _rec("H", "zC", {i: "CTCTWTCT" for i in H}, 12),
                  ("H", F.M_FINAL): _rec("H", F.M_FINAL, {i: cand for i in H}, 4),
                  ("H", F.R_FINAL): _rec("H", F.R_FINAL, {i: "CTCTCTCW" for i in H}, 4),
                  ("H", F.R_SEL): _rec("H", F.R_SEL, {i: "CTCTWTCT" for i in H}, 4),
                  ("V", F.R_SEL): _rec("V", F.R_SEL, {i: "CCCCCCCC" for i in Vi}, 4),
                  ("V", "zV"): _rec("V", "zV", {i: "CCCCCCCC" for i in Vi}, 4),
                  ("V", F.M_FINAL): _rec("V", F.M_FINAL, {i: "CCCCCCCC" for i in Vi}, 4),
                  ("V", F.R_FINAL): _rec("V", F.R_FINAL, {i: "CCCCCCCW" for i in Vi}, 4)}
        self.sel = _rec("S", "zero", dict({i: "CTWC" for i in H}, **{i: "CCCC" for i in Vi}), 0)

    def records(self, stage_dir, a):
        return self.r[(Path(stage_dir).name, a)]

    def view(self, run_dir, stage):
        return _View(self.sel)


def test_judge_pass_and_reject_on_synthetic_records(tmp_path, monkeypatch):
    """The primary rule on ALL items (H + V), M_final vs M_0 and vs R_sel; a missing R_sel part or an unusable
    primary model is 'undecidable', never a pass and never judged against R_final instead."""
    from rse.i2 import score as SC2
    U = {F.M_FINAL: True, F.R_FINAL: True, F.R_SEL: True}
    monkeypatch.setattr(SC2, "verify_complete", lambda out: {"usable": dict(U)})
    fp = PA.ChainPaths(tmp_path, "math").final_paths()
    for cand, want in (("CCCCCCCC", "pass"), ("CTCWTTCT", "reject")):
        d = _Dom(cand)
        frozen = {"H": {"ids": d.H}, "V": {"ids": d.V}}
        rec = F.judge_records(d, fp, frozen, 400)
        assert rec["verdict"] == want, rec["criteria"]
    pm = rec["primary"]
    assert pm["n_items"] == 90 and set(pm) >= {"M_final_vs_M_0", "M_final_vs_R_sel", "M_final_vs_R_final"}
    d = _Dom("CCCCCCCC", V=False)
    rec = F.judge_records(d, fp, {"H": {"ids": d.H}, "V": {"ids": []}}, 400)
    assert rec["verdict"] == "pass" and rec["guard_vacuous"]
    # a missing R_sel part: undecidable, R_final is NOT used in its place
    d = _Dom("CCCCCCCC")
    rec = F.judge_records(d, fp, frozen, 400, missing_sel=[2])
    assert rec["verdict"] == "undecidable" and "generation 2" in rec["criteria"]["undecidable"][0]
    monkeypatch.setattr(SC2, "verify_complete", lambda out: {"usable": dict(U, **{F.R_SEL: False})})
    assert F.judge_records(_Dom("CCCCCCCC"), fp, frozen, 400)["verdict"] == "undecidable"
    monkeypatch.setattr(SC2, "verify_complete", lambda out: {"usable": dict(U, **{F.M_FINAL: False})})
    rec = F.judge_records(_Dom("CCCCCCCC"), fp, frozen, 400)
    assert rec["verdict"] == "undecidable" and not rec["usable"]["H"][F.M_FINAL]


def test_primary_all_items_v_loss_offsets_h_gain(tmp_path, monkeypatch):
    """An H gain that the V items give back is NOT a pass on the all-items primary (the old H-only rule passed)."""
    from rse.i2 import score as SC2
    monkeypatch.setattr(SC2, "verify_complete", lambda out: {"usable": {F.M_FINAL: True, F.R_FINAL: True,
                                                                         F.R_SEL: True}})
    fp = PA.ChainPaths(tmp_path, "math").final_paths()
    d = _Dom("CTCWCTCC")                                       # +1 correct of 8 on H vs zT
    d.r[("V", F.M_FINAL)] = _rec("V", F.M_FINAL, {i: "CCCCCCCW" if int(i[1:]) % 2 else "CCCCCCWW" for i in d.V}, 4)
    rec = F.judge_records(d, fp, {"H": {"ids": d.H}, "V": {"ids": d.V}}, 400)
    assert rec["primary"]["M_final_vs_M_0"]["dC"]["point"] < rec["readout_H"]["dC"]["point"]
    assert rec["verdict"] != "pass"


# ---------------------------------------------------------------- a mock chain
def _chain(root: Path, accepted: list, stopped=True) -> PA.ChainPaths:
    """A stopped mock math chain: chain lock, chain.json and R/edits holding the accepted MockLoRA edits."""
    from lora_code.mock import MockLoRA
    cp = PA.ChainPaths(root, "math")
    core = {"iteration": K.ITERATION, "domain": "math", "model": C.MODEL, "model_path": M0,
            "model_fingerprint": f"mock:{M0}", "mock": True, "backend": C.gdn_backend(), "tokenizer_sha256": None,
            "rchain_config": K.config_digest("math"), "cap": K.CAP, "concurrency": {str(K.CAP): 40}}
    lk = RL.create(cp.root, core)
    RC.init(cp, "math", lk["core_sha"])
    for g in range(1, 4):
        if g in accepted:
            lo = MockLoRA({f"layers.{10 + g}.mlp.down_proj": {"rank": 64, "rel": 0.04}}, gain=0.03)
            ro = MockLoRA({f"layers.{10 + g}.mlp.down_proj": {"rank": 64, "rel": 0.04}})
            so = MockLoRA({f"layers.{10 + g}.mlp.down_proj": {"rank": 64, "rel": 0.04}}, gain=0.001)
            ef, rf = cp.edit_file(g, f"CA_t0{g}", "json"), cp.edit_file(g, f"CA_t0{g}", "json", random=True)
            sf = cp.edits / f"g{g:02d}_CA_t0{g}__selrandom.json"
            ef.parent.mkdir(parents=True, exist_ok=True)
            ef.write_text(json.dumps(lo.to_json()))
            rf.write_text(json.dumps(ro.to_json()))
            sf.write_text(json.dumps(so.to_json()))
            acc = {"name": f"CA_t0{g}", "art_digest": lo.digest(), "edit_file": str(ef.relative_to(cp.root)),
                   "random_name": f"CAR_t0{g}", "random_file": str(rf.relative_to(cp.root)),
                   "random_digest": ro.digest(), "max_realised_rel_err": 0.001,
                   "sel_random_name": f"CAR_t0{g}", "sel_random_file": str(sf.relative_to(cp.root)),
                   "sel_random_digest": so.digest()}
            RC.update_generation(cp, g, {"status": "accepted", "accepted": acc})
        else:
            RC.update_generation(cp, g, {"status": "empty", "accepted": None})
    RC.set_stop(cp, {"stopped": stopped, "reason": "max_gens" if stopped else None, "n_done": 3,
                     "consecutive_empty": 0})
    return cp


@pytest.fixture
def mockenv(monkeypatch):
    monkeypatch.setenv("RSE_MOCK", "1")
    for k in ("RSE_RCHAIN_MOCK_FINAL", "RSE_I2_MOCK_SKILL", K.FINAL_CONCURRENCY_ENV, "RSE_RCHAIN_MOCK_PLAN"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_not_stopped_exit_4_and_no_accepted(tmp_path, mockenv):
    cp = _chain(tmp_path / "A", [1], stopped=False)
    with pytest.raises(SystemExit) as e:
        F.run(cp, gpus=[0], mock=True, n_boot=200)
    assert e.value.code == 4
    cp = _chain(tmp_path / "B", [])
    r = F.run(cp, gpus=[0], mock=True, n_boot=200)
    assert r["verdict"] == "no_accepted_edit" and r["gpu_work"] is False
    fp = cp.final_paths()
    assert CM.load_sealed(fp.record, "x")["verdict"] == "no_accepted_edit"
    assert not fp.lock.exists() and "no accepted edit" in fp.report.read_text()


def test_digest_mismatch_refused(tmp_path, mockenv):
    cp = _chain(tmp_path / "A", [1])
    ef = cp.edit_file(1, "CA_t01", "json")
    d = json.loads(ef.read_text())
    d["gain"] = 0.5
    ef.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="digest"):
        F.stacked_adapters(cp, F.accepted_edits(RC.load(cp)), True)


def test_mock_final_pass_and_fail_through_the_scoring_stack(tmp_path, mockenv):
    from rse import degen as DEG
    cp = _chain(tmp_path / "P", [1, 3])
    g1 = cp.gen(1)                                    # generation 1 served M_0: its guard calibration is copied
    RL.create(g1.root, {"iteration": K.GEN_ITERATION, "model_fingerprint": f"mock:{M0}", "mock": True,
                        "backend": C.gdn_backend()})
    DEG.run_calibration(g1.guard, None, [0], True, run_dir=g1.root)
    fail_root = tmp_path / "F"
    shutil.copytree(cp.root, fail_root)
    mockenv.setenv("RSE_RCHAIN_MOCK_FINAL", "pass")
    r = F.run(cp, gpus=[0, 1], mock=True, n_boot=300)
    assert r["verdict"] == "pass", r["judge"]["criteria"]
    assert r["accepted_generations"] == [1, 3] and r["stacked_max_rank"] == 64 and r["max_lora_rank"] == 64
    assert r["tau_cap"] == pytest.approx(0.21) and r["concurrency"] == 40
    fp = cp.final_paths()
    st = json.loads(fp.state.read_text())["steps"]
    assert st["guard"]["source"].startswith("copied") and set(st) >= {"lock", "adapters", "selection", "freeze", "H"}
    lk = RL.load(fp.root)
    assert lk["core"]["iteration"] == K.FINAL_ITERATION and lk["core"]["accepted"] == [1, 3]
    spec = json.loads((fp.H / "stage.json").read_text())["spec"]
    assert {a["name"]: a["blocks"] for a in spec["adapters"]} == F.h_layout((F.M_FINAL, F.R_FINAL, F.R_SEL,
                                                                             F.BASELINE))
    assert r["judge"]["primary"]["n_items"] == 300 and r["judge"]["strict_control"] == F.R_SEL
    assert spec.get("max_loras") == F.MAX_LORAS
    fr = CM.load_sealed(fp.frozen, "x")
    assert fr["H"]["n"] + fr["V"]["n"] == fr["n_E"] == 300
    assert "pass" in fp.report.read_text()
    # resume: a second run reuses every complete stage and gives the same verdict
    r2 = F.run(cp, gpus=[0, 1], mock=True, n_boot=300)
    assert r2["verdict"] == "pass" and r2["headroom"] == r["headroom"]
    # fail: M_final at the reference's quality
    mockenv.setenv("RSE_RCHAIN_MOCK_FINAL", "fail")
    cpf = PA.ChainPaths(fail_root, "math")
    rf = F.run(cpf, gpus=[0, 1], mock=True, n_boot=300)
    assert rf["verdict"] in ("reject", "unresolved")


def test_final_lock_refuses_changed_chain(tmp_path, mockenv):
    cp = _chain(tmp_path / "A", [2])
    mockenv.setenv("RSE_RCHAIN_MOCK_FINAL", "pass")
    fp = cp.final_paths()
    # a final lock of another chain record state is refused
    RL.create(fp.root, {"iteration": K.FINAL_ITERATION, "chain_record_sha256": "other"})
    with pytest.raises(SystemExit, match="another run"):
        F.run(cp, gpus=[0], mock=True, n_boot=200)


def test_register_commands():
    import argparse
    sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
    F.register(sub)
    assert {"final", "final-state"} <= set(sub.choices)


def test_rchain_final_script_mock(tmp_path):
    """scripts/rse/rchain_final.sh on mock chains: not stopped -> exit 4; no accepted edit -> exit 0 without GPU work;
    two accepted edits with RSE_RCHAIN_MOCK_FINAL=pass -> verdict pass; RSE_DRY_RUN=1 stops before the GPU step."""
    import os
    import subprocess
    from rse import degen as DEG

    def env_for(root, **kw):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("RSE_", "FW01_", "RSI_DATA_VIEW"))}
        e.update(RSE_MOCK="1", RSE_RCHAIN_DOMAIN="math", RSE_RCHAIN_OUT=str(root), RSI_PYTHON=sys.executable,
                 RSE_GPUS="0,1", **kw)
        return e

    def run(root, **kw):
        return subprocess.run(["bash", str(REPO / "scripts" / "rse" / "rchain_final.sh")], env=env_for(root, **kw),
                              capture_output=True, text=True, timeout=600)
    _chain(tmp_path / "N", [1], stopped=False)
    assert run(tmp_path / "N").returncode == 4
    _chain(tmp_path / "Z", [])
    r = run(tmp_path / "Z")
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads((tmp_path / "Z" / "final" / "final.json").read_text())["verdict"] == "no_accepted_edit"
    cp = _chain(tmp_path / "P", [1, 2])
    g1 = cp.gen(1)
    RL.create(g1.root, {"iteration": K.GEN_ITERATION, "model_fingerprint": f"mock:{M0}", "mock": True,
                        "backend": C.gdn_backend()})
    DEG.run_calibration(g1.guard, None, [0], True, run_dir=g1.root)
    r = run(tmp_path / "P", RSE_DRY_RUN="1")
    assert r.returncode == 0 and "dry run" in r.stdout and not (tmp_path / "P" / "final" / "final.json").exists()
    r = run(tmp_path / "P", RSE_RCHAIN_MOCK_FINAL="pass")
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads((tmp_path / "P" / "final" / "final.json").read_text())["verdict"] == "pass"
    assert "final\t" in (tmp_path / "P" / "gpu_hours.tsv").read_text()
