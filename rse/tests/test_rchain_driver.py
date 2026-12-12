"""rchain generation driver (Part A) with the Part B / C steps stubbed: state machine, resume after a mock die,
refusal of an edited record, stop rule (max_gens, two_empty, folds_exhausted), exit 8 / exit 4, the CLI exit codes."""
from __future__ import annotations

import json
import os

import pytest

from rse import config as C  # noqa: F401
from rse.rchain import driver as D


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("RSE_RCHAIN_") or k in ("RSE_I2_MOCK_SKILL",):
            monkeypatch.delenv(k, raising=False)


class Stubs:
    """The scoring / B / C steps replaced by small file writers; lock and done stay real. plan: {g: accept|empty}."""

    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def make(self, step):
        def fn(cp, gp, mock, gpus):
            self.calls.append((gp.g, step))
            gp.root.mkdir(parents=True, exist_ok=True)
            if step == "accept":
                acc = self.plan.get(gp.g) == "accept"
                p = gp.accept
                p.write_text(json.dumps({"generation": gp.g, "accepted": acc, "name": "CA_t00" if acc else None}))
            elif step == "merge":
                lk = json.loads(gp.lock.read_text())["core"]
                acc = json.loads(gp.accept.read_text())["accepted"]
                path = str(gp.root / "model" / "m") if acc else lk["model_path"]
                p = gp.model_record
                from rse.rchain import lock as LK
                from rse.rchain import record as RC
                fp = LK.fingerprint(path, True)
                p.write_text(json.dumps({"path": path, "source": "merged" if acc else "carried", "fingerprint": fp}))
                RC.update_generation(cp, gp.g, {"model_out": path, "model_out_fingerprint": fp})
            elif step == "notes":
                gp.cards.mkdir(parents=True, exist_ok=True)
                p = gp.notes
                p.write_text(f"notes g{gp.g}\n")
            else:
                p = gp.root / f"{step}.out"
                p.write_text(f"{step} {gp.g}\n")
            return [p], {"stub": step}
        return fn

    def install(self, monkeypatch):
        fns = dict(D.STEP_FN)
        for s in D.STEPS:
            if s not in ("lock", "done"):
                fns[s] = self.make(s)
        monkeypatch.setattr(D, "STEP_FN", fns)


def chain(tmp_path, monkeypatch, plan, **kw):
    from rse.tests.test_rchain_core import make_chain
    cp = make_chain(tmp_path, monkeypatch, **kw)
    st = Stubs(plan)
    st.install(monkeypatch)
    return cp, st


def test_full_generation_and_record(tmp_path, monkeypatch):
    from rse.rchain import record as RC
    cp, st = chain(tmp_path, monkeypatch, {1: "accept"})
    r = D.run_generation(cp, 1, gpus=[0, 1, 2], mock=True)
    assert r["complete"] and r["ran"] == list(D.STEPS) and r["status"] == "accepted"
    s = json.loads(cp.gen(1).state.read_text())["steps"]
    assert list(s) == list(D.STEPS) and all(v["record_sha256"] for v in s.values())
    assert RC.load(cp)["generations"]["1"]["status"] == "accepted"
    assert D.next_generation(cp) == 2
    # a complete generation is not rerun
    n = len(st.calls)
    r2 = D.run_generation(cp, 1, gpus=[0], mock=True)
    assert r2["ran"] == [] and len(st.calls) == n
    # generation 2 serves generation 1's merged model
    D.run_generation(cp, 2, gpus=[0], mock=True, until="lock")
    assert json.loads(cp.gen(2).lock.read_text())["core"]["model_path"] == str(cp.gen(1).root / "model" / "m")
    assert json.loads(cp.gen(2).lock.read_text())["core"]["parent_generation"] == 1


def test_resume_after_mock_die(tmp_path, monkeypatch):
    cp, st = chain(tmp_path, monkeypatch, {1: "empty"})
    monkeypatch.setenv("RSE_RCHAIN_MOCK_DIE_AFTER", "sessions")
    with pytest.raises(SystemExit) as e:
        D.run_generation(cp, 1, gpus=[0], mock=True)
    assert e.value.code == 1
    done = json.loads(cp.gen(1).state.read_text())["steps"]
    assert list(done)[-1] == "sessions"
    before = list(st.calls)
    monkeypatch.delenv("RSE_RCHAIN_MOCK_DIE_AFTER")
    r = D.run_generation(cp, 1, gpus=[0], mock=True)
    assert r["complete"] and r["ran"][0] == "seeds"
    assert not [c for c in st.calls[len(before):] if c[1] in ("guard", "health", "freeze", "experience", "sessions")]


def test_until_and_edited_record_refused(tmp_path, monkeypatch):
    cp, st = chain(tmp_path, monkeypatch, {1: "accept"})
    r = D.run_generation(cp, 1, gpus=[0], mock=True, until="health")
    assert r["ran"] == ["lock", "guard", "health"] and not r["complete"]
    (cp.gen(1).root / "health.out").write_text("edited\n")
    with pytest.raises(SystemExit) as e:
        D.run_generation(cp, 1, gpus=[0], mock=True)
    assert e.value.code == 1 and "changed" in e.value.msg
    (cp.gen(1).root / "health.out").write_text("health 1\n")
    rp = cp.gen(1).root / "steps" / "guard.json"
    rp.write_text(rp.read_text().replace('"guard"', '"guardX"', 1))
    with pytest.raises(SystemExit) as e:
        D.run_generation(cp, 1, gpus=[0], mock=True)
    assert e.value.code == 1


def test_stop_max_gens_and_exit_8(tmp_path, monkeypatch):
    cp, st = chain(tmp_path, monkeypatch, {1: "accept", 2: "empty"}, max_gens=2)
    r = D.loop(cp, [0], True)
    assert r["stop"]["reason"] == "max_gens" and r["stop"]["n_done"] == 2 and len(r["runs"]) == 2
    from rse.rchain import record as RC
    assert RC.load(cp)["stop"]["reason"] == "max_gens"
    assert D.next_generation(cp) is None
    with pytest.raises(SystemExit) as e:
        D.run_generation(cp, 3, gpus=[0], mock=True)
    assert e.value.code == 8


def test_stop_two_empty(tmp_path, monkeypatch):
    cp, st = chain(tmp_path, monkeypatch, {1: "accept", 2: "empty", 3: "empty", 4: "accept"})
    r = D.loop(cp, [0], True)
    assert r["stop"] == {"stopped": True, "reason": "two_empty", "n_done": 3, "consecutive_empty": 2}
    # empty generations carry the model over
    assert json.loads(cp.gen(3).lock.read_text())["core"]["model_path"] == str(cp.gen(1).root / "model" / "m")


def test_stop_folds_exhausted(tmp_path, monkeypatch):
    cp, st = chain(tmp_path, monkeypatch, {1: "accept", 2: "accept"}, n_folds=2)
    r = D.loop(cp, [0], True)
    assert r["stop"]["reason"] == "folds_exhausted" and r["stop"]["n_done"] == 2


def test_out_of_order_generation_exit_4(tmp_path, monkeypatch):
    cp, st = chain(tmp_path, monkeypatch, {1: "accept"})
    with pytest.raises(SystemExit) as e:
        D.run_generation(cp, 2, gpus=[0], mock=True)
    assert e.value.code == 4


def test_cli_exit_codes(tmp_path, monkeypatch):
    from rse.rchain import cli as CL
    cp, st = chain(tmp_path, monkeypatch, {1: "empty", 2: "empty"})
    args = ["--domain", "math", "--chain-dir", str(cp.root), "--mock"]
    assert CL.main(["gen", *args, "--gpus", "0"]) == 0
    assert CL.main(["gen", *args, "--gpus", "0", "--g", "3"]) == 4
    assert CL.main(["loop", *args, "--gpus", "0"]) == 0
    assert CL.main(["gen", *args, "--gpus", "0"]) == 8
    assert CL.main(["gen-state", *args]) == 0
    assert CL.main(["status", *args]) == 0
    assert CL.main(["pack", *args, "--g", "1", "--out", str(tmp_path / "p.tar.gz")]) == 0
    assert (tmp_path / "p.tar.gz").stat().st_size > 0


def test_real_gpu_step_fails_fast_without_gpus(tmp_path, monkeypatch):
    monkeypatch.setattr(D.shutil, "which", lambda x: None)
    with pytest.raises(SystemExit) as e:
        D.require_gpus(False, "the health stage")
    assert e.value.code == 9
    D.require_gpus(True, "the health stage")
