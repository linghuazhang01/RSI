"""rse.rchain.sessions and rse.rchain.experience (Part B): the launch argument list, the GPU split refusal, the probe
service start / exit 5, the synthetic mock backend whose output rse.collect accepts, the experience text sections and
history dirs. CPU only (mock chain dirs in the pytest basetemp)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rse import config as C  # noqa: F401
from rse.rchain import config as RC


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("RSE_RCHAIN_") or k in ("RSE_I2_MOCK_SKILL", "RSE_MOCK_GUARD_REJECT", "RSI_DATA_VIEW"):
            monkeypatch.delenv(k, raising=False)


def diag_rows(screen: list) -> list:
    out = []
    for k, i in enumerate(sorted(screen)):
        c = 4 if k % 3 else (k // 3) % 4                        # every third item mixed
        t = (4 - c) // 2
        out.append({"id": i, "C": c, "W": 4 - c - t, "T": t, "mean_tokens": 9000.0 + k, "median_tokens": 9000,
                    "mean_think_tokens": 7000.0 + k})
    return out


def make_gen(tmp_path, monkeypatch, domain="math", history=None, view=True, g=1):
    """A mock chain with generation g locked, guard-calibrated (mock), diagnosis.json + sealed frozen.json written
    (synthetic diagnosis rows; the probe subset by Part A's rule) and the session view built."""
    from rse import degen as DEG
    from rse import runlock as RL
    from rse.b32 import common as CM
    from rse.rchain import health as HL
    from rse.rchain import lock as LK
    from rse.rchain import roles as RR
    from rse.tests.test_rchain_core import make_chain
    if history:
        monkeypatch.setenv(RC.HISTORY_ENV, history)
    cp = make_chain(tmp_path, monkeypatch, domain)
    core = RL.load(cp.root)["core"]
    LK.write_roles(cp, domain, True)
    if view:
        from rse.rchain import views as VW
        VW.build(cp.root, domain, RR.screen(domain), True)
    for k in range(1, g + 1):
        LK.create_gen(cp, k, core["model_path"], True)
    gp = cp.gen(g)
    DEG.run_calibration(gp.guard, None, [], True, run_dir=gp.root)
    screen = json.loads(cp.screen_ids.read_text())
    rows = diag_rows(screen)
    n = len(rows)
    diag = {"generation": g, "model_fingerprint": "mock", "cap": RC.CAP, "samples_per_item": 4, "blocks": [0, 1],
            "grading": "strict" if domain == "math" else "lcb",
            "summary": {"n_items": n, "C": round(100 * sum(r["C"] for r in rows) / (4 * n), 2),
                        "W": round(100 * sum(r["W"] for r in rows) / (4 * n), 2),
                        "T": round(100 * sum(r["T"] for r in rows) / (4 * n), 2),
                        "n_all_C": sum(r["C"] == 4 for r in rows), "n_not_all_C": sum(r["C"] < 4 for r in rows)},
            "rows": rows}
    CM.dump(gp.diagnosis, diag)
    for k in range(1, g):                         # earlier generations' diagnoses (the delta of generation >= 2)
        CM.dump(cp.gen(k).diagnosis, dict(diag, generation=k))
    dl = HL.build_delta(gp)
    pr = HL.probe_ids(rows, g)
    fr = CM.sealed({"generation": g, "diagnosis_sha256": CM.sha_file(gp.diagnosis), "probe": pr,
                    "diagnosis_delta_sha256": CM.sha_file(gp.diagnosis_delta) if dl else None,
                    "H": {"ids": [], "sha256": CM.sha_ids([]), "n": 0}, "V": {"ids": [], "sha256": CM.sha_ids([]),
                                                                            "n": 0}})
    CM.dump(gp.frozen, fr)
    return cp, gp


def make_experience(cp, gp):
    from rse.rchain import experience as EX
    return EX.build(cp, gp, mock=True)


# ---------------------------------------------------------------- arguments / split
def test_launch_cmd_and_overrides(tmp_path, monkeypatch):
    from rse.rchain import sessions as SS
    cp, gp = make_gen(tmp_path, monkeypatch)
    make_experience(cp, gp)
    bind = SS.binding(cp, gp, True)
    assert set(bind) == {"run_lock", "chain_core_sha", "gen_core_sha", "experience_sha256", "guard_calibration"}
    cmd = SS.launch_cmd(cp, gp, session_gpus=[0, 1, 2, 3, 4], mock=True, arm="attr", n_screen=279, bind=bind)
    assert cmd[0].endswith("run_rsi.sh") and cmd[cmd.index("--paper") + 1] == "B"
    assert cmd[cmd.index("--domain") + 1] == "math" and cmd[cmd.index("--gens") + 1] == "1"
    assert cmd[cmd.index("--gpus") + 1] == "0,1,2,3,4" and cmd[cmd.index("--run-id") + 1] == "rchain_g01"
    assert cmd[cmd.index("--runs-dir") + 1] == str(gp.sessions)
    cfgs = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--config"]
    assert cfgs == [SS.PILOT_CFG, SS.SESSIONS_CFG]
    sets = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--set"]
    assert "decoding.screen.max_tokens=32768" in sets and "decoding.gate.max_tokens=32768" in sets
    # the profile's session sets (16k decoding for the 9B) come first; ours after them win
    prof = SS.profile_sets()
    if prof:
        assert sets.index(prof[-1]) < sets.index("decoding.screen.max_tokens=32768")
    assert "simple.screen_n=279" in sets and "search.threads=8" in sets and "search.max_candidates=8" in sets
    assert f"editor.explore.timeout_s={RC.PROBE_TIMEOUT_S + 300}" in sets
    assert f"editor.proposal_wall_s={2400 + 3 * (RC.PROBE_TIMEOUT_S + 300)}" in sets
    assert f"fw01.screen_ids_file={cp.screen_ids}" in sets
    assert "rse.stage=rchain" in sets and "rse.generation=1" in sets and 'rse.arms=["attr"]' in sets
    assert f"rse.probe_dir={gp.probe}" in sets and "rse.mock=true" in sets
    assert f"rse.binding.experience_sha256={bind['experience_sha256']}" in sets
    assert sets[-1] == "hardware=b300" and cmd[-1] == "--mock"
    n_ma = sum(1 for s in prof if s.startswith("server.main_args"))      # mock: no H800 server arguments added
    assert sum(1 for s in sets if s.startswith("server.main_args")) == n_ma
    real = SS.overrides(cp, gp, mock=False, arm="attr", n_screen=279, bind=bind)
    ma = next(s for s in real if s.startswith("server.main_args="))
    assert json.loads(ma.split("=", 1)[1])[:2] == ["--rsi-gpu-memory-gib", "38"]
    assert "gpu_layout.tools_on_replicas=true" in real and "gpu_layout.replica_vllm_gib=38" in real
    assert "rse.switches.probe=on" in real and "rse.switches.experience=notes" in real
    monkeypatch.setenv(RC.SESSION_VLLM_GIB_ENV, "40")
    assert "gpu_layout.replica_vllm_gib=40" in SS.overrides(cp, gp, mock=False, arm="attr", n_screen=1, bind=bind)
    env = SS.launch_env(cp)
    assert env["RSI_DATA_VIEW"] == str(cp.view)
    assert SS.session_model(gp, True) == C.MODEL


def test_gpu_split_refusal(tmp_path, monkeypatch):
    from rse.rchain import sessions as SS
    with pytest.raises(SystemExit) as e:
        SS.check_split([0, 1, 2], [2, 3])
    assert e.value.code == 1
    with pytest.raises(SystemExit):
        SS.check_split([0, 1], [])
    SS.check_split([0, 1, 2, 3, 4], [5, 6, 7])
    cp, gp = make_gen(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as e:
        SS.run_phase(cp, gp, session_gpus=[0, 1], probe_gpus=[1], mock=True)
    assert e.value.code == 1


def test_synthetic_refused_outside_mock(tmp_path, monkeypatch):
    from rse.rchain import sessions as SS
    monkeypatch.setenv(SS.MOCK_SESSIONS_ENV, "synthetic")
    monkeypatch.setattr(SS, "_gpus_visible", lambda: True)
    cp, gp = make_gen(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as e:
        SS.run_phase(cp, gp, session_gpus=[0], probe_gpus=[1], mock=False)
    assert e.value.code == 3


def test_real_phase_without_gpus_exits_9(tmp_path, monkeypatch):
    from rse.rchain import sessions as SS
    monkeypatch.setattr(SS, "_gpus_visible", lambda: False)
    cp, gp = make_gen(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as e:
        SS.run_phase(cp, gp, session_gpus=[0], probe_gpus=[1], mock=False)
    assert e.value.code == 9


def test_probe_service_death_exit_5(tmp_path, monkeypatch):
    from rse.rchain import sessions as SS
    cp, gp = make_gen(tmp_path, monkeypatch)
    gp.frozen.write_text("{}")                     # the service refuses an edited frozen record and dies
    with pytest.raises(SystemExit) as e:
        SS.ensure_service(cp, gp, [5, 6, 7], True, timeout_s=60)
    assert e.value.code == 5
    assert "edited" in (gp.probe / "service.log").read_text() or (gp.probe / "failed.json").exists()


# ---------------------------------------------------------------- synthetic backend -> rse.collect
def test_synthetic_phase_collect(tmp_path, monkeypatch):
    from rse.rchain import probe as PR
    from rse.rchain import sessions as SS
    cp, gp = make_gen(tmp_path, monkeypatch)
    make_experience(cp, gp)
    monkeypatch.setenv(SS.MOCK_SESSIONS_ENV, "synthetic")
    try:
        r = SS.run_phase(cp, gp, session_gpus=[0, 1, 2, 3, 4], probe_gpus=[5, 6, 7], mock=True)
        cj = json.loads(gp.candidates.read_text())
        eds = [x for x in cj["rows"] if x["kind"] == "editor"]
        rnd = [x for x in cj["rows"] if x["kind"] == "random"]
        assert len(eds) == 8 and len(rnd) == 8 and r["n_rows"] == 16
        assert {x["name"] for x in eds} == {f"CA_t{k:02d}" for k in range(8)}
        assert {x["name"] for x in rnd} == {f"CAR_t{k:02d}" for k in range(8)}
        assert all(x["arm"] == "attr" and x["generation"] == 1 for x in eds)
        assert all(x["arm"] == "random-attr" for x in rnd)
        assert all(x["status"] == "ok" and x["note_valid"] for x in eds)
        assert cj["rchain"]["generation"] == 1
        al = json.loads((gp.session_run / "gen_00" / "rse_allocation.json").read_text())
        assert al["iteration"] == "rchain" and al["generation"] == 1 and al["pairs"]["CA_t03"] == "CAR_t03"
        # probes: th % 4 per thread through the service
        n = sum(1 for p in PR.Layout(gp.probe).results.glob("t*.json") if not p.name.endswith(".items.json"))
        assert n == sum(k % 4 for k in range(8))
        ph = json.loads((gp.sessions / "phase.json").read_text())
        assert ph["attempts"][-1]["backend"] == "synthetic" and ph["attempts"][-1]["session_gpus"] == [0, 1, 2, 3, 4]
        tsv = cp.gpu_hours.read_text().splitlines()
        assert tsv[-1].split("\t")[0] == "g01_sessions" and tsv[-1].split("\t")[2] == "8"
        assert SS.service_alive(gp)                 # kept running for the filter
        # resume: a second phase does not redo the synthetic launch or the collect
        before = gp.candidates.read_bytes()
        SS.run_phase(cp, gp, session_gpus=[0, 1, 2, 3, 4], probe_gpus=[5, 6, 7], mock=True)
        assert gp.candidates.read_bytes() == before
    finally:
        SS.stop_service(gp, wait_s=60)
    assert not SS.service_alive(gp)


# ---------------------------------------------------------------- experience
def test_experience_sections_g1(tmp_path, monkeypatch):
    from rse.rchain import experience as EX
    monkeypatch.setenv("RSE_RCHAIN_PRIOR", "on")
    monkeypatch.setenv("RSE_RCHAIN_LENGTH_FILTER", "on")
    cp, gp = make_gen(tmp_path, monkeypatch)
    r = make_experience(cp, gp)
    t = Path(r["text_file"]).read_text()
    for s in ("## Objective", "32,768", "truncat", "rank correlation -0.84 to -1.00", "## A suggested recipe",
              "512", "8,192", "project_out", "api.acts", "source='own'", "## The probe tool", "48", "3-4 points",
              "## Diagnosis", "(all-C)", EX.PRIOR_N0, "dLen", "+1,500 tokens"):
        assert s in t, s
    # N_0: the script-written prior evidence of generation 1, labelled as such, never as model-written notes
    assert "prior evidence from iter-1 (script-written" in t and "attribution notes written by the model" not in t
    for fact in ("factor 0.55", "layers 10-19", "dC +6.8", "dT -7.8", "-1,710 tokens", "-0.4 points", "27-31",
                 "-10 to -24", "+3,700", "+/-1 point", "2 samples per problem", "SINGLE candidate"):
        assert fact in t, fact
    assert (gp.experience / EX.PRIOR_FILE).read_text() == EX.PRIOR_N0
    fr = json.loads(gp.frozen.read_text())
    assert not any(f"{i} | probe" in t for i in fr["probe"]["ids"])
    inp = json.loads((gp.experience / "inputs.json").read_text())
    assert inp["inputs_sha256"] == EX.inputs_digest(Path(r["text_file"]), Path(r["history_dir"]))
    assert inp["arm"] == "attr" and Path(r["history_dir"]).is_dir()
    assert inp["prior_evidence"]["label"] == EX.PRIOR_LABEL == "prior evidence from iter-1 (script-written)"
    assert EX.prior_evidence_text(2) is None
    assert len(t) // 4 < 8000                                     # <= ~8k tokens
    # an edited diagnosis is refused
    gp.diagnosis.write_text(gp.diagnosis.read_text().replace('"C": 4', '"C": 3', 1))
    with pytest.raises(SystemExit, match="changed after the freeze"):
        make_experience(cp, gp)


def test_experience_attr_g2_and_raw(tmp_path, monkeypatch):
    from rse.b32 import common as CM
    from rse.rchain import experience as EX
    cp, gp = make_gen(tmp_path, monkeypatch, g=2)
    g1 = cp.gen(1)
    g1.cards.mkdir(parents=True, exist_ok=True)
    g1.notes.write_text("- 结论: CA_t03 helped; CAR_t03 did not. See also CA_t01@g1.\n")
    (g1.cards / "cards.json").write_text(json.dumps([
        {"card": "CA_t03", "kind": "editor", "usable": True, "numbers": {"probe_dC": {"mean": 2.0, "lo": -1, "hi": 5}}},
        {"card": "CAR_t03", "kind": "random", "paired_with": "CA_t03", "usable": True,
         "numbers": {"probe_dC": {"mean": 0.0, "lo": -3, "hi": 3}}}]))
    (g1.cards / "ledger.md").write_text("| E1 | ... |\n")
    r = make_experience(cp, gp)
    assert "## Diagnosis delta" in Path(r["text_file"]).read_text()
    t = Path(r["text_file"]).read_text()
    assert "g01_CA_t03 helped; g01_CAR_t03 did not" in t and "g01_CA_t01" in t
    hd = Path(r["history_dir"])
    cids = [json.loads(x)["cid"] for x in (hd / "candidates.jsonl").read_text().splitlines()]
    assert cids == ["g01_CA_t03", "g01_CAR_t03", "g00_ledger"]
    fb = json.loads((hd / "feedback" / "g01_CAR_t03.json").read_text())
    assert fb["attribution_card"]["paired_with"] == "g01_CA_t03"
    # g2 without the notes of g1 is refused
    g1.notes.unlink()
    with pytest.raises(SystemExit, match="notes"):
        make_experience(cp, gp)
    # raw history (the ablation switch) from collect / filter / gate records of g1
    cand = {"rows": [{"name": "CA_t03", "kind": "editor", "thread": 3, "status": "ok", "program_stripped": "def main(api):\n    pass\n",
                      "edit": {"n_modules": 1, "max_rank": 4}},
                     {"name": "CA_t05", "kind": "editor", "thread": 5, "status": "failed", "program_stripped": ""}],
            "rchain": {"generation": 1}}
    g1.collect.mkdir(parents=True, exist_ok=True)
    g1.candidates.write_text(json.dumps(cand))
    CM.dump(g1.filter, {"ranked": [{"name": "CA_t03", "dC": 4.0, "dT": -1.0, "dW": 0.0, "eligible": True}]})
    g1.gate.mkdir(parents=True, exist_ok=True)
    g1.gate_record.write_text(json.dumps({"candidates": {"CA_t03": {"readout_H": {"dC": {"point": 1.5, "lo": 0.2,
                                                                                            "hi": 2.9}}}}}))
    g1.accept.write_text(json.dumps({"accepted": True, "name": "CA_t03"}))
    recs, progs, fbs, best = EX.raw_history(cp, 2)
    assert [x["cid"] for x in recs] == ["g01_CA_t03", "g01_CA_t05"]
    assert best[0][1] == "g01_CA_t03" and fbs["g01_CA_t03"]["accepted"] and fbs["g01_CA_t03"]["probe"]["dC"] == 4.0
    assert recs[0]["score"] == 0.015
    txt = EX.experience_section(cp, 2, "raw-native", tmp_path / "rawdir")
    assert "g01_CA_t03: gate dC_H +1.50 points" in txt and (tmp_path / "rawdir" / "programs" / "g01_CA_t03.py").exists()


def test_experience_raw_mode_g1(tmp_path, monkeypatch):
    monkeypatch.setenv("RSE_RCHAIN_PRIOR", "on")
    cp, gp = make_gen(tmp_path, monkeypatch, history="raw")
    r = make_experience(cp, gp)
    assert r["arm"] == "raw-native" and Path(r["text_file"]).name == "raw-native.txt"
    t = Path(r["text_file"]).read_text()
    assert "prior evidence from iter-1 (script-written" in t and "AT_t10" in t


def test_experience_scan_refuses_heldout_ids(tmp_path, monkeypatch):
    from rse.rchain import roles as RR
    cp, gp = make_gen(tmp_path, monkeypatch, g=2)
    g1 = cp.gen(1)
    g1.cards.mkdir(parents=True, exist_ok=True)
    fid = RR.fold("math", 1)["ids"][0]
    g1.notes.write_text(f"- leaked {fid}\n")
    (g1.cards / "cards.json").write_text("[]")
    with pytest.raises(PermissionError):
        make_experience(cp, gp)


# ---------------------------------------------------------------- diagnosis delta (2026-12-12)
def test_diagnosis_delta_rows_and_text():
    from rse.rchain import experience as EX
    from rse.rchain import health as HL
    before = [{"id": "a", "C": 1, "W": 1, "T": 2, "outcomes": "CWTT", "mean_tokens": 9000.0},
              {"id": "b", "C": 4, "W": 0, "T": 0, "outcomes": "CCCC", "mean_tokens": 3000.0}]
    after = [{"id": "a", "C": 3, "W": 0, "T": 1, "outcomes": "CCCT", "mean_tokens": 7000.0},
             {"id": "b", "C": 3, "W": 1, "T": 0, "outcomes": "CCCW", "mean_tokens": 3100.0}]
    d = HL.delta_rows(before, after)
    t = d["totals"]
    assert t["T->C"] == 1 and t["W->C"] == 1 and t["C->W"] == 1 and t["C->T"] == 0 and t["items_changed"] == 2
    assert t["C_before"] == 5 and t["C_after"] == 6 and t["d_mean_tokens"] == -950.0
    old = [{k: v for k, v in r.items() if k != "outcomes"} for r in before]
    assert HL.delta_rows(old, after)["totals"]["flips_known"] is False
    with pytest.raises(SystemExit):
        HL.delta_rows(before[:1], after)
    txt = EX.delta_text({"samples_per_item": 4, "vs_previous": dict(d, generation_before=1),
                         "vs_M0": dict(d, generation_before=1)})
    assert "## Diagnosis delta" in txt and "T->C 1" in txt and "a | 1 1 2 | 3 0 1 | 1 0 1 0 | -2000.0" in txt


def test_experience_g2_holds_the_delta_in_every_arm(tmp_path, monkeypatch):
    for exp in ("raw",):                      # the notes arm: test_experience_attr_g2_and_raw (same parts list)
        monkeypatch.setenv("RSE_RCHAIN_EXPERIENCE", exp)
        cp, gp = make_gen(tmp_path / exp, monkeypatch, g=2)
        r = make_experience(cp, gp)
        assert "## Diagnosis delta" in Path(r["text_file"]).read_text()
        inp = json.loads((Path(gp.experience) / "inputs.json").read_text())
        assert inp["diagnosis_delta"]["vs_M0"]["items"] > 0 and "diagnosis_delta" in inp["sources"]
