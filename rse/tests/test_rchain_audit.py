"""Regression tests of the rchain implementation audit (2026-12-12, round 1 findings) and of the method switches, the
fork, the AIME bench, the diagnosis delta, the M_0 merge and the A/A readout added with it. One test per confirmed
finding (F1-F13); the end-to-end behaviour is covered by rse/tests/test_rchain_mock_e2e.py (fork3)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rse.rchain import config as K


# ---------------------------------------------------------------- F1: the math final role is G_final
def test_f1_final_role_is_g_final_disjoint_from_every_used_role():
    from rse import sets as SE
    from rse.i2 import sets2 as S2
    from rse.rchain import folds as F
    from rse.rchain import roles as RR
    fin = RR.final("math")
    man = F.load()
    assert fin["role"] == "rchain_math:G_final" and fin["n"] == 300
    ids = set(fin["ids"])
    for k, v in man["folds"].items():
        assert not ids & set(v), k
    v1 = SE.load()["roles"]
    for r in ("S", "P", "E_a", "E_b"):
        assert not ids & set(v1[r]), r
    assert not ids & set(S2.load_hconf()["ids"])
    assert not ids & set(RR.screen("math")["ids"])
    assert "E_b" not in json.dumps(RR.RchainDomain("math", "final", mock=True).role_names)


# ---------------------------------------------------------------- F2: code prepare runs the sandbox preflight
def test_f2_code_prepare_calls_the_sandbox_preflight(monkeypatch):
    from rse.rchain import lock as LK
    from rse.rchain import views as VW
    seen = {}
    monkeypatch.setattr(VW, "code_sandbox_preflight", lambda ids, mock: seen.setdefault("ids", list(ids)) or {"ok": 1})
    LK._code_sandbox_check(False, ["taco/a/1", "taco/a/2"])
    assert seen["ids"] == ["taco/a/1", "taco/a/2"]
    assert LK._code_sandbox_check(True, ["x"]) is None


# ---------------------------------------------------------------- F3: seed-like edits, composition
def test_f3_seed_like_and_composition():
    from rse.rchain import final as F
    from rse.rchain import seeds as SD
    row = {"kind": "editor", "status": "ok", "edit": {"modules": ["layers.12.mlp.down_proj"]},
           "program_tools": ["scale_singular"]}
    assert SD.seed_like(row, 1) and not SD.seed_like(row, 2)
    assert not SD.seed_like(dict(row, program_tools=["project_out"]), 1)
    assert not SD.seed_like(dict(row, edit={"modules": ["layers.12.self_attn.o_proj"]}), 1)
    c = F.composition([{"g": 1, "kind": "editor", "seed_like": True}, {"g": 2, "kind": "editor"},
                       {"g": 3, "kind": "seed"}])
    assert c == {"model_written": [2], "seed_like": [1], "scripted_seed": [3]}
    assert SD.origin_of(dict(row, name="CA_t00", generation=1)).startswith("seed-like")


# ---------------------------------------------------------------- F4: R_sel is stacked from the selected randoms
def test_f4_r_sel_stack_and_fallback(tmp_path):
    from lora_code.mock import MockLoRA
    from rse.rchain import final as F
    from rse.rchain import paths as PA
    cp = PA.ChainPaths(tmp_path / "R", "math")
    cp.edits.mkdir(parents=True)
    edits = []
    for g in (1, 2):
        e = {"g": g, "name": f"CA_t0{g}"}
        for key, gain in (("edit_file", 0.2), ("random_file", 0.0), ("sel_random_file", 0.01)):
            lo = MockLoRA({f"layers.{g}.mlp.down_proj": {"rank": 4, "rel": 0.05}}, gain=gain + 0.001 * g)
            p = cp.edits / f"g{g}_{key}.json"
            p.write_text(json.dumps(lo.to_json()))
            e[key] = str(p.relative_to(cp.root))
            e[key.replace("_file", "_digest").replace("edit_digest", "art_digest")] = lo.digest()
        edits.append(e)
    st = F.stacked_adapters(cp, edits, True)
    assert st[F.R_SEL] is not None and st[F.R_SEL].digest() not in (st[F.R_FINAL].digest(), st[F.M_FINAL].digest())
    old = [{k: v for k, v in e.items() if not k.startswith("sel_random")} for e in edits]
    assert F.stacked_adapters(cp, old, True)[F.R_SEL] is None


# ---------------------------------------------------------------- F5: merge fidelity warning
def test_f5_fidelity_warning():
    from rse.rchain import merge as MG
    assert MG.fidelity_warning({"max_realised_rel_err": 0.01}) is None
    w = MG.fidelity_warning({"max_realised_rel_err": 0.2})
    assert w and "0.2000" in w and "stacked adapters on M_0" in w


# ---------------------------------------------------------------- F6: failed probes are recomputed; infra = resume
def test_f6_failed_probe_not_served_and_infra_failure(tmp_path):
    from lora_code.mock import MockLoRA
    from rse.rchain import filter as FL
    from rse.rchain import probe as PR
    lo = MockLoRA({"layers.1.mlp.down_proj": {"rank": 2, "rel": 0.01}}, gain=0.1)
    f = tmp_path / "a.json"
    f.write_text(json.dumps(lo.to_json()))
    L = PR.Layout(tmp_path / "probe")
    s = PR.submit(L.root, thread=None, lora_obj_or_file=f, kind="script", name="CA_t00", mock=True)
    L.result(s["pid"]).parent.mkdir(parents=True, exist_ok=True)
    L.result(s["pid"]).write_text(json.dumps({"pid": s["pid"], "ok": False, "error": "server died",
                                              "art_digest": lo.digest()}))
    s2 = PR.submit(L.root, thread=None, lora_obj_or_file=f, kind="script", name="CA_t00", mock=True)
    assert s2["cached"] is None and not L.result(s["pid"]).exists()
    assert FL.infra_failure(None) == "timed out" and FL.infra_failure({"ok": False, "error": "server died"})
    assert FL.infra_failure({"ok": True}) is None


# ---------------------------------------------------------------- F7: filter probe GPUs; services stopped on exit
def test_f7_step_filter_gets_probe_gpus_and_services_stop(tmp_path, monkeypatch):
    from rse.rchain import driver as D
    from rse.rchain import filter as FL
    from rse.tests.test_rchain_core import make_chain
    cp = make_chain(tmp_path, monkeypatch)
    got = {}
    monkeypatch.setattr(FL, "run", lambda cp_, gp_, mock, probe_gpus=None: got.setdefault("p", probe_gpus) and {})
    monkeypatch.setattr(D, "mark", lambda *a, **k: None)
    with pytest.raises(SystemExit):              # the fake filter writes no filter.json: the step refuses after it
        D.step_filter(cp, cp.gen(1), True, list(range(8)))
    assert got["p"] == K.gpu_split(list(range(8)))[1]
    stopped = []
    monkeypatch.setattr(D, "stop_probe_services", lambda cp_, gp_: stopped.append(gp_.g) or [])

    def boom(*a, **k):
        raise SystemExit(2)
    monkeypatch.setitem(D.STEP_FN, "lock", boom)
    with pytest.raises(SystemExit):
        D.run_generation(cp, 1, gpus=[0], mock=True)
    assert stopped == [1]


# ---------------------------------------------------------------- F8: ledger group layer ids reach the notes check
def test_f8_ledger_group_layers():
    from rse.notes import Evidence
    ev = Evidence.from_files([], {"by_edit": [{"id": "E1", "cards": ["CA_t01@g1"], "lo": -1.0, "hi": 2.0, "n": 1,
                                               "layer_ids": [10, 11]}]})
    assert ev.derive(["E1"])["layers"] == {10, 11}


# ---------------------------------------------------------------- F10 / memory plan, device, disk
def test_f10_session_plan_device_and_disk(tmp_path):
    from rse.rchain import merge as MG
    ok = K.session_plan(79.6, {})
    assert not ok["problems"] and ok["replica_vllm_gib"] == 38
    bad = K.session_plan(79.6, {K.SESSION_VLLM_GIB_ENV: "60"})
    assert bad["problems"] and "REFUSED" in K.plan_text(bad)
    assert K.session_plan(79.6, {K.TOOLS_ON_ENV: "train"})["replica_vllm_gib"] == 60
    assert MG.device_index([5], {"CUDA_VISIBLE_DEVICES": "4,5,6"}) == 1
    assert MG.device_index([5], {}) == 5 and MG.device_index([7], {"CUDA_VISIBLE_DEVICES": "4,5"}) is None
    with pytest.raises(SystemExit, match="free"):
        MG.check_disk(tmp_path, False, {K.MERGE_MIN_FREE_ENV: "1e9"})
    assert MG.check_disk(tmp_path, True, {K.MERGE_MIN_FREE_ENV: "1e9"})["need_gib"] == 1e9


# ---------------------------------------------------------------- F12: running probes count toward the limit
def test_f12_limit_counts_running_probes(tmp_path):
    from rse.rchain import probe as PR
    svc = PR.Service.__new__(PR.Service)
    svc.L = PR.Layout(tmp_path / "probe")
    svc.L.results.mkdir(parents=True, exist_ok=True)
    run = [{"kind": "editor", "thread": 1, "pid": f"p{k}", "art_digest": f"d{k}"} for k in range(K.PROBE_MAX_PER_SESSION)]
    req = {"kind": "editor", "thread": 1, "pid": "new", "art_digest": "dnew"}
    assert svc.limit_hit(req, run) and not svc.limit_hit(req, run[:-1])
    assert not svc.limit_hit(dict(req, art_digest="d0"), run)


# ---------------------------------------------------------------- switches
def test_switch_defaults_and_validation():
    sw = K.switches({})
    assert sw == {"probe": "on", "experience": "notes", "length_filter": "off", "seeds": "off", "prior": "off",
                  "baseline": "on", "gate_randoms": "off", "gate_all": "auto"}
    assert K.gate_all(sw, 1) and not K.gate_all(sw, 2) and K.gate_all(dict(sw, gate_all="on"), 4)
    assert K.baseline_at_gate(sw, 1) and not K.baseline_at_gate(sw, 2)
    assert not K.baseline_at_gate(dict(sw, baseline="off"), 1)
    assert K.switches({K.HISTORY_ENV: "raw"})["experience"] == "raw"
    with pytest.raises(SystemExit):
        K.switches({K.PROBE_ENV: "maybe"})
    with pytest.raises(SystemExit):
        K.check_switches({"baseline": "on"}, K.ARM_SWITCHES)


def test_probe_off_texts():
    from rse.rchain import experience as EX
    off = dict(K.switches({}), probe="off")
    assert "## The probe tool" not in EX.probe_text(off) and "## The probe tool" in EX.probe_text(K.switches({}))
    assert EX.prior_evidence_text(1, K.switches({})) is None
    assert EX.prior_evidence_text(1, dict(K.switches({}), prior="on")) and EX.prior_evidence_text(2, dict(
        K.switches({}), prior="on")) is None


# ---------------------------------------------------------------- fork
def test_fork_arm_specs_layout_and_concurrency():
    from rse.rchain import fork as FK
    arms = FK.parse_arms("B,P,F")
    assert [(a["arm"], a["switches"]["probe"], a["switches"]["experience"]) for a in arms] == [
        ("B", "off", "raw"), ("P", "on", "raw"), ("F", "on", "notes")]
    x = FK.parse_arms("X:probe=off,experience=notes;Y:probe=on,experience=raw,length_filter=on")
    assert x[1]["switches"]["length_filter"] == "on"
    for bad in ("B", "B,B", "Z", "X:baseline=on;Y:probe=on"):
        with pytest.raises(SystemExit):
            FK.parse_arms(bad)
    c = {"name": "CA_t00", "path": "a", "art_digest": "d", "kind": "editor"}
    r = {"name": "CAR_t00", "path": "b", "art_digest": "e", "kind": "random"}
    scored = {"B": [(c, r, {})], "F": [(c, r, {}), (dict(c, name="CA_t01"), dict(r, name="CAR_t01"), {})]}
    rows, lay = FK.joint_layout(scored, None, True)
    assert lay["H"]["B_CA_t00"] == K.GATE_SLOTS[0] and lay["H"]["F_CA_t00"] == K.GATE_SLOTS[1]
    assert lay["H"]["F_CAR_t01"] == lay["H"]["F_CA_t01"] and len(rows) == 6
    rows0, lay0 = FK.joint_layout(scored, None, False)
    assert len(rows0) == 3 and not any("CAR" in n for n in lay0["H"])
    assert FK.fork_concurrency(40, 8, {}) == (40, "chain")
    assert FK.fork_concurrency(40, 30, {})[0] == 28 and FK.fork_concurrency(40, 30, {K.FORK_CONCURRENCY_ENV: "12"})[0] == 12


# ---------------------------------------------------------------- A/A noise
def test_aa_noise_on_synthetic_records():
    from rse.i2 import outcomes as O
    from rse.rchain import gate as GT

    def recs(model, blocks, p):
        r = O.Records("st", model, seed=1234, block_n=2)
        rng = np.random.default_rng(len(model))
        for k in range(40):
            r.add(f"i{k}", [{"j": 2 * b + n, "finish": "stop", "n_tok": 100, "correct": int(rng.random() < p)}
                            for b in blocks for n in range(2)], "t")
        return r
    H = [f"i{k}" for k in range(40)]
    sel = O.Records("st", "sel", seed=1234, block_n=2)
    for i in H:
        sel.add(i, [{"j": j, "finish": "stop", "n_tok": 100, "correct": 0} for j in range(4)], "t")
    idx = O.item_index(len(H), 300, seed=1)
    aa = GT.aa_noise(recs("zT", [2, 3, 4, 5], 0.5), recs("zC", [6, 7, 8, 9], 0.5), H, sel, idx)
    assert set(aa) >= {"zT_vs_zC", "zC_vs_zT", "zero_vs_zero_would_accept", "note"}
    assert aa["zT_vs_zC"]["dC"]["point"] == pytest.approx(-aa["zC_vs_zT"]["dC"]["point"], abs=1e-6)


# ---------------------------------------------------------------- bench
def test_bench_ids_disjointness_and_readouts(monkeypatch):
    from rse.rchain import bench as BE
    monkeypatch.setenv("RSE_MOCK", "1")
    ids = BE.bench_ids()
    assert [len(ids[b]) for b in BE.BENCHES] == [30, 30]
    d = BE.check_disjoint(True)
    assert d["ids_checked"] == 60
    some = next(iter(BE.chain_role_ids()["screen"]))
    with pytest.raises(SystemExit, match="problem texts"):
        BE.check_disjoint(True, texts={ids["aime24"][0]: "Find  the X!"}, role_texts={"screen": {some: "find the x"}})
    per = {"M_0": {i: (0.5, 1.0, 0.1, 9000.0) for b in ids.values() for i in b},
           "M_final": {i: (0.75, 1.0, 0.0, 8000.0) for b in ids.values() for i in b},
           "R_sel": {i: (0.5, 0.0, 0.0, 9000.0) for b in ids.values() for i in b}}
    ro = BE.readouts(per, ids, 200)
    assert ro["pooled"]["n_problems"] == 60 and ro["aime24"]["models"]["M_final"]["avg@16"] == 75.0
    assert ro["pooled"]["diffs"]["M_final - M_0"]["avg@16"]["point"] == 25.0
    assert ro["pooled"]["diffs"]["M_final - R_sel"]["pass@16"]["point"] == 100.0


def test_bench_role_refused_outside_bench_run_dirs_and_guarded(tmp_path, monkeypatch):
    from rse import runlock as RL
    from rse.rchain import bench as BE
    from rse.rchain import hooks as HK
    from rse.rchain import roles as RR
    monkeypatch.setenv("RSE_MOCK", "1")
    RL.create(tmp_path / "g", {"iteration": K.GEN_ITERATION, "domain": "math", "mock": True})
    with pytest.raises(SystemExit, match="bench"):
        RR.check_run_lock(tmp_path / "g", "math", True, bench=True)
    RL.create(tmp_path / "b", {"iteration": BE.ITERATION, "domain": "math", "mock": True})
    with pytest.raises(SystemExit, match="bench"):
        RR.check_run_lock(tmp_path / "b", "math", True, bench=False)
    RR.check_run_lock(tmp_path / "b", "math", True, bench=True)
    screen = RR.screen("math")["ids"]
    g = HK.RchainGuard(HK.forbidden_roles("math", screen, True), patterns=(HK.AIME_ID,))
    assert g.scan(f"look at {BE.all_ids(True)[0]}") == ["bench_aime"]


# ---------------------------------------------------------------- F11: code run dirs carry the serving plan
def test_f11_bind_lcb_plan(tmp_path):
    from rse import runlock as RL
    from rse.rchain import lock as LK
    from rse.rchain import paths as PA
    cp = PA.ChainPaths(tmp_path / "R", "code")
    RL.create(cp.root, {"iteration": K.ITERATION, "domain": "code", "mock": True})
    RL.add(cp.root, "rchain_serving_plan", {"replicas": 8})
    RL.create(tmp_path / "gen", {"iteration": K.GEN_ITERATION, "domain": "code", "mock": True})
    LK.bind_lcb_plan(cp, tmp_path / "gen")
    assert RL.load(tmp_path / "gen")["lcb_serving_plan"] == {"replicas": 8}
    cm = PA.ChainPaths(tmp_path / "M", "math")
    RL.create(cm.root, {"iteration": K.ITERATION, "domain": "math", "mock": True})
    RL.create(tmp_path / "g2", {"iteration": K.GEN_ITERATION, "domain": "math", "mock": True})
    LK.bind_lcb_plan(cm, tmp_path / "g2")
    assert "lcb_serving_plan" not in RL.load(tmp_path / "g2")


# ---------------------------------------------------------------- prompts follow the switches (review round 2, 4b/4c)
PRIOR_FORBIDDEN = ("iter-1", "AT_t10", "72.9", "-0.84", "3-4 points", "down_proj", "suggested recipe", "'C1'",
                   "-1,710", "+6.8", "1,500")


@pytest.mark.parametrize("probe", ["on", "off"])
@pytest.mark.parametrize("exp", ["notes", "raw"])
@pytest.mark.parametrize("gr", ["off", "on"])
@pytest.mark.parametrize("lf", ["off", "on"])
def test_prompts_follow_the_switches(tmp_path, monkeypatch, probe, exp, gr, lf):
    from rse.rchain import hooks as HK
    from rse.rchain import notes as NT
    from rse.tests.test_rchain_sessions import make_experience, make_gen
    env = {K.PROBE_ENV: probe, K.EXPERIENCE_ENV: exp, K.GATE_RANDOMS_ENV: gr, K.LENGTH_FILTER_ENV: lf}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv(K.PRIOR_ENV, raising=False)
    cp, gp = make_gen(tmp_path, monkeypatch)
    text = Path(make_experience(cp, gp)["text_file"]).read_text()
    sw = K.switches()
    scoring = HK.scoring_text({"rse": {"generation": 1, "switches": sw}})
    Path(gp.cards).mkdir(parents=True, exist_ok=True)
    notes_tpl, _ = NT.prompt_template(cp, gp)
    for t, where in ((text, "experience"), (scoring, "scoring"), (notes_tpl, "notes writer")):
        for bad in PRIOR_FORBIDDEN:
            if bad == "1,500" and lf == "on":
                continue                     # the length rule itself (a switch the run turned on) states its threshold
            assert bad not in t, (where, bad)
        if lf == "off":
            assert "filtered out" not in t and "1,500" not in t, where
    assert ("random edit of the same modules" in scoring) == (gr == "on")
    assert ("and their matched randoms on" in notes_tpl) == (gr == "on")
    assert ("## The probe tool" in text) == (probe == "on") and "## Objective of this generation" in text
    assert "analysis only" in scoring                       # generation 1 scores all (gate_all auto)
    monkeypatch.setenv(K.PRIOR_ENV, "on")
    cp2, gp2 = make_gen(tmp_path / "prior", monkeypatch)
    t2 = Path(make_experience(cp2, gp2)["text_file"]).read_text()
    assert "iter-1" in t2 and "suggested recipe" in t2


# ---------------------------------------------------------------- calibrate / fork statistics / module 3
def test_null_replay_and_power():
    from rse.rchain import calibrate as CB
    r = CB.null_replay(n_sims=120, n_boot=150)
    a3, a8 = r["per_generation_false_accept"]["3"], r["per_generation_false_accept"]["8"]
    assert 0.0 < a3 <= a8 < 1.0 and r["chain_at_least_one_false_accept"]["3"] >= a3
    assert r["aa_noise_bound_99_points"] > 0
    diag = {"samples_per_item": 4, "rows": [{"C": 4}] * 50 + [{"C": 2}] * 50}
    assert CB.null_replay(n_sims=40, n_boot=100, diagnosis=diag)["source"] == "health record"
    p = CB.power()
    assert 0 < p["mde_dC_all_points"] < p["mde_dC_H_points"] and p["n_items"] == 300


def test_two_level_bootstrap_and_module3():
    from rse.rchain import fork as FK
    rng = np.random.default_rng(0)
    a = rng.normal(0.02, 0.1, size=(8, 50))
    r = FK.two_level(a, a, 200, rng)
    assert r["point"] == 0.0 and r["lo"] == 0.0 and r["hi"] == 0.0
    r = FK.two_level(a + 0.05, a, 200, rng)
    assert r["lo"] == pytest.approx(5.0) and r["n_sessions"] == 8
    assert FK.two_level(a, a[:3], 50, rng)["point"] is None
    facts = [{"name": f"CA_t0{k}", "point": float(k), "accept": k >= 6} for k in range(8)]
    m = FK.module3(facts, ["CA_t07", "CA_t00", "CA_t01"])
    assert m["n_triples"] == 56 and m["decision_all_scored"] == "CA_t07"
    assert m["probe_top3"]["matches_all"] and m["probe_top3"]["acceptable_retained"] == 1
    assert 0 < m["random_triples"]["share_matching_all"] < 1 and m["gpu_hours_saved_by_scoring_3_not_all"] > 0
    assert FK.session_pairing({"P": [[0, 5], [1, 6]], "F": [[0, 5], [1, 6]]})["seeds_equal_across_arms"]
    assert not FK.session_pairing({"P": [[0, 5]], "F": [[0, 9]]})["seeds_equal_across_arms"]


def test_decide_rules(tmp_path, monkeypatch):
    from rse.rchain import decide as DE
    from rse.tests.test_rchain_gate import chain_until_freeze, fabricate_candidates, write_filter
    from rse.rchain import gate as GT
    monkeypatch.setenv("RSE_RCHAIN_MOCK_PLAN", '{"1": "accept"}')
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    fabricate_candidates(gp)
    write_filter(gp, ["CA_t01"], {"CA_t01": "CAR_t01"})
    GT.run(cp, gp, [0, 1, 2], True, n_boot=200)
    monkeypatch.setattr(DE, "aa_bound", lambda cp_, gp_: 99.0)
    r = DE.decide(cp, 1)
    # 3 fabricated sessions without filter guard verdicts and no editor probes: change method
    assert r["decision"].startswith("CHANGE METHOD") and len(r["change_method"]) == 2
    assert DE.decide(cp, 1, retry=True)["decision"] == "STOP"
    monkeypatch.setattr(DE, "aa_bound", lambda cp_, gp_: 0.0)
    g = json.loads(gp.gate_record.read_text())
    if g["aa_noise"]["zT_vs_zC"]["dC"]["point"] != 0:
        assert DE.decide(cp, 1)["decision"] == "FIX IMPLEMENTATION"
    spec_p = gp.gate_H / "stage.json"
    st = json.loads(spec_p.read_text())
    st["spec"]["n_items"] += 1
    spec_p.write_text(json.dumps(st))
    monkeypatch.setattr(DE, "aa_bound", lambda cp_, gp_: 99.0)
    r = DE.decide(cp, 1)
    assert r["decision"] == "FIX IMPLEMENTATION" and any("item count" in x for x in r["fix_implementation"])
    assert (gp.gen_root / "decision.json").exists()


def test_estimate_gate_all_baseline_and_measured(tmp_path, monkeypatch):
    from rse.rchain import estimate as ES
    for v in (K.BASELINE_ENV, K.GATE_ALL_ENV, K.GATE_RANDOMS_ENV, K.SEEDS_ENV):
        monkeypatch.delenv(v, raising=False)
    ES.MEASURED.clear()
    g1, g3 = ES.gen("math", g=1), ES.gen("math", g=3)
    assert g1["switches"]["gate_all"] and g1["switches"]["baseline_gated"]
    assert not g3["switches"]["gate_all"] and not g3["switches"]["baseline_gated"]
    assert g1["parts"]["gate"] > 2 * g3["parts"]["gate"]
    (tmp_path / "smoke.json").write_text(json.dumps({"measured": {"tokens_per_s_per_replica_multi_lora": 1000.0,
                                                                  "mock": False}}))
    monkeypatch.delenv("RSE_MOCK", raising=False)
    assert ES.load_measured(tmp_path) == {"tokens_per_s_per_replica_multi_lora": 1000.0}
    assert ES.gen("math", g=1)["parts"]["gate"] > g1["parts"]["gate"] and ES.gen("math", g=1)["throughput"].startswith("measured")
    (tmp_path / "smoke.json").write_text(json.dumps({"measured": {"tokens_per_s_per_replica_multi_lora": 9e9,
                                                                  "mock": True}}))
    assert ES.load_measured(tmp_path) == {}
    assert ES.smoke("math")["gpu_hours"] > 0
    ES.MEASURED.clear()
