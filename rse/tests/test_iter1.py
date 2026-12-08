"""Unit tests of the iter-1 changes (research-plan/iter-1/plan.md). Run: python3 -I -m pytest -q rse/tests

Optional full-data trace regression over the iter-0 candidate generation (expects 30 / 30 load_edit programs
recovered): RSE_ITER0_DATA=<.../rse_iter0_hf/candidate_generation> python3 -I -m pytest -q rse/tests -k iter0_full
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

_ENV_KEYS = ("FW01_MODEL", "FW01_BUDGET", "RSI_GDN_PREFILL_BACKEND", "RSE_CONFIRM_THROUGHPUT", "RSE_MOCK_GUARD_REJECT")
_old = {k: os.environ.get(k) for k in _ENV_KEYS}
from fw01 import degeneracy as DG  # noqa: E402
from rse import analyze as AN  # noqa: E402
from rse import config as C  # noqa: E402
from rse import degen as DEG  # noqa: E402
from rse import notes as NO  # noqa: E402
from rse import readouts as R  # noqa: E402
from rse import reference as REF  # noqa: E402
from rse import score as SC  # noqa: E402
from rse import smoke as SM  # noqa: E402
from rse import trace as T  # noqa: E402


def _restore_env():
    for _k, _v in _old.items():
        if _v is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _v


_restore_env()                                   # rse.config sets FW01_MODEL on import: do not leak it


@pytest.fixture(autouse=True)
def _env_guard():
    yield
    _restore_env()


FIX = Path(__file__).resolve().parent / "data" / "trace_iter0"


# ================================================================ 1. server runtime: backend default, throughput confirm
def test_gdn_backend_default_and_override(monkeypatch):
    monkeypatch.delenv("RSI_GDN_PREFILL_BACKEND", raising=False)
    assert C.gdn_backend() == "triton" and os.environ["RSI_GDN_PREFILL_BACKEND"] == "triton"
    monkeypatch.setenv("RSI_GDN_PREFILL_BACKEND", "flashinfer")
    assert C.gdn_backend() == "flashinfer"
    assert "gdn_prefill_backend" in C.describe()


def _score_meta(d: Path, gpu_h: float, n: int):
    """A score dir whose per-pass throughput ledger recorded gpu_h GPU-hours for n new trajectories."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "throughput.jsonl").write_text(json.dumps({"gpu_hours": gpu_h, "new_trajectories": n, "seconds": 1}) + "\n")
    return d


def test_throughput_needs_fresh_per_run_confirmation(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.delenv(C.THROUGHPUT_CONFIRM_ENV, raising=False)
    ok = SM.check_throughput([_score_meta(tmp_path / "a", C.GPU_H_PER_TRAJ_EST * 1000 * 1.1, 1000)], mock=False,
                             out=tmp_path / "rep_a")
    assert ok["pass"] and "replace" in ok["action"]
    d = _score_meta(tmp_path / "b", C.GPU_H_PER_TRAJ_EST * 1000 * 2.0, 1000)     # 2x the estimate
    rep = tmp_path / "rep_b"
    r = SM.check_throughput([d], mock=False, out=rep)
    assert not r["pass"] and r["action"].startswith("STOP") and not r["confirmation"]["matches_this_run"]
    per = r["measured_gpu_h_per_trajectory"]
    stop = rep / "throughput_stop.json"
    need = f"{per:.5f}@{hashlib.sha256(stop.read_bytes()).hexdigest()[:16]}"
    assert r["confirmation"]["required"] == need
    monkeypatch.setenv(C.THROUGHPUT_CONFIRM_ENV, "1")                              # a blanket "yes" is not accepted
    assert not SM.check_throughput([d], mock=False, out=rep)["confirmation"]["matches_this_run"]
    monkeypatch.setenv(C.THROUGHPUT_CONFIRM_ENV, f"{per:.5f}")                     # the value alone: no report hash
    assert not SM.check_throughput([d], mock=False, out=rep)["confirmation"]["matches_this_run"]
    monkeypatch.setenv(C.THROUGHPUT_CONFIRM_ENV, f"{per:.5f}@{'0' * 16}")          # another report
    assert not SM.check_throughput([d], mock=False, out=rep)["confirmation"]["matches_this_run"]
    monkeypatch.setenv(C.THROUGHPUT_CONFIRM_ENV, need)                             # this run's value and report
    r = SM.check_throughput([d], mock=False, out=rep)
    assert r["confirmation"]["matches_this_run"] and not r["pass"]
    # new work changes the ledgers -> a new failed report; the old confirmation no longer matches
    with open(d / "throughput.jsonl", "a") as f:
        f.write(json.dumps({"gpu_hours": C.GPU_H_PER_TRAJ_EST * 200 * 2.0, "new_trajectories": 200, "seconds": 1}) + "\n")
    assert not SM.check_throughput([d], mock=False, out=rep)["confirmation"]["matches_this_run"]
    assert not list(REPO.glob("**/throughput_approval.json"))                      # no stored blanket authorization


# ================================================================ 2. guard v3
def _parent_runs_iter0_like():
    """Parent flaky on 1 / 4 / 3 / 2 / 1 / 2 / 3 / 1 prompts (iter-0: 1 / 4 / 3 / 2) on prompts 0, 3, 5, 7."""
    bad_sets = [{0}, {0, 3, 5, 7}, {3, 5, 7}, {5, 7}, {7}, {0, 3}, {0, 5, 7}, {3}]
    return [[("cap" if k in s else None) for k in range(len(DG.PROMPTS))] for s in bad_sets]


def test_guard_v2_hash_unchanged():
    assert DG.guard_hash() == "30b80aafe8613a06"
    assert DG.DECODING["max_tokens"] == 4096 and DG.REJECT_MIN == 2


def test_guard_v3_iter0_failure_case_near_zero_edit_not_rejected():
    runs = _parent_runs_iter0_like()
    cal = DG.calibrate_v3(runs)
    assert cal["stable"] == [k for k in range(20) if k not in (0, 3, 5, 7)] and len(cal["stable"]) == 16
    assert cal["parent_bad_per_run"] == [1, 4, 3, 2, 1, 2, 3, 1]
    assert DG.verify_calibration(cal) == cal["hash"]
    # a near-zero edit behaves like the parent: flaky on 2 of the stable prompts (batched greedy is not reproducible)
    near_zero = [None] * 16
    near_zero[1] = near_zero[9] = "cap"
    v = DG.verdict_v3(near_zero, cal)
    assert not v["reject"] and v["n_bad"] == 2 and v["calibration"] == cal["hash"] and v["guard"] == "v3"
    # the v2 rule rejected exactly this case (>= 2 bad and more than the parent's single-run count of 1)
    as_v2 = [None] * 20
    as_v2[2] = as_v2[12] = "cap"
    assert DG.verdict(as_v2, runs[0])["reject"]
    # a broken edit: empty on 3 stable prompts -> rejected
    broken = [None] * 16
    broken[0] = broken[4] = broken[8] = "empty"
    assert DG.verdict_v3(broken, cal)["reject"]
    with pytest.raises(ValueError):
        DG.verdict_v3([None] * 20, cal)                                  # answers must be on the stable set only


def test_guard_v3_calibration_failure_and_tamper():
    runs = [[("cap" if (k + r) % 3 == 0 else None) for k in range(20)] for r in range(8)]   # every prompt flaky
    with pytest.raises(DG.CalibrationError, match="stable prompts"):
        DG.calibrate_v3(runs)
    with pytest.raises(DG.CalibrationError):
        DG.calibrate_v3(_parent_runs_iter0_like()[:4])                  # needs 8 runs
    cal = DG.calibrate_v3(_parent_runs_iter0_like())
    bad = dict(cal, stable=cal["stable"] + [0])
    with pytest.raises(DG.CalibrationError, match="stable set"):                # re-derived from the parent runs
        DG.verify_calibration(bad)
    with pytest.raises(DG.CalibrationError, match="hash"):
        DG.verify_calibration(dict(cal, hash="0" * 16))
    with pytest.raises(DG.CalibrationError, match="parent runs"):               # no runs, made-up stable list
        DG.verify_calibration(dict(cal, parent_runs=[]))
    bad = json.loads(json.dumps(cal))
    bad["rule"]["reject_min"] = 2
    with pytest.raises(DG.CalibrationError, match="rule"):
        DG.verify_calibration(bad)


def test_guard_v3_mock_calibration_and_stability(tmp_path):
    cal = DEG.calibrate(tmp_path / DEG.CALIB_NAME, None, mock=True)
    assert len(cal["stable"]) == 17 and DEG.load_calibration(tmp_path / DEG.CALIB_NAME)["hash"] == cal["hash"]
    st = DEG.stability(tmp_path, None, cal, mock=True)
    assert st["pass"] and st["calibration"] == cal["hash"]
    by = {r["name"]: r for r in st["rows"]}
    assert all(not r["reject"] for n, r in by.items() if not r["expected_reject"])
    assert all(r["reject"] for n, r in by.items() if r["expected_reject"])
    sm = SM.check_guard(tmp_path)
    assert not sm["pass"] and "run_lock" in sm["problem"]                     # decision 5: bound to the run lock
    from rse import runlock as RL
    RL.create(tmp_path, {"model": "m", "mock": True})
    RL.add(tmp_path, "guard_calibration", cal["hash"])
    sm = SM.check_guard(tmp_path)
    assert sm["pass"] and sm["stable_prompts"] == 17
    with pytest.raises(SystemExit, match="changed between stages"):
        RL.add(tmp_path, "guard_calibration", "0" * 16)


# ================================================================ C2: random scored on its own guard
def test_random_scored_on_its_own_guard_and_not_built_only_without_source():
    rows = [{"name": "AT_t01", "status": "ok"}, {"name": "RA_t01", "status": "ok", "paired_with": "AT_t01"},
            {"name": "AT_t02", "status": "ok"}, {"name": "RA_t02", "status": "ok", "paired_with": "AT_t02"},
            {"name": "AT_t03", "status": "failed"}, {"name": "RA_t03", "status": "source_failed"},
            {"name": "AT_t04", "status": "over_cap"}, {"name": "RA_t04", "status": "source_over_cap"}]
    guards = {"AT_t01": {"reject": True, "n_bad": 5}, "RA_t01": {"reject": False, "n_bad": 0},
              "AT_t02": {"reject": False, "n_bad": 1}, "RA_t02": {"reject": True, "n_bad": 4}}
    SC.apply_guard(rows, guards, {})
    u = {r["name"]: (r["status"], r["usable"]) for r in rows}
    assert u["AT_t01"] == ("degenerate", False) and u["RA_t01"] == ("ok", True)      # source degenerate: random kept
    assert u["AT_t02"] == ("ok", True) and u["RA_t02"] == ("degenerate", False)      # random judged on its own
    assert u["RA_t03"] == ("source_failed", False) and u["RA_t04"] == ("source_over_cap", False)


def test_collect_randoms_not_built_reason(tmp_path):
    from rse import collect as CO
    rows = [{"name": "AT_t03", "thread": 3, "stage": "main", "status": "failed"},
            {"name": "AT_t04", "thread": 4, "stage": "main", "status": "over_cap"}]
    res = {r["name"]: r for r in CO.randoms(rows, tmp_path, mock=True)}
    assert res["RA_t03"]["status"] == "source_failed" and res["RA_t03"]["path"] is None
    assert "failed to build" in res["RA_t03"]["not_built_reason"]
    assert res["RA_t04"]["status"] == "source_over_cap" and "not built" in res["RA_t04"]["not_built_reason"]


# ================================================================ 4. prefix readouts at 16k / 32k / 64k
def _s(j, n_tok, finish, correct, te=None):
    return {"j": j, "n_tok": n_tok, "finish": finish, "think_end": te if te is not None else int(n_tok * 0.8),
            "correct": correct, "orig": {}, "bf": {}}


def test_prefix_readouts_at_three_caps():
    assert C.PREFIX_CAPS == (16384, 32768, 65536) and C.S_ANSWER_CAP == 65536
    recs = {"a": [_s(0, 10000, "stop", 1), _s(1, 10000, "stop", 1)],          # finishes under every cap
            "b": [_s(0, 25000, "stop", 1), _s(1, 25000, "stop", 1)],          # only at 32k and 64k
            "c": [_s(0, 50000, "stop", 1), _s(1, 65536, "length", None)]}     # half at 64k only
    recs["c"][1]["think_end"] = None
    sd = R.side(recs, ["a", "b", "c"])
    assert list(sd["acc"][16384]) == [1.0, 0.0, 0.0]
    assert list(sd["acc"][32768]) == [1.0, 1.0, 0.0]
    assert list(sd["acc"][65536]) == [1.0, 1.0, 0.5]
    assert list(sd["trunc"][32768]) == [0.0, 0.0, 1.0] and list(sd["trunc"][65536]) == [0.0, 0.0, 0.5]
    assert R.trunc_change(np.array([0.0, 0.5]), np.array([0.5, 0.5])) == pytest.approx(-25.0)


def test_sessions_config_answers_at_64k():
    import yaml
    cfg = yaml.safe_load((REPO / "rse" / "configs" / "sessions.yaml").read_text())
    dec = (cfg.get("rse") or cfg)["decoding"] if "decoding" in (cfg.get("rse") or cfg) else cfg["decoding"]
    assert dec["screen"]["max_tokens"] == 65536 and dec["gate"]["max_tokens"] == 65536


# ================================================================ 5. reference import, pooled reference, drift, A/A
@pytest.fixture(scope="module")
def mock_ref(tmp_path_factory):
    base = tmp_path_factory.mktemp("ref")
    src = REF.make_mock_reference(base / "src", "P")
    _restore_env()
    return base, src


def test_reference_import_and_refusals(mock_ref, tmp_path):
    base, src = mock_ref
    man = REF.import_reference(src, "P", tmp_path / "ok", mock=True, model_path=None)
    assert man["names"]["zero"] == REF.zero_names() and man["fingerprint"]["backend"] == "triton"
    assert man["n_trajectories"] == 50 * (8 + 2 * 7)
    assert REF.import_reference(src, "P", tmp_path / "ok", mock=True, model_path=None)["sha256"] == man["sha256"]
    with pytest.raises(SystemExit, match="reference of P"):
        REF.import_reference(src, "E_a", tmp_path / "ok", mock=True, model_path=None)
    # tampering with an imported copy is caught on the next use
    rp = tmp_path / "ok" / "reference" / "gen" / "zero_r3" / "records.jsonl"
    rp.write_text(rp.read_text().replace('"correct": 1', '"correct": 0', 1))
    with pytest.raises(SystemExit):
        REF.import_reference(src, "P", tmp_path / "ok", mock=True, model_path=None)
    with pytest.raises(SystemExit, match="eval_set"):                   # the reference of another set
        REF.import_reference(src, "E_b", tmp_path / "other", mock=True, model_path=None)


@pytest.mark.parametrize("override,word", [({"backend": "flashinfer"}, "backend"),
                                           ({"decoding": dict(C.DECODING, temperature=1.0)}, "decoding"),
                                           ({"seed": 7}, "seed")])
def test_reference_import_refuses_fingerprint_mismatch(tmp_path, override, word):
    src = REF.make_mock_reference(tmp_path / "src", "P", **override)
    _restore_env()
    with pytest.raises(SystemExit) as e:
        REF.import_reference(src, "P", tmp_path / "dst", mock=True, model_path=None)
    assert "REFUSED" in str(e.value) and word in str(e.value)
    assert not (tmp_path / "dst" / "reference" / "reference_manifest.json").exists()


def _score_dir(mock_ref, d: Path, drift_from: str | None = "zero_r0", drift_all_correct: bool = False) -> Path:
    base, src = mock_ref
    REF.import_reference(src, "P", d, mock=True, model_path=None)
    (d / "candidates.json").write_text(json.dumps({"eval_set": "P", "rows": [], "mock": True}))
    if drift_from:
        g = d / "gen" / C.DRIFT_ZERO
        g.mkdir(parents=True)
        lines = (d / "reference" / "gen" / drift_from / "records.jsonl").read_text().splitlines()
        if drift_all_correct:
            out = []
            for x in lines:
                r = json.loads(x)
                r["samples"] = [_s(s["j"], 3000, "stop", 1) for s in r["samples"]]
                out.append(json.dumps(r))
            lines = out
        (g / "records.jsonl").write_text("\n".join(lines) + "\n")
    return d


def test_pooled_reference_drift_and_aa(mock_ref, tmp_path):
    sc = R.Scores(_score_dir(mock_ref, tmp_path / "s1"))
    assert sc.ref_names == REF.zero_names() and sc.parent_name == "parent"
    assert all(len(sc.pooled()[i]) == 14 for i in sc.ids)                # 7 zero adapters x 2 samples
    v = sc.vectors("missing_candidate")                                    # unusable -> the zero edit
    assert set(("d16", "d32", "d64")) <= set(v) and not v["usable"] and float(np.abs(v["d64"]).sum()) == 0.0
    dr = R.drift_check(sc, n_boot=200)
    assert dr["pass"] and dr["n_pooled_samples_per_item"] == 14
    aa = R.aa_check(sc, R.item_index(len(sc.ids), 200))
    assert set(aa["per_zero_minus_parent"]) == set(REF.zero_names()) and "criterion" in aa
    assert aa["pass"] == R.aa_pass(aa["pooled_zero_minus_parent"])
    bad = R.drift_check(R.Scores(_score_dir(mock_ref, tmp_path / "s2", drift_all_correct=True)), n_boot=200)
    assert not bad["pass"] and "re-run" in bad["verdict"]
    miss = R.drift_check(R.Scores(_score_dir(mock_ref, tmp_path / "s3", drift_from=None)), n_boot=200)
    assert not miss["pass"] and miss["missing"]


def test_scores_require_reference(tmp_path):
    (tmp_path / "candidates.json").write_text(json.dumps({"eval_set": "P", "rows": []}))
    with pytest.raises(SystemExit, match="reference"):
        R.Scores(tmp_path)


def test_aa_criterion():
    def c(m, lo, hi):
        return {"mean": m, "lo": lo, "hi": hi}
    assert R.aa_pass(c(0.5, -1.0, 2.0)) and R.aa_pass(c(-1.49, -3.0, 0.2))
    assert not R.aa_pass(c(1.6, -0.5, 3.0))                                # contains 0 but |point| >= 1.5
    assert not R.aa_pass(c(1.0, 0.2, 2.0))                                 # excludes 0
    assert C.AA_MAX_ABS_POINTS == 1.5


# ================================================================ validity gate
def _gate_inputs(valid=(12, 12, 12), k=12, aa_ok=(True, True), drift_ok=(True, True)):
    arms = {a: {"k": k, "valid": v} for a, v in zip(AN.ARMS, valid)}
    ci = {"mean": 0.1, "lo": -1.0, "hi": 1.0}
    aa = {s: {"pooled_zero_minus_parent": ci, "pass": ok} for s, ok in zip(("E_b", "E_a"), aa_ok)}
    drift = {s: {"pass": ok, "new_minus_pooled_points": ci, "verdict": "ok" if ok else "re-run"}
             for s, ok in zip(("E_a", "E_b"), drift_ok)}
    return arms, aa, drift


def test_validity_gate():
    assert AN.valid_needed(12) == 8 and AN.valid_needed(9, True) == 6 and AN.valid_needed(6, True) == 4
    assert AN.valid_needed(9) == 8                                       # main comparison: never scaled
    g = AN.validity_gate(*_gate_inputs(valid=(9, 9, 9), k=9))            # 9 allocated is not the locked design
    assert not g["pass"] and any("分配 = 12" in c["name"] and not c["pass"] for c in g["checks"])
    assert AN.validity_gate(*_gate_inputs(valid=(6, 6, 6), k=9), scaled=True)["pass"]
    assert AN.validity_gate(*_gate_inputs())["pass"]
    assert AN.validity_gate(*_gate_inputs(valid=(12, 8, 8)))["pass"]
    g = AN.validity_gate(*_gate_inputs(valid=(12, 7, 12)))
    assert not g["pass"] and [c["pass"] for c in g["checks"]][:6] == [True, True, True, False, True, True]
    assert not AN.validity_gate(*_gate_inputs(aa_ok=(True, False)))["pass"]
    assert not AN.validity_gate(*_gate_inputs(drift_ok=(False, True)))["pass"]
    arms, aa, drift = _gate_inputs()
    aa["E_a"] = {"error": "no reference"}
    assert not AN.validity_gate(arms, aa, drift)["pass"]
    arms["attr"] = {"k": 0, "valid": 0}
    assert not AN.validity_gate(arms, *_gate_inputs()[1:])["pass"]


# ================================================================ 6. notes rules (C9) and construction note length
CARDS = "## 卡 H_t00\n- 总增益 Δacc@64k: +1.25 [-0.50, +3.00] 证据不足\n- 编辑: 层 30-32; n=8\n"
LEDGER = "| construct | 30-32 | mlp:down_proj | 3 | +2.10 [+0.40, +3.80] | H_t00 |"
GOOD = ("- [编辑类] 第 30-32 层 down_proj → 有效 → +2.10 [+0.40, +3.80]（n=3） → 方向: 尝试，中置信度\n"
        "- [流程类] 先诊断 → 可能有效 → +1.25 [-0.50, +3.00] 证据不足（n=8） → 方向: 避免，低置信度，跳过诊断")


@pytest.mark.parametrize("bad,rule", [
    (GOOD.replace("（n=3）", ""), "support"),                                         # support missing
    (GOOD.replace("n=3", "n=1"), "support"),                                         # n=1 without 证据不足
    (GOOD.replace("n=3）", "n=1） 证据不足").replace("中置信度", "高置信度"), "support"),  # n=1 with a strong word
    (GOOD.replace("有效 →", "候选退化 →", 1), "status"),                              # status used as experience
    (GOOD.replace("超", "").replace("可能有效", "超上限的都失败"), "status"),
    (GOOD.replace("第 30-32 层", "晚期层"), "layers"),                                # band label, not the layer set
    (GOOD.replace("第 30-32 层", "深层"), "layers"),
    (GOOD.replace("方向: 尝试", "保持观察"), "advice"),                                # no 方向 field
    (GOOD.replace("方向: 尝试", "方向: 避免"), "advice"),                              # < half advise what to try
])
def test_notes_rules_each_fire(bad, rule):
    allowed = NO.allowed_numbers(CARDS, LEDGER, "1")
    assert NO.validate(GOOD, allowed, None)["ok"]
    v = NO.validate(bad, allowed, None)
    assert v[rule] and not v["ok"], (rule, v)


def test_smoke_bad_note_fires_all_new_rules():
    r = SM.check_notes_rules(None)
    assert all(r["rules_fire_on_bad_note"].values()) and not r["pass"]          # no smoke notes_meta given


def test_construction_note_and_card_lengths():
    from rse import cards as CA
    from rse import note as N
    assert C.NOTE_TOKENS_MAX == 1000 and C.NOTE_CARD_TOKENS == 400
    long = " ".join(f"w{k}" for k in range(900))
    txt, cut = CA.note_text({"诊断": long})
    assert cut and "w0" in txt and "w899" not in txt
    txt, cut = CA.note_text({"诊断": "short note"})
    assert not cut and "short note" in txt
    t, cut = N.truncate_tokens(long, 400)
    assert cut and "w899" not in t
    assert "read_record('{c['card']}', 'feedback')" in (REPO / "rse" / "cards.py").read_text()   # pointer on the card
    assert N.check_program is not None and C.NOTE_TOKENS_MAX < 1100


# ================================================================ 3. lineage through save / load chains
def _workspace(out: Path):
    from lora_code.mock import MockStore
    from lora_code.primitives.train import TrainData
    from lora_code.tools import Workspace
    train = TrainData({f"t/{i}": {"messages": [{"role": "user", "content": "q"}], "target": "a", "source": "gold"}
                       for i in range(10)})
    ws = Workspace(mock=True, store=MockStore(), train=train, cfg={"lora": {"rank_cap": 64, "norm_cap_tau": 0.1}},
                   out_dir=out, budget={"gpu_seconds": 500})
    return ws, ws.build_api()


def test_lineage_through_save_load_chain(tmp_path):
    from lora_code.tools import _write_lineage
    ws, api = _workspace(tmp_path)
    ws.lineage_on = True                                                     # rse launches only (lora_code.run)
    ws.begin_program("g00_t1_s00~x")
    mods = [m for m in ws.store.modules() if m.endswith("down_proj")][:3]
    a1 = api.call("acts", {"module": mods[0], "ids": ["t/1", "t/2"]})["handle"]
    a2 = api.call("acts", {"module": mods[0], "ids": ["t/3"]})["handle"]
    dv = api.call("direction", {"a": a1 + ".out_mean", "b": a2 + ".out_mean"})["vector"]
    lo = api.call("new_lora", {})["lora"]
    lo2 = api.call("from_direction", {"lora": lo, "module": mods[0], "direction": dv, "key": a1 + ".in_mean",
                                      "alpha": 0.1})["lora"]
    api.call("save_edit", {"handle": lo2, "name": "v1"})
    ws.end_program("g00_t1_s00~x")
    ws.begin_program("g00_t1_s00~x2")                                        # a later exploration call
    lo3 = api.call("load_edit", {"name": "v1"})["lora"]
    s = api.call("svd", {"module": mods[1], "k": 4})["handle"]
    lo4 = api.call("scale_singular", {"lora": lo3, "module": mods[1], "svd": s, "idx": [0], "factors": [0.9]})["lora"]
    api.call("save_edit", {"handle": lo4, "name": "v2"})
    api.call("save_edit", {"handle": lo3, "name": "v2b"})
    api.call("save_edit", {"handle": lo4, "name": "v2b"})                    # the same name saved twice: last wins
    ws.end_program("g00_t1_s00~x2")
    ws.begin_program("g00_t1_s00")                                           # the submitted program
    lo5 = api.call("load_edit", {"name": "v2b"})["lora"]
    exp = ws.lineage_export(lo5)
    lin = T.expand_lineage(exp)
    assert lin[-1]["op"] == "load_edit" and lin[-1]["loaded"]["name"] == "v2b"
    assert lin[-1]["loaded"]["saved_by"] == "g00_t1_s00~x2" and lin[-1]["loaded"]["version"].startswith("v2b@")
    assert len(exp["versions"]) == 2                                         # v2b's version and the v1 it loaded, once
    f = T.lineage_facts(lin)
    assert f["loads"] == ["v1", "v2b"]
    assert {"acts", "direction", "from_direction", "svd", "scale_singular"} <= set(f["ops"])
    assert f["n_items_directions"] == 3 and f["acts_modules"] == [mods[0]] and f["svd_modules"] == [mods[1]]
    assert set(T.simulate(lin)) == {mods[0], mods[1]}
    txt = T.render_lineage(lin)
    assert "t/1" not in txt and "n_items=2" in txt                           # counts, never item ids
    meta = json.loads((tmp_path / "saved" / "g00_t1_s00" / "v2b.meta.json").read_text())
    assert "lineage" not in meta                                             # the op log lives in a sidecar
    side = json.loads((tmp_path / "saved" / "g00_t1_s00" / "v2b.lineage.json").read_text())
    assert [n["op"] for n in T.flatten(T.expand_lineage(side))][-1] == "scale_singular"
    _write_lineage(ws, "g00_t1_s00", {"lora": lo5})
    rec = json.loads((tmp_path / "lineage" / "g00_t1_s00.json").read_text())
    assert rec["cid"] == "g00_t1_s00" and T.expand_lineage(rec) == json.loads(json.dumps(lin))
    ws.end_program("g00_t1_s00")
    _write_lineage(ws, "g00_t1_s00_bad", {"lora": "L99999"})                 # best effort: never raises


# ================================================================ 3. trace regression fixtures (iter-0 sessions)
FIXTURES = {"rse_main_t7": "plain load", "rse_hist_t5": "multi-level chain", "rse_hist_t2": "literal handle",
            "rse_hist_t6": "same name saved twice", "rse_main_t16": "save succeeded then error"}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_trace_fixture_recovers_expected_slice(name, monkeypatch):
    monkeypatch.setenv("RSE_TRACE_REPLAY", "1")
    exp = json.loads((FIX / name / "expected.json").read_text())
    tr = T.run_dir(FIX, runs=(name,))
    assert len(tr) == 1
    tr = tr[0]
    assert tr["needs_trace"] and tr["recovered"] and tr["loaded_name"] == exp["loaded_name"]
    assert tr["slice_rounds"] == exp["rounds"]
    assert sorted([x["name"], x["n_saves"]] for x in tr["loads"]) == exp["loads"]
    assert sorted(x["lit"] for x in tr["literals"] or []) == exp["literals"]
    assert tr["slice_code"].strip() == (FIX / name / "expected_slice.py").read_text().strip()
    chk = tr["check"]
    ok, why = T.sandbox_available()
    if ok:
        assert chk["slice_artifact"] is True                                     # sandboxed replay = the built LoRA
    else:
        assert chk["slice_artifact"] is None, why                                # no sandbox: unverifiable, not run
    assert chk["slice_lineage"] is None                                          # iter-0 recorded no lineage
    assert chk["flag"] == T.FLAG_UNVERIFIED and not chk["pass"]                  # a missing leg is never a pass


def test_trace_fixture_display_and_ops():
    tr = T.run_dir(FIX, runs=("rse_hist_t5",))[0]
    row = {"program_stripped": "lora = api.load_edit('lora_final_candidate')\nsubmit(lora)\n", "trace": tr,
           "program_tools": ["load_edit"]}
    txt = T.display(row["program_stripped"], tr)
    assert "construction trace" in txt and T.FLAG_UNVERIFIED in txt
    assert "lora_math_trunc_fix" not in txt                                  # the slice is shown only on a pass
    assert "load_edit" in T.trace_ops(row)


@pytest.mark.skipif(not os.environ.get("RSE_ITER0_DATA"), reason="set RSE_ITER0_DATA to the iter-0 candidate_generation dir")
def test_trace_iter0_full_data_29_of_30():
    rows = [r for r in T.run_dir(Path(os.environ["RSE_ITER0_DATA"])) if r["needs_trace"]]
    assert len(rows) == 30
    assert sum(r["recovered"] for r in rows) == 29
    bad = [r for r in rows if not r["recovered"]]
    # rse_hist t7 governs its final save inside a compound statement and prints literal handles in a loop: refused
    assert len(bad) == 1 and any("compound" in n or "loop" in n for n in bad[0]["notes"]), bad[0]["notes"]
    assert sum(1 for r in rows if r["check"]["slice_artifact"] is False) == 0
    assert all(not r["check"]["pass"] for r in rows)                         # iter-0 has no lineage: never a pass


# ================================================================ mock end to end: forced gate failure
def test_mock_end_to_end_gate_failure(tmp_path):
    env = dict(os.environ, RSE_OUT_BASE=str(tmp_path), RSE_N_BOOT="100")
    for k in ("FW01_MODEL", "RSE_OUT", "RSE_MOCK_GUARD_REJECT"):
        env.pop(k, None)
    r = subprocess.run(["bash", str(REPO / "scripts" / "rse" / "mock_e2e.sh"), "gate-fail"], env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = tmp_path / "gate-fail" / "rse_mock"
    an = json.loads((out / "analysis" / "analysis.json").read_text())
    assert not an["gate0"]["pass"] and an["branch"] is None and "descriptive_only_gate_failed" in an
    rep = (out / "analysis" / "report.md").read_text()
    assert "第 0 关" in rep and "未通过" in rep and "触发的分支" not in rep
    assert "D1" not in rep.split("第 0 关", 1)[1] or "不报告" in rep
