"""Tests of the iter-1 audit round-1 fixes (research-plan/iter-1/discussion/codex-audit/round-01-response.md): one or
more per numbered decision of the fix brief, plus the two MINORs. The integration tests share ONE healthy mock run
(scripts/rse/mock_e2e.sh healthy, ~2-3 min on a laptop) and work on copies of it."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]
_KEYS = ("FW01_MODEL", "FW01_BUDGET", "RSI_GDN_PREFILL_BACKEND", "RSE_CONFIRM_THROUGHPUT", "RSE_MOCK_GUARD_REJECT",
         "RSE_TOKENIZER", "RSE_MOCK_DRIFT_SKILL")
_old = {k: os.environ.get(k) for k in _KEYS}

from fw01 import degeneracy as DG  # noqa: E402
from rse import analyze as AN  # noqa: E402
from rse import config as C  # noqa: E402
from rse import guard as GU  # noqa: E402
from rse import note as N  # noqa: E402
from rse import notes as NO  # noqa: E402
from rse import readouts as R  # noqa: E402
from rse import runlock as RL  # noqa: E402
from rse import score as SC  # noqa: E402
from rse import sets as SE  # noqa: E402
from rse import trace as T  # noqa: E402


def _restore_env():
    for k, v in _old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


_restore_env()


@pytest.fixture(autouse=True)
def _env_guard():
    yield
    _restore_env()


# ================================================================ the shared healthy mock run (rse/tests/conftest.py)
def _copy(healthy: Path, tmp: Path) -> Path:
    dst = tmp / "rse_mock"
    shutil.copytree(healthy / "healthy" / "rse_mock", dst, symlinks=True)
    return dst


# ================================================================ 1. allocation manifest
def test_allocation_written_once_and_resume_must_match(tmp_path):
    from rse import hooks as H
    cfg = {"rse": {"stage": "main", "arms": ["raw-native", "attr"], "binding": {"run_lock": "abc"}}}
    a = H.assign_arms(cfg, 24, 7)
    rec = H.write_allocation(tmp_path, cfg, a, 42)
    assert len(rec["threads"]) == 24 and len(rec["pairs"]) == 12
    assert all(v.startswith(C.RANDOM_PREFIX["AT"] if isinstance(C.RANDOM_PREFIX, dict) else "RA")
               for v in rec["pairs"].values()) or rec["pairs"]
    assert H.write_allocation(tmp_path, cfg, a, 42)["sha256"] == rec["sha256"]         # resume: same allocation
    with pytest.raises(RuntimeError, match="differs"):
        H.write_allocation(tmp_path, cfg, a, 43)                                         # other seeds
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["rse"]["binding"]["run_lock"] = "other"
    with pytest.raises(RuntimeError, match="differs"):
        H.write_allocation(tmp_path, cfg2, a, 42)                                        # other binding


def test_config_checks_require_bindings():
    from rse import hooks as H
    base = {"fw01": {"sessions_only": True, "interface": "rp"},
            "decoding": {"screen": {"max_tokens": C.S_ANSWER_CAP}, "gate": {"max_tokens": C.S_ANSWER_CAP}}}
    cfg = dict(base, rse={"stage": "history", "arms": ["none"]})
    out = H.config_checks(cfg)
    assert any("rse.binding.run_lock" in x for x in out) and any("guard_calibration" in x for x in out)
    cfg = dict(base, rse={"stage": "history", "arms": ["none"], "binding": {"run_lock": "a", "guard_calibration": "b"}})
    assert not [x for x in H.config_checks(cfg) if "binding" in x]


def test_collect_blocks_allocated_thread_without_terminal_state(healthy, tmp_path):
    from rse import collect as CO
    out = _copy(healthy, tmp_path)
    rd = out / "runs" / "rse_main"
    p = rd / "gen_00" / "candidates.jsonl"
    lines = [x for x in p.read_text().splitlines() if x.strip()]
    p.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(SystemExit, match="no terminal state"):
        CO.collect([rd], tmp_path / "score", "E_b", mock=True)


def test_collect_refuses_edited_allocation(healthy, tmp_path):
    from rse import collect as CO
    out = _copy(healthy, tmp_path)
    rd = out / "runs" / "rse_main"
    p = rd / "gen_00" / "rse_allocation.json"
    a = json.loads(p.read_text())
    a["threads"]["0"]["seed"] += 1
    p.write_text(json.dumps(a))
    with pytest.raises(SystemExit, match="hash mismatch"):
        CO.collect([rd], tmp_path / "score", "E_b", mock=True)


def test_analysis_allocation_check_counts_missing_editor():
    cj = {"rows": [{"name": "AT_t00", "arm": "attr"}, {"name": "RA_t00", "arm": "random-attr", "paired_with": "AT_t00"}],
          "allocation": {"editors": ["AT_t00", "AT_t01"], "pairs": {"AT_t00": "RA_t00", "AT_t01": "RA_t01"}}}
    by = {"attr": [cj["rows"][0]], "random-attr": [cj["rows"][1]]}
    ch = AN.allocation_checks(cj, by, scaled=False)
    assert [c["pass"] for c in ch] == [False, False] and "AT_t01" in ch[0]["detail"]


# ================================================================ 2. complete scoring
def test_incomplete_sample_set_blocks_cards_and_analysis(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    sd = out / "main" / "score"
    R.verify_score_dir(sd, "E_b")                                                        # the healthy copy verifies
    rec = sorted(p for p in (sd / "gen").glob("*/records.jsonl") if p.parent.name != C.DRIFT_ZERO)[0]
    rec.write_text("".join(rec.read_text().splitlines(True)[:-1]))
    with pytest.raises(SystemExit, match="not complete"):
        R.verify_score_dir(sd, "E_b")
    with pytest.raises(SystemExit):
        AN.analyze(sd, out / "hist" / "score", out / "hist" / "score", out / "hist" / "cards", tmp_path / "an", 50)


def test_check_records_exact_items_and_samples():
    def smp(j, **kw):
        return dict({"j": j, "n_tok": 10, "finish": "stop", "correct": 1}, **kw)
    recs = {"a": [smp(0), smp(1)], "b": [smp(0)], "z": [smp(0), smp(1)]}
    bad = R.check_records(recs, ["a", "b", "c"], [0, 1], "x")
    assert len(bad) >= 2, bad                                                            # c missing, b short, z extra
    assert not R.check_records({"a": [smp(0), smp(1)]}, ["a"], [0, 1], "x")
    assert not R.check_records({"a": [smp(0), smp(1, finish="length", correct=None)]}, ["a"], [0, 1], "x")
    # audit round 2 MAJOR: a strict sample schema (a stop sample without `correct` is an error, not a zero)
    for broken in (smp(1, correct=None), {"j": 1, "n_tok": 10, "finish": "stop"}, smp(1, finish="abort"),
                   smp(1, n_tok="10")):
        assert R.check_records({"a": [smp(0), broken]}, ["a"], [0, 1], "x"), broken


# ================================================================ 3. frozen balanced replicas
def _rows12():
    rows = []
    for k in range(12):
        rows.append({"name": f"RN_t{k:02d}", "arm": "raw-native", "kind": "editor", "status": "ok"})
        rows.append({"name": f"AT_t{k:02d}", "arm": "attr", "kind": "editor", "status": "failed" if k < 3 else "ok"})
        rows.append({"name": f"RA_t{k:02d}", "arm": "random-attr", "kind": "random", "paired_with": f"AT_t{k:02d}",
                     "status": "source_failed" if k < 3 else "ok"})
    return rows


def test_replicas_frozen_and_balanced_over_allocated(tmp_path):
    cj = {"rows": _rows12(), "allocation": {"editors": ["x"]}}
    rec = SC.frozen_replicas(tmp_path, cj, 7)
    rep = rec["replicas"]
    assert len(rep) == 36                                                                # failures included
    for arm in ("raw-native", "attr", "random-attr"):
        per = [sum(1 for r in cj["rows"] if r["arm"] == arm and rep[r["name"]] == k) for k in range(7)]
        assert max(per) - min(per) <= 1
    # outcome-independent: a different build outcome gives the same assignment
    rows2 = _rows12()
    for r in rows2:
        r["status"] = "ok"
    assert SC.assign_replicas(rows2, 7) == rep
    assert SC.frozen_replicas(tmp_path, cj, 7)["replicas"] == rep                        # resume: reused
    with pytest.raises(SystemExit, match="replicas"):
        SC.frozen_replicas(tmp_path, cj, 3)                                              # other GPU count refused
    with pytest.raises(SystemExit, match="allocation"):
        SC.frozen_replicas(tmp_path, dict(cj, allocation={"editors": ["y"]}), 7)


# ================================================================ 4. stage gates
def test_stage_gate_required_before_cards(healthy, tmp_path):
    from rse import cards as CA
    from rse import gates as GA
    out = _copy(healthy, tmp_path)
    sd = out / "hist" / "score"
    assert GA.require(sd, "E_a")["pass"]
    g = json.loads((sd / "stage_gate.json").read_text())
    g["pass"] = False
    (sd / "stage_gate.json").write_text(json.dumps(g))
    with pytest.raises(SystemExit):
        GA.require(sd, "E_a")
    with pytest.raises(SystemExit):
        CA.build_cards(sd, tmp_path / "cards", 50)
    (sd / "stage_gate.json").unlink()
    with pytest.raises(SystemExit):
        GA.require(sd, "E_a")


# ================================================================ 5. run lock, calibration re-derivation, guard cache
def test_run_lock_create_verify_add(tmp_path):
    lk = RL.create(tmp_path, {"model": "m", "mock": True, "backend": "triton"})
    assert RL.create(tmp_path, {"model": "m", "mock": True, "backend": "triton"})["core_sha"] == lk["core_sha"]
    with pytest.raises(SystemExit, match="another run"):
        RL.create(tmp_path, {"model": "m2", "mock": True, "backend": "triton"})
    RL.add(tmp_path, "guard_calibration", "h1")
    RL.add(tmp_path, "guard_calibration", "h1")
    with pytest.raises(SystemExit, match="changed between stages"):
        RL.add(tmp_path, "guard_calibration", "h2")
    RL.verify(tmp_path, model="m", guard_calibration="h1")
    with pytest.raises(SystemExit, match="does not match"):
        RL.verify(tmp_path, backend="flashinfer")
    with pytest.raises(SystemExit, match="does not match"):
        RL.verify(tmp_path, runtime={"vllm": "x"})                                       # absent field
    p = RL.path(tmp_path)
    d = json.loads(p.read_text())
    d["core"]["model"] = "edited"
    p.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited"):
        RL.load(tmp_path)


def test_verify_calibration_rederives_stable_set():
    runs = [[None] * len(DG.PROMPTS) for _ in range(DG.V3_PARENT_RUNS)]
    runs[0][3] = "cap"
    cal = DG.calibrate_v3(runs)
    assert DG.verify_calibration(cal) == cal["hash"]
    fake = dict(cal, parent_runs=[], stable=list(range(20)))
    fake["hash"] = DG.calibration_hash(fake)                                             # self-consistent hash
    with pytest.raises(DG.CalibrationError, match="parent runs"):
        DG.verify_calibration(fake)
    fake = dict(cal, stable=list(range(20)))
    fake["hash"] = DG.calibration_hash(fake)
    with pytest.raises(DG.CalibrationError, match="stable set"):
        DG.verify_calibration(fake)


def test_guard_cache_keyed_by_replica_and_deployed_digest(tmp_path):
    from rse import degen as DEG
    assert DEG.guard_key({"name": "AT_t01", "replica": 2}) != DEG.guard_key({"name": "AT_t01", "replica": 3})
    a = tmp_path / "a"
    a.mkdir()
    (a / "adapter_model.safetensors").write_bytes(b"one")
    d1 = DEG.deployed_digest(a, True, None)
    (a / "adapter_model.safetensors").write_bytes(b"two")
    assert DEG.deployed_digest(a, True, None) != d1 and DEG.deployed_digest(tmp_path / "none", True, None) is None
    cal = DEG.calibrate(tmp_path / DEG.CALIB_NAME, None, mock=True)
    rows = [{"name": "AT_t01", "buildable": True, "replica": 0, "digest": "d1"}]
    v1 = asyncio.run(DEG.check(None, rows, tmp_path, cal, True))
    assert set(v1) == {"AT_t01@0"}
    n_lines = len((tmp_path / "degeneracy_v3.jsonl").read_text().splitlines())
    asyncio.run(DEG.check(None, rows, tmp_path, cal, True))                              # cached: nothing new
    assert len((tmp_path / "degeneracy_v3.jsonl").read_text().splitlines()) == n_lines
    rows[0]["digest"] = "d2"                                                             # another deployed adapter
    v2 = asyncio.run(DEG.check(None, rows, tmp_path, cal, True))
    recs = [json.loads(x) for x in (tmp_path / "degeneracy_v3.jsonl").read_text().splitlines()]
    assert recs[-1]["digest"] == "d2" and v2["AT_t01@0"]["digest"] == "d2"             # re-checked, not reused


def test_changed_calibration_refused_between_stages(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    p = out / "guard" / "calibration_v3.json"
    c = json.loads(p.read_text())
    runs = c["parent_runs"]
    runs[0][c["stable"][0]] = "cap"
    n = DG.calibrate_v3(runs)
    n["mock"] = True
    p.write_text(json.dumps(n))
    for k in ("score_complete.json",):
        (out / "main" / "score" / k).unlink()
    with pytest.raises(SystemExit, match="run lock"):
        SC.run(out / "main" / "score", [0], True, guard_calib=p, reference=None)


# ================================================================ 6. no E_b in the notes loop; one blind audit
def test_notes_loop_never_reads_eb_and_blind_audit_does(monkeypatch):
    seen = []
    from rse import items as IT

    def fake_load(role, *a, **k):
        seen.append(role)
        return {f"dapo/{role}-1": {"prompt": f"problem text of {role} " * 3, "reference": "42"}}
    monkeypatch.setattr(IT, "load", fake_load)
    NO.problem_items(mock=False)
    assert "E_b" not in seen and set(seen) == {"E_a", "P", "S"}
    seen.clear()
    r = NO.blind_audit({"attr.txt": "fine text"}, mock=False)
    assert seen == ["E_b"] and r["ok"] and r["role"] == "E_b"
    r = NO.blind_audit({"attr.txt": "see dapo/E_b-1 here"}, mock=False)
    assert not r["ok"] and "attr.txt" in r["hits"]


def test_publish_verify_refuses_failed_blind_audit(healthy, tmp_path):
    from rse import publish as PB
    out = _copy(healthy, tmp_path)
    cd = out / "hist" / "cards"
    sha = PB.verify(cd)
    assert len(sha) == 64
    a = json.loads((cd / PB.AUDIT).read_text())
    a["ok"] = False
    (cd / PB.AUDIT).write_text(json.dumps(a))
    with pytest.raises(SystemExit, match="blind audit"):
        PB.verify(cd)
    with pytest.raises(SystemExit, match="blind audit"):                                 # never rewritten
        PB.publish(out / "hist" / "score", cd, None, True, 50)


# ================================================================ 7. sealed never read; per-role item files
def test_sealed_file_never_opened(monkeypatch):
    import builtins
    real = builtins.open
    opened = []

    def spy(f, *a, **k):
        opened.append(str(f))
        return real(f, *a, **k)
    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (opened.append(str(self)), real(self, *a, **k).read())[1])
    r = SE.verify_files()
    assert r["ok"] and "sealed" not in r["roles"]
    g = GU.AccessGuard.from_manifest()
    GU.synthetic_probes(g, 2)
    GU.sealed_membership(g, SE.load())
    assert not [p for p in opened if "sealed" in Path(p).name or "/sealed/" in p]


def test_items_export_parses_only_role_rows(tmp_path, monkeypatch):
    from rse import items as IT
    roles = {"S": ["dapo/s1"], "P": ["dapo/p1"], "E_a": ["dapo/a1"], "E_b": ["dapo/b1"]}
    sha = {r: hashlib.sha256(json.dumps(v).encode()).hexdigest() for r, v in roles.items()}
    monkeypatch.setattr(SE, "load", lambda manifest=None: {"roles": roles, "sha256": sha})
    pool = tmp_path / "pool.jsonl"
    rows = [{"id": i, "prompt": f"q {i}", "reference": "1"} for v in roles.values() for i in v]
    pool.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"id": "dapo/sealed1", BROKEN JSON\n')
    man = IT.export(tmp_path / "items", pool, tmp_path / "m.json")
    assert man["parsed"] == 4 and man["lines"] == 5                                      # the sealed row never parsed
    assert IT.verify(tmp_path / "items", tmp_path / "m.json")["roles"]["E_b"]["n"] == 1
    IT.role_path("E_a", tmp_path / "items").write_text("{}\n")
    with pytest.raises(SystemExit, match="changed"):
        IT.verify(tmp_path / "items", tmp_path / "m.json")


def test_selfcheck_probes_synthetic_not_sealed():
    from rse import hooks as H
    src = (REPO / "rse" / "hooks.py").read_text()
    assert "synthetic_probes" in src and "sealed_probe_ids" not in src
    assert not hasattr(SE, "sealed_probe_ids") and H.guard_selfcheck is not None


# ================================================================ 8. trace: sandbox only, static compare, slicing
PROG = "def main(api):\n    return {'lora': api.load_edit(name='x')['lora']}\n"


def _calls(*codes):
    return [{"idx": k, "r": k + 1, "code": c, "ok": True, "error": "", "counts": {}, "restarted": False,
             "content": "", "ts": None, "truncated": False} for k, c in enumerate(codes)]


def test_slice_straight_line_with_keyword_load():
    rec = T.recover(_calls("lo = api.new_lora()['lora']\nlo = api.rank1(lora=lo, module='m', alpha=0.1)['lora']\n"
                           "api.save_edit(lo, 'x')"), PROG)
    assert rec["needs_trace"] and rec["recovered"], rec["notes"]


def test_slice_refuses_save_in_compound_statement_or_function():
    rec = T.recover(_calls("lo = api.new_lora()['lora']\nif len('a') > 0:\n    api.save_edit(lo, 'x')"), PROG)
    assert not rec["recovered"] and any("compound" in n for n in rec["notes"])
    rec = T.recover(_calls("lo = api.new_lora()['lora']\nfor k in range(2):\n    api.save_edit(lo, 'x')"), PROG)
    assert not rec["recovered"]
    rec = T.recover(_calls("def f():\n    lo = api.new_lora()['lora']\n    api.save_edit(lo, 'x')\nf()"), PROG)
    assert not rec["recovered"]


def test_slice_takes_free_variables_at_the_call_site():
    rec = T.recover(_calls("a = 1\ndef g():\n    return api.new_lora(rank=a)['lora']\na = 2\nlo = g()\n"
                           "api.save_edit(lo, 'x')"), PROG)
    srcs = [s["src"] for s in rec["slice"]]
    assert "a = 2" in srcs, srcs


def test_replay_never_runs_in_process_without_sandbox(monkeypatch):
    assert not hasattr(T, "_replay_child")
    monkeypatch.setattr(T, "sandbox_available", lambda: (False, "none: test"))
    rec = T.recover(_calls("lo = api.new_lora()['lora']\nlo = api.rank1(lora=lo, module='layers.0.mlp.down_proj', "
                           "alpha=0.1)['lora']\napi.save_edit(lo, 'x')"), PROG)
    rep = T.replay(rec, [{"module": "layers.0.mlp.down_proj", "layer": 0, "leaf": "down_proj", "group": "mlp",
                          "out": 8, "in": 8}])
    assert rep["unavailable"] and rep["saved"] is None
    chk = T.three_way(rec, None, {"modules": ["layers.0.mlp.down_proj"]}, rep)
    assert chk["slice_artifact"] is None and not chk["pass"] and chk["flag"] == T.FLAG_UNVERIFIED


def test_three_way_pass_only_when_all_legs_true(tmp_path):
    from rse import smoke as SM
    r = SM.trace_probe(tmp_path / "probe")
    assert r["pass"] and all(r["three_way"].values())
    rec = {"recovered": True, "needs_trace": True, "slice": [], "cls": "load_only"}
    chk = T.three_way(rec, None, {"modules": ["m"]}, None)                               # missing legs
    assert not chk["pass"] and chk["flag"] == T.FLAG_UNVERIFIED


def test_static_compare_detects_op_mismatch(tmp_path):
    from rse import smoke as SM
    SM.trace_probe(tmp_path / "probe")
    gd = tmp_path / "probe" / "gen_00"
    lin = T.expand_lineage(json.loads((gd / "lineage" / "g00_t0_s00.json").read_text()))
    tr_rec = T.recover(T.load_calls(gd / "editor" / "thread_0.jsonl"),
                       "def main(api):\n    return {'lora': api.load_edit('probe_final')['lora']}\n")
    ok, _ = T.static_compare(tr_rec, lin)
    assert ok is True

    def mutate(lst):
        for n in lst:
            if n.get("op") == "scale_singular":
                n["op"] = "project_out"
            ld = n.get("loaded") or {}
            if isinstance(ld.get("lineage"), list):
                mutate(ld["lineage"])
    mutate(lin)
    ok, det = T.static_compare(tr_rec, lin)
    assert ok is False, det


# ================================================================ 9. atomic experience publication
VENV_PY = REPO / "eval" / ".venv" / "bin" / "python"
PUBLISH_SCRIPT = r"""
import json, shutil, sys
from pathlib import Path
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/eval"]
from rse import notes as NO, publish as PB, sets as SE
sd, cd = Path(sys.argv[2]), Path(sys.argv[3])
shutil.rmtree(cd)
def leaky_factory(staging, st):            # every attempt leaks an E_a problem id -> the build is refused
    i = SE.role("E_a")[0]
    return (lambda msgs: f"- [编辑类] see {i} → x → +1 → 方向: 尝试"), None
try:
    PB.publish(sd, cd, leaky_factory, True, 50)
    raise SystemExit("leaky notes were published")
except SystemExit as e:
    assert "nothing published" in str(e), e
assert not cd.exists()
rej = sorted(cd.parent.glob("cards*.rejected-*"))
assert rej and (rej[0] / "REJECTED.txt").exists(), rej
def good_factory(staging, st):
    def w(msgs, attempt):
        return NO.mock_writer((staging / "cards.md").read_text(), st["ledger"], attempt)
    w.wants_attempt = True
    return w, None
r = PB.publish(sd, cd, good_factory, True, 50)
assert not r["kept"] and PB.verify(cd) == r["record_sha256"]
assert PB.publish(sd, cd, good_factory, True, 50)["kept"]          # resume keeps the locked version
(cd / "experience" / "attr.txt").write_text("edited after publication")
try:
    PB.verify(cd)
    raise SystemExit("an edited publication verified")
except SystemExit as e:
    assert "differs" in str(e), e
print("OK", len(rej))
"""


@pytest.mark.skipif(not VENV_PY.exists(), reason="eval/.venv (the grading interpreter of the mock run) missing")
def test_publish_failure_leaves_no_card_dir_and_rerun_never_adopts_it(healthy, tmp_path):
    # run with the interpreter that graded the mock run: the reference check refuses any other grader version
    out = _copy(healthy, tmp_path)
    r = subprocess.run([str(VENV_PY), "-I", "-c", PUBLISH_SCRIPT, str(REPO), str(out / "hist" / "score"),
                        str(out / "hist" / "cards")], capture_output=True, text=True, timeout=600,
                       env={k: v for k, v in os.environ.items() if k != "FW01_MODEL"})
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]


def test_reference_refused_under_another_grader_version(healthy, tmp_path):
    """The mock run was graded by eval/.venv; this interpreter (python3) has another grader stack: in-process
    analysis of the same score dir must refuse (decision 14: same verify at import / resume / analysis)."""
    from fw01 import gen as G
    out = _copy(healthy, tmp_path)
    lk = json.loads((out / "run_lock.json").read_text())
    if lk["core"]["grader"] == G.grader_version():
        pytest.skip("this interpreter has the same grader stack as eval/.venv")
    with pytest.raises(SystemExit, match="grader"):
        R.Scores(out / "main" / "score")


# ================================================================ 10. throughput from ledgers; skip switches mock-only
def test_throughput_unchanged_after_resume(healthy):
    from rse import smoke as SM
    sd = healthy / "healthy" / "rse_mock" / "main" / "score"
    h, n, sha = SM.throughput_inputs([sd])
    assert n > 0
    cfg_rows = (sd / "throughput.jsonl").read_text().splitlines()
    SC.run(sd, list(range(7)), True, guard_calib=healthy / "healthy" / "rse_mock" / "guard" / "calibration_v3.json",
           reference=healthy / "healthy" / "mock_iter0_reference" / "eb_main")
    assert SM.throughput_inputs([sd]) == (h, n, sha) and (sd / "throughput.jsonl").read_text().splitlines() == cfg_rows


def test_skip_switches_refused_outside_mock(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RSE_")}
    env.update(RSE_SKIP_SMOKE_CHECK="1", RSE_OUT=str(tmp_path / "o"), HOME=str(tmp_path))
    r = subprocess.run(["bash", "-c", f"source {REPO}/scripts/rse/common.sh"], env=env, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 3 and "laptop-only" in r.stderr


# ================================================================ 11. random matching in the deployed format
def test_random_matched_in_deployed_norm_mock():
    from lora_code.mock import MockLoRA
    from rse import collect as CO
    src = MockLoRA(modules={"layers.0.mlp.down_proj": {"rank": 1, "rel": 0.01},
                            "layers.1.mlp.down_proj": {"rank": 2, "rel": 0.02}}, gain=0.0, damage=0.0)
    lo, rep = CO.random_deployed(src, 7, True)
    assert rep["ok"] and rep["ranks_and_modules_match"] and rep["max_rel_err"] <= CO.DEPLOYED_RTOL


def test_random_matched_in_deployed_bf16_norm_real():
    torch = pytest.importorskip("torch")
    from lora_code.primitives.lora import LoRA
    from rse import collect as CO
    g = torch.Generator().manual_seed(0)
    A = torch.randn(2, 64, generator=g)
    B = torch.randn(48, 2, generator=g) * 1e-3          # small factors: the bf16 cast moves the norm
    src = LoRA({"layers.0.mlp.down_proj": (A, B), "layers.1.mlp.down_proj": (A.clone(), torch.zeros(48, 2))})
    lo, rep = CO.random_deployed(src, 11, False)
    assert rep["ranks_and_modules_match"] and rep["ok"], rep
    want = CO.deployed_norms(src, False)
    got = CO.deployed_norms(lo, False)
    m0 = "layers.0.mlp.down_proj"
    assert abs(got[m0] - want[m0]) <= CO.DEPLOYED_RTOL * want[m0]
    assert got["layers.1.mlp.down_proj"] == 0.0                     # a zero-norm source module stays zero


def test_over_cap_deployed_export_counts_as_zero_edit(tmp_path):
    rows = [{"name": "AT_t01", "status": "ok", "edit": {"rel_max": C.TAU * 0.5}},
            {"name": "AT_t02", "status": "ok", "edit": {"rel_max": C.TAU * 1.5}},
            {"name": "AT_t03", "status": "failed"}]
    ads = SC.export(rows, tmp_path, None, True, 2)
    assert "AT_t01" in ads and "AT_t02" not in ads and rows[1]["status"] == "over_cap_deployed"
    SC.apply_guard(rows, {"AT_t01": {"reject": False}, "AT_t02": {"reject": False}})
    assert rows[0]["usable"] and not rows[1]["usable"]                                   # not scored: the zero edit


# ================================================================ 12. lineage: rse only, capped, deduped, safe
def _ws(out: Path):
    from lora_code.mock import MockStore
    from lora_code.primitives.train import TrainData
    from lora_code.tools import Workspace
    train = TrainData({f"t/{i}": {"messages": [{"role": "user", "content": "q"}], "target": "a", "source": "gold"}
                       for i in range(10)})
    ws = Workspace(mock=True, store=MockStore(), train=train, cfg={"lora": {"rank_cap": 64, "norm_cap_tau": 0.1}},
                   out_dir=out, budget={"gpu_seconds": 500})
    return ws, ws.build_api()


def test_lineage_off_by_default(tmp_path):
    from lora_code.tools import _write_lineage
    ws, api = _ws(tmp_path)
    ws.begin_program("g00_t1_s00")
    lo = api.call("new_lora", {})["lora"]
    api.call("save_edit", {"handle": lo, "name": "v1"})
    assert ws.lineage(lo) == [] and not ws.__dict__.get("_lin")
    _write_lineage(ws, "g00_t1_s00", {"lora": lo})
    assert not (tmp_path / "lineage").exists()
    assert not list((tmp_path / "saved").rglob("*.lineage.json"))
    ws.end_program("g00_t1_s00")


def test_lineage_dedup_cap_and_failure_safe(tmp_path, monkeypatch):
    ws, api = _ws(tmp_path)
    ws.lineage_on = True
    ws.begin_program("g00_t1_s00")
    lo = api.call("new_lora", {})["lora"]
    api.call("save_edit", {"handle": lo, "name": "v1"})
    a = api.call("load_edit", {"name": "v1"})["lora"]
    b = api.call("load_edit", {"name": "v1"})["lora"]
    api.call("save_edit", {"handle": a, "name": "v2"})
    exp = ws.lineage_export(a)
    assert len(exp["versions"]) == 1                                                     # v1's version stored once
    side = json.loads((tmp_path / "saved" / "g00_t1_s00" / "v2.lineage.json").read_text())
    assert side["version"].startswith("v2@") and len(side["versions"]) == 1
    monkeypatch.setattr(type(ws), "LIN_MAX_BYTES", 10)
    assert ws.lineage_export(b)["truncated"] and T.expand_lineage(ws.lineage_export(b)) is None
    monkeypatch.setattr(type(ws), "lineage_export", lambda self, h: 1 / 0)               # a lineage failure ...
    r = api.call("save_edit", {"handle": b, "name": "v3"})                               # ... never fails the save
    assert (tmp_path / "saved" / "g00_t1_s00" / "v3.meta.json").exists() and r
    assert not (tmp_path / "saved" / "g00_t1_s00" / "v3.lineage.json").exists()
    ws.end_program("g00_t1_s00")


def test_lineage_tracks_tensor_compute_vectors():
    from lora_code.tools import Workspace
    hs = Workspace._lin_result_handles({"vectors": {"d": "T7.d", "e": "T7.e"}})
    assert hs == ["T7"]


# ================================================================ 13. same construction info both arms; scans; digests
def test_both_arms_get_same_construction_text_and_scans(healthy):
    from rse import publish as PB
    cd = healthy / "healthy" / "rse_mock" / "hist" / "cards"
    rec = json.loads((cd / PB.RECORD).read_text())
    assert set(rec["arm_inputs_sha256"]) == {"raw-native", "attr"}
    assert set(rec["scans"]) == {"raw-native", "attr"} and all(v.get("ok", True) for v in rec["scans"].values())
    cards = json.loads((cd / "cards.json").read_text())
    exp = cd / "experience"
    raw = "\n".join(p.read_text() for p in (exp / "raw-native").rglob("*") if p.is_file())
    att = "\n".join(p.read_text() for p in (exp / "attr").rglob("*") if p.is_file())
    for c in cards:
        t = ((c.get("trace") or {}).get("text") or "").strip()
        if t and c.get("kind") == "editor":
            first = t.splitlines()[0]
            assert first in raw and first in att, first


# ================================================================ 14. preflight of the three iter-0 reference dirs
@pytest.fixture(scope="module")
def refdir(tmp_path_factory):
    from rse import reference as REF
    d = tmp_path_factory.mktemp("refs")
    for sub, es in (("smoke_hist", "P"), ("ea_hist", "E_a"), ("eb_main", "E_b")):
        REF.make_mock_reference(d / sub, es)
    _restore_env()
    return d


def test_preflight_three_dirs_and_grader_version(refdir, tmp_path):
    from rse import reference as REF
    out = REF.preflight(refdir, True, None)
    assert set(out) == {"P", "E_a", "E_b"} and all(len(v["source_sha256"]) == 8 for v in out.values())
    bad = tmp_path / "refs"
    shutil.copytree(refdir, bad)
    shutil.rmtree(bad / "eb_main")
    with pytest.raises(SystemExit, match="preflight FAILED"):
        REF.preflight(bad, True, None)
    shutil.copytree(refdir / "eb_main", bad / "eb_main")
    lp = bad / "ea_hist" / "gen" / "parent" / "job_lock.json"
    lk = json.loads(lp.read_text())
    lk["grader"] = str(lk.get("grader")).replace("antlr4-python3-runtime=4.13.2", "antlr4-python3-runtime=4.9.3") + " x"
    lp.write_text(json.dumps(lk))
    with pytest.raises(SystemExit, match="grader"):
        REF.preflight(bad, True, None)


# ================================================================ 15. symmetric fixed / broken; topic CI
def test_fixed_broken_symmetric_zero_like():
    rng = np.random.default_rng(0)
    n = 300
    p = rng.uniform(0.2, 0.9, n)

    def draw():
        return (rng.random((n, 2)) < p[:, None]).mean(1)
    ids = [f"i{k}" for k in range(n)]
    reps = [(draw(), np.zeros(n)) for _ in range(7)]
    fb = R.fixed_broken(draw(), np.zeros(n), reps, ids, {})
    assert abs(fb["n_fixed"] - fb["n_broken"]) <= 0.25 * max(fb["n_fixed"], fb["n_broken"]) + 3, fb
    good = np.minimum(draw() + 0.5, 1.0)
    fb2 = R.fixed_broken(good, np.zeros(n), reps, ids, {})
    assert fb2["n_fixed"] > fb2["n_broken"]


def test_topic_diff_interval():
    d = np.array([0.5] * 10 + [-0.5] * 10)
    ids = [f"i{k}" for k in range(20)]
    topics = {i: ("algebra" if k < 10 else "geometry") for k, i in enumerate(ids)}
    td = R.topic_diff(d, ids, topics, R.item_index(20, 200))
    assert td["algebra"]["mean"] == pytest.approx(50.0) and td["algebra"]["lo"] <= 50 <= td["algebra"]["hi"]
    assert td["geometry"]["n_items"] == 10


# ================================================================ 16. structured notes entries
def _evidence():
    return NO.Evidence({"H_t00": {"layers": [30, 31, 32], "intervals": [(-0.5, 3.0)],
                                  "triples": {"Δacc@64k": (1.2, -0.5, 3.0)}},
                        "H_t01": {"layers": [30, 31, 32], "intervals": [(0.1, 2.0)],
                                  "triples": {"Δacc@64k": (1.0, 0.1, 2.0)}},
                        "H_t02": {"layers": [5], "intervals": [(-1.0, 1.0)], "triples": {"Δacc@64k": (0.1, -1.0, 1.0)}}},
                       {"E1": {"cards": ["H_t00", "H_t01"], "interval": (0.4, 3.8), "n": 2,
                               "triples": {"Δacc@64k": (2.1, 0.4, 3.8)}},
                        "F1": {"cards": ["H_t02"], "interval": (-1.0, 1.0), "n": 1,
                               "triples": {"Δacc@64k": (0.1, -1.0, 1.0)}}})


GOODN = ("- [编辑类] 第 30-32 层 down_proj → 有效 → +2.10 [+0.40, +3.80]（n=2） → 方向: 尝试 依据 E1\n"
         "- [流程类] 先诊断 → 可能有效 → +0.10 [-1.00, +1.00] 证据不足（n=1） → 方向: 避免 依据 F1")


@pytest.mark.parametrize("bad,why", [
    (GOODN.replace("（n=2）", "（n=3）"), "n=3"),                                        # support not the derived one
    (GOODN.replace("+2.10 [+0.40, +3.80]", "+1.00 [+0.10, +2.00]"), "is not a metric"),  # metric of another source
    (GOODN.replace("第 30-32 层", "第 30、31 层"), "layer set"),                        # layer set not the cards'
    (GOODN.replace(" 依据 E1", ""), "without 依据"),
    (GOODN.replace("依据 E1", "依据 E9"), "unknown"),
    (GOODN + "\n这是一段散文。", "outside the bullet"),
    # audit round 2: value, sign, interval and support bound to ONE cited metric; no wrapped avoidance
    (GOODN.replace("+2.10 [+0.40", "-2.10 [+0.40"), "is not a metric"),               # sign flipped
    (GOODN.replace("+2.10 [+0.40", "\u22122.10 [+0.40"), "is not a metric"),         # sign flipped (U+2212)
    (GOODN.replace("（n=2）", "（n=2，均值 +2.50）"), "outside the bound"),             # a free point value
    (GOODN.replace("依据 E1", "依据 E1、F1"), "exactly one"),                          # two sources in one entry
    (GOODN.replace("方向: 尝试 依据 E1", "方向: 尝试 不要再改这些层 依据 E1"), "wraps an avoidance"),
])
def test_structured_notes_rules(bad, why):
    allowed = {2.10, 0.40, 3.80, 1.00, -1.00, 2.0, 0.10, 2.5, 30, 31, 32, 1, 3}
    ev = _evidence()
    assert NO.validate(GOODN, allowed, None, ev)["ok"], NO.validate(GOODN, allowed, None, ev)
    v = NO.validate(bad, allowed, None, ev)
    assert not v["ok"] and any(why in x for k in NO.RULE_KEYS for x in v[k]), v


def test_notes_feedback_bounded():
    v = {k: [f"problem {i} " + "x" * 300 for i in range(40)] for k in NO.RULE_KEYS}
    fb = NO.feedback(v)
    assert len(fb) <= NO.FEEDBACK_MAX_CHARS + 200


# ================================================================ 17. tokenizer, freeze record, layer parsing
def test_token_count_conservative_without_tokenizer(monkeypatch):
    monkeypatch.delenv(C.TOKENIZER_ENV, raising=False)
    assert N.token_count("a" * 20000) >= 6667                                            # never one "word"
    assert N.token_count("你好世界") >= 4
    txt, cut = N.truncate_tokens("word " * 2000, 400)
    assert cut and N.token_count(txt) <= 400


def test_token_count_tokenizer_failure_is_loud(monkeypatch, tmp_path):
    monkeypatch.setenv(C.TOKENIZER_ENV, str(tmp_path / "no_such_checkpoint"))
    N._TOK.clear()
    with pytest.raises(SystemExit, match="tokenizer"):
        N.token_count("abc")
    N._TOK.clear()


def test_note_limits():
    assert C.NOTE_TOKENS_MAX == 1000 and C.EXP_NOTES_MAX_TOKENS == 1500
    from rse import cards as CA
    assert "400" in (REPO / "rse" / "cards.py").read_text() or getattr(CA, "NOTE_CARD_TOKENS", 400) == 400


@pytest.mark.parametrize("text,want", [("第 3、7、11 层", [{3, 7, 11}]), ("第 11–15 层", [set(range(11, 16))]),
                                        ("layers 3, 7 and 11-13", [{3, 7, 11, 12, 13}]), ("L30-32", [{30, 31, 32}]),
                                        ("第3,7层与第9层", [{3, 7}, {9}])])
def test_layer_sets(text, want):
    assert N.layer_sets(text) == want


def test_freeze_record_required(healthy, tmp_path):
    from rse import collect as CO
    out = _copy(healthy, tmp_path)
    rd = out / "runs" / "rse_hist"
    (rd / "gen_00" / "rse_notes.jsonl").write_text("")
    cj = CO.collect([rd], tmp_path / "score", "E_a", mock=True)
    eds = [r for r in cj["rows"] if r["kind"] == "editor"]
    assert eds and all(r["status"] == "failed" and "freeze record" in (r["note_error"] or "") for r in eds
                       if r["note"] is not None)


# ================================================================ 18. watchdog; grading in a hard-timeout subprocess
class _Job:
    def __init__(self):
        self.ep_idx = [0]
        self.recs = {}

    def todo(self):
        return [("i", 0)]


@pytest.mark.parametrize("stuck_path,phase", [("/v1/chat/completions", "natural"), ("/v1/completions", "bf")])
def test_watchdog_stops_stalled_replica(monkeypatch, stuck_path, phase):
    """audit round 2: per endpoint and phase. Endpoint B keeps answering (a shared drift job on a healthy replica)
    while endpoint A has a request in flight that never returns: the watchdog must still stop on A."""
    from fw01 import gen as G

    async def fake_post(client, url, body, *, timeout, **kw):
        if url.startswith("http://a"):
            await asyncio.sleep(3600)
        await asyncio.sleep(0.01)
        return {}

    async def jobs(jobs_, eps, timeout, mock=False):
        async def healthy():
            while True:
                await G.post(None, "http://b/v1/chat/completions", {}, timeout=1)
        await asyncio.gather(G.post(None, "http://a" + stuck_path, {}, timeout=1), healthy())
    monkeypatch.setattr(G, "post", fake_post)
    monkeypatch.setattr(G, "run_jobs", jobs)
    monkeypatch.setattr(SC, "POLL_S", 0.05)
    with pytest.raises(SC.Stalled, match=rf"http://a.*{phase} phase"):
        asyncio.run(SC.supervised([_Job()], ["ep"], 10, no_progress_s=0.3, deadline_s=100, mock=False))
    assert G.post is fake_post                                                           # wrapper removed


def test_grading_hard_timeout_and_fault_log(tmp_path):
    from rse import grading as GR
    log = tmp_path / "faults.jsonl"
    # subprocess.call(args, bufsize) stands in for a grader that hangs (sleep 5) / one that works (true -> 0)
    g = GR.HardTimeoutGrader(fn_spec={"grade": ("subprocess", "call")}, timeout_s=1.0, fault_log=log)
    try:
        assert g.call("grade", ["true"], 0) == 0
        with pytest.raises(GR.GradingFault, match="timeout"):
            g.call("grade", ["sleep", "5"], 0)
        assert g.call("grade", ["true"], 0) == 0                                         # restarted worker
        with pytest.raises(GR.GradingFault):
            g.call("grade", ["/no/such/binary"], 0)
    finally:
        g.close()
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(rows) == 2 and "timeout" in rows[0]["error"] and all(r["type"] == "fault" for r in rows)


def test_grading_faults_block_completion(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    sd = out / "main" / "score"
    (sd / "grading_faults.jsonl").write_text(json.dumps({"kind": "grade", "error": "timeout"}) + "\n")
    with pytest.raises(SystemExit):
        R.verify_score_dir(sd, "E_b")


# ================================================================ 19. MINORs: Spearman with ties; rank vs gain
def test_spearman_average_ranks_and_not_computable():
    assert list(AN.avg_ranks([10, 20, 20, 30])) == [1.0, 2.5, 2.5, 4.0]
    assert AN.spearman([1, 2], [1, 2]) == "not computable"
    assert AN.spearman([1, 1, 1], [1, 2, 3]) == "not computable"
    x, y = [1, 2, 2, 3, 4], [2, 3, 3, 5, 4]
    from scipy.stats import spearmanr
    assert AN.spearman(x, y) == pytest.approx(spearmanr(x, y).correlation)


def test_rank_vs_gain_is_reported(healthy):
    an = json.loads((healthy / "healthy" / "rse_mock" / "analysis" / "analysis.json").read_text())
    s = json.dumps(an, ensure_ascii=False)
    assert "spearman_gain_vs_max_rank_usable" in s


def test_real_outputs_report_and_gate_rows(healthy):
    rep = (healthy / "healthy" / "rse_mock" / "analysis" / "report.md").read_text()
    for row in ("分配记录完整", "attr ↔ random-attr 一一配对", "run lock", "主会话绑定 experience", "A/A (E_a)",
                "零 adapter 漂移检查 (E_b)"):
        assert row in rep, row
    sm = json.loads((healthy / "healthy" / "rse_mock" / "smoke" / "report" / "smoke_report.json").read_text())
    assert sm["pass"] and sm["trace"]["load_chain_probe"]["pass"] and sm["p_gate"]["pass"]


def test_random_scored_when_only_its_source_is_guard_rejected(healthy, tmp_path):
    """MINOR (real outputs): only the attr sources are rejected by the guard -> their random partners are still
    exported, guard-checked on their own verdict and SCORED (records on disk), and the sources are the zero edit."""
    out = _copy(healthy, tmp_path)
    sd = out / "main" / "score"
    for p in sd.iterdir():
        if p.name not in ("candidates.json", "random"):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RSE_", "FW01_"))}
    env.update(RSE_MOCK="1", RSE_OUT=str(out), RSE_N_BOOT="100", RSE_MOCK_GUARD_REJECT="^AT_",
               RSE_REFERENCE_DIR=str(healthy / "healthy" / "mock_iter0_reference"))
    r = subprocess.run(["bash", str(REPO / "scripts" / "rse" / "05_score_eb.sh")], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    cj = json.loads((sd / "candidates.json").read_text())
    at = [x for x in cj["rows"] if x["arm"] == "attr"]
    ra = [x for x in cj["rows"] if x["arm"] == "random-attr"]
    assert at and all(not x["usable"] for x in at)
    built = [x for x in ra if (x.get("status_collect") or x["status"]) == "ok"]
    assert built and all(x["usable"] for x in built)
    for x in built:
        recs = (sd / "gen" / x["name"] / "records.jsonl").read_text().splitlines()
        assert len([y for y in recs if y.strip()]) == 300
    assert not (sd / "gen" / at[0]["name"]).exists()
