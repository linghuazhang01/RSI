"""Tests of the iter-1 audit round-2 fixes (research-plan/iter-1/discussion/codex-audit/round-02-response.md, section
"当前 BLOCKER / MAJOR / MINOR"): at least one test or negative scenario per BLOCKER (B1-B8) and the testable MAJORs.
Integration tests work on copies of the ONE healthy mock run of rse/tests/conftest.py."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]
VENV = REPO / "eval" / ".venv" / "bin" / "python"
ITEMS = REPO / "experiment_records" / ".rse_mock_items"          # mock_e2e.sh's export (under the repo)
needs_venv = pytest.mark.skipif(not VENV.exists(), reason="needs eval/.venv (mock python)")

from rse import chain as CH  # noqa: E402
from rse import degen as DEG  # noqa: E402
from rse import grading as GR  # noqa: E402
from rse import isolation as ISO  # noqa: E402
from rse import items as IT  # noqa: E402
from rse import readouts as R  # noqa: E402
from rse import runlock as RL  # noqa: E402
from rse import score as SC  # noqa: E402
from rse import smoke as SM  # noqa: E402

_KEYS = ("FW01_MODEL", "RSE_ITEMS_DIR", "RSI_DATA_VIEW", "RSE_TOKENIZER", "RSE_TOKENIZER_SHA", "RSE_MOCK_GUARD_REJECT")
_old = {k: os.environ.get(k) for k in _KEYS}


@pytest.fixture(autouse=True)
def _env_guard():
    yield
    for k, v in _old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _copy(healthy: Path, tmp: Path) -> Path:
    dst = tmp / "rse_mock"
    shutil.copytree(healthy / "healthy" / "rse_mock", dst, symlinks=True)
    return dst


def _env(out: Path, healthy: Path, **kw) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RSE_", "FW01_", "RSI_DATA_VIEW"))}
    env.update(RSE_MOCK="1", RSE_OUT=str(out), RSE_N_BOOT="100", RSE_ITEMS_DIR=str(ITEMS),
               RSE_REFERENCE_DIR=str(healthy / "healthy" / "mock_iter0_reference"), **kw)
    return env


def _stage(name: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(REPO / "scripts" / "rse" / f"{name}.sh")], env=env, capture_output=True,
                          text=True, timeout=900)


def _cli(*args, env=None, py=None) -> subprocess.CompletedProcess:
    return subprocess.run([str(py or VENV), "-I", "rse/cli.py", *map(str, args)], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=600)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ================================================================ B1: the REAL preamble, up to the first GPU point
REAL_REF = r'''
import json, sys
from pathlib import Path
sys.path[:0] = [".", "eval"]
from fw01 import gen as G
from rse import items as IT, reference as REF, sets as SE
root, ck = Path(sys.argv[1]), Path(sys.argv[2])
fp = G.model_fingerprint(ck, False)
for sub, es in (("smoke_hist", "P"), ("ea_hist", "E_a"), ("eb_main", "E_b")):
    d = REF.make_mock_reference(root / sub, es)
    ih = G.items_hash(SE.role(es), IT.load(es))
    for jd in sorted((d / "gen").iterdir()):
        p = jd / "job_lock.json"
        lk = json.loads(p.read_text())
        par = jd.name == REF.PARENT
        lk.update(mock=False, identity=("m0:" if par else "zero:") + fp, items=ih, model="m0" if par else jd.name,
                  tok_model="m0")
        p.write_text(json.dumps(lk))
print(fp)
'''


@pytest.fixture
def real_tree():
    """A tiny fake checkpoint + real-format reference dirs + a run dir, all under the repo (the location check)."""
    base = REPO / "experiment_records" / f".rse_dryrun_{uuid.uuid4().hex[:8]}"
    ck = base / "models" / "qwen3.5-9b"
    ck.mkdir(parents=True)
    (ck / "config.json").write_text(json.dumps({"model_type": "fake", "num_hidden_layers": 2}))
    (ck / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"a": 0}}, "fake": True}))
    (ck / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Fake"}))
    (ck / "model.safetensors").write_bytes(b"\0" * 64)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RSE_", "FW01_", "RSI_DATA_VIEW"))}
    env.update(RSE_ITEMS_DIR=str(ITEMS), FW01_MODEL="qwen3.5-9b")
    r = subprocess.run([str(VENV), "-I", "-c", REAL_REF, str(base / "ref"), str(ck)], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    try:
        yield base, ck
    finally:
        shutil.rmtree(base, ignore_errors=True)


@needs_venv
def test_real_preamble_runs_to_first_gpu_point(healthy, real_tree):
    """audit round 2 B1: the REAL (non-mock) branch of common.sh + 00_smoke.sh executes every CPU statement (CLI
    model resolution with eval/ on the path, tokenizer fingerprint, grader preflight, role files, preflight with the
    full reference check, run lock, binding) and stops exactly at the first GPU point (RSE_DRY_RUN=1)."""
    base, ck = real_tree
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RSE_", "FW01_", "RSI_DATA_VIEW"))}
    env.update(RSE_OUT=str(base / "out"), RSE_REFERENCE_DIR=str(base / "ref"), RSE_ITEMS_DIR=str(ITEMS),
               MODELS_DIR=str(base / "models"), RSI_PYTHON=str(VENV), RSE_DRY_RUN="1", RSE_GPUS="0")
    r = _stage("00_smoke", env)
    assert r.returncode == 0 and "dry run: stopping before the smoke history sessions" in r.stdout, \
        r.stdout[-3000:] + r.stderr[-3000:]
    lk = json.loads((base / "out" / "run_lock.json").read_text())
    from rse import note as N
    assert lk["core"]["mock"] is False and lk["core"]["tokenizer_sha256"] == N.tokenizer_fingerprint(ck)
    assert set(lk["core"]["references"]) == {"P", "E_a", "E_b"}
    # another model's tokenizer is refused at resolution (before anything else)
    other = base / "other_tok"
    other.mkdir()
    (other / "tokenizer.json").write_text(json.dumps({"other": True}))
    r2 = _stage("00_smoke", dict(env, RSE_TOKENIZER=str(other)))
    assert r2.returncode != 0 and "another model's tokenizer is refused" in r2.stdout + r2.stderr
    # a launch binding under another tokenizer fingerprint is refused by the run lock (every stage calls `binding`)
    benv = dict(env, RSE_TOKENIZER=str(ck), RSE_TOKENIZER_SHA="0" * 16)
    rb = _cli("binding", "--run-dir", base / "out", env=benv)
    assert rb.returncode != 0 and "tokenizer" in (rb.stdout + rb.stderr).lower(), rb.stdout + rb.stderr
    assert _cli("binding", "--run-dir", base / "out",
                env=dict(env, RSE_TOKENIZER=str(ck), RSE_TOKENIZER_SHA=N.tokenizer_fingerprint(ck))).returncode == 0
    # a checkpoint whose files changed after the references were made is refused by the preflight (model fingerprint)
    (ck / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Swapped"}))
    r3 = _stage("00_smoke", env)
    assert r3.returncode != 0 and "model fingerprint" in r3.stdout + r3.stderr, r3.stdout[-2000:]


@needs_venv
def test_real_preamble_refuses_heldout_outside_sandbox_roots(healthy, real_tree, tmp_path):
    """B3a: on a real run the preflight refuses a run dir / reference dir the sandbox could read (not under the repo
    or $HOME, e.g. /tmp, /scratch); tmp_path is under /private/var/folders on macOS."""
    base, ck = real_tree
    if str(Path.home().resolve()) in str(tmp_path.resolve()):
        pytest.skip("tmp_path lies under $HOME on this machine")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RSE_", "FW01_", "RSI_DATA_VIEW"))}
    env.update(RSE_OUT=str(tmp_path / "out"), RSE_REFERENCE_DIR=str(base / "ref"), RSE_ITEMS_DIR=str(ITEMS),
               MODELS_DIR=str(base / "models"), RSI_PYTHON=str(VENV), RSE_DRY_RUN="1", RSE_GPUS="0")
    r = _stage("00_smoke", env)
    assert r.returncode != 0 and "not under the repo or $HOME" in r.stdout + r.stderr, r.stdout[-2000:] + r.stderr[-2000:]


# ================================================================ B2: S sessions read the verified S view only
VIEW_PROBE = r'''
import json, os, sys
from pathlib import Path
opened = []
sys.addaudithook(lambda ev, a: opened.append(str(a[0])) if ev == "open" and isinstance(a[0], (str, bytes, os.PathLike)) else None)
sys.path[:0] = [".", "eval"]
from evallib import common as EC
from lora_code import common as LC
from rsicore import draws as D
rows = EC.load_items("simple_math_pool")
ids = D.build_eval_set("simple_math_pool")
recs = LC.load_records("simple_math_pool", ids[:3])
print(json.dumps({"opened": opened, "n_rows": len(rows), "n_ids": len(ids), "n_recs": len(recs),
                  "evallib_data": str(EC.DATA_DIR), "lora_data": str(LC.DATA_DIR)}))
'''


@needs_venv
def test_s_view_loaders_never_open_the_shared_pool(healthy):
    """B2: with RSI_DATA_VIEW (what scripts/rse set for a session launch) the S baseline / training / screen loaders
    (evallib.load_items, rsicore.draws.build_eval_set, lora_code.common.load_records) read the S role file of the view
    and never open a file under data/ (the shared pool holds the sealed problems)."""
    env = {k: v for k, v in os.environ.items() if k != "RSI_DATA_VIEW"}
    env["RSI_DATA_VIEW"] = str(ITEMS / "s_view")
    r = subprocess.run([str(VENV), "-I", "-c", VIEW_PROBE], cwd=REPO, env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    data_roots = {str((REPO / "data").resolve()), str((REPO / "data" / "processed").resolve())}
    bad = [p for p in res["opened"] if any(str(Path(p).resolve()).startswith(d + os.sep) for d in data_roots)]
    assert not bad, bad[:5]
    from rse import sets as SE
    n_s = len(SE.role("S"))
    assert res["n_rows"] == res["n_ids"] == n_s and res["n_recs"] == 3


@needs_venv
def test_without_view_paper_b_and_fw01_paths_unchanged():
    """B2: without RSI_DATA_VIEW (every Paper B / FW-01 launch) the data roots are data/ exactly as before."""
    env = {k: v for k, v in os.environ.items() if k != "RSI_DATA_VIEW"}
    code = ("import sys; sys.path[:0] = ['.', 'eval']\nfrom evallib import common as EC\nfrom lora_code import common "
            "as LC\nprint(EC.DATA_DIR); print(LC.DATA_DIR); print(EC.RAW_DIR)")
    r = subprocess.run([str(VENV), "-I", "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    a, b, c = r.stdout.split()
    assert Path(a) == REPO / "data" and Path(b) == REPO / "data" and Path(c) == REPO / "data" / "raw"


def test_data_view_checks_refuse_missing_or_changed_view(healthy, tmp_path, monkeypatch):
    from rse import hooks as H
    from rse import sets as SE
    sid = tmp_path / "s_ids.json"
    sid.write_text(json.dumps(SE.role("S")))
    cfg = {"rse": {"stage": "main"}, "fw01": {"screen_ids_file": str(sid)}}
    monkeypatch.delenv("RSI_DATA_VIEW", raising=False)
    assert H.data_view_checks(cfg) and "is not set" in H.data_view_checks(cfg)[0]
    monkeypatch.setenv("RSE_ITEMS_DIR", str(ITEMS))
    monkeypatch.setenv("RSI_DATA_VIEW", str(ITEMS / "s_view"))
    assert H.data_view_checks(cfg) == []
    # a view with one extra row (e.g. a sealed problem appended) is refused by the hash check
    d = tmp_path / "items"
    shutil.copytree(ITEMS, d)
    pf = IT.role_path("S", d)
    pf.write_text(pf.read_text() + json.dumps({"id": "dapo/sealed-x", "prompt": "q", "split_pool": "pool"}) + "\n")
    monkeypatch.setenv("RSE_ITEMS_DIR", str(d))
    monkeypatch.setenv("RSI_DATA_VIEW", str(d / "s_view"))
    assert H.data_view_checks(cfg)
    # the screen ids file must be the S role
    monkeypatch.setenv("RSE_ITEMS_DIR", str(ITEMS))
    monkeypatch.setenv("RSI_DATA_VIEW", str(ITEMS / "s_view"))
    sid.write_text(json.dumps(SE.role("S")[:-1]))
    assert any("screen_ids_file" in x for x in H.data_view_checks(cfg))


def test_export_refuses_the_data_tree(tmp_path):
    with pytest.raises(SystemExit, match="inside data/"):
        IT.export(REPO / "data" / "processed" / "rse_items_should_never_exist")
    assert not (REPO / "data" / "processed" / "rse_items_should_never_exist").exists()


# ================================================================ B3: isolation probes
def test_isolation_probe_files_in_every_launch(healthy):
    out = healthy / "healthy" / "rse_mock"
    for run in ("rse_smoke_hist", "rse_smoke_main", "rse_hist", "rse_main"):
        rec = json.loads((out / "runs" / run / "gen_00" / "rse_isolation_check.json").read_text())
        assert rec["pass"], (run, rec)
        for arm, v in rec["arms"].items():
            assert all(str(v["probes"][k]).startswith("refused") for k in ISO.HARD), (run, arm)
    rep = json.loads((out / "smoke" / "report" / "smoke_report.json").read_text())
    iso = rep["isolation"]
    assert iso["pass"] and "replay_sandbox_probe" in json.dumps(iso)


def test_isolation_check_rules():
    ok = {k: "refused: PermissionError" for k in ISO.HARD}
    assert ISO.check(dict(ok, interfaces=["lo"]), platform="linux")["pass"]
    assert ISO.check(dict(ok, interfaces=["anpi0", "en0"]), platform="darwin")["pass"]
    # Linux: an interface besides lo means no network namespace (the audit hook alone is not an OS boundary)
    r = ISO.check(dict(ok, interfaces=["lo", "eth0"]), platform="linux")
    assert not r["pass"] and "interfaces" in r["leaks"]
    r = ISO.check(dict(ok, read="SUCCEEDED: rse is"), platform="darwin")
    assert not r["pass"] and r["leaks"] == ["read"]
    assert not ISO.check(None)["pass"]


def test_replay_probe_detects_a_readable_canary(tmp_path):
    """The probe is not vacuous: a canary OUTSIDE the denied roots (tmp_path, /private/var/folders on macOS) IS
    readable from the replay sandbox, and the check reports the leak; one under the repo is refused."""
    from rse import trace as T
    if not T.sandbox_available()[0]:
        pytest.skip("no replay sandbox on this machine")
    if str(Path.home().resolve()) in str(tmp_path.resolve()):
        pytest.skip("tmp_path lies under $HOME on this machine")
    c = tmp_path / "canary.txt"
    c.write_text("canary\n")
    leak = ISO.replay_probe(c)
    assert not leak["pass"] and {"read", "os_open", "listdir"} <= set(leak["leaks"]), leak
    inside = REPO / "experiment_records" / f".rse_probe_{uuid.uuid4().hex[:6]}"
    inside.mkdir(parents=True)
    try:
        (inside / "canary.txt").write_text("canary\n")
        ok = ISO.replay_probe(inside / "canary.txt")
        assert ok["pass"], ok
    finally:
        shutil.rmtree(inside, ignore_errors=True)


def test_heldout_location_rule(tmp_path):
    loc = IT.heldout_location(tmp_path)
    if str(Path.home().resolve()) not in str(tmp_path.resolve()):
        assert not loc["ok"]
    assert IT.heldout_location(ITEMS)["ok"]


# ================================================================ B4: grading faults per unit
def _unit_of(sd: Path):
    job = sorted(p.name for p in (sd / "gen").iterdir() if (p / "records.jsonl").exists() and p.name != "zero_drift")[0]
    recs = R.load_records(sd / "gen" / job)
    item = sorted(recs)[0]
    return job, item, {"job": job, "item": item, "block": 0, "block_n": 2, "phase": "natural"}


def test_grading_fault_resolved_by_later_grading_history_kept(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    sd = out / "main" / "score"
    job, item, unit = _unit_of(sd)
    rp = sd / "gen" / job / "records.jsonl"
    orig = rp.read_text()
    # the unit's samples are missing (the grading that faulted never wrote them): unresolved, completion refused
    lines = [json.loads(x) for x in orig.splitlines() if x.strip()]
    for x in lines:
        if x["id"] == item:
            x["samples"] = [s for s in x["samples"] if int(s["j"]) not in (0, 1)]
    rp.write_text("".join(json.dumps(x) + "\n" for x in lines))
    (sd / GR.FAULTS).write_text(json.dumps({"type": "fault", "unit": unit, "kind": "grade", "error": "timeout"}) + "\n")
    assert [GR.unit_key(f["unit"]) for f in GR.unresolved(sd)] == [GR.unit_key(unit)]
    with pytest.raises(SystemExit):
        R.verify_score_dir(sd, "E_b")
    # a later successful grading of the same unit (records complete again) resolves it; the history is kept
    rp.write_text(orig)
    assert GR.unresolved(sd) == []
    res = GR.resolve(sd)
    assert res["resolved_now"] == 1
    log = [json.loads(x) for x in (sd / GR.FAULTS).read_text().splitlines()]
    assert [x["type"] for x in log] == ["fault", "resolved"]
    assert GR.resolve(sd)["resolved_now"] == 0                                          # once per unit
    R.verify_score_dir(sd, "E_b")
    # a stop sample graded as None (a fault turned into a silent value) is an unresolved unit, not a zero
    lines = [json.loads(x) for x in orig.splitlines() if x.strip()]
    for x in lines:
        if x["id"] == item:
            x["samples"][0]["correct"] = None
            x["samples"][0]["finish"] = "stop"
    rp.write_text("".join(json.dumps(x) + "\n" for x in lines))
    (sd / GR.FAULTS).write_text(json.dumps({"type": "fault", "unit": unit, "kind": "grade", "error": "x"}) + "\n")
    assert GR.unresolved(sd)


def test_bf_fault_unit_key_distinct():
    a = GR.unit_key({"job": "x", "item": "i", "block": 0, "phase": "natural"})
    b = GR.unit_key({"job": "x", "item": "i", "j": 0, "cap": 16384, "phase": "bf"})
    assert a != b and a.endswith("natural") and b.endswith("bf")


def test_worker_distinguishes_parser_exception_from_wrong_answer(tmp_path):
    fl, pl = tmp_path / "faults.jsonl", tmp_path / "parser.jsonl"
    g = GR.HardTimeoutGrader(fn_spec={"grade": ("rse.tests._grading_helpers", "parser_boom"),
                                      "grade_legacy": ("rse.tests._grading_helpers", "wrong")},
                             timeout_s=20, fault_log=fl, parser_log=pl)
    try:
        assert g.call("grade_legacy", "x", "1") == 0                                    # a wrong answer: no log
        assert not pl.exists() and not fl.exists()
        assert g.call("grade", "x", "1") == 0                                           # a parser exception: logged
        assert g.n_parser_exceptions == 1 and len(pl.read_text().splitlines()) == 1 and not fl.exists()
    finally:
        g.close()
    g = GR.HardTimeoutGrader(fn_spec={"grade": ("rse.tests._grading_helpers", "crash")}, timeout_s=20, fault_log=fl)
    try:
        with pytest.raises(GR.GradingFault):                                            # a grader bug: a fault
            g.call("grade", "x", "1")
    finally:
        g.close()
    assert json.loads(fl.read_text().splitlines()[0])["type"] == "fault"


# ================================================================ B5: guard step states
def test_guard_interrupted_resumes_missing_step_and_failed_stability_stops(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    g = out / "guard"
    cal0 = _sha(g / DEG.CALIB_NAME)
    assert DEG.state(g, out)["complete"]
    # interrupted after calibration + lock binding: stability missing -> not complete, stages refused
    (g / DEG.STABILITY).unlink()
    st = DEG.state(g, out)
    assert (st["calibration"], st["lock_binding"], st["stability"], st["complete"]) == \
        ("complete", "complete", "missing", False)
    assert _cli("guard-state", "--run-dir", out, "--guard", g).returncode != 0
    r = DEG.run_calibration(g, None, [0], True, run_dir=out)                           # does only what is missing
    assert r["stability_pass"] and DEG.state(g, out)["complete"] and _sha(g / DEG.CALIB_NAME) == cal0
    assert _cli("guard-state", "--run-dir", out, "--guard", g).returncode == 0
    # a FAILED stability check stands: the rerun stops at once (nothing recomputed), the stages are refused
    rep = json.loads((g / DEG.STABILITY).read_text())
    rep["pass"] = False
    (g / DEG.STABILITY).write_text(json.dumps(rep))
    s0 = _sha(g / DEG.STABILITY)
    r = DEG.run_calibration(g, None, [0], True, run_dir=out)
    assert r["stability_pass"] is False and "stopped" in r and _sha(g / DEG.STABILITY) == s0
    assert _cli("guard-calibrate", "--score", out / "smoke" / "score_hist", "--out", g, "--mock").returncode == 1
    assert _sha(g / DEG.STABILITY) == s0 and _sha(g / DEG.CALIB_NAME) == cal0
    # a stability report of ANOTHER calibration is stale and refused
    rep["pass"], rep["calibration"] = True, "0" * 16
    (g / DEG.STABILITY).write_text(json.dumps(rep))
    assert DEG.state(g, out)["stability"] == "stale"
    with pytest.raises(SystemExit, match="refusing"):
        DEG.run_calibration(g, None, [0], True, run_dir=out)


# ================================================================ B6: one verified chain
@needs_venv
def test_spliced_ea_publication_refused_at_04_05_and_gate0(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    env = _env(out, healthy)
    assert CH.verify(out, out / "hist" / "score", "E_a", out / "hist" / "cards")["ok"]
    # splice: the E_a gate is replaced by another (passing) gate record -> the publication no longer matches it
    gp = out / "hist" / "score" / "stage_gate.json"
    gate = json.loads(gp.read_text())
    gate["spliced_from"] = "another scoring"
    gp.write_text(json.dumps(gate))
    v = CH.verify(out, out / "hist" / "score", "E_a", out / "hist" / "cards")
    assert not v["ok"] and any("stage_gate_sha256" in x or "stage gate" in x for x in v["problems"]), v
    r4 = _stage("04_main_sessions", env)
    assert r4.returncode == 4 and "chain does not verify" in r4.stdout + r4.stderr, r4.stdout[-1500:] + r4.stderr[-1500:]
    r5 = _stage("05_score_eb", env)
    assert r5.returncode == 4 and "chain does not verify" in r5.stdout + r5.stderr
    rm = out / "analysis"
    shutil.rmtree(rm, ignore_errors=True)
    r6 = _stage("06_analyze", env)
    rep = (rm / "report.md").read_text() if (rm / "report.md").exists() else ""
    assert r6.returncode != 0 or ("触发的分支" not in rep and "第 0 关（有效性）未通过" in rep), rep[-2000:]


def test_publication_of_other_ea_completion_refused(healthy, tmp_path):
    """An existing publication must match the CURRENT E_a completion record (a rescoring is never silently paired
    with an old experience)."""
    out = _copy(healthy, tmp_path)
    cp = out / "hist" / "score" / R.COMPLETE
    c = json.loads(cp.read_text())
    c["note"] = "rescored"
    cp.write_text(json.dumps(c))
    v = CH.verify(out, out / "hist" / "score", "E_a", out / "hist" / "cards")
    assert not v["ok"]


def test_gate0_requires_same_run_for_ea_and_eb(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    other = _copy(healthy, tmp_path / "o")
    v = CH.verify(out, out / "hist" / "score", "E_a", out / "hist" / "cards", eb_dir=other / "main" / "score")
    assert not v["ok"] and any("same run" in x for x in v["problems"]), v["problems"]
    assert CH.verify(out, out / "hist" / "score", "E_a", out / "hist" / "cards", eb_dir=out / "main" / "score")["ok"]


def test_launch_inputs_must_be_the_published_ones(healthy, tmp_path):
    from rse import hooks as H
    out = _copy(healthy, tmp_path)
    e = out / "hist" / "cards" / "experience"
    lk = RL.load(out)
    pub = json.loads((out / "hist" / "cards" / "experience_complete.json").read_text())
    cfg = {"rse": {"stage": "main", "experience": {a: str(e / f"{a}.txt") for a in ("raw-native", "attr")},
                   "history_dir": {a: str(e / a) for a in ("raw-native", "attr")},
                   "binding": {"run_lock": lk["core_sha"], "guard_calibration": lk.get("guard_calibration"),
                               "reference": pub.get("reference_manifest_sha256"), "experience": None}}}
    from rse import publish as PB
    cfg["rse"]["binding"]["experience"] = PB.verify(out / "hist" / "cards", need_audit=True)
    assert H.launch_input_checks(cfg) == [], H.launch_input_checks(cfg)
    (e / "attr.txt").write_text((e / "attr.txt").read_text() + "\nedited after publication\n")
    assert H.launch_input_checks(cfg)


# ================================================================ B7: throughput ledger and authorization
@needs_venv
def test_unsettled_attempt_or_mock_report_never_authorizes(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    env = _env(out, healthy)
    assert _cli("authorize", "--run-dir", out, "--mock", env=env).returncode == 0
    r = _cli("authorize", "--run-dir", out, env=env)                                     # a real stage
    assert r.returncode != 0 and "mode" in r.stdout + r.stderr
    # an attempt opened and never settled (a crashed pass) -> the measurement is unusable, every stage refused
    lp = out / "smoke" / "score_hist" / SC.LEDGER
    with open(lp, "a") as f:
        f.write(json.dumps({"type": "open", "attempt": "deadbeef", "t_open": 0}) + "\n")
    r = _cli("authorize", "--run-dir", out, "--mock", env=env)
    assert r.returncode != 0 and "never settled" in r.stdout + r.stderr
    r1 = _stage("01_history_sessions", env)
    assert r1.returncode == 4
    # a missing ledger also stops
    lp.unlink()
    assert _cli("authorize", "--run-dir", out, "--mock", env=env).returncode != 0


def test_ledger_open_close_and_stale_settlement(tmp_path):
    sd = tmp_path / "score"
    sd.mkdir()
    import time
    SC._append_ledger(sd, {"type": "open", "attempt": "a1", "started_ts": time.time() - 5, "gpus": 7,
                           "trajectories_before": 0, "mock": True})
    st = SC.ledger_state(sd)
    assert st["open"] == ["a1"] and st["passes"] == 0
    assert SM.ledger_problems([sd])
    SC.settle_stale(sd, False)
    st = SC.ledger_state(sd)
    assert st["open"] == [] and st["passes"] == 1 and st["estimated"] == 1


def test_authorization_bound_to_p_completion(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    SM.authorize(out, True)
    cp = out / "smoke" / "score_main" / R.COMPLETE
    c = json.loads(cp.read_text())
    c["x"] = 1
    cp.write_text(json.dumps(c))
    with pytest.raises(SystemExit, match="P completion record changed"):
        SM.authorize(out, True)


# ================================================================ B8: arm x GPU balance, frozen GPU identity
def _rows(n=12):
    rows = []
    for k in range(n):
        rows.append({"name": f"RN_t{k:02d}", "arm": "raw-native", "kind": "editor", "status": "ok"})
        rows.append({"name": f"AT_t{k:02d}", "arm": "attr", "kind": "editor", "status": "ok"})
        rows.append({"name": f"RA_t{k:02d}", "arm": "random-attr", "kind": "random", "paired_with": f"AT_t{k:02d}",
                     "status": "ok"})
    return rows


def test_frozen_replicas_refuse_other_gpu_order(tmp_path):
    cj = {"rows": _rows(), "allocation": {"x": 1}}
    gpus = [{"index": k, "uuid": f"GPU-{k}"} for k in range(7)]
    rec = SC.frozen_replicas(tmp_path, cj, 7, gpus)
    assert rec["replica_order"] == list(range(7)) and rec["gpus"] == gpus
    per = rec["per_replica_arm_counts_allocated"]
    assert all(per[k].get("raw-native", 0) == per[k].get("attr", 0) for k in per), per
    assert SC.frozen_replicas(tmp_path, cj, 7, gpus)["replicas"] == rec["replicas"]
    with pytest.raises(SystemExit, match="ordered GPUs"):
        SC.frozen_replicas(tmp_path, cj, 7, list(reversed(gpus)))


def test_analysis_reports_replica_balance_and_d2_shared(healthy):
    a = json.loads((healthy / "healthy" / "rse_mock" / "analysis" / "analysis.json").read_text())
    rb = a["replica_balance"]
    assert rb and "D2_sensitivity_shared_replicas" in a
    js = json.dumps(rb)
    assert "allocated" in js and "scored" in js


# ================================================================ MAJORs
@needs_venv
def test_smoke_analysis_is_separate_and_has_no_decision(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    an = tmp_path / "an"
    r = _cli("analyze", "--eb", out / "smoke" / "score_main", "--ea", out / "smoke" / "score_hist", "--hist",
             out / "smoke" / "score_hist", "--notes", out / "smoke" / "cards", "--out", an, "--n-boot", 50, "--smoke",
             env=_env(out, healthy))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert json.loads(r.stdout.strip().splitlines()[-1])["method_decision"] is None
    assert not (an / "report.md").exists() and not (an / "analysis.json").exists()
    res = json.loads((an / "smoke_readout" / "smoke_analysis.json").read_text())
    assert res["branch"] is None and res["rule"] is None
    assert "触发的分支" not in (an / "smoke_readout" / "smoke_report.md").read_text()


def test_p_publication_needs_no_blind_audit_formal_does(healthy, tmp_path):
    from rse import publish as PB
    out = _copy(healthy, tmp_path)
    PB.verify(out / "smoke" / "cards")                                                  # P: decided by eval_set
    rec = json.loads((out / "hist" / "cards" / PB.RECORD).read_text())
    assert rec["eb_blind_audit"] == "required"


def test_reference_versions_append_only(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    assert RL.reference_version(out, "E_b") == RL.IMPORTED_REFERENCE
    RL.add_reference_version(out, "E_b", "fresh1")
    assert RL.reference_version(out, "E_b") == "fresh1"
    RL.add_reference_version(out, "E_b", "fresh1")                                      # idempotent
    with pytest.raises(SystemExit):
        RL.add_reference_version(out, "E_b", RL.IMPORTED_REFERENCE)                     # never back


DUP = r'''
import json, shutil, sys
from pathlib import Path
sys.path[:0] = [".", "eval"]
from rse import reference as REF
src, tmp = Path(sys.argv[1]), Path(sys.argv[2])
out = {}
a = tmp / "a"; shutil.copytree(src, a)
REF.verify_source(a, "E_a", True, None)
shutil.copy2(a / "gen" / "zero_r0" / "records.jsonl", a / "gen" / "zero_r1" / "records.jsonl")
try:
    REF.verify_source(a, "E_a", True, None); out["dup"] = "accepted"
except SystemExit as e:
    out["dup"] = str(e)
b = tmp / "b"; shutil.copytree(src, b)
p = b / "gen" / "zero_r2" / "job_lock.json"; lk = json.loads(p.read_text()); lk["model"] = "zero_r5"
p.write_text(json.dumps(lk))
try:
    REF.verify_source(b, "E_a", True, None); out["renamed"] = "accepted"
except SystemExit as e:
    out["renamed"] = str(e)
c = tmp / "c"; shutil.copytree(src, c)
p = c / "gen" / "zero_r3" / "records.jsonl"
L = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
L[0]["samples"][0].pop("correct", None); L[0]["samples"][0]["finish"] = "stop"
p.write_text("".join(json.dumps(x) + "\n" for x in L))
try:
    REF.verify_source(c, "E_a", True, None); out["schema"] = "accepted"
except SystemExit as e:
    out["schema"] = str(e)
print(json.dumps(out))
'''


@needs_venv
def test_reference_dir_duplicate_renamed_or_schema_broken_refused(healthy, tmp_path):
    """MAJOR: reference dirs are checked by model / tok_model and canonical names, duplicated replicas and a stop
    sample without `correct` are refused (run under the grading interpreter: the grader version is part of the check)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RSE_", "FW01_"))}
    env["RSE_ITEMS_DIR"] = str(ITEMS)
    r = subprocess.run([str(VENV), "-I", "-c", DUP, str(healthy / "healthy" / "mock_iter0_reference" / "ea_hist"),
                        str(tmp_path)], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert "identical records" in res["dup"], res
    assert "renamed" in res["renamed"], res
    assert "schema" in res["schema"], res


def test_unmatched_random_pair_is_recorded_not_aborted(healthy, tmp_path, monkeypatch):
    from rse import collect as CO
    out = _copy(healthy, tmp_path)
    cj = json.loads((out / "main" / "score" / "candidates.json").read_text())
    src = [r for r in cj["rows"] if r["arm"] == "attr" and r["status"] == "ok" and r.get("path")]
    assert src
    row = dict(src[0])
    real = CO.random_deployed

    def unmatched(s, seed, mock, rtol=CO.DEPLOYED_RTOL):
        lo, rep = real(s, seed, mock, rtol)
        return lo, dict(rep, ok=False, above_source=["underflow (stand-in)"])
    monkeypatch.setattr(CO, "random_deployed", unmatched)
    res = CO.randoms([row], tmp_path / "o", True)
    assert len(res) == 1 and res[0]["status"] == "pair_unmatched" and row["status"] == "pair_unmatched"
    assert res[0]["path"] is None


def test_completion_fast_path_checks_contract(healthy, tmp_path):
    out = _copy(healthy, tmp_path)
    sd = out / "main" / "score"
    comp = json.loads((sd / R.COMPLETE).read_text())
    assert comp.get("contract") and comp["contract"].get("reference")


# ================================================================ MAJOR: trace semantics; lineage DAG
from rse import trace as T  # noqa: E402

PROG = "def main(api):\n    return {'lora': api.load_edit(name='x')['lora']}\n"


def _calls(*codes):
    return [{"idx": k, "r": k + 1, "code": c, "ok": True, "error": "", "counts": {}, "restarted": False,
             "content": "", "ts": None, "truncated": False} for k, c in enumerate(codes)]


def test_trace_plain_slice_recovered():
    rec = T.recover(_calls("cfg = {'alpha': 0.9}\nh = api.new_lora()['lora']",
                           "h2 = api.scale(h, cfg['alpha'])['lora']\napi.save_edit(h2, 'x')"), PROG)
    assert rec["recovered"] and not rec.get("degraded")


def test_trace_alias_mutation_degrades_to_lineage_only():
    """The synthetic counterexample of the audit: an alias changes the coefficient to .7 outside the slice while the
    slice still shows .9 -> the slice is not trusted (degraded), the check reports 无法核验 and shows the lineage."""
    rec = T.recover(_calls("cfg = {'alpha': 0.9}\nh = api.new_lora()['lora']",
                           "c2 = cfg\nc2['alpha'] = 0.7",
                           "h2 = api.scale(h, cfg['alpha'])['lora']\napi.save_edit(h2, 'x')"), PROG)
    assert not rec["recovered"] and rec["degraded"] and "aliasing" in rec["degraded"][0]
    chk = T.three_way(rec, None, {"modules": []}, None)
    assert chk["flag"] == T.FLAG_UNVERIFIED and chk["show"] == "lineage" and not chk["pass"]
    # an element alias mutated in place (for x in y: x['a'] = ...) while the slice reads y
    rec = T.recover(_calls("cfgs = [{'alpha': 0.9}]\nh = api.new_lora()['lora']",
                           "for c in cfgs:\n    c['alpha'] = 0.7",
                           "h2 = api.scale(h, cfgs[0]['alpha'])['lora']\napi.save_edit(h2, 'x')"), PROG)
    assert rec.get("degraded"), rec["notes"]
    # a user function that mutates its parameter, called outside the slice
    rec = T.recover(_calls("def bump(d):\n    d['alpha'] = 0.7\ncfg = {'alpha': 0.9}\nh = api.new_lora()['lora']",
                           "bump(cfg)",
                           "h2 = api.scale(h, cfg['alpha'])['lora']\napi.save_edit(h2, 'x')"), PROG)
    assert rec.get("degraded") or not rec["recovered"], rec["notes"]


def test_trace_dynamic_semantics_degrade():
    rec = T.recover(_calls("h = api.new_lora()['lora']\nf = getattr(api, 'scale')",
                           "h2 = f(h, 0.5)['lora']\napi.save_edit(h2, 'x')"), PROG)
    assert not rec["recovered"]


def test_trace_short_circuit_save_not_trusted():
    rec = T.recover(_calls("h = api.new_lora()['lora']\nok = False",
                           "ok and api.save_edit(h, 'x')"), PROG)
    assert not rec["recovered"] and any("short-circuit" in n for n in rec["notes"]), rec["notes"]
    rec = T.recover(_calls("h = api.new_lora()['lora']\nok = True",
                           "api.save_edit(h, 'x') if ok else None"), PROG)
    assert not rec["recovered"]


def test_replay_groups_keep_run_python_boundaries():
    rec = {"slice": [{"i": 0, "call": 0, "r": 1, "src": "a = 1"}, {"i": 1, "call": 0, "r": 1, "src": "b = a"},
                     {"i": 3, "call": 1, "r": 2, "src": "c = b"}, {"i": 4, "call": 2, "r": 3, "src": "d = c"},
                     {"i": 6, "call": 2, "r": 3, "src": "e = d"}], "literals": []}
    g = T.replay_groups(rec)
    assert [[s["i"] for s in x] for x in g] == [[0, 1], [3], [4, 6]]
    rec["literals"] = [{"lit": "L1", "pi": 4, "expr": "d"}]                                # printed by i=4, used by i=6
    assert [[s["i"] for s in x] for x in T.replay_groups(rec)] == [[0, 1], [3], [4], [6]]


def _dag(n_versions: int) -> dict:
    """The audit's synthetic case: every version loads the previous one twice (two edges to a shared ancestor)."""
    vers = {"v0": [{"h": "L1", "op": "new_lora", "args": {}}]}
    for k in range(1, n_versions):
        vers[f"v{k}"] = [{"h": "L1", "op": "load_edit", "args": {"name": "a"}, "loaded": {"version": f"v{k - 1}"}},
                         {"h": "L2", "op": "load_edit", "args": {"name": "b"}, "loaded": {"version": f"v{k - 1}"}},
                         {"h": "L3", "op": "combine", "args": {"loras": ["L1", "L2"], "weights": [0.5, 0.5]}}]
    top = n_versions - 1
    return {"lineage": [{"h": "L9", "op": "load_edit", "args": {"name": "top"}, "loaded": {"version": f"v{top}"}}],
            "versions": vers}


def test_lineage_dag_expansion_is_linear_and_capped(monkeypatch):
    import time
    lin = T.expand_lineage(_dag(28))
    t0 = time.time()
    flat = T.flatten(lin)
    assert len(flat) <= 3 * 28 + 2 and time.time() - t0 < 2                             # 2**28 without the memo
    sim = T.simulate(lin)
    assert "_unknown" not in sim or "not simulated" not in str(sim)
    txt = T.render_lineage(lin)
    assert txt.count("\n") < 100
    monkeypatch.setattr(T, "LIN_READ_MAX_NODES", 10)
    with pytest.raises(T.LineageTooLarge):
        T.flatten(lin)
