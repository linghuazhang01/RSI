"""iter-2 v3 LiveCodeBench grader robustness (rse.lcb.grade, eval/sandbox/inside_grade.py), CPU only.

Real code paths, no mocks of the grader: programs are executed by the vendored lcb_runner in the local sandbox
backend (or in check_correctness forked from the test process); Docker is replaced by a fake `docker` executable on
PATH (it records its arguments and sleeps on `rm`), never by patching grade.py. Covered: harness faults are faults and
program failures are the official verdicts (SystemExit, os._exit, -5 conversion, untransportable result), fd 0 reads
EOF, no pipe fd leak, a fresh working dir per program and a wiped scratch dir, 0 tests / length mismatch / short result
are faults, in-pass fault retry on a fresh worker, isolated re-run of a time-limit verdict (and its flip count), the
shared / exclusive gate, docker rm off the event loop, the docker command, PYTHONHASHSEED effective, worker stderr in
the fault, cache key and truncated-log tolerance, identity and make_grader guards."""
from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.lcb import config as L  # noqa: E402
from rse.lcb import grade as LG  # noqa: E402

need_runner = pytest.mark.skipif(not (L.LCB_RUNNER / "lcb_runner").exists(), reason="lcb_runner missing")
STDIN = {"inputs": ["1 2\n", "3 4\n"], "outputs": ["3\n", "7\n"], "fn_name": None}
FUNC = {"inputs": ["[1, 2, 3]", "[5]"], "outputs": ["6", "5"], "fn_name": "total"}
ADD = "a, b = map(int, input().split())\nprint(a + b)\n"


@pytest.fixture(autouse=True)
def _runner_on_path():
    p = str(L.LCB_RUNNER)
    if p not in sys.path:
        sys.path.insert(0, p)
    yield


def _cc(tests: dict, code: str, timeout: int = 2, workdir=None):
    return LG.check_correctness({"input_output": json.dumps(tests)}, code, timeout, n=len(tests["inputs"]),
                                workdir=workdir)


def _grade(g, code, tests, **kw):
    return g.run_sync(lambda: g.grade_program(code, "t", tests=tests, **kw))


# ---------------------------------------------------------------- check_correctness: harness vs program
@need_runner
def test_harness_input_parse_failure_is_fault_not_wrong():
    with pytest.raises(LG.HarnessFault, match="run_test raised"):
        LG.check_correctness({"input_output": "not json"}, "print(1)", 2, n=1)


@need_runner
def test_setup_failure_before_program_is_fault(tmp_path):
    with pytest.raises(LG.HarnessFault, match="setup failed"):    # the working dir cannot be entered
        _cc(STDIN, ADD, workdir=str(tmp_path / "does-not-exist"))


@need_runner
def test_program_exits_are_official_verdicts_not_faults():
    sysexit = "class Solution:\n    def total(self, xs):\n        raise SystemExit(3)\n"
    res, meta = _cc(FUNC, sysexit)
    assert res == [-1, -1] and meta["error_code"] == -1             # official: process ended, all tests -1
    res, meta = _cc(STDIN, "import os\nos._exit(0)\n")
    assert res == [-1, -1] and "ended" in meta["error_message"]
    res, meta = _cc(STDIN, ADD)
    assert res == [True, True]


@need_runner
def test_empty_ndarray_result_is_verdict_minus5_not_fault():
    prog = "import numpy as np\nclass Solution:\n    def total(self, xs):\n        return np.array([])\n"
    res, meta = _cc({"inputs": ["[1]"], "outputs": ["[]"], "fn_name": "total"}, prog)
    assert res == [-5] and meta["error_code"] == -5
    assert LG.summarize(res, meta, 1, n_tests=1)["error_code"] == -5


@need_runner
def test_untransportable_result_is_minus1_not_fault():
    prog = ("class W:\n    def __bool__(self):\n        return True\n"
            "class X:\n    def __eq__(self, o):\n        return W()\n"
            "class Solution:\n    def total(self, xs):\n        return X()\n")
    res, meta = _cc(FUNC, prog)
    assert res == [-1, -1] and meta["error_code"] == -1


@need_runner
def test_fd0_reads_eof_not_tle():
    t0 = time.time()
    res, meta = _cc({"inputs": ["5\n"], "outputs": ["5\n"], "fn_name": None},
                    "import os\nprint(len(os.read(0, 10)))\n", timeout=3)
    assert res == [-2] and time.time() - t0 < 2.5                 # empty read -> wrong answer, not a 3 s TLE


@need_runner
def test_no_pipe_fd_leak():
    fd_dir = "/dev/fd" if os.path.isdir("/dev/fd") else f"/proc/{os.getpid()}/fd"
    _cc(STDIN, ADD)
    before = len(os.listdir(fd_dir))
    for _ in range(15):
        _cc(STDIN, ADD)
    assert len(os.listdir(fd_dir)) <= before + 1


@need_runner
def test_workdir_is_the_programs_cwd(tmp_path):
    wd = tmp_path / "w"
    wd.mkdir()
    res, _ = _cc({"inputs": ["\n"], "outputs": ["ok\n"], "fn_name": None},
                 "import os, tempfile\nopen('probe.txt', 'w').write(os.environ['TMPDIR'] + '|' + tempfile.gettempdir())"
                 "\nprint('ok')\n", workdir=str(wd))
    assert res == [True] and (wd / "probe.txt").read_text() == f"{wd}|{wd}"


def test_summary_short_result_is_fault_and_malformed_tests():
    assert LG.summarize([True, True], {}, 1, n_tests=2) is None
    with pytest.raises(LG.HarnessFault, match="covers 1 of 2"):
        LG.summarize([True], {}, 1, n_tests=2)
    assert LG.summarize([True, -2], {"error_code": -2}, 1, n_tests=3)["error_code"] == -2
    with pytest.raises(LG.HarnessFault):
        LG.check_tests({"inputs": [], "outputs": []})
    with pytest.raises(LG.HarnessFault):
        LG.check_tests({"inputs": ["1"], "outputs": []})
    with pytest.raises(ValueError, match="0 tests"):
        LG.tests_from_row({"public_test_cases": "[]", "private_test_cases": "[]", "metadata": "{}"})


# ---------------------------------------------------------------- local grader: isolation, faults, retries
@need_runner
def test_no_state_between_programs_in_one_worker(tmp_path):
    g = LG.LcbGrader("local", index={}, procs=1, timeout_retry=False)
    one = {"inputs": ["\n"], "outputs": ["w\n"], "fn_name": None}
    chk = {"inputs": ["\n"], "outputs": ["no no\n"], "fn_name": None}
    writer = ("import os\nopen('state.txt', 'w').write('x')\n"
              "open(os.path.join(os.environ['HOME'], 'leak.txt'), 'w').write('x')\nprint('w')\n")
    reader = ("import os\nprint('yes' if os.path.exists('state.txt') else 'no', "
              "'yes' if os.path.exists(os.path.join(os.environ['HOME'], 'leak.txt')) else 'no')\n")

    async def go():
        a = await g.grade_program(writer, "t", tests=one)
        b = await g.grade_program(reader, "t", tests=chk)
        return a, b
    a, b = g.run_sync(go)
    assert a["passed"] == 1 and b["passed"] == 1, b                  # the same worker, nothing carried over


@need_runner
def test_zero_tests_and_mismatch_are_faults_not_wrong():
    g = LG.LcbGrader("local", index={}, procs=1, fault_retries=0)
    with pytest.raises(LG.GradingFault, match="malformed tests"):
        _grade(g, "print(1)", {"inputs": [], "outputs": [], "fn_name": None})
    with pytest.raises(LG.GradingFault, match="malformed tests"):
        _grade(g, "print(1)", {"inputs": ["1"], "outputs": [], "fn_name": None})
    assert g.n_faults == 2 and g.n_executed == 0


class _FlakyFirstStart(LG.LcbGrader):
    """The first worker start runs a process that writes to stderr and exits (a sandbox that failed to start);
    every later start is the real worker. Exercises the real _run / restart / retry path."""
    starts = 0

    def command(self, name, scratch=None):
        type(self).starts += 1
        if type(self).starts == 1:
            return [sys.executable, "-c", "import sys; sys.stderr.write('permission denied: /data/lcb'); sys.exit(1)"]
        return super().command(name, scratch)


@need_runner
def test_transient_fault_retried_in_pass_on_fresh_worker():
    _FlakyFirstStart.starts = 0
    g = _FlakyFirstStart("local", index={}, procs=1)
    r = _grade(g, ADD, STDIN)
    assert r["passed"] == 1 and r["attempts"] == 2 and g.n_fault_retries == 1 and g.n_faults == 0


@need_runner
def test_persistent_fault_carries_worker_stderr():
    class Bad(LG.LcbGrader):
        def command(self, name, scratch=None):
            return [sys.executable, "-c", "import sys; sys.stderr.write('docker: permission denied'); sys.exit(1)"]
    g = Bad("local", index={}, procs=1, fault_retries=1)
    with pytest.raises(LG.GradingFault, match="permission denied"):
        _grade(g, ADD, STDIN)
    assert g.n_faults == 1 and g.n_fault_retries == 1


@need_runner
def test_timeout_verdict_rerun_isolated_and_flip_counted(tmp_path):
    marker = tmp_path / "first_run_done"
    prog = (f"import os\nm = {str(marker)!r}\n"
            "if not os.path.exists(m):\n    open(m, 'w').write('x')\n    while True:\n        pass\n"
            "a, b = map(int, input().split())\nprint(a + b)\n")
    g = LG.LcbGrader("local", index={}, procs=2, timeout_s=1)
    log = tmp_path / LG.LOG_NAME
    r = _grade(g, prog, STDIN)
    assert r["passed"] == 1 and r["tle_retry"]["first"]["error_code"] == -3
    assert r["tle_retry"]["flipped"] and r["tle_retry"]["passed_changed"] and r["tle_retry"]["isolated"]
    assert g.n_timeout_retries == 1 and g.n_timeout_flips == 1 and g.n_executed == 1
    loop = _grade(g, "while True:\n    pass\n", STDIN)                 # a real TLE stays TLE after the re-run
    assert loop["passed"] == 0 and loop["fail"]["error_code"] == -3 and not loop["tle_retry"]["flipped"]
    log.write_text(json.dumps({"executed": True, "passed": 1, "tle_retry": r["tle_retry"]}) + "\n" +
                   json.dumps({"executed": True, "passed": 0, "tle_retry": loop["tle_retry"]}) + "\n{\"trunc")
    assert LG.retry_report(log) == {"timeout_retried": 2, "verdict_changed": 1, "passed_changed": 1, "to_pass": 1}


def test_gate_exclusive_waits_for_idle_pool_and_blocks_new_runs():
    async def go():
        gate, order = LG._Gate(), []
        await gate.acquire(False)                                    # a program is running

        async def excl():
            await gate.acquire(True)
            order.append("excl-start")
            await asyncio.sleep(0.05)
            order.append("excl-end")
            await gate.release(True)

        async def shared_late():
            await asyncio.sleep(0.01)
            await gate.acquire(False)
            order.append("shared-late")
            await gate.release(False)
        t1, t2 = asyncio.ensure_future(excl()), asyncio.ensure_future(shared_late())
        await asyncio.sleep(0.03)
        assert order == []                                           # exclusive waits; the late run is held back
        order.append("first-done")
        await gate.release(False)
        await asyncio.gather(t1, t2)
        return order
    assert asyncio.run(go()) == ["first-done", "excl-start", "excl-end", "shared-late"]


@need_runner
def test_hash_seed_is_effective_in_the_worker():
    want = subprocess.run([sys.executable, "-c", "print(hash('rse-lcb'))"], capture_output=True, text=True,
                          env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}).stdout
    g = LG.LcbGrader("local", index={}, procs=1, timeout_retry=False)
    r = _grade(g, "print(hash('rse-lcb'))\n", {"inputs": ["\n"], "outputs": [want], "fn_name": None})
    assert r["passed"] == 1
    assert "-I" not in g.command("x") and "-s" in g.command("x")


# ---------------------------------------------------------------- fake docker layer
@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "docker_calls.txt"
    tu = L.LCB_RUNNER / "lcb_runner" / "evaluation" / "testing_util.py"
    import hashlib
    sha = hashlib.sha256(tu.read_bytes()).hexdigest()[:16] if tu.exists() else "none"
    sh = bindir / "docker"
    sh.write_text("#!/bin/sh\n"
                  f"echo \"$@\" >> {log}\n"
                  "case \"$1\" in\n"
                  "  rm) sleep 1 ;;\n"
                  "  image) echo sha256:feedface ;;\n"
                  f"  run) echo ${{FAKE_TU_SHA:-{sha}}} ;;\n"
                  "esac\n")
    sh.chmod(sh.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    return log


def test_docker_rm_does_not_block_the_event_loop(fake_docker):
    g = LG.LcbGrader("docker", index={}, procs=1)

    async def go():
        ticks = 0
        stop = False

        async def ticker():
            nonlocal ticks
            while not stop:
                ticks += 1
                await asyncio.sleep(0.05)
        t = asyncio.ensure_future(ticker())
        w = LG._Worker(0)
        w.name = "rse_lcb_test"
        g._names.add(w.name)
        t0 = time.time()
        await g._akill(w)
        took = time.time() - t0
        stop = True
        await t
        return ticks, took
    ticks, took = asyncio.run(go())
    assert took >= 0.9 and ticks >= 10                               # the loop kept running during `docker rm`
    assert "rm -f rse_lcb_test" in fake_docker.read_text() and not g._names


def test_docker_command_identity_and_image_check(fake_docker, monkeypatch):
    g = LG.LcbGrader("docker", index={}, procs=3)
    cmd = g.command("n1")
    assert "-I" not in cmd and cmd[cmd.index("--entrypoint") + 3:][:3] == ["-s", "-P", "/opt/rse_lcb/grade.py"]
    assert "PYTHONHASHSEED=0" in cmd and cmd[-2:] == ["--scratch", "/tmp"] and cmd[cmd.index("--cpus") + 1] == "1"
    ident = g.identity()
    assert ident["procs"] == 3 and ident["image_id"] == "sha256:feedface"
    assert ident["limits"]["cpus_per_worker"] == 1 and ident["limits"]["timeout_retry"].startswith("isolated")
    if (L.LCB_RUNNER / "lcb_runner").exists():
        g.check_available()                                          # image testing_util == host copy
    monkeypatch.setenv("FAKE_TU_SHA", "0123456789abcdef")
    with pytest.raises(SystemExit, match="not the pinned host copy"):
        g.check_available()


# ---------------------------------------------------------------- cache key, log reader, identity, make_grader
def test_cache_key_parts_and_identity_digest(tmp_path):
    idx = {"p1": {"sha256": "a" * 64}, "p2": {"sha256": "b" * 64}}
    g = LG.LcbGrader("local", index=idx, procs=2) if (L.LCB_RUNNER / "lcb_runner").exists() else None
    if g is None:
        pytest.skip("lcb_runner missing")
    k1, k2 = g.key("print(1)", "p1", None, False), g.key("print(1)", "p2", None, False)
    assert k1 != k2 and k1[3] == "a" * 16 and len(k1) == 5 and k1[4] == g.identity_digest()
    assert g.key("print(1)", "t", STDIN, False) != g.key("print(1)", "t", FUNC, False)
    g3 = LG.LcbGrader("local", index=idx, procs=3)
    assert g3.key("print(1)", "p1", None, False) != k1                # another pool size -> another identity
    assert g.identity()["procs"] == 2 and g3.identity()["limits"]["procs"] == 3


def test_seed_cache_tolerates_truncated_last_line(tmp_path):
    if not (L.LCB_RUNNER / "lcb_runner").exists():
        pytest.skip("lcb_runner missing")
    g = LG.LcbGrader("local", index={"p": {"sha256": "c" * 64}}, procs=1)
    ck = list(g.key("print(1)", "p", None, False))
    log = tmp_path / LG.LOG_NAME
    old = ["p", "x", False, "y"]                                      # a 4-part key of the previous grader version
    log.write_text(json.dumps({"cache_key": ck, "passed": 1}) + "\n" + json.dumps({"cache_key": old, "passed": 0})
                   + "\n" + '{"cache_key": ["p", "tr')
    assert g.seed_cache(log) == 1 and g.cache[tuple(ck)]["passed"] == 1
    log.write_text('{"broken\n' + json.dumps({"cache_key": ck, "passed": 1}) + "\n")
    with pytest.raises(SystemExit, match="corrupt"):
        g.seed_cache(log)


def test_default_procs_from_config(monkeypatch):
    if not (L.LCB_RUNNER / "lcb_runner").exists():
        pytest.skip("lcb_runner missing")
    monkeypatch.setenv(L.PROCS_ENV, "5")
    assert LG.LcbGrader("local", index={}).procs == 5                 # health.lock_want and make_grader agree


def test_make_grader_refuses_fake_in_real_run(monkeypatch):
    monkeypatch.setenv(L.SANDBOX_ENV, "fake")
    with pytest.raises(SystemExit, match="mock runs only"):
        LG.make_grader(False)
    assert LG.make_grader(True).backend == "fake"


def test_make_grader_checks_tests_index_against_manifest(monkeypatch):
    from rse.lcb import items as IT
    from rse.lcb import sets as SE
    if not (L.LCB_RUNNER / "lcb_runner").exists() or not IT.tests_index_path().exists() or not L.MANIFEST.exists():
        pytest.skip("tests index / manifest / lcb_runner missing")
    g = LG.make_grader(False, backend="local", procs=1)
    assert len(g.index) > 1000
    real = SE.manifest

    def wrong(*a, **k):
        m = real(*a, **k)
        m["source"]["tests_index"]["sha256"] = "0" * 64
        return m
    monkeypatch.setattr(SE, "manifest", wrong)
    with pytest.raises(SystemExit, match="not the tests index"):
        LG.make_grader(False, backend="local", procs=1)


# ---------------------------------------------------------------- legacy sandbox entry point
def test_inside_grade_reads_every_release_file_and_refuses_missing(tmp_path):
    sys.path.insert(0, str(REPO / "eval" / "sandbox"))
    try:
        import inside_grade as IG
    finally:
        sys.path.remove(str(REPO / "eval" / "sandbox"))

    def row(q, fn=None):
        t = [{"input": "1\n", "output": "1\n"}]
        return json.dumps({"question_id": q, "public_test_cases": json.dumps(t), "private_test_cases": "[]",
                           "metadata": json.dumps({"func_name": fn} if fn else {})}) + "\n"
    (tmp_path / "test.jsonl").write_text(row("v1_problem"))
    (tmp_path / "test6.jsonl").write_text(row("v6_problem", "f"))
    p = IG.lcb_problems({"v1_problem", "v6_problem"}, str(tmp_path))
    assert set(p) == {"v1_problem", "v6_problem"}
    assert json.loads(p["v6_problem"]["input_output"])["fn_name"] == "f"
    with pytest.raises(AssertionError, match="no tests for 1"):
        IG.lcb_problems({"v1_problem", "gone"}, str(tmp_path))
