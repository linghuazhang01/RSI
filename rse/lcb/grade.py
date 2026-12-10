"""LiveCodeBench code-execution grader for the rse scoring stages (plan v3.1 §1, step A3).

What is graded: the sample's FINAL ANSWER REGION = the text after </think> (fw01.gen passes the server's answer text;
anything up to a last literal '</think>' in it is dropped too), from which the program is the LAST fenced code block,
extracted exactly as the official evaluator does for chat models (lcb_runner/utils/extraction_utils.extract_code,
LMStyle.OpenAIChat: the lines between the last two lines containing ```; fewer than two such lines -> no code ->
graded wrong without execution). The program is run by the official lcb_runner.evaluation.testing_util.run_test on
public + private tests (the official get_evaluation_sample order) with the official settings: per-test timeout 6 s,
the official global timeout (timeout + 1) * n_tests + 5 s around the test process (exceeded -> every test -1 =
wrong, as officially), pass = every test result > 0 (lcb_runner pass_k_utils). The private tests are decoded INSIDE
the sandboxed worker (base64 -> zlib -> pickle) with an unpickler that refuses every global (a pickled str needs
none), so no code from the data files can run even there.

Isolation (persistent sandboxed workers, `python -s grade.py --worker`; each graded program runs in a FRESH forked
test process with its own empty working dir / TMPDIR, removed afterwards, and every file a program left in the
worker's scratch dir is wiped before the next program, so no state passes from one program to the next):
  docker (default for real runs)  `docker run --rm -i --network none --read-only --cap-drop ALL --memory 8g --cpus 1`
                                  of the project's sandbox image (eval/sandbox/Dockerfile: python 3.11 + lcb_runner at
                                  the pinned commit), this file and the raw LiveCodeBench dir mounted read-only;
                                  PYTHONHASHSEED=0; check_available() refuses an image whose testing_util.py differs
                                  from the pinned host copy.
  local (explicit opt-in, RSE_LCB_SANDBOX=local)  `python -s` with a cleared environment (PYTHONHASHSEED=0) in a temp
                                  dir, Linux: `unshare -rn` (no network) + RLIMIT_AS 8 GB; macOS: sandbox-exec (deny
                                  network*). This is the official evaluator's own level of isolation (reliability_guard),
                                  NOT a file-system sandbox; used for CPU tests with hand-written programs.
  fake (tests / mock only)        deterministic pseudo-grade from sha256(reference | code), nothing is executed;
                                  make_grader refuses it in a real run.

Outcomes, never mixed (the rse.grading contract): a graded program -> passed 0/1 (+ a sanitised failure summary:
test index, public or private, error category; hidden-test text is never logged). The PROGRAM's verdicts are the
official error codes: -2 wrong answer, -3 time limit, -4 runtime / compile error, -1 the test process ended or ran
past the official global timeout AFTER the program started (official: all tests failed), -5 a result the official
conversion cannot read. An INFRASTRUCTURE FAULT of the HARNESS (the test process failing before the program starts,
run_test's own input parsing raising, 0 tests or inputs / outputs of different length, a result covering fewer tests
than exist, worker exit without a result, outer timeout = official global timeout + 120 s, tests-index hash mismatch,
missing raw file, decode failure, sandbox start failure) -> rse.grading.GradingFault. A fault is retried in-pass on a
fresh worker (fault_retries, default 1); if it persists: one {"type": "fault", unit, ...} line in
<stage>/grading_faults.jsonl, fw01.gen does not save the unit (it is retried on the next pass), and the stage gets no
completion record while the fault is unresolved (rse.grading.unresolved / rse.i2.score.write_complete).

Time-limit verdicts under CPU contention: a program whose verdict is -3 or -1 is re-run once IN ISOLATION (every
other worker of the pool idle: exclusive gate) and the isolated verdict is the recorded one; each such line in
lcb_grades.jsonl carries tle_retry {first, flipped}, and retry_report() counts the verdicts that changed. Pool size,
per-worker CPU / memory / pids limits and the timeout and retry policy are part of identity() (run lock) and of the
cache key, so every arm of a run is graded under the same limits.

Inline integration with fw01.gen (install): the program of every 'stop' choice is graded asynchronously right after
its /chat/completions response arrives (CPU-parallel, RSE_LCB_GRADE_PROCS workers; the generation event loop is never
blocked by test execution) and cached per unit; fw01.gen's synchronous grade(answer, reference) then reads the cache.
Any other text fw01.gen grades (the cut answer region / server-split reading of a TRUNCATED sample: orig, orig_server)
gets 0 without execution: such a sample is T whatever its grade (rse.i2.outcomes.outcome). grade_legacy returns the
same LCB grade (no second grader exists for code). Every graded program gets one line in <stage>/lcb_grades.jsonl
(job, item, block, j, finish, hashes, passed, n_tests, failure summary, worker CPU / wall seconds, tle_retry).
Grade cache key: (problem id, program sha, public_only, tests sha, grader identity digest); readers of the log
tolerate a truncated last line (a killed writer).
Deterministic up to wall-clock limits (a program within ~10% of the 6 s per-test limit can flip under CPU load: each
docker worker gets one CPU, the number of concurrent workers is <= cpu_count / 2, and a timeout is re-run isolated).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pickle
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
GRADER_VERSION = ("lcb-official-28fef95e/run_test+extract_code(OpenAIChat); timeout 6; restricted-unpickle; "
                  "harness-faults-apart; fresh-workdir; isolated-timeout-retry; v2")
TIMEOUT_S = 6
OUTER_MARGIN_S = 120
DECODE_LIMIT_S = 600
FAULT_RETRIES = 1                           # in-pass retries of a faulted request on a fresh worker
HASH_SEED = "0"
DOCKER_CPUS = 1
DOCKER_PIDS = 512
DOCKER_TMPFS = "1g"
LOG_NAME = "lcb_grades.jsonl"
TIMEOUT_CODES = (-3, -1)                    # program verdicts that depend on wall time (re-run isolated once)
CATEGORY = {-1: "global timeout / test process died (official: all tests failed)", -2: "Wrong Answer",
            -3: "Time Limit Exceeded", -4: "Runtime / compile error", -5: "test framework error"}


class HarnessFault(Exception):
    """An infrastructure problem inside the worker (never a verdict on the program)."""


# ---------------------------------------------------------------- answer region and code extraction (official)
def answer_region(text: str | None) -> str:
    t = str(text or "")
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    return t


def extract_code(model_output: str) -> str:
    """lcb_runner.utils.extraction_utils.extract_code for LMStyle.OpenAIChat (and every chat style but CodeLLaMa)."""
    outputlines = model_output.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1: indexlines[-1]])


def program_of(text: str | None) -> str:
    return extract_code(answer_region(text))


def _sha(s) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()[:16]


# ---------------------------------------------------------------- worker side (stdlib + lcb_runner only)
class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):  # noqa: D401
        raise pickle.UnpicklingError(f"global {module}.{name} refused (only plain data is accepted)")


def safe_unpickle(b: bytes):
    return _NoGlobals(io.BytesIO(b)).load()


def decode_private(s: str) -> list:
    """private_test_cases: plain JSON, else base64(zlib(pickle(json string))) as in the official files."""
    try:
        return json.loads(s)
    except Exception:  # noqa: BLE001
        v = safe_unpickle(zlib.decompress(base64.b64decode(s.encode("utf-8"))))
        return json.loads(v)


def tests_from_row(r: dict, public_only: bool = False) -> tuple[dict, int]:
    """(input_output in lcb_runner form, n_public) from a raw LiveCodeBench row (official get_evaluation_sample)."""
    pub = json.loads(r["public_test_cases"])
    tests = list(pub) + ([] if public_only else decode_private(r["private_test_cases"]))
    if not tests:
        raise ValueError("problem has 0 tests (an empty test list would pass every program officially)")
    meta = json.loads(r["metadata"]) if r.get("metadata") else {}
    return ({"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
             "fn_name": meta.get("func_name")}, len(pub))


def check_tests(io_: dict) -> int:
    """n tests of an input_output dict; 0 tests or inputs / outputs of different length are harness faults."""
    n_in, n_out = len(io_.get("inputs") or []), len(io_.get("outputs") or [])
    if n_in == 0 or n_in != n_out:
        raise HarnessFault(f"malformed tests: {n_in} inputs, {n_out} outputs")
    return n_in


def read_row(raw_dir: str, file: str, offset: int, length: int, sha256: str) -> dict:
    if os.sep in file or file.startswith("."):
        raise ValueError(f"bad tests file name {file!r}")
    with open(os.path.join(raw_dir, file), "rb") as f:
        f.seek(int(offset))
        line = f.read(int(length))
    if hashlib.sha256(line).hexdigest() != sha256:
        raise ValueError(f"tests index mismatch: {file}@{offset} does not hash to the indexed sha256")
    return json.loads(line)


def _plain_result(e):
    """The official conversion of one test result (compute_code_generation_metrics: ndarray -> item(0), np.bool_ ->
    bool; numpy scalars -> Python numbers) -> a plain JSON value. Raises IndexError / ValueError where the official
    conversion fails (-> -5) and TypeError for an object no transport can carry (official: no result -> all -1)."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - lcb_runner needs numpy
        np = None
    if np is not None:
        if isinstance(e, np.ndarray):
            e = e.item(0)
        if isinstance(e, np.bool_):
            e = bool(e)
        elif isinstance(e, np.generic):
            e = e.item()
    if e is None or isinstance(e, (bool, int, float, str)):
        return e
    raise TypeError(f"result element of type {type(e).__name__}")


def _send_json(conn, msg: dict) -> bool:
    try:
        conn.send_bytes(json.dumps(msg, default=lambda o: str(o)[:300]).encode())
        return True
    except Exception:  # noqa: BLE001
        return False


def _temp_run(conn, sample, code, timeout, workdir=None):
    """The forked test process. Messages (JSON bytes, nothing of the child is unpickled by the worker):
    {"m": "ready"} once the harness is set up and the program is about to run; then {"m": "result", res, meta} or
    {"m": "fault", error}. A failure before 'ready' and an Exception escaping run_test are HARNESS faults: the program's
    own exceptions are caught inside run_test (-3 / -4); only a non-Exception BaseException raised by the program
    (SystemExit, KeyboardInterrupt) or the program killing the process ends it without a result (official: all -1)."""
    try:
        try:
            os.setpgrp()                            # own process group: the worker kills it whole
        except OSError:
            pass
        dn = os.open(os.devnull, os.O_RDWR)         # fd 0: EOF as officially (not the worker's request pipe); fd 1:
        for fd in (0, 1, 2):                        # the result pipe of the worker; fd 2: no unbounded log growth
            os.dup2(dn, fd)
        sys.stdin = open(os.devnull)
        sys.stdout = open(os.devnull, "w")
        sys.stderr = open(os.devnull, "w")
        if workdir:
            import tempfile
            os.chdir(workdir)
            os.environ["TMPDIR"] = os.environ["HOME"] = workdir
            tempfile.tempdir = workdir
        if CHILD_MEM_BYTES:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (CHILD_MEM_BYTES, CHILD_MEM_BYTES))
        from lcb_runner.evaluation.testing_util import run_test
    except BaseException as e:  # noqa: BLE001
        _send_json(conn, {"m": "fault", "error": f"test process setup failed: {type(e).__name__}: {str(e)[:300]}"})
        return
    if not _send_json(conn, {"m": "ready"}):
        return
    try:
        res, meta = run_test(sample, test=code, debug=False, timeout=timeout)
    except Exception as e:  # noqa: BLE001 - run_test's own input parsing / guard, not the program
        _send_json(conn, {"m": "fault", "error": f"run_test raised {type(e).__name__}: {str(e)[:300]}"})
        return
    meta = meta if isinstance(meta, dict) else {}
    try:
        res = [_plain_result(e) for e in (res if isinstance(res, list) else list(res))]
    except (IndexError, ValueError) as e:       # official: conversion failure -> test framework error (-5), fails
        res, meta = [-5], {"error_code": -5, "error_message": f"TestRunnerError: {type(e).__name__}"}
    except Exception:  # noqa: BLE001 - official: the result cannot be transported -> no result -> all -1
        res = None
    if not _send_json(conn, {"m": "result", "res": res, "meta": meta}):
        _send_json(conn, {"m": "result", "res": None, "meta": {}})


def _kill_group(p) -> None:
    import signal
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (OSError, AttributeError, TypeError):
        pass
    try:
        p.kill()
    except (OSError, AttributeError, ValueError):
        pass


def check_correctness(sample: dict, code: str, timeout: int, n: int | None = None,
                      workdir: str | None = None) -> tuple[list, dict]:
    """lcb_runner compute_code_generation_metrics.check_correctness (official global timeout and its 'all -1'
    rule), with a pipe instead of a multiprocessing.Manager; raises HarnessFault for a fault of the harness (the test
    process not reaching the program, run_test's own failure)."""
    import multiprocessing as mp
    if n is None:
        n = len(json.loads(sample["input_output"])["inputs"])
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
    a, b = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_temp_run, args=(b, sample, code, timeout, workdir))
    ready, msg, died = False, None, False
    try:
        try:
            p.start()
        except OSError as e:
            raise HarnessFault(f"test process start failed: {e}") from None
        finally:
            b.close()
        deadline = time.time() + (timeout + 1) * n + 5
        while time.time() < deadline:
            left = deadline - time.time()
            if a.poll(min(1.0, max(0.0, left))):
                try:
                    m = json.loads(a.recv_bytes())
                except EOFError:
                    died = True
                    break
                except (OSError, ValueError) as e:
                    raise HarnessFault(f"unreadable message from the test process ({type(e).__name__})") from None
                if m.get("m") == "ready":
                    ready = True
                    continue
                msg = m
                break
            if not p.is_alive() and not a.poll(0):
                died = True
                break
    finally:
        if p.is_alive():
            _kill_group(p)
        p.join(5)
        if p.is_alive():
            _kill_group(p)
            p.join(5)
        a.close()
    if msg is not None and msg.get("m") == "fault":
        raise HarnessFault(str(msg.get("error"))[:500])
    if not ready:
        raise HarnessFault(f"test process {'ended' if died else 'hung'} before running the program "
                           f"(exit code {p.exitcode})")
    if msg is None or msg.get("res") is None:
        why = "global timeout" if not died else f"test process ended without a result (exit code {p.exitcode})"
        return [-1] * n, {"error_code": -1, "error_message": why}
    return list(msg["res"]), (msg.get("meta") if isinstance(msg.get("meta"), dict) else {})


def _test_ok(x) -> bool:
    """One test result passes officially iff it is > 0 (pass_k_utils: np.all(np.array(generation) > 0))."""
    return (x is True) or (not isinstance(x, bool) and isinstance(x, (int, float)) and x > 0)


def summarize(res: list, meta: dict, n_public: int, public_tests: list | None = None,
              n_tests: int | None = None) -> dict | None:
    """Sanitised failure summary: index of the failing test, public or private, error category. Text of a failing
    PUBLIC test is kept (truncated); nothing of a private test is. A result whose every entry passes but which covers
    fewer tests than exist is a harness fault (HarnessFault), never a pass."""
    passed = len(res) > 0 and all(_test_ok(x) for x in res)
    if passed and n_tests is not None and len(res) != n_tests:
        raise HarnessFault(f"result covers {len(res)} of {n_tests} tests")
    if passed:
        return None
    idx = len(res) - 1 if res else 0
    last = res[-1] if res else None
    code = last if isinstance(last, int) and not isinstance(last, bool) and last < 0 else meta.get("error_code")
    out = {"test_index": idx, "public": idx < n_public, "error_code": code,
           "category": CATEGORY.get(code, "failed (no error code)") if code is not None else "Wrong Answer"}
    if out["public"] and public_tests is not None:
        out["public_case"] = {k: str(meta.get(k))[:300] for k in ("inputs", "expected", "output") if k in meta}
    return out


CHILD_MEM_BYTES = 0                         # RLIMIT_AS of the test process (Linux, local backend)
CACHE_CHARS = 400_000_000                   # decoded-tests cache per worker (LRU by characters)
_CACHE: dict = {}


def _tests_cached(req: dict, raw_dir: str | None) -> tuple[str, int, list | None, int]:
    """(input_output JSON, n_public, public tests, n_tests) of a request; a problem's tests are read, hash-checked
    and decoded once per worker (LRU)."""
    if "tests" in req:                      # inline tests (self-check / unit tests): public data only
        io_ = dict(req["tests"])
        return json.dumps(io_), int(req.get("n_public", len(io_["inputs"]))), None, len(io_["inputs"])
    key = (req["file"], int(req["offset"]), req["sha256"], bool(req.get("public_only")))
    if key in _CACHE:
        v = _CACHE.pop(key)
        _CACHE[key] = v                     # most recent last
        return v
    r = read_row(raw_dir, req["file"], req["offset"], req["length"], req["sha256"])
    io_, n_pub = tests_from_row(r, bool(req.get("public_only")))
    v = (json.dumps(io_), n_pub, json.loads(r["public_test_cases"]), len(io_["inputs"]))
    _CACHE[key] = v
    while len(_CACHE) > 1 and sum(len(x[0]) for x in _CACHE.values()) > CACHE_CHARS:
        _CACHE.pop(next(iter(_CACHE)))
    return v


def worker_grade(req: dict, raw_dir: str | None, out=None, scratch: str | None = None) -> dict:
    """One grading request inside the worker -> result dict (raises on infrastructure problems). Writes the
    {"n_tests": n} line first (the host sets its outer limit from it). The program runs in a fresh temp dir under
    scratch (removed afterwards)."""
    import resource
    out = out or sys.stdout
    t0 = time.time()
    ru = resource.getrusage

    def cpu():
        return sum(getattr(ru(w), k) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
                   for k in ("ru_utime", "ru_stime"))
    c0 = cpu()
    io_json, n_pub, pubs, n = _tests_cached(req, raw_dir)
    if "tests" in req:
        n = check_tests(req["tests"])
    elif n <= 0:
        raise HarnessFault("problem has 0 tests")
    out.write(json.dumps({"n_tests": n}) + "\n")
    out.flush()
    import shutil
    import tempfile
    wd = tempfile.mkdtemp(prefix="rse_lcb_p_", dir=scratch)   # a fresh, empty working dir for this program only
    try:
        res, meta = check_correctness({"input_output": io_json}, req["code"], int(req.get("timeout", TIMEOUT_S)),
                                      n=n, workdir=wd)
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    fail = summarize(res, meta, n_pub, pubs, n_tests=n)
    return {"ok": True, "passed": int(fail is None), "n_tests": n, "n_public": n_pub, "n_ran": len(res),
            "fail": fail, "cpu_s": round(cpu() - c0, 3), "wall_s": round(time.time() - t0, 3)}


def worker_main(argv: list) -> int:
    """Serve grading requests, one JSON line each on stdin, until EOF (one persistent worker per sandbox)."""
    import argparse
    global CHILD_MEM_BYTES
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--lcb-path", required=True)
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--mem-gb", type=float, default=0)
    ap.add_argument("--scratch", default=None, help="the worker's PRIVATE temp dir, wiped after every program")
    a = ap.parse_args(argv)
    if sys.path and os.path.abspath(sys.path[0] or ".") == HERE:
        sys.path.pop(0)
    sys.path.insert(0, a.lcb_path)
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(50000)          # as lcb_runner compute_code_generation_metrics
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if a.mem_gb and sys.platform.startswith("linux"):
        CHILD_MEM_BYTES = int(a.mem_gb * (1 << 30))
    import lcb_runner.evaluation.testing_util  # noqa: F401  (imported once, before any fork)
    scratch = os.path.abspath(a.scratch) if a.scratch else None
    baseline = set(os.listdir(scratch)) if scratch else set()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            out = worker_grade(json.loads(line), a.raw_dir, scratch=scratch)
        except Exception as e:  # noqa: BLE001 - an infrastructure problem: reported as such, never as a wrong answer
            out = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}
        if scratch:
            wipe_scratch(scratch, baseline)
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
    return 0


def wipe_scratch(scratch: str, baseline: set) -> None:
    """Remove every entry of the worker's PRIVATE scratch dir (container /tmp, or the local worker's own temp dir)
    that was not there when the worker started: nothing a program wrote reaches the next program."""
    import shutil
    for name in os.listdir(scratch):
        if name in baseline:
            continue
        p = os.path.join(scratch, name)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                os.unlink(p)
            except OSError:
                pass


if __name__ == "__main__" and "--worker" in sys.argv:
    sys.exit(worker_main(sys.argv[1:]))


# ---------------------------------------------------------------- host side
import asyncio  # noqa: E402
import contextvars  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
from pathlib import Path  # noqa: E402

REF: contextvars.ContextVar = contextvars.ContextVar("rse_lcb_reference", default=None)


class GradingFault(RuntimeError):
    """Raised for an infrastructure fault (rse.grading.GradingFault when importable)."""


try:                                             # one fault class for both graders (fw01 / rse logs)
    from rse.grading import GradingFault as _GF  # noqa: E402
    GradingFault = _GF                           # type: ignore[misc]  # noqa: F811
except Exception:  # noqa: BLE001
    pass


def backend_default(mock: bool) -> str:
    v = os.environ.get("RSE_LCB_SANDBOX")
    if v:
        return v
    return "fake" if mock else "docker"


def fake_grade(code: str, reference: str) -> int:
    """Deterministic stand-in (tests / mock): no code -> 0, else sha256(reference|code) first hex digit < 8."""
    if not code.strip():
        return 0
    return int(hashlib.sha256(f"{reference}|{code}".encode()).hexdigest()[0] in "01234567")


class _Worker:
    """One persistent sandboxed worker process (serves requests one at a time)."""

    def __init__(self, k: int):
        self.k, self.proc, self.name, self.tmp, self.n = k, None, None, None, 0
        self.lock = None
        self.errf = None                          # the worker's stderr (bounded tail quoted in a fault)
        self.queued = 0                           # requests waiting for / holding this worker


class _Gate:
    """Shared / exclusive admission to the pool of one event loop: every execution holds a shared permit; an
    isolated re-run of a time-limit verdict holds the exclusive one (it waits until no other program runs and keeps
    new ones out until it is done), so the re-run sees an idle pool."""

    def __init__(self):
        self.active, self.excl, self.waiting = 0, False, 0
        self.cond = asyncio.Condition()

    async def acquire(self, exclusive: bool) -> None:
        async with self.cond:
            if exclusive:
                self.waiting += 1
                try:
                    await self.cond.wait_for(lambda: not self.excl and self.active == 0)
                finally:
                    self.waiting -= 1
                self.excl = True
            else:
                await self.cond.wait_for(lambda: not self.excl and self.waiting == 0)
                self.active += 1

    async def release(self, exclusive: bool) -> None:
        async with self.cond:
            if exclusive:
                self.excl = False
            else:
                self.active -= 1
            self.cond.notify_all()


class LcbGrader:
    """Grades programs in persistent sandboxed workers (module doc). index: {id: {file, offset, length, sha256}} (the
    tests index); inline tests can be passed per call instead (self-check / tests). Problem p goes to the less busy of
    its two home workers (two hashes of p mod procs), so its hidden tests are decoded at most twice per worker set and
    one slow problem cannot block all of its programs; a (problem, program) pair is executed once per grader (cache;
    seeded from an existing lcb_grades.jsonl on resume)."""

    def __init__(self, backend: str, index: dict | None = None, raw_dir: str | Path | None = None,
                 procs: int | None = None, timeout_s: int = TIMEOUT_S, outer_margin_s: float = OUTER_MARGIN_S,
                 lcb_path: str | Path | None = None, image: str | None = None, python: str | None = None,
                 mem_gb: float = 8.0, log_path: Path | None = None, fault_log: Path | None = None,
                 fault_retries: int = FAULT_RETRIES, timeout_retry: bool = True):
        if backend not in ("docker", "local", "fake"):
            raise SystemExit(f"rse.lcb.grade: unknown sandbox backend {backend!r} (docker | local | fake)")
        from rse.lcb import config as L
        self.backend, self.index = backend, index or {}
        self.raw_dir = str(raw_dir) if raw_dir is not None else str(L.raw_dir())
        procs = L.grade_procs() if procs is None else procs
        self.procs, self.timeout_s, self.margin = max(1, int(procs)), int(timeout_s), float(outer_margin_s)
        self.fault_retries, self.timeout_retry = max(0, int(fault_retries)), bool(timeout_retry)
        self.lcb_path = str(lcb_path or L.LCB_RUNNER)
        self.image = image or L.IMAGE
        self.python = python or sys.executable
        self.mem_gb = float(mem_gb)
        self.log_path, self.fault_log = log_path, fault_log
        self._pools: dict = {}
        self.cache: dict = {}                     # key() -> result
        self._inflight: dict = {}
        self.n_calls = self.n_faults = self.n_executed = self.n_cache_hits = 0
        self.n_fault_retries = self.n_timeout_retries = self.n_timeout_flips = 0
        self.cpu_s = 0.0
        self.wall_s = 0.0
        self._names: set = set()
        self._id_digest = None
        if backend == "local" and not Path(self.lcb_path, "lcb_runner").exists():
            raise SystemExit(f"rse.lcb.grade: lcb_runner not found under {self.lcb_path} (bash eval/setup_env.sh)")

    # ---- identity (run lock)
    def limits(self) -> dict:
        """Every setting that can change a verdict: the same for every arm of a run (run lock, cache key)."""
        d = {"procs": self.procs, "timeout_s": self.timeout_s, "global_timeout": "(timeout_s + 1) * n_tests + 5",
             "outer_margin_s": self.margin, "mem_gb": self.mem_gb, "fault_retries": self.fault_retries,
             "timeout_retry": "isolated re-run of -3/-1 verdicts, pool idle" if self.timeout_retry else "off",
             "hash_seed": HASH_SEED, "workdir": "fresh per program, scratch wiped"}
        if self.backend == "docker":
            d.update(cpus_per_worker=DOCKER_CPUS, pids_limit=DOCKER_PIDS, tmpfs=DOCKER_TMPFS)
        elif self.backend == "local":
            d.update(rlimit_as_gb=self.mem_gb if sys.platform.startswith("linux") else None)
        return d

    def identity(self, live: bool = True) -> dict:
        """live=False: no `docker image inspect` (no image_id key); for the CPU-only steps' run-lock check."""
        src = Path(__file__).read_bytes()
        d = {"version": GRADER_VERSION, "backend": self.backend, "timeout_s": self.timeout_s,
             "mem_gb": self.mem_gb, "grade_py_sha256": hashlib.sha256(src).hexdigest()[:16],
             "procs": self.procs, "limits": self.limits()}
        tu = Path(self.lcb_path) / "lcb_runner" / "evaluation" / "testing_util.py"
        d["testing_util_sha256"] = hashlib.sha256(tu.read_bytes()).hexdigest()[:16] if tu.exists() else None
        if self.backend == "docker":
            d["image"] = self.image
            if not live:
                return d
            try:
                r = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", self.image], capture_output=True,
                                   text=True, timeout=60)
                d["image_id"] = r.stdout.strip() or None
            except (OSError, subprocess.SubprocessError):
                d["image_id"] = None
        return d

    def identity_digest(self) -> str:
        """sha256 of identity() (computed once; part of every cache key)."""
        if self._id_digest is None:
            self._id_digest = _sha(json.dumps(self.identity(), sort_keys=True))
        return self._id_digest

    def check_available(self) -> None:
        if self.backend == "docker":
            if not shutil.which("docker"):
                raise SystemExit("rse.lcb.grade: docker not found (RSE_LCB_SANDBOX=local is the explicit fallback)")
            r = subprocess.run(["docker", "image", "inspect", self.image], capture_output=True, timeout=60)
            if r.returncode != 0:
                raise SystemExit(f"rse.lcb.grade: sandbox image {self.image} missing (./setup_env.sh sandbox)")
            host = self.identity().get("testing_util_sha256")
            probe = ("import hashlib;print(hashlib.sha256(open('/opt/lcb/lcb_runner/evaluation/testing_util.py',"
                     "'rb').read()).hexdigest()[:16])")
            try:
                r = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
                                    self.image, "-c", probe], capture_output=True, text=True, timeout=300)
                inside = r.stdout.strip() if r.returncode == 0 else None
            except (OSError, subprocess.SubprocessError):
                inside = None
            if not inside or inside != host:
                raise SystemExit(f"rse.lcb.grade: the sandbox image's testing_util.py ({inside}) is not the pinned "
                                 f"host copy ({host}): rebuild the image (./setup_env.sh sandbox)")

    def seed_cache(self, log_path: Path | None = None) -> int:
        """Results of an earlier pass (lcb_grades.jsonl lines with a cache key of THIS grader identity) -> the cache;
        returns the count. A truncated last line (writer killed) is skipped; a corrupt earlier line is an error."""
        p = Path(log_path or self.log_path or "")
        n = 0
        if not (p and p.is_file()):
            return 0
        for r in read_log(p):
            ck = r.get("cache_key")
            if ck and len(ck) == 5 and r.get("passed") in (0, 1):
                self.cache[tuple(ck)] = {"ok": True, "passed": r["passed"], "n_tests": r.get("n_tests"),
                                         "n_ran": r.get("n_ran"), "fail": r.get("fail"),
                                         "tle_retry": r.get("tle_retry"), "cpu_s": 0.0, "wall_s": 0.0,
                                         "executed": False, "from": "earlier pass"}
                n += 1
        return n

    # ---- worker command
    def _flags(self) -> list:
        """Interpreter flags: -s (no user site) and -P where available, NOT -I (which implies -E and would drop
        PYTHONHASHSEED); the environment is cleared by the host (local) or is the image's (docker)."""
        if self.backend == "docker":
            return ["-s", "-P"]                   # the image's python is 3.11
        return ["-s", "-P"] if (self.python == sys.executable and sys.version_info >= (3, 11)) else ["-s"]

    def command(self, name: str, scratch: str | None = None) -> list:
        if self.backend == "docker":
            return ["docker", "run", "--rm", "-i", "--name", name, "--network", "none", "--read-only",
                    "--tmpfs", f"/tmp:rw,exec,size={DOCKER_TMPFS}", "--memory", f"{int(self.mem_gb)}g",
                    "--cpus", str(DOCKER_CPUS), "--pids-limit", str(DOCKER_PIDS), "--cap-drop", "ALL",
                    "--security-opt", "no-new-privileges", "-e", f"PYTHONHASHSEED={HASH_SEED}",
                    "-v", f"{Path(self.raw_dir).resolve()}:/data/lcb:ro",
                    "-v", f"{Path(__file__).resolve()}:/opt/rse_lcb/grade.py:ro",
                    "--entrypoint", "python", self.image, *self._flags(), "/opt/rse_lcb/grade.py", "--worker",
                    "--lcb-path", "/opt/lcb", "--raw-dir", "/data/lcb", "--scratch", "/tmp"]
        cmd = [self.python, *self._flags(), str(Path(__file__).resolve()), "--worker", "--lcb-path", self.lcb_path,
               "--raw-dir", str(Path(self.raw_dir).resolve()), "--mem-gb", str(self.mem_gb)]
        if scratch:
            cmd += ["--scratch", str(scratch)]
        if sys.platform.startswith("linux"):
            if shutil.which("unshare"):
                cmd = ["unshare", "-rn"] + cmd
            elif os.environ.get("RSE_LCB_ALLOW_NETWORK") != "1":
                raise SystemExit("rse.lcb.grade: local backend without unshare (no network isolation); set "
                                 "RSE_LCB_ALLOW_NETWORK=1 to accept that explicitly")
        elif sys.platform == "darwin" and shutil.which("sandbox-exec"):
            cmd = ["sandbox-exec", "-p", "(version 1)(allow default)(deny network*)"] + cmd
        return cmd

    def _pool(self) -> tuple:
        loop = asyncio.get_running_loop()
        p = self._pools.get(id(loop))
        if p is None or p[0] is not loop:
            ws = [_Worker(k) for k in range(self.procs)]
            for w in ws:
                w.lock = asyncio.Lock()
            p = self._pools[id(loop)] = (loop, ws, _Gate())
        return p[1], p[2]

    def worker_of(self, reference) -> int:
        return int(hashlib.sha256(str(reference).encode()).hexdigest()[:8], 16) % self.procs

    def homes_of(self, reference) -> tuple:
        h = hashlib.sha256(str(reference).encode()).hexdigest()
        return int(h[:8], 16) % self.procs, int(h[8:16], 16) % self.procs

    def pick_worker(self, reference) -> int:
        """The less busy of the problem's two home workers (ties: the first)."""
        ws, _ = self._pool()
        a, b = self.homes_of(reference)
        return b if ws[b].queued < ws[a].queued else a

    async def _start(self, w: _Worker) -> None:
        w.tmp = tempfile.mkdtemp(prefix="rse_lcb_w_")
        w.name = f"rse_lcb_{os.getpid()}_{w.k}_{int(time.time() * 1000) % 10**9}"
        if self.backend == "docker":
            env = dict(os.environ)
            self._names.add(w.name)
        else:
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "OMP_NUM_THREADS": "1",
                   "PYTHONHASHSEED": HASH_SEED, "PYTHONDONTWRITEBYTECODE": "1", "HOME": w.tmp, "TMPDIR": w.tmp}
        try:
            w.errf = open(os.path.join(w.tmp, ".worker_stderr"), "w+b")
            w.proc = await asyncio.create_subprocess_exec(*self.command(w.name, scratch=w.tmp),
                                                          stdin=asyncio.subprocess.PIPE,
                                                          stdout=asyncio.subprocess.PIPE, stderr=w.errf, env=env,
                                                          cwd=w.tmp, limit=1 << 24)
        except OSError as e:
            w.proc = None
            raise GradingFault(f"sandbox start failed: {e}") from None

    @staticmethod
    def _stderr_tail(w: _Worker, n: int = 1500) -> str:
        """Last n bytes of the worker's stderr (docker start errors, permission problems, a worker traceback)."""
        if w.errf is None:
            return ""
        try:
            w.errf.flush()
            size = os.fstat(w.errf.fileno()).st_size
            with open(w.errf.name, "rb") as f:
                f.seek(max(0, size - n))
                t = f.read().decode("utf-8", "replace").strip()
            return f" [worker stderr: {t}]" if t else ""
        except (OSError, ValueError):
            return ""

    def _detach(self, w: _Worker) -> tuple:
        """Kill the worker's process (non-blocking) and reset w -> what _cleanup still has to remove."""
        if w.proc is not None:
            try:
                w.proc.kill()
            except (ProcessLookupError, RuntimeError, OSError):
                pass
        parts = (w.name if self.backend == "docker" else None, w.tmp, w.errf)
        w.proc = w.name = w.tmp = w.errf = None
        return parts

    def _cleanup(self, name, tmp, errf) -> None:
        """Blocking part of a worker stop (docker rm -f, temp dir removal): run in an executor from async code."""
        if name:
            try:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=120)
            except (OSError, subprocess.SubprocessError):
                pass
            self._names.discard(name)
        if errf is not None:
            try:
                errf.close()
            except OSError:
                pass
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    def _kill(self, w: _Worker) -> None:
        self._cleanup(*self._detach(w))

    async def _akill(self, w: _Worker) -> None:
        """Stop a worker without blocking the event loop (it also drives the generation requests)."""
        proc = w.proc
        parts = self._detach(w)
        if proc is not None:
            try:
                await asyncio.wait_for(proc.wait(), 30)
                await asyncio.sleep(0.05)              # let the pipe transports close inside this loop
            except Exception:  # noqa: BLE001
                pass
        await asyncio.get_running_loop().run_in_executor(None, self._cleanup, *parts)

    async def _run(self, req: dict, k: int, exclusive: bool = False) -> dict:
        """One request on worker k (exclusive: with every other worker idle); a protocol problem or a limit beyond
        the official global timeout is a fault (the worker is killed and restarted on the next request)."""
        ws, gate = self._pool()
        w = ws[k]
        w.queued += 1
        try:
            async with w.lock:
                await gate.acquire(exclusive)
                try:
                    return await self._run_locked(w, req)
                finally:
                    await gate.release(exclusive)
        finally:
            w.queued -= 1

    async def _run_locked(self, w: _Worker, req: dict) -> dict:
        t0 = time.time()
        if w.proc is None or w.proc.returncode is not None:
            await self._akill(w)
            await self._start(w)
        try:
            w.proc.stdin.write((json.dumps(req) + "\n").encode())
            await w.proc.stdin.drain()
            first = await asyncio.wait_for(w.proc.stdout.readline(), DECODE_LIMIT_S)
            head = json.loads(first or b"{}")
            if "n_tests" not in head:
                raise GradingFault(f"worker gave no test count: {(head or {}).get('error') or first[-300:]!r}"
                                   + self._stderr_tail(w))
            limit = (self.timeout_s + 1) * int(head["n_tests"]) + 5 + self.margin
            out = json.loads(await asyncio.wait_for(w.proc.stdout.readline(), limit) or b"{}")
        except asyncio.TimeoutError:
            await self._akill(w)
            raise GradingFault("worker exceeded the official global timeout + margin (killed)") from None
        except (json.JSONDecodeError, ConnectionError, BrokenPipeError, OSError) as e:
            tail = self._stderr_tail(w)
            await self._akill(w)
            raise GradingFault(f"worker protocol failure ({type(e).__name__}: {e}){tail}") from None
        except GradingFault:
            await self._akill(w)
            raise
        w.n += 1
        if not out.get("ok"):
            tail = self._stderr_tail(w)
            await self._akill(w)
            raise GradingFault(f"worker error: {out.get('error') or 'no result'}{tail}")
        out["host_wall_s"] = round(time.time() - t0, 3)
        return out

    async def _run_retrying(self, req: dict, k: int, exclusive: bool = False) -> dict:
        """_run with up to fault_retries in-pass retries on a fresh worker (a transient sandbox failure costs no
        regeneration); the last fault is raised."""
        attempt = 0
        while True:
            try:
                out = await self._run(req, k, exclusive)
                out["attempts"] = attempt + 1
                return out
            except GradingFault:
                if attempt >= self.fault_retries:
                    raise
                attempt += 1
                self.n_fault_retries += 1

    async def aclose(self) -> None:
        """Stop this loop's workers from inside the loop (stdin closed, then wait; kill after 10 s), concurrently and
        without blocking the loop."""
        loop = asyncio.get_running_loop()
        p = self._pools.pop(id(loop), None)

        async def stop(w):
            if w.proc is not None:
                try:
                    w.proc.stdin.close()
                    await asyncio.wait_for(w.proc.wait(), 10)
                except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                    pass
            await self._akill(w)
        await asyncio.gather(*(stop(w) for w in (p[1] if p else [])), return_exceptions=True)

    def close(self) -> None:
        """Stop every worker (also docker containers by name). Synchronous: call it outside an event loop."""
        for p in list(self._pools.values()):
            for w in p[1]:
                if w.proc is not None and w.proc.stdin is not None:
                    try:
                        w.proc.stdin.close()
                    except Exception:  # noqa: BLE001
                        pass
                self._kill(w)
        self._pools.clear()
        for n in list(self._names):
            try:
                subprocess.run(["docker", "rm", "-f", n], capture_output=True, timeout=120)
            except (OSError, subprocess.SubprocessError):
                pass
        self._names.clear()

    def key(self, code: str, reference, tests: dict | None, public_only: bool) -> tuple:
        """(problem id, program sha, public_only, tests sha, grader identity digest)."""
        tk = _sha(json.dumps(tests, sort_keys=True)) if tests is not None else \
            (self.index.get(reference) or {}).get("sha256", "")[:16]
        return (str(reference), _sha(code), bool(public_only), tk, self.identity_digest())

    async def grade_program(self, code: str, reference: str | None, tests: dict | None = None,
                            public_only: bool = False) -> dict:
        """-> {passed, n_tests, fail, cpu_s, ...}; raises GradingFault on an infrastructure problem."""
        self.n_calls += 1
        if not code.strip():
            return {"ok": True, "passed": 0, "n_tests": None, "fail": {"category": "no fenced code block in the "
                                                                        "answer region"}, "cpu_s": 0.0,
                    "wall_s": 0.0, "executed": False}
        if self.backend == "fake":
            return {"ok": True, "passed": fake_grade(code, str(reference)), "n_tests": None, "fail": None,
                    "cpu_s": 0.0, "wall_s": 0.0, "executed": False, "fake": True}
        if tests is None and reference not in self.index:
            raise GradingFault(f"no tests index entry for {reference!r}")
        ck = self.key(code, reference, tests, public_only)
        if ck in self.cache:
            self.n_cache_hits += 1
            return dict(self.cache[ck], executed=False, cached=True, cache_key=list(ck))
        fl = self._inflight.get(ck)
        if fl is not None and fl[0] is asyncio.get_running_loop():   # the same program is being executed now
            await asyncio.shield(fl[1])
            if ck in self.cache:
                self.n_cache_hits += 1
                return dict(self.cache[ck], executed=False, cached=True, cache_key=list(ck))
        fut = asyncio.get_running_loop().create_future()
        self._inflight[ck] = (asyncio.get_running_loop(), fut)
        try:
            return await self._execute(code, reference, tests, public_only, ck)
        finally:
            self._inflight.pop(ck, None)
            if not fut.done():
                fut.set_result(None)

    async def _execute(self, code, reference, tests, public_only, ck) -> dict:
        req = {"code": code, "timeout": self.timeout_s}
        if tests is not None:
            req["tests"] = tests
        else:
            e = self.index[reference]
            req.update(file=e["file"], offset=e["offset"], length=e["length"], sha256=e["sha256"],
                       public_only=bool(public_only))
        k = self.pick_worker(reference)
        try:
            out = await self._run_retrying(req, k)
            cpu, wall = float(out.get("cpu_s") or 0), float(out.get("wall_s") or 0)
            if self.timeout_retry and is_timeout_verdict(out):
                first = out
                out = await self._run_retrying(req, k, exclusive=True)     # the same program, the pool idle
                cpu, wall = cpu + float(out.get("cpu_s") or 0), wall + float(out.get("wall_s") or 0)
                flipped = int(out["passed"]) != int(first["passed"]) or \
                    (out.get("fail") or {}).get("error_code") != (first.get("fail") or {}).get("error_code")
                self.n_timeout_retries += 1
                self.n_timeout_flips += int(flipped)
                out["tle_retry"] = {"first": {"passed": int(first["passed"]),
                                              "error_code": (first.get("fail") or {}).get("error_code"),
                                              "wall_s": first.get("wall_s")},
                                    "isolated": True, "flipped": bool(flipped),
                                    "passed_changed": int(out["passed"]) != int(first["passed"])}
                out["cpu_s"], out["wall_s"] = round(cpu, 3), round(wall, 3)
        except GradingFault:
            self.n_faults += 1
            raise
        out["executed"] = True
        self.n_executed += 1
        self.cpu_s += cpu
        self.wall_s += wall
        self.cache[ck] = {k2: out.get(k2) for k2 in ("ok", "passed", "n_tests", "n_ran", "fail", "tle_retry")}
        out["cache_key"] = list(ck)
        return out

    async def grade_text(self, text: str | None, reference: str, **kw) -> dict:
        code = program_of(text)
        r = await self.grade_program(code, reference, **kw)
        r["code_sha"] = _sha(code)
        return r

    async def grade_many(self, jobs: list) -> list:
        """[(code, reference, kwargs)] -> results in order (CPU-parallel over the workers); faults are returned as
        GradingFault instances, not raised."""
        return await asyncio.gather(*(self.grade_program(c, r, **kw) for c, r, kw in jobs), return_exceptions=True)

    def run_sync(self, coro_fn):
        """Run coro_fn() on a private event loop in a helper thread (usable inside a running loop); the loop's
        workers are stopped afterwards."""
        box = {}

        def run():
            async def wrap():
                try:
                    return await coro_fn()
                finally:
                    await self.aclose()
            try:
                box["r"] = asyncio.run(wrap())
            except BaseException as e:  # noqa: BLE001
                box["e"] = e
        th = threading.Thread(target=run)
        th.start()
        th.join()
        if "e" in box:
            raise box["e"]
        return box["r"]

    def grade_text_sync(self, text, reference, **kw) -> dict:
        return self.run_sync(lambda: self.grade_text(text, reference, **kw))


def is_timeout_verdict(out: dict) -> bool:
    """A failed verdict whose cause is wall time (-3 time limit, -1 global timeout / test process ended)."""
    f = out.get("fail") or {}
    return int(out.get("passed") or 0) == 0 and f.get("error_code") in TIMEOUT_CODES


def read_log(path: Path) -> list:
    """Lines of an lcb_grades.jsonl; a truncated LAST line (writer killed mid-line) is skipped, a corrupt earlier
    line raises SystemExit."""
    lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    out = []
    for i, x in enumerate(lines):
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise SystemExit(f"rse.lcb.grade: {path} line {i + 1} is corrupt (not the last line)") from None
    return out


def retry_report(path: Path) -> dict:
    """Counts of the isolated time-limit re-runs recorded in an lcb_grades.jsonl (executed lines only)."""
    rs = [r for r in read_log(path) if r.get("executed") and r.get("tle_retry")] if Path(path).is_file() else []
    return {"timeout_retried": len(rs), "verdict_changed": sum(bool(r["tle_retry"].get("flipped")) for r in rs),
            "passed_changed": sum(bool(r["tle_retry"].get("passed_changed")) for r in rs),
            "to_pass": sum(int(r.get("passed") or 0) for r in rs)}


def make_grader(mock: bool, out: Path | None = None, index: dict | None = None, backend: str | None = None,
                **kw) -> LcbGrader:
    """The stage grader. A real (non-mock) run refuses the fake backend, and its tests index must be the one the
    split manifest records (sha256)."""
    from rse.lcb import config as L
    from rse.lcb import items as IT
    b = backend or backend_default(mock)
    if b == "fake" and not mock:
        raise SystemExit("rse.lcb.grade: the fake grader (RSE_LCB_SANDBOX=fake) is for mock runs only")
    if index is None and b != "fake":
        from rse.lcb import sets as SE
        index = IT.load_tests_index(want_sha=SE.manifest()["source"]["tests_index"]["sha256"])
    procs = kw.pop("procs", None)
    g = LcbGrader(b, index=index, procs=L.grade_procs() if procs is None else procs,
                  log_path=(Path(out) / LOG_NAME) if out else None,
                  fault_log=(Path(out) / "grading_faults.jsonl") if out else None, **kw)
    return g


# ---------------------------------------------------------------- fw01.gen integration
def install(G, grader: LcbGrader):
    """Swap fw01.gen's graders for the LCB grader (module doc) -> restore(). Every grading call carries its unit
    (rse.grading.UNIT: job, item, block / phase) so the fault log is settled by rse.grading.resolve / unresolved.

    Never idles a GPU slot: the post wrapper STARTS the grading tasks of a response's finished choices and returns at
    once (gen_block releases the replica's concurrency slot right after post); gen_block's next awaited call,
    Tok.close (the </think> ids), waits for those tasks, so fw01.gen's synchronous grade() then reads the cache."""
    from rse import grading as GR
    cache: dict = {}                              # (unit key, text sha) -> grade
    stop_texts: dict = {}                         # unit key -> {text sha}
    pending: dict = {}                            # unit key -> [asyncio.Task]
    old = (G.grade, G.grade_legacy, G.gen_block, G.bf_one, G.post, G.Tok.close)
    gen_block0, bf_one0, post0, close0 = G.gen_block, G.bf_one, G.post, G.Tok.close
    grader.identity_digest()                      # computed once here (the cache key), not inside the event loop
    stats = {"graded": 0, "faults": 0, "truncated_ungraded": 0, "seeded_from_log": grader.seed_cache(),
             "fault_retries": 0, "timeout_retried": 0, "timeout_verdict_changed": 0, "timeout_passed_changed": 0}

    def fault(unit, why, text, ref):
        stats["faults"] += 1
        GR._append(grader.fault_log, {"type": "fault", "ts": time.strftime("%F %T"), "unit": unit, "kind": "lcb",
                                      "error": why, "text_sha256": _sha(str(text)), "reference": str(ref)[:200]})

    def log(rec):
        if grader.log_path is not None:
            with open(grader.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    async def grade_one(unit, uk, ref, k, text):
        try:
            g = await grader.grade_text(text, ref)
        except GradingFault as e:
            stats["fault_retries"] = grader.n_fault_retries
            fault(unit, str(e), text, ref)
            raise
        cache[(uk, _sha(text))] = int(g["passed"])
        stats["graded"] += 1
        stats["fault_retries"] = grader.n_fault_retries
        tr = g.get("tle_retry") if g.get("executed") else None
        if tr:
            stats["timeout_retried"] += 1
            stats["timeout_verdict_changed"] += int(bool(tr.get("flipped")))
            stats["timeout_passed_changed"] += int(bool(tr.get("passed_changed")))
        log({"job": unit.get("job"), "item": unit.get("item"), "block": unit.get("block"), "k": k,
             "j": int(unit.get("block_n") or 2) * int(unit.get("block")) + k, "finish": "stop",
             "text_sha": _sha(text), "code_sha": g.get("code_sha"), "passed": int(g["passed"]),
             "n_tests": g.get("n_tests"), "n_ran": g.get("n_ran"), "fail": g.get("fail"),
             "cpu_s": g.get("cpu_s"), "wall_s": g.get("wall_s"), "executed": g.get("executed"),
             "cached": bool(g.get("cached")), "cache_key": g.get("cache_key"), "backend": grader.backend,
             "tle_retry": g.get("tle_retry"), "attempts": g.get("attempts"), "grader_id": grader.identity_digest(),
             "ts": time.strftime("%F %T")})

    async def post(client, url, body, *, timeout, **kw):
        r = await post0(client, url, body, timeout=timeout, **kw)
        unit = GR.UNIT.get()
        if not str(url).endswith("/chat/completions") or unit is None or unit.get("phase") != "natural":
            return r
        ref = REF.get()
        uk = GR.unit_key(unit)
        tasks = []
        for ch in sorted(r.get("choices") or [], key=lambda c: c.get("index", 0)):
            if ch.get("finish_reason") != "stop":
                continue
            text = (ch.get("message") or {}).get("content") or ""
            stop_texts.setdefault(uk, set()).add(_sha(text))
            t = asyncio.ensure_future(grade_one(unit, uk, ref, int(ch.get("index", 0)), text))
            t.add_done_callback(lambda f: f.cancelled() or f.exception())
            tasks.append(t)
        pending[uk] = tasks
        return r

    async def close(self, client, ep, model):
        unit = GR.UNIT.get()
        if unit is not None and unit.get("phase") == "natural":
            ts = pending.pop(GR.unit_key(unit), [])
            if ts:
                res = await asyncio.gather(*ts, return_exceptions=True)
                bad = [x for x in res if isinstance(x, BaseException)]
                if bad:
                    raise bad[0]
        return await close0(self, client, ep, model)

    def grade(text, ref):
        unit = GR.UNIT.get()
        uk = GR.unit_key(unit) if unit else None
        k = (uk, _sha(str(text or "")))
        if k in cache:
            return cache[k]
        if uk is not None and k[1] in stop_texts.get(uk, set()):
            raise GradingFault("a finished sample's grade is missing from the cache")     # never a silent 0
        if unit is None:                       # outside a generation unit (direct use): grade now
            return int(grader.grade_text_sync(text, ref)["passed"])
        stats["truncated_ungraded"] += 1
        return 0                               # a truncated sample's reading: T whatever the grade (module doc)

    async def gen_block(client, ep, job, tok, item_id, block, timeout):
        t = GR.UNIT.set({"job": job.out.name, "item": item_id, "block": int(block), "block_n": int(job.block_n),
                         "phase": "natural"})
        t2 = REF.set((job.items.get(item_id) or {}).get("reference"))
        try:
            return await gen_block0(client, ep, job, tok, item_id, block, timeout)
        finally:
            uk = GR.unit_key(GR.UNIT.get())
            pending.pop(uk, None)
            stop_texts.pop(uk, None)
            for kk in [x for x in cache if x[0] == uk]:
                cache.pop(kk, None)
            GR.UNIT.reset(t)
            REF.reset(t2)

    async def bf_one(client, ep, job, tok, item_id, j, cap, timeout, completion, prompt_ids):
        t = GR.UNIT.set({"job": job.out.name, "item": item_id, "j": int(j), "cap": int(cap), "phase": "bf"})
        try:
            return await bf_one0(client, ep, job, tok, item_id, j, cap, timeout, completion, prompt_ids)
        finally:
            GR.UNIT.reset(t)

    G.grade, G.grade_legacy, G.gen_block, G.bf_one, G.post, G.Tok.close = grade, grade, gen_block, bf_one, post, close

    def restore():
        G.grade, G.grade_legacy, G.gen_block, G.bf_one, G.post, G.Tok.close = old
        grader.close()
    restore.stats = stats
    restore.grader = grader
    return restore


# ---------------------------------------------------------------- self-check (step A4)
def lookup_program(public_tests: list, fn_name: str | None) -> str:
    """A program that answers exactly the PUBLIC tests by table lookup (passes them; fails any other input)."""
    if fn_name:
        tab = {json.dumps([json.loads(x) for x in t["input"].split("\n")]): json.loads(t["output"])
               for t in public_tests}
        return ("import json\n_T = json.loads(" + repr(json.dumps(tab)) + ")\n\n"
                f"class Solution:\n    def {fn_name}(self, *args):\n        return _T.get(json.dumps(list(args)))\n")
    tab = {t["input"].strip(): t["output"] for t in public_tests}
    return ("import sys, json\n_T = json.loads(" + repr(json.dumps(tab)) + ")\n"
            "print(_T.get(sys.stdin.read().strip(), ''))\n")


WRONG = {"syntax_error": "def broken(:\n    pass\n", "runtime_error": "raise RuntimeError('selfcheck')\n",
         "constant": "print(-987654321)\n", "infinite_loop": "while True:\n    pass\n"}


def _wrong_program(kind: str, fn_name: str | None) -> str:
    if fn_name and kind in ("constant", "infinite_loop", "runtime_error"):
        body = {"constant": "return -987654321", "infinite_loop": "while True:\n            pass",
                "runtime_error": "raise RuntimeError('selfcheck')"}[kind]
        return f"class Solution:\n    def {fn_name}(self, *args):\n        {body}\n"
    return WRONG[kind]


def selfcheck_problems(n: int = 20) -> list:
    """n L_S problems (half stdin, half functional), ordered by sha256('lcb:selfcheck|' + id), errata and problems
    without public tests left out. Rows from the normalised file (public data only)."""
    from rse.lcb import config as L
    from rse.lcb import items as IT
    from rse.lcb import sets as SE
    ids = set(SE.load("L_S")["ids"])
    rows = []
    with open(L.processed_dir() / L.NORMALISED) as f:
        for line in f:
            m = IT.ID_RE.search(line)
            if m and m.group(1) in ids:
                rows.append(IT.row_of(json.loads(line)))
    rows = [r for r in rows if r["metadata"]["public_tests"] and not r["metadata"].get("errata")]
    rows.sort(key=lambda r: hashlib.sha256(f"lcb:selfcheck|{r['id']}".encode()).hexdigest())
    fn = [r for r in rows if r["metadata"]["fn_name"]][: n // 2]
    sd = [r for r in rows if not r["metadata"]["fn_name"]][: n - len(fn)]
    return sorted(fn + sd, key=lambda r: r["id"])


def selfcheck(grader: LcbGrader, n: int = 20) -> dict:
    """Pass/fail agreement on n L_S problems (the raw data holds no reference solutions, see `limits`)."""
    probs = selfcheck_problems(n)
    jobs, exp = [], []
    for r in probs:
        m = r["metadata"]
        fn = m["fn_name"]
        lk = lookup_program(m["public_tests"], fn)
        fenced = f"<think>draft:\n```python\nprint('draft')\n```\n</think>\nFinal answer:\n```python\n{lk}```\n"
        jobs += [(program_of(fenced), r["id"], {"public_only": True}),
                 (lk, r["id"], {}),
                 (program_of("no code block here"), r["id"], {})]
        exp += [(r["id"], "lookup(public) in model-style answer, public tests", 1),
                (r["id"], "lookup(public), public + hidden tests", 0),
                (r["id"], "answer without a fenced block", 0)]
        for kind in WRONG:
            jobs.append((_wrong_program(kind, fn), r["id"], {}))
            exp.append((r["id"], f"wrong: {kind}", 0))
    t0 = time.time()
    res = grader.run_sync(lambda: grader.grade_many(jobs))
    rows, agree, faults = [], 0, 0
    for (i, what, want), g in zip(exp, res):
        if isinstance(g, BaseException):
            faults += 1
            rows.append({"id": i, "case": what, "expected": want, "got": "FAULT", "error": str(g)[:200]})
            continue
        ok = int(g["passed"]) == want
        agree += ok
        rows.append({"id": i, "case": what, "expected": want, "got": int(g["passed"]), "agree": ok,
                     "n_tests": g.get("n_tests"), "fail": (g.get("fail") or {}).get("category")})
    # infrastructure faults must surface as faults, never as wrong answers
    fault_checks = {}
    if grader.backend != "fake" and probs:
        e = dict(grader.index[probs[0]["id"]], sha256="0" * 64)
        bad = LcbGrader(grader.backend, index={"x": e}, raw_dir=grader.raw_dir, procs=1, lcb_path=grader.lcb_path,
                        image=grader.image, python=grader.python)
        try:
            bad.run_sync(lambda: bad.grade_program("print(1)", "x"))
            fault_checks["tests_index_hash_mismatch"] = "NOT DETECTED"
        except GradingFault as ex:
            fault_checks["tests_index_hash_mismatch"] = f"fault (ok): {str(ex)[:120]}"
        try:
            grader.run_sync(lambda: grader.grade_program("print(1)", "lcb/not-a-problem"))
            fault_checks["unknown_problem"] = "NOT DETECTED"
        except GradingFault as ex:
            fault_checks["unknown_problem"] = f"fault (ok): {str(ex)[:120]}"
    hidden = [r for r in rows if r["case"].startswith("lookup(public), public") and isinstance(r.get("n_tests"), int)]
    by_case = {}
    for r in rows:
        c = by_case.setdefault(r["case"], {"n": 0, "agree": 0})
        c["n"] += 1
        c["agree"] += int(bool(r.get("agree")))
    return {"backend": grader.backend, "identity": grader.identity(), "n_problems": len(probs),
            "problems": [r["id"] for r in probs], "cases": len(rows), "agree": agree, "faults": faults,
            "all_agree": agree == len(rows) and faults == 0 and all(v.startswith("fault (ok)")
                                                                     for v in fault_checks.values()),
            "by_case": by_case, "fault_checks": fault_checks,
            "hidden_tests_loaded": sum(1 for r in hidden if r["n_tests"] > 0), "seconds": round(time.time() - t0, 1),
            "rows": rows,
            "verifies": ["the tests index resolves every problem to its raw line (sha256 checked) and the hidden tests "
                         "decode (restricted unpickler) and run: the lookup program passes the public tests and fails "
                         "once the hidden tests are added",
                         "stdin and functional (class Solution + fn_name) execution paths, answer-region and "
                         "last-fenced-block extraction (a decoy block inside <think> is ignored)",
                         "wrong programs (syntax error, runtime error, wrong constant, infinite loop = TLE at the 6 s "
                         "per-test limit) are graded wrong; an answer without a fenced block is wrong without running",
                         "infrastructure faults (index hash mismatch, unknown problem) raise faults, not wrong answers"],
            "limits": ["no known-correct full solution exists in the raw data (code_generation_lite ships none), so "
                       "the check cannot show that a CORRECT program passes the hidden tests; that relies on the "
                       "official evaluator code being used unchanged (testing_util.run_test at the pinned commit)",
                       "timing-sensitive verdicts (a program near the 6 s limit) are not exercised",
                       "the docker backend is exercised only where Docker runs (not on the laptop)"]}
