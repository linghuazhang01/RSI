"""iter-2 v3 LiveCodeBench grader, scoring integration and health check, CPU only.

NON-mock paths (earlier audits found mock-only tests hiding real-mode crashes): the sandboxed local grader runs real
tiny programs (stdin and functional), real LCB problems (tests index -> raw line -> restricted unpickle), faults are
faults; fw01.gen's real gen_block runs against a fake HTTP layer with the LCB grader installed (finished samples
graded, truncated samples T and not executed, identical programs executed once, a fault blocks the unit and the
completion record); the context check and job building on the real item files with a stub tokenizer. Mock: the whole
prepare / guard / health / health-report chain in a temp run dir."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import pickle
import sys
import zlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.lcb import config as L  # noqa: E402
from rse.lcb import grade as LG  # noqa: E402

need_runner = pytest.mark.skipif(not (L.LCB_RUNNER / "lcb_runner").exists(), reason="lcb_runner missing")
need_raw = pytest.mark.skipif(not (L.raw_dir() / "test6.jsonl").exists() or not (L.processed_dir() / L.TESTS_INDEX).exists(),
                              reason="raw LiveCodeBench files / tests index missing")
STDIN = {"inputs": ["1 2\n", "3 4\n"], "outputs": ["3\n", "7\n"], "fn_name": None}
FUNC = {"inputs": ["[1, 2, 3]", "[5]"], "outputs": ["6", "5"], "fn_name": "total"}


def run(coro, grader=None):
    async def go():
        try:
            return await coro
        finally:
            if grader is not None:
                await grader.aclose()
    return asyncio.run(go())


@pytest.fixture
def grader():
    g = LG.LcbGrader("local", index={}, procs=2)
    yield g
    g.close()


# ---------------------------------------------------------------- grader on tiny programs (real execution)
@need_runner
def test_local_grader_stdin_and_functional(grader):
    async def go():
        ok = await grader.grade_program("a, b = map(int, input().split())\nprint(a + b)", "t", tests=STDIN)
        wa = await grader.grade_program("print(0)", "t", tests=STDIN)
        fn = await grader.grade_program("class Solution:\n    def total(self, xs):\n        return sum(xs)\n", "f",
                                        tests=FUNC)
        fw = await grader.grade_program("class Solution:\n    def total(self, xs):\n        return 0\n", "f",
                                        tests=FUNC)
        miss = await grader.grade_program("class Solution:\n    def other(self, xs):\n        return 0\n", "f",
                                          tests=FUNC)
        await grader.aclose()
        return ok, wa, fn, fw, miss
    ok, wa, fn, fw, miss = run(go())
    assert ok["passed"] == 1 and ok["n_tests"] == 2 and ok["executed"]
    assert wa["passed"] == 0 and wa["fail"]["category"] == "Wrong Answer" and wa["fail"]["public"]
    assert fn["passed"] == 1 and fw["passed"] == 0 and miss["passed"] == 0


@need_runner
def test_tle_is_wrong_and_cache_executes_once(grader):
    async def go():
        a = await grader.grade_program("while True:\n    pass\n", "t", tests=STDIN)
        b = await grader.grade_program("while True:\n    pass\n", "t", tests=STDIN)
        await grader.aclose()
        return a, b
    a, b = run(go())
    assert a["passed"] == 0 and a["fail"]["category"] == "Time Limit Exceeded"
    assert b.get("cached") and grader.n_executed == 1 and grader.n_cache_hits == 1


@need_runner
def test_infrastructure_faults_are_faults(tmp_path):
    g = LG.LcbGrader("local", index={"x": {"file": "nope.jsonl", "offset": 0, "length": 10, "sha256": "0" * 64}},
                     raw_dir=tmp_path, procs=1)
    with pytest.raises(LG.GradingFault):
        g.run_sync(lambda: g.grade_program("print(1)", "x"))
    with pytest.raises(LG.GradingFault, match="no tests index entry"):
        g.run_sync(lambda: g.grade_program("print(1)", "unknown"))
    g2 = LG.LcbGrader("local", index={}, procs=1, outer_margin_s=-1000)  # a limit that is always exceeded
    with pytest.raises(LG.GradingFault, match="timeout"):
        g2.run_sync(lambda: g2.grade_program("print(1)", "t", tests=STDIN))
    from rse import grading as GR
    assert LG.GradingFault is GR.GradingFault
    assert g.n_faults == 1 and g2.n_faults == 1


def test_no_code_block_is_wrong_without_execution():
    g = LG.LcbGrader("local", index={}, procs=1)
    r = g.run_sync(lambda: g.grade_text("I think the answer is 3.", "t"))
    assert r["passed"] == 0 and r["executed"] is False and g.n_executed == 0


def test_fake_grader_deterministic():
    assert LG.fake_grade("print(1)", "a") == LG.fake_grade("print(1)", "a")
    assert LG.fake_grade("", "a") == 0


@need_runner
@need_raw
def test_real_problem_public_vs_hidden():
    from rse.lcb import items as IT
    idx = IT.load_tests_index()
    g = LG.LcbGrader("local", index=idx, procs=2)
    # abc387_b (test6): the sum of the 9x9 table entries that are not X
    prog = "x = int(input())\nprint(sum(i * j for i in range(1, 10) for j in range(1, 10) if i * j != x))\n"
    pub = next(json.loads(x)["metadata"]["public_tests"] for x in (L.processed_dir() / L.NORMALISED).open()
               if '"lcb/abc387_b"' in x)
    lookup = LG.lookup_program(pub, None)

    async def go():
        a = await g.grade_program(prog, "lcb/abc387_b")
        b = await g.grade_program(lookup, "lcb/abc387_b", public_only=True)
        c = await g.grade_program(lookup, "lcb/abc387_b")
        await g.aclose()
        return a, b, c
    a, b, c = run(go())
    assert a["passed"] == 1 and a["n_tests"] > a["n_public"] == 3           # a correct program passes hidden tests
    assert b["passed"] == 1 and c["passed"] == 0 and not c["fail"]["public"]
    assert "public_case" not in c["fail"]                                   # no hidden-test text in the summary


# ---------------------------------------------------------------- fw01.gen real gen_block + installed grader
def _tiny_raw(tmp: Path) -> dict:
    priv = [{"input": "5 7\n", "output": "12\n", "testtype": "stdin"},
            {"input": "100 -1\n", "output": "99\n", "testtype": "stdin"}]
    row = {"question_id": "tiny_1", "public_test_cases": json.dumps([{"input": "1 2\n", "output": "3\n",
                                                                       "testtype": "stdin"}]),
           "private_test_cases": base64.b64encode(zlib.compress(pickle.dumps(json.dumps(priv)))).decode(),
           "metadata": "{}"}
    line = (json.dumps(row) + "\n").encode()
    (tmp / "tiny.jsonl").write_bytes(line)
    return {"lcb/tiny_1": {"file": "tiny.jsonl", "line": 0, "offset": 0, "length": len(line),
                           "sha256": hashlib.sha256(line).hexdigest()}}


CLOSE = 999


def _fake_post(contents: list, cap: int):
    """fw01.gen.post stand-in: /chat/completions returns the given (finish, content) choices; /tokenize the
    </think> id; /detokenize a text."""
    async def post(client, url, body, *, timeout, retries=6):
        if url.endswith("/chat/completions"):
            chs = []
            for k, (fin, content) in enumerate(contents):
                n = 50 if fin == "stop" else cap
                ids = [1] * 10 + [CLOSE] + [2] * (n - 11)
                chs.append({"index": k, "finish_reason": fin, "token_ids": ids,
                            "message": {"content": content, "reasoning_content": "thinking"}})
            return {"choices": chs, "prompt_token_ids": [7, 7, 7]}
        if url.endswith("/tokenize"):
            return {"tokens": [CLOSE]}
        if url.endswith("/detokenize"):
            return {"prompt": "cut answer text ```python\nprint(3)\n```"}
        raise AssertionError(url)
    return post


def _job(G, stage: Path, cap: int):
    spec = {"model": "zero", "out": str(stage / "gen" / "zero__s0"), "ids": ["lcb/tiny_1"], "blocks": [0],
            "block_n": 2, "cap": cap, "orig_caps": [], "bf": [], "runtime": {"test": True}, "keep_tokens": False,
            "dataset": L.DATASET}
    items = {"lcb/tiny_1": {"messages": [{"role": "user", "content": "add"}], "reference": "lcb/tiny_1"}}
    return G.Job(spec, items)


@need_runner
def test_gen_block_with_installed_grader(tmp_path, monkeypatch):
    from fw01 import gen as G
    from rse import grading as GR
    idx = _tiny_raw(tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    good = "Here:\n```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    monkeypatch.setattr(G, "post", _fake_post([("stop", good), ("length", "partial ```python\nprint(3)\n```")], 400))
    g = LG.LcbGrader("local", index=idx, raw_dir=tmp_path, procs=2, log_path=stage / LG.LOG_NAME,
                     fault_log=stage / GR.FAULTS)
    restore = LG.install(G, g)
    try:
        job = _job(G, stage, 400)
        run(G.gen_block(None, G.Endpoint("http://fake/v1", 4), job, G.Tok(), "lcb/tiny_1", 0, 60), g)
    finally:
        stats = dict(restore.stats)
        restore()
    assert G.post is not None and G.Tok.close.__name__ == "close"
    rec = json.loads((stage / "gen" / "zero__s0" / "records.jsonl").read_text().splitlines()[-1])
    s0, s1 = sorted(rec["samples"], key=lambda s: s["j"])
    assert s0["finish"] == "stop" and s0["correct"] == 1
    assert s1["finish"] == "length" and s1["correct"] is None                # T: never graded as an answer
    assert stats["graded"] == 1 and stats["truncated_ungraded"] >= 1 and g.n_executed == 1
    lines = [json.loads(x) for x in (stage / LG.LOG_NAME).read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["passed"] == 1 and lines[0]["n_tests"] == 3 and lines[0]["j"] == 0
    from rse.i2.outcomes import outcome
    assert outcome(s0, 400) == "C" and outcome(s1, 400) == "T"


@need_runner
def test_identical_programs_run_once_and_wrong_is_W(tmp_path, monkeypatch):
    from fw01 import gen as G
    idx = _tiny_raw(tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    wrong = "```python\nprint(3)\n```"                                       # passes the public test only
    monkeypatch.setattr(G, "post", _fake_post([("stop", wrong), ("stop", "again:\n" + wrong)], 400))
    g = LG.LcbGrader("local", index=idx, raw_dir=tmp_path, procs=2, log_path=stage / LG.LOG_NAME)
    restore = LG.install(G, g)
    try:
        run(G.gen_block(None, G.Endpoint("http://fake/v1", 4), _job(G, stage, 400), G.Tok(), "lcb/tiny_1", 0, 60), g)
    finally:
        restore()
    rec = json.loads((stage / "gen" / "zero__s0" / "records.jsonl").read_text().splitlines()[-1])
    assert [s["correct"] for s in rec["samples"]] == [0, 0]
    assert g.n_executed == 1 and g.n_cache_hits == 1
    fails = [json.loads(x)["fail"] for x in (stage / LG.LOG_NAME).read_text().splitlines()]
    assert fails[0]["public"] is False and "public_case" not in fails[0]


@need_runner
def test_grading_fault_blocks_unit_and_completion(tmp_path, monkeypatch):
    from fw01 import gen as G
    from rse import grading as GR
    idx = _tiny_raw(tmp_path)
    idx["lcb/tiny_1"]["sha256"] = "f" * 64                                   # corrupted tests index
    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setattr(G, "post", _fake_post([("stop", "```python\nprint(3)\n```"), ("stop", "x")], 400))
    g = LG.LcbGrader("local", index=idx, raw_dir=tmp_path, procs=1, fault_log=stage / GR.FAULTS)
    restore = LG.install(G, g)
    try:
        with pytest.raises(GR.GradingFault):
            run(G.gen_block(None, G.Endpoint("http://fake/v1", 4), _job(G, stage, 400), G.Tok(), "lcb/tiny_1", 0, 60), g)
    finally:
        restore()
    rp = stage / "gen" / "zero__s0" / "records.jsonl"
    assert not rp.exists() or not rp.read_text().strip()                    # the unit was not saved
    assert len(GR.unresolved(stage)) == 1                                   # completion is blocked


# ---------------------------------------------------------------- real item files: context check, jobs
class StubTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        assert enable_thinking and not tokenize
        return "".join(f"<|{m['role']}|>{m['content']}" for m in msgs) + "<|assistant|><think>\n"

    def __call__(self, txt, add_special_tokens=False):
        return {"input_ids": list(range(max(1, len(txt) // 4)))}


@pytest.fixture(scope="module")
def items_dir(tmp_path_factory):
    from rse.lcb import items as IT
    if not (L.processed_dir() / L.NORMALISED).exists() or not L.MANIFEST.exists():
        pytest.skip("LCB data missing")
    d = tmp_path_factory.mktemp("lcb_items_h")
    IT.export(d)
    return d


def test_context_check_and_jobs_real_items(items_dir, tmp_path, monkeypatch):
    from rse.lcb import score as LS
    from rse.lcb import sets as SE
    monkeypatch.setenv(L.ITEMS_ENV, str(items_dir))
    ids = SE.load("L_S")["ids"][:5] + SE.load("L_E")["ids"][:5]
    r = LS.check_context(ids, "L_S+L_E", L.CAP_80K, mock=False, tokenizer=StubTok())
    assert r["max_prompt_tokens"] > 50 and r["need"] <= 131072
    with pytest.raises(SystemExit, match="max_model_len"):
        LS.check_context(ids, "L_S+L_E", 131072, mock=False, tokenizer=StubTok())
    with pytest.raises(PermissionError):
        LS.load_items("L_T")
    specs = [{"model": "zero", "out": str(tmp_path / "gen" / "zero__s0"), "ids": ids, "blocks": [0, 1],
              "block_n": 2, "cap": L.CAP_80K, "orig_caps": [], "bf": [], "runtime": {"t": 1},
              "dataset": L.DATASET, "keep_tokens": False}]
    jobs = LS.build_jobs(specs, "L_S+L_E", mock=False)
    assert len(jobs) == 1 and set(jobs[0].items) == set(ids) and jobs[0].lock_info["dataset"] == L.DATASET
    with pytest.raises(SystemExit, match="no item row"):
        LS.build_jobs([dict(specs[0], ids=ids + ["lcb/nope"])], "L_S+L_E", mock=False)


def test_seed_rules_and_shards():
    from rse.lcb import score as LS
    a = LS.with_blocks([{"name": "cand", "kind": "candidate"}, {"name": "z", "kind": "zero"}],
                       {"cand": [0, 1], "z": [2, 3]})
    with pytest.raises(SystemExit, match="below"):
        LS.check_lcb_seed_rules(a, "eval", "L_E", L.SELECTION)
    b = LS.with_blocks(a, {"cand": [2, 3], "z": [4, 5]})
    with pytest.raises(SystemExit, match="selection"):
        LS.check_lcb_seed_rules(b, "eval", "L_E", None)
    LS.check_lcb_seed_rules(b, "eval", "L_E", L.SELECTION)
    LS.check_lcb_seed_rules(a, "health", "L_S+L_E", None)
    ids = [f"x{k}" for k in range(50)]
    sh = LS.shard_of(ids, 7)
    cnt = [sum(1 for v in sh.values() if v == k) for k in range(7)]
    assert max(cnt) - min(cnt) <= 1 and sh == LS.shard_of(list(reversed(ids)), 7)


# ---------------------------------------------------------------- mock health chain
@pytest.fixture(scope="module")
def mock_run(tmp_path_factory):
    if not (L.processed_dir() / L.NORMALISED).exists() or not L.MANIFEST.exists():
        pytest.skip("LCB data missing")
    from rse.lcb import health as H
    from rse.lcb import items as IT
    rd = tmp_path_factory.mktemp("lcb_mock_run")
    d = tmp_path_factory.mktemp("lcb_mock_items")
    IT.export(d)
    os.environ[L.ITEMS_ENV] = str(d)                 # never the repo's default items dir
    os.environ.setdefault("RSI_GDN_PREFILL_BACKEND", "triton")
    H.prepare(rd, True)
    H.guard(rd, [0, 1, 2], True)
    meta = H.health(rd, [0, 1, 2], True)
    assert meta["errors"] == 0
    return rd


def test_mock_health_report(mock_run):
    from rse.lcb import health as H
    from rse.lcb import sets as SE
    r = H.report(mock_run, True)
    h = json.loads((mock_run / "analysis" / "health.json").read_text())
    n = len(SE.load("L_S")["ids"]) + len(SE.load("L_E")["ids"])
    assert h["n_items"] == n and h["trajectories"] == n * 4 and h["cap"] == L.CAP_80K
    assert set(h["prefix"]) == {str(c) for c in L.REPORT_CAPS}
    assert [g["metric"][:4] for g in h["gate"]][:3] == ["W sh", "T sh", "hard"]
    hs = h["hard_set"]["L_E"]
    assert set(hs["ids"]) <= set(SE.load("L_E")["ids"]) and hs["selection"]["blocks"] == [0, 1]
    assert "ARE the hard-set selection samples" in h["selection_note"]
    assert len((mock_run / "analysis" / "health_w_audit.jsonl").read_text().splitlines()) == 30
    assert "per_replica" in h["efficiency"] and "trajectories_per_gpu_hour" in h["efficiency"]
    assert "MOCK RUN" in (mock_run / "analysis" / "health.md").read_text()
    assert r["hard"]["L_E"] == hs["n"]


def test_mock_health_resume_skips_and_lock_refusals(mock_run, monkeypatch):
    from rse.lcb import health as H
    led = (mock_run / "health" / "throughput.jsonl").read_text()
    r = H.health(mock_run, [0, 1, 2], True)
    assert r.get("skipped_complete") and (mock_run / "health" / "throughput.jsonl").read_text() == led
    monkeypatch.setenv(L.CONCURRENCY_ENV, "7")
    with pytest.raises(SystemExit, match="lcb_concurrency"):
        H.lock(mock_run, True)
    monkeypatch.delenv(L.CONCURRENCY_ENV)
    from rse.lcb import score as LS
    rec = LS.records(mock_run / "health", "zero")
    from rse.lcb import sets as SE
    assert len(rec.samples) == len(SE.load("L_S")["ids"]) + len(SE.load("L_E")["ids"]) and rec.seed == 42 and rec.block_n == 2
    with pytest.raises(SystemExit):
        LS.records(mock_run / "health", "nope")


# ================================================================ 2026-12-10 audit fixes (impl-audit-lcb)
need_data = pytest.mark.skipif(not (L.processed_dir() / L.NORMALISED).exists() or not L.MANIFEST.exists(),
                               reason="LCB data missing")


def _norm_row(i, diff="easy", plat="atcoder"):
    return json.dumps({"id": i, "prompt": "p", "metadata": {"platform": plat, "difficulty": diff, "contest_id": "c1",
                                                           "contest_date": "2024-01-01", "testtype": "stdin"}})


def test_problems_meta_never_parses_other_rows(tmp_path):
    """A line is json-parsed only when its id is wanted: an unparsable L_T line is never touched."""
    from rse.lcb import sets as SE
    p = tmp_path / "n.jsonl"
    p.write_text("\n".join([_norm_row("lcb/A"), '{"id": "lcb/T1", "metadata": BROKEN', _norm_row("lcb/B", "hard")])
                 + "\n")
    got = SE.problems_meta(["lcb/A", "lcb/B", "lcb/missing"], p)
    assert sorted(got) == ["lcb/A", "lcb/B"] and got["lcb/B"]["difficulty"] == "hard"
    with pytest.raises(json.JSONDecodeError):
        SE.problems_meta(["lcb/T1"], p)                    # the same line IS parsed when wanted


@need_data
def test_problems_meta_matches_problems_on_real_file():
    from rse.lcb import sets as SE
    ids = SE.load("L_S")["ids"][:40] + SE.load("L_E")["ids"][:40]
    full = {p["id"]: p for p in SE.problems()}
    assert SE.problems_meta(ids) == {i: full[i] for i in ids}


def test_lpt_shards_balance_and_order():
    from rse.lcb import score as LS
    ids = [f"x{k:03d}" for k in range(60)]
    cost = {i: (40000.0 if k % 7 == 0 else 8000.0 if k % 3 else 20000.0) for k, i in enumerate(ids)}
    sh = LS.shard_of(ids, 7, cost)
    load = [sum(cost[i] for i in ids if sh[i] == k) for k in range(7)]
    assert max(load) - min(load) <= max(cost.values())               # LPT bound
    assert sh == LS.shard_of(list(reversed(ids)), 7, cost)             # order-independent
    rr = LS.shard_of(ids, 7)                                           # equal costs: counts within 1
    cnt = [sum(1 for v in rr.values() if v == k) for k in range(7)]
    assert max(cnt) - min(cnt) <= 1
    pri = LS.prior_cost(["a", "b", "c"], {"a": {"difficulty": "hard", "platform": "codeforces"},
                                           "b": {"difficulty": "easy", "platform": "leetcode"}})
    assert pri["a"] > pri["c"] > pri["b"]


def _gen_job(G, tmp, name, ids, **spec):
    items = {i: {"messages": [{"role": "user", "content": i}], "reference": i} for i in ids}
    s = dict({"model": name, "out": str(tmp / name), "ids": ids, "blocks": [0], "block_n": 2, "cap": 1000,
              "orig_caps": [], "bf": [], "runtime": {"t": 1}, "dataset": "d", "keep_tokens": False}, **spec)
    return G.Job(s, items)


def test_fw01_job_grader_cap_readout_and_priority(tmp_path, monkeypatch):
    """fw01.gen (backward compatible): spec 'grader' replaces the math grader in the job lock; cap_readout False drops
    the cap from orig_caps; spec 'priority' orders dispatch (ties: the seeded shuffle); without it the order is the
    old seeded shuffle exactly. Real run_jobs, gen_block replaced by a recorder (no HTTP)."""
    import random
    from fw01 import gen as G
    ids = [f"i{k}" for k in range(12)]
    j0 = _gen_job(G, tmp_path, "plain", ids)
    assert j0.lock_info["grader"] == G.grader_version() and j0.orig_caps == [1000] and j0.priority == {}
    j1 = _gen_job(G, tmp_path, "lcb", ids, grader="lcb:v1|image_id=sha256:x", cap_readout=False,
                  priority={i: float(k % 4) for k, i in enumerate(ids)})
    assert j1.lock_info["grader"] == "lcb:v1|image_id=sha256:x" and j1.orig_caps == []
    seen = []

    async def rec(client, ep, job, tok, i, b, timeout):
        seen.append((job.model, i))
    monkeypatch.setattr(G, "gen_block", rec)
    eps = [G.Endpoint("http://127.0.0.1:9/v1", 4)]
    asyncio.run(G.run_jobs([j1], eps, 5.0))
    pr = [j1.priority[i] for _, i in seen]
    assert pr == sorted(pr, reverse=True) and len(seen) == 12
    seen.clear()
    j2 = _gen_job(G, tmp_path, "plain2", ids)
    asyncio.run(G.run_jobs([j2], eps, 5.0))
    want = [(j2, i, 0) for i in ids]
    random.Random(0).shuffle(want)
    assert [i for _, i in seen] == [i for _, i, _ in want]


def _fake_tool(tmp: Path, name: str, body: str) -> Path:
    d = tmp / "bin"
    d.mkdir(exist_ok=True)
    p = d / name
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(0o755)
    return d


def test_grader_identity_static_never_calls_docker(tmp_path, monkeypatch):
    """m4: CPU-only lock checks build the grader identity without `docker image inspect`; the live identity (prepare,
    scoring) adds the image id and is otherwise identical. A fake docker CLI on PATH counts its calls."""
    from rse.lcb import health as H
    calls = tmp_path / "calls"
    d = _fake_tool(tmp_path, "docker", f'echo "$@" >> {calls}; echo sha256:feedbeef')
    monkeypatch.setenv("PATH", f"{d}:/usr/bin:/bin")
    st = H.grader_identity("docker", False)
    assert not calls.exists() and "image_id" not in st and st["backend"] == "docker" and st["image"] == L.IMAGE
    lv = H.grader_identity("docker", True)
    assert calls.exists() and lv["image_id"] == "sha256:feedbeef"
    assert {k: v for k, v in lv.items() if k != "image_id"} == st
    monkeypatch.setenv("PATH", "/usr/bin:/bin")                        # no docker at all: still fine
    assert H.grader_identity("docker", False) == st


def test_serving_plan_arithmetic(tmp_path, monkeypatch):
    b300 = L.serving_plan(271.6, 64)
    assert b300["fits"] and b300["budget_gib"] == 220 and b300["running_seqs"] == 128
    g80 = L.serving_plan(79.6, 64)
    assert not g80["fits"] and g80["budget_capped"] and g80["kv_capacity_tokens"] < b300["kv_capacity_tokens"] / 3
    assert L.default_concurrency_for(271.6) == 64 and L.default_concurrency_for(None) == 64
    c80 = L.default_concurrency_for(79.6)
    assert 4 <= c80 < 64 and c80 % 4 == 0 and L.serving_plan(79.6, c80)["fits"]
    assert abs(L.serving_plan(79.6, 64, kv_bytes_per_token=16384)["kv_capacity_tokens"]
               - 2 * g80["kv_capacity_tokens"]) <= 1
    d = _fake_tool(tmp_path, "nvidia-smi", 'echo "0, 81559"; echo "1, 183359"')
    monkeypatch.setenv("PATH", f"{d}:/usr/bin:/bin")
    assert L.gpu_total_gib() == 79.6 and L.gpu_total_gib([1]) == 179.1


H800_SMI = 'echo "' + '"; echo "'.join(f"{g}, 81559" for g in range(8)) + '"'     # 8 x H800, nvidia-smi MiB


def test_h800_serving_plan_and_prepare_concurrency(tmp_path, monkeypatch):
    """8 x H800 (80 GB, mocked nvidia-smi): the server budget is capped at 0.95 x card, the KV pool holds one
    max-length sequence many times over (the server can start), the default drops from 64 to 24 requests / replica
    and that value fits; prepare's choice is refused when the card cannot be read and no explicit value is set."""
    d = _fake_tool(tmp_path, "nvidia-smi", H800_SMI)
    monkeypatch.setenv("PATH", f"{d}:/usr/bin:/bin")
    tot = L.gpu_total_gib(list(range(8)))
    assert tot == 79.6
    p = L.serving_plan(tot, 64)
    assert p["budget_gib"] == round(0.95 * 79.6, 1) and p["budget_capped"] and not p["fits"]
    from rse.i2 import config as K
    assert p["kv_capacity_tokens"] > 8 * K.MAX_MODEL_LEN                # one 131k sequence fits with wide margin
    c, plan = L.prepare_concurrency(None, tot, False)
    assert c == L.default_concurrency_for(tot) == 24 and plan["fits"] and plan["running_seqs"] == 48
    assert plan["running_seqs"] <= L.SERVING["max_num_seqs"]          # the client bounds vLLM's running set
    assert L.prepare_concurrency(16, tot, False)[0] == 16 and L.prepare_concurrency(16, tot, False)[1]["fits"]
    assert L.prepare_concurrency(None, None, True) == (L.DEFAULT_CONCURRENCY, None)
    assert L.prepare_concurrency(12, None, True) == (12, None)
    with pytest.raises(SystemExit, match="RSE_LCB_CONCURRENCY"):
        L.prepare_concurrency(None, None, False)
    assert L.prepare_concurrency(64, None, False)[0] == 64              # explicit value: accepted, plan unchecked
    monkeypatch.setenv("PATH", "/usr/bin:/bin")                       # no nvidia-smi: unreadable
    assert L.gpu_total_gib(list(range(8))) is None


def test_card_mismatch_refuses_another_card_model():
    h800 = L.serving_plan(79.6, 24)
    assert L.card_mismatch(h800, 79.6) is None and L.card_mismatch(h800, 79.2) is None
    assert "79.6 GiB" in L.card_mismatch(h800, 271.6) and L.card_mismatch(L.serving_plan(271.6, 64), 79.6)
    assert L.card_mismatch(None, 79.6) is None and L.card_mismatch(h800, None) is None
    assert L.card_mismatch(L.serving_plan(None, 64), 79.6) is None


def test_h800_server_flags():
    """What one replica is launched with on an 80 GiB card: the 220 GiB budget becomes --gpu-memory-utilization 0.95,
    --max-model-len 131072 holds CAP_80K + slack + prompt, --max-num-seqs 128, --max-loras 9 at rank 64."""
    from rsicore.servers import apply_memory_budget
    from rse import config as C
    from rse.i2 import config as K
    args = C.profile().server_args()
    out, info = apply_memory_budget(args, [0], total_gib=79.6)
    assert info["utilization"] == L.SERVING["util_cap"] == 0.95 and "--rsi-gpu-memory-gib" not in out
    assert out[out.index("--max-num-seqs") + 1] == str(L.SERVING["max_num_seqs"])
    mml = int(out[out.index("--max-model-len") + 1])
    assert mml == K.MAX_MODEL_LEN and L.CAP_80K + K.BF_SLACK + 8192 <= mml
    assert K.MAX_LORAS + 1 <= L.SERVING["lora_slots"]


def test_recommend_never_raises_without_kv_reading():
    r = LS_recommend({"running_steady": 30, "waiting_mean": 0, "kv_usage_p95": None, "preemptions": 0}, 24)
    assert r["action"] == "keep" and r["value"] == 24
    r = LS_recommend({"running_steady": 34, "waiting_mean": 0, "kv_usage_p95": 0.55, "preemptions": 0}, 24)
    assert r["action"] == "raise" and 24 < r["value"] <= 40                  # bounded by the KV reading
    r = LS_recommend({"running_steady": 48, "waiting_mean": 2, "kv_usage_p95": 0.97, "preemptions": 5}, 24)
    assert r["action"] == "lower" and 4 <= r["value"] < 24


def LS_recommend(p, c):
    from rse.lcb import score as LS
    return LS.recommend_concurrency(p, c, L.SERVING["max_num_seqs"])


def test_recommend_never_raises_on_zero_kv_reading():
    """A KV p95 of 0.0 with sequences running (a metrics quirk) is no reading: keep, never a raise bounded only by
    --max-num-seqs; a negative value likewise."""
    for kv in (0.0, 0, -0.1):
        r = LS_recommend({"running_steady": 34, "waiting_mean": 0, "kv_usage_p95": kv, "preemptions": 0}, 24)
        assert r["action"] == "keep" and r["value"] == 24, kv
    r = LS_recommend({"running_steady": 34, "waiting_mean": 0, "kv_usage_p95": 0.0, "preemptions": 2}, 24)
    assert r["action"] == "lower" and r["value"] < 24                       # preemptions still lower it


def test_gpu_total_gib_missing_gpu_or_failing_smi_is_none(tmp_path, monkeypatch):
    d = _fake_tool(tmp_path, "nvidia-smi", 'echo "' + '"; echo "'.join(f"{g}, 81559" for g in range(7)) + '"')
    monkeypatch.setenv("PATH", f"{d}:/usr/bin:/bin")
    assert L.gpu_total_gib(list(range(7))) == 79.6 and L.gpu_total_gib() == 79.6
    assert L.gpu_total_gib(list(range(8))) is None                   # GPU 7 not listed: unknown, not "the others"
    assert L.gpu_total_gib([9]) is None
    with pytest.raises(SystemExit, match="RSE_LCB_CONCURRENCY"):     # prepare's choice then refuses
        L.prepare_concurrency(None, L.gpu_total_gib(list(range(8))), False)
    d2 = tmp_path / "bad"
    d2.mkdir()
    (d2 / "nvidia-smi").write_text("#!/bin/sh\necho '0, 81559'\nexit 9\n")    # output, but a failing exit code
    (d2 / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{d2}:/usr/bin:/bin")
    assert L.gpu_total_gib([0]) is None and L.gpu_total_gib() is None
    with pytest.raises(SystemExit, match="cannot read the GPU memory"):
        L.prepare_concurrency(None, L.gpu_total_gib([0]), False)
    from rse.lcb import build as LB
    assert LB.t1_gpu_count(8, 0.0) == 2                              # the build: an unknown CUDA card counts as small


def test_prepare_refuses_without_memory_reading(tmp_path, monkeypatch):
    """rse.lcb.health.prepare on a real run (the split / item / model / tokenizer / location checks stubbed): no
    nvidia-smi reading of the RSE_GPUS cards and no explicit $RSE_LCB_CONCURRENCY -> refused before the run lock is
    written."""
    import rsicore.config as RCFG
    from fw01 import gen as G

    import rse.cli as RC
    from rse import note as N
    from rse.lcb import health as H
    from rse.lcb import items as IT
    from rse.lcb import sets as SE
    monkeypatch.setattr(SE, "verify", lambda rederive=True: {"ok": True})
    monkeypatch.setattr(IT, "verify", lambda: {"ok": True})
    monkeypatch.setattr(G, "model_fingerprint", lambda *a, **k: "fp")
    monkeypatch.setattr(RCFG, "resolve_model", lambda p: str(tmp_path))
    monkeypatch.setattr(N, "tokenizer_fingerprint", lambda ck: "tok")
    monkeypatch.setenv(H.C.TOKENIZER_SHA_ENV, "tok")
    monkeypatch.setattr(RC, "_location_problems", lambda *a, **k: ([], None))
    monkeypatch.setattr(H, "lock_want", lambda mock, live=False: {"lcb_concurrency": None})
    monkeypatch.delenv(L.CONCURRENCY_ENV, raising=False)
    monkeypatch.setenv("RSE_GPUS", "0,1,2,3,4,5,6,7")
    d = _fake_tool(tmp_path, "nvidia-smi", 'echo "0, 81559"')              # only GPU 0 listed
    monkeypatch.setenv("PATH", f"{d}:/usr/bin:/bin")
    run = tmp_path / "run"
    with pytest.raises(SystemExit, match="cannot read the GPU memory"):
        H.prepare(run, False)
    assert not (run / "run_lock.json").exists()


def test_guard_refuses_card_mismatch_before_any_server(tmp_path, monkeypatch):
    """guard on a real run: a run lock prepared for B300 cards (271.6 GiB) launched on 80 GB cards stops before the
    calibration starts a server (score.run checks the same; guard runs first in lcb_01_health.sh)."""
    from rse import degen as DEG
    from rse.lcb import health as H
    plan = L.serving_plan(271.6, 64)
    monkeypatch.setattr(H, "lock", lambda *a, **k: {"lcb_serving_plan": plan})
    started = []
    monkeypatch.setattr(DEG, "run_calibration", lambda *a, **k: started.append(a) or {"stability_pass": True})
    monkeypatch.setattr(L, "gpu_total_gib", lambda gpus=None: 79.6)
    with pytest.raises(SystemExit, match=r"rse.lcb guard: .*271.6 GiB.*79.6 GiB"):
        H.guard(tmp_path, list(range(8)), False)
    assert started == []
    monkeypatch.setattr(L, "gpu_total_gib", lambda gpus=None: 271.6)      # the same card model: goes on
    assert H.guard(tmp_path, list(range(8)), False)["stability_pass"] and len(started) == 1
    monkeypatch.setattr(L, "gpu_total_gib", lambda gpus=None: None)       # unreadable: nothing to compare
    H.guard(tmp_path, list(range(8)), False)
    monkeypatch.setattr(L, "gpu_total_gib", lambda gpus=None: 79.6)       # mock runs: never checked
    H.guard(tmp_path, list(range(8)), True)
    assert len(started) == 3


# ---------------------------------------------------------------- lcb_gpu_preflight (scripts/rse/lcb_common.sh)
def _preflight_sh(tmp_path, smi_rows, gpus, cvd=None, extra_env=None):
    """Run lcb_gpu_preflight alone (its definition cut out of lcb_common.sh) against a fake nvidia-smi printing
    `smi_rows` (index, name, memory.total, memory.used)."""
    import subprocess
    d = tmp_path / "smi"
    d.mkdir(exist_ok=True)
    body = "\n".join(f"echo '{r}'" for r in smi_rows)
    (d / "nvidia-smi").write_text("#!/bin/sh\n" + body + "\n")
    (d / "nvidia-smi").chmod(0o755)
    src = REPO / "scripts" / "rse" / "lcb_common.sh"
    script = (f'eval "$(sed -n \'/^lcb_gpu_preflight() {{/,/^}}/p\' {src})"\n'
              'GPUS="$RSE_GPUS"; NGPU=$(echo "$GPUS" | tr \',\' \'\\n\' | grep -c .)\n'
              'lcb_gpu_preflight "the test step"\necho PREFLIGHT_OK\n')
    env = {"PATH": f"{d}:/usr/bin:/bin", "RSE_GPUS": gpus, "HOME": str(tmp_path)}
    if cvd is not None:
        env["CUDA_VISIBLE_DEVICES"] = cvd
    env.update(extra_env or {})
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)


H800_ROWS = [f"{g}, NVIDIA H800, 81559, 3" for g in range(8)]


def test_lcb_gpu_preflight_shell(tmp_path):
    ok = _preflight_sh(tmp_path, H800_ROWS, "0,1,2,3,4,5,6,7")
    assert ok.returncode == 0 and "PREFLIGHT_OK" in ok.stdout, ok.stderr
    assert "8 x NVIDIA H800 (81559 MiB), idle" in ok.stdout
    sp = _preflight_sh(tmp_path, H800_ROWS, "0, 1,2 ,3")                    # spaces in RSE_GPUS
    assert sp.returncode == 0 and "4 x NVIDIA H800" in sp.stdout, sp.stderr
    busy = H800_ROWS[:3] + ["3, NVIDIA H800, 81559, 40000"] + H800_ROWS[4:]
    r = _preflight_sh(tmp_path, busy, "0,1,2,3,4,5,6,7")
    assert r.returncode == 3 and "GPU 3 already has 40000 MiB" in r.stderr and "PREFLIGHT_OK" not in r.stdout
    assert _preflight_sh(tmp_path, busy, "0,1,2").returncode == 0           # the busy card is not ours
    r = _preflight_sh(tmp_path, H800_ROWS[:7], "0,1,2,3,4,5,6,7")
    assert r.returncode == 3 and "GPU 7 of RSE_GPUS" in r.stderr
    na = H800_ROWS[:5] + ["5, NVIDIA H800, 81559, [N/A]"] + H800_ROWS[6:]
    r = _preflight_sh(tmp_path, na, "0,1,2,3,4,5,6,7")
    assert r.returncode == 3 and "GPU 5: nvidia-smi gives no memory.used reading ('[N/A]')" in r.stderr
    r = _preflight_sh(tmp_path, H800_ROWS, "2,3", cvd="2,3")               # a remap: refused
    assert r.returncode == 3 and "CUDA_VISIBLE_DEVICES='2,3'" in r.stderr
    r = _preflight_sh(tmp_path, H800_ROWS, "0,1,2,3,4,5,6,7", cvd="0,1,2,3")
    assert r.returncode == 3 and "not the identity list" in r.stderr
    r = _preflight_sh(tmp_path, H800_ROWS, "0,1,2,3", cvd="0,1,2,3")       # the identity list: allowed
    assert r.returncode == 0 and "PREFLIGHT_OK" in r.stdout
    r = _preflight_sh(tmp_path, busy, "0,1,2,3", extra_env={"RSE_LCB_GPU_USED_MAX_MIB": "50000"})
    assert r.returncode == 0                                               # threshold raised
    r = _preflight_sh(tmp_path, busy, "0,1,2,3", extra_env={"RSE_MOCK": "1"})
    assert r.returncode == 0 and "GPUs before" not in r.stdout             # mock: no check


def test_lcb_01_health_skips_gpu_preflight_when_complete():
    """lcb_01_health.sh calls lcb_gpu_preflight only while guard or health still has GPU work (done/guard.json,
    done/health.json and health/score_complete.json all present -> skipped)."""
    s = (REPO / "scripts" / "rse" / "lcb_01_health.sh").read_text()
    i = s.index('if [ -f "$OUT/done/guard.json" ] && [ -f "$OUT/done/health.json" ] && '
                '[ -f "$OUT/health/score_complete.json" ]; then')
    assert s.index('lcb_gpu_preflight "the guard calibration"') > i
    assert s.count("lcb_gpu_preflight ") == 1


def test_frozen_shards_refuse_another_gpu_count(tmp_path):
    """8 replicas: deterministic expected-work layout; a resume with 7 GPUs (or another GPU order) is refused."""
    from rse.lcb import score as LS
    ids = [f"p{k:03d}" for k in range(40)]
    cost = {i: 1000.0 + 37 * k for k, i in enumerate(ids)}
    g8 = [{"index": g, "uuid": f"u{g}"} for g in range(8)]
    a = LS.frozen_shards(tmp_path, ids, 8, g8, cost, "test")
    assert a["shard"] == LS.shard_of(ids, 8, cost) == LS.shard_of(list(reversed(ids)), 8, cost)
    assert set(a["shard"].values()) == set(range(8))
    assert LS.frozen_shards(tmp_path, ids, 8, g8, cost, "test")["shard"] == a["shard"]
    with pytest.raises(SystemExit, match="replica count"):
        LS.frozen_shards(tmp_path, ids, 7, g8[:7], cost, "test")
    with pytest.raises(SystemExit, match="ordered GPUs"):
        LS.frozen_shards(tmp_path, ids, 8, list(reversed(g8)), cost, "test")


VLLM_METRICS = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{{engine="0",model_name="m"}} {run}
vllm:num_requests_waiting{{engine="0",model_name="m"}} {wait}
vllm:kv_cache_usage_perc{{engine="0",model_name="m"}} {kv}
vllm:num_preemptions_total{{engine="0",model_name="m"}} {pre}
vllm:generation_tokens_total{{engine="0",model_name="m"}} {gen}
vllm:cache_config_info{{block_size="16",cache_dtype="auto",num_gpu_blocks="96000"}} 1.0
"""


def test_probe_scrapes_real_http_and_recommends(tmp_path):
    """The serving probe against a real local HTTP server (vLLM's /metrics text format): lines written, summary,
    recommendation. Counters grow per scrape (preemptions -> 'lower')."""
    import http.server
    import threading
    from fw01 import gen as G
    from rse.lcb import score as LS
    st = {"n": 0}

    class Hd(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            st["n"] += 1
            n = st["n"]
            body = VLLM_METRICS.format(run=100, wait=0, kv=0.5, pre=3 * n, gen=1000 * n).encode()
            self.send_response(200 if self.path == "/metrics" else 404)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hd)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        eps = [G.Endpoint(f"http://127.0.0.1:{srv.server_address[1]}/v1", 64)]

        async def go():
            stop = asyncio.Event()
            t = asyncio.ensure_future(LS.probe_loop(eps, tmp_path, stop, 0.05))
            await asyncio.sleep(0.4)
            stop.set()
            return await t
        n = asyncio.run(go())
    finally:
        srv.shutdown()
    rows = LS.load_probe(tmp_path)
    assert n >= 3 and len(rows) == n and rows[0]["running"] == 100 and rows[0]["kv_capacity_tokens"] == 96000 * 16
    s = LS.summarize_probe(rows, 64)
    assert s["preemptions"] >= 6 and s["kv_capacity_tokens"] == 1536000 and s["running_mean"] == 100
    assert s["tokens_per_s"] > 0 and s["recommendation"]["action"] == "lower" and s["recommendation"]["value"] < 64
    up = LS.recommend_concurrency({"running_steady": 90, "waiting_mean": 0, "kv_usage_p95": 0.4, "preemptions": 0},
                                  64, 128)
    assert up["action"] == "raise" and 64 < up["value"] <= 128
    keep = LS.recommend_concurrency({"running_steady": 126, "waiting_mean": 5, "kv_usage_p95": 0.6,
                                     "preemptions": 0}, 64, 128)
    assert keep == dict(keep, action="keep", value=64)
    assert LS.summarize_probe([], 64)["recommendation"] is None


def test_grades_log_keys_job_and_skips_truncated_tail(tmp_path):
    from rse.lcb import health as H
    from rse.lcb.grade import LOG_NAME
    a = {"job": "T1__s0", "item": "x", "j": 4, "cpu_s": 1.0}
    b = dict(a, job="zT__s0", cpu_s=2.0)
    (tmp_path / LOG_NAME).write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n" + '{"job": "T1__s0", "it')
    g = H._grades_log(tmp_path)
    assert len(g) == 2 and sum(r["cpu_s"] for r in g.values()) == 3.0
    (tmp_path / LOG_NAME).write_text('{"broken\n' + json.dumps(a) + "\n")
    with pytest.raises(json.JSONDecodeError):
        H._grades_log(tmp_path)


@need_data
def test_load_test_refuses_forged_dict():
    from rse.lcb import sets as SE
    m = SE.manifest()
    with pytest.raises(PermissionError):
        SE.load_test({"sealed_sha256": m["sealed"]["sha256"], "_verified": True})


def test_normalize_default_raw_reads_env(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("normalize_lcb_t", REPO / "data" / "scripts" / "normalize_lcb.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("RSE_LCB_RAW_DIR", str(tmp_path / "raw"))
    assert mod.default_raw() == tmp_path / "raw"


# ---------------------------------------------------------------- rebalance: real item files
@pytest.fixture
def split_copy(tmp_path, monkeypatch):
    """A private copy of the split manifest (L.MANIFEST is resolved per call) and a private items dir."""
    if not (L.processed_dir() / L.NORMALISED).exists() or not L.MANIFEST.exists():
        pytest.skip("LCB data missing")
    man = tmp_path / "sets_lcb.json"
    man.write_text(L.MANIFEST.read_text())
    monkeypatch.setattr(L, "MANIFEST", man)
    d = tmp_path / "items"
    monkeypatch.setenv(L.ITEMS_ENV, str(d))
    return man, d


def test_rebalance_reexports_real_item_files(split_copy, tmp_path):
    from rse.lcb import items as IT
    from rse.lcb import sets as SE
    man, d = split_copy
    IT.export(d)
    run = tmp_path / "run"
    for rel in ("s_extra/stage.json", "hard/frozen.json", "eval/stage.json"):
        p = run / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        with pytest.raises(SystemExit, match="frozen"):
            SE.rebalance(20, "S_to_E", "test", run)
        p.unlink()
    before = set(SE.load("L_S")["ids"])
    rec = SE.rebalance(20, "S_to_E", "test: short hard set", run, items_dir=d)
    assert rec["items_reexported"]["L_S"] == SE.manifest()["sha256"]["L_S"]
    IT.verify(d)                                                    # the documented path: build / eval load fine
    rows = IT.load("L_S", d)
    assert set(rows) == before - set(rec["moved_ids"]) and set(rec["moved_ids"]) <= set(IT.load("L_E", d))
    assert SE.verify(rederive=True)["ok"]


def test_items_sync_recovers_stale_and_interrupted_exports(split_copy, tmp_path):
    from rse.lcb import items as IT
    from rse.lcb import sets as SE
    man, d = split_copy
    assert IT.sync(d)["action"] == "exported"
    assert IT.sync(d)["action"] == "verified"
    SE.rebalance(20, "S_to_E", "test", tmp_path / "run")             # manifest only: the item files are stale
    with pytest.raises(SystemExit, match="not of role"):
        IT.verify(d)
    good = (d / "L_S.jsonl").read_bytes()
    (d / "L_S.jsonl").write_bytes(good + b"\n")                      # a tampered file is not "stale"
    with pytest.raises(SystemExit, match="not re-exported"):
        IT.sync(d)
    (d / "L_S.jsonl").write_bytes(good)
    r = IT.sync(d)
    assert r["action"].startswith("re-exported") and set(r["stale_roles"]) == {"L_S", "L_E"}
    IT.verify(d)
    (d / "manifest.json").unlink()                                   # what an interrupted export leaves
    assert IT.sync(d)["action"] == "exported"
    IT.verify(d)


# ---------------------------------------------------------------- mock chain: gate, override, rebalance (CLI)
def _cli(*args) -> int:
    from rse.lcb import cli
    return cli.main([str(a) for a in args])


def test_mock_gate_rebalance_override_cli_end_to_end(split_copy, tmp_path, monkeypatch):
    """The whole documented path on a private split copy, in mock: health -> gate fails (W, hard) -> health-gate exit 5
    and the stage lock refuses -> rebalance (CLI: run lock, per-run lock, item re-export, records voided) -> gate stale
    until health-report reruns -> another run dir's lock refuses the moved split -> explicit recorded override ->
    stage lock passes -> set-eval-concurrency recorded."""
    from rse import runlock as RL
    from rse.lcb import health as H
    from rse.lcb import items as IT
    from rse.lcb import sets as SE
    man, d = split_copy
    IT.export(d)
    monkeypatch.setenv("RSI_GDN_PREFILL_BACKEND", "triton")
    monkeypatch.setenv("RSE_I2_MOCK_SKILL", json.dumps({"health": {"zero": 0.5}}))
    monkeypatch.delenv(L.CONCURRENCY_ENV, raising=False)
    monkeypatch.delenv(H.ACCEPT_ENV, raising=False)
    rd, other = tmp_path / "run", tmp_path / "other"
    for r in (rd, other):
        H.prepare(r, True)
    assert RL.load(rd)["lcb_split_prepare"] == H.split_now() and RL.load(rd)["core"]["lcb_concurrency"] == 64
    H.guard(rd, [0, 1, 2], True)
    H.health(rd, [0, 1, 2], True)
    H.lock(rd, True)                                                 # mock, no gate.json yet: tolerated
    with pytest.raises(SystemExit, match="rebalance only for a short|health-report first|missing"):
        _cli("rebalance", "--run-dir", rd, "--k", 30, "--reason", "x", "--mock")
    assert _cli("health-report", "--run-dir", rd, "--mock") == 0
    g = json.loads((rd / "health" / "gate.json").read_text())
    assert g["pass"] is False and set(g["failed"]) == {"W", "hard"} and g["n_hard"] < 80
    assert {"pass", "W_share", "T_share", "n_hard", "thresholds", "reasons", "suggested_rebalance"} <= set(g)
    assert _cli("health-gate", "--run-dir", rd, "--mock") == 5
    with pytest.raises(SystemExit, match="health gate FAILED"):
        H.lock(rd, True)                                             # what every rse.lcb.stage step calls
    (rd / "done").mkdir()
    (rd / "done" / "health_gate.json").write_text("{}")
    (rd / ".i2_lock").mkdir()
    with pytest.raises(SystemExit, match="i2_lock"):
        _cli("rebalance", "--run-dir", rd, "--k", 30, "--reason", "short hard set", "--mock")
    (rd / ".i2_lock").rmdir()
    split0 = H.split_now()
    assert _cli("rebalance", "--run-dir", rd, "--k", 30, "--reason", "short hard set", "--mock", "--dry-run") == 0
    assert H.split_now() == split0 and "lcb_rebalance" not in RL.load(rd)
    assert _cli("rebalance", "--run-dir", rd, "--k", 30, "--reason", "short hard set", "--mock") == 0
    lk = RL.load(rd)
    assert lk["lcb_rebalance"]["after"] == H.split_now() != split0 and SE.manifest().get("rebalance")
    assert not (rd / "done" / "health_gate.json").exists() and not (rd / ".i2_lock").exists()
    IT.verify(d)                                                     # item files of the new split
    assert _cli("rebalance", "--run-dir", rd, "--k", 30, "--reason", "short hard set", "--mock") == 0   # resume
    with pytest.raises(SystemExit, match="stale"):
        H.lock(rd, True)
    with pytest.raises(SystemExit, match="split changed"):
        H.lock(other, True, require_gate=False)                     # the rebalance belongs to rd only
    assert _cli("health-report", "--run-dir", rd, "--mock") == 0
    g2 = json.loads((rd / "health" / "gate.json").read_text())
    assert g2["split_sha256"] == H.split_now() and g2["n_hard"] > g["n_hard"]
    with pytest.raises(SystemExit, match="every failed rule"):
        _cli("health-gate-override", "--run-dir", rd, "--accept", "hard", "--reason", "user", "--mock")
    acc = ",".join(g2["failed"])
    assert _cli("health-gate-override", "--run-dir", rd, "--accept", acc, "--reason", "user decision", "--mock") == 0
    assert _cli("health-gate", "--run-dir", rd, "--mock") == 0
    H.lock(rd, True)
    assert H.override_key(H.split_now()) in RL.load(rd)
    assert _cli("health-report", "--run-dir", rd, "--mock") == 0     # a rewrite keeps the recorded override
    H.lock(rd, True)
    rec = H.report(rd, True)["gate_record"]
    assert rec["effective_pass"] and not rec["pass"]
    assert _cli("set-eval-concurrency", "--run-dir", rd, "--value", 96, "--reason", "probe", "--mock") == 0
    from rse.lcb import score as LS
    lk = RL.load(rd)
    assert LS.run_concurrency(lk, "eval") == 96 and LS.run_concurrency(lk, "health") == 64
    assert LS.run_concurrency(lk, "s_extra") == 64
    (rd / "eval").mkdir()
    (rd / "eval" / "stage.json").write_text("{}")
    with pytest.raises(SystemExit):
        H.set_eval_concurrency(rd, True, 80, "again")
    # stage cost of a later stage = the health stage's measured mean n_tok
    ids = SE.load("L_E")["ids"][:10]
    cost, src = LS.stage_cost(ids, rd, "eval", True)
    hc = LS.health_cost(rd, ids)
    assert src == "health mean n_tok" and cost == hc and len(hc) == 10


def test_check_split_interrupted_rebalance():
    from rse.lcb import health as H
    cur = H.split_now() if L.MANIFEST.exists() else None
    if cur is None:
        pytest.skip("LCB data missing")
    other = {"L_S": "0" * 64, "L_E": "1" * 64}
    H.check_split({"lcb_split_prepare": cur})
    H.check_split({})                                               # an old lock without the field
    with pytest.raises(SystemExit, match="split changed"):
        H.check_split({"lcb_split_prepare": other})
    pend = {"lcb_split_prepare": cur, "lcb_rebalance": {"before": cur, "after": other}}
    with pytest.raises(SystemExit, match="interrupted rebalance"):
        H.check_split(pend)
    H.check_split(pend, allow_pending=True)


def test_mock_report_reads_no_sealed_rows(mock_run, monkeypatch):
    """health-report and the shard prior never call sets.problems() (which parses every line, L_T included)."""
    from rse.lcb import health as H
    from rse.lcb import score as LS
    from rse.lcb import sets as SE

    def boom(*a, **k):
        raise AssertionError("sets.problems() parsed the whole normalised file")
    monkeypatch.setattr(SE, "problems", boom)
    H.report(mock_run, True)
    ids = SE.load("L_S")["ids"][:5]
    assert LS.stage_cost(ids, None, "health", False)[1] == "difficulty x platform prior"
    g = json.loads((mock_run / "health" / "gate.json").read_text())
    assert g["pass"] is True and g["health_stage_spec_sha256"] and H.gate_state(mock_run)["pass"]


# ---------------------------------------------------------------- integration: the two override paths reach build / eval
def test_stage_honours_recorded_override_and_env_override_persists(split_copy, tmp_path, monkeypatch):
    """Integrator (2026-12-10): rse.lcb.stage.require_health_gate accepts the health owner's recorded CLI override
    (no second env switch), hard-check takes a recorded 'hard' acceptance as the short-hard acceptance, and an env
    override used at build (recorded in the run lock by the stage) still satisfies every later step's health.lock
    when the env variable is no longer set (eval / gate run in another shell)."""
    from rse import runlock as RL
    from rse.lcb import health as H
    from rse.lcb import items as IT
    from rse.lcb import stage as LS
    man, d = split_copy
    IT.export(d)
    monkeypatch.setenv("RSI_GDN_PREFILL_BACKEND", "triton")
    monkeypatch.setenv("RSE_I2_MOCK_SKILL", json.dumps({"health": {"zero": 0.45}}))
    for k in (L.CONCURRENCY_ENV, H.ACCEPT_ENV, H.SHORT_HARD_ENV):
        monkeypatch.delenv(k, raising=False)
    a, b = tmp_path / "a", tmp_path / "b"
    for r in (a, b):
        H.prepare(r, True)
        H.guard(r, [0, 1, 2], True)
        H.health(r, [0, 1, 2], True)
        assert _cli("health-report", "--run-dir", r, "--mock") == 0
    g = json.loads((a / "health" / "gate.json").read_text())
    assert set(g["failed"]) == {"W", "hard"}
    # (a) the recorded CLI override
    with pytest.raises(SystemExit, match="did not pass"):
        LS.require_health_gate(a, True, env={})
    assert not LS.gate_accepts_short(a)
    assert _cli("health-gate-override", "--run-dir", a, "--accept", "W,hard", "--reason", "user", "--mock") == 0
    r = LS.require_health_gate(a, True, env={})
    assert r["status"] == "failed, accepted by the recorded override" and r["override"]["accept"] == ["W", "hard"]
    assert LS.gate_accepts_short(a)
    H.lock(a, True)
    # a forged override (not in the run lock) is not honoured
    lk = json.loads(RL.path(a).read_text())
    lk.pop(H.override_key(H.split_now()))
    RL.path(a).write_text(json.dumps(lk))
    assert LS.recorded_override(a, json.loads((a / "health" / "gate.json").read_text())) is None
    # (b) the env override at build, then a later step without it
    with pytest.raises(SystemExit, match="health gate FAILED"):
        H.lock(b, True)
    rb = LS.require_health_gate(b, True, env={LS.HEALTH_GATE_ENV: "1"})
    assert rb["status"].startswith("failed, accepted") and "lcb_health_gate_override" in RL.load(b)
    st = H.gate_state(b)                                             # env not set: the run-lock record is enough
    assert st["accepted_by_run_lock"] == H.STAGE_OVERRIDE_KEY
    H.lock(b, True)
    assert _cli("health-gate", "--run-dir", b, "--mock") == 0


def test_short_hard_env_accepts_only_a_hard_only_failure():
    from rse.lcb import stage as LS
    env = {LS.SHORT_HARD_ENV: "1"}
    assert LS.short_hard_only({"failed": ["hard"]}, env)
    assert not LS.short_hard_only({"failed": ["W", "hard"]}, env)
    assert not LS.short_hard_only({"failed": ["T"]}, env)
    assert not LS.short_hard_only({"failed": ["hard"]}, {})
    assert LS.short_hard_only({"reasons": ["70 hard L_E items < 80"]}, env)
    assert not LS.short_hard_only({"reasons": ["W share 9% < 15%", "70 hard L_E items < 80"]}, env)
