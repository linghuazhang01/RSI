"""TACO-Verified construction set T_S (rse.taco): leakage control, selection, manifest, items. CPU only, synthetic
normalised TACO rows, a synthetic LiveCodeBench file and a stub grader; nothing real is read or downloaded.

Covered: the shared constants equal data/scripts/normalize_taco.py's; statement_body on the LCB and TACO formats;
every leak key (pid, title, stmt, head, shingle, date, contest_proxy) and the lcb_v6 hash check; policy flags and
the eligibility order; duplicates inside TACO (pid, statement, leaking group); deterministic ranking, stratification,
the cascade, the pass-2 shortfall, need_refcheck and the refcheck plan; run_refcheck resume / refusals; manifest
write / load / verify and tamper detection (manifest, normalised file, tests line, refcheck record); the item round
trip with the unchanged LCB prompt; make_grader with the fake backend on a mock run; the CLI; rse/data/sealed never
opened; no LiveCodeBench id or key in any output."""
from __future__ import annotations

import asyncio
import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.lcb import grade as LG  # noqa: E402
from rse.lcb import items as LIT  # noqa: E402
from rse.taco import cli as CLI  # noqa: E402
from rse.taco import config as T  # noqa: E402
from rse.taco import items as IT  # noqa: E402
from rse.taco import sets as SE  # noqa: E402

NT_PATH = REPO / "data" / "scripts" / "normalize_taco.py"


# ---------------------------------------------------------------- synthetic data
def words(seed, n=120) -> str:
    rng = random.Random(seed)
    return " ".join(f"w{rng.randrange(10 ** 7)}" for _ in range(n))


TACO_TAIL = ("\n\n-----Input-----\n\nThe first line contains an integer n.\n\n-----Output-----\n\nPrint the answer."
             "\n\n-----Examples-----\nInput\n3\nOutput\n6\n")
LCB_TAIL = ("\n\nInput\n\nThe input is given from Standard Input in the following format:\nN\n\nOutput\n\nPrint the "
            "answer.\n\nConstraints\n\n1 <= N <= 10\n\nSample Input 1\n\n3\n\nSample Output 1\n\n6\n")
BODY_STMT = words("lcb-stmt")
BODY_HEAD = words("lcb-head", 200)
BODY_SHINGLE = words("lcb-shingle", 150)
BODY_SEALED = words("lcb-sealed")


def lrow(qid, platform, title, body, date="2024-01-06T00:00:00"):
    return {"id": f"lcb/{qid}", "dataset": "lcb_v6", "category": "code", "split_pool": None,
            "prompt": body + LCB_TAIL, "messages": None, "reference": None,
            "metadata": {"question_title": title, "platform": platform, "contest_id": "c", "contest_date": date,
                         "difficulty": "medium", "starter_code": "", "public_tests": [], "fn_name": None,
                         "testtype": "stdin", "release_file": "test.jsonl", "private_tests_chars": 10,
                         "private_tests_format": "json", "errata": None}}


LCB_ROWS = [lrow("1500_B", "codeforces", "B. Some Lcb Title", words("lcb-1")),
            lrow("abc999_x", "atcoder", "Magic Crystal Garden", words("lcb-2")),
            lrow("abc998_y", "atcoder", "Another Lcb Task", BODY_STMT),
            lrow("abc997_z", "atcoder", "Head Lcb Task", BODY_HEAD),
            lrow("abc996_w", "atcoder", "Shingle Lcb Task", BODY_SHINGLE),
            lrow("3001", "leetcode", "sealed-secret-slug", BODY_SEALED, "2025-04-01T00:00:00")]
# strings of the LiveCodeBench side that must never appear in any output (the last row stands for a sealed L_T row)
LCB_MARKERS = ["lcb/", "sealed-secret-slug", "abc999_x", "abc998_y", "1500_B", "Magic Crystal Garden"]


def trow(tid, src="codeforces", diff="MEDIUM", body=None, url=None, name="", date=None, n_tests=10, tbytes=500,
         conversion="ok", picture="0", prompt=None):
    body = body if body is not None else words(f"taco-{tid}")
    if url is None:
        url = (f"https://atcoder.jp/contests/abc{tid - 50}/tasks/abc{tid - 50}_d" if src == "atcoder" else
               f"https://codeforces.com/problemset/problem/{tid if tid < 1800 else tid % 1000 + 100}/C"
               if src == "codeforces" else None)
    title = name.rsplit(" - ", 1)[1] if src == "atcoder" and " - " in name else name
    meta = {"question_title": title, "platform": src, "contest_id": "", "contest_date":
            f"{date}T00:00:00" if date else None, "difficulty": diff.lower(), "starter_code": "",
            "public_tests": [{"input": "3\n", "output": "6\n", "testtype": "stdin"}], "fn_name": None,
            "testtype": "stdin", "errata": None, "taco_id": tid, "url": url, "platform_pid": None,
            "taco_difficulty": diff, "tags": [], "skill_types": [], "time_limit": None, "memory_limit": None,
            "picture_num": picture, "n_tests": n_tests, "n_tests_raw": n_tests, "n_public": 1, "test_bytes": tbytes,
            "n_solutions": 3, "conversion": conversion, "conv_notes": {}}
    return {"id": f"taco/{src}/{tid}", "dataset": "taco_verified", "category": "code", "split_pool": None,
            "prompt": prompt if prompt is not None else body + TACO_TAIL, "messages": None, "reference": None,
            "metadata": meta}


SELECTABLE = ([trow(t, "atcoder", "MEDIUM") for t in (101, 102)] +
              [trow(t, "codeforces", "MEDIUM") for t in (111, 112, 113, 114, 115)] +
              [trow(t, "atcoder", "MEDIUM_HARD") for t in (201, 202, 203, 204)] +
              [trow(301, "atcoder", "HARD"), trow(311, "codeforces", "HARD")])
EXCLUDED = {  # taco id -> (row, expected status)
    401: (trow(401, conversion="conflicting_outputs"), "conversion:conflicting_outputs"),
    402: (trow(402, diff="EASY"), "not_target"),
    403: (trow(403, n_tests=3), "min_tests"),
    404: (trow(404, n_tests=500), "max_tests"),
    405: (trow(405, tbytes=2 * 1024 * 1024), "bytes_cap"),
    406: (trow(406, prompt="Too short a statement."), "statement"),
    407: (trow(407, body=words("t407") + " see [Image] here"), "flags:image"),
    408: (trow(408, body=words("t408") + " This is an interactive problem."), "flags:interactive"),
    409: (trow(409, url="https://codeforces.com/contest/1500/problem/b"), "leak:pid"),
    410: (trow(410, "atcoder", name="AtCoder Beginner Contest 120 - Magic Crystal Garden"), "leak:title"),
    411: (trow(411, body=BODY_STMT), "leak:stmt"),
    412: (trow(412, date="2023-07-01"), "leak:date"),
    413: (trow(413, url="https://codeforces.com/problemset/problem/1900/A"), "leak:contest_proxy"),
    414: (trow(414, url="https://codeforces.com/problemset/problem/111/C"), "taco_duplicate"),   # pid of 111
    415: (trow(415, body=words("taco-112")), "taco_duplicate"),                                   # stmt of 112
    416: (trow(416, url="https://codeforces.com/problemset/problem/77/E"), "leak:group"),
    417: (trow(417, url="https://codeforces.com/problemset/problem/77/E", date="2024-02-02"), "leak:date"),
    418: (trow(418, "leetcode", url="https://leetcode.com/problems/sealed-secret-slug/"), "leak:pid"),
}
FAIL_REFS = {"taco/codeforces/112"}


def all_rows():
    return SELECTABLE + [v[0] for v in EXCLUDED.values()]


def _jl(rows) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write_processed(proc: Path, rows) -> None:
    proc.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["metadata"]["taco_id"])
    (proc / T.NORMALISED).write_text(_jl(rows))
    tdir = proc / "taco_tests"
    tdir.mkdir(exist_ok=True)
    index, off, buf, refs = {}, 0, b"", []
    for k, r in enumerate(x for x in rows if x["metadata"]["conversion"] == "ok"):
        line = (json.dumps({"question_id": r["id"], "public_test_cases": json.dumps(r["metadata"]["public_tests"]),
                            "private_test_cases": json.dumps([{"input": "4\n", "output": "10\n",
                                                               "testtype": "stdin"}]),
                            "metadata": json.dumps({"func_name": None})}) + "\n").encode()
        index[r["id"]] = {"file": T.TESTS_FILE, "line": k, "offset": off, "length": len(line),
                          "sha256": hashlib.sha256(line).hexdigest()}
        off += len(line)
        buf += line
        refs.append({"id": r["id"], "solutions": [f"print({j})" for j in range(4)]})
    (tdir / T.TESTS_FILE).write_bytes(buf)
    (proc / T.TESTS_INDEX).write_text(json.dumps({"version": T.TESTS_VERSION, "raw_dir_note": "x", "tests": index}))
    (proc / T.REFS).write_text(_jl(refs))


class StubGrader:
    backend = "stub"

    def __init__(self, fail=FAIL_REFS):
        self.fail, self.calls = set(fail), 0

    def identity(self):
        return {"version": "stub-grader", "procs": 1}

    async def grade_many(self, jobs):
        self.calls += len(jobs)
        return [{"passed": int(ref not in self.fail),
                 "fail": None if ref not in self.fail else {"category": "Wrong Answer"}} for _c, ref, _kw in jobs]

    def run_sync(self, fn):
        return asyncio.run(fn())


@pytest.fixture()
def env(tmp_path, monkeypatch):
    proc = tmp_path / "processed"
    write_processed(proc, all_rows())
    lcb = tmp_path / "lcb" / "lcb_v6.jsonl"
    lcb.parent.mkdir()
    lcb.write_text(_jl(LCB_ROWS))
    lman = tmp_path / "lcb" / "sets_lcb.json"
    lman.write_text(json.dumps({"source": {"normalised": {"sha256": hashlib.sha256(lcb.read_bytes()).hexdigest()}}}))
    monkeypatch.setenv(T.PROCESSED_ENV, str(proc))
    monkeypatch.delenv(T.TESTS_ENV, raising=False)
    monkeypatch.setenv(T.ITEMS_ENV, str(tmp_path / "items"))
    monkeypatch.setattr(T, "MANIFEST", tmp_path / "rse_data" / "sets_taco.json")
    monkeypatch.setattr(T, "REFCHECK", tmp_path / "rse_data" / "taco_refcheck.json")
    monkeypatch.setattr(T, "lcb_normalised_path", lambda: lcb)
    monkeypatch.setattr(T, "lcb_manifest_path", lambda: lman)
    monkeypatch.setattr(T, "QUOTA", 3)
    monkeypatch.setattr(T, "TACO_S_SIZE", 9)
    return {"tmp": tmp_path, "proc": proc, "lcb": lcb, "lman": lman}


def full_refcheck(rounds=10, grader=None):
    g = grader or StubGrader()
    cls = SE.classify(SE.iter_normalised(), SE.lcb_keys())
    for _ in range(rounds):
        plan = SE.plan_refcheck(cls["cands"], SE.load_refcheck())
        if not plan:
            break
        SE.run_refcheck(plan, g)
    return cls


def output_texts(env) -> str:
    out = []
    for p in sorted(env["tmp"].rglob("*")):
        if p.is_file() and ("rse_data" in p.parts or "items" in p.parts):
            out.append(p.read_text())
    return "\n".join(out)


# ---------------------------------------------------------------- contract
def test_shared_constants_match_normalizer():
    if not NT_PATH.exists():
        pytest.skip("data/scripts/normalize_taco.py not present")
    spec = importlib.util.spec_from_file_location("normalize_taco_s", NT_PATH)
    nt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nt)
    for name in T.SHARED:
        assert getattr(nt, name) == getattr(T, name), name
    if hasattr(nt, "META_KEYS"):         # the synthetic rows here have exactly the normaliser's metadata keys
        assert set(trow(1)["metadata"]) == set(nt.META_KEYS)
        assert set(trow(1)) == set(nt.ROW_KEYS)


def test_policy_constants():
    assert T.SEED == 42 and T.TACO_S_SIZE == 600 and T.QUOTA * len(T.DIFFICULTIES) == T.TACO_S_SIZE
    assert set(T.SHORTFALL_ORDER) == set(T.DIFFICULTIES)
    assert not set(T.PLATFORM_ORDER) & set(T.OTHER_ORDER)
    assert T.MANIFEST.name == "sets_taco.json" and T.REFCHECK.name == "taco_refcheck.json"


def test_statement_body_lcb_and_taco_formats():
    lcb_atc = ("You are given N integers.\nFind the sum.\n\nInput\n\nThe input is given from Standard Input.\n\n"
               "Output\n\nPrint it.\n\nConstraints\n\n1 <= N\n\nSample Input 1\n\n3\n")
    taco_atc = ("-----Problem Statement-----\nYou are given $N$ integers.\nFind the sum.\n\n-----Constraints-----\n"
                " - 1 \\leq N\n\n-----Input-----\nInput is given from Standard Input.\n\n-----Sample Input-----\n3\n")
    leet = "Given an array nums, return the sum.\n \nExample 1:\n\nInput: nums = [1]\nOutput: 1\n\nConstraints:\n"
    assert SE.norm_tokens(SE.statement_body(lcb_atc)) == SE.norm_tokens(SE.statement_body(taco_atc)) == \
        ["you", "are", "given", "n", "integers", "find", "the", "sum"]
    assert SE.statement_body(leet) == "Given an array nums, return the sum."
    assert SE.statement_body("no headers at all") == "no headers at all"
    assert SE.norm_tokens("Ａｂｃ \\frac{x}{y} X_1") == ["abc", "x", "y", "x", "1"]


def test_titles_and_pids():
    assert SE.title_norm("AtCoder Beginner Contest 162 - Sum of gcd of Tuples (Hard)", "atcoder") == \
        "sum-of-gcd-of-tuples-hard"
    assert SE.title_norm("B1. Some Title", "codeforces") == "some-title"
    assert SE.title_norm("Price - Discount", "atcoder") == "price-discount"     # no contest name before ' - '
    assert SE.title_norm("ab", "leetcode") == ""
    assert SE.lcb_pid(lrow("1899_A", "codeforces", "A. X", "b")) == "codeforces:1899_A"
    assert SE.lcb_pid(lrow("abc301_a", "atcoder", "X", "b")) == "atcoder:abc301_a"
    assert SE.lcb_pid(lrow("2791", "leetcode", "Find The Losers", "b")) == "leetcode:find-the-losers"
    assert SE.taco_pid(trow(5, url="https://codeforces.com/contest/1899/problem/a")) == "codeforces:1899_A"
    assert SE.taco_pid(trow(5, url="http://codeforces.com/problemset/problem/1899/A")) == "codeforces:1899_A"
    assert SE.taco_pid(trow(5, "atcoder", url="https://atcoder.jp/contests/abc098/tasks/arc098_a")) == \
        "atcoder:arc098_a"
    assert SE.taco_pid(trow(5, "leetcode", url="https://leetcode.com/problems/two-sum/")) == "leetcode:two-sum"


# ---------------------------------------------------------------- leakage
def test_lcb_keys_refuses_another_file(env):
    lk = SE.lcb_keys()
    assert lk["n"] == len(LCB_ROWS) and len(lk["shingle_sizes"]) == len(LCB_ROWS)
    env["lcb"].write_text(_jl(LCB_ROWS[:-1]))
    with pytest.raises(SystemExit, match="not the LiveCodeBench file"):
        SE.lcb_keys()


@pytest.mark.parametrize("row,want", [
    (trow(9001, url="https://codeforces.com/problemset/problem/1500/B"), "pid"),
    (trow(9002, "atcoder", url="https://atcoder.jp/contests/abc120/tasks/abc999_x"), "pid"),
    (trow(9003, "leetcode", url="https://leetcode.com/problems/sealed-secret-slug/"), "pid"),
    (trow(9004, "atcoder", name="AtCoder Regular Contest 100 - Magic Crystal Garden"), "title"),
    (trow(9005, body=BODY_STMT), "stmt"),
    (trow(9006, body=" ".join(BODY_HEAD.split()[:64] + words("other", 100).split())), "head"),
    (trow(9007, body=words("prefix", 20) + " " + BODY_SHINGLE + " " + words("suffix", 300)), "shingle"),
    (trow(9008, body=" ".join(BODY_SHINGLE.split()[30:110])), "shingle"),          # TACO body inside an LCB row
    (trow(9009, date="2023-05-01"), "date"),
    (trow(9010, url="https://codeforces.com/problemset/problem/1800/D"), "contest_proxy"),
    (trow(9011, "atcoder", url="https://atcoder.jp/contests/abc300/tasks/abc300_f"), "contest_proxy"),
    (trow(9012, "atcoder", url="https://atcoder.jp/contests/arc159/tasks/arc159_b"), "contest_proxy"),
    (trow(9013, date="2023-04-30"), None),
    (trow(9014, "atcoder", url="https://atcoder.jp/contests/agc061/tasks/agc061_a"), None),
    (trow(9015, body=" ".join(BODY_SHINGLE.split()[:40]) + " " + words("x", 200)), None),   # 28 of 138 shingles
])
def test_leak_keys(env, row, want):
    assert SE.leak_reason(row, SE.lcb_keys()) == want


def test_policy_flags():
    def fl(text):
        return {k for k, v in SE.policy_flags(trow(1, body=words("f") + " " + text)).items() if v}
    assert fl("") == set()
    assert fl("If there are multiple answers, print any of them.") == {"multi_answer"}
    assert fl("Your answer is accepted if its absolute or relative error is small.") == {"float_tolerance"}
    assert fl("Do not forget to FLUSH the output.") == {"interactive"}
    assert SE.policy_flags(trow(1, picture="2"))["image"]
    assert SE.policy_flags(trow(1, prompt="-----Input-----\n" + "x " * 200))["short_statement"]


def test_eligibility_order_and_taco_duplicates(env):
    cls = SE.classify(SE.iter_normalised(), SE.lcb_keys())
    for tid, (row, want) in EXCLUDED.items():
        assert cls["status"][row["id"]] == want, tid
    assert all(cls["status"][r["id"]] is None for r in SELECTABLE)
    f = cls["funnel"]
    assert f["rows"] == len(all_rows()) and f["eligible"] == len(SELECTABLE)
    assert f["conversion_failed"] == {"conflicting_outputs": 1} and f["taco_duplicate"] == 2
    assert f["leak"]["pid"] == 2 and f["leak"]["group"] == 1 and f["leak"]["date"] == 2
    assert f["flags"]["image"] == 1 and f["flags"]["interactive"] == 1
    excluded = sum(f[k] for k in ("not_target", "min_tests", "max_tests", "bytes_cap", "statement", "taco_duplicate"))
    excluded += sum(f["conversion_failed"].values()) + sum(f["flags"].values()) + sum(f["leak"].values())
    assert excluded + f["eligible"] == f["rows"]           # every row is counted exactly once
    # the canonical copy is the smallest taco id regardless of the file order
    rows = all_rows()
    random.Random(3).shuffle(rows)
    assert SE.classify(rows, SE.lcb_keys())["status"] == cls["status"]


# ---------------------------------------------------------------- selection
def test_ranking_stratification_and_cascade(env):
    cls = SE.classify(SE.iter_normalised(), SE.lcb_keys())
    c = cls["cands"]
    assert set(c) == {("MEDIUM", "atcoder"), ("MEDIUM", "codeforces"), ("MEDIUM_HARD", "atcoder"),
                      ("HARD", "atcoder"), ("HARD", "codeforces")}
    for v in c.values():
        assert v == sorted(v, key=lambda i: hashlib.sha256(f"42:taco:{i}".encode()).hexdigest())
    sel0 = SE.select_from(c, None)
    assert not sel0["complete"] and sel0["need_refcheck"] and sel0["ids"] == []
    full_refcheck()
    rc = SE.load_refcheck()
    sel = SE.select_from(c, rc)
    assert sel["complete"] and sel["need_refcheck"] == []
    mhard = c[("MEDIUM_HARD", "atcoder")]
    cf_ok = [i for i in c[("MEDIUM", "codeforces")] if i not in FAIL_REFS]
    want = sorted(c[("MEDIUM", "atcoder")] + cf_ok[:1] + mhard[:4] + c[("HARD", "atcoder")] + c[("HARD", "codeforces")])
    assert sel["ids"] == want and len(want) == T.TACO_S_SIZE
    assert sel["by_stratum"] == {"HARD/atcoder": 1, "HARD/codeforces": 1, "MEDIUM/atcoder": 2,
                                 "MEDIUM/codeforces": 1, "MEDIUM_HARD/atcoder": 4}
    assert sel["shortfall"] == {"pass1": {"MEDIUM": 0, "MEDIUM_HARD": 0, "HARD": 1},
                                "moved_in_pass2": {"MEDIUM_HARD": 1}, "final": 0}
    assert not set(sel["ids"]) & FAIL_REFS
    assert SE.select_from(c, rc) == sel                                # deterministic


def test_refcheck_plan_resume_and_refusals(env):
    cls = SE.classify(SE.iter_normalised(), SE.lcb_keys())
    c = cls["cands"]
    plan = SE.plan_refcheck(c, None)
    assert plan[:2] == c[("MEDIUM", "atcoder")]                       # cascade order
    assert len(plan) == len(set(plan)) == len(SELECTABLE)           # everything is needed in this tiny pool
    g = StubGrader()
    rec = SE.run_refcheck(plan[:3], g)
    assert set(rec["results"]) == set(plan[:3]) and g.calls == 3 * T.REF_K
    rec = SE.run_refcheck(plan[:5], g)                                # resume: only the 2 new ids are graded
    assert g.calls == 5 * T.REF_K and len(rec["results"]) == 5
    assert SE.plan_refcheck(c, SE.load_refcheck())[:1] == [i for i in plan if i not in rec["results"]][:1]

    class Other(StubGrader):
        def identity(self):
            return {"version": "another-grader", "procs": 1}
    with pytest.raises(SystemExit, match="another grader"):
        SE.run_refcheck(plan, Other())

    class Faulty(StubGrader):
        async def grade_many(self, jobs):
            return [LG.GradingFault("x") for _ in jobs]
    p2 = env["tmp"] / "rc2.json"
    with pytest.raises(SystemExit, match="faulted"):                  # every id of a batch faulted: infrastructure
        SE.run_refcheck(plan[:2], Faulty(), out=p2)
    assert not p2.exists()
    bad = plan[0]

    class OneFaulty(StubGrader):                                      # one problem the harness cannot grade
        async def grade_many(self, jobs):
            return [LG.GradingFault("x") if ref == bad else {"passed": 1, "fail": None} for _c, ref, _kw in jobs]
    rec = SE.run_refcheck(plan[:2], OneFaulty(), out=p2)
    assert bad not in rec["results"] and rec["faults"] == {bad: 1} and rec["_faults"] == 1   # first fault: unchecked
    assert SE.plan_refcheck(c, SE.load_refcheck(p2))[0] == bad                                # planned again
    rec = SE.run_refcheck(plan[:3], OneFaulty(), out=p2)
    assert rec["faults"] == {bad: T.REFCHECK_MAX_FAULTS}
    assert rec["results"][bad] == {"n_refs": 0, "passed": [], "ok": False, "fail_categories": ["grading_fault"]}
    assert bad not in SE.plan_refcheck(c, SE.load_refcheck(p2))      # it cannot block the cascade forever


def test_unparseable_date_is_a_leak(env):
    lk = SE.lcb_keys()
    r = trow(130)
    assert SE.leak_reason(r, lk) is None
    r["metadata"]["conv_notes"] = {"date_unparsed": True}
    assert SE.leak_reason(r, lk) == "date"


def test_shingle_key_catches_a_perturbed_copy(env):
    """A TACO copy of an LCB statement with every 20th body token replaced (no exact stmt / head match) is still caught
    by the shingle key; an unrelated statement is not."""
    lk = SE.lcb_keys()
    toks = BODY_SEALED.split()
    pert = " ".join(f"zz{i}" if i % 20 == 19 else w for i, w in enumerate(toks))
    r = trow(131, body=pert)
    assert SE.leak_reason(r, lk) == "shingle"
    assert SE.leak_reason(trow(132), lk) is None


# ---------------------------------------------------------------- manifest
def test_manifest_write_load_verify_and_tamper(env):
    full_refcheck()
    m = SE.write()
    assert m["n"] == 9 and m["sha256"]["T_S"] == SE.sha(m["roles"]["T_S"])
    assert SE.load()["ids"] == sorted(m["roles"]["T_S"])
    with pytest.raises(PermissionError):
        SE.load("L_T")
    v = SE.verify()
    assert v["ok"], v["problems"]
    assert m["funnel"]["refcheck"]["failed"] == 1 and m["funnel"]["selected"] == 9
    assert m["counts"]["platform_x_difficulty"] == {"atcoder": {"MEDIUM": 2, "MEDIUM_HARD": 4, "HARD": 1},
                                                    "codeforces": {"MEDIUM": 1, "MEDIUM_HARD": 0, "HARD": 1}}
    assert len(m["leak_excluded_taco_id_sha256"]) == 8 and SE.id_hash("taco/codeforces/416") in \
        m["leak_excluded_taco_id_sha256"]
    assert SE.write() == m                                            # same selection: allowed
    mp = Path(T.MANIFEST)
    good = mp.read_text()
    # 1. an edited id list
    bad = json.loads(good)
    bad["roles"]["T_S"][0] = "taco/codeforces/402"
    mp.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="sha256"):
        SE.verify()
    # 2. consistent hashes but another selection
    bad["sha256"]["T_S"] = SE.sha(bad["roles"]["T_S"])
    bad["id_sha256"]["T_S"] = sorted(SE.id_hash(i) for i in bad["roles"]["T_S"])
    mp.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        SE.manifest()
    mp.write_text(good)
    # 3. a changed tests line
    tf = env["proc"] / "taco_tests" / T.TESTS_FILE
    tb = tf.read_bytes()
    sel = m["roles"]["T_S"][0]
    e = SE.load_tests_index()[sel]
    tf.write_bytes(tb[:e["offset"] + 5] + b"X" + tb[e["offset"] + 6:])
    v = SE.verify()
    assert not v["ok"] and any("tests line" in p for p in v["problems"])
    tf.write_bytes(tb)
    # 4. a changed normalised file (a funnel-relevant edit)
    nf = env["proc"] / T.NORMALISED
    nb = nf.read_text()
    nf.write_text(nb.replace('"n_tests": 3,', '"n_tests": 30,'))
    v = SE.verify()
    assert not v["ok"] and any("source.normalised" in p for p in v["problems"])
    nf.write_text(nb)
    # 5. an edited refcheck record (a failure turned into a pass) changes the rederived selection
    rp = Path(T.REFCHECK)
    rb = rp.read_text()
    r = json.loads(rb)
    r["results"]["taco/codeforces/112"] = {"n_refs": 3, "passed": [1, 1, 1], "ok": True, "fail_categories": []}
    rp.write_text(json.dumps(r))
    v = SE.verify()
    assert not v["ok"] and any("refcheck" in p for p in v["problems"])
    rp.write_text(rb)
    assert SE.verify()["ok"]
    # 6. writing a different selection is refused
    mp.write_text(good.replace(m["sha256"]["T_S"], "0" * 64))
    with pytest.raises(SystemExit, match="different selection"):
        SE.write()


def test_write_refuses_incomplete_and_fake(env):
    with pytest.raises(SystemExit, match="incomplete"):
        SE.write()

    class Fake(StubGrader):
        backend = "fake"
    full_refcheck(grader=Fake())
    with pytest.raises(SystemExit, match="fake"):
        SE.write()
    assert SE.write(allow_fake=True)["n"] == 9


# ---------------------------------------------------------------- items + grader
def test_items_round_trip_with_unchanged_lcb_prompt(env):
    full_refcheck()
    m = SE.write()
    man = IT.export()
    assert man["roles"]["T_S"]["n"] == 9 and man["version"] == LIT.PROMPT_VERSION
    got = IT.load()
    assert sorted(got) == m["roles"]["T_S"]
    src = {r["id"]: r for r in all_rows()}
    for i, row in got.items():
        assert row["dataset"] == "taco_verified" and row["reference"] == i
        assert row["messages"] == LIT.messages(src[i]["prompt"], "")
        assert row["metadata"]["taco"]["taco_id"] == src[i]["metadata"]["taco_id"]
        assert set(LIT.row_of(src[i])["metadata"]) <= set(row["metadata"])
    assert IT.sync()["action"] == "verified"
    one = m["roles"]["T_S"][0]
    pm = IT.problems_meta([one])
    assert pm == {one: {"difficulty": src[one]["metadata"]["difficulty"], "platform": src[one]["metadata"]["platform"],
                        "testtype": "stdin", "taco_label": src[one]["metadata"]["taco_difficulty"]}}
    with pytest.raises(PermissionError):
        IT.problems_meta(["taco/codeforces/402"])
    with pytest.raises(PermissionError):
        IT.load("L_S")
    p = IT.role_path("T_S")
    p.write_text(p.read_text() + "\n")
    with pytest.raises(SystemExit, match="changed"):
        IT.load()


def test_make_grader_fake_mock_and_index_round_trip(env):
    full_refcheck()
    SE.write()
    g = IT.make_grader(True, backend="fake", procs=1)
    assert isinstance(g, LG.LcbGrader) and g.backend == "fake" and Path(g.raw_dir) == T.tests_dir()
    i = SE.load()["ids"][0]
    r = g.grade_text_sync("```python\nprint(6)\n```", i)
    assert r["passed"] in (0, 1) and r.get("fake")
    e = g.index[i]                                                    # the unchanged LCB reader resolves the line
    io_, n_pub = LG.tests_from_row(LG.read_row(str(T.tests_dir()), e["file"], e["offset"], e["length"], e["sha256"]))
    assert n_pub == 1 and io_["inputs"] == ["3\n", "4\n"] and io_["fn_name"] is None
    with pytest.raises(SystemExit, match="mock"):
        IT.make_grader(False, backend="fake")


# ---------------------------------------------------------------- CLI, sealed path, no LCB output
@contextlib.contextmanager
def sealed_guard():
    real = builtins.open
    sealed = str((REPO / "rse" / "data" / "sealed").resolve())

    def guarded(file, *a, **k):
        if isinstance(file, (str, Path)) and ("rse/data/sealed" in str(file) or
                                              str(Path(file).resolve()).startswith(sealed)):
            raise AssertionError(f"opened a sealed path: {file}")
        return real(file, *a, **k)
    builtins.open, io.open = guarded, guarded
    try:
        yield
    finally:
        builtins.open, io.open = real, real


def test_sealed_path_never_opened_and_no_lcb_output(env, monkeypatch, capsys):
    monkeypatch.setattr(CLI, "_grader", lambda a: StubGrader())
    with sealed_guard():
        assert CLI.main(["lcb-keys-check"]) == 0
        assert CLI.main(["candidates", "--out", str(env["tmp"] / "rse_data" / "cands.json")]) == 0
        assert CLI.main(["prepare", "--max-rounds", "10"]) == 0
        assert CLI.main(["verify"]) == 0
        assert CLI.main(["stats"]) == 0
        assert CLI.main(["select", "--check"]) == 0
        assert CLI.main(["export-items", "--verify"]) == 0
    printed = capsys.readouterr().out
    texts = output_texts(env) + printed
    assert "taco/" in texts                                          # outputs exist and hold TACO ids
    for s in LCB_MARKERS:
        assert s not in texts, s
    lk = SE.lcb_keys()                                                # nor any LCB key hash
    for name in ("pid", "title", "stmt", "head"):
        for h in lk[name]:
            assert h not in texts


def test_cli_exit_codes(env, monkeypatch):
    assert CLI.main(["select"]) == 3                                  # nothing checked yet
    assert CLI.main(["select", "--write"]) == 3 and not Path(T.MANIFEST).exists()
    monkeypatch.setattr(CLI, "_grader", lambda a: StubGrader())
    assert CLI.main(["refcheck", "--max-rounds", "1"]) == 0           # the tiny pool is planned in one round
    assert CLI.main(["select", "--write"]) == 0
    assert CLI.main(["select", "--verify"]) == 0
    Path(T.MANIFEST).write_text(Path(T.MANIFEST).read_text().replace('"MEDIUM": 2', '"MEDIUM": 5'))
    assert CLI.main(["select", "--verify"]) == 1


def test_prepare_script_syntax():
    r = subprocess.run(["bash", "-n", str(REPO / "scripts" / "rse" / "taco_00_prepare.sh")], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr


def _functional(tid, starter):
    r = trow(tid, "leetcode", url=f"https://leetcode.com/problems/fn-task-{tid}/")
    r["metadata"].update(testtype="functional", fn_name="solve", starter_code=starter,
                         public_tests=[{"input": "3", "output": "6", "testtype": "functional"}])
    return r


def test_functional_without_starter_code_not_eligible(env):
    """Audit b32 #3: a functional problem (fn_name grading) with an empty starter_code would be rendered with the
    stdin / stdout prompt; it is not eligible ('missing_starter_code', counted in the funnel). With a starter code
    it is eligible and its item prompt carries the starter code (the functional format)."""
    lk = SE.lcb_keys()
    bad, bad_ws, good = _functional(901, ""), _functional(902, "  \n"), _functional(903, "class Solution:\n    def solve(self, n):")
    assert SE.eligible(bad, lk) == (False, "missing_starter_code") == SE.eligible(bad_ws, lk)
    nofn = _functional(904, "")
    nofn["metadata"]["testtype"] = "stdin"                       # fn_name alone marks it functional too
    assert SE.eligible(nofn, lk) == (False, "missing_starter_code")
    assert SE.eligible(good, lk) == (True, None)
    assert SE.eligible(trow(905), lk) == (True, None)            # stdin with an empty starter code stays eligible
    text = IT.row_of(good)["messages"][-1]["content"]
    assert LIT.FORMATTING_MESSAGE_WITH_STARTER_CODE in text and "def solve" in text
    assert LIT.FORMATTING_WITHOUT_STARTER_CODE not in text
    cls = SE.classify([bad, bad_ws, good, trow(905)], lk)
    f = cls["funnel"]
    assert f["missing_starter_code"] == 2 and f["eligible"] == 2 and set(cls["meta"]) == {good["id"], trow(905)["id"]}
    assert "missing_starter_code" in SE.RULE["eligible"]


def test_taco_title_includes_codeforces(env):
    """Audit b32 #5: title_norm handles Codeforces index prefixes, so taco_title gives Codeforces a title key; a
    Codeforces TACO copy of an LCB problem with no usable pid / date and an altered statement leaks by title."""
    r = trow(906, "codeforces", url="", name="B. Some Lcb Title")
    r["metadata"]["url"] = None
    assert SE.taco_title(r) == SE.title_norm("B. Some Lcb Title", "codeforces") == "some-lcb-title"
    assert SE.eligible(r, SE.lcb_keys()) == (False, "leak:title")
    assert SE.taco_title(trow(907, "codechef", name="X")) == ""
