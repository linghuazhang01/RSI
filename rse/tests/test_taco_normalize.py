"""TACO-Verified normaliser (data/scripts/normalize_taco.py), CPU only, synthetic data only.

Synthetic raw files are CRLF pretty-printed JSON arrays like taco_verified.json. Covered: objects split across chunk
boundaries (and multi-byte characters), stdin str / list tests, dedup, conflicts, codewars unwrap, leetcode quoted
args, dict rejection, len_mismatch / io_parse / zero_tests, too few tests and oversize tests (counted, not dropped),
duplicate problems (duplicate taco id refused, duplicate pid counted), the index round trip through
rse.lcb.grade.read_row / tests_from_row, --check detecting a tampered file, a source sha mismatch refused, the row key
set, unsorted raw order, the unchanged LCB prompt builder, and fetch_taco.sh syntax."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.lcb import grade as LG  # noqa: E402
from rse.lcb import items as LIT  # noqa: E402

_spec = importlib.util.spec_from_file_location("normalize_taco_t", REPO / "data" / "scripts" / "normalize_taco.py")
NT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NT)


# ---------------------------------------------------------------- fixtures
def io(inputs, outputs, fn_name=None) -> str:
    d = {"inputs": inputs, "outputs": outputs}
    if fn_name is not None:
        d["fn_name"] = fn_name
    return json.dumps(d)


def raw_row(tid, source="codeforces", **kw) -> dict:
    r = {"id": tid, "question": kw.pop("question", "Given n, print n+1. Long statement text. " * 8 +
                                       "\n-----Sample Input-----\n3\n-----Sample Output-----\n4\n"),
         "solutions": ["print(int(input())+1)", "n=int(input());print(n+1)", "import sys\nprint(1)", "x"],
         "starter_code": "", "input_output": io(["3\n", "5\n", "7\n", "9\n", "11\n"], ["4\n", "6\n", "8\n", "10\n",
                                                                                     "12\n"]),
         "difficulty": "MEDIUM", "raw_tags": "['math']", "name": None, "source": source, "tags": "['Math']",
         "skill_types": "[]", "url": f"https://codeforces.com/problemset/problem/{1000 + tid}/A",
         "Expected Auxiliary Space": None, "time_limit": "1 second", "date": "2020-09-07",
         "picture_num": "0", "memory_limit": "256 megabytes", "Expected Time Complexity": None}
    r.update(kw)
    return r


def write_raw(d: Path, rows: list) -> Path:
    """CRLF, 4-space pretty-printed JSON array (the layout of taco_verified.json)."""
    d.mkdir(parents=True, exist_ok=True)
    p = d / NT.RAW_FILE
    p.write_bytes(json.dumps(rows, indent=4, ensure_ascii=False).replace("\n", "\r\n").encode("utf-8"))
    return p


def sources_for(tmp: Path, raw: Path, n: int) -> Path:
    s = json.loads(NT.SOURCES.read_text())
    s["files"] = {NT.RAW_FILE: {"bytes": raw.stat().st_size, "sha256": NT.sha_file(raw)}}
    s["n_rows"] = n
    p = tmp / "sources.json"
    p.write_text(json.dumps(s))
    return p


def corpus() -> list:
    q_lc = "Return the min flips. " * 20
    return [
        raw_row(10),                                                                    # plain stdin, ok
        raw_row(3, input_output=io([["1 2", "3"], ["4 5", "6"]] * 3, [["3", "x"], ["9", "y"]] * 3)),  # list joined
        raw_row(7, input_output=io(["1\n", "1\n"], ["2\n", "3\n"])),                    # conflicting outputs
        raw_row(8, input_output="not json"),                                            # io_parse
        raw_row(9, input_output=io(["1"], ["2", "3"])),                                 # len_mismatch
        raw_row(11, input_output=io([], [])),                                           # zero_tests
        raw_row(12, input_output=io(["1\n", "2\n"], ["2\n", "3\n"])),                   # too few tests (kept)
        raw_row(13, input_output=io(["9" * 600_000, "8" * 600_000], ["1", "2"])),       # oversize (kept)
        raw_row(14, source="leetcode", question=q_lc, url="https://leetcode.com/problems/flip-string/",
                starter_code="class Solution:\n    def minFlips(self, s: str, k: int) -> int:\n        ",
                input_output=io([['"00110"', 2], ['"010"', 1]], [1, 2], fn_name="minFlips"), date=None),
        raw_row(15, source="codewars", question="Kata statement. " * 20, url="https://www.codewars.com/kata/5ab12",
                starter_code="def f(a, b):\n\t", input_output=io([["ab", "ba"], ["x", "y"]], [[True], [False]],
                                                                  fn_name="f"), date=None),
        raw_row(16, source="codewars", input_output=io([[{"a": 1}]], [[1]], fn_name="g"), date=None),  # dict_value
        raw_row(17, url="https://codeforces.com/contest/1010/problem/A"),               # same pid as 10 (dup problem)
        raw_row(18, source="atcoder", url="https://atcoder.jp/contests/abc098/tasks/arc098_a",
                name="AtCoder Beginner Contest 098 - Attention", date=None, question="Statement — 注意. " * 20),
    ]


@pytest.fixture()
def built(tmp_path):
    rows = corpus()
    raw = write_raw(tmp_path / "raw", rows)
    src = sources_for(tmp_path, raw, len(rows))
    out, tests = tmp_path / "out", tmp_path / "tests"
    rep = NT.build(raw.parent, out, tests, chunk=97, sources_path=src, expect_n=len(rows))
    return {"tmp": tmp_path, "raw": raw, "src": src, "out": out, "tests": tests, "rep": rep, "n": len(rows)}


def rows_of(out: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, (out / NT.NORMALISED).read_text().splitlines())}


# ---------------------------------------------------------------- shared names
def test_shared_names():
    assert (NT.DATASET, NT.ROLE, NT.NORMALISED, NT.TESTS_FILE, NT.TESTS_INDEX, NT.REFS, NT.REPORT,
            NT.TESTS_VERSION, NT.REF_K) == ("taco_verified", "T_S", "taco_verified.jsonl", "taco_tests.jsonl",
                                            "taco_tests_index.json", "taco_refs.jsonl", "taco_report.json",
                                            "taco_tests-1", 3)
    s = json.loads(NT.SOURCES.read_text())
    assert s["repo"] == "likaixin/TACO-verified" and s["revision"] == "9e68575e01938f016199eda6f07d1a7ce96b35e1"
    assert s["n_rows"] == 12898 and s["files"][NT.RAW_FILE] == {
        "bytes": 1925884524, "sha256": "d0593d49df5466f53bbe701a830ade4fda1b2c8b57d47a0b76399c783892287e"}
    assert "{revision}" in s["url"] and "{file}" in s["url"]
    cfg = REPO / "rse" / "taco" / "config.py"
    if cfg.exists():                         # engineer B's module: the shared names must agree
        sys.path.insert(0, str(REPO))
        from rse.taco import config as TC
        for k in ("DATASET", "ROLE", "NORMALISED", "TESTS_FILE", "TESTS_INDEX", "REFS", "REPORT", "TESTS_VERSION",
                  "REF_K"):
            assert getattr(TC, k) == getattr(NT, k), k


# ---------------------------------------------------------------- streaming
@pytest.mark.parametrize("chunk", [1, 2, 7, 64, 1 << 20])
def test_iter_raw_chunks(tmp_path, chunk):
    rows = [raw_row(1, question="é 注意 \\ \"q\" " * 5), raw_row(2), {"id": 3, "x": [1, {"y": "]}"}]}]
    p = write_raw(tmp_path, rows)
    assert b"\r\n" in p.read_bytes()
    assert list(NT.iter_raw(p, chunk=chunk)) == rows


@pytest.mark.parametrize("text,msg", [("{}", "not a JSON array"), ('[{"a": 1},\r\n', "truncated"),
                                      ('[{"a": 1} {"b": 2}]', "expected ','"), ("[1, 2]", "not an object"),
                                      ('[{"a": 1}] x', "trailing"), ('[{"a": tru}]', "malformed")])
def test_iter_raw_rejects(tmp_path, text, msg):
    p = tmp_path / "x.json"
    p.write_text(text)
    with pytest.raises(ValueError, match=msg):
        list(NT.iter_raw(p, chunk=3))


def test_iter_raw_empty_array(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("[\r\n]\r\n")
    assert list(NT.iter_raw(p, chunk=2)) == []
    p.write_bytes(b"\xef\xbb\xbf[{\"a\": 1}]")
    assert list(NT.iter_raw(p, chunk=1)) == [{"a": 1}]


# ---------------------------------------------------------------- field derivations
def test_platform_pid_title_contest():
    assert NT.platform_pid("codeforces", "https://codeforces.com/problemset/problem/1899/a") == "1899_A"
    assert NT.platform_pid("codeforces", "https://codeforces.com/contest/1157/problem/B1") == "1157_B1"
    assert NT.platform_pid("atcoder", "https://atcoder.jp/contests/abc098/tasks/arc098_a") == "arc098_a"
    assert NT.platform_pid("leetcode", "https://leetcode.com/problems/two-sum/") == "two-sum"
    assert NT.platform_pid("codewars", "https://www.codewars.com/kata/5AB12") == "5ab12"
    assert NT.platform_pid("codechef", "https://www.codechef.com/problems/CHEFX") == "CHEFX"
    assert NT.platform_pid("codeforces", None) is None and NT.platform_pid("geeksforgeeks", "https://x/y") is None
    assert NT.title_of("atcoder", "AtCoder Beginner Contest 162 - Sum of gcd of Tuples (Hard)", None) == \
        "Sum of gcd of Tuples (Hard)"
    assert NT.title_of("leetcode", None, "https://leetcode.com/problems/two-sum/") == "two-sum"
    assert NT.title_of("codeforces", None, "https://codeforces.com/contest/1/problem/A") == ""
    assert NT.contest_of("atcoder", "https://atcoder.jp/contests/abc162/tasks/abc162_e") == "abc162"
    assert NT.contest_of("codeforces", "https://codeforces.com/problemset/problem/1157/C") == "1157"
    assert NT.contest_of("leetcode", "https://leetcode.com/problems/two-sum/") == ""


def test_list_field_is_literal_only():
    assert NT._list_field("['dp', 'greedy']") == ["dp", "greedy"]
    assert NT._list_field("__import__('os').system('true')") == []
    assert NT._list_field(None) == [] and NT._list_field("[1, 'a']") == ["a"]


# ---------------------------------------------------------------- convert_tests
def test_convert_stdin_str_list_dedup():
    t, fn, notes = NT.convert_tests(io(["1 2\n", "1  2", ["3", "4"]], ["3\n", "3", ["7", "x"]]), "codechef")
    assert fn is None and [x["input"] for x in t] == ["1 2\n", "3\n4"]
    assert t[1]["output"] == "7\nx" and all(x["testtype"] == "stdin" for x in t)
    assert notes == {"n_raw": 3, "list_joined": 2, "duplicates_removed": 1}   # values joined
    assert NT.test_bytes(t) == len("1 2\n3\n") + len("3\n4") + len("7\nx")


@pytest.mark.parametrize("io_json,reason", [
    (io(["1", "1 "], ["2", "3"]), "conflicting_outputs"),
    ("{bad", "io_parse"), (json.dumps([1]), "io_parse"), (None, "io_parse"),
    (json.dumps({"inputs": "x", "outputs": []}), "io_parse"),
    (io(["1"], ["1", "2"]), "len_mismatch"), (io([], []), "zero_tests"),
    (io([1], ["1"]), "bad_type"), (io([["a", 1]], ["1"]), "bad_type"),
    (io([[{"k": 1}]], [1], "f"), "dict_value"), (io([[1]], [[{"k": 1}]], "f"), "dict_value"),
    (io([1], [1], "f"), "bad_type"),
    (json.dumps({"inputs": [[1]], "outputs": [1], "fn_name": 3}), "bad_type"),
    ('{"inputs": [[NaN]], "outputs": [1], "fn_name": "f"}', "non_finite"),
    ('{"inputs": [[1]], "outputs": [Infinity], "fn_name": "f"}', "non_finite"),
])
def test_convert_rejects(io_json, reason):
    with pytest.raises(NT.ConversionError) as e:
        NT.convert_tests(io_json, "codewars")
    assert e.value.reason == reason


def test_convert_leetcode_quoted_args_and_no_unwrap():
    t, fn, notes = NT.convert_tests(io([['"00110"', 2], ['"a\\"b"', [1, 2]], ["plain", 0]], [[1], [2], [3]],
                                       "minFlips"), "leetcode")
    assert fn == "minFlips" and notes["quoted_args_fixed"] == 2 and "output_unwrapped" not in notes
    assert [x["input"] for x in t] == ['"00110"\n2', '"a\\"b"\n[1, 2]', '"plain"\n0']
    assert [json.loads(x["output"]) for x in t] == [[1], [2], [3]]
    assert all(x["testtype"] == "functional" for x in t)
    # the encoding is what lcb_runner's functional path decodes: one JSON value per line, one JSON output
    assert [json.loads(line) for line in t[1]["input"].split("\n")] == ['a"b', [1, 2]]
    # quoted str outputs (seen on real rows: remove-k-digits expects '"1219"') are unquoted the same way
    t3, _, n3 = NT.convert_tests(io([['"1432219"', 3], ['"10"', 2]], ['"1219"', "0"], "removeKdigits"), "leetcode")
    assert n3["quoted_outputs_fixed"] == 1 and [json.loads(x["output"]) for x in t3] == ["1219", "0"]


def test_convert_codewars_unwrap_and_quotes_kept():
    t, fn, notes = NT.convert_tests(io([['"x"', 1], ["y", 2]], [[True], [False]], "f"), "codewars")
    assert notes["output_unwrapped"] is True and "quoted_args_fixed" not in notes
    assert [x["output"] for x in t] == ["true", "false"] and t[0]["input"] == '"\\"x\\""\n1'
    t2, _, n2 = NT.convert_tests(io([[1], [2]], [[1], [2, 3]], "f"), "codewars")      # not all one-element
    assert "output_unwrapped" not in n2 and t2[0]["output"] == "[1]"


def test_convert_functional_dedup_is_exact():
    t, _, notes = NT.convert_tests(io([["a b"], ["a  b"], ["a b"]], [1, 2, 1], "f"), "leetcode")
    assert len(t) == 2 and notes["duplicates_removed"] == 1


def test_split_public():
    tests = [{"input": "3\n", "output": "4\n", "testtype": "stdin"},
             {"input": "33\n", "output": "34\n", "testtype": "stdin"},
             {"input": "", "output": "x", "testtype": "stdin"}]
    q = "Read n.\n-----Sample Input-----\n3\n\n-----Sample Output-----\n4\nAlso 335 appears."
    pub, priv = NT.split_public(tests, q, None)
    assert pub == tests[:1] and priv == tests[1:]
    assert NT.split_public(tests, q, "f") == ([], tests)
    big = [{"input": "1 " * 1500, "output": "", "testtype": "stdin"}]
    assert NT.split_public(big, "1 " * 3000, None)[0] == []


# ---------------------------------------------------------------- rows and build
def test_row_key_set_and_prompt_builder(built):
    rows = rows_of(built["out"])
    assert len(rows) == built["n"]
    for r in rows.values():
        assert tuple(r) == NT.ROW_KEYS and tuple(r["metadata"]) == NT.META_KEYS
        assert r["dataset"] == "taco_verified" and r["category"] == "code" and r["reference"] is None
        it = LIT.row_of(r)                      # the unchanged LCB item builder consumes the row
        assert it["messages"][1]["content"].startswith("### Question:") or r["prompt"] in it["messages"][1]["content"]
        assert LIT.ID_RE.search(json.dumps(r)).group(1) == r["id"]
    ids = list(rows)
    assert [rows[i]["metadata"]["taco_id"] for i in ids] == sorted(rows[i]["metadata"]["taco_id"] for i in ids)
    m = rows["taco/codeforces/10"]["metadata"]
    assert m["contest_date"] == "2020-09-07T00:00:00" and m["difficulty"] == "medium" and m["platform_pid"] == "1010_A"
    assert m["contest_id"] == "1010" and m["tags"] == ["Math"] and m["n_solutions"] == 4 and m["errata"] is None
    assert m["n_public"] == 1 and m["public_tests"][0]["input"] == "3\n"
    a = rows["taco/atcoder/18"]["metadata"]
    assert a["question_title"] == "Attention" and a["contest_id"] == "abc098" and a["platform_pid"] == "arc098_a"
    assert a["contest_date"] is None
    lc = rows["taco/leetcode/14"]["metadata"]
    assert lc["testtype"] == "functional" and lc["fn_name"] == "minFlips" and lc["public_tests"] == []
    assert lc["conv_notes"]["quoted_args_fixed"] == 2 and lc["question_title"] == "flip-string"


def test_no_silent_drops(built):
    rows, rep = rows_of(built["out"]), built["rep"]
    conv = {i: r["metadata"]["conversion"] for i, r in rows.items()}
    assert conv["taco/codeforces/7"] == "conflicting_outputs" and conv["taco/codeforces/8"] == "io_parse"
    assert conv["taco/codeforces/9"] == "len_mismatch" and conv["taco/codeforces/11"] == "zero_tests"
    assert conv["taco/codewars/16"] == "dict_value"
    assert rep["conversion"] == {"conflicting_outputs": 1, "dict_value": 1, "io_parse": 1, "len_mismatch": 1,
                                 "ok": 8, "zero_tests": 1}
    assert sum(rep["conversion"].values()) == rep["n"] == built["n"] == rep["unique_ids"] == rep["unique_taco_ids"]
    assert rep["rows_with_tests"] == 8 and rep["conversion_failed_by_source"]["codeforces"]["io_parse"] == 1
    for i, c in conv.items():                    # failed rows keep a row but have no tests / refs line
        if c != "ok":
            assert rows[i]["metadata"]["n_tests"] == 0 and rows[i]["metadata"]["public_tests"] == []
    idx = json.loads((built["out"] / NT.TESTS_INDEX).read_text())
    refs = [json.loads(x) for x in (built["out"] / NT.REFS).read_text().splitlines()]
    ok = sorted((i for i, c in conv.items() if c == "ok"), key=lambda i: rows[i]["metadata"]["taco_id"])
    assert sorted(idx["tests"]) == sorted(ok) and [r["id"] for r in refs] == ok
    assert all(len(r["solutions"]) <= NT.REF_K for r in refs) and refs[0]["solutions"][0] == "print(int(input())+1)"


def test_small_oversize_and_duplicate_problems_reported_not_dropped(built):
    rows, rep = rows_of(built["out"]), built["rep"]
    assert rows["taco/codeforces/12"]["metadata"]["n_tests"] == 2
    assert rows["taco/codeforces/13"]["metadata"]["test_bytes"] == 1_200_002
    assert rep["info_converted_n_tests_lt_5"] == 5        # rows 3 (after dedup), 12, 13, 14, 15
    assert rep["info_converted_test_bytes_gt_1MiB"] == 1
    assert rep["duplicate_pid_groups"] == 1 and rep["duplicate_pid_rows"] == 2   # codeforces 1010_A twice
    assert rows["taco/codeforces/3"]["metadata"]["conv_notes"] == {"list_joined": 12, "duplicates_removed": 4}
    assert rep["testtype"] == {"functional": 2, "stdin": 6}
    assert rep["source_x_difficulty"]["codeforces"]["MEDIUM"] == 9


def test_index_round_trip_through_grader(built):
    idx = json.loads((built["out"] / NT.TESTS_INDEX).read_text())
    assert idx["version"] == NT.TESTS_VERSION
    rows = rows_of(built["out"])
    for i, e in idx["tests"].items():
        r = LG.read_row(str(built["tests"]), e["file"], e["offset"], e["length"], e["sha256"])
        assert r["question_id"] == i
        io_, n_pub = LG.tests_from_row(r)
        m = rows[i]["metadata"]
        assert n_pub == m["n_public"] and len(io_["inputs"]) == m["n_tests"] == LG.check_tests(io_)
        assert io_["fn_name"] == m["fn_name"]
        assert io_["inputs"][:n_pub] == [t["input"] for t in m["public_tests"]]
    lines = (built["tests"] / NT.TESTS_FILE).read_bytes().splitlines(keepends=True)
    assert [idx["tests"][i]["line"] for i in sorted(idx["tests"], key=lambda i: idx["tests"][i]["offset"])] == \
        list(range(len(lines)))
    cw = LG.tests_from_row(LG.read_row(str(built["tests"]), **{k: idx["tests"]["taco/codewars/15"][k] for k in
                                                                ("file", "offset", "length", "sha256")}))[0]
    assert cw == {"inputs": ['"ab"\n"ba"', '"x"\n"y"'], "outputs": ["true", "false"], "fn_name": "f"}
    with pytest.raises(ValueError, match="mismatch"):
        e = idx["tests"]["taco/codeforces/10"]
        LG.read_row(str(built["tests"]), e["file"], e["offset"] + 1, e["length"], e["sha256"])


def test_report_hashes_and_determinism(built, tmp_path):
    rep = built["rep"]
    for n in (NT.NORMALISED, NT.REFS, NT.TESTS_INDEX):
        assert rep["outputs"][n]["sha256"] == NT.sha_file(built["out"] / n)
    assert rep["outputs"][NT.TESTS_FILE]["sha256"] == NT.sha_file(built["tests"] / NT.TESTS_FILE)
    assert rep["sources"]["files"][NT.RAW_FILE]["sha256"] == NT.sha_file(built["raw"])
    out2, t2 = tmp_path / "o2", tmp_path / "t2"
    NT.build(built["raw"].parent, out2, t2, chunk=1 << 20, sources_path=built["src"], expect_n=built["n"])
    for n in (NT.NORMALISED, NT.REFS, NT.TESTS_INDEX, NT.REPORT):
        assert (out2 / n).read_bytes() == (built["out"] / n).read_bytes(), n
    assert (t2 / NT.TESTS_FILE).read_bytes() == (built["tests"] / NT.TESTS_FILE).read_bytes()
    assert not [p for p in list(out2.iterdir()) + list(t2.iterdir()) if p.name.endswith((".tmp", ".sorted"))]


def test_unsorted_raw_is_written_in_id_order(tmp_path):
    rows = [raw_row(5), raw_row(2), raw_row(9), raw_row(1)]
    raw = write_raw(tmp_path / "raw", rows)
    src = sources_for(tmp_path, raw, 4)
    NT.build(raw.parent, tmp_path / "o", tmp_path / "t", chunk=50, sources_path=src, expect_n=4)
    tl = [json.loads(x)["question_id"] for x in (tmp_path / "t" / NT.TESTS_FILE).read_text().splitlines()]
    assert tl == ["taco/codeforces/1", "taco/codeforces/2", "taco/codeforces/5", "taco/codeforces/9"]
    idx = json.loads((tmp_path / "o" / NT.TESTS_INDEX).read_text())["tests"]
    for i, e in idx.items():
        assert LG.read_row(str(tmp_path / "t"), e["file"], e["offset"], e["length"], e["sha256"])["question_id"] == i
    assert NT.main(["--raw-dir", str(raw.parent), "--out-dir", str(tmp_path / "o"), "--tests-dir",
                    str(tmp_path / "t"), "--check", "--sources", str(src), "--expect-n", "4"]) == 0


def test_duplicate_taco_id_and_wrong_count_refused(tmp_path):
    rows = [raw_row(1), raw_row(1, source="atcoder", url=None)]
    raw = write_raw(tmp_path / "raw", rows)
    src = sources_for(tmp_path, raw, 2)
    with pytest.raises(SystemExit, match="duplicate taco id 1"):
        NT.build(raw.parent, tmp_path / "o", tmp_path / "t", sources_path=src, expect_n=2)
    raw = write_raw(tmp_path / "raw", [raw_row(1), raw_row(2)])
    src = sources_for(tmp_path, raw, 3)
    with pytest.raises(SystemExit, match="expected 3 rows"):
        NT.build(raw.parent, tmp_path / "o", tmp_path / "t", sources_path=src)
    assert not (tmp_path / "o" / NT.NORMALISED).exists()
    for bad in ({"id": "x"}, {"id": 4, "source": 'co"de'}, {"id": True, "source": "aizu"}):
        with pytest.raises(SystemExit):
            NT.normal_row(dict(raw_row(4), **bad))


def test_check_detects_tamper_and_writes_nothing(built, capsys):
    args = ["--raw-dir", str(built["raw"].parent), "--out-dir", str(built["out"]), "--tests-dir",
            str(built["tests"]), "--check", "--sources", str(built["src"]), "--expect-n", str(built["n"]),
            "--chunk", "61"]
    before = {p: p.stat().st_mtime_ns for p in list(built["out"].iterdir()) + list(built["tests"].iterdir())}
    assert NT.main(args) == 0
    assert json.loads(capsys.readouterr().out)["check"] == "OK"
    after = {p: p.stat().st_mtime_ns for p in list(built["out"].iterdir()) + list(built["tests"].iterdir())}
    assert before == after
    tf = built["tests"] / NT.TESTS_FILE
    b = tf.read_bytes()
    tf.write_bytes(b[:-1] + b" \n")
    assert NT.main(args) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["check"] == "MISMATCH" and out["differs"] == [NT.TESTS_FILE]
    tf.write_bytes(b)
    (built["out"] / NT.REPORT).unlink()
    assert NT.main(args) == 1
    assert json.loads(capsys.readouterr().out)["files"][NT.REPORT] == "MISSING"


def test_source_sha_mismatch_refused(built, tmp_path):
    s = json.loads(built["src"].read_text())
    s["files"][NT.RAW_FILE]["sha256"] = "0" * 64
    bad = tmp_path / "bad_sources.json"
    bad.write_text(json.dumps(s))
    with pytest.raises(SystemExit, match="does not match taco_sources.json"):
        NT.build(built["raw"].parent, tmp_path / "o3", tmp_path / "t3", sources_path=bad, expect_n=built["n"])
    s["files"][NT.RAW_FILE]["sha256"] = NT.sha_file(built["raw"])
    s["files"][NT.RAW_FILE]["bytes"] += 1
    bad.write_text(json.dumps(s))
    with pytest.raises(SystemExit, match="does not match"):
        NT.build(built["raw"].parent, tmp_path / "o3", tmp_path / "t3", sources_path=bad, expect_n=built["n"])
    with pytest.raises(SystemExit, match="missing"):
        NT.build(tmp_path / "nowhere", tmp_path / "o3", tmp_path / "t3", sources_path=built["src"])
    assert not (tmp_path / "o3").exists()


def test_cli_runs_isolated(built, tmp_path):
    r = subprocess.run([sys.executable, "-I", str(REPO / "data" / "scripts" / "normalize_taco.py"), "--raw-dir",
                        str(built["raw"].parent), "--out-dir", str(built["out"]), "--tests-dir", str(built["tests"]),
                        "--check", "--sources", str(built["src"]), "--expect-n", str(built["n"])],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and json.loads(r.stdout)["check"] == "OK", r.stderr


def test_default_locations(monkeypatch, tmp_path):
    for k in ("RSE_TACO_RAW_DIR", "RSE_TACO_PROCESSED_DIR", "RSE_TACO_TESTS_DIR"):
        monkeypatch.delenv(k, raising=False)
    assert NT.raw_dir() == REPO / "data" / "raw" / "taco_verified"
    # a subdirectory: data/processed/taco_verified.jsonl belongs to the older data pipeline (another schema)
    assert NT.processed_dir() == REPO / "data" / "processed" / "taco"
    assert NT.tests_dir() == REPO / "data" / "processed" / "taco" / "taco_tests"
    from rse.taco import config as TC
    assert TC.processed_dir() == NT.processed_dir() and TC.tests_dir() == NT.tests_dir()
    assert TC.raw_dir() == NT.raw_dir()
    monkeypatch.setenv("RSE_TACO_PROCESSED_DIR", str(tmp_path))
    assert NT.tests_dir() == tmp_path / "taco_tests"
    monkeypatch.setenv("RSE_TACO_TESTS_DIR", str(tmp_path / "t"))
    monkeypatch.setenv("RSE_TACO_RAW_DIR", str(tmp_path / "r"))
    assert NT.tests_dir() == tmp_path / "t" and NT.raw_dir() == tmp_path / "r"


# ---------------------------------------------------------------- fetch script
def test_fetch_script_syntax_and_verify(tmp_path):
    sh = REPO / "data" / "scripts" / "fetch_taco.sh"
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0
    r = subprocess.run(["bash", str(sh), "--verify"], env={"PATH": "/usr/bin:/bin:" + str(Path(sys.executable).parent),
                                                            "TACO_RAW_DIR": str(tmp_path), "RSI_PYTHON_CPU":
                                                            sys.executable}, capture_output=True, text=True)
    assert r.returncode == 1 and "missing" in r.stderr
    assert not (tmp_path / "_provenance_taco.json").exists()
    text = sh.read_text()
    assert "curl -L --fail --http1.1 -C - --retry 5" in text and "exit 2" in text and "hashlib" in text
    assert hashlib.sha256(text.encode()).hexdigest()   # file readable
