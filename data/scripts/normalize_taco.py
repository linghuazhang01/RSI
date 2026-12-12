"""Normalise TACO-Verified (likaixin/TACO-verified, all 12,898 rows of taco_verified.json) for role T_S, the code
construction set of the 32k experiment. Faithful conversion only: no selection policy (that is rse/taco/sets.py).

    python3 -I data/scripts/normalize_taco.py [--raw-dir D] [--out-dir D] [--tests-dir D] [--check]

Default locations (env first): raw $RSE_TACO_RAW_DIR or data/raw/taco_verified/; out $RSE_TACO_PROCESSED_DIR or
data/processed/taco/ (a subdirectory: data/processed/taco_verified.jsonl belongs to the older data pipeline); tests
$RSE_TACO_TESTS_DIR or <out>/taco_tests/.

Writes (atomically: <name>.tmp, then replace):
  <out>/taco_verified.jsonl       one row per raw row, sorted by TACO id, written even when the test conversion fails
                                  (metadata.conversion = 'ok' or the reason). Unified schema of normalize_lcb.py: id
                                  taco/<source>/<taco_id>, dataset taco_verified, category code, prompt = question
                                  verbatim, metadata holds every key rse.lcb.items.row_of reads plus TACO extras.
  <tests>/taco_tests.jsonl        one line per converted row, in the LiveCodeBench raw-row shape that
                                  rse.lcb.grade.tests_from_row reads: question_id, public_test_cases (JSON string),
                                  private_test_cases (plain JSON string, no pickle), metadata (JSON string, func_name)
  <out>/taco_tests_index.json     id -> {file, line, offset, length, sha256} of that line (rse.lcb.grade.read_row)
  <out>/taco_refs.jsonl           {id, solutions: the first REF_K reference solutions in dataset order} per converted
                                  row. UNTRUSTED code: executed only inside the grader sandbox (refcheck)
  <out>/taco_report.json          counts: source x difficulty, conversion reasons (no silent drops), testtypes, date
                                  range, informational test-size counts, duplicate pids, source + output hashes

Field derivations where TACO cannot fill an LCB field:
  question_title  atcoder: the crawled name after its last ' - '; leetcode: the url slug; others: name if any, else ''
  contest_id      atcoder: the contest of the url (abc162); codeforces: the contest number; others: ''
  contest_date    TACO date + 'T00:00:00' when it is a YYYY-MM-DD string, else null (= unknown). TACO dates contain
                  placeholders: use them only to exclude rows, never as a true date
  difficulty      the TACO label, lowercase (medium, medium_hard, hard, ...); taco_difficulty keeps the original
  public_tests    stdin tests whose token-normalised input occurs (on token boundaries) in the token-normalised
                  statement; functional tests are never public
  errata          null (no TACO errata list exists)

Untrusted input: the raw file is parsed with json only, as a stream (never json.load of the whole file); tag strings
with ast.literal_eval (never runs code). The source file's size and SHA-256 are checked against taco_sources.json
first. --check recomputes everything and compares each output's SHA-256 with the file on disk; it writes nothing in
the output dirs (an order-fixing spill may use the system temp dir) and exits 1 on any difference.
"""
from __future__ import annotations

import argparse
import ast
import codecs
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
SOURCES = HERE / "taco_sources.json"

# ---- shared names (rse/taco/config.py defines the same values; its test asserts equality)
DATASET = "taco_verified"
ROLE = "T_S"
NORMALISED = "taco_verified.jsonl"
TESTS_FILE = "taco_tests.jsonl"
TESTS_INDEX = "taco_tests_index.json"
REFS = "taco_refs.jsonl"
REPORT = "taco_report.json"
TESTS_VERSION = "taco_tests-1"
REF_K = 3

RAW_FILE = "taco_verified.json"
N_ROWS = 12898
PUBLIC_MAX_CHARS = 2000
CHUNK = 1 << 24
# informational thresholds of the report only (the policy lives in rse/taco/config.py)
INFO_MIN_TESTS = 5
INFO_MAX_TEST_BYTES = 1 << 20
SOURCE_RE = re.compile(r"^[a-z0-9_]+$")
DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")

ROW_KEYS = ("id", "dataset", "category", "split_pool", "prompt", "messages", "reference", "metadata")
META_KEYS = ("question_title", "platform", "contest_id", "contest_date", "difficulty", "starter_code", "public_tests",
             "fn_name", "testtype", "errata", "taco_id", "url", "platform_pid", "taco_difficulty", "tags",
             "skill_types", "time_limit", "memory_limit", "picture_num", "n_tests", "n_tests_raw", "n_public",
             "test_bytes", "n_solutions", "conversion", "conv_notes")
REASONS = ("io_parse", "zero_tests", "len_mismatch", "bad_type", "dict_value", "non_finite", "conflicting_outputs",
           "no_question")


# ---------------------------------------------------------------- locations
def raw_dir() -> Path:
    return Path(os.environ.get("RSE_TACO_RAW_DIR") or DATA / "raw" / "taco_verified")


def processed_dir() -> Path:
    """Default data/processed/taco/, NOT data/processed/: the older data pipeline (data/scripts/normalize.py,
    check_data.py, make_simple_data.py) owns data/processed/taco_verified.jsonl (10,806 rows, another schema), and
    the same file name there would be overwritten or mistaken for this one."""
    return Path(os.environ.get("RSE_TACO_PROCESSED_DIR") or DATA / "processed" / "taco")


def tests_dir(processed: Path | None = None) -> Path:
    if os.environ.get("RSE_TACO_TESTS_DIR"):
        return Path(os.environ["RSE_TACO_TESTS_DIR"])
    return Path(processed or processed_dir()) / "taco_tests"


# ---------------------------------------------------------------- helpers
class ConversionError(ValueError):
    def __init__(self, reason: str, fn_name=None, n_raw: int = 0):
        assert reason in REASONS, reason
        super().__init__(reason)
        self.reason, self.fn_name, self.n_raw = reason, fn_name, n_raw


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tok(s: str) -> str:
    """Whitespace-token normalisation."""
    return " ".join(s.split())


def check_sources(raw: Path, sources: dict, verify_hash: bool = True) -> dict:
    out, bad = {}, []
    for f, want in sources["files"].items():
        p = raw / f
        if not p.exists():
            bad.append(f"{f}: missing (bash data/scripts/fetch_taco.sh)")
            continue
        size = p.stat().st_size
        got = {"bytes": size, "sha256": want["sha256"]}
        if size == want["bytes"] and verify_hash:
            got["sha256"] = sha_file(p)
        if got != {"bytes": want["bytes"], "sha256": want["sha256"]}:
            bad.append(f"{f}: {got} != {want}")
        out[f] = got
    if bad:
        raise SystemExit("normalize_taco: source file does not match taco_sources.json:\n  - " + "\n  - ".join(bad))
    return out


# ---------------------------------------------------------------- streaming parse
def iter_raw(path, chunk: int = CHUNK):
    """Yield the objects of one top-level JSON array without loading the file: incremental UTF-8 decoding plus
    json.JSONDecoder.raw_decode over a growing buffer. Objects may span any number of chunks. Raises ValueError on a
    malformed or truncated array, or a non-object element."""
    dec = json.JSONDecoder()
    utf8 = codecs.getincrementaldecoder("utf-8")()
    ws = " \t\r\n"
    with open(path, "rb") as fh:
        buf, pos, eof = "", 0, False

        def more(grow: bool = False) -> bool:
            # grow: an element did not fit; read at least as much again as is buffered, so an element of size S
            # costs O(log(S / chunk)) parse retries instead of O(S / chunk)
            nonlocal buf, pos, eof
            if eof:
                return False
            b = fh.read(max(chunk, len(buf) - pos) if grow else chunk)
            if not b:
                eof = True
                tail = utf8.decode(b"", final=True)
                if tail:
                    buf, pos = buf[pos:] + tail, 0
                    return True
                return False
            buf, pos = buf[pos:] + utf8.decode(b), 0
            return True

        def skip_ws() -> bool:
            nonlocal pos
            while True:
                while pos < len(buf) and buf[pos] in ws:
                    pos += 1
                if pos < len(buf):
                    return True
                if not more():
                    return False

        while not buf and more():
            pass
        if buf.startswith("\ufeff"):            # UTF-8 byte-order mark
            pos = 1
        if not skip_ws() or buf[pos] != "[":
            raise ValueError("iter_raw: the file is not a JSON array")
        pos += 1
        first = True
        while True:
            if not skip_ws():
                raise ValueError("iter_raw: truncated array (no closing ']')")
            c = buf[pos]
            if c == "]":
                pos += 1
                break
            if not first:
                if c != ",":
                    raise ValueError(f"iter_raw: expected ',' or ']', got {c!r}")
                pos += 1
                if not skip_ws():
                    raise ValueError("iter_raw: truncated array after ','")
            while True:
                try:
                    obj, end = dec.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError:
                    if not more(grow=True):
                        raise ValueError("iter_raw: malformed or truncated element") from None
            if not isinstance(obj, dict):
                raise ValueError(f"iter_raw: element is a {type(obj).__name__}, not an object")
            pos, first = end, False
            yield obj
        if skip_ws():
            raise ValueError("iter_raw: trailing data after the array")


# ---------------------------------------------------------------- field derivations
_CF = re.compile(r"codeforces\.com/(?:problemset/problem|contest|gym)/(\d+)/(?:problem/)?([A-Za-z0-9]+)")
_ATC = re.compile(r"atcoder\.jp/contests/([^/?#]+)/tasks/([^/?#]+)")
_LC = re.compile(r"leetcode\.com/problems/([^/?#]+)")
_CW = re.compile(r"codewars\.com/kata/([^/?#]+)")
_CC = re.compile(r"codechef\.com/(?:[A-Za-z0-9_]+/)?problems/([^/?#]+)")
_HR = re.compile(r"hackerrank\.com/(?:contests/[^/?#]+/)?challenges/([^/?#]+)")
_AIZU = re.compile(r"[?&]id=([A-Za-z0-9_]+)")


def platform_pid(source, url):
    """The bare platform problem id (no platform prefix) or None: codeforces <contest>_<INDEX> (1899_A), atcoder the
    task id (abc162_e), leetcode the slug, codewars the kata hex, codechef the code, hackerrank the slug, aizu id=."""
    if not isinstance(url, str) or not url:
        return None
    s = str(source or "")
    if s == "codeforces":
        m = _CF.search(url)
        return f"{m.group(1)}_{m.group(2).upper()}" if m else None
    pat = {"atcoder": _ATC, "leetcode": _LC, "codewars": _CW, "codechef": _CC, "hackerrank": _HR}.get(s)
    if s == "aizu":
        pat = _AIZU
    if pat is None:
        return None
    m = pat.search(url)
    if not m:
        return None
    v = m.group(m.lastindex)
    return v.lower() if s in ("atcoder", "leetcode", "codewars", "hackerrank") else v


def title_of(source, name, url) -> str:
    if source == "leetcode":
        m = _LC.search(url) if isinstance(url, str) else None
        return m.group(1).lower() if m else (name if isinstance(name, str) else "")
    if not isinstance(name, str):
        return ""
    if source == "atcoder" and " - " in name:
        return name.rsplit(" - ", 1)[1].strip()
    return name.strip()


def contest_of(source, url) -> str:
    if not isinstance(url, str):
        return ""
    if source == "atcoder":
        m = _ATC.search(url)
        return m.group(1).lower() if m else ""
    if source == "codeforces":
        m = _CF.search(url)
        return m.group(1) if m else ""
    return ""


def _list_field(v) -> list:
    """Python-literal list strings such as "['dp']" -> list of str (ast.literal_eval never runs code), else []."""
    if isinstance(v, list):
        return [x for x in v if isinstance(x, str)]
    if not isinstance(v, str) or not v.strip():
        return []
    try:
        x = ast.literal_eval(v)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return []
    return [y for y in x if isinstance(y, str)] if isinstance(x, (list, tuple)) else []


# ---------------------------------------------------------------- tests
def _has(v, kind) -> bool:
    if isinstance(v, kind):
        return True
    if isinstance(v, list):
        return any(_has(x, kind) for x in v)
    return False


def _finite(v) -> bool:
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, list):
        return all(_finite(x) for x in v)
    return True


def _dedup(pairs: list, ttype: str, n_raw: int, fn_name) -> list:
    """stdin: keys are whitespace-token-normalised; functional: keys are the exact canonical json.dumps strings
    (whitespace inside a str argument is significant)."""
    seen, out = {}, []
    for i, o in pairs:
        ki, ko = (tok(i), tok(o)) if ttype == "stdin" else (i, o)
        if ki in seen:
            if seen[ki] != ko:
                raise ConversionError("conflicting_outputs", fn_name, n_raw)
            continue
        seen[ki] = ko
        out.append({"input": i, "output": o, "testtype": ttype})
    return out


def convert_tests(io_json, source):
    """(tests, fn_name, notes) from TACO's input_output JSON string; raises ConversionError(reason).
    stdin: list-of-str values are newline-joined (TACO harness convention), other types -> bad_type.
    functional: inputs[i] is the argument list; input = newline-joined json.dumps(arg), output = json.dumps(value);
    leetcode str args and str outputs that are complete JSON string literals are unquoted; non-leetcode outputs that are all
    one-element lists are unwrapped; dicts -> dict_value; NaN / inf -> non_finite.
    Both: deduplicated on (input key, output key), first kept, where the keys are token-normalised for stdin and the
    exact canonical encoding for functional; one input key with two output keys -> conflicting_outputs."""
    try:
        d = json.loads(io_json) if isinstance(io_json, str) else None
    except ValueError:
        d = None
    if not isinstance(d, dict) or not isinstance(d.get("inputs"), list) or not isinstance(d.get("outputs"), list):
        raise ConversionError("io_parse")
    ins, outs = d["inputs"], d["outputs"]
    fn = d.get("fn_name")
    if fn is not None and not isinstance(fn, str):
        raise ConversionError("bad_type", None, len(ins))
    fn = fn.strip() if isinstance(fn, str) and fn.strip() else None
    n_raw = len(ins)
    if len(ins) != len(outs):
        raise ConversionError("len_mismatch", fn, n_raw)
    if not ins:
        raise ConversionError("zero_tests", fn, n_raw)
    notes = {"n_raw": n_raw}
    if fn is None:
        joined = 0

        def s_of(v):
            nonlocal joined
            if isinstance(v, str):
                return v
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                joined += 1
                return "\n".join(v)
            raise ConversionError("bad_type", None, n_raw)

        pairs = [(s_of(i), s_of(o)) for i, o in zip(ins, outs)]
        if joined:
            notes["list_joined"] = joined
        tests = _dedup(pairs, "stdin", n_raw, None)
    else:
        if _has(ins, dict) or _has(outs, dict):
            raise ConversionError("dict_value", fn, n_raw)
        if not all(isinstance(a, list) for a in ins):
            raise ConversionError("bad_type", fn, n_raw)
        if not (_finite(ins) and _finite(outs)):
            raise ConversionError("non_finite", fn, n_raw)
        fixed = 0

        def unq(a):
            # leetcode only: a str that is itself a complete JSON string literal ('"00110"') is unquoted
            nonlocal fixed
            if source == "leetcode" and isinstance(a, str) and len(a) >= 2 and a[0] == '"' and a[-1] == '"':
                try:
                    u = json.loads(a)
                except ValueError:
                    u = None
                if isinstance(u, str):
                    fixed += 1
                    return u
            return a
        args_all = [[unq(a) for a in args] for args in ins]
        if fixed:
            notes["quoted_args_fixed"] = fixed
        fixed = 0
        outs = [unq(o) for o in outs]     # seen on real rows: remove-k-digits expects '"1219"' (quotes included)
        if fixed:
            notes["quoted_outputs_fixed"] = fixed
        if source != "leetcode" and all(isinstance(o, list) and len(o) == 1 for o in outs):
            outs = [o[0] for o in outs]
            notes["output_unwrapped"] = True
        pairs = [("\n".join(json.dumps(a) for a in args), json.dumps(o)) for args, o in zip(args_all, outs)]
        tests = _dedup(pairs, "functional", n_raw, fn)
    if len(tests) < n_raw:
        notes["duplicates_removed"] = n_raw - len(tests)
    return tests, fn, notes


def test_bytes(tests: list) -> int:
    return sum(len(t["input"].encode("utf-8")) + len(t["output"].encode("utf-8")) for t in tests)


def split_public(tests, question, fn_name):
    """(public, private), each in original order. A stdin test is public when its token-normalised input is
    non-empty, at most PUBLIC_MAX_CHARS long and occurs on token boundaries in the token-normalised question."""
    if fn_name or not isinstance(question, str):
        return [], list(tests)
    q = f" {tok(question)} "
    pub, priv = [], []
    for t in tests:
        k = tok(t["input"])
        (pub if t["testtype"] == "stdin" and k and len(k) <= PUBLIC_MAX_CHARS and f" {k} " in q else priv).append(t)
    return pub, priv


# ---------------------------------------------------------------- rows
def normal_row(raw: dict):
    """(row, tests_line or None, refs_line or None) for one raw TACO object. Structural faults of the id fields are
    hard errors (SystemExit); test conversion faults give conversion = reason and no tests / refs line."""
    tid, src = raw.get("id"), raw.get("source")
    if not isinstance(tid, int) or isinstance(tid, bool):
        raise SystemExit(f"normalize_taco: row with a non-integer id {tid!r}")
    if not isinstance(src, str) or not SOURCE_RE.match(src):
        raise SystemExit(f"normalize_taco: taco id {tid}: bad source {src!r}")
    rid = f"taco/{src}/{tid}"
    q, url, name = raw.get("question"), raw.get("url"), raw.get("name")
    url = url if isinstance(url, str) and url else None
    starter = raw.get("starter_code") if isinstance(raw.get("starter_code"), str) else ""
    sols = raw.get("solutions") if isinstance(raw.get("solutions"), list) else []
    sols = [s for s in sols if isinstance(s, str)]
    diff = raw.get("difficulty") if isinstance(raw.get("difficulty"), str) else "UNKNOWN_DIFFICULTY"
    date = raw.get("date")
    m = DATE_RE.match(date) if isinstance(date, str) else None
    notes: dict = {}
    if date is not None and not m:
        notes["date_unparsed"] = True
    tests, fn, reason, n_raw = [], None, "ok", 0
    try:
        if not isinstance(q, str) or not q.strip():
            raise ConversionError("no_question")
        tests, fn, cn = convert_tests(raw.get("input_output"), src)
        n_raw = cn.pop("n_raw")
        notes.update(cn)
    except ConversionError as e:
        reason, fn, n_raw = e.reason, e.fn_name, e.n_raw
    pub, priv = split_public(tests, q, fn) if reason == "ok" else ([], [])
    meta = {"question_title": title_of(src, name, url), "platform": src, "contest_id": contest_of(src, url),
            "contest_date": f"{m.group(1)}T00:00:00" if m else None, "difficulty": diff.lower(),
            "starter_code": starter, "public_tests": pub, "fn_name": fn,
            "testtype": "functional" if fn else "stdin", "errata": None, "taco_id": tid, "url": url,
            "platform_pid": platform_pid(src, url), "taco_difficulty": diff, "tags": _list_field(raw.get("tags")),
            "skill_types": _list_field(raw.get("skill_types")),
            "time_limit": raw.get("time_limit") if isinstance(raw.get("time_limit"), str) else None,
            "memory_limit": raw.get("memory_limit") if isinstance(raw.get("memory_limit"), str) else None,
            "picture_num": raw.get("picture_num") if isinstance(raw.get("picture_num"), (str, int)) else None,
            "n_tests": len(tests), "n_tests_raw": n_raw, "n_public": len(pub), "test_bytes": test_bytes(tests),
            "n_solutions": len(sols), "conversion": reason, "conv_notes": notes}
    row = {"id": rid, "dataset": DATASET, "category": "code", "split_pool": None, "prompt": q if isinstance(q, str)
           else "", "messages": None, "reference": None, "metadata": meta}
    if reason != "ok":
        return row, None, None
    tline = {"question_id": rid, "public_test_cases": json.dumps(pub), "private_test_cases": json.dumps(priv),
             "metadata": json.dumps({"func_name": fn})}
    return row, tline, {"id": rid, "solutions": sols[:REF_K]}


def _line(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=True) + "\n").encode("ascii")


# ---------------------------------------------------------------- build
def report(rows: list, src: dict, extra: dict) -> dict:
    md = [r["metadata"] for r in rows]
    sd = Counter((m["platform"], m["taco_difficulty"]) for m in md)
    sd_ok = Counter((m["platform"], m["taco_difficulty"]) for m in md if m["conversion"] == "ok")
    diffs = sorted({d for _, d in sd})

    def table(c):
        return {p: {d: c.get((p, d), 0) for d in diffs} for p in sorted({p for p, _ in sd})}

    reasons = Counter(m["conversion"] for m in md)
    by_src = {}
    for m in md:
        if m["conversion"] != "ok":
            by_src.setdefault(m["platform"], Counter())[m["conversion"]] += 1
    ok = [m for m in md if m["conversion"] == "ok"]
    dates = sorted(m["contest_date"] for m in md if m["contest_date"])
    pids = Counter(f"{m['platform']}:{m['platform_pid']}" for m in md if m["platform_pid"])
    return {"version": TESTS_VERSION, "n": len(rows), "unique_ids": len({r["id"] for r in rows}),
            "unique_taco_ids": len({m["taco_id"] for m in md}),
            "source_x_difficulty": table(sd), "source_x_difficulty_converted": table(sd_ok),
            "conversion": {k: reasons[k] for k in sorted(reasons)},
            "conversion_failed_by_source": {p: dict(sorted(c.items())) for p, c in sorted(by_src.items())},
            "rows_with_tests": len(ok), "rows_without_tests": len(md) - len(ok),
            "testtype": dict(sorted(Counter(m["testtype"] for m in ok).items())),
            "date_min": dates[0] if dates else None, "date_max": dates[-1] if dates else None,
            "with_date": len(dates), "date_unparsed": sum(1 for m in md if m["conv_notes"].get("date_unparsed")),
            "with_platform_pid": sum(1 for m in md if m["platform_pid"]),
            "duplicate_pid_groups": sum(1 for v in pids.values() if v > 1),
            "duplicate_pid_rows": sum(v for v in pids.values() if v > 1),
            "info_converted_n_tests_lt_5": sum(1 for m in ok if m["n_tests"] < INFO_MIN_TESTS),
            "info_converted_test_bytes_gt_1MiB": sum(1 for m in ok if m["test_bytes"] > INFO_MAX_TEST_BYTES),
            "info_quoted_args_fixed_rows": sum(1 for m in ok if m["conv_notes"].get("quoted_args_fixed")),
            "info_quoted_outputs_fixed_rows": sum(1 for m in ok if m["conv_notes"].get("quoted_outputs_fixed")),
            "info_output_unwrapped_rows": sum(1 for m in ok if m["conv_notes"].get("output_unwrapped")),
            "info_duplicate_tests_removed": sum(m["conv_notes"].get("duplicates_removed", 0) for m in ok),
            "info_rows_without_solutions": sum(1 for m in ok if m["n_solutions"] == 0),
            "sources": src, "outputs": extra}


def build(raw_dir, out_dir, tests_dir, verify_hash: bool = True, check: bool = False, chunk: int = CHUNK,
          sources_path=None, expect_n: int | None = None) -> dict:
    """Convert, then write the outputs (check=False) or compare their SHA-256 with the files on disk (check=True).
    Returns the report, plus report['check'] = {name: 'OK' | 'MISMATCH' | 'MISSING'} in check mode."""
    raw_dir, out_dir, tests_dir = Path(raw_dir), Path(out_dir), Path(tests_dir)
    sources = json.loads(Path(sources_path or SOURCES).read_text())
    expect_n = sources.get("n_rows", N_ROWS) if expect_n is None else expect_n
    src = check_sources(raw_dir, sources, verify_hash)
    rows, refs, spans = [], {}, []         # spans: (taco_id, spill offset, length, line sha256)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="taco_check_") if check else None
    try:
        if check:
            spill_p = Path(tmp_ctx.name) / (TESTS_FILE + ".spill")
        else:
            tests_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            spill_p = tests_dir / (TESTS_FILE + ".spill.tmp")
        seen_tid, prev, ordered = set(), None, True
        file_h = hashlib.sha256()
        with open(spill_p, "wb") as spill:
            off = 0
            for obj in iter_raw(raw_dir / RAW_FILE, chunk):
                row, tline, rline = normal_row(obj)
                tid = row["metadata"]["taco_id"]
                if tid in seen_tid:
                    raise SystemExit(f"normalize_taco: duplicate taco id {tid}")
                seen_tid.add(tid)
                ordered = ordered and (prev is None or tid > prev)
                prev = tid
                rows.append(row)
                if tline is not None:
                    b = _line(tline)
                    spill.write(b)
                    file_h.update(b)
                    spans.append((tid, off, len(b), sha_bytes(b)))
                    off += len(b)
                    refs[tid] = _line(rline)
        rows.sort(key=lambda r: r["metadata"]["taco_id"])
        ids = [r["id"] for r in rows]
        if len(rows) != expect_n or len(set(ids)) != len(ids):
            raise SystemExit(f"normalize_taco: expected {expect_n} rows with unique ids, got {len(rows)} "
                             f"({len(set(ids))} unique)")
        id_of = {r["metadata"]["taco_id"]: r["id"] for r in rows}
        spans.sort()
        index = {}
        if ordered:
            final_p = spill_p
            for line_no, (tid, o, n, h) in enumerate(spans):
                index[id_of[tid]] = {"file": TESTS_FILE, "line": line_no, "offset": o, "length": n, "sha256": h}
            tests_sha = file_h.hexdigest()
        else:                               # rewrite the spill in TACO-id order
            final_p = spill_p.with_name(spill_p.name + ".sorted")
            file_h = hashlib.sha256()
            pos = 0
            with open(spill_p, "rb") as fi, open(final_p, "wb") as fo:
                for line_no, (tid, o, n, h) in enumerate(spans):
                    fi.seek(o)
                    b = fi.read(n)
                    if sha_bytes(b) != h:
                        raise SystemExit("normalize_taco: spill file corrupted")
                    fo.write(b)
                    file_h.update(b)
                    index[id_of[tid]] = {"file": TESTS_FILE, "line": line_no, "offset": pos, "length": n,
                                         "sha256": h}
                    pos += n
            spill_p.unlink()
            tests_sha = file_h.hexdigest()
        texts = {
            NORMALISED: b"".join(_line(r) for r in rows),
            REFS: b"".join(refs[t] for t, *_ in spans),
            TESTS_INDEX: (json.dumps({"version": TESTS_VERSION,
                                      "raw_dir_note": "files are relative to rse.taco.config.tests_dir()",
                                      "tests": index}, indent=0) + "\n").encode("ascii"),
        }
        outputs = {n: {"file": n, "sha256": sha_bytes(t)} for n, t in texts.items()}
        outputs[TESTS_FILE] = {"file": TESTS_FILE, "sha256": tests_sha, "lines": len(spans)}
        rep = report(rows, {"repo": sources["repo"], "revision": sources["revision"], "files": src}, outputs)
        bad_ids = [i for i in ids if '"' in i]
        if bad_ids or rep["unique_taco_ids"] != len(rows):
            raise SystemExit("normalize_taco: id contract violated")
        texts[REPORT] = (json.dumps(rep, indent=1) + "\n").encode("ascii")
        if check:
            res = {}
            for n, t in texts.items():
                p = out_dir / n
                res[n] = "MISSING" if not p.exists() else ("OK" if sha_file(p) == sha_bytes(t) else "MISMATCH")
            p = tests_dir / TESTS_FILE
            res[TESTS_FILE] = "MISSING" if not p.exists() else ("OK" if sha_file(p) == tests_sha else "MISMATCH")
            rep = dict(rep, check=res)
            return rep
        final_p.replace(tests_dir / TESTS_FILE)
        for n in (REFS, NORMALISED, TESTS_INDEX, REPORT):
            tmp = out_dir / (n + ".tmp")
            tmp.write_bytes(texts[n])
            tmp.replace(out_dir / n)
        return rep
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        elif not check:
            for p in (tests_dir / (TESTS_FILE + ".spill.tmp"), tests_dir / (TESTS_FILE + ".spill.tmp.sorted")):
                if p.exists():
                    p.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tests-dir", default=None)
    ap.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    ap.add_argument("--sources", default=None, help=argparse.SUPPRESS)     # tests only
    ap.add_argument("--expect-n", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--chunk", type=int, default=CHUNK, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else processed_dir()
    tdir = Path(a.tests_dir) if a.tests_dir else tests_dir(out)
    rep = build(Path(a.raw_dir) if a.raw_dir else raw_dir(), out, tdir, check=a.check, chunk=a.chunk,
                sources_path=a.sources, expect_n=a.expect_n)
    if a.check:
        bad = sorted(n for n, v in rep["check"].items() if v != "OK")
        print(json.dumps({"check": "OK" if not bad else "MISMATCH", "differs": bad, "files": rep["check"]}))
        return 1 if bad else 0
    print(json.dumps({k: rep[k] for k in ("n", "unique_ids", "rows_with_tests", "conversion", "testtype",
                                          "date_min", "date_max", "duplicate_pid_groups",
                                          "info_converted_n_tests_lt_5", "info_converted_test_bytes_gt_1MiB")},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
