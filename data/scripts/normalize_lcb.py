"""Normalise LiveCodeBench release_v6 (all 1,055 problems of test.jsonl, test2..test6.jsonl) for the iter-2 v3 run.

    python3 -I data/scripts/normalize_lcb.py [--raw-dir DIR] [--out-dir DIR] [--check]

Writes (never touches data/processed/livecodebench.jsonl, the 131-problem file of normalize.py that Paper B uses):
  <out>/lcb_v6.jsonl              one row per problem, unified schema (data/scripts/normalize.py): id lcb/<question_id>,
                                  dataset lcb_v6, category code, prompt = question_content, reference null, metadata =
                                  question_title, platform, contest_id, contest_date, difficulty, starter_code,
                                  public_tests (parsed), fn_name, testtype, release_file, private_tests_chars
  <out>/lcb_v6_tests_index.json   id -> {file, line, offset, length, sha256} of the raw line that holds the problem's
                                  tests: the ONLY way the grader reaches the hidden tests (no test text in it)
  <out>/lcb_v6_report.json        counts per release file, date range, platform x difficulty table, source hashes

Untrusted input: the raw lines are parsed with json only. private_test_cases (base64(zlib(pickle))) is never decoded
here; only its length is recorded. Every source file's SHA-256 is checked against data/scripts/lcb_v6_sources.json
first. --check: recompute everything in memory and compare with the files on disk (exit 1 on any difference).
"""
from __future__ import annotations

import argparse
import os
import base64
import hashlib
import pickletools
import re
import zlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
SOURCES = HERE / "lcb_v6_sources.json"
RELEASE_FILES = ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl")
V5_FILES = RELEASE_FILES[:5]
# eval/third_party/LiveCodeBench/ERRATA.md (pinned commit 28fef95e): problems the official tests grade wrongly. Flagged
# in metadata["errata"], not excluded (the split and the health report count them).
ERRATA = {"multiple_solutions": ["abc311_c", "abc326_d", "abc327_b", "abc333_e", "abc343_e", "abc362_c",
                                 "find-words-containing-character", "find-the-peaks",
                                 "generate-binary-strings-without-adjacent-zeros", "arc185_c", "abc343_a"],
          "interactive": ["abc337_e", "abc355_e"],
          "erroneous_tests": ["abc350_c", "apply-operations-to-make-string-empty", "most-frequent-ids", "arc189_a"]}
SAFE_OPS = {"PROTO", "FRAME", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "UNICODE", "MEMOIZE", "PUT", "BINPUT",
            "LONG_BINPUT", "STOP"}
OUT_NAME, INDEX_NAME, REPORT_NAME = "lcb_v6.jsonl", "lcb_v6_tests_index.json", "lcb_v6_report.json"


def default_raw() -> Path:
    """$RSE_LCB_RAW_DIR (as rse.lcb.config.raw_dir and fetch_lcb.sh), else data/raw/livecodebench, else (worktree
    without data/raw) next to wherever data/processed points."""
    if os.environ.get("RSE_LCB_RAW_DIR"):
        return Path(os.environ["RSE_LCB_RAW_DIR"])
    p = DATA / "raw" / "livecodebench"
    if p.exists():
        return p
    return (DATA / "processed").resolve().parent / "raw" / "livecodebench"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_sources(raw: Path, sources: dict, verify_hash: bool = True) -> dict:
    out, bad = {}, []
    for f in RELEASE_FILES:
        p = raw / f
        want = sources["files"][f]
        if not p.exists():
            bad.append(f"{f}: missing (bash data/scripts/fetch_lcb.sh)")
            continue
        got = {"bytes": p.stat().st_size, "sha256": sha_file(p) if verify_hash else want["sha256"]}
        if got != {"bytes": want["bytes"], "sha256": want["sha256"]}:
            bad.append(f"{f}: {got} != {want}")
        out[f] = got
    if bad:
        raise SystemExit("normalize_lcb: source files do not match lcb_v6_sources.json:\n  - " + "\n  - ".join(bad))
    return out


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(title).lower()).strip("-")


def errata_of(qid: str, title: str):
    for cat, keys in ERRATA.items():
        if qid in keys or slug(title) in keys:
            return cat
    return None


def private_format(s: str) -> str:
    """'json' | 'pickled-str' (base64(zlib(pickle)) whose opcodes are only a protocol header, one unicode string and
    memo puts: no global, no call) | 'unsafe-pickle'. The pickle is never loaded here, only its opcodes listed."""
    try:
        json.loads(s)
        return "json"
    except ValueError:
        pass
    ops = {op.name for op, _, _ in pickletools.genops(zlib.decompress(base64.b64decode(s.encode("utf-8"))))}
    return "pickled-str" if ops <= SAFE_OPS else "unsafe-pickle"


def parse(raw: Path) -> tuple[list, dict]:
    rows, index = [], {}
    for f in RELEASE_FILES:
        off = 0
        with open(raw / f, "rb") as fh:
            for lineno, line in enumerate(fh):
                n = len(line)
                if not line.strip():
                    off += n
                    continue
                r = json.loads(line)
                qid = str(r["question_id"])
                i = f"lcb/{qid}"
                if i in index:
                    raise SystemExit(f"normalize_lcb: duplicate id {i} ({index[i]['file']} and {f})")
                pub = json.loads(r["public_test_cases"])
                meta = json.loads(r["metadata"]) if r.get("metadata") else {}
                types = sorted({t.get("testtype") for t in pub}) or ["functional" if meta.get("func_name") else "stdin"]
                index[i] = {"file": f, "line": lineno, "offset": off, "length": n,
                            "sha256": hashlib.sha256(line).hexdigest()}
                rows.append({"id": i, "dataset": "lcb_v6", "category": "code", "split_pool": None,
                             "prompt": r["question_content"], "messages": None, "reference": None,
                             "metadata": {"question_title": r["question_title"], "platform": r["platform"],
                                          "contest_id": str(r["contest_id"]), "contest_date": r["contest_date"],
                                          "difficulty": r["difficulty"], "starter_code": r["starter_code"] or "",
                                          "public_tests": pub, "fn_name": meta.get("func_name"),
                                          "testtype": types[0] if len(types) == 1 else types,
                                          "release_file": f, "private_tests_chars": len(r["private_test_cases"]),
                                          "private_tests_format": private_format(r["private_test_cases"]),
                                          "errata": errata_of(qid, r["question_title"])}})
                off += n
    return rows, index


def report(rows: list, src: dict) -> dict:
    per_file = Counter(r["metadata"]["release_file"] for r in rows)
    dates = sorted(r["metadata"]["contest_date"] for r in rows)
    pd = Counter((r["metadata"]["platform"], r["metadata"]["difficulty"]) for r in rows)
    plats = sorted({p for p, _ in pd})
    table = {p: {d: pd.get((p, d), 0) for d in ("easy", "medium", "hard")} for p in plats}
    contests = {}
    for r in rows:
        contests.setdefault(r["metadata"]["contest_id"], set()).add(r["metadata"]["contest_date"][:10])
    multi = sorted(c for c, ds in contests.items() if len(ds) > 1)
    tt = Counter(str(r["metadata"]["testtype"]) for r in rows)
    v5 = sum(per_file[f] for f in V5_FILES)
    fmt = Counter(r["metadata"]["private_tests_format"] for r in rows)
    err = {r["id"]: r["metadata"]["errata"] for r in rows if r["metadata"]["errata"]}
    return {"private_tests_format": dict(fmt), "errata": err, "n": len(rows), "unique_ids": len({r["id"] for r in rows}), "per_release_file": dict(per_file),
            "v5_problems": v5, "v6_delta_problems": per_file["test6.jsonl"],
            "date_min": dates[0], "date_max": dates[-1], "platform_x_difficulty": table,
            "testtype": dict(tt), "n_contests": len(contests), "contests_with_several_dates": multi,
            "with_starter_code": sum(1 for r in rows if r["metadata"]["starter_code"]),
            "sources": src}


def build(raw: Path, verify_hash: bool = True) -> tuple[list, dict, dict]:
    sources = json.loads(SOURCES.read_text())
    src = check_sources(raw, sources, verify_hash)
    rows, index = parse(raw)
    rep = report(rows, {"revision": sources["revision"], "files": src})
    if rep["private_tests_format"].get("unsafe-pickle"):
        raise SystemExit("normalize_lcb: some private tests are pickles with globals / calls: refusing")
    if rep["n"] != 1055 or rep["unique_ids"] != 1055 or rep["v5_problems"] != 880 or rep["v6_delta_problems"] != 175:
        raise SystemExit(f"normalize_lcb: expected 1,055 unique problems (880 + 175), got {rep['n']} "
                         f"({rep['unique_ids']} unique; v5 {rep['v5_problems']}, v6 delta {rep['v6_delta_problems']})")
    return rows, index, rep


def texts(rows, index, rep) -> dict:
    return {OUT_NAME: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            INDEX_NAME: json.dumps({"version": "lcb_v6-1", "raw_dir_note": "files are relative to the raw "
                                    "livecodebench dir (rse.lcb.config.raw_dir())", "tests": index}, indent=0) + "\n",
            REPORT_NAME: json.dumps(rep, indent=1) + "\n"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out-dir", default=os.environ.get("RSE_LCB_PROCESSED_DIR") or str(DATA / "processed"))
    ap.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    a = ap.parse_args(argv)
    raw = Path(a.raw_dir) if a.raw_dir else default_raw()
    rows, index, rep = build(raw)
    out = Path(a.out_dir)
    tx = texts(rows, index, rep)
    if a.check:
        bad = [n for n, t in tx.items() if not (out / n).exists() or (out / n).read_text() != t]
        print(json.dumps({"check": "OK" if not bad else "MISMATCH", "differs": bad}))
        return 1 if bad else 0
    out.mkdir(parents=True, exist_ok=True)
    for n, t in tx.items():
        tmp = out / (n + ".tmp")
        tmp.write_text(t)
        tmp.replace(out / n)
    print(json.dumps({k: rep[k] for k in ("n", "unique_ids", "per_release_file", "date_min", "date_max",
                                          "platform_x_difficulty", "testtype", "n_contests",
                                          "contests_with_several_dates", "private_tests_format", "errata")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
