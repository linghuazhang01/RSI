"""TACO-Verified construction set T_S: leakage control, selection, manifest rse/data/sets_taco.json.

Input: data/processed/taco/taco_verified.jsonl (data/scripts/normalize_taco.py; one normalised row per TACO row, the
rse.lcb schema plus TACO fields), its tests index, the reference file, and the reference check record
rse/data/taco_refcheck.json (run_refcheck: the first REF_K reference solutions of a problem graded by the real
LiveCodeBench grader, rse.lcb.grade).

Selection (deterministic, fixed before any model output exists; labels of T_S are never used for a conclusion):
  1. eligible(): the first failing check wins, in this order: conversion ok; TACO difficulty in DIFFICULTIES;
     n_tests >= MIN_TESTS; n_tests <= MAX_TESTS; test_bytes <= MAX_TEST_BYTES; statement >= MIN_STATEMENT_CHARS;
     a functional problem (testtype functional or an fn_name) has a non-empty starter_code (else the rendered prompt
     asks for a stdin / stdout program while the grader calls fn_name: 'missing_starter_code'); no policy flag (image, interactive, multi_answer, float_tolerance, short_statement); no leak.
  2. leak_reason(): against EVERY row of data/processed/lcb_v6.jsonl (L_S, L_E and the sealed L_T alike, with no role
     label; the file must be the one rse/data/sets_lcb.json was made from): platform problem id, normalised title,
     normalised statement-body hash, hash of the first HEAD_TOKENS body tokens, SHINGLE_N-token shingle
     containment >= SHINGLE_THRESHOLD in either direction, TACO date >= DATE_CUTOFF or a date that exists but cannot
     be parsed, contest-number proxy for a missing date. LiveCodeBench rows exist here only as hashes in memory; nothing about them is printed or stored. rse/data/sealed/* is never opened.
  3. Duplicates inside TACO: rows sharing a platform problem id or a statement hash form one group (all rows, not
     only eligible ones). A group with any leaking member is excluded as a whole (leak key 'group'); otherwise the
     eligible member with the smallest taco_id stays and the other eligible members get 'taco_duplicate'.
  4. Strata (difficulty, platform); within a stratum ids are ranked by sha256("<SEED>:taco:<id>").
  5. Cascade: pass 1, for each difficulty in DIFFICULTIES fill QUOTA from PLATFORM_ORDER, then OTHER_ORDER, then
     any other platform (sorted); within a stratum walk the ranked list and take ids whose refcheck ok is true, skip
     checked failures; an unchecked id stops the walk (need_refcheck). Pass 2, the total pass-1 shortfall is filled
     from SHORTFALL_ORDER (MEDIUM_HARD, MEDIUM, HARD), continuing each difficulty's walk. Both are recorded.
Manifest: version, rule, constants, sources (raw, normalised, tests index, tests file, refs, refcheck, LiveCodeBench
normalised hash), the sorted ids with their hashes, per-id statement and tests-line hashes, counts, the funnel (every
exclusion count by reason), hashed ids of leak-excluded TACO rows only, the shortfall. verify() re-derives it.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from rse import config as C
from rse.taco import config as T

VERSION = "taco-v1"
REFCHECK_VERSION = "taco-refcheck-1"
ID_RE = re.compile(r'"id"\s*:\s*"([^"]+)"')
RULE = {
    "eligible": "first failing check wins: conversion ok; TACO difficulty in DIFFICULTIES; n_tests >= MIN_TESTS; "
                "n_tests <= MAX_TESTS; test_bytes <= MAX_TEST_BYTES; len(statement) >= MIN_STATEMENT_CHARS; a "
                "functional problem (testtype functional or fn_name) has a non-empty starter_code "
                "(missing_starter_code); no policy flag (image, interactive, multi_answer, float_tolerance, "
                "short_statement body); no leak",
    "leak": "against every LiveCodeBench release_v6 row (all roles, hashed keys only): platform problem id, "
            "normalised title (atcoder, codeforces, leetcode), statement-body hash, head hash (first HEAD_TOKENS body tokens), SHINGLE_N-token shingle "
            "containment >= SHINGLE_THRESHOLD either way, date >= DATE_CUTOFF or an unparseable date, "
            "contest-number proxy",
    "duplicates": "groups of TACO rows sharing a pid or statement hash: a group with any leaking member is excluded; "
                  "else the eligible member with the smallest taco_id stays, others are taco_duplicate",
    "rank": "within (difficulty, platform): sha256('<SEED>:taco:<id>') ascending",
    "cascade": "pass 1: per difficulty QUOTA from PLATFORM_ORDER then OTHER_ORDER then other platforms (sorted), "
               "taking ids whose reference check is ok (all REF_K references pass the LiveCodeBench grader); pass 2: "
               "the pass-1 shortfall from SHORTFALL_ORDER",
    "refcheck": "the first REF_K reference solutions in dataset order, graded once by rse.lcb.grade (docker), "
                "recorded in rse/data/taco_refcheck.json; an id whose grading faulted REFCHECK_MAX_FAULTS times is "
                "recorded as failed (grading_fault); verify never re-executes code",
}


# ---------------------------------------------------------------- hashing helpers (rse.lcb.sets formulas)
def sha(ids) -> str:
    """SHA-256 of a sorted id list (rse.lcb.sets.sha formula)."""
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def id_hash(i: str) -> str:
    return hashlib.sha256(str(i).encode()).hexdigest()


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _write(p: Path, text: str) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


# ---------------------------------------------------------------- text normalisation
_LATEX_CMD = re.compile(r"\\[A-Za-z]+")
_TOKEN = re.compile(r"[^\W_]+")
_HEADER = re.compile(
    r"^[\s\-=*#_]*(?:sample\s+inputs?|sample\s+outputs?|samples?|examples?|example\s*\d+|sample\s+test\s*\(?s?\)?|"
    r"inputs?|input\s+format|input\s+specification|input\s*/\s*output|constraints?)\s*\d*\s*:?[\s\-=*#_]*$",
    re.IGNORECASE | re.MULTILINE)
_NOISE_LINE = re.compile(r"^[\s\-=*#_]*(?:problem\s+statement|statement|score\s*:?\s*\d+\s*points?)[\s\-=*#_]*$",
                         re.IGNORECASE | re.MULTILINE)


def norm_tokens(text) -> list:
    """NFKC, lowercase, LaTeX commands removed, then alphanumeric tokens."""
    t = unicodedata.normalize("NFKC", str(text or "")).lower()
    return _TOKEN.findall(_LATEX_CMD.sub(" ", t))


def statement_body(text) -> str:
    """The statement before the first input / constraints / sample / example section header line. Handles the
    LiveCodeBench forms ('Input' / 'Constraints' / 'Sample Input 1' lines, leetcode 'Example 1:') and the TACO forms
    ('-----Input-----', '-----Sample Input-----', 'Examples', 'Example 1:'); 'Problem Statement' and AtCoder 'Score'
    header lines are dropped. No header: the whole text."""
    t = unicodedata.normalize("NFKC", str(text or "")).replace("\r\n", "\n").replace("\r", "\n")
    m = _HEADER.search(t)
    if m:
        t = t[:m.start()]
    return _NOISE_LINE.sub("", t).strip()


def slug(title) -> str:
    """data/scripts/normalize_lcb.py slug(): lowercase, every non-alphanumeric run becomes '-'."""
    return re.sub(r"[^a-z0-9]+", "-", str(title).lower()).strip("-")


def title_norm(title, platform) -> str:
    """Normalised title ('' = no title key). AtCoder 'Contest name - Title' keeps the part after the last ' - ' when
    the part before names a contest; Codeforces drops a leading 'A. ' / 'B1. ' index prefix."""
    s = unicodedata.normalize("NFKC", str(title or "")).strip()
    p = str(platform or "").lower()
    if p == "atcoder" and " - " in s:
        head, tail = s.rsplit(" - ", 1)
        if re.search(r"(?i)contest|atcoder|\b(?:abc|arc|agc)\b", head):
            s = tail
    if p == "codeforces":
        s = re.sub(r"^[A-Z][0-9]?\.\s+", "", s)
    t = slug(s)
    return t if len(t) >= T.MIN_TITLE_CHARS else ""


def _cf(contest, index) -> str:
    return f"{int(contest)}_{str(index).upper()}"


def lcb_pid(row: dict) -> str | None:
    """'platform:pid' of a LiveCodeBench normalised row: atcoder task id, codeforces '<contest>_<INDEX>', leetcode
    title slug."""
    m = row.get("metadata") or {}
    p = str(m.get("platform") or "").lower()
    qid = str(row.get("id") or "")
    qid = qid.split("/", 1)[1] if qid.startswith("lcb/") else qid
    x = None
    if p == "atcoder":
        x = qid.lower() or None
    elif p == "codeforces":
        mm = re.match(r"^(\d+)_([A-Za-z]\d*)$", qid)
        x = _cf(mm.group(1), mm.group(2)) if mm else (qid or None)
    elif p == "leetcode":
        x = slug(m.get("question_title") or "") or None
    elif qid:
        x = qid.lower()
    return f"{p}:{x}" if p and x else None


_PID_RX = {
    "atcoder": re.compile(r"atcoder\.jp/contests/[^/\s]+/tasks/([^/?#\s]+)", re.I),
    "codeforces": re.compile(r"codeforces\.com/(?:problemset/problem/(\d+)/([A-Za-z]\d*)|"
                             r"(?:contest|gym)/(\d+)/problem/([A-Za-z]\d*))", re.I),
    "leetcode": re.compile(r"leetcode\.com/problems/([^/?#\s]+)", re.I),
    "codechef": re.compile(r"codechef\.com/(?:[A-Za-z0-9_]+/)?problems/([A-Za-z0-9_\-]+)", re.I),
    "codewars": re.compile(r"codewars\.com/kata/([0-9a-fA-F]+)", re.I),
    "hackerrank": re.compile(r"hackerrank\.com/(?:contests/[^/\s]+/)?challenges/([^/?#\s]+)", re.I),
}


def taco_pid(row: dict) -> str | None:
    """'platform:pid' of a normalised TACO row, from its url (else metadata.platform_pid)."""
    m = row.get("metadata") or {}
    p = str(m.get("platform") or "").lower()
    url = str(m.get("url") or "")
    x = None
    rx = _PID_RX.get(p)
    mm = rx.search(url) if rx and url else None
    if mm:
        if p == "codeforces":
            g = mm.groups()
            x = _cf(g[0], g[1]) if g[0] else _cf(g[2], g[3])
        elif p == "codechef":
            x = mm.group(1).upper()
        else:
            x = mm.group(1).lower()
    if not x and m.get("platform_pid"):
        v = str(m["platform_pid"])
        if p == "codeforces":
            mc = re.match(r"^(\d+)[_/]([A-Za-z]\d*)$", v)
            x = _cf(mc.group(1), mc.group(2)) if mc else v
        else:
            x = v.upper() if p == "codechef" else v.lower()
    return f"{p}:{x}" if p and x else None


def taco_title(row: dict) -> str:
    """TACO title key source: atcoder name (after the contest prefix), codeforces name (without the 'A. ' index
    prefix), leetcode url slug; others have none."""
    m = row.get("metadata") or {}
    p = str(m.get("platform") or "").lower()
    if p == "leetcode":
        mm = _PID_RX["leetcode"].search(str(m.get("url") or ""))
        return title_norm(mm.group(1) if mm else (m.get("question_title") or ""), p)
    if p in ("atcoder", "codeforces"):
        return title_norm(m.get("question_title") or "", p)
    return ""


def keys(text, title, pid) -> dict:
    """{pid, title, stmt, head, shingles}: sha256 hex strings (or None) and a set of 64-bit ints. title must already
    be normalised (title_norm)."""
    toks = norm_tokens(statement_body(text))
    n = T.SHINGLE_N
    return {"pid": _h("p:" + pid) if pid else None,
            "title": _h("t:" + title) if title else None,
            "stmt": _h(" ".join(toks)) if len(toks) >= T.MIN_STMT_TOKENS else None,
            "head": _h(" ".join(toks[:T.HEAD_TOKENS])) if len(toks) >= T.HEAD_TOKENS else None,
            "shingles": {int(_h(" ".join(toks[i:i + n]))[:16], 16) for i in range(len(toks) - n + 1)},
            "n_tokens": len(toks)}


def taco_keys(row: dict) -> dict:
    return keys(row.get("prompt") or "", taco_title(row), taco_pid(row))


# ---------------------------------------------------------------- LiveCodeBench keys (hashes only)
def lcb_keys(path=None, manifest_path=None) -> dict:
    """Hashed keys of EVERY row of lcb_v6.jsonl (roles are not looked at; sealed rows are mixed with the others and
    only their hashes are kept). Refuses unless the file is the one rse/data/sets_lcb.json records. Never opens
    rse/data/sealed/* or any role list."""
    p = Path(path) if path is not None else T.lcb_normalised_path()
    mp = Path(manifest_path) if manifest_path is not None else T.lcb_manifest_path()
    if not p.exists():
        raise SystemExit(f"rse.taco.sets: {p} missing (python3 -I data/scripts/normalize_lcb.py)")
    want = json.loads(Path(mp).read_text())["source"]["normalised"]["sha256"]
    got = _sha_file(p)
    if got != want:
        raise SystemExit(f"rse.taco.sets: {p.name} is not the LiveCodeBench file {Path(mp).name} was made from")
    out = {"pid": set(), "title": set(), "stmt": set(), "head": set(), "shingle_index": {}, "shingle_sizes": [],
           "n": 0, "normalised_sha256": got}
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("metadata") or {}
            k = keys(r.get("prompt") or "", title_norm(m.get("question_title") or "", m.get("platform")), lcb_pid(r))
            for name in ("pid", "title", "stmt", "head"):
                if k[name]:
                    out[name].add(k[name])
            j = out["n"]                                   # anonymous row number (no id is kept)
            for s in k["shingles"]:
                out["shingle_index"].setdefault(s, set()).add(j)
            out["shingle_sizes"].append(len(k["shingles"]))
            out["n"] += 1
            del r, m, k
    return out


def _contest_proxy(row: dict, pid: str | None) -> bool:
    m = row.get("metadata") or {}
    p = str(m.get("platform") or "").lower()
    cands = [str(m.get("contest_id") or "")]
    if pid:
        cands.append(pid.split(":", 1)[1])
    mu = re.search(r"/contests/([^/\s]+)/", str(m.get("url") or ""))
    if mu:
        cands.append(mu.group(1))
    for c in cands:
        if p == "codeforces":
            mm = re.match(r"^(\d+)", c)
            if mm and int(mm.group(1)) >= T.CONTEST_PROXY["codeforces"]:
                return True
        elif p == "atcoder":
            mm = re.match(r"^(abc|arc|agc)(\d+)", c.lower())
            if mm and int(mm.group(2)) >= T.CONTEST_PROXY[mm.group(1)]:
                return True
    return False


def _leak(row: dict, k: dict, lk: dict) -> str | None:
    for name in ("pid", "title", "stmt", "head"):
        if k[name] and k[name] in lk[name]:
            return name
    sh = k["shingles"]
    if sh:
        cnt = Counter()
        idx = lk["shingle_index"]
        for s in sh:
            for j in idx.get(s, ()):
                cnt[j] += 1
        thr = T.SHINGLE_THRESHOLD
        for j, c in cnt.items():
            if c >= thr * len(sh) or (lk["shingle_sizes"][j] and c >= thr * lk["shingle_sizes"][j]):
                return "shingle"
    md = row.get("metadata") or {}
    d = md.get("contest_date")
    if d and str(d)[:10] >= T.DATE_CUTOFF:
        return "date"
    if (md.get("conv_notes") or {}).get("date_unparsed"):     # a date exists but is not YYYY-MM-DD: conservative
        return "date"
    if _contest_proxy(row, taco_pid(row)):
        return "contest_proxy"
    return None


def leak_reason(row: dict, lk: dict) -> str | None:
    """None, or the first matching key of: pid, title, stmt, head, shingle, date, contest_proxy."""
    return _leak(row, taco_keys(row), lk)


# ---------------------------------------------------------------- policy
FLAG_ORDER = ("image", "interactive", "multi_answer", "float_tolerance", "short_statement")
_FLAG_RX = {
    "image": re.compile(r"\[image\]", re.I),
    "interactive": re.compile(r"\binteractive\b|\bflush\b|^[\s\-=*#_]*interaction[\s\-=*#_]*$", re.I | re.M),
    "multi_answer": re.compile(r"print\s+any|output\s+any|any\s+of\s+them|if\s+there\s+are\s+(?:several|multiple)",
                               re.I),
    "float_tolerance": re.compile(r"absolute\s+or\s+relative\s+error|within\s+10\s*\^", re.I),
}


def _int(x, default=0) -> int:
    try:
        return int(str(x).strip())
    except (TypeError, ValueError):
        return default


def policy_flags(row: dict, k: dict | None = None) -> dict:
    """{image, interactive, multi_answer, float_tolerance, short_statement} (booleans). short_statement: the statement
    body before the sample / input sections has fewer than MIN_STMT_TOKENS tokens (no statement hash possible)."""
    text = str(row.get("prompt") or "")
    m = row.get("metadata") or {}
    k = k or taco_keys(row)
    out = {name: bool(rx.search(text)) for name, rx in _FLAG_RX.items()}
    out["image"] = out["image"] or _int(m.get("picture_num")) > 0
    out["short_statement"] = k["n_tokens"] < T.MIN_STMT_TOKENS
    return {name: out[name] for name in FLAG_ORDER}


def taco_difficulty(row: dict) -> str:
    m = row.get("metadata") or {}
    return str(m.get("taco_difficulty") or m.get("difficulty") or "").upper()


def _eligible(row: dict, k: dict, leak: str | None) -> tuple:
    m = row.get("metadata") or {}
    conv = m.get("conversion")
    if conv != "ok":
        return False, f"conversion:{conv}"
    if taco_difficulty(row) not in T.DIFFICULTIES:
        return False, "not_target"
    n = _int(m.get("n_tests"), -1)
    if n < T.MIN_TESTS:
        return False, "min_tests"
    if n > T.MAX_TESTS:
        return False, "max_tests"
    if _int(m.get("test_bytes"), T.MAX_TEST_BYTES + 1) > T.MAX_TEST_BYTES:
        return False, "bytes_cap"
    if len(str(row.get("prompt") or "").strip()) < T.MIN_STATEMENT_CHARS:
        return False, "statement"
    if (m.get("testtype") == "functional" or m.get("fn_name")) and not str(m.get("starter_code") or "").strip():
        return False, "missing_starter_code"
    fl = policy_flags(row, k)
    for name in FLAG_ORDER:
        if fl[name]:
            return False, f"flags:{name}"
    if leak:
        return False, f"leak:{leak}"
    return True, None


def eligible(row: dict, lk: dict) -> tuple:
    """(bool, reason): reason is None or 'conversion:<r>', 'not_target', 'min_tests', 'max_tests', 'bytes_cap',
    'statement', 'missing_starter_code', 'flags:<name>', 'leak:<key>' (the first failing check, module doc)."""
    k = taco_keys(row)
    return _eligible(row, k, _leak(row, k, lk))


def _taco_id(row: dict) -> int:
    m = row.get("metadata") or {}
    if m.get("taco_id") is not None:
        return int(m["taco_id"])
    return int(str(row["id"]).rsplit("/", 1)[1])


def iter_normalised(path=None):
    p = Path(path) if path is not None else T.processed_dir() / T.NORMALISED
    if not p.exists():
        raise SystemExit(f"rse.taco.sets: {p} missing (python3 -I data/scripts/normalize_taco.py)")
    with open(p) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _platforms(d: str, cands: dict) -> list:
    known = list(T.PLATFORM_ORDER) + list(T.OTHER_ORDER)
    rest = sorted({p for (dd, p) in cands if dd == d and p not in known})
    return known + rest


def rank_key(i: str) -> str:
    return _h(f"{T.SEED}:taco:{i}")


def classify(rows, lk: dict) -> dict:
    """Every row's fate (module doc steps 1-4): {cands, status, meta (eligible ids), leak_any, funnel}."""
    info = {}
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    owner = {}
    for row in rows:
        i = str(row["id"])
        if i in info:
            raise SystemExit(f"rse.taco.sets: duplicate id {i} in the normalised file")
        m = row.get("metadata") or {}
        k = taco_keys(row)
        leak = _leak(row, k, lk)
        ok, reason = _eligible(row, k, leak)
        info[i] = {"tid": _taco_id(row), "leak": leak, "reason": reason, "difficulty": taco_difficulty(row),
                   "platform": str(m.get("platform") or "").lower(), "stmt": k["stmt"],
                   "testtype": m.get("testtype")}
        parent[i] = i
        for name in ("pid", "stmt"):
            v = k[name]
            if v:
                key = (name, v)
                if key in owner:
                    a, b = find(owner[key]), find(i)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
                else:
                    owner[key] = i
    groups = {}
    for i in info:
        groups.setdefault(find(i), []).append(i)
    status = {i: v["reason"] for i, v in info.items()}
    leak_any = {i: v["leak"] for i, v in info.items() if v["leak"]}
    for members in groups.values():
        if len(members) < 2:
            continue
        if any(info[i]["leak"] for i in members):
            for i in members:
                if i not in leak_any:
                    leak_any[i] = "group"
                if status[i] is None:
                    status[i] = "leak:group"
            continue
        el = sorted((i for i in members if status[i] is None), key=lambda i: info[i]["tid"])
        for i in el[1:]:
            status[i] = "taco_duplicate"
    cands = {}
    meta = {}
    for i in sorted(info):
        if status[i] is None:
            v = info[i]
            cands.setdefault((v["difficulty"], v["platform"]), []).append(i)
            meta[i] = {"difficulty": v["difficulty"], "platform": v["platform"], "stmt": v["stmt"],
                       "testtype": v["testtype"]}
    for key in cands:
        cands[key].sort(key=rank_key)
    f = {"rows": len(info), "conversion_failed": {}, "not_target": 0, "min_tests": 0, "max_tests": 0, "bytes_cap": 0,
         "statement": 0, "missing_starter_code": 0, "flags": {n: 0 for n in FLAG_ORDER},
         "leak": {n: 0 for n in ("pid", "title", "stmt", "head", "shingle", "date", "contest_proxy", "group")},
         "taco_duplicate": 0, "eligible": len(meta),
         "leak_any_row": {n: 0 for n in ("pid", "title", "stmt", "head", "shingle", "date", "contest_proxy",
                                         "group")}}
    for s in status.values():
        if s is None:
            continue
        if s.startswith("conversion:"):
            r = s.split(":", 1)[1]
            f["conversion_failed"][r] = f["conversion_failed"].get(r, 0) + 1
        elif s.startswith("flags:"):
            f["flags"][s.split(":", 1)[1]] += 1
        elif s.startswith("leak:"):
            f["leak"][s.split(":", 1)[1]] += 1
        else:
            f[s] += 1
    for v in leak_any.values():
        f["leak_any_row"][v] += 1
    f["conversion_failed"] = dict(sorted(f["conversion_failed"].items()))
    f["eligible_by_stratum"] = {f"{d}/{p}": len(v) for (d, p), v in sorted(cands.items())}
    assert sum(1 for s in status.values() if s is None) == len(meta)
    return {"cands": cands, "status": status, "meta": meta, "leak_any": leak_any, "funnel": f}


def candidates(rows, lk: dict) -> dict:
    """{(difficulty, platform): eligible ids ranked by sha256('<SEED>:taco:<id>')}."""
    return classify(rows, lk)["cands"]


# ---------------------------------------------------------------- cascade
def _results(refcheck) -> dict:
    if refcheck is None:
        return {}
    return refcheck.get("results", refcheck) if isinstance(refcheck, dict) else {}


def select_from(cands: dict, refcheck=None) -> dict:
    """The cascade (module doc step 5) -> {ids, by_stratum, shortfall, need_refcheck, complete}."""
    res = _results(refcheck)
    pos, taken, blocked = {}, {}, {}

    def fill(d, need):
        got = 0
        if need <= 0:
            return 0
        for p in _platforms(d, cands):
            lst = cands.get((d, p), [])
            i = pos.get((d, p), 0)
            while got < need and i < len(lst):
                x = lst[i]
                r = res.get(x)
                if r is None:
                    blocked[d] = x
                    pos[(d, p)] = i
                    return got
                if r.get("ok"):
                    taken.setdefault((d, p), []).append(x)
                    got += 1
                i += 1
            pos[(d, p)] = i
            if got >= need:
                break
        return got
    pass1 = {}
    for d in T.DIFFICULTIES:
        pass1[d] = T.QUOTA - fill(d, T.QUOTA)
    moved = {}
    complete = not blocked
    short = T.TACO_S_SIZE - sum(len(v) for v in taken.values())
    if complete and short > 0:
        for d in T.SHORTFALL_ORDER:
            g = fill(d, short)
            moved[d] = g
            short -= g
            if blocked:
                complete = False
                break
            if short <= 0:
                break
    ids = sorted(x for v in taken.values() for x in v)
    return {"ids": ids, "by_stratum": {f"{d}/{p}": len(v) for (d, p), v in sorted(taken.items())},
            "shortfall": {"pass1": pass1, "moved_in_pass2": moved,
                          "final": (T.TACO_S_SIZE - len(ids)) if complete else None},
            "need_refcheck": [blocked[d] for d in sorted(blocked)], "complete": complete}


def select(rows, lk: dict, refcheck=None) -> dict:
    return select_from(candidates(rows, lk), refcheck)


def plan_refcheck(cands: dict, refcheck=None) -> list:
    """Ids still to check, in cascade order: per stratum about ceil(REFCHECK_OVERSAMPLE x remaining need) unchecked
    ids (an unchecked id counts as 1 / REFCHECK_OVERSAMPLE of a pass). Deterministic; the next round extends it when
    the passes run short."""
    res = _results(refcheck)
    plan, seen, pos = [], set(), {}
    w = 1.0 / T.REFCHECK_OVERSAMPLE

    def sim(d, need):
        for p in _platforms(d, cands):
            lst = cands.get((d, p), [])
            i = pos.get((d, p), 0)
            while need > 1e-9 and i < len(lst):
                x = lst[i]
                r = res.get(x)
                if r is None:
                    if x not in seen:
                        seen.add(x)
                        plan.append(x)
                    need -= w
                elif r.get("ok"):
                    need -= 1
                i += 1
            pos[(d, p)] = i
            if need <= 1e-9:
                return 0.0
        return max(0.0, need)
    rem = sum(sim(d, float(T.QUOTA)) for d in T.DIFFICULTIES)
    short = rem + max(0, T.TACO_S_SIZE - T.QUOTA * len(T.DIFFICULTIES))
    for d in T.SHORTFALL_ORDER:
        if short <= 1e-9:
            break
        short = sim(d, short)
    return plan


# ---------------------------------------------------------------- reference check
def refcheck_path() -> Path:
    return Path(T.REFCHECK)


def load_refcheck(path=None) -> dict | None:
    p = Path(path) if path is not None else refcheck_path()
    return json.loads(p.read_text()) if p.exists() else None


def _grader_digest(grader) -> str:
    """Grader identity without the worker count (a resumed refcheck may use another pool size)."""
    if hasattr(grader, "identity"):
        d = {k: v for k, v in grader.identity().items() if k != "procs"}
        return _h(json.dumps(d, sort_keys=True))[:16]
    return str(grader.identity_digest())


def _stream_refs(want: set, refs_path: Path) -> dict:
    out = {}
    with open(refs_path) as f:
        for line in f:
            mm = ID_RE.search(line)
            if not mm or mm.group(1) not in want:
                continue
            r = json.loads(line)
            if r["id"] != mm.group(1):
                raise SystemExit(f"rse.taco.sets: the id regex disagrees with the parsed refs row ({mm.group(1)})")
            out[r["id"]] = [str(s) for s in (r.get("solutions") or [])]
    return out


def run_refcheck(ids, grader, refs_path=None, out=None, batch: int = 64, k: int | None = None,
                 tests_index_path=None) -> dict:
    """Grade the first k (REF_K) reference solutions of each id not yet in the record with the real LiveCodeBench
    grader; resumable (the record is rewritten after every batch). A grading fault leaves the id unchecked (it is
    planned again) and is counted in record['faults']; at REFCHECK_MAX_FAULTS faults the id is recorded as failed
    (fail_categories ['grading_fault']), so a problem the harness cannot grade (e.g. a reference without the function
    fn_name names) cannot block the cascade forever. A batch of several ids in which every id faulted is treated as
    an infrastructure failure: nothing of it is counted and the run stops. ok = every reference passed and
    n_refs >= 1."""
    k = int(k or T.REF_K)
    outp = Path(out) if out is not None else refcheck_path()
    refs_path = Path(refs_path) if refs_path is not None else T.processed_dir() / T.REFS
    tip = Path(tests_index_path) if tests_index_path is not None else T.processed_dir() / T.TESTS_INDEX
    head = {"version": REFCHECK_VERSION, "grader": _grader_digest(grader),
            "backend": getattr(grader, "backend", None), "refs_sha256": _sha_file(refs_path),
            "tests_index_sha256": _sha_file(tip), "k": k}
    rec = load_refcheck(outp)
    if rec is None:
        rec = dict(head, results={}, faults={})
    else:
        bad = [x for x in head if rec.get(x) != head[x]]
        if bad:
            raise SystemExit(f"rse.taco.sets: {outp} was made with another {', '.join(bad)}: refusing to merge")
    rec.setdefault("faults", {})
    todo = [i for i in dict.fromkeys(ids) if i not in rec["results"]]
    refs = _stream_refs(set(todo), refs_path)
    n_faults = 0
    for s in range(0, len(todo), batch):
        part = todo[s:s + batch]
        jobs, owner = [], []
        for i in part:
            for code in refs.get(i, [])[:k]:
                jobs.append((code, i, {}))
                owner.append(i)
        got = grader.run_sync(lambda: grader.grade_many(jobs)) if jobs else []
        per = {i: [] for i in part}
        faulted = set()
        for i, r in zip(owner, got):
            if isinstance(r, BaseException):
                faulted.add(i)
                continue
            per[i].append(r)
        graded = {i for i in part if per[i] or i in faulted}
        if len(graded) > 1 and faulted == graded:
            raise SystemExit(f"rse.taco.sets: every graded id of a batch of {len(graded)} faulted (grader or sandbox "
                             "down?); nothing recorded for it, rerun when the grader works")
        for i in part:
            if i in faulted:
                n_faults += 1
                nf = int(rec["faults"].get(i, 0)) + 1
                rec["faults"][i] = nf
                if nf >= T.REFCHECK_MAX_FAULTS:
                    rec["results"][i] = {"n_refs": len(per[i]), "passed": [], "ok": False,
                                         "fail_categories": ["grading_fault"]}
                continue
            passed = [int(int(r.get("passed") or 0) == 1) for r in per[i]]
            cats = sorted({str((r.get("fail") or {}).get("category")) for r in per[i] if not int(r.get("passed") or 0)})
            rec["results"][i] = {"n_refs": len(passed), "passed": passed,
                                 "ok": bool(passed) and all(passed), "fail_categories": cats}
        rec["results"] = dict(sorted(rec["results"].items()))
        rec["faults"] = dict(sorted(rec["faults"].items()))
        _write(outp, json.dumps(rec, indent=1, sort_keys=True) + "\n")
    if not todo and not outp.exists():
        _write(outp, json.dumps(rec, indent=1, sort_keys=True) + "\n")
    rec["_faults"] = n_faults
    return rec


# ---------------------------------------------------------------- build / manifest
def _rel(p: Path) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(C.REPO))
    except ValueError:
        return p.name


def source_record(refcheck_file=None) -> dict:
    """Raw source (data/scripts/taco_sources.json), the derived files' hashes, the refcheck record's hash and the
    LiveCodeBench normalised file's hash (the leak keys' input)."""
    src = json.loads(Path(T.SOURCES).read_text()) if Path(T.SOURCES).exists() else {}
    pdir = T.processed_dir()
    rc = Path(refcheck_file) if refcheck_file is not None else refcheck_path()

    def fe(p, name):
        return {"file": name, "sha256": _sha_file(p) if Path(p).exists() else None}
    return {"repo": src.get("repo"), "revision": src.get("revision"), "files": src.get("files"),
            "normalised": fe(pdir / T.NORMALISED, T.NORMALISED),
            "tests_index": fe(pdir / T.TESTS_INDEX, T.TESTS_INDEX),
            "tests_file": fe(T.tests_dir() / T.TESTS_FILE, T.TESTS_FILE),
            "refs": fe(pdir / T.REFS, T.REFS),
            "refcheck": fe(rc, _rel(rc)),
            "lcb_normalised_sha256": _sha_file(T.lcb_normalised_path())}


def load_tests_index(path=None) -> dict:
    p = Path(path) if path is not None else T.processed_dir() / T.TESTS_INDEX
    d = json.loads(p.read_text())
    if d.get("version") != T.TESTS_VERSION:
        raise SystemExit(f"rse.taco.sets: {p} is of version {d.get('version')}, expected {T.TESTS_VERSION}")
    return d["tests"]


def build(norm_path=None, refcheck_file=None, lk: dict | None = None) -> dict:
    """The whole selection in memory (module doc)."""
    lk = lk if lk is not None else lcb_keys()
    cls = classify(iter_normalised(norm_path), lk)
    rc = load_refcheck(refcheck_file)
    if rc is not None:
        pdir = T.processed_dir()
        if rc.get("refs_sha256") != _sha_file(pdir / T.REFS) or \
                rc.get("tests_index_sha256") != _sha_file(pdir / T.TESTS_INDEX):
            raise SystemExit("rse.taco.sets: the refcheck record was made against other refs / tests index files")
    sel = select_from(cls["cands"], rc)
    res = _results(rc)
    el = set(cls["meta"])
    f = dict(cls["funnel"])
    f["refcheck"] = {"checked": sum(1 for i in el if i in res), "passed": sum(1 for i in el if (res.get(i) or {})
                                                                               .get("ok")),
                     "failed": sum(1 for i in el if i in res and not res[i].get("ok"))}
    f["selected"] = len(sel["ids"])
    idx = load_tests_index() if sel["ids"] else {}
    miss = [i for i in sel["ids"] if i not in idx]
    if miss:
        raise SystemExit(f"rse.taco.sets: {len(miss)} selected ids have no tests index entry")
    hashes = {i: {"stmt": cls["meta"][i]["stmt"], "tests": idx[i]["sha256"]} for i in sel["ids"]}
    pd = Counter((cls["meta"][i]["platform"], cls["meta"][i]["difficulty"]) for i in sel["ids"])
    table = {p: {d: pd.get((p, d), 0) for d in T.DIFFICULTIES} for p in sorted({p for p, _ in pd})}
    tt = Counter(str(cls["meta"][i]["testtype"]) for i in sel["ids"])
    return {"cls": cls, "sel": sel, "funnel": f, "hashes": hashes,
            "counts": {"platform_x_difficulty": table, "testtype": dict(sorted(tt.items()))},
            "lcb": {"n": lk["n"], "normalised_sha256": lk["normalised_sha256"]}, "refcheck_file": refcheck_file}


def manifest_of(d: dict, src: dict | None = None) -> dict:
    sel = d["sel"]
    ids = sel["ids"]
    src = src if src is not None else source_record(d.get("refcheck_file"))
    return {"version": VERSION, "dataset": T.DATASET, "role": T.ROLE, "seed": T.SEED, "size": T.TACO_S_SIZE,
            "n": len(ids), "rule": RULE, "constants": T.policy(), "config_digest": T.config_digest(),
            "source": src, "roles": {T.ROLE: ids}, "sha256": {T.ROLE: sha(ids)},
            "id_sha256": {T.ROLE: sorted(id_hash(i) for i in ids)}, "hashes": d["hashes"], "counts": d["counts"],
            "by_stratum": sel["by_stratum"], "funnel": d["funnel"],
            "leak_excluded_taco_id_sha256": sorted(id_hash(i) for i in d["cls"]["leak_any"]),
            "shortfall": sel["shortfall"],
            "lcb_rows_hashed": d["lcb"]["n"],
            "note": "LiveCodeBench release_v6 rows (all roles) entered only as in-memory hashes; no LiveCodeBench id "
                    "or key is stored here. Labels of T_S are never used for any conclusion."}


def write(m: dict | None = None, path=None, d: dict | None = None, allow_fake: bool = False) -> dict:
    """Write the manifest; refuses an incomplete selection, a fake-grader refcheck (unless allow_fake: mock runs) and
    overwriting a different selection."""
    path = Path(path) if path is not None else Path(T.MANIFEST)
    if m is None:
        d = d or build()
        if not d["sel"]["complete"]:
            raise SystemExit(f"rse.taco.sets: selection incomplete, {len(d['sel']['need_refcheck'])} strata wait for "
                             "the reference check")
        m = manifest_of(d)
    rc = load_refcheck((d or {}).get("refcheck_file"))
    if rc is not None and rc.get("backend") == "fake" and not allow_fake:
        raise SystemExit("rse.taco.sets: the refcheck record comes from the fake grader (mock only): refusing")
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("sha256") != m["sha256"]:
            raise SystemExit(f"{path} exists with a different selection: refusing to overwrite")
    _write(path, json.dumps(m, indent=1) + "\n")
    return m


def manifest(path=None) -> dict:
    """The manifest, checked: ids against sha256 and id_sha256, no selected id among the leak-excluded hashes."""
    path = Path(path) if path is not None else Path(T.MANIFEST)
    if not path.exists():
        raise SystemExit(f"{path} missing: python -I rse/taco/cli.py prepare (server)")
    m = json.loads(path.read_text())
    ids = m["roles"][T.ROLE]
    if sha(ids) != m["sha256"][T.ROLE]:
        raise SystemExit(f"{path}: role {T.ROLE} does not match its sha256 (file edited?)")
    if sorted(id_hash(i) for i in ids) != m["id_sha256"][T.ROLE]:
        raise SystemExit(f"{path}: {T.ROLE} id hashes do not match")
    if set(m["id_sha256"][T.ROLE]) & set(m.get("leak_excluded_taco_id_sha256") or []):
        raise SystemExit(f"{path}: a selected id is among the leak-excluded rows")
    if sorted(m.get("hashes") or {}) != sorted(ids) or len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: per-id hashes do not cover exactly the role's ids")
    return m


def load(role: str = T.ROLE, path=None) -> dict:
    """{"ids": sorted ids, "sha256": str} of T_S (the only role here)."""
    if role != T.ROLE:
        raise PermissionError(f"rse.taco.sets: role {role!r} does not exist here (roles {T.ROLES})")
    m = manifest(path)
    return {"ids": sorted(m["roles"][role]), "sha256": m["sha256"][role]}


def check_tests_lines(m: dict) -> list:
    """Problems of the selected ids' tests lines: read through the index, hashed (never parsed, never executed)."""
    probs = []
    pdir = T.processed_dir()
    tip = pdir / T.TESTS_INDEX
    if not tip.exists():
        return [f"{tip} missing"]
    idx = load_tests_index(tip)
    tdir = T.tests_dir()
    for i in m["roles"][T.ROLE]:
        e = idx.get(i)
        if e is None:
            probs.append(f"{i}: no tests index entry")
            continue
        if "/" in e["file"] or e["file"].startswith("."):
            probs.append(f"{i}: bad tests file name")
            continue
        with open(tdir / e["file"], "rb") as f:
            f.seek(int(e["offset"]))
            b = f.read(int(e["length"]))
        h = hashlib.sha256(b).hexdigest()
        if h != e["sha256"] or h != m["hashes"][i]["tests"]:
            probs.append(f"{i}: tests line hash mismatch")
    return probs


def verify(path=None, rederive: bool = True) -> dict:
    """Stored role against its hashes; with rederive, the whole selection recomputed from the normalised file, the
    LiveCodeBench file and the refcheck record (no code is executed), every recorded source hash compared, and the
    selected ids' tests lines re-hashed through the index."""
    m = manifest(path)
    out = {"ok": True, "problems": []}
    if rederive:
        d = build()
        w = manifest_of(d)
        for key in ("roles", "sha256", "id_sha256", "hashes", "counts", "by_stratum", "funnel",
                    "leak_excluded_taco_id_sha256", "shortfall", "constants", "rule", "version", "size", "seed",
                    "lcb_rows_hashed"):
            if w.get(key) != m.get(key):
                out["problems"].append(f"{key}: rederived value differs from the manifest")
        for key, v in w["source"].items():
            if m["source"].get(key) != v:
                out["problems"].append(f"source.{key}: differs from the manifest")
        if not d["sel"]["complete"]:
            out["problems"].append("the rederived selection is incomplete (refcheck record changed?)")
        out["problems"] += check_tests_lines(m)
    out["ok"] = not out["problems"]
    out["sha256"] = m["sha256"][T.ROLE]
    out["n"] = len(m["roles"][T.ROLE])
    return out


def stats(m: dict) -> dict:
    """Counts only (funnel, strata, shortfall): safe to print."""
    return {"n": m["n"], "size": m["size"], "sha256": m["sha256"][T.ROLE], "funnel": m["funnel"],
            "counts": m["counts"], "by_stratum": m["by_stratum"], "shortfall": m["shortfall"]}
