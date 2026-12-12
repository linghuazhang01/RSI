"""TACO-Verified item file of the construction role T_S, in the rse.lcb item format.

    python -I rse/taco/cli.py export-items           # explicit CPU step (reads data/processed/taco/taco_verified.jsonl)
    python -I rse/taco/cli.py export-items --sync    # taco_00_prepare.sh: export when missing, else verify

Layout of the items dir ($RSE_TACO_ITEMS_DIR, default <repo>/experiment_records/rse_taco_items):
    manifest.json   version (= rse.lcb.items.PROMPT_VERSION), dataset, source, source_sha256, tests_index_sha256,
                    tests_dir, roles.T_S = {file, sha256, ids_sha256 (rse/data/sets_taco.json), n}
    T_S.jsonl       one row per selected problem, sorted by id

Row = rse.lcb.items.row_of(normalised row) (the official LiveCodeBench OpenAIChat prompt from question + starter
code; reference = the id, resolved by the grader through the TACO tests index), with dataset = taco_verified and
metadata.taco = {taco_id, url, label (the TACO difficulty label)}. Fields TACO cannot fill come from
data/scripts/normalize_taco.py: contest_id = contest_of(url) ('' when unknown), contest_date = TACO date or null
(unknown), difficulty = the TACO label in lowercase, public_tests = tests whose input occurs in the statement.
load() returns {id: row} like rse.lcb.items.load, so the b32 code domain can use T_S as its construction role.
make_grader() is rse.lcb.grade.make_grader with the TACO tests index and tests dir (no grader change). One LcbGrader
mounts one tests dir, so a stage that grades T_S and LiveCodeBench items needs two graders (one per dataset).
problems_meta(ids) gives {id: {difficulty, platform, testtype, taco_label}} from the item file (b32 Domain.meta).
"""
from __future__ import annotations

import json
from pathlib import Path

from rse.lcb import items as LI
from rse.taco import config as T

PROMPT_VERSION = LI.PROMPT_VERSION
ID_RE = LI.ID_RE
_sha_file = LI._sha_file
_write = LI._write


def role_path(role: str, d=None) -> Path:
    if role != T.ROLE:
        raise PermissionError(f"rse.taco.items: role {role!r} has no item file (roles {T.ROLES})")
    d = Path(d) if d is not None else T.items_dir()
    return d / f"{T.ROLE}.jsonl"


def row_of(r: dict) -> dict:
    """An item row from a normalised TACO row (public metadata only)."""
    out = LI.row_of(r)
    m = r["metadata"]
    out["dataset"] = T.DATASET
    out["metadata"]["taco"] = {"taco_id": m.get("taco_id"), "url": m.get("url"),
                               "label": m.get("taco_difficulty") or str(m.get("difficulty") or "").upper()}
    return out


def _stream(want: set, src: Path) -> dict:
    rows = {}
    with open(src) as f:
        for line in f:
            mm = ID_RE.search(line)
            if not mm or mm.group(1) not in want:
                continue
            r = json.loads(line)
            if r["id"] != mm.group(1):
                raise SystemExit(f"rse.taco.items: the id regex disagrees with the parsed row ({mm.group(1)})")
            rows[r["id"]] = row_of(r)
    return rows


def export(items_dir=None, src=None, manifest_path=None) -> dict:
    """Write T_S.jsonl and manifest.json (module doc). Refuses to write inside data/."""
    from rse.taco import sets as SE
    d = Path(items_dir) if items_dir is not None else T.items_dir()
    if LI.inside_data_tree(d):
        raise SystemExit(f"rse.taco.items: refusing to write {d} inside data/ (set {T.ITEMS_ENV} elsewhere)")
    m = SE.manifest(manifest_path)
    src = Path(src) if src is not None else T.processed_dir() / T.NORMALISED
    if _sha_file(src) != m["source"]["normalised"]["sha256"]:
        raise SystemExit(f"rse.taco.items: {src} is not the normalised file the selection was made from")
    ids = m["roles"][T.ROLE]
    rows = _stream(set(ids), src)
    miss = [i for i in ids if i not in rows]
    if miss:
        raise SystemExit(f"rse.taco.items: {len(miss)} {T.ROLE} ids not in {src}")
    old = d / "manifest.json"
    if old.exists():                      # invalidate first: a killed export leaves no manifest -> verify fails
        old.unlink()
    p = role_path(T.ROLE, d)
    _write(p, "".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in sorted(rows)))
    man = {"version": PROMPT_VERSION, "dataset": T.DATASET, "source": str(src),
           "source_sha256": m["source"]["normalised"]["sha256"],
           "tests_index_sha256": m["source"]["tests_index"]["sha256"], "tests_dir": str(T.tests_dir()),
           "roles": {T.ROLE: {"file": str(p.relative_to(d)), "sha256": _sha_file(p), "ids_sha256": m["sha256"][T.ROLE],
                              "n": len(rows)}}}
    _write(d / "manifest.json", json.dumps(man, indent=1))
    return man


def verify(items_dir=None, manifest_path=None) -> dict:
    """Hash check only: T_S.jsonl against manifest.json and the selection manifest."""
    from rse.taco import sets as SE
    d = Path(items_dir) if items_dir is not None else T.items_dir()
    m = SE.manifest(manifest_path)
    mp = d / "manifest.json"
    if not mp.exists():
        raise SystemExit(f"rse.taco.items: {mp} missing (python -I rse/taco/cli.py export-items, a CPU step)")
    man = json.loads(mp.read_text())
    if man.get("version") != PROMPT_VERSION:
        raise SystemExit(f"rse.taco.items: {mp} is of prompt format {man.get('version')}, this code {PROMPT_VERSION}")
    if man.get("tests_index_sha256") != m["source"]["tests_index"]["sha256"] or \
            man.get("source_sha256") != m["source"]["normalised"]["sha256"]:
        raise SystemExit(f"rse.taco.items: {mp} was exported against another normalised file / tests index")
    e = (man.get("roles") or {}).get(T.ROLE)
    p = role_path(T.ROLE, d)
    if not e or not p.exists() or _sha_file(p) != e["sha256"] or e.get("ids_sha256") != m["sha256"][T.ROLE]:
        raise SystemExit(f"rse.taco.items: {p} missing, changed, or not of role {T.ROLE} of "
                         f"{Path(manifest_path or T.MANIFEST).name}")
    return man


def sync(items_dir=None, manifest_path=None) -> dict:
    """taco_00_prepare's item step: export when there is no items manifest (first export or an interrupted one),
    otherwise verify (anything stale fails)."""
    d = Path(items_dir) if items_dir is not None else T.items_dir()
    if not (d / "manifest.json").exists():
        return {"action": "exported", "manifest": export(d, manifest_path=manifest_path)}
    return {"action": "verified", "manifest": verify(d, manifest_path)}


def load(role: str = T.ROLE, items_dir=None, manifest_path=None) -> dict:
    """{id: row} of T_S (hash-verified; exactly the role's ids). Any other role raises PermissionError."""
    from rse.taco import sets as SE
    if role != T.ROLE:
        raise PermissionError(f"rse.taco.items: role {role!r} has no item file (roles {T.ROLES})")
    d = Path(items_dir) if items_dir is not None else T.items_dir()
    want = SE.load(role, manifest_path)["ids"]
    verify(d, manifest_path)
    got = {}
    for x in role_path(role, d).read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            got[r["id"]] = r
    if sorted(got) != sorted(want):
        raise SystemExit(f"rse.taco.items: the {role} file does not hold exactly the role's ids")
    return got


def problems_meta(ids, items_dir=None, manifest_path=None) -> dict:
    """{id: {difficulty, platform, testtype, taco_label}} of exactly the wanted T_S ids (hash-verified item file);
    an id outside T_S raises PermissionError."""
    rows = load(T.ROLE, items_dir, manifest_path)
    bad = [i for i in ids if i not in rows]
    if bad:
        raise PermissionError(f"rse.taco.items: {len(bad)} ids are not in {T.ROLE}")
    return {i: {"difficulty": rows[i]["metadata"]["difficulty"], "platform": rows[i]["metadata"]["platform"],
                "testtype": rows[i]["metadata"]["testtype"], "taco_label": rows[i]["metadata"]["taco"]["label"]}
            for i in ids}


def tests_index_path() -> Path:
    return T.processed_dir() / T.TESTS_INDEX


def load_tests_index(path=None, want_sha: str | None = None) -> dict:
    """{id: {file, line, offset, length, sha256}} (grader only); want_sha: the manifest's tests-index hash."""
    p = Path(path) if path is not None else tests_index_path()
    if want_sha is not None and _sha_file(p) != want_sha:
        raise SystemExit(f"rse.taco.items: {p} is not the tests index of the selection manifest")
    d = json.loads(p.read_text())
    if d.get("version") != T.TESTS_VERSION:
        raise SystemExit(f"rse.taco.items: {p} is of version {d.get('version')}, expected {T.TESTS_VERSION}")
    return d["tests"]


def make_grader(mock: bool, out=None, backend: str | None = None, manifest_path=None, index: dict | None = None,
                **kw):
    """rse.lcb.grade.make_grader with the TACO tests index (hash-checked against the selection manifest) and the TACO
    tests dir as raw_dir. index: an explicit index (the refcheck before the manifest exists)."""
    from rse.lcb import grade as G
    from rse.taco import sets as SE
    if index is None:
        index = load_tests_index(want_sha=SE.manifest(manifest_path)["source"]["tests_index"]["sha256"])
    return G.make_grader(mock, out, index=index, backend=backend, raw_dir=T.tests_dir(), **kw)


__all__ = ["load", "export", "verify", "sync", "row_of", "role_path", "load_tests_index", "make_grader",
           "problems_meta", "PROMPT_VERSION"]
