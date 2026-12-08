"""Per-role item files and the S-only data view (iter-1 decision 7; audit round 2 B2 / B3: no rse step deserializes the
shared pool that holds the sealed problems, except the one explicit CPU export below).

    python -I rse/cli.py export-items        # ONCE, an explicit CPU step (never run by a GPU stage or a preflight)

export() streams data/processed/simple_math_pool.jsonl ONCE (read only; nothing is ever written under data/, which
may be a symlink into a shared checkout) and keeps the rows of S, P, E_a and E_b: the id of every line is read with a
regex on the raw line first, and only lines whose id belongs to one of those roles are parsed; a sealed problem's line
is never deserialized. Layout of the items dir ($RSE_ITEMS_DIR, default <repo>/experiment_records/rse_items):

    manifest.json                       SHA-256 of every file below + each role's id hash (rse/data/sets_v1.json)
    s_view/processed/simple_math_pool.jsonl     S rows only = the S role file = the data an rse session launch reads
    s_view/processed/simple_math_{eval,test}.jsonl   empty (the launch's draw excludes nothing else)
    s_view/splits/simple_math_{pool,eval,test}/pool.json, s_view/splits/MANIFEST.json
    heldout/{P,E_a,E_b}.jsonl          held-out role files (scoring / labelling / notes processes only)
    heldout/rse_canary.txt             synthetic canary next to them (the smoke isolation probe must not read it)

An rse session launch runs with RSI_DATA_VIEW=<items>/s_view (evallib / lora_code / rsicore.draws take their data root
from it), so the S baseline, the training examples and the screen read the verified S rows only; Paper B / FW-01
launches (no RSI_DATA_VIEW) are unchanged. verify() / verify_view() only check hashes; they never read the pool.
Held-out material must live under a root the editor / replay sandbox denies (the repo or $HOME on the server:
heldout_location()); the smoke stage probes it from inside both sandboxes (rse.isolation).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from pathlib import Path

from rse import config as C

ROLES = ("S", "P", "E_a", "E_b")
HELDOUT_ROLES = ("P", "E_a", "E_b")
ITEMS_ENV = "RSE_ITEMS_DIR"
VIEW_ENV = "RSI_DATA_VIEW"
DEFAULT_ITEMS_DIR = C.REPO / "experiment_records" / "rse_items"
POOL_FILE = C.REPO / "data" / "processed" / "simple_math_pool.jsonl"
POOL_DS = "simple_math_pool"
EMPTY_DS = ("simple_math_eval", "simple_math_test")
CANARY = "rse_canary.txt"
ID_RE = re.compile(r'"id"\s*:\s*"([^"]+)"')
ITEMS_DIR = DEFAULT_ITEMS_DIR            # the default (callers use items_dir(), which honours RSE_ITEMS_DIR)


def items_dir() -> Path:
    v = os.environ.get(ITEMS_ENV)
    return Path(v).resolve() if v else DEFAULT_ITEMS_DIR


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def role_path(role: str, d: Path | None = None) -> Path:
    d = Path(d) if d is not None else items_dir()
    if role == "S":
        return d / "s_view" / "processed" / f"{POOL_DS}.jsonl"
    if role in HELDOUT_ROLES:
        return d / "heldout" / f"{role}.jsonl"
    raise PermissionError(f"rse.items: role {role!r} has no item file (only {ROLES})")


def view_dir(d: Path | None = None) -> Path:
    return (Path(d) if d is not None else items_dir()) / "s_view"


def heldout_dir(d: Path | None = None) -> Path:
    return (Path(d) if d is not None else items_dir()) / "heldout"


def canary_path(d: Path | None = None) -> Path:
    return heldout_dir(d) / CANARY


def inside_data_tree(p: Path) -> bool:
    """True when p is (or would be created) inside the repo's data/ tree or wherever data/processed points (a symlink
    into a shared checkout on the laptop): nothing may be written there."""
    try:
        roots = {(C.REPO / "data").resolve(), (C.REPO / "data" / "processed").resolve()}
        q = Path(p).resolve()
        return any(q == r or r in q.parents for r in roots)
    except OSError:
        return True


def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


def export(items_dir_: Path | None = None, pool_file: Path = POOL_FILE, manifest: Path = C.MANIFEST) -> dict:
    """The explicit CPU step (module doc). Refuses to write inside data/ (it may be a shared checkout)."""
    from rse import sets as SE
    d = Path(items_dir_) if items_dir_ is not None else items_dir()
    if inside_data_tree(d):
        raise SystemExit(f"rse.items: refusing to write {d}: it lies inside data/ (data/processed may be a shared "
                         f"checkout); set {ITEMS_ENV} elsewhere")
    sd = SE.load(manifest)
    want = {}
    for r in ROLES:
        for i in sd["roles"][r]:
            want[i] = r
    rows = {r: {} for r in ROLES}
    if not Path(pool_file).exists():
        raise SystemExit(f"rse.items: {pool_file} not found (run ./download_data.sh)")
    n_lines = n_parsed = 0
    with open(pool_file) as f:
        for line in f:
            if not line.strip():
                continue
            n_lines += 1
            m = ID_RE.search(line)
            if not m or m.group(1) not in want:
                continue                              # never parsed: rows of other roles (sealed included)
            r = json.loads(line)
            n_parsed += 1
            if r.get("id") != m.group(1):
                raise SystemExit(f"rse.items: the id regex disagrees with the parsed row ({m.group(1)})")
            rows[want[r["id"]]][r["id"]] = r
    man = {"pool_file": str(pool_file), "lines": n_lines, "parsed": n_parsed, "roles": {}, "view": {},
           "layout": "v2: s_view + heldout"}
    for r in ROLES:
        missing = [i for i in sd["roles"][r] if i not in rows[r]]
        if missing:
            raise SystemExit(f"rse.items: {len(missing)} {r} ids not in {pool_file} (first {missing[:3]})")
        p = role_path(r, d)
        body = []
        for i in sorted(rows[r]):
            row = dict(rows[r][i])
            if r == "S":
                row["split_pool"] = "pool"          # evallib.load_items asserts the split of every row
            body.append(json.dumps(row, ensure_ascii=False) + "\n")
        _write(p, "".join(body))
        man["roles"][r] = {"file": str(p.relative_to(d)), "sha256": _sha_file(p), "ids_sha256": sd["sha256"][r],
                           "n": len(rows[r])}
    v = view_dir(d)
    files = {f"splits/{POOL_DS}/pool.json": json.dumps(sorted(rows["S"])),
             "splits/MANIFEST.json": json.dumps({"rse_s_view": True, "ids_sha256": sd["sha256"]["S"]})}
    for ds in EMPTY_DS:
        files[f"processed/{ds}.jsonl"] = ""
        files[f"splits/{ds}/pool.json"] = "[]"
    for rel, text in files.items():
        _write(v / rel, text)
    man["view"] = {rel: _sha_file(v / rel) for rel in sorted(list(files) + [f"processed/{POOL_DS}.jsonl"])}
    cp = canary_path(d)
    if not cp.exists():
        _write(cp, "rse isolation canary " + secrets.token_hex(16) + "\n")
    man["canary_sha256"] = _sha_file(cp)
    _write(d / "manifest.json", json.dumps(man, indent=1))
    return man


def verify(items_dir_: Path | None = None, manifest: Path = C.MANIFEST, roles=ROLES) -> dict:
    """Hash check only (the pool is never read): every role file of `roles` and, with S, the whole S view."""
    from rse import sets as SE
    d = Path(items_dir_) if items_dir_ is not None else items_dir()
    sd = SE.load(manifest)
    mp = d / "manifest.json"
    if not mp.exists():
        raise SystemExit(f"rse.items: {mp} missing (run `python -I rse/cli.py export-items` once, a CPU step)")
    man = json.loads(mp.read_text())
    for r in roles:
        e = (man.get("roles") or {}).get(r)
        p = role_path(r, d)
        if not e or not p.exists() or _sha_file(p) != e["sha256"] or e.get("ids_sha256") != sd["sha256"][r]:
            raise SystemExit(f"rse.items: {p} missing, changed, or not of role {r} of {Path(manifest).name}")
    if "S" in roles:
        verify_view(view_dir(d), man)
    return man


def verify_view(view: Path, man: dict | None = None) -> dict:
    """The S view holds exactly the files the export wrote, unchanged (no other row can have been added)."""
    view = Path(view).resolve()
    if man is None:
        mp = view.parent / "manifest.json"
        if not mp.exists():
            raise SystemExit(f"rse.items: {view} is not an rse S view (no manifest.json beside it)")
        man = json.loads(mp.read_text())
    want = man.get("view") or {}
    have = {str(p.relative_to(view)): _sha_file(p) for p in sorted(view.rglob("*")) if p.is_file()}
    if not want or have != want:
        diff = sorted(set(have.items()) ^ set(want.items()))[:4]
        raise SystemExit(f"rse.items: the S view {view} differs from its export record ({diff})")
    return man


def heldout_location(d: Path | None = None) -> dict:
    """Where the held-out role files are, and whether the sandbox's audit hook denies that location (it denies Python
    reads under the repo root and $HOME only; /tmp, /scratch, /dev/shm and other mounts are readable)."""
    from rsicore.config import ROOT
    h = heldout_dir(d).resolve()
    roots = {"repo": Path(ROOT).resolve(), "home": Path.home().resolve()}
    under = [k for k, r in roots.items() if h == r or r in h.parents]
    return {"heldout_dir": str(h), "denied_by_sandbox_root": under, "ok": bool(under)}


def load(role: str, items_dir_: Path | None = None, manifest: Path = C.MANIFEST) -> dict:
    """{id: row} of one role (fw01.gen form: 'messages' rendered with the project's math template)."""
    if role not in ROLES:
        raise PermissionError(f"rse.items: role {role!r} has no item file (only {ROLES})")
    from rse import sets as SE
    d = Path(items_dir_) if items_dir_ is not None else items_dir()
    verify(d, manifest, (role,))
    rows = [json.loads(x) for x in role_path(role, d).read_text().splitlines() if x.strip()]
    ids = SE.role(role, manifest)
    got = {r["id"]: r for r in rows}
    if sorted(got) != sorted(ids):
        raise SystemExit(f"rse.items: the {role} file does not hold exactly the role's ids")
    from fw01.gen import math_template
    tpl = math_template()
    for r in got.values():
        if not r.get("messages"):
            r["messages"] = [{"role": "user", "content": tpl.format(problem=r["prompt"])}]
    return got
