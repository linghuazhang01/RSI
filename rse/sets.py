"""iter-0 problem sets (plan §1.2): S 500, E_a 300, E_b 300, P 50, sealed test 1,000 -- one seed-fixed draw from
the same source as Paper B and FW-01 (simple_math_pool = DAPO-Math-17K deduplicated, simple_data/math/pool_ids.json),
mutually disjoint.

    python -I rse/cli.py sets --write  # rse/data/sets_v1.json + roles/<role>.json + sealed/sealed_test_ids.json
    python -I rse/cli.py sets --check  # recompute and compare with the manifest

Excluded before drawing (plan §1.2 "排除 SELFWRITE 的 eval / test 500 题、Paper B 与 FW-01 用过的 screen / gate 题"):
- simple_math_eval and simple_math_test (SELFWRITE's eval / test, 500 each), read from simple_data/math/{eval,test}.jsonl;
- Paper B's screens: rsicore.draws' screen of seed 42 for rounds 0..6 (Paper B's fixed training / gate set is round 1;
  earlier per-generation screens used later rounds; Paper A's KL set is round 0), exactly as fw01.splits computes them;
- every FW-01 role (fw01/data/splits_v1.json: P_dev, P_sel, P_eval, P_final, screen_1..6, smoke).
Draw: candidates = sorted(pool - excluded); for role in DRAW_ORDER: sorted(random.Random(f"iter0:{role}").sample(rest,
n)), rest -= drawn. A pool too small for the sizes raises.

The sealed test set (Stage C only): its id list is written to rse/data/sealed/sealed_test_ids.json and the manifest
keeps its SHA-256 and per-id SHA-256 hashes (for the access guard). iter-1: no stage reads the id list (the access
self-check uses synthetic forbidden ids plus the hash membership of the manifest's sealed hashes, rse.guard).
`sets --check` re-derives the whole draw from the pool in memory (the sealed ids included, never written or used);
the stage scripts run `sets --verify` instead, which checks the stored role files against the manifest hashes only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from rse import config as C

VERSION = "v1"


def sha(ids) -> str:
    """SHA-256 of a sorted id list (same formula as fw01.splits.sha)."""
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def id_hash(i: str) -> str:
    return hashlib.sha256(str(i).encode()).hexdigest()


def _jsonl_ids(path: Path) -> list[str]:
    return [json.loads(x)["id"] for x in path.read_text().splitlines() if x.strip()]


def source(repo: Path = C.REPO) -> dict:
    """The pool and every exclusion set, from tracked files only."""
    from fw01 import splits as FS
    pool = json.loads((repo / "simple_data" / "math" / "pool_ids.json").read_text())
    ev = set(_jsonl_ids(repo / "simple_data" / "math" / "eval.jsonl"))
    te = set(_jsonl_ids(repo / "simple_data" / "math" / "test.jsonl"))
    pil = FS.pilot_screens(pool, ev | te)
    pilot = {i for v in pil.values() for i in v}
    fw = FS.load()
    fw01_ids = {i for ids in fw["roles"].values() for i in ids}
    return {"pool": pool, "selfwrite_eval": ev, "selfwrite_test": te, "paperb_screens_seed42_r0_6": pilot,
            "fw01_roles": fw01_ids, "fw01_sha256": fw["sha256"]}


def build(src: dict | None = None, sizes: dict | None = None) -> dict:
    src = src or source()
    sizes = dict(sizes or C.SET_SIZES)
    pool = list(src["pool"])
    if len(set(pool)) != len(pool):
        raise SystemExit("rse.sets: duplicate ids in the pool")
    excl = set(src["selfwrite_eval"]) | set(src["selfwrite_test"]) | set(src["paperb_screens_seed42_r0_6"]) \
        | set(src["fw01_roles"])
    cand = sorted(set(pool) - excl)
    need = sum(sizes[r] for r in C.DRAW_ORDER)
    if need > len(cand):
        raise SystemExit(f"rse.sets: the source pool is too small: need {need} items for {sizes}, "
                         f"only {len(cand)} remain after the exclusions ({len(excl)} excluded of {len(pool)})")
    rest, roles = list(cand), {}
    for r in C.DRAW_ORDER:
        pick = sorted(random.Random(f"{C.SET_SEED}:{r}").sample(rest, sizes[r]))
        roles[r] = pick
        s = set(pick)
        rest = [i for i in rest if i not in s]
    assert_disjoint(roles)
    for r, ids in roles.items():
        if set(ids) & excl:
            raise AssertionError(f"role {r} intersects the excluded ids")
    return {"version": VERSION, "seed": f"{C.SET_SEED}:<role>", "draw_order": list(C.DRAW_ORDER),
            "pool": "simple_math_pool (simple_data/math/pool_ids.json)", "pool_n": len(pool),
            "excluded": {"selfwrite_eval": len(src["selfwrite_eval"]), "selfwrite_test": len(src["selfwrite_test"]),
                         "paperb_screens_seed42_r0_6": len(src["paperb_screens_seed42_r0_6"]),
                         "fw01_roles": len(src["fw01_roles"]), "total": len(excl),
                         "fw01_splits_sha256": src.get("fw01_sha256")},
            "candidates": len(cand), "sizes": sizes, "samples": dict(C.SAMPLES),
            "roles": roles, "sha256": {r: sha(v) for r, v in roles.items()}}


def assert_disjoint(roles: dict):
    names = list(roles)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ov = set(roles[names[a]]) & set(roles[names[b]])
            if ov:
                raise AssertionError(f"{names[a]} and {names[b]} overlap ({len(ov)} ids)")


def manifest_of(d: dict) -> dict:
    """The manifest written to disk: every role's ids except the sealed set's (hash + per-id hashes only)."""
    sealed = d["roles"]["sealed"]
    m = {k: v for k, v in d.items() if k != "roles"}
    m["roles"] = {r: ids for r, ids in d["roles"].items() if r != "sealed"}
    m["sealed"] = {"n": len(sealed), "sha256": d["sha256"]["sealed"], "file": str(C.SEALED_FILE.relative_to(C.REPO)),
                   "id_sha256": sorted(id_hash(i) for i in sealed),
                   "note": "Stage C only; no iter-0 / iter-1 step reads the id list (the guard holds the per-id hashes)"}
    m["forbidden_id_sha256"] = {r: sorted(id_hash(i) for i in d["roles"][r]) for r in C.FORBIDDEN_ROLES
                                if r != "sealed"}
    m["forbidden_id_sha256"]["sealed"] = m["sealed"]["id_sha256"]
    return m


def write(d: dict, manifest: Path = C.MANIFEST) -> None:
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["sha256"] != d["sha256"]:
            raise SystemExit(f"{manifest} exists with different sets: refusing to overwrite (delete it deliberately)")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(manifest_of(d), indent=1))
    roles_dir = manifest.parent / "roles"
    roles_dir.mkdir(exist_ok=True)
    for r, ids in d["roles"].items():
        if r != "sealed":
            (roles_dir / f"{r}.json").write_text(json.dumps(ids))
    sealed = manifest.parent / "sealed" / "sealed_test_ids.json"
    sealed.parent.mkdir(exist_ok=True)
    sealed.write_text(json.dumps(d["roles"]["sealed"]))


def load(manifest: Path = C.MANIFEST) -> dict:
    """The manifest, every stored role checked against its SHA-256 (the sealed ids are not in it)."""
    if not manifest.exists():
        raise SystemExit(f"{manifest} missing: run python -I rse/cli.py sets --write")
    d = json.loads(manifest.read_text())
    for r, ids in d["roles"].items():
        if sha(ids) != d["sha256"][r]:
            raise RuntimeError(f"{manifest}: role {r} does not match its sha256 (file edited?)")
    return d


def role(name: str, manifest: Path = C.MANIFEST) -> list[str]:
    if name == "sealed":
        raise PermissionError("rse.sets: the sealed test set is not loaded by any iter-0 step (Stage C only)")
    return list(load(manifest)["roles"][name])


def role_file(name: str, manifest: Path = C.MANIFEST) -> Path:
    if name == "sealed":
        raise PermissionError("rse.sets: the sealed test set is not loaded by any iter-0 step (Stage C only)")
    p = manifest.parent / "roles" / f"{name}.json"
    if sha(json.loads(p.read_text())) != load(manifest)["sha256"][name]:
        raise RuntimeError(f"{p} does not match the manifest")
    return p


def verify_files(manifest: Path = C.MANIFEST) -> dict:
    """The stored role files (roles/<role>.json; sealed excluded) against the manifest's hashes, without re-deriving
    the draw (no sealed id is materialised)."""
    d = load(manifest)
    bad = []
    for r in d["roles"]:
        try:
            role_file(r, manifest)
        except (RuntimeError, OSError, ValueError) as e:
            bad.append(f"{r}: {e}")
    return {"ok": not bad, "problems": bad, "roles": sorted(d["roles"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--manifest", default=str(C.MANIFEST))
    a = ap.parse_args(argv)
    if a.verify and not (a.write or a.check):
        r = verify_files(Path(a.manifest))
        print(json.dumps(r))
        return 0 if r["ok"] else 1
    d = build()
    man = Path(a.manifest)
    if a.write:
        write(d, man)
        print(f"wrote {man}")
    rc = 0
    if a.check:
        old = load(man)
        ok = old["sha256"] == d["sha256"]
        print("check:", "OK" if ok else "MISMATCH")
        rc = 0 if ok else 1
    print(json.dumps({"candidates": d["candidates"], "excluded": d["excluded"], "sizes": d["sizes"],
                      "sha256": d["sha256"]}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
