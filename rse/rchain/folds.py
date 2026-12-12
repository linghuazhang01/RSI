"""Math gate folds G_1..G_5 (spec section 3, Part A): 5 fresh disjoint folds of 300 from the unused DAPO pool.

Candidates = the unused ids of rse.i2.sets2.draw_hconf's logic: rse.sets.source() pool minus SELFWRITE eval / test,
Paper B screens, FW-01 roles, minus every sets_v1 role (S, P, E_a, E_b), minus the sealed set BY HASH (the sealed id
list is never opened). That is Hc_pool (rse/data/sets_i2.json, 1,200) plus the 1,024 remaining unused ids. Draw:
order = random.Random('rchain:math:folds').sample(sorted(candidates), 5 * 300); G_k = sorted(order[(k-1)*300 : k*300]).

Manifest rse/data/sets_rchain_math.json (written on the laptop by `cli.py folds --domain math --write`, re-derived and
compared by prepare). Disjointness is asserted against every sets_v1 role, the sealed set (hash), the excluded source
sets, H_dev and the reviewed exclusions, and between the folds.

Final role G_final (impl audit 2026-12-12, finding 1): the math final role is NOT E_b (iter-1 picked the AT_t10 lead,
the scripted seed family and N_0 from candidates that were scored and won on E_b, so E_b is a development set). G_final =
300 never-scored items drawn deterministically from the candidates left outside G_1..G_5 AND outside Hc_pool (Hc_pool
was the i2 H_conf scoring pool: possibly scored on the server): order = random.Random('rchain:math:final').sample(
sorted(rest), 300); G_final = sorted(order). Disjoint from G_1..G_5, Hc_pool, S, P, E_a, E_b, the excluded source sets,
H_dev, the reviewed exclusions and the sealed set (by hash); checked at write and at every prepare (re-derived).
E_a stays the screen role; E_b is not used by rchain at all.

Fold items: `cli.py export-fold-items --domain math` streams data/processed/simple_math_pool.jsonl once with the id
regex (rse.items.ID_RE: no other line is parsed; never data/raw) into <RSE_ITEMS_DIR>/heldout/rchain_math_folds.jsonl
with its record <RSE_ITEMS_DIR>/rchain_math_manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from rse.rchain import config as K

VERSION = "rchain-math-v2"
FINAL_NAME = "G_final"
FINAL_SEED = "rchain:math:final"
ROLE_PREFIX = "rchain_math:"
RULE = ("candidates = rse.sets.source() pool minus SELFWRITE eval/test, Paper B screens seed 42 r0-6, FW-01 roles, "
        "minus sets_v1 roles S/P/E_a/E_b, minus sealed (by id hash) [= Hc_pool + the remaining unused ids]; order = "
        "random.Random('rchain:math:folds').sample(sorted(candidates), n_folds * fold_n); G_k = "
        "sorted(order[(k-1)*fold_n : k*fold_n]); G_final = sorted(random.Random('rchain:math:final').sample(sorted("
        "candidates - G_1..G_5 - Hc_pool), fold_n))")


def sha_ids(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def fold_names(n: int = K.N_FOLDS) -> list:
    return [f"G_{k}" for k in range(1, int(n) + 1)]


def role_name(k) -> str:
    if k == FINAL_NAME:
        return f"{ROLE_PREFIX}{FINAL_NAME}"
    return f"{ROLE_PREFIX}G_{int(k)}"


def candidates(src: dict | None = None) -> tuple[list, dict]:
    """(sorted unused ids, info) by the rse.i2.sets2.draw_hconf logic (Hc_pool included)."""
    from rse import sets as SE
    from rse.i2 import sets2 as S2
    man = SE.load()
    src = src or SE.source()
    excl = set(src["selfwrite_eval"]) | set(src["selfwrite_test"]) | set(src["paperb_screens_seed42_r0_6"]) \
        | set(src["fw01_roles"])
    used = set()
    for r in S2.USED_ROLES:
        used |= set(man["roles"][r])
    sealed_h = set(man["sealed"]["id_sha256"])
    cand = sorted(set(src["pool"]) - excl)
    rest = sorted(i for i in cand if i not in used and S2.id_hash(i) not in sealed_h)
    hc = set(S2.load_hconf()["ids"])
    if not hc <= set(rest):
        raise SystemExit("rse.rchain.folds: Hc_pool is not a subset of the unused ids (sets_i2.json drawn elsewhere)")
    return rest, {"n_hc_pool": len(hc), "n_rest_outside_hc": len(set(rest) - hc)}


def derive(src: dict | None = None, n_folds: int = K.N_FOLDS, fold_n: int = K.FOLD_N) -> dict:
    """The manifest dict (not written)."""
    from rse import sets as SE
    from rse.i2 import sets2 as S2
    src = src or SE.source()
    cand, info = candidates(src)
    need = int(n_folds) * int(fold_n)
    if len(cand) < need:
        raise SystemExit(f"rse.rchain.folds: only {len(cand)} unused ids, {need} needed")
    order = random.Random(K.MATH_FOLD_SEED).sample(cand, need)
    folds = {f"G_{k}": sorted(order[(k - 1) * fold_n:k * fold_n]) for k in range(1, n_folds + 1)}
    used = {i for v in folds.values() for i in v}
    hc = set(S2.load_hconf()["ids"])
    rest = sorted(i for i in cand if i not in used and i not in hc)
    if len(rest) < int(fold_n):
        raise SystemExit(f"rse.rchain.folds: only {len(rest)} never-scored ids outside the folds and Hc_pool for "
                         f"{FINAL_NAME}, {fold_n} needed")
    fin = sorted(random.Random(FINAL_SEED).sample(rest, int(fold_n)))
    checked = check_disjoint(dict(folds, **{FINAL_NAME: fin}), src)
    if set(fin) & hc:
        raise SystemExit(f"rse.rchain.folds: {FINAL_NAME} meets Hc_pool")
    return {"version": VERSION, "rule": RULE, "seed": K.MATH_FOLD_SEED, "fold_n": int(fold_n),
            "n_folds": int(n_folds), "n_candidates": len(cand), "candidate_info": info, "folds": folds,
            "sha256": {k: sha_ids(v) for k, v in folds.items()},
            "final": {"name": FINAL_NAME, "seed": FINAL_SEED, "ids": fin, "sha256": sha_ids(fin), "n": len(fin),
                      "n_rest_before": len(rest), "outside": ["G_1..G_n", "Hc_pool", "every check_disjoint set"]},
            "sets_v1_sha256": SE.load()["sha256"], "sets_i2_sha256": S2.load_hconf()["sha256"],
            "disjoint": checked + ["G_final vs Hc_pool"]}


def check_disjoint(folds: dict, src: dict | None = None) -> list:
    """Refuse folds that meet each other, any sets_v1 role (S, P, E_a, E_b), the sealed set (by hash), the excluded
    source sets, H_dev, the reviewed exclusions, or lie outside the source pool. Returns the checked list."""
    from rse import sets as SE
    from rse.i2 import exclusions as X
    from rse.i2 import sets2 as S2
    man = SE.load()
    src = src or SE.source()
    bad = []
    names = sorted(folds)
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            ov = set(folds[names[x]]) & set(folds[names[y]])
            if ov:
                bad.append(f"{names[x]} and {names[y]} share {len(ov)} ids")
    allids = set()
    for v in folds.values():
        if len(set(v)) != len(v):
            bad.append("duplicate ids inside a fold")
        allids |= set(v)
    for name in ("selfwrite_eval", "selfwrite_test", "paperb_screens_seed42_r0_6", "fw01_roles"):
        ov = allids & set(src[name])
        if ov:
            bad.append(f"{name} ({len(ov)})")
    if allids - set(src["pool"]):
        bad.append(f"not in the source pool ({len(allids - set(src['pool']))})")
    for r in ("S", "P", "E_a", "E_b"):
        ov = allids & set(man["roles"][r])
        if ov:
            bad.append(f"sets_v1 {r} ({len(ov)})")
    if {S2.id_hash(i) for i in allids} & set(man["sealed"]["id_sha256"]):
        bad.append("sealed (by id hash)")
    if {S2.id_hash(i) for i in allids} & set(man.get("forbidden_id_sha256") or []):
        # forbidden_id_sha256 of sets_v1 = the hashes of the forbidden roles (E_a, E_b, P, sealed)
        bad.append("sets_v1 forbidden id hashes")
    hdev = S2.load_hdev()
    hd = set(hdev["ids"]) | {e["id"] for e in hdev["excluded"]}
    if allids & hd:
        bad.append(f"H_dev ({len(allids & hd)})")
    rv = {it["id"] for it in X.load_reviewed()["items"]}
    if allids & rv:
        bad.append(f"reviewed exclusions ({len(allids & rv)})")
    if bad:
        raise SystemExit("rse.rchain.folds: the math folds overlap: " + "; ".join(bad))
    return ["folds pairwise", "selfwrite_eval", "selfwrite_test", "paperb_screens_seed42_r0_6", "fw01_roles",
            "source pool", "sets_v1 S", "sets_v1 P", "sets_v1 E_a", "sets_v1 E_b", "sealed (by id hash)",
            "sets_v1 forbidden id hashes", "h_dev (kept + excluded)", "reviewed exclusions"]


def write(path: Path | None = None) -> dict:
    """Write the manifest (refuse to overwrite a different draw)."""
    path = Path(path or K.MATH_FOLDS_MANIFEST)
    d = derive()
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("sha256") != d["sha256"] or old.get("folds") != d["folds"] or old.get("final") != d["final"]:
            raise SystemExit(f"{path} exists with a different draw: refusing to overwrite")
        return old
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=1) + "\n")
    return d


def load(path: Path | None = None) -> dict:
    """The manifest, hashes verified (no re-derivation; prepare re-derives with verify_rederive)."""
    path = Path(path or K.MATH_FOLDS_MANIFEST)
    if not path.exists():
        raise SystemExit(f"rse.rchain: {path} missing (python -I rse/rchain/cli.py folds --domain math --write)")
    d = json.loads(path.read_text())
    if d.get("version") != VERSION:
        raise SystemExit(f"{path}: version {d.get('version')!r} != {VERSION!r}")
    for k, ids in d["folds"].items():
        if sha_ids(ids) != d["sha256"].get(k) or len(ids) != d["fold_n"]:
            raise SystemExit(f"{path}: fold {k} does not match its recorded hash / size")
    if len(d["folds"]) != d["n_folds"]:
        raise SystemExit(f"{path}: {len(d['folds'])} folds, n_folds {d['n_folds']}")
    fin = d.get("final") or {}
    if fin.get("name") != FINAL_NAME or sha_ids(fin.get("ids") or []) != fin.get("sha256") or \
            len(fin.get("ids") or []) != d["fold_n"]:
        raise SystemExit(f"{path}: the final role {FINAL_NAME} is missing or does not match its hash / size")
    return d


def verify_rederive(path: Path | None = None) -> dict:
    """Re-derive the draw in memory and compare with the stored manifest (prepare)."""
    have = load(path)
    want = derive(n_folds=have["n_folds"], fold_n=have["fold_n"])
    for k in ("folds", "sha256", "final", "sets_v1_sha256", "sets_i2_sha256", "n_candidates", "seed"):
        if have.get(k) != want.get(k):
            raise SystemExit(f"rse.rchain.folds: the stored manifest differs from the re-derived draw in {k!r}")
    return have


def manifest_sha(path: Path | None = None) -> str:
    return hashlib.sha256(Path(path or K.MATH_FOLDS_MANIFEST).read_bytes()).hexdigest()


def final_role(path: Path | None = None) -> dict:
    """The math final role G_final (role name 'rchain_math:G_final')."""
    d = load(path)
    ids = sorted(d["final"]["ids"])
    return {"role": role_name(FINAL_NAME), "ids": ids, "sha256": sha_ids(ids), "n": len(ids)}


def _role_ids(man: dict, key: str) -> list:
    if key == FINAL_NAME:
        return list(man["final"]["ids"])
    return list(man["folds"][key])


def _all_ids(man: dict) -> set:
    return {i for v in man["folds"].values() for i in v} | set(man["final"]["ids"])


def _ids_sha(man: dict) -> dict:
    return dict(man["sha256"], **{FINAL_NAME: man["final"]["sha256"]})


def fold(k: int, path: Path | None = None) -> dict:
    d = load(path)
    name = f"G_{int(k)}"
    if name not in d["folds"]:
        raise SystemExit(f"rse.rchain: math fold {name} does not exist (n_folds {d['n_folds']})")
    ids = sorted(d["folds"][name])
    return {"role": role_name(k), "ids": ids, "sha256": sha_ids(ids), "n": len(ids)}


# ---------------------------------------------------------------- fold items
def export_items(items_dir: Path | None = None, pool_file: Path | None = None, manifest: Path | None = None) -> dict:
    """Stream the pool once (id regex; only matching lines are parsed) into heldout/rchain_math_folds.jsonl."""
    from rse import items as IT
    d = Path(items_dir) if items_dir is not None else IT.items_dir()
    if IT.inside_data_tree(d):
        raise SystemExit(f"rse.rchain.folds: refusing to write {d} inside data/")
    pool_file = Path(pool_file) if pool_file is not None else IT.POOL_FILE
    if "raw" in Path(pool_file).parts:
        raise SystemExit(f"rse.rchain.folds: {pool_file} is under data/raw: never read")
    man = load(manifest)
    want = _all_ids(man)
    rows = {}
    with open(pool_file) as f:
        for line in f:
            m = IT.ID_RE.search(line)
            if not m or m.group(1) not in want:
                continue
            r = json.loads(line)
            rows[r["id"]] = r
    miss = sorted(want - set(rows))
    if miss:
        raise SystemExit(f"rse.rchain.folds: {len(miss)} fold ids not in {pool_file} (e.g. {miss[0]})")
    p = d / K.MATH_FOLD_ITEMS
    p.parent.mkdir(parents=True, exist_ok=True)
    IT._write(p, "".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in sorted(rows)))
    rec = {"version": VERSION, "file": K.MATH_FOLD_ITEMS, "sha256": IT._sha_file(p), "n": len(rows),
           "ids_sha256": _ids_sha(man), "manifest_sha256": manifest_sha(manifest)}
    IT._write(d / K.MATH_FOLD_ITEMS_MANIFEST, json.dumps(rec, indent=1))
    return rec


def verify_items(items_dir: Path | None = None, manifest: Path | None = None) -> dict:
    from rse import items as IT
    d = Path(items_dir) if items_dir is not None else IT.items_dir()
    mp = d / K.MATH_FOLD_ITEMS_MANIFEST
    if not mp.exists():
        raise SystemExit(f"rse.rchain: {mp} missing (python -I rse/rchain/cli.py export-fold-items --domain math)")
    rec = json.loads(mp.read_text())
    p = d / rec["file"]
    if not p.exists() or IT._sha_file(p) != rec["sha256"]:
        raise SystemExit(f"rse.rchain: {p} changed after its export")
    if rec.get("ids_sha256") != _ids_sha(load(manifest)):
        raise SystemExit(f"rse.rchain: {p} is not of the current fold manifest")
    return rec


def load_items(role: str, items_dir: Path | None = None, manifest: Path | None = None) -> dict:
    """{id: row with 'messages'} of 'rchain_math:G_k' (verified against rchain_math_manifest.json)."""
    from rse import items as IT
    if not role.startswith(ROLE_PREFIX):
        raise SystemExit(f"rse.rchain: {role!r} is not a math fold role")
    k = role[len(ROLE_PREFIX):]
    man = load(manifest)
    if k not in man["folds"] and k != FINAL_NAME:
        raise SystemExit(f"rse.rchain: unknown math fold {role!r}")
    rec = verify_items(items_dir, manifest)
    d = Path(items_dir) if items_dir is not None else IT.items_dir()
    want = set(_role_ids(man, k))
    from fw01.gen import math_template
    tpl = math_template()
    out = {}
    for x in (d / rec["file"]).read_text().splitlines():
        if not x.strip():
            continue
        m = IT.ID_RE.search(x)
        if not m or m.group(1) not in want:
            continue
        r = json.loads(x)
        if not r.get("messages"):
            r["messages"] = [{"role": "user", "content": tpl.format(problem=r["prompt"])}]
        out[r["id"]] = r
    miss = sorted(want - set(out))
    if miss:
        raise SystemExit(f"rse.rchain: {len(miss)} ids of {role} have no item row (e.g. {miss[0]})")
    return out
