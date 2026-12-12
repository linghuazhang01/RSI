"""iter-2 item sets (research-plan/iter-2/plan.md §2.3, §3.3).

H_dev (frozen file rse/i2/data/h_dev_v1.json): the E_a + E_b items with >= 1 W among the 14 iter-0 zero-adapter
    samples (the selection samples; none of them is ever a comparison sample in iter-2: every iter-2 comparison uses
    contemporaneous zero adapters), minus the exclusions (rules + the reviewed list). Ids + SHA-256.
Hc_pool (manifest rse/data/sets_i2.json): 1,200 never-used items, a new seeded role. Candidates = the iter-0 draw's
    candidate pool (rse.sets.source(): the pool minus SELFWRITE eval / test, Paper B screens, FW-01 roles), minus every
    iter-0 role that is stored (S, P, E_a, E_b), minus every id whose SHA-256 is in the manifest's sealed id hashes.
    The sealed id list file is never opened: membership is tested by hash only. Draw: sorted(random.Random(
    'iter2:Hc_pool').sample(sorted(rest), 1200)). Disjointness from S, P, E_a, E_b, the sealed set and the excluded
    sets is asserted at write and at every verify.
Items of Hc_pool are exported once (CPU) next to the iter-1 role files: <items>/heldout/Hc_pool.jsonl with its own
    record <items>/i2_manifest.json (the pool is streamed with the same id regex as rse.items.export: no other row
    is parsed).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from rse import config as C
from rse.i2 import config as K

MANIFEST2 = C.DATA / "sets_i2.json"
HDEV_FILE = K.DATA / "h_dev_v1.json"
USED_ROLES = ("S", "P", "E_a", "E_b")


def sha_ids(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def id_hash(i: str) -> str:
    return hashlib.sha256(str(i).encode()).hexdigest()


def draw_hconf(src: dict | None = None, n: int = K.HCONF_N, seed: str = K.HCONF_SEED) -> dict:
    from rse import sets as SE
    man = SE.load()
    src = src or SE.source()
    excl = set(src["selfwrite_eval"]) | set(src["selfwrite_test"]) | set(src["paperb_screens_seed42_r0_6"]) \
        | set(src["fw01_roles"])
    used = set()
    for r in USED_ROLES:
        used |= set(man["roles"][r])
    sealed_h = set(man["sealed"]["id_sha256"])
    cand = sorted(set(src["pool"]) - excl)
    rest = [i for i in cand if i not in used and id_hash(i) not in sealed_h]
    if len(rest) < n:
        raise SystemExit(f"rse.i2.sets2: only {len(rest)} unused items, {n} wanted")
    pick = sorted(random.Random(seed).sample(rest, n))
    return {"version": "i2-v1", "role": K.HCONF_ROLE, "seed": seed, "n": n, "unused_before": len(rest),
            "unused_after": len(rest) - n, "sets_v1_sha256": man["sha256"], "ids": pick, "sha256": sha_ids(pick),
            "rule": "candidates of rse.sets.build minus S, P, E_a, E_b minus sealed (by id hash; the list is never "
                    "read); sorted(random.Random(seed).sample(sorted(rest), n))"}


def check_disjoint(ids: list, extra_used: dict | None = None, src: dict | None = None) -> None:
    """Refuse an Hc_pool that meets S, P, E_a, E_b, the sealed set (by hash), the excluded source sets (SELFWRITE
    eval / test, Paper B screens, FW-01 roles: rse.sets.source(), tracked files), lies outside the source pool, or
    meets any extra used set (e.g. the H_dev ids, the reviewed exclusions)."""
    from rse import sets as SE
    man = SE.load()
    s = set(ids)
    bad = []
    src = src or SE.source()
    for name in ("selfwrite_eval", "selfwrite_test", "paperb_screens_seed42_r0_6", "fw01_roles"):
        ov = s & set(src[name])
        if ov:
            bad.append(f"{name} ({len(ov)})")
    out_pool = s - set(src["pool"])
    if out_pool:
        bad.append(f"not in the source pool ({len(out_pool)})")
    for r in USED_ROLES:
        ov = s & set(man["roles"][r])
        if ov:
            bad.append(f"{r} ({len(ov)})")
    if {id_hash(i) for i in s} & set(man["sealed"]["id_sha256"]):
        bad.append("sealed (by id hash)")
    for name, other in (extra_used or {}).items():
        ov = s & set(other)
        if ov:
            bad.append(f"{name} ({len(ov)})")
    if bad:
        raise SystemExit(f"rse.i2.sets2: {K.HCONF_ROLE} overlaps a used role: {', '.join(bad)}")


def write_hconf(path: Path = MANIFEST2) -> dict:
    d = draw_hconf()
    check_disjoint(d["ids"])
    if path.exists():
        old = json.loads(path.read_text())
        if old["sha256"] != d["sha256"]:
            raise SystemExit(f"{path} exists with a different draw: refusing to overwrite")
        return old
    path.write_text(json.dumps(d, indent=1) + "\n")
    return d


def load_hconf(path: Path = MANIFEST2, extra_used: dict | None = None) -> dict:
    d = json.loads(Path(path).read_text())
    if sha_ids(d["ids"]) != d["sha256"] or len(d["ids"]) != d["n"]:
        raise SystemExit(f"{path}: ids do not match the recorded hash")
    from rse import sets as SE
    if d["sets_v1_sha256"] != SE.load()["sha256"]:
        raise SystemExit(f"{path}: drawn against another sets_v1 manifest")
    check_disjoint(d["ids"], extra_used)
    return d


# ---------------------------------------------------------------- H_dev
def build_hdev(iter1_root: Path, reviewed: dict, items: dict, iter0_eval: Path | None = None) -> dict:
    """From the 14 iter-0 zero-adapter samples per E_a / E_b item (as imported into the iter-1 score dirs; answer texts
    for rule R1 from the iter-0 records when given)."""
    from rse.i2 import exclusions as X
    from rse.i2 import outcomes as O
    from rse.i2 import step0 as S
    hard, sel = [], {}
    for st in ("E_a", "E_b"):
        p = S.pooled(S.zero_records(iter1_root, st))
        ids = sorted(p.samples)
        hard += O.select_hard(p, ids, K.CAP_64K)
        for i in ids:
            sel[i] = [s for _, s in p.samples[i]]
    if iter0_eval is not None:                     # the same samples with their answer texts (rule R1)
        txt = {}
        for sub in ("ea_hist", "eb_main"):
            for k in range(7):
                for line in (Path(iter0_eval) / sub / "gen" / f"zero_r{k}" / "records.jsonl").read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        txt.setdefault(r["id"], []).extend(r["samples"])
        for i in sel:
            if [(s["finish"], s.get("correct")) for s in sorted(txt.get(i, []), key=lambda s: s["j"])] and \
                    len(txt.get(i, [])) == len(sel[i]):
                sel[i] = txt[i]
    res = X.apply(sorted(hard), items, sel, reviewed)
    return {"version": "v1", "definition": ">= 1 W (finished, graded wrong) among the 14 iter-0 zero-adapter samples "
                                          "(zero_r0..r6 x 2) at 64k, E_a and E_b; minus exclusions",
            "selection_samples": "iter0 zero_r0..r6, j = 0, 1 (E_a: ea_hist, E_b: eb_main)",
            "n_hard": res["n_hard"], "ids": res["kept"], "sha256": sha_ids(res["kept"]), "excluded": res["excluded"],
            "reviewed_sha256": res["reviewed_sha256"], "rules": res["rules"]}


def load_hdev(path: Path = HDEV_FILE) -> dict:
    d = json.loads(Path(path).read_text())
    if sha_ids(d["ids"]) != d["sha256"]:
        raise SystemExit(f"{path}: H_dev ids do not match the recorded hash")
    from rse.i2 import exclusions as X
    if d.get("reviewed_sha256") != X.load_reviewed()["items_sha256"]:
        raise SystemExit(f"{path}: built from another reviewed exclusion list")
    from rse import sets as SE
    man = SE.load()
    allowed = set(man["roles"]["E_a"]) | set(man["roles"]["E_b"])
    if not set(d["ids"]) <= allowed:
        raise SystemExit(f"{path}: H_dev holds items outside E_a / E_b")
    return d


# ---------------------------------------------------------------- items of Hc_pool
def export_items(items_dir: Path | None = None, pool_file: Path | None = None) -> dict:
    from rse import items as IT
    d = Path(items_dir) if items_dir is not None else IT.items_dir()
    if IT.inside_data_tree(d):
        raise SystemExit(f"rse.i2.sets2: refusing to write {d} inside data/")
    pool_file = Path(pool_file) if pool_file is not None else IT.POOL_FILE
    want = set(load_hconf()["ids"])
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
        raise SystemExit(f"rse.i2.sets2: {len(miss)} Hc_pool ids not in {pool_file}")
    p = d / "heldout" / f"{K.HCONF_ROLE}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    IT._write(p, "".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in sorted(rows)))
    man = {"role": K.HCONF_ROLE, "file": str(p.relative_to(d)), "sha256": IT._sha_file(p),
           "ids_sha256": load_hconf()["sha256"], "n": len(rows)}
    IT._write(d / "i2_manifest.json", json.dumps(man, indent=1))
    return man


def load_items(role: str, items_dir: Path | None = None, hdev_path: Path | None = None) -> dict:
    """{id: row} of an iter-1 role (rse.items.load), of H_dev (the E_a and E_b role files, each verified by
    rse.items.load, restricted to the frozen H_dev ids; every H_dev id must be found exactly once) or of Hc_pool
    (verified against i2_manifest.json). A union 'A+B' (e.g. 'E_a+E_b', rse.b32) = the union of the parts, each
    loaded as above; an id in two parts is refused."""
    from rse import items as IT
    if "+" in role:
        out = {}
        for part in role.split("+"):
            rows = load_items(part, items_dir, hdev_path)
            dup = set(out) & set(rows)
            if dup:
                raise SystemExit(f"rse.i2: {len(dup)} ids are in two parts of role {role} (e.g. {sorted(dup)[0]})")
            out.update(rows)
        return out
    if role.startswith("rchain_math:") or role.startswith("rchain_bench:"):
        from rse.rchain import roles as RR
        return RR.load_items(role)
    if role == "H_dev":
        want = load_hdev(hdev_path or HDEV_FILE)["ids"]
        ea, eb = IT.load("E_a", items_dir), IT.load("E_b", items_dir)
        both = set(ea) & set(eb)
        if both:
            raise SystemExit(f"rse.i2: {len(both)} ids are in both E_a and E_b item files")
        rows = {**ea, **eb}
        miss = [i for i in want if i not in rows]
        if miss:
            raise SystemExit(f"rse.i2: {len(miss)} H_dev ids have no row in the E_a / E_b item files (e.g. {miss[0]})")
        return {i: rows[i] for i in want}
    if role != K.HCONF_ROLE:
        return IT.load(role, items_dir)
    d = Path(items_dir) if items_dir is not None else IT.items_dir()
    mp = d / "i2_manifest.json"
    if not mp.exists():
        raise SystemExit(f"rse.i2: {mp} missing (python -I rse/i2/cli.py export-hconf-items, a CPU step)")
    man = json.loads(mp.read_text())
    p = d / man["file"]
    if IT._sha_file(p) != man["sha256"] or man["ids_sha256"] != load_hconf()["sha256"]:
        raise SystemExit(f"rse.i2: {p} changed or not of the current {K.HCONF_ROLE}")
    from fw01.gen import math_template
    tpl = math_template()
    out = {}
    for x in p.read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            if not r.get("messages"):
                r["messages"] = [{"role": "user", "content": tpl.format(problem=r["prompt"])}]
            out[r["id"]] = r
    return out
