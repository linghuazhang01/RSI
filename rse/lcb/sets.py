"""LiveCodeBench v6 split (plan v3.1 §1): L_T sealed test, L_S construction 300, L_E evaluation (the rest).

Fixed before any model output exists, deterministic, from data/processed/lcb_v6.jsonl (data/scripts/normalize_lcb.py):

  L_T  contests ordered by date (a contest's date = its latest problem's contest_date, day resolution), newest first;
       whole date groups are taken while the total stays below TEST_MIN (455); in the date group that reaches it, the
       subset of its contests with the smallest problem count >= the remaining need (ties: fewer contests, then the
       sorted contest ids) -- i.e. the smallest newest set of whole contests with >= 455 problems.
  L_S / L_E  the remaining contests, whole contests together, stratified by platform x difficulty x time tercile
       (terciles of the remaining problems' contest dates; a contest's tercile is its date's): contests in the order
       of random.Random(SPLIT_SEED) over the sorted contest ids, largest first; greedy placement, then a deterministic
       local search (single moves and pair swaps, first improvement) minimising
       J = 1000 * (|L_S| - 300)^2 + sum over cells (L_S cell count - f * cell count)^2,  f = 300 / remaining problems.

Manifest rse/data/sets_lcb.json: the L_S / L_E ids, SHA-256 per role (formula of rse.sets.sha), L_T as per-id
SHA-256 hashes only (+ its size, the cut date), the source file hashes, the normalised file hash, the rule text, the
balance table and the one-time rebalance record. The L_T id list is written to rse/data/sealed/lcb_sealed_test_ids.json
(the convention of rse.sets: the manifest keeps hashes, the file is read by the final test step only).

Excluded before anything else: the problems of LiveCodeBench's ERRATA.md (multiple valid outputs, interactive,
erroneous tests; flagged in the normalised file's metadata.errata) are in no role, L_T included.

Rebalance (plan v3.1: once, after the health check, before any candidate construction): rebalance(k, direction,
reason, run_dir) moves whole contests from L_S to L_E ('S_to_E') or back, chosen by the same objective with the new
L_S target 300 -/+ k, local search restricted to contests of the source role (contests are whole, so the number of
problems moved is the one closest to k the objective reaches, not "at least k"). Refused when the manifest already
records a rebalance, or when the run dir holds any construction material or later record (<run_dir>/build/ with a
file, s_extra/, hard/frozen.json, eval/, eval_rest/). With items_dir the item files are re-exported right after the
manifest is written (rse.lcb.items.export; the items manifest is invalidated first, so an interrupted export can
never pass verify). The command-line path (rse/lcb/cli.py rebalance) adds the run-level checks: this run's run lock,
the per-run-dir lock, a current failed health gate with n_hard < 80, and records the new split hashes in the run lock
(lcb_rebalance) that every later step compares (rse.lcb.health.lock). L_S u L_E is unchanged, so the health-check
samples stay valid for both roles.

Readers that need metadata of L_S / L_E items only (shards, the health report, the rebalance plan) use
problems_meta(ids): lines of other ids -- L_T included -- are never parsed (the id is matched before json.loads).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import time
from pathlib import Path

from rse import config as C
from rse.lcb import config as L

VERSION = "lcb-v1"
CELL_W = 1.0
SIZE_W = 1000.0
RULE = {
    "L_T": "contests by date (latest problem date, day), newest first; whole date groups while the total < 455; in "
           "the date group that reaches 455, the subset of its contests with the smallest problem count >= the "
           "remaining need (ties: fewer contests, then sorted contest ids)",
    "L_S/L_E": "remaining contests whole; strata platform x difficulty x time tercile (terciles of the remaining "
               "problems' dates; contest date decides); order = random.Random(42).shuffle(sorted contest ids) then "
               "stable sort by size descending; greedy, then local search (moves, pair swaps; first improvement) on "
               "J = 1000 (|L_S| - 300)^2 + sum_cells (S_cell - f N_cell)^2, f = 300 / remaining",
    "rebalance": "once, before any candidate build record (<run_dir>/build/ absent): move whole contests from the "
                 "source role to the other with the new L_S target (300 -/+ k), same objective, only contests of the "
                 "source role move; recorded with its reason",
}


def sha(ids) -> str:
    """SHA-256 of a sorted id list (rse.sets.sha formula)."""
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def id_hash(i: str) -> str:
    return hashlib.sha256(str(i).encode()).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- problems
def problems(path: Path | None = None) -> list[dict]:
    """[{id, platform, difficulty, contest_id, date (YYYY-MM-DD), testtype}] of the normalised file (metadata only; no
    test text is in that file)."""
    p = Path(path) if path is not None else L.processed_dir() / L.NORMALISED
    if not p.exists():
        raise SystemExit(f"rse.lcb.sets: {p} missing (python3 -I data/scripts/normalize_lcb.py)")
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            out.append(_meta_of(json.loads(line)))
    return out


def _meta_of(r: dict) -> dict:
    m = r["metadata"]
    return {"id": r["id"], "platform": m["platform"], "difficulty": m["difficulty"],
            "contest_id": str(m["contest_id"]), "date": str(m["contest_date"])[:10],
            "testtype": m.get("testtype"), "errata": m.get("errata")}


def problems_meta(ids, path: Path | None = None) -> dict:
    """{id: problems() row} of exactly `ids`, streaming the normalised file: a line is parsed only when its id (the
    first '"id": "..."' of the line, checked against the parsed row) is wanted, so L_T rows are never deserialised by
    a stage that does not need them. Missing ids are absent from the result."""
    import re
    want = set(ids)
    p = Path(path) if path is not None else L.processed_dir() / L.NORMALISED
    if not p.exists():
        raise SystemExit(f"rse.lcb.sets: {p} missing (python3 -I data/scripts/normalize_lcb.py)")
    rx = re.compile(r'"id"\s*:\s*"([^"]+)"')
    out = {}
    with open(p) as f:
        for line in f:
            mm = rx.search(line)
            if not mm or mm.group(1) not in want:
                continue
            r = json.loads(line)
            if r["id"] != mm.group(1):
                raise SystemExit(f"rse.lcb.sets: the id regex disagrees with the parsed row ({mm.group(1)})")
            out[r["id"]] = _meta_of(r)
    return out


def contests_of(probs: list[dict]) -> dict:
    """{contest_id: {"ids": [...], "date": latest problem date}}."""
    out = {}
    for p in probs:
        c = out.setdefault(p["contest_id"], {"ids": [], "date": p["date"]})
        c["ids"].append(p["id"])
        c["date"] = max(c["date"], p["date"])
    for c in out.values():
        c["ids"].sort()
    return out


# ---------------------------------------------------------------- L_T
def pick_test(probs: list[dict], n_min: int = L.TEST_MIN) -> dict:
    cons = contests_of(probs)
    by_date = {}
    for cid, c in cons.items():
        by_date.setdefault(c["date"], []).append(cid)
    chosen, total = [], 0
    for d in sorted(by_date, reverse=True):
        group = sorted(by_date[d])
        gsize = sum(len(cons[c]["ids"]) for c in group)
        if total + gsize < n_min:
            chosen += group
            total += gsize
            continue
        need = n_min - total
        best = None
        for r in range(1, len(group) + 1):
            for sub in itertools.combinations(group, r):
                s = sum(len(cons[c]["ids"]) for c in sub)
                if s >= need:
                    key = (s, len(sub), list(sub))
                    if best is None or key < best:
                        best = key
        chosen += best[2]
        total += best[0]
        cut = d
        break
    else:
        raise SystemExit(f"rse.lcb.sets: only {total} problems, {n_min} wanted for L_T")
    ids = sorted(i for c in chosen for i in cons[c]["ids"])
    return {"ids": ids, "contests": sorted(chosen), "cut_date": cut, "n": len(ids)}


# ---------------------------------------------------------------- L_S / L_E
def _terciles(dates: list[str]) -> tuple[str, str]:
    s = sorted(dates)
    return s[len(s) // 3], s[(2 * len(s)) // 3]


def _cells(probs: list[dict], cons: dict) -> tuple[dict, dict]:
    """per contest: Counter of cells; cell = (platform, difficulty, tercile)."""
    q1, q2 = _terciles([p["date"] for p in probs])
    pid = {p["id"]: p for p in probs}
    cc = {}
    for cid, c in cons.items():
        t = 0 if c["date"] < q1 else (1 if c["date"] < q2 else 2)
        d = {}
        for i in c["ids"]:
            k = (pid[i]["platform"], pid[i]["difficulty"], t)
            d[k] = d.get(k, 0) + 1
        cc[cid] = d
    return cc, {"q1": q1, "q2": q2}


class _Obj:
    def __init__(self, cc: dict, sizes: dict, target: int):
        self.cc, self.sizes, self.target = cc, sizes, int(target)
        self.N = {}
        for d in cc.values():
            for k, v in d.items():
                self.N[k] = self.N.get(k, 0) + v
        self.f = target / sum(sizes.values())

    def cost(self, S: set) -> float:
        cnt = {}
        for c in S:
            for k, v in self.cc[c].items():
                cnt[k] = cnt.get(k, 0) + v
        n = sum(self.sizes[c] for c in S)
        return SIZE_W * (n - self.target) ** 2 + CELL_W * sum((cnt.get(k, 0) - self.f * self.N[k]) ** 2 for k in self.N)


def _order(cons: dict, seed) -> list:
    ids = sorted(cons)
    random.Random(seed).shuffle(ids)
    return sorted(ids, key=lambda c: -len(cons[c]["ids"]))       # stable: seeded order within a size


def _local_search(obj: _Obj, S: set, movable: list, allowed_in: set, allowed_out: set) -> set:
    """First-improvement search over single moves and pair swaps, contests in the fixed order `movable`."""
    S = set(S)
    cur = obj.cost(S)
    improved = True
    while improved:
        improved = False
        for c in movable:
            T = S - {c} if c in S else S | {c}
            if (c in S and c not in allowed_out) or (c not in S and c not in allowed_in):
                continue
            v = obj.cost(T)
            if v < cur - 1e-9:
                S, cur, improved = T, v, True
        if improved:
            continue
        ins = [c for c in movable if c in S and c in allowed_out]
        outs = [c for c in movable if c not in S and c in allowed_in]
        for a in ins:
            for b in outs:
                T = (S - {a}) | {b}
                v = obj.cost(T)
                if v < cur - 1e-9:
                    S, cur, improved = T, v, True
                    break
            if improved:
                break
    return S


def split_rest(probs: list[dict], target: int = L.S_SIZE, seed=L.SPLIT_SEED) -> dict:
    cons = contests_of(probs)
    cc, terc = _cells(probs, cons)
    sizes = {c: len(v["ids"]) for c, v in cons.items()}
    obj = _Obj(cc, sizes, target)
    order = _order(cons, seed)
    S, nS, assigned = set(), 0, 0
    for c in order:                                    # greedy on the running targets
        assigned += sizes[c]
        fS = obj.f * assigned
        put = (nS + sizes[c] - fS) ** 2 <= (nS - fS) ** 2 and nS + sizes[c] <= target
        if put:
            S.add(c)
            nS += sizes[c]
    allc = set(cons)
    S = _local_search(obj, S, order, allc, allc)
    return {"S_contests": sorted(S), "E_contests": sorted(allc - S), "terciles": terc,
            "S": sorted(i for c in S for i in cons[c]["ids"]),
            "E": sorted(i for c in allc - S for i in cons[c]["ids"]), "cost": obj.cost(S)}


def balance(probs: list[dict], roles: dict) -> dict:
    """Counts per role by platform, difficulty, tercile and platform x difficulty x tercile (cells), with the L_S
    share of each cell."""
    cons = contests_of(probs)
    nontest = {i for r, v in roles.items() if r != L.TEST_ROLE for i in v}
    terc = dict(zip(("q1", "q2"), _terciles([p["date"] for p in probs if p["id"] in nontest])))
    terc["over"] = "L_S u L_E (the split's strata)"
    pid = {p["id"]: p for p in probs}
    q1, q2 = terc["q1"], terc["q2"]
    cdate = {i: cons[pid[i]["contest_id"]]["date"] for i in pid}

    def terc_of(i):
        d = cdate[i]
        return "t0" if d < q1 else ("t1" if d < q2 else "t2")
    out = {"terciles": terc, "by": {}}
    for name, fn in (("platform", lambda i: pid[i]["platform"]), ("difficulty", lambda i: pid[i]["difficulty"]),
                     ("tercile", terc_of), ("testtype", lambda i: str(pid[i]["testtype"])),
                     ("cell", lambda i: f"{pid[i]['platform']}|{pid[i]['difficulty']}|{terc_of(i)}")):
        tab = {}
        for r, ids in roles.items():
            for i in ids:
                tab.setdefault(fn(i), {}).setdefault(r, 0)
                tab[fn(i)][r] += 1
        out["by"][name] = {k: dict(sorted(v.items())) for k, v in sorted(tab.items())}
    out["n"] = {r: len(v) for r, v in roles.items()}
    out["contests"] = {r: len({pid[i]["contest_id"] for i in v}) for r, v in roles.items()}
    out["date_range"] = {r: [min(cdate[i] for i in v), max(cdate[i] for i in v)] for r, v in roles.items() if v}
    return out


# ---------------------------------------------------------------- build / write / load
def build(probs: list[dict] | None = None) -> dict:
    """The whole split in memory (L_T ids included; written only to the sealed file)."""
    probs = probs if probs is not None else problems()
    ids = [p["id"] for p in probs]
    if len(set(ids)) != len(ids):
        raise SystemExit("rse.lcb.sets: duplicate ids in the normalised file")
    excluded = sorted(p["id"] for p in probs if p.get("errata"))
    keep = [p for p in probs if not p.get("errata")]
    t = pick_test(keep)
    tset = set(t["ids"])
    rest = [p for p in keep if p["id"] not in tset]
    sp = split_rest(rest)
    roles = {"L_S": sp["S"], "L_E": sp["E"], "L_T": t["ids"]}
    assert_disjoint(roles)
    if sorted(sum(roles.values(), []) + excluded) != sorted(ids):
        raise AssertionError("rse.lcb.sets: the roles do not cover the problems")
    return {"roles": roles, "test": t, "split": sp, "balance": balance(keep, roles), "excluded": excluded,
            "excluded_categories": {p["id"]: p["errata"] for p in probs if p.get("errata")}}


def assert_disjoint(roles: dict):
    names = list(roles)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ov = set(roles[names[a]]) & set(roles[names[b]])
            if ov:
                raise AssertionError(f"rse.lcb.sets: {names[a]} and {names[b]} overlap ({len(ov)} ids)")


def source_record() -> dict:
    """Source file hashes (data/scripts/lcb_v6_sources.json, verified by fetch_lcb.sh / normalize_lcb.py) and the
    hashes of the normalised file and the tests index."""
    src = json.loads(L.SOURCES.read_text())
    pdir = L.processed_dir()
    return {"repo": src["repo"], "revision": src["revision"], "release": src["release"],
            "files": src["files"], "normalised": {"file": L.NORMALISED, "sha256": _sha_file(pdir / L.NORMALISED)},
            "tests_index": {"file": L.TESTS_INDEX, "sha256": _sha_file(pdir / L.TESTS_INDEX)}}


def manifest_of(d: dict, src: dict | None = None) -> dict:
    roles = d["roles"]
    t = d["test"]
    m = {"version": VERSION, "dataset": L.DATASET, "seed": L.SPLIT_SEED, "rule": RULE,
         "sizes": {"L_T_min": L.TEST_MIN, "L_S": L.S_SIZE},
         "source": src if src is not None else source_record(),
         "roles": {"L_S": roles["L_S"], "L_E": roles["L_E"]},
         "sha256": {r: sha(v) for r, v in roles.items()},
         "contests": {"L_S": d["split"]["S_contests"], "L_E": d["split"]["E_contests"]},
         "sealed": {"role": L.TEST_ROLE, "n": t["n"], "n_contests": len(t["contests"]), "cut_date": t["cut_date"],
                    "sha256": sha(t["ids"]), "file": str(L.SEALED_FILE.relative_to(C.REPO)),
                    "id_sha256": sorted(id_hash(i) for i in t["ids"]),
                    "note": "final test step only (rse.lcb.items.load(..., unseal=<sealed gate record>))"},
         "forbidden_id_sha256": {"L_E": sorted(id_hash(i) for i in roles["L_E"]),
                                 "L_T": sorted(id_hash(i) for i in t["ids"])},
         "balance": {k: v for k, v in d["balance"].items()},
         "split_cost": d["split"]["cost"], "rebalance": None,
         "excluded": {"ids": d["excluded"], "n": len(d["excluded"]), "categories": d["excluded_categories"],
                      "rule": "problems listed in LiveCodeBench ERRATA.md (pinned commit 28fef95e: multiple valid "
                              "outputs, interactive, erroneous tests; data/scripts/normalize_lcb.py ERRATA, matched "
                              "by question_id or title slug) are in no role, L_T included (the cut counts the "
                              "remaining problems)",
                      "source": "eval/third_party/LiveCodeBench/ERRATA.md"}}
    m["balance"]["n"] = {r: len(v) for r, v in roles.items()}
    # the per-role tables of L_T are kept (counts only, no id)
    return m


def write(d: dict | None = None, manifest: Path | None = None, sealed_file: Path | None = None) -> dict:
    manifest = Path(manifest) if manifest is not None else L.MANIFEST
    sealed_file = Path(sealed_file) if sealed_file is not None else L.SEALED_FILE
    d = d or build()
    m = manifest_of(d)
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("rebalance"):
            raise SystemExit(f"{manifest} records a rebalance: refusing to overwrite (verify instead)")
        if old["sha256"] != m["sha256"]:
            raise SystemExit(f"{manifest} exists with a different split: refusing to overwrite")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(m, indent=1) + "\n")
    sealed_file.parent.mkdir(parents=True, exist_ok=True)
    sealed_file.write_text(json.dumps(d["roles"]["L_T"]) + "\n")
    return m


def manifest(path: Path | None = None) -> dict:
    """The manifest with every stored role checked against its SHA-256 (L_T: hashes only, its ids are not in it)."""
    path = Path(path) if path is not None else L.MANIFEST    # resolved per call (tests point L.MANIFEST elsewhere)
    if not Path(path).exists():
        raise SystemExit(f"{path} missing: python -I rse/lcb/cli.py split --write")
    m = json.loads(Path(path).read_text())
    for r, ids in m["roles"].items():
        if sha(ids) != m["sha256"][r]:
            raise SystemExit(f"{path}: role {r} does not match its sha256 (file edited?)")
    if sorted(id_hash(i) for i in m["roles"]["L_E"]) != m["forbidden_id_sha256"]["L_E"]:
        raise SystemExit(f"{path}: L_E id hashes do not match")
    if set(m.get("excluded", {}).get("ids", [])) & {i for r in m["roles"].values() for i in r}:
        raise SystemExit(f"{path}: an excluded (ERRATA) problem is in a role")
    ov = {id_hash(i) for r in m["roles"].values() for i in r} & set(m["sealed"]["id_sha256"])
    if ov:
        raise SystemExit(f"{path}: a stored role meets the sealed set ({len(ov)} ids)")
    return m


def load(role: str, path: Path | None = None) -> dict:
    """{"ids": sorted ids, "sha256": str} of L_S or L_E. L_T raises PermissionError (final test step only:
    load_test())."""
    if role == L.TEST_ROLE:
        raise PermissionError("rse.lcb.sets: L_T is sealed; only the final test step reads it (load_test with an "
                              "unseal record)")
    if role not in L.ROLES:
        raise SystemExit(f"rse.lcb.sets: unknown role {role!r} (roles {L.ROLES})")
    m = manifest(path)
    return {"ids": sorted(m["roles"][role]), "sha256": m["sha256"][role]}


def load_test(unseal, path: Path | None = None, sealed_file: Path | None = None) -> dict:
    """L_T ids; unseal = the path of the sealed gate record, or the record rse.lcb.items.check_unseal returned. Either
    way the record FILE is re-verified here (check_unseal: record hash, sealed hash, RSE_LCB_UNSEAL_TEST=1), so a
    hand-made dict carrying '_verified' unseals nothing."""
    from rse.lcb import items as IT
    m = manifest(path)
    src = unseal.get("_path") if isinstance(unseal, dict) else unseal
    if not src:
        raise PermissionError("rse.lcb.sets: L_T needs a verified unseal record (rse.lcb.items.check_unseal)")
    rec = IT.check_unseal(src, path)
    if rec.get("sealed_sha256") != m["sealed"]["sha256"]:
        raise PermissionError("rse.lcb.sets: L_T needs a verified unseal record (rse.lcb.items.check_unseal)")
    sealed_file = Path(sealed_file) if sealed_file is not None else L.SEALED_FILE
    ids = json.loads(Path(sealed_file).read_text())
    if sha(ids) != m["sealed"]["sha256"]:
        raise SystemExit(f"{sealed_file} does not match the manifest's sealed hash")
    return {"ids": sorted(ids), "sha256": m["sealed"]["sha256"]}


def verify(path: Path | None = None, rederive: bool = True) -> dict:
    """Stored roles against their hashes; with rederive, the split recomputed from the normalised file (the sealed ids
    are materialised in memory only), with the recorded rebalance applied, and the source hashes compared."""
    m = manifest(path)
    out = {"ok": True, "problems": []}
    if rederive:
        d = build()
        want = {r: sha(v) for r, v in d["roles"].items()}
        if m.get("rebalance"):
            rb = m["rebalance"]
            if want["L_S"] != rb["before"]["L_S"] or want["L_E"] != rb["before"]["L_E"]:
                out["problems"].append("the rederived split is not the one the rebalance started from")
            S, E = _apply_rebalance(d["roles"]["L_S"], d["roles"]["L_E"], rb["moved_ids"], rb["direction"])
            want["L_S"], want["L_E"] = sha(S), sha(E)
        for r in ("L_S", "L_E", "L_T"):
            if want[r] != m["sha256"][r]:
                out["problems"].append(f"{r}: rederived {want[r][:12]} != manifest {m['sha256'][r][:12]}")
        src = source_record()
        if src["normalised"] != m["source"]["normalised"] or src["tests_index"] != m["source"]["tests_index"]:
            out["problems"].append("the normalised file / tests index changed since the split was written")
        if src["files"] != m["source"]["files"]:
            out["problems"].append("the source hash list changed")
    out["ok"] = not out["problems"]
    out["sha256"] = m["sha256"]
    out["n"] = {"L_S": len(m["roles"]["L_S"]), "L_E": len(m["roles"]["L_E"]), "L_T": m["sealed"]["n"]}
    return out


# ---------------------------------------------------------------- rebalance (once)
def _apply_rebalance(S: list, E: list, moved: list, direction: str) -> tuple[list, list]:
    mv = set(moved)
    if direction == "S_to_E":
        return sorted(set(S) - mv), sorted(set(E) | mv)
    return sorted(set(S) | mv), sorted(set(E) - mv)


def build_record_exists(run_dir: Path | None) -> str | None:
    """A candidate build record in the run dir (<run_dir>/build/ with any file in it) -> its path, else None."""
    if run_dir is None:
        return None
    b = Path(run_dir) / "build"
    if b.exists() and any(b.iterdir()):
        return str(b)
    return None


FROZEN_AFTER = ("s_extra", "hard/frozen.json", "eval", "eval_rest")   # construction material or later records


def frozen_record_exists(run_dir: Path | None) -> str | None:
    """A record that freezes the split besides build/: extra L_S construction samples (s_extra/), the frozen hard
    set or any evaluation stage -> its path, else None."""
    if run_dir is None:
        return None
    for rel in FROZEN_AFTER:
        p = Path(run_dir) / rel
        if p.is_file() or (p.is_dir() and any(p.iterdir())):
            return str(p)
    return None


def write_manifest(m: dict, path: Path | None = None) -> None:
    """Atomic replace (a killed process never leaves a half-written manifest)."""
    p = Path(path) if path is not None else L.MANIFEST
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(m, indent=1) + "\n")
    tmp.replace(p)


def lock_value(rec: dict) -> dict:
    """The deterministic part of a rebalance record (what the run lock keeps: no time stamp, no free text), so a
    rerun of an interrupted rebalance adds an equal value."""
    return {k: rec[k] for k in ("k", "direction", "moved_ids", "before", "after")}


def plan_rebalance(k: int, direction: str, m: dict, probs: list[dict] | None = None) -> dict:
    if direction not in ("S_to_E", "E_to_S"):
        raise SystemExit("rse.lcb.sets: direction is S_to_E or E_to_S")
    if int(k) <= 0:
        raise SystemExit("rse.lcb.sets: k must be positive")
    keep = set(m["roles"]["L_S"]) | set(m["roles"]["L_E"])
    probs = probs if probs is not None else list(problems_meta(keep).values())
    rest = [p for p in probs if p["id"] in keep]
    cons = contests_of(rest)
    cc, _ = _cells(rest, cons)
    sizes = {c: len(v["ids"]) for c, v in cons.items()}
    S0 = {c for c in cons if cons[c]["ids"][0] in set(m["roles"]["L_S"])}
    target = len(m["roles"]["L_S"]) + (-k if direction == "S_to_E" else k)
    obj = _Obj(cc, sizes, target)
    src = S0 if direction == "S_to_E" else set(cons) - S0
    order = [c for c in _order(cons, f"{L.SPLIT_SEED}:rebalance") if c in src]
    if direction == "S_to_E":
        S = _local_search(obj, S0, order, allowed_in=set(src), allowed_out=set(src))
        moved = sorted(S0 - S)
    else:
        S = _local_search(obj, S0, order, allowed_in=set(src), allowed_out=set(src))
        moved = sorted(S - S0)
    moved_ids = sorted(i for c in moved for i in cons[c]["ids"])
    return {"moved_contests": moved, "moved_ids": moved_ids, "target_L_S": target}


def rebalance(k: int, direction: str, reason: str, run_dir: Path | None, path: Path | None = None,
              dry_run: bool = False, items_dir: Path | None = None) -> dict:
    """The one-time rebalance (module doc). dry_run: return the plan without writing. items_dir: re-export the L_S /
    L_E item files there after the manifest is written (the command line always passes the run's items dir)."""
    path = Path(path) if path is not None else L.MANIFEST
    m = manifest(path)
    if m.get("rebalance"):
        raise SystemExit(f"rse.lcb.sets: {path} already records a rebalance ({m['rebalance']['utc']}): only one is "
                         "allowed")
    b = build_record_exists(run_dir)
    if b:
        raise SystemExit(f"rse.lcb.sets: a candidate build record exists ({b}): the split is frozen")
    f = frozen_record_exists(run_dir)
    if f:
        raise SystemExit(f"rse.lcb.sets: {f} exists (construction material or a later stage): the split is frozen")
    if not reason or not reason.strip():
        raise SystemExit("rse.lcb.sets: a rebalance needs a reason")
    keep = set(m["roles"]["L_S"]) | set(m["roles"]["L_E"])
    probs = list(problems_meta(keep).values())
    pl = plan_rebalance(k, direction, m, probs)
    if not pl["moved_ids"]:
        raise SystemExit("rse.lcb.sets: the rule moves no contest (nothing to rebalance)")
    S, E = _apply_rebalance(m["roles"]["L_S"], m["roles"]["L_E"], pl["moved_ids"], direction)
    rec = {"utc": time.strftime("%FT%TZ", time.gmtime()), "k": int(k), "direction": direction, "reason": reason,
           "moved_contests": pl["moved_contests"], "moved_ids": pl["moved_ids"], "target_L_S": pl["target_L_S"],
           "before": {"L_S": m["sha256"]["L_S"], "L_E": m["sha256"]["L_E"]},
           "after": {"L_S": sha(S), "L_E": sha(E)}, "rule": RULE["rebalance"],
           "run_dir": str(run_dir) if run_dir else None}
    if dry_run:
        return rec
    m["roles"] = {"L_S": S, "L_E": E}
    m["sha256"]["L_S"], m["sha256"]["L_E"] = sha(S), sha(E)
    cid = {p["id"]: p["contest_id"] for p in probs}
    m["contests"] = {"L_S": sorted({cid[i] for i in S}), "L_E": sorted({cid[i] for i in E})}
    m["forbidden_id_sha256"]["L_E"] = sorted(id_hash(i) for i in E)
    bal = balance([p for p in probs if p["id"] in set(S) | set(E)], {"L_S": S, "L_E": E})
    m["balance_after_rebalance"] = bal
    m["rebalance"] = rec
    write_manifest(m, path)
    if items_dir is not None:
        from rse.lcb import items as IT
        man = IT.export(items_dir, manifest_path=path)
        rec = dict(rec, items_reexported={r: v["ids_sha256"] for r, v in man["roles"].items()})
    return rec


def balance_md(bal: dict) -> str:
    roles = list(bal["n"])
    lines = [f"n: {bal['n']}; contests: {bal.get('contests')}; terciles cut at {bal['terciles']}", ""]
    for name in ("platform", "difficulty", "tercile", "cell"):
        lines.append(f"| {name} | " + " | ".join(roles) + " | L_S share |")
        lines.append("|---" * (len(roles) + 2) + "|")
        for k, v in bal["by"][name].items():
            tot = sum(v.get(r, 0) for r in roles if r != "L_T")
            share = f"{100 * v.get('L_S', 0) / tot:.0f}%" if tot else "-"
            lines.append(f"| {k} | " + " | ".join(str(v.get(r, 0)) for r in roles) + f" | {share} |")
        lines.append("")
    return "\n".join(lines)
