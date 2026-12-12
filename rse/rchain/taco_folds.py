"""rchain code gate folds G_1..G_5 (spec section 3, code part): fresh disjoint folds of 300 TACO-Verified problems
outside T_S, with their own reference check, manifest rse/data/sets_rchain_code.json and item file. Built on the
server (scripts/rse/rchain_taco_folds.sh, after scripts/rse/taco_00_prepare.sh): CPU plus the LCB / TACO grader
sandbox for the reference check. LiveCodeBench is never a fold: the TACO pool is the one rse.taco.sets classified
against every LiveCodeBench release_v6 row (hashed keys only).

Rule (deterministic, fixed before any model output):
  1. eligible = rse.taco.sets.classify(...) eligible ids (conversion ok, target difficulty, test limits, statement,
     starter code, no policy flag, no LiveCodeBench leak, no TACO duplicate) minus the T_S ids of rse/data/sets_taco.json
  2. order = eligible sorted by sha256('rchain:code:fold:' + id)
  3. walk the order: an id whose reference check (rse/data/taco_refcheck_rchain.json, separate from the T_S record) is
     ok is taken, a checked failure is skipped, an unchecked id stops the walk (the refcheck must run first); the walk
     ends after N_FOLDS x FOLD_N ok ids or at the end of the pool
  4. n_folds = min(N_FOLDS, floor(N_ok / FOLD_N)); G_k = the k-th consecutive chunk of FOLD_N ok ids (sorted inside the
     fold); the rest is leftover (count only). n_folds < 5 is recorded and the chain stops when the folds run out.
Manifest: version, rule, constants, n_eligible, n_eligible_ok, n_folds, fold_n, folds {G_k: ids}, sha256 {G_k},
leftover, lcb_normalised_sha256 (the LiveCodeBench file the T_S leak check used = sets_lcb.json's), refcheck_sha256,
T_S manifest hash, tests index hash, normalised file hash. verify() re-derives it (no code executed).
Items: <rse.taco.config.items_dir()>/rchain_folds.jsonl (rse.taco.items.row_of: the LCB prompt) + rchain_folds_manifest.json.

FoldSource is the rse.lcb.score item source of the roles 'rchain_code:G_k' (load_items / make_grader with the TACO
tests index / meta). Mock: write_mock_folds_manifest (ids 'taco/<platform>/<200000+k>', marked mock, honoured only
with RSE_MOCK=1 through RSE_RCHAIN_MOCK_FOLDS_MANIFEST).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from rse.rchain import config as K

VERSION = "rchain-code-v1"
ROLE_PREFIX = "rchain_code:"
ORDER_SALT = "rchain:code:fold:"
REFCHECK_OVERSAMPLE = 1.5
ITEMS_FILE = "rchain_folds.jsonl"
ITEMS_MANIFEST = "rchain_folds_manifest.json"
RULE = {"eligible": "rse.taco.sets.classify eligible ids (no LiveCodeBench leak, no TACO duplicate) minus T_S",
        "order": "sha256('rchain:code:fold:' + id) ascending",
        "walk": "take refcheck-ok ids in order, skip checked failures, stop at an unchecked id; at most N_FOLDS x "
                "FOLD_N ok ids",
        "folds": "n_folds = min(N_FOLDS, floor(N_ok / FOLD_N)); G_k = k-th consecutive chunk of FOLD_N ok ids",
        "refcheck": "the first REF_K reference solutions graded once by rse.lcb.grade (rse.taco.sets.run_refcheck), "
                    "record rse/data/taco_refcheck_rchain.json"}


def refcheck_path() -> Path:
    from rse import config as C
    return C.DATA / "taco_refcheck_rchain.json"


def manifest_path() -> Path:
    from rse.rchain import roles as RO
    return RO.code_folds_manifest_path()


def _sha_ids(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def order_key(i: str) -> str:
    return hashlib.sha256((ORDER_SALT + str(i)).encode()).hexdigest()


# ---------------------------------------------------------------- pure selection (tested on the laptop)
def ordered(eligible, exclude) -> list:
    ex = set(exclude)
    return sorted((i for i in set(eligible) if i not in ex), key=order_key)


def walk(order: list, refcheck: dict | None, need: int | None = None) -> dict:
    """The walk of rule step 3 -> {ok (in order), failed, complete, blocked_at, exhausted}."""
    need = int(need if need is not None else K.N_FOLDS * K.FOLD_N)
    res = (refcheck or {}).get("results", refcheck or {}) if isinstance(refcheck, dict) else {}
    ok, failed = [], 0
    for i in order:
        if len(ok) >= need:
            break
        r = res.get(i)
        if r is None:
            return {"ok": ok, "failed": failed, "complete": False, "blocked_at": i, "exhausted": False}
        if r.get("ok"):
            ok.append(i)
        else:
            failed += 1
    return {"ok": ok, "failed": failed, "complete": True, "blocked_at": None, "exhausted": len(ok) < need}


def plan_refcheck(order: list, refcheck: dict | None, need: int | None = None) -> list:
    """Unchecked ids to check next, in order: enough that the walk can reach `need` ok ids if about 1 / 1.5 of them
    pass (the next round extends it when they run short)."""
    need = int(need if need is not None else K.N_FOLDS * K.FOLD_N)
    res = (refcheck or {}).get("results", refcheck or {}) if isinstance(refcheck, dict) else {}
    ok, plan, budget = 0, [], 0.0
    for i in order:
        if ok + budget >= need:
            break
        r = res.get(i)
        if r is None:
            plan.append(i)
            budget += 1.0 / REFCHECK_OVERSAMPLE
        elif r.get("ok"):
            ok += 1
    return plan


def chunk(ok: list, fold_n: int | None = None, n_max: int | None = None) -> dict:
    """{n_folds, folds {G_k: sorted ids}, leftover}."""
    fold_n = int(fold_n or K.FOLD_N)
    n_max = int(n_max or K.N_FOLDS)
    n = min(n_max, len(ok) // fold_n)
    folds = {f"G_{k + 1}": sorted(ok[k * fold_n:(k + 1) * fold_n]) for k in range(n)}
    return {"n_folds": n, "folds": folds, "leftover": len(ok) - n * fold_n}


# ---------------------------------------------------------------- server-side build
def _ts_manifest():
    from rse.b32 import domain as BD
    return BD.taco_manifest()


def eligible_pool(lk=None, norm_path=None) -> dict:
    """{eligible (outside T_S), n_eligible_all, funnel} from rse.taco.sets.classify."""
    from rse.taco import sets as TS
    lk = lk if lk is not None else TS.lcb_keys()
    cls = TS.classify(TS.iter_normalised(norm_path), lk)
    ts = set(_ts_manifest()["roles"]["T_S"])
    el = sorted(set(cls["meta"]) - ts)
    return {"eligible": el, "n_eligible_all": len(cls["meta"]), "n_in_T_S": len(set(cls["meta"]) & ts),
            "lcb_normalised_sha256": lk["normalised_sha256"]}


def load_refcheck(path=None) -> dict | None:
    p = Path(path) if path is not None else refcheck_path()
    return json.loads(p.read_text()) if p.exists() else None


def _grader(backend: str | None, mock: bool, procs: int | None = None):
    from rse.taco import items as IT
    b = backend or os.environ.get("RSE_LCB_SANDBOX") or ("fake" if mock else "docker")
    if b == "fake" and not mock:
        raise SystemExit("rse.rchain.taco_folds: the fake grader is for mock runs only")
    kw = {"procs": procs} if procs else {}
    return IT.make_grader(mock, None, backend=b, index=IT.load_tests_index(), **kw)


def refcheck_rounds(backend=None, mock=False, procs=None, max_rounds: int = 3, batch: int = 64) -> dict:
    from rse.taco import sets as TS
    pool = eligible_pool()
    order = ordered(pool["eligible"], [])
    g, rounds = None, []
    for _ in range(max(1, int(max_rounds))):
        plan = plan_refcheck(order, load_refcheck())
        if not plan:
            break
        g = g or _grader(backend, mock, procs)
        rec = TS.run_refcheck(plan, g, out=refcheck_path(), batch=int(batch))
        rounds.append({"planned": len(plan), "faults": rec.get("_faults", 0)})
    w = walk(order, load_refcheck())
    return {"rounds": rounds, "complete": w["complete"], "n_ok": len(w["ok"]), "exhausted": w["exhausted"]}


def derive(lk=None) -> dict:
    """The whole fold selection in memory (module doc)."""
    from rse.b32 import common as CM
    from rse.taco import config as TC
    from rse.taco import sets as TS
    pool = eligible_pool(lk)
    order = ordered(pool["eligible"], [])
    rc = load_refcheck()
    if rc is not None:
        if rc.get("refs_sha256") != TS._sha_file(TC.processed_dir() / TC.REFS) or \
                rc.get("tests_index_sha256") != TS._sha_file(TC.processed_dir() / TC.TESTS_INDEX):
            raise SystemExit("rse.rchain.taco_folds: the refcheck record was made against other refs / tests index")
    w = walk(order, rc)
    ch = chunk(w["ok"]) if w["complete"] else {"n_folds": 0, "folds": {}, "leftover": None}
    tm = _ts_manifest()
    idx = TS.load_tests_index()
    miss = [i for f in ch["folds"].values() for i in f if i not in idx]
    if miss:
        raise SystemExit(f"rse.rchain.taco_folds: {len(miss)} fold ids have no tests index entry")
    leak_src = (tm.get("source") or {}).get("lcb_normalised_sha256")
    if leak_src != pool["lcb_normalised_sha256"]:
        raise SystemExit("rse.rchain.taco_folds: the LiveCodeBench file differs from the one the T_S leak check used")
    rcp = refcheck_path()
    return {"version": VERSION, "rule": RULE, "constants": {"fold_n": K.FOLD_N, "n_folds_max": K.N_FOLDS,
                                                            "order_salt": ORDER_SALT, "taco": TC.policy()},
            "complete": w["complete"], "blocked_at_refcheck": w["blocked_at"] is not None,
            "n_eligible": len(order), "n_eligible_ok": len(w["ok"]), "n_refcheck_failed_walked": w["failed"],
            "pool_exhausted": w["exhausted"], "n_folds": ch["n_folds"], "fold_n": K.FOLD_N, "folds": ch["folds"],
            "sha256": {k: _sha_ids(v) for k, v in ch["folds"].items()}, "leftover": ch["leftover"],
            "lcb_normalised_sha256": leak_src, "refcheck_sha256": CM.sha_file(rcp) if rcp.exists() else None,
            "T_S_sha256": tm["sha256"]["T_S"], "taco_manifest_sha256": CM.sha_file(TC.MANIFEST),
            "tests_index_sha256": tm["source"]["tests_index"]["sha256"],
            "normalised_sha256": tm["source"]["normalised"]["sha256"], "mock": False,
            "note": "TACO ids only; LiveCodeBench rows entered the leak check as in-memory hashes (rse.taco.sets)."}


def check_manifest(m: dict, ts_ids=None) -> list:
    """Problems of a fold manifest: hashes, sizes, n_folds, disjointness of the folds and from T_S."""
    probs = []
    folds = m.get("folds") or {}
    if int(m.get("n_folds", -1)) != len(folds):
        probs.append(f"n_folds {m.get('n_folds')} != {len(folds)} folds")
    seen = set()
    for k, ids in folds.items():
        if _sha_ids(ids) != (m.get("sha256") or {}).get(k):
            probs.append(f"{k}: ids do not match the recorded sha256")
        if len(ids) != int(m.get("fold_n") or K.FOLD_N) or len(set(ids)) != len(ids):
            probs.append(f"{k}: {len(ids)} ids, expected {m.get('fold_n')} distinct")
        if seen & set(ids):
            probs.append(f"{k}: overlaps an earlier fold")
        seen |= set(ids)
        bad = [i for i in ids if not str(i).startswith("taco/")]
        if bad:
            probs.append(f"{k}: ids outside the taco/ namespace")
    if ts_ids is not None and seen & set(ts_ids):
        probs.append(f"{len(seen & set(ts_ids))} fold ids are T_S ids")
    if int(m.get("n_folds", 0)) > K.N_FOLDS:
        probs.append(f"n_folds {m.get('n_folds')} > {K.N_FOLDS}")
    return probs


def write(d: dict | None = None, path=None) -> dict:
    d = d or derive()
    if not d["complete"]:
        raise SystemExit("rse.rchain.taco_folds: the walk waits for the reference check (taco-folds refcheck)")
    if d["n_folds"] < 1:
        raise SystemExit(f"rse.rchain.taco_folds: only {d['n_eligible_ok']} reference-checked eligible problems: "
                         f"not one fold of {K.FOLD_N}")
    rc = load_refcheck()
    if rc is not None and rc.get("backend") == "fake":
        raise SystemExit("rse.rchain.taco_folds: the refcheck record comes from the fake grader (mock only): refused")
    p = Path(path) if path is not None else Path(K.CODE_FOLDS_MANIFEST)
    probs = check_manifest(d, _ts_manifest()["roles"]["T_S"])
    if probs:
        raise SystemExit(f"rse.rchain.taco_folds: the derived manifest does not check: {probs[:3]}")
    if p.exists():
        old = json.loads(p.read_text())
        if old.get("sha256") != d["sha256"]:
            raise SystemExit(f"{p} exists with different folds: refusing to overwrite")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1) + "\n")
    return d


def manifest(path=None) -> dict:
    """The fold manifest (checked; a mock manifest only with RSE_MOCK=1)."""
    p = Path(path) if path is not None else manifest_path()
    if not p.exists():
        raise SystemExit(f"{p} missing: scripts/rse/rchain_taco_folds.sh (server)")
    m = json.loads(p.read_text())
    if m.get("mock") and os.environ.get("RSE_MOCK") != "1":
        raise SystemExit("rse.rchain.taco_folds: the fold manifest is a synthetic mock manifest: refused outside "
                         "RSE_MOCK=1")
    probs = check_manifest(m)
    if probs:
        raise SystemExit(f"{p}: {probs[:3]}")
    return m


SAFE_KEYS = ("n_eligible", "n_eligible_ok", "n_folds", "fold_n", "folds", "sha256", "leftover", "lcb_normalised_sha256",
             "refcheck_sha256", "T_S_sha256", "taco_manifest_sha256", "tests_index_sha256", "normalised_sha256",
             "version", "rule", "constants", "pool_exhausted")


def verify(path=None, rederive: bool = True) -> dict:
    """Stored manifest checked; with rederive (real runs) the selection recomputed and compared field by field."""
    m = manifest(path)
    out = {"ok": True, "problems": [], "n_folds": m["n_folds"], "mock": bool(m.get("mock"))}
    if m.get("mock"):
        return out
    ts = _ts_manifest()
    out["problems"] += check_manifest(m, ts["roles"]["T_S"])
    if rederive:
        d = derive()
        for k in SAFE_KEYS:
            if d.get(k) != m.get(k):
                out["problems"].append(f"{k}: rederived value differs from the manifest")
    out["ok"] = not out["problems"]
    if not out["ok"]:
        raise SystemExit(f"rse.rchain.taco_folds: the fold manifest does not verify: {out['problems'][:5]}")
    return out


def fold(k: int, path=None) -> dict:
    m = manifest(path)
    name = f"G_{int(k)}"
    if name not in m["folds"]:
        raise SystemExit(f"rse.rchain.taco_folds: fold {name} does not exist (n_folds {m['n_folds']})")
    ids = sorted(m["folds"][name])
    return {"role": ROLE_PREFIX + name, "ids": ids, "sha256": _sha_ids(ids), "n": len(ids)}


# ---------------------------------------------------------------- items
def items_dir() -> Path:
    from rse.taco import config as TC
    return TC.items_dir()


def export_items(d=None, src=None, path=None) -> dict:
    """Stream the normalised TACO file once for the fold ids -> rchain_folds.jsonl + rchain_folds_manifest.json."""
    from rse.lcb import items as LI
    from rse.taco import config as TC
    from rse.taco import items as TI
    d = Path(d) if d is not None else items_dir()
    if LI.inside_data_tree(d):
        raise SystemExit(f"rse.rchain.taco_folds: refusing to write {d} inside data/")
    m = manifest(path)
    if m.get("mock"):
        raise SystemExit("rse.rchain.taco_folds: a mock manifest has no items")
    src = Path(src) if src is not None else TC.processed_dir() / TC.NORMALISED
    if TI._sha_file(src) != m["normalised_sha256"]:
        raise SystemExit(f"rse.rchain.taco_folds: {src} is not the normalised file the folds were made from")
    want = {i for ids in m["folds"].values() for i in ids}
    rows = TI._stream(want, src)
    miss = sorted(want - set(rows))
    if miss:
        raise SystemExit(f"rse.rchain.taco_folds: {len(miss)} fold ids are not in {src}")
    old = d / ITEMS_MANIFEST
    if old.exists():
        old.unlink()
    p = d / ITEMS_FILE
    TI._write(p, "".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in sorted(rows)))
    from rse.b32 import common as CM
    man = {"version": TI.PROMPT_VERSION, "file": ITEMS_FILE, "sha256": TI._sha_file(p), "n": len(rows),
           "folds_ids_sha256": dict(m["sha256"]), "source_sha256": m["normalised_sha256"],
           "tests_index_sha256": m["tests_index_sha256"], "fold_manifest_sha256": CM.sha_file(manifest_path())}
    TI._write(d / ITEMS_MANIFEST, json.dumps(man, indent=1))
    return man


def verify_items(d=None, path=None) -> dict:
    from rse.b32 import common as CM
    from rse.taco import items as TI
    d = Path(d) if d is not None else items_dir()
    m = manifest(path)
    mp = d / ITEMS_MANIFEST
    if not mp.exists():
        raise SystemExit(f"rse.rchain.taco_folds: {mp} missing (taco-folds export-items, a CPU step)")
    man = json.loads(mp.read_text())
    p = d / ITEMS_FILE
    bad = []
    if man.get("version") != TI.PROMPT_VERSION:
        bad.append("prompt version")
    if not p.exists() or TI._sha_file(p) != man.get("sha256"):
        bad.append("item file missing or changed")
    if man.get("folds_ids_sha256") != m["sha256"]:
        bad.append("exported for other folds")
    if man.get("fold_manifest_sha256") != CM.sha_file(manifest_path()):
        bad.append("exported against another fold manifest file")
    if bad:
        raise SystemExit(f"rse.rchain.taco_folds: {mp}: {bad}")
    return man


def load_fold_items(role: str, d=None, path=None) -> dict:
    k = fold_index(role)
    f = fold(k, path)
    d = Path(d) if d is not None else items_dir()
    verify_items(d, path)
    want = set(f["ids"])
    got = {}
    for line in (d / ITEMS_FILE).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] in want:
                got[r["id"]] = r
    if sorted(got) != f["ids"]:
        raise SystemExit(f"rse.rchain.taco_folds: the item file does not hold exactly the ids of {role}")
    return got


def fold_index(role: str) -> int:
    if not str(role).startswith(ROLE_PREFIX) or "+" in str(role):
        raise SystemExit(f"rse.rchain.taco_folds: role {role!r} is not a code gate fold ('{ROLE_PREFIX}G_<k>')")
    name = str(role)[len(ROLE_PREFIX):]
    if not name.startswith("G_") or not name[2:].isdigit() or int(name[2:]) < 1:
        raise SystemExit(f"rse.rchain.taco_folds: role {role!r} is not a code gate fold")
    return int(name[2:])


class FoldSource:
    """The rse.lcb.score item source of the code gate folds 'rchain_code:G_k': TACO items (LCB prompt), the LCB
    grader with the TACO tests index (hash-checked against the T_S manifest, which the folds share) and TACO
    metadata. Any other role is refused."""
    dataset = "taco_verified"

    def __init__(self, manifest_path=None, items_dir_=None):
        self.manifest_path = manifest_path
        self.items_dir = items_dir_

    def _manifest(self) -> dict:
        return manifest(self.manifest_path)

    def load_items(self, role: str) -> dict:
        return load_fold_items(role, self.items_dir, self.manifest_path)

    def make_grader(self, out):
        from rse.b32 import domain as BD
        from rse.taco import items as TI
        m = self._manifest()
        tm = BD.taco_manifest()
        if m.get("tests_index_sha256") != tm["source"]["tests_index"]["sha256"]:
            raise SystemExit("rse.rchain.taco_folds: the folds were made against another tests index than T_S")
        return TI.make_grader(False, out, manifest_path=BD.taco_manifest_path())

    def meta(self, ids: list, mock: bool = False) -> dict:
        m = self._manifest()
        if m.get("mock"):
            mm = m.get("mock_meta") or {}
            return {i: dict(mm[i]) for i in ids if i in mm}
        allowed = {i for f in m["folds"].values() for i in f}
        bad = [i for i in ids if i not in allowed]
        if bad:
            raise SystemExit(f"rse.rchain.taco_folds: {len(bad)} ids are not fold ids")
        try:
            rows = {}
            for k in range(1, int(m["n_folds"]) + 1):
                want = set(ids) & set(m["folds"][f"G_{k}"])
                if want:
                    rows.update({i: r for i, r in load_fold_items(f"{ROLE_PREFIX}G_{k}", self.items_dir,
                                                                  self.manifest_path).items() if i in want})
        except SystemExit:
            if mock:
                return {}
            raise
        return {i: {"difficulty": r["metadata"].get("difficulty"), "platform": r["metadata"].get("platform"),
                    "testtype": r["metadata"].get("testtype"),
                    "taco_label": (r["metadata"].get("taco") or {}).get("label")} for i, r in rows.items()}


# ---------------------------------------------------------------- mock
MOCK_DIFFICULTIES = ("medium", "medium_hard", "hard")


def write_mock_folds_manifest(path, n_folds: int = K.N_FOLDS, fold_n: int = K.FOLD_N) -> dict:
    """A synthetic fold manifest for laptop mock runs (ids taco/<platform>/<200000+k>, disjoint from the mock T_S
    ids taco/<platform>/<100000+k>), marked mock (refused outside RSE_MOCK=1)."""
    rows = {}
    for k in range(int(n_folds) * int(fold_n)):
        plat = ("atcoder", "codeforces")[k % 2]
        d = MOCK_DIFFICULTIES[(k // 2) % len(MOCK_DIFFICULTIES)]
        rows[f"taco/{plat}/{200000 + k}"] = {"difficulty": d, "platform": plat, "testtype": "stdin",
                                             "taco_label": d.upper()}
    order = sorted(rows, key=order_key)
    ch = chunk(order, fold_n, n_folds)
    fake = hashlib.sha256(b"rchain mock code folds").hexdigest()
    m = {"version": "mock", "mock": True, "rule": RULE, "n_eligible": len(rows), "n_eligible_ok": len(rows),
         "n_folds": ch["n_folds"], "fold_n": int(fold_n), "folds": ch["folds"],
         "sha256": {k: _sha_ids(v) for k, v in ch["folds"].items()}, "leftover": ch["leftover"],
         "lcb_normalised_sha256": fake, "refcheck_sha256": fake, "tests_index_sha256": fake,
         "normalised_sha256": fake, "mock_meta": rows,
         "counts": {"platform": dict(Counter(r["platform"] for r in rows.values()))}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(m, indent=1) + "\n")
    return m


# ---------------------------------------------------------------- CLI
def _stats(d: dict) -> dict:
    return {k: d.get(k) for k in ("complete", "n_eligible", "n_eligible_ok", "n_folds", "fold_n", "leftover",
                                  "pool_exhausted")} | {"sha256": {k: v[:16] for k, v in (d.get("sha256") or {}).items()}}


def _cmd(a) -> int:
    act = a.action
    if a.domain != "code":
        raise SystemExit("rse.rchain taco-folds: code domain only (math folds: rse/rchain/cli.py folds)")
    mock = bool(a.mock) or os.environ.get("RSE_MOCK") == "1"
    if act == "mock-manifest":
        if not mock:
            raise SystemExit("rse.rchain taco-folds mock-manifest: laptop only (--mock / RSE_MOCK=1)")
        if not a.out:
            raise SystemExit("rse.rchain taco-folds mock-manifest: --out PATH required")
        m = write_mock_folds_manifest(a.out, int(a.n_folds), int(a.fold_n))
        print(json.dumps(_stats(m)))
        return 0
    if act == "refcheck":
        r = refcheck_rounds(a.backend, mock, a.procs, a.max_rounds, a.batch)
        print(json.dumps(r))
        return 0 if r["complete"] else 3
    if act == "select":
        d = derive()
        print(json.dumps(_stats(d)))
        if not d["complete"]:
            return 3
        if a.write:
            write(d)
            print(json.dumps({"written": str(K.CODE_FOLDS_MANIFEST)}))
        return 0
    if act == "export-items":
        man = export_items()
        print(json.dumps({k: man[k] for k in ("file", "sha256", "n")}))
        return 0
    if act == "verify":
        r = verify(rederive=not mock)
        try:
            r["items"] = "verified" if mock else verify_items()["sha256"][:16]
        except SystemExit as e:
            r["items"] = str(e)
            r["ok"] = False
        print(json.dumps(r))
        return 0 if r["ok"] else 1
    raise SystemExit(f"rse.rchain taco-folds: unknown action {act!r}")


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("taco-folds", help="code gate folds: select | refcheck | export-items | verify | mock-manifest")
    p.add_argument("action", choices=("select", "refcheck", "export-items", "verify", "mock-manifest"))
    CL.add_common(p, chain=False)
    p.add_argument("--write", action="store_true", help="select: write rse/data/sets_rchain_code.json")
    p.add_argument("--backend", choices=("docker", "local", "fake"), default=None)
    p.add_argument("--procs", type=int, default=None)
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", default=None, help="mock-manifest: output path")
    p.add_argument("--n-folds", type=int, default=K.N_FOLDS)
    p.add_argument("--fold-n", type=int, default=K.FOLD_N)
    p.set_defaults(func=_cmd)
