"""Conformance tests for the LiveCodeBench v6 stage (research-plan/iter-2/plan-v3-livecodebench.md, revision v3.1)
written from the plan and the shared contract, not from either engineer's implementation, so they catch mismatches
between the data half (rse.lcb.config / sets / items / score) and the stage half (rse.lcb.build / stage), and any
violation of the plan.

Every test skips with a reason when the module or data file it needs does not exist yet. No GPU, no model server.

Names assumed beyond the written contract (the integrator should keep these aligned):
  rse.lcb.config   UNSEAL_ENV, processed_dir(), NORMALISED, MANIFEST, items_dir()
  manifest         rse/data/sets_lcb.json keys: roles{L_S,L_E}, sha256{L_S,L_E,L_T}, sealed{n,id_sha256,sha256},
                   rebalance (None or {reason,...}); SHA-256 of a role = sha256(json.dumps(sorted(ids))); per-id hash
                   of a sealed id = sha256(id)
  rse.lcb.sets     load("L_T") raises
  rse.lcb.build    require_ids_in(ids, allowed, what) raising LeakRefused (a SystemExit); material(sources, s_ids)
  rse.lcb.stage    LEVEL, FAMILY, ZEROS, CANDIDATES, ZERO_OF, RANDOM_OF, DEFAULT_COUNTS, counts(env), eval_layout(cnt,
                   first, block_n), check_layout(lay, selection, seed, block_n), readouts(cand, rand, ref, ids, cap, *,
                   sel, idx, margin[, level]), run_verdict(per), lock(...), hard_freeze(run_dir, mock, deps),
                   evaluate(run_dir, gpus, mock, deps), build(run_dir, mock, deps, ids_file=...), Paths(run).eval
  rse.i2.stage1    g1(readout, margin) -> {"verdict": pass|reject|unresolved}
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import importlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- helpers
def _imp(name: str):
    """Import or skip (the engineers are still writing: a missing or half-written module is a skip, not a failure)."""
    try:
        return importlib.import_module(name)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        pytest.skip(f"{name} not importable yet ({type(e).__name__}: {str(e)[:120]})")


def _need(mod, *names):
    miss = [n for n in names if not hasattr(mod, n)]
    if miss:
        pytest.skip(f"{mod.__name__} has no {', '.join(miss)} yet")
    return [getattr(mod, n) for n in names]


def _sha_ids(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def _id_hash(i) -> str:
    return hashlib.sha256(str(i).encode()).hexdigest()


def _manifest_path() -> Path:
    try:
        L = importlib.import_module("rse.lcb.config")
        p = Path(getattr(L, "MANIFEST"))
    except (Exception, SystemExit):  # noqa: BLE001
        p = REPO / "rse" / "data" / "sets_lcb.json"
    return p


def _manifest() -> dict:
    p = _manifest_path()
    if not p.exists():
        pytest.skip(f"{p} not written yet (step A)")
    try:
        return json.loads(p.read_text())
    except ValueError as e:
        pytest.skip(f"{p} is half-written ({e})")


def _processed_rows() -> list:
    try:
        L = importlib.import_module("rse.lcb.config")
        p = Path(L.processed_dir()) / L.NORMALISED
    except (Exception, SystemExit):  # noqa: BLE001
        p = REPO / "data" / "processed" / "lcb_v6.jsonl"
    if not p.exists():
        pytest.skip(f"{p} not written yet")
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if not rows:
        pytest.skip(f"{p} is empty")
    return rows


def _roles_of_rows() -> tuple[dict, dict]:
    """(manifest, {id: role}) over every normalised problem; L_T found by its per-id hash (the sealed id file is not
    read)."""
    m = _manifest()
    rows = _processed_rows()
    s, e = set(m["roles"]["L_S"]), set(m["roles"]["L_E"])
    th = set(m["sealed"]["id_sha256"])
    role = {}
    for r in rows:
        i = r["id"]
        got = [n for n, ok in (("L_S", i in s), ("L_E", i in e), ("L_T", _id_hash(i) in th)) if ok]
        assert len(got) <= 1, f"{i} is in several roles {got}"
        role[i] = got[0] if got else None
    return m, {"rows": rows, "role": role}


# ---------------------------------------------------------------- (1) config
def test_config_constants_exact():
    L = _imp("rse.lcb.config")
    want = {"ROLES": ("L_S", "L_E"), "TEST_ROLE": "L_T", "CAP_80K": 81920, "SEED": 42,
            "BLOCK_N": 2, "SELECTION_BLOCKS": [0, 1], "COMPARISON_FIRST_BLOCK": 2, "DATASET": "lcb_v6"}
    for k, v in want.items():
        assert hasattr(L, k), f"rse.lcb.config.{k} missing"
        got = getattr(L, k)
        assert got == v and type(got) is type(v), f"rse.lcb.config.{k} = {got!r}, contract says {v!r}"
    assert L.COMPARISON_FIRST_BLOCK > max(L.SELECTION_BLOCKS)
    # plan v3.1: ONE cap (80k) for health / selection and evaluation; the old two-cap constants must be gone
    for old in ("CAP_64K", "CAP_120K"):
        assert not hasattr(L, old), f"rse.lcb.config.{old} still defined: v3.1 has the single cap CAP_80K"


def test_stage_fallback_config_matches_contract():
    """The stage half's mock fallback must not drift from the data half's constants."""
    S = _imp("rse.lcb.stage")
    L = _imp("rse.lcb.config")
    fb = getattr(S, "FALLBACK_CONFIG", None)
    if fb is None:
        pytest.skip("rse.lcb.stage has no FALLBACK_CONFIG")
    for k, v in fb.items():
        assert getattr(L, k) == v, f"stage FALLBACK_CONFIG[{k}] = {v!r} but rse.lcb.config.{k} = {getattr(L, k)!r}"


# ---------------------------------------------------------------- (2) sets
def test_sets_disjoint_and_not_sealed():
    m = _manifest()
    s, e = m["roles"]["L_S"], m["roles"]["L_E"]
    assert len(set(s)) == len(s) and len(set(e)) == len(e), "duplicate id within a role"
    assert not set(s) & set(e), f"L_S and L_E share {sorted(set(s) & set(e))[:5]}"
    sealed = set(m["sealed"]["id_sha256"])
    leak = [i for i in list(s) + list(e) if _id_hash(i) in sealed]
    assert not leak, f"ids of L_S / L_E hash into the sealed L_T list: {leak[:5]}"
    assert m.get("dataset", "lcb_v6") == "lcb_v6"


def test_sets_L_S_size_or_recorded_rebalance():
    m = _manifest()
    n = len(m["roles"]["L_S"])
    if n != 300:
        rb = m.get("rebalance")
        assert rb, f"|L_S| = {n} != 300 and the manifest records no rebalance"
        assert str(rb.get("reason") or "").strip(), "the rebalance record has no reason"


def test_sets_sha256_recompute():
    m = _manifest()
    for r in ("L_S", "L_E"):
        assert m["sha256"][r] == _sha_ids(m["roles"][r]), f"manifest sha256[{r}] does not match its ids"
    _, d = _roles_of_rows()
    t_ids = [i for i, r in d["role"].items() if r == "L_T"]
    want = m["sealed"].get("sha256") or m["sha256"].get("L_T")
    assert want == _sha_ids(t_ids), "sealed L_T sha256 does not match the ids whose hashes are sealed"
    assert len(t_ids) == len(m["sealed"]["id_sha256"]), "some sealed hashes match no normalised problem"
    if "n" in m["sealed"]:
        assert m["sealed"]["n"] == len(t_ids)


N_ERRATA = 17      # problems listed in LiveCodeBench ERRATA.md (pinned commit 28fef95e): in no role, L_T included


def test_sets_errata_in_no_role_others_in_exactly_one():
    m, d = _roles_of_rows()
    rows, role = d["rows"], d["role"]
    errata = {r["id"] for r in rows if (r.get("metadata") or {}).get("errata")}
    assert len(errata) == N_ERRATA, f"{len(errata)} normalised problems flagged errata, want {N_ERRATA}"
    ex = m.get("excluded") or {}
    assert sorted(ex.get("ids", [])) == sorted(errata), "manifest excluded ids != the problems flagged errata"
    if "n" in ex:
        assert ex["n"] == N_ERRATA
    in_role = sorted(i for i in errata if role[i] is not None)
    assert not in_role, f"ERRATA problems in a role: {[(i, role[i]) for i in in_role[:5]]}"
    unassigned = [i for i, r in role.items() if r is None and i not in errata]
    assert not unassigned, f"{len(unassigned)} non-ERRATA problems belong to no role (e.g. {unassigned[:3]})"


def test_sets_contests_and_test_cut():
    m, d = _roles_of_rows()
    rows, role = d["rows"], d["role"]
    errata = {r["id"] for r in rows if (r.get("metadata") or {}).get("errata")}
    unassigned = [i for i, r in role.items() if r is None and i not in errata]
    assert not unassigned, f"{len(unassigned)} non-ERRATA problems belong to no role (e.g. {unassigned[:3]})"
    assert all(role[i] is None for i in errata), "an ERRATA problem is in a role"
    by_contest = {}
    for r in rows:
        if r["id"] in errata:
            continue
        by_contest.setdefault(str(r["metadata"]["contest_id"]), set()).add(role[r["id"]])
    split = {c: sorted(x) for c, x in by_contest.items() if len(x) != 1}
    assert not split, f"contests split over roles: {dict(list(split.items())[:5])}"
    day = {r["id"]: str(r["metadata"]["contest_date"])[:10] for r in rows}
    t = [i for i in role if role[i] == "L_T"]
    o = [i for i in role if role[i] in ("L_S", "L_E")]
    assert len(t) >= 455, f"|L_T| = {len(t)} < 455"
    assert min(day[i] for i in t) >= max(day[i] for i in o), (
        f"L_T is not the newest block: oldest L_T date {min(day[i] for i in t)} < newest L_S/L_E date "
        f"{max(day[i] for i in o)}")


def test_sets_load_contract():
    LS = _imp("rse.lcb.sets")
    (load,) = _need(LS, "load")
    m = _manifest()
    for r in ("L_S", "L_E"):
        got = load(r)
        assert set(got) >= {"ids", "sha256"}
        assert sorted(got["ids"]) == sorted(m["roles"][r]) and got["sha256"] == _sha_ids(got["ids"])
    with pytest.raises((Exception, SystemExit)):
        load("L_T")


# ---------------------------------------------------------------- (3) items
PRIVATE_KEY_RE = re.compile(r'["\'](private_test_cases|private_tests|private_test|hidden_tests|hidden_test_cases)'
                            r'["\']\s*:')
B64_RE = re.compile(r"[A-Za-z0-9+/]{1024,}={0,2}")


def _looks_b64(s: str) -> bool:
    if not (re.search(r"[A-Z]", s) and re.search(r"[a-z]", s) and re.search(r"[0-9]", s) and re.search(r"[+/]", s)):
        return False
    try:
        base64.b64decode(s[: len(s) // 4 * 4], validate=True)
        return True
    except Exception:  # noqa: BLE001
        return False


def _scan_text(txt: str, where: str) -> list:
    bad = [f"{where}: key {m.group(1)!r}" for m in PRIVATE_KEY_RE.finditer(txt)][:3]
    bad += [f"{where}: base64-like blob of {len(m.group(0))} chars" for m in B64_RE.finditer(txt)
            if _looks_b64(m.group(0))][:3]
    return bad


def _items_dir() -> Path:
    L = _imp("rse.lcb.config")
    if not hasattr(L, "items_dir"):
        pytest.skip("rse.lcb.config.items_dir missing")
    p = Path(L.items_dir())
    if not p.exists() or not any(p.rglob("*")):
        pytest.skip(f"item export {p} not written yet")
    return p


def test_item_files_carry_no_hidden_tests():
    p = _items_dir()
    bad = []
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        raw = f.read_bytes()
        if f.suffix == ".gz":
            raw = gzip.decompress(raw)
        bad += _scan_text(raw.decode("utf-8", "replace"), str(f.relative_to(p)))
    assert not bad, "hidden-test content in the exported items:\n" + "\n".join(bad[:10])


def test_normalised_file_carries_no_hidden_tests():
    rows = _processed_rows()
    bad = []
    for r in rows:
        bad += _scan_text(json.dumps(r), r["id"])
        if len(bad) > 10:
            break
    assert not bad, "hidden-test content in the normalised file:\n" + "\n".join(bad[:10])


def _walk_keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk_keys(v)


def test_items_rows_shape_and_no_hidden():
    LI = _imp("rse.lcb.items")
    (load,) = _need(LI, "load")
    d = _items_dir()
    sets = importlib.import_module("rse.lcb.sets") if importlib.util.find_spec("rse.lcb.sets") else None
    for role in ("L_S", "L_E"):
        rows = load(role, items_dir=d)
        assert rows, f"no {role} items"
        if sets is not None and _manifest_path().exists():
            assert sorted(rows) == sorted(sets.load(role)["ids"]), f"{role} items != the {role} id list"
        for i, r in rows.items():
            assert r["id"] == i
            assert {"id", "prompt", "messages", "metadata"} <= set(r)
            assert {"platform", "difficulty", "contest_id", "contest_date", "starter_code", "public_tests"} <= set(
                r["metadata"]), f"{i}: metadata keys {sorted(r['metadata'])}"
            keys = {str(k).lower() for k in _walk_keys(r)}
            hidden = {k for k in keys if ("private" in k or "hidden" in k) and "chars" not in k}
            assert not hidden, f"{i}: hidden-test fields {sorted(hidden)}"
            roles = [msg["role"] for msg in r["messages"]]
            assert roles and roles[0] == "system" and roles[-1] == "user" and "assistant" not in roles, (
                f"{i}: message roles {roles} (want system, then user)")
            assert set(roles[1:]) == {"user"}, f"{i}: message roles {roles}"


def test_items_L_T_refused_without_unseal(monkeypatch, tmp_path):
    LI = _imp("rse.lcb.items")
    L = _imp("rse.lcb.config")
    (load,) = _need(LI, "load")
    env = getattr(L, "UNSEAL_ENV", None)
    if env:
        monkeypatch.delenv(env, raising=False)
    with pytest.raises((Exception, SystemExit)) as ei:
        load("L_T")
    msg = str(ei.value).lower()
    assert isinstance(ei.value, PermissionError) or any(w in msg for w in ("seal", "l_t", "test", "permission")), (
        f"L_T was refused for another reason: {ei.value!r}")
    if env:   # the env switch alone (no sealed gate record) is not the unseal path
        monkeypatch.setenv(env, "1")
        with pytest.raises((Exception, SystemExit)):
            load("L_T")


# ---------------------------------------------------------------- (4) seeds
def _sample_seed(seed, j, n):
    return int(seed) + 1000 * (int(j) // int(n)) + int(j) % int(n)


def _layout_cases(S):
    cases = [{}]
    for c in ({"cand_samples": 4, "random_samples": 4, "ref_samples": 8},
              {"cand_samples": 8, "random_samples": 8, "ref_samples": 24}):
        cases.append({"RSE_LCB_COUNTS": json.dumps(c)})
    out = []
    for env in cases:
        try:
            out.append(S.counts(env))
        except SystemExit:
            pass
    return out


def test_seed_layout_rules():
    L = _imp("rse.lcb.config")
    S = _imp("rse.lcb.stage")
    counts, eval_layout, ZEROS, CANDS, ZERO_OF, RANDOM_OF = _need(
        S, "counts", "eval_layout", "ZEROS", "CANDIDATES", "ZERO_OF", "RANDOM_OF")
    assert L.SELECTION_BLOCKS == [0, 1]
    sel_seeds = {_sample_seed(L.SEED, L.BLOCK_N * b + k, L.BLOCK_N) for b in L.SELECTION_BLOCKS
                 for k in range(L.BLOCK_N)}
    cases = _layout_cases(S)
    assert cases, "no sample-count configuration is accepted"
    for cnt in cases:
        lay = eval_layout(cnt, L.COMPARISON_FIRST_BLOCK, L.BLOCK_N)
        for n, bl in lay.items():
            assert bl and min(bl) >= 2, f"{n} uses blocks {bl}: comparison blocks must start at >= 2"
            seeds = {_sample_seed(L.SEED, L.BLOCK_N * b + k, L.BLOCK_N) for b in bl for k in range(L.BLOCK_N)}
            assert not seeds & sel_seeds, f"{n} re-draws a selection sample seed"
        zs = [{_sample_seed(L.SEED, L.BLOCK_N * b + k, L.BLOCK_N) for b in lay[z] for k in range(L.BLOCK_N)}
              for z in ZEROS]
        for a in range(len(zs)):
            for b in range(a + 1, len(zs)):
                assert not zs[a] & zs[b], f"zero adapters {ZEROS[a]} and {ZEROS[b]} share a sample seed"
        for c in CANDS:
            assert lay[RANDOM_OF[c]] == lay[c], f"{c} and its matched random use different blocks"
            assert set(lay[c]) <= set(lay[ZERO_OF[c]]), f"{c} does not share its zero adapter's blocks"
            assert len(lay[c]) * L.BLOCK_N == cnt["cand_samples"]
        assert sum(len(lay[z]) for z in ZEROS) * L.BLOCK_N == cnt["ref_samples"]


def test_seed_layout_check_refuses_selection_blocks():
    L = _imp("rse.lcb.config")
    S = _imp("rse.lcb.stage")
    counts, eval_layout, check_layout = _need(S, "counts", "eval_layout", "check_layout")
    sel = {"seed": L.SEED, "blocks": list(L.SELECTION_BLOCKS), "block_n": L.BLOCK_N}
    cnt = counts({})
    check_layout(eval_layout(cnt, L.COMPARISON_FIRST_BLOCK, L.BLOCK_N), sel, L.SEED, L.BLOCK_N)
    for first in (0, 1):
        with pytest.raises(SystemExit):
            check_layout(eval_layout(cnt, first, L.BLOCK_N), sel, L.SEED, L.BLOCK_N)


def test_evaluate_uses_contract_first_block():
    """The evaluation stage reads its first comparison block from the contract constant, not a literal."""
    S = _imp("rse.lcb.stage")
    (evaluate,) = _need(S, "evaluate")
    import inspect
    src = inspect.getsource(evaluate)
    assert "COMPARISON_FIRST_BLOCK" in src, "evaluate() does not take its first block from COMPARISON_FIRST_BLOCK"


# ---------------------------------------------------------------- (5) outcome classification
def test_outcome_truncation_beats_grade():
    O = _imp("rse.i2.outcomes")
    L = _imp("rse.lcb.config")
    for cap in (L.PREFIX_CAPS[-1], L.CAP_80K):
        assert O.outcome({"finish": "length", "n_tok": cap, "correct": 1}, cap) == "T"
        assert O.outcome({"finish": "abort", "n_tok": 10, "correct": 1}, cap) == "T"
        assert O.outcome({"finish": None, "n_tok": 10, "correct": 1}, cap) == "T"
        assert O.outcome({"finish": "stop", "n_tok": cap + 1, "correct": 1}, cap) == "T"
        assert O.outcome({"finish": "stop", "n_tok": cap, "correct": 1}, cap) == "C"
        assert O.outcome({"finish": "stop", "n_tok": cap, "correct": 0}, cap) == "W"
    # an 80k sample past the 64k prefix is C at 80k and T at the 64k prefix readout (descriptive only)
    assert L.PREFIX_CAPS[-1] == 65536 and max(L.PREFIX_CAPS) < L.CAP_80K
    s = {"finish": "stop", "n_tok": L.PREFIX_CAPS[-1] + 5, "correct": 1}
    assert O.outcome(s, L.CAP_80K) == "C" and O.outcome(s, L.PREFIX_CAPS[-1]) == "T"


def test_records_counts_use_the_rule():
    O = _imp("rse.i2.outcomes")
    r = O.Records("eval", "x", seed=42, block_n=2)
    r.add("i", [{"j": 4, "finish": "length", "n_tok": 9, "correct": 1},
                {"j": 5, "finish": "stop", "n_tok": 200, "correct": 1},
                {"j": 6, "finish": "stop", "n_tok": 200, "correct": 0},
                {"j": 7, "finish": "stop", "n_tok": 101, "correct": 1}], "t")
    assert r.counts(["i"], 100).tolist() == [[0, 0, 4]]
    assert r.counts(["i"], 200).tolist() == [[2, 1, 1]]


# ---------------------------------------------------------------- (6) build leak guard
def test_build_refuses_L_E_id():
    B = _imp("rse.lcb.build")
    (req,) = _need(B, "require_ids_in")
    with pytest.raises(SystemExit):
        req(["lcb/S1", "lcb/E1"], ["lcb/S1", "lcb/S2"], "test")
    req(["lcb/S1"], ["lcb/S1", "lcb/S2"], "test")
    if hasattr(B, "material"):
        O = _imp("rse.i2.outcomes")
        r = O.Records("health", "zero", seed=42, block_n=2)
        r.add("lcb/E1", [{"j": 0, "finish": "stop", "n_tok": 10, "correct": 1}], "health")
        with pytest.raises(SystemExit):
            B.material([("health", r)], ["lcb/S1"])


def test_build_refuses_real_L_E_id():
    B = _imp("rse.lcb.build")
    (req,) = _need(B, "require_ids_in")
    m = _manifest()
    with pytest.raises(SystemExit):
        req([m["roles"]["L_E"][0]], m["roles"]["L_S"], "test")


class _NoDeps:
    source = "test"                       # the data-layer tag only (rse.lcb.stage.items_check reads it); no data

    def __getattr__(self, k):
        raise AssertionError(f"deps.{k} was touched")


class _SDeps:
    source = "test"

    def sets_load(self, role):
        if role != "L_S":
            raise AssertionError(f"the build read role {role}")
        return {"ids": ["lcb/S1", "lcb/S2"], "sha256": _sha_ids(["lcb/S1", "lcb/S2"])}

    def c(self, k):
        return {"SEED": 42, "BLOCK_N": 2, "CAP_80K": 81920}[k]


def test_stage_build_refuses_L_E_ids_file(monkeypatch, tmp_path):
    S = _imp("rse.lcb.stage")
    build, _ = _need(S, "build", "lock")
    monkeypatch.setattr(S, "lock", lambda *a, **k: {})
    for name in ("require_health_gate", "require_hard_check"):        # the build preconditions (tested elsewhere)
        if hasattr(S, name):
            monkeypatch.setattr(S, name, lambda *a, **k: {})
    f = tmp_path / "ids.json"
    f.write_text(json.dumps(["lcb/S1", "lcb/E7"]))
    with pytest.raises(SystemExit) as ei:
        build(tmp_path / "run", True, _SDeps(), ids_file=f, hl=object())
    assert "lcb/E7" in str(ei.value) or "L_S" in str(ei.value)


# ---------------------------------------------------------------- (7) gate
CAP = 81920
SEL = {"seed": 42, "blocks": [0, 1], "block_n": 2}


def _mk(stage, model, per_item: dict, blocks) -> object:
    """per_item: {item: "CCWT..."} assigned to the blocks' sample indices in order."""
    O = importlib.import_module("rse.i2.outcomes")
    js = [2 * b + k for b in blocks for k in range(2)]
    r = O.Records(stage, model, seed=42, block_n=2)
    for i, s in per_item.items():
        assert len(s) == len(js), (i, s, js)
        r.add(i, [{"j": j, "finish": "length" if o == "T" else "stop", "n_tok": CAP if o == "T" else 3000,
                   "correct": 1 if o in "CT" else 0} for j, o in zip(js, s)], model)
    return r


class _Gate:
    def __init__(self):
        self.S = _imp("rse.lcb.stage")
        self.O = _imp("rse.i2.outcomes")
        self.ST = _imp("rse.i2.stage1")
        _need(self.S, "readouts", "LEVEL", "eval_layout", "counts", "RANDOM_OF", "ZERO_OF")
        _need(self.ST, "g1")
        self.lay = self.S.eval_layout(self.S.counts({}), 2, 2)
        self.margin = float(getattr(self.S, "DEFAULT_COUNTS", {}).get("ni_margin_points", 3.0))

    def recs(self, ref: dict, cand: dict | None, rand: dict | None):
        lay = self.lay
        zt, zc = {i: s[:len(s) // 2] for i, s in ref.items()}, {i: s[len(s) // 2:] for i, s in ref.items()}
        R = _mk("eval", "zT", zt, lay["zT"]).merged(_mk("eval", "zC", zc, lay["zC"]), "ref")
        c = _mk("eval", "T1", cand, lay["T1"]) if cand is not None else None
        r = _mk("eval", "R-T1", rand, lay[self.S.RANDOM_OF["T1"]]) if rand is not None else None
        sel = _mk("health", "zero", {i: "WWWW" for i in ref}, [0, 1])
        return c, r, R, sel

    def readout(self, ref, cand, rand, level=None):
        c, r, R, sel = self.recs(ref, cand, rand)
        ids = sorted(ref)
        idx = self.O.item_index(len(ids), 2000, seed=2030)
        kw = {} if level is None else {"level": level}
        return self.S.readouts(c, r, R, ids, CAP, sel=sel, idx=idx, margin=self.margin, **kw)

    def verdict(self, ref, cand, rand, level=None):
        return self.ST.g1(self.readout(ref, cand, rand, level), self.margin)["verdict"]


def _ids(n):
    return [f"lcb/h{k:04d}" for k in range(n)]


def test_gate_level_is_bonferroni():
    S = _imp("rse.lcb.stage")
    (level,) = _need(S, "LEVEL")
    assert abs(level - 0.975) < 1e-12, f"G1 level {level}, plan v3.1 says one-sided 97.5% (Bonferroni over 2)"
    if hasattr(S, "FAMILY"):
        assert S.FAMILY == 2


def test_gate_clear_W_to_C_gain_passes():
    g = _Gate()
    ids = _ids(120)
    ref = {i: "CCCCWWWW" * 2 for i in ids}
    cand = {i: "CCCCCCCW" for i in ids}
    rand = {i: "CCCCWWWW" for i in ids}
    rd = g.readout(ref, cand, rand)
    assert "97.5" in str(rd.get("level", "97.5")), rd.get("level")
    assert g.verdict(ref, cand, rand) == "pass"


def test_gate_pure_T_to_C_shift_does_not_pass():
    g = _Gate()
    ids = _ids(120)
    ref = {i: "CCCCWWTT" * 2 for i in ids}         # C 50, W 25, T 25
    cand = {i: "CCCCCCWW" for i in ids}            # C 75, W 25, T 0: every gain is a rescued truncation
    rand = {i: "CCCCWWTT" for i in ids}
    rd = g.readout(ref, cand, rand)
    assert rd["L"]["point"] <= 1e-9 and rd["L"]["lo"] <= 0
    assert g.verdict(ref, cand, rand) != "pass"


def test_gate_95_but_not_975_is_not_a_pass():
    g = _Gate()
    ids = _ids(100)
    ref = {i: "CCCCWWWW" * 2 for i in ids}
    rand = {i: "CCCCWWWW" for i in ids}
    found = None
    for b in (20, 25, 30):
        for a in range(b, b + 30):
            cand = {i: ("CCCCCCCC" if k < a else "WWWWWWWW" if k < a + b else "CCCCWWWW") for k, i in enumerate(ids)}
            r95 = g.readout(ref, cand, rand, level=0.95)
            r975 = g.readout(ref, cand, rand, level=0.975)
            if (g.ST.g1(r95, g.margin)["verdict"] == "pass" and min(r975["L"]["lo"], r975["vs_random_dC"]["lo"]) <= 0):
                found = cand
                break
        if found:
            break
    assert found is not None, "could not build a 95%-but-not-97.5% case (bootstrap levels look identical)"
    assert g.verdict(ref, found, rand) != "pass", "a gain significant only at 95% passed: Bonferroni not applied"


def test_gate_pass_checked_before_reject():
    g = _Gate()
    ids = _ids(600)
    ref = {i: "CCCCWWWW" * 2 for i in ids}
    rand = {i: "CCCCWWWW" for i in ids}
    cand = {i: ("CCCCCWWW" if k % 6 == 0 else "CCCCWWWW") for k, i in enumerate(ids)}   # dC ~ +2.1 points
    rd = g.readout(ref, cand, rand)
    assert rd["L"]["lo"] > 0 and rd["dC"]["hi"] < 5, (rd["L"], rd["dC"])
    assert g.verdict(ref, cand, rand) == "pass"


def test_gate_unusable_adapter_is_zero_edit():
    g = _Gate()
    ids = _ids(80)
    ref = {i: "CCCCWWWT" * 2 for i in ids}
    rand = {i: "CCCCCCWW" for i in ids}
    rd = g.readout(ref, None, rand)
    assert abs(rd["dC"]["point"]) < 1e-9 and abs(rd["dW"]["point"]) < 1e-9 and abs(rd["dT"]["point"]) < 1e-9
    assert abs(rd["L"]["point"] + rd["T_ref"]["point"]) < 1e-6
    assert g.verdict(ref, None, rand) != "pass"
    # an unusable matched random is the zero edit too: candidate vs random = candidate vs reference
    cand = {i: "CCCCCCCW" for i in ids}
    rd2 = g.readout(ref, cand, None)
    assert abs(rd2["vs_random_dC"]["point"] - rd2["dC"]["point"]) < 1e-6
    S = g.S
    if hasattr(S, "run_verdict"):
        assert S.run_verdict({"T1": {"verdict": "reject"}, "C1": {"verdict": "pass"}})["verdict"] == "pass"
        assert S.run_verdict({"T1": {"verdict": "reject"}, "C1": {"verdict": "unresolved"}})["verdict"] == "unresolved"
        assert S.run_verdict({"T1": {"verdict": "reject"}, "C1": {"verdict": "reject"}})["verdict"] == "reject"


def test_gate_refuses_selection_sample_reuse():
    """A comparison sample with a selection seed (blocks 0-1) is refused by the readout."""
    g = _Gate()
    ids = _ids(10)
    ref = {i: "CCCCWWWW" * 2 for i in ids}
    c, r, R, _ = g.recs(ref, {i: "CCCCWWWW" for i in ids}, {i: "CCCCWWWW" for i in ids})
    bad_sel = _mk("health", "zero", {i: "WWWW" for i in ids}, [g.lay["T1"][0], g.lay["T1"][1]])
    with pytest.raises(SystemExit):
        g.S.readouts(c, r, R, ids, CAP, sel=bad_sel, idx=g.O.item_index(len(ids), 50, seed=1), margin=g.margin)


# ---------------------------------------------------------------- (8) hard-set freeze vs evaluation order
def test_hard_freeze_refused_after_eval_started(monkeypatch, tmp_path):
    S = _imp("rse.lcb.stage")
    hard_freeze, Paths, _ = _need(S, "hard_freeze", "Paths", "lock")
    monkeypatch.setattr(S, "lock", lambda *a, **k: {})
    run = tmp_path / "run"
    P = Paths(run)
    Path(P.eval).mkdir(parents=True)
    (Path(P.eval) / "stage.json").write_text(json.dumps({"spec": {"adapters": []}}))
    with pytest.raises(SystemExit) as ei:
        hard_freeze(run, True, _NoDeps())
    assert "eval" in str(ei.value).lower()


def test_evaluate_refused_before_freeze(monkeypatch, tmp_path):
    S = _imp("rse.lcb.stage")
    evaluate, _ = _need(S, "evaluate", "lock")
    monkeypatch.setattr(S, "lock", lambda *a, **k: {})
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(SystemExit) as ei:
        evaluate(run, [0], True, _NoDeps())
    assert "freeze" in str(ei.value).lower() or "frozen" in str(ei.value).lower()
