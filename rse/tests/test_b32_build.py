"""b32 construction (rse/b32/build.py; the BuildProfile hook of rse/lcb/build.py): the C1 thinking-prefix region rule
(span, usable, mixed with T negatives, R_i, the encoded region and its refusals), the T1 pick seed and answer rule,
the TooFewMixed stop (CLI exit 7) before any token load or run-lock change, the S-only leak guards, s_extra layout,
the tiny-model C1 numbers on thinking-region texts, the unchanged default lcb profile, and a mock build with the b32
profile. The health / lock / domain layer is replaced by small fakes."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.b32 import build as BB  # noqa: E402
from rse.b32 import config as K  # noqa: E402
from rse.i2 import outcomes as O  # noqa: E402
from rse.i2 import train as TR  # noqa: E402
from rse.lcb import build as LB  # noqa: E402
from rse.tests import test_lcb_stage as TL  # noqa: E402  (StubTok, _tiny, StubStore, Wk)


@pytest.fixture(autouse=True)
def _mock_taco(tmp_path_factory, monkeypatch):
    """rse/data/sets_taco.json exists only on the server: the code domain's T_S comes from a synthetic mock manifest
    (rse.b32.domain.write_mock_taco_manifest), honoured only with RSE_MOCK=1."""
    from rse.b32 import domain as _D
    p = tmp_path_factory.getbasetemp() / "mock_sets_taco.json"
    if not p.exists():
        _D.write_mock_taco_manifest(p)
    monkeypatch.setenv("RSE_MOCK", "1")
    monkeypatch.setenv(_D.MOCK_TACO_MANIFEST_ENV, str(p))

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch missing")
ANSWER = [20, 21, 22, 23, 24]
M = BB.C1_END_MARGIN           # the 512-token end margin: test spans are written as "region length + M"


# ---------------------------------------------------------------- material helpers
def _ms(o, te, n, j=0, src="health"):
    ok = o in ("C", "W") and te is not None and n - te >= 2
    return {"src": src, "j": j, "o": o, "te": te, "n_tok": n, "answer_ok": ok}


def _comp(o, n_think, close=True, n_answer=5, salt=0):
    """(completion ids, think_end) of one synthetic sample (salt varies the thinking tokens between samples)."""
    think = [10 + (k * 7 + salt * (k % 5 + 1)) % 40 for k in range(n_think)]
    if o == "T" and not close:
        return think, None
    comp = think + ([2] if close else []) + ANSWER[:n_answer]
    if o in ("C", "W"):
        comp = comp + [1]
    return comp, (n_think + 1 if close else None)


def _records(spec: dict, j0=0, stage="health:x", tag="zero"):
    """Records + token map from {item: [(o, n_think, close), ...]}."""
    rec = O.Records(stage, tag, seed=42, block_n=2)
    toks = {}
    for i, lst in spec.items():
        ss = []
        for k, (o, n_think, close) in enumerate(lst):
            j = j0 + k
            comp, te = _comp(o, n_think, close, salt=3 * j + (o != "C") + len(i))
            toks[(i, j)] = comp
            ss.append({"j": j, "finish": "length" if o == "T" else "stop", "n_tok": len(comp),
                       "correct": None if o == "T" else int(o == "C"), "think_end": te})
        rec.add(i, ss, tag)
    return rec, toks


# ---------------------------------------------------------------- span / mixed / R_i
def test_c1_span_cases():
    assert BB.c1_span(_ms("C", 301, 400)) == 300                    # closed: tokens before '</think>'
    assert BB.c1_span(_ms("W", 1001, 1200)) == 1000
    assert BB.c1_span(_ms("T", None, K.CAP)) == K.CAP                # cut inside the thinking: every token
    assert BB.c1_span(_ms("T", 1000, K.CAP)) == 999                  # cut after '</think>'
    assert BB.c1_span(_ms("C", None, 500)) == 499                    # stopped without '</think>': stop excluded
    assert BB.c1_span(_ms("W", None, 500)) == 499


def _mm(o, te, n, j=0):
    """_ms with every span moved up by the end margin M (a K.CAP cut stays at K.CAP)."""
    return _ms(o, None if te is None else te + M, n if n == K.CAP else n + M, j)


def _mixed_mat():
    return {
        "a": [_mm("C", 301, 400, 0), _mm("T", None, K.CAP, 1)],                       # C + T only: mixed
        "b": [_mm("C", 301, 400, 0), _mm("W", 101, 200, 1)],                          # W span 100 + M < 256 + M
        "c": [_mm("C", 101, 200, 0), _mm("T", None, K.CAP, 1)],                       # C span 100 + M < 256 + M
        "d": [_mm("C", 9001, 9100, 0), _mm("T", None, K.CAP, 1), _mm("W", 10001, 10100, 2)],
        "e": [_mm("C", 301, 400, j) for j in range(4)],
        "f": [_mm("T", None, K.CAP, j) for j in range(4)],
        "g": [_mm("C", 301, 400, 0), _mm("W", 501, 600, 1), _mm("T", 701, K.CAP, 2), _mm("T", None, 255, 3)],
    }


def test_mixed_rule_counts_truncated_negatives():
    mat = _mixed_mat()
    pairs = {p["id"]: p for p in BB.c1_pairs(mat)}
    assert sorted(pairs) == ["a", "d", "g"]
    assert pairs["a"]["W"] == [("health", 1)] and pairs["a"]["neg_outcomes"] == {"W": 0, "T": 1}
    assert pairs["a"]["R"] == 300
    assert pairs["d"]["R"] == BB.C1_REGION_MAX and pairs["d"]["neg_outcomes"] == {"W": 1, "T": 1}
    # g: the T with span 255 + M is not usable (not a negative, not in R_i); R_i = the shortest usable span - M
    assert pairs["g"]["W"] == [("health", 1), ("health", 2)] and pairs["g"]["R"] == 300
    assert BB.mixed_count(mat) == 3
    # the lcb rule (answer-region W only) misses a (its only negative is truncated) and keeps b (a short W)
    assert [p["id"] for p in LB.c1_pairs(mat)] == ["b", "d", "g"]


def test_c1_end_margin_rule_and_region_record(monkeypatch):
    """Audit b32 #2: usable iff span >= C1_MIN_SPAN + C1_END_MARGIN; R_i = min(C1_REGION_MAX, shortest usable span -
    C1_END_MARGIN), so no sample's region reaches its last 512 thinking tokens before '</think>' (or the cut); the
    record keeps R_i per item, its distribution and the mixed items lost to the margin."""
    assert BB.C1_END_MARGIN == 512 and BB.C1_MIN_SPAN == 256
    mat = {
        # the confound case: a C closing '</think>' after 1000 thinking tokens against a 32k truncation
        "ct": [_ms("C", 1001, 1100, 0), _ms("T", None, K.CAP, 1), _ms("T", None, K.CAP, 2)],
        # mixed without the margin (C span 700 >= 256), lost with it (700 < 768)
        "lost": [_ms("C", 701, 800, 0), _ms("T", None, K.CAP, 1)],
        # exactly at the boundary: span 768 usable, R_i = 256
        "edge": [_ms("C", 769, 900, 0), _ms("W", 2001, 2100, 1)],
        "long": [_ms("C", 20001, 20100, 0), _ms("T", None, K.CAP, 1)],
        "noneg": [_ms("C", 5001, 5100, j) for j in range(2)],
    }
    pairs = {p["id"]: p for p in BB.c1_pairs(mat)}
    assert sorted(pairs) == ["ct", "edge", "long"]
    assert pairs["ct"]["R"] == 1000 - 512 and pairs["edge"]["R"] == 256 and pairs["long"]["R"] == BB.C1_REGION_MAX
    for p in pairs.values():                                       # never inside any usable sample's last 512 tokens
        for src, j in p["C"] + p["W"]:
            assert p["R"] <= BB.c1_span(LB._sample(mat, p["id"], src, j)) - BB.C1_END_MARGIN
    assert sorted(x["id"] for x in BB.c1_pairs(mat, end_margin=0)) == ["ct", "edge", "long", "lost"]
    st = BB.c1_region_stats(mat)
    assert st["R_by_item"] == {"ct": 488, "edge": 256, "long": 8192} and st["n_mixed"] == 3
    assert st["n_lost_to_end_margin"] == 1 and st["lost_to_end_margin"] == ["lost"] and st["n_mixed_without_margin"] == 4
    d = st["R_distribution"]
    assert (d["n"], d["min"], d["median"], d["max"], d["at_region_max"]) == (3, 256, 488, 8192, 1)
    assert st["rule"]["end_margin"] == 512 and "512" in st["rule"]["usable"]
    assert BB.c1_cfg("code")["region"]["end_margin"] == 512
    assert BB.c1_region_stats({})["R_distribution"]["n"] == 0
    assert "256 + 512" in BB.too_few_msg(3, "code")
    old = BB.digest("code")                                        # the margin is part of the construction digest
    monkeypatch.setattr(BB, "C1_END_MARGIN", 256)
    assert BB.digest("code") != old


def test_c1_plan_check_items_and_seed():
    mat = _mixed_mat()
    pairs, check = BB.c1_plan(mat, "math")
    assert {c["id"] for c in check} <= {"b", "c", "e"} and not {c["id"] for c in check} & {p["id"] for p in pairs}
    assert check == LB.c1_check_items(mat, {"a", "d", "g"}, 64, "b32:math:C1:split")
    assert BB.c1_plan(mat, "math") == (pairs, check)
    with pytest.raises(SystemExit, match="unknown domain"):
        BB.c1_plan(mat, "chess")


# ---------------------------------------------------------------- region encoding
def test_region_encoding_and_refusals():
    prompt = [5, 6, 7]
    comp, te = _comp("C", 300, True)
    e = BB.encode_region(prompt, comp, n_tok=len(comp), te=te, o="C", R=256, close_ids=[2])
    assert e["ids"] == prompt + comp[:256] and e["answer_start"] == 3 and e["answer_end"] == 259
    assert e["n_answer"] == 256 and not e["truncated"] and 2 not in e["ids"][3:]   # never past '</think>'
    t, _ = _comp("T", 400, close=False)
    e2 = BB.encode_region(prompt, t, n_tok=len(t), te=None, o="T", R=400, close_ids=[2])
    assert e2["truncated"] and e2["ids"] == prompt + t and e2["answer_end"] == len(e2["ids"])
    with pytest.raises(TR.BuildInfraError, match="token"):
        BB.encode_region(prompt, comp, n_tok=len(comp), te=te, o="C", R=256, close_ids=[2, 3])
    with pytest.raises(TR.BuildInfraError, match="n_tok"):
        BB.encode_region(prompt, comp, n_tok=len(comp) + 1, te=te, o="C", R=256, close_ids=[2])
    with pytest.raises(TR.BuildInfraError, match="not just past"):
        BB.encode_region(prompt, comp, n_tok=len(comp), te=te - 1, o="C", R=256, close_ids=[2])
    with pytest.raises(TR.BuildInfraError, match="outside"):
        BB.encode_region(prompt, comp, n_tok=len(comp), te=te, o="C", R=301, close_ids=[2])   # span 300
    with pytest.raises(TR.BuildInfraError, match="outside"):
        BB.encode_region(prompt, comp, n_tok=len(comp), te=te, o="C", R=0, close_ids=[2])


def test_c1_texts_from_the_shared_encoder():
    tok = TL.StubTok()
    spec = {"s0": [("C", 300 + M, True), ("T", 600 + M, False)], "s1": [("C", 400 + M, True), ("W", 350 + M, True)],
            "s2": [("C", 300 + M, True), ("C", 310 + M, True)]}
    rec, toks = _records(spec)
    ids = sorted(spec)
    mat = LB.material([("health", rec)], ids, cap=K.CAP)
    items = {i: {"messages": [{"role": "user", "content": f"p {i}"}]} for i in ids}
    enc = LB.Encoder(tok, items, {"health": toks}, ids)
    pairs, check = BB.c1_plan(mat, "code")
    assert [p["id"] for p in pairs] == ["s0", "s1"] and [p["R"] for p in pairs] == [300, 350]
    texts, where, chk = BB.c1_texts(mat, pairs, check, enc)
    assert where == [(0, "C"), (0, "W"), (1, "C"), (1, "W")]
    for (pi, _), e in zip(where, texts):
        assert e["n_answer"] == pairs[pi]["R"] and e["answer_start"] == e["n_prompt"]
        assert e["answer_end"] == len(e["ids"])
    assert [e["truncated"] for e in texts] == [False, True, False, False]
    assert [c["id"] for c in check] == ["s2"]
    assert all(e["ids"][e["answer_start"] - 1] == 2 for e in chk)          # check texts: answer region
    del toks[("s0", 1)]
    with pytest.raises(TR.BuildInfraError, match="no generated token ids"):
        BB.c1_texts(mat, pairs, check, LB.Encoder(tok, items, {"health": toks}, ids))


# ---------------------------------------------------------------- T1
def test_t1_pick_seed_and_answer_rule():
    for d in K.DOMAINS:
        p = BB.profile(d)
        assert p.t1["pick_seed"] == f"b32:{d}:T1:pick" and p.random_ns == f"b32:{d}:random"
        assert p.c1["construction_seed"] == f"b32:{d}:C1:split" and p.material_cap == K.CAP == 32768
        assert {k: v for k, v in p.t1.items() if k != "pick_seed"} == \
            {k: v for k, v in LB.T1.items() if k != "pick_seed"}                   # the rse.i2 hyperparameters
        assert p.t1["rank"] == 16 and p.t1["rel_cap"] == 0.098
        assert p.c1["layers"] == list(range(10, 22)) and p.c1["leaf"] == "mlp.down_proj"
    assert BB.digest("code") != BB.digest("math")
    mat = {"x": [_ms("C", None, 500, 0), _ms("C", 301, 400, 1), _ms("C", 301, 400, 2), _ms("T", None, 900, 3)],
           "y": [_ms("C", None, 500, 0), _ms("W", 301, 400, 1)]}
    data = LB.t1_training_set(mat, BB.profile("math").t1["pick_seed"])
    assert [x["id"] for x in data] == ["x"] and data[0]["j"] in (1, 2)          # never a C without an answer region


def test_t1_gpus(monkeypatch):
    monkeypatch.delenv(BB.T1_GPUS_ENV, raising=False)
    assert BB.t1_gpus(8, 79.6) == 1 and BB.t1_gpus(8, None) == 1 and BB.t1_gpus(1, 0.0) == 1
    monkeypatch.setenv(BB.T1_GPUS_ENV, "2")
    assert BB.t1_gpus(8, 79.6) == 2
    monkeypatch.setenv(BB.T1_GPUS_ENV, "9")
    with pytest.raises(SystemExit, match=BB.T1_GPUS_ENV):
        BB.t1_gpus(8, 79.6)


# ---------------------------------------------------------------- the default lcb profile is unchanged
def test_default_lcb_profile_equals_the_module_constants(monkeypatch):
    p = LB.lcb_profile()
    assert p.name == "lcb" and p.t1 is LB.T1 and p.c1 is LB.C1 and p.min_mixed == LB.MIN_MIXED == 20
    assert p.random_ns == "lcb:random" and p.digest() == LB.config_digest() and p.meta_tag == "lcb"
    assert p.t1_gpus(8, 79.6) == LB.t1_gpu_count(8, 79.6) and p.material_cap == LB.CAP_MATERIAL
    assert "only 3 mixed L_S items" in p.too_few_msg(3) and "RSE_LCB_S_EXTRA=1" in p.too_few_msg(3)
    mat = _mixed_mat()
    assert p.mixed_count(mat) == len(LB.c1_pairs(mat)) and p.c1_plan(mat) == LB.c1_plan(mat)
    monkeypatch.setattr(LB, "MIN_MIXED", 2)
    q = LB.lcb_profile()
    assert q.min_mixed == 2 and "minimum 2." in q.too_few_msg(1)
    d0 = p.digest()
    monkeypatch.setitem(LB.C1, "check_items", 7)                             # mutated in place: read at call time
    assert LB.lcb_profile().c1["check_items"] == 7 and LB.lcb_profile().digest() != d0


def test_default_build_all_output_is_unchanged(tmp_path):
    rec = TL._rec("health:x", "z0", {f"s{k:02d}": "CWCW" for k in range(22)})
    ids = list(rec.samples)
    mat = LB.material([("health", rec)], ids)
    a = LB.build_all(tmp_path / "a", True, mat, ids, have_extra=False, info={})
    b = LB.build_all(tmp_path / "b", True, mat, ids, have_extra=False, info={}, prof=LB.lcb_profile())
    strip = ("created",)
    assert a["stage"] == "lcb-build" and a["config_digest"] == LB.config_digest() and a["min_mixed"] == 20
    assert {k: v for k, v in a.items() if k not in strip} == \
        json.loads(json.dumps({k: v for k, v in b.items() if k not in strip}).replace(str(tmp_path / "b"),
                                                                                      str(tmp_path / "a")))
    r1 = json.loads((tmp_path / "a" / "T1" / "build_record.json").read_text())
    assert r1["config"] == LB.T1 and json.loads((tmp_path / "a" / "T1" / "adapter.json").read_text())


# ---------------------------------------------------------------- mock build with the b32 profile
def _b32_mat(n_mixed=24, n_c=6):
    spec = {f"m{k:02d}": [("C", 300 + M + k, True), ("T", 900 + M, False), ("C", 320 + M, True), ("W", 400 + M, True)]
            for k in range(n_mixed)}
    spec.update({f"c{k:02d}": [("C", 300 + M, True)] * 4 for k in range(n_c)})
    rec, toks = _records(spec)
    ids = sorted(spec)
    return LB.material([("health", rec)], ids, cap=K.CAP), ids, toks


def test_mock_build_all_with_the_b32_profile(tmp_path):
    mat, ids, _ = _b32_mat()
    prof = BB.profile("math")
    cj = LB.build_all(tmp_path / "b", True, mat, ids, have_extra=False, info={"domain": "math"}, prof=prof)
    assert cj["stage"] == "b32-math-build" and cj["config_digest"] == BB.digest("math") and cj["min_mixed"] == 20
    assert cj["material"]["summary"]["mixed_items"] == 24
    st = {r["name"]: r["status"] for r in cj["rows"]}
    assert st == {"T1": "ok", "C1": "ok", "R-T1": "ok", "R-C1": "ok"}
    c1 = json.loads((tmp_path / "b" / "C1" / "build_record.json").read_text())
    assert c1["config"]["position"] == "thinking_prefix_mean" and c1["config"]["region"]["min_span"] == 256
    assert c1["n_mixed"] == 24 and all(p["neg_outcomes"] == {"W": 1, "T": 1} for p in c1["pairs"])
    assert c1["pairs"][0]["R"] == 300 and c1["modules"][0] == "layers.10.mlp.down_proj"
    t1 = json.loads((tmp_path / "b" / "T1" / "build_record.json").read_text())
    want = LB.t1_training_set(mat, "b32:math:T1:pick")
    assert [tuple(x) for x in t1["picked"]] == [(x["id"], x["src"], x["j"]) for x in want]
    assert json.loads((tmp_path / "b" / "C1" / "adapter.json").read_text())["meta"]["rse"] == "mock b32-math C1"
    # resumed: verified and returned; another profile's digest is refused
    assert LB.build_all(tmp_path / "b", True, mat, ids, have_extra=False, info={}, prof=prof)["created"] == cj["created"]
    with pytest.raises(SystemExit, match="another construction config"):
        LB.build_all(tmp_path / "b", True, mat, ids, have_extra=False, info={}, prof=BB.profile("code"))
    # the R-T1 seed namespace is the domain's
    r = json.loads((tmp_path / "b" / "R-T1" / "build_record.json").read_text())["row"]
    from rse.i2 import build as B
    t1row = next(x for x in cj["rows"] if x["name"] == "T1")
    assert r["seed"] == B._seed("b32:math:random", "T1", t1row["art_digest"])


def test_too_few_mixed_with_and_without_s_extra(tmp_path):
    mat, ids, _ = _b32_mat(n_mixed=5)
    with pytest.raises(LB.TooFewMixed, match="RSE_B32_S_EXTRA=1"):
        LB.build_all(tmp_path / "a", True, mat, ids, have_extra=False, info={}, prof=BB.profile("code"))
    assert not (tmp_path / "a" / "T1").exists()
    cj = LB.build_all(tmp_path / "b", True, mat, ids, have_extra=True, info={}, prof=BB.profile("code"))
    st = {r["name"]: r["status"] for r in cj["rows"]}
    assert st["T1"] == "ok" and st["C1"] == "failed" and st["R-C1"].startswith("source_")


# ---------------------------------------------------------------- build() with a faked health / lock / domain layer
class FakeDom:
    name = "math"
    dataset = "simple_math_pool"
    role_names = {"S": "E_a", "E": "E_b"}

    def __init__(self, s_ids, e_ids):
        self.s, self.e = list(s_ids), list(e_ids)

    def ids(self, role):
        ids = self.s if role == "S" else self.e
        return {"role": self.role_names[role], "ids": sorted(ids), "n": len(ids)}

    def check_items(self, mock):
        return None

    def items(self, role):
        return {i: {"messages": [{"role": "user", "content": i}]} for i in self.s}

    def health_stages(self):
        return [("health", "S+E")]

    def health_stage(self, role):
        from rse.b32 import domain as DM
        return DM.Domain.health_stage(self, role)

    def check_construction_ids(self, ids, s_ids, what):
        from rse.b32 import domain as DM
        return DM.Domain.check_construction_ids(self, ids, s_ids, what)

    def check_stage_spec(self, spec, role, where):
        self.stage_checks = getattr(self, "stage_checks", []) + [(role, str(where))]


class FakeView:
    def __init__(self, rec, toks, blocks=(0, 1), restrict=True):
        self.rec, self.toks, self.blocks, self.restrict = rec, toks, list(blocks), restrict
        self.spec, self.dir = {}, Path("fake_stage")

    def records(self, ids):
        out = O.Records(self.rec.stage, self.rec.model, seed=42, block_n=2)
        for i, lst in self.rec.samples.items():
            if i in ids or not self.restrict:
                out.samples[i] = list(lst)
        return out

    def tokens(self, ids):
        return {k: v for k, v in self.toks.items() if k[0] in ids}

    def fingerprint(self):
        return {"stage_sha256": "x", "complete_sha256": "y"}


def _fake_layer(monkeypatch, views: dict, calls: dict):
    from rse import runlock as RL
    from rse.b32 import health as H
    from rse.b32 import lock as LK
    monkeypatch.setattr(LK, "lock", lambda rd, dom, mock, **kw: calls.setdefault("lock", []).append(str(rd)) or {})
    monkeypatch.setattr(H, "require_gate", lambda rd, dom, mock: {"pass": True, "fake": True})
    monkeypatch.setattr(H, "headroom", lambda rd, dom: calls.setdefault("headroom", []).append(str(rd)) or {})
    monkeypatch.setattr(H, "view", lambda rd, dom, stage="health", require_selection=True: views[stage])
    monkeypatch.setattr(H, "run_stage", lambda rd, dom, stage, **kw: calls.setdefault("run_stage", []).append(
        dict(kw, stage=stage)) or {"errors": 0})
    monkeypatch.setattr(RL, "add", lambda out, key, value: calls.setdefault("rl_add", []).append((key, value)) or {})
    from rse.i2 import score as SC2
    monkeypatch.setattr(SC2, "verify_complete", lambda out: calls.setdefault("verified", []).append(str(out)) or {})


def _spec_with_e(n_mixed):
    spec = {f"s{k:02d}": [("C", 300 + M, True), ("T", 700 + M, False), ("C", 310 + M, True), ("C", 320 + M, True)]
            for k in range(n_mixed)}
    spec.update({f"s9{k}": [("C", 300 + M, True)] * 4 for k in range(3)})
    spec.update({f"e{k}": [("C", 300 + M, True), ("W", 400 + M, True), ("T", 700 + M, False), ("C", 300 + M, True)]
                 for k in range(4)})
    return spec


def test_too_few_mixed_stops_before_tokens_and_run_lock(tmp_path, monkeypatch):
    rec, toks = _records(_spec_with_e(4))
    s_ids = sorted(i for i in rec.samples if i.startswith("s"))
    dom = FakeDom(s_ids, [i for i in rec.samples if i.startswith("e")])
    calls = {}
    view = FakeView(rec, toks)
    view.tokens = lambda ids: (_ for _ in ()).throw(AssertionError("token files loaded before the TooFewMixed stop"))
    _fake_layer(monkeypatch, {"health": view}, calls)
    with pytest.raises(LB.TooFewMixed):
        BB.build(tmp_path, dom, False)
    assert "rl_add" not in calls and not (tmp_path / "build").exists()
    # the CLI turns it into exit 7
    from rse.b32 import cli
    from rse.b32 import common as CM
    monkeypatch.setattr(CM, "domain_of", lambda a: dom)
    assert cli.main(["build", "--domain", "math", "--run-dir", str(tmp_path)]) == 7


def test_build_sees_only_S_and_ids_file_refusals(tmp_path, monkeypatch):
    rec, toks = _records(_spec_with_e(22))
    s_ids = sorted(i for i in rec.samples if i.startswith("s"))
    e_ids = sorted(i for i in rec.samples if i.startswith("e"))
    dom = FakeDom(s_ids, e_ids)
    calls, seen = {}, []
    _fake_layer(monkeypatch, {"health": FakeView(rec, toks)}, calls)
    monkeypatch.setattr(LB, "build_all", lambda out, mock, mat, ids, **kw: seen.append((mat, list(ids), kw)) or
                        {"rows": [{"name": "T1", "status": "ok"}]})
    assert BB.build(tmp_path, dom, True) == {"T1": "ok"}
    mat, ids, kw = seen[-1]
    assert set(mat) == set(s_ids) == set(ids) and not set(mat) & set(e_ids)
    assert kw["prof"].name == "b32-math" and kw["have_extra"] is False and kw["info"]["health_gate"]["fake"]
    assert kw["info"]["c1_region"] == BB.c1_region_stats(mat)      # per item R_i + distribution in candidates.json
    assert kw["info"]["c1_region"]["n_mixed"] == 22 and set(kw["info"]["c1_region"]["R_by_item"].values()) == {300}
    assert calls["rl_add"] == [("b32_build", BB.build_lock_value(dom))]
    assert BB.build_lock_value(dom) == {"config_digest": BB.digest("math"), "min_mixed": 20}
    # the material stage is the one fixed with H / V (headroom() verified) and of the S role (stage spec checked)
    assert calls["headroom"] and dom.stage_checks[-1] == ("S+E", "fake_stage")
    # an E id in --ids-file is refused
    f = tmp_path / "ids.json"
    f.write_text(json.dumps(s_ids[:3] + [e_ids[0]]))
    with pytest.raises(LB.LeakRefused):
        BB.build(tmp_path, dom, True, ids_file=f)
    # a view that does not restrict to S: the material builder refuses the E ids
    _fake_layer(monkeypatch, {"health": FakeView(rec, toks, restrict=False)}, calls)
    with pytest.raises(LB.LeakRefused, match="outside the construction role"):
        BB.build(tmp_path, dom, True)


def test_build_real_path_encodes_from_token_maps(tmp_path, monkeypatch):
    rec, toks = _records(_spec_with_e(22))
    s_ids = sorted(i for i in rec.samples if i.startswith("s"))
    dom = FakeDom(s_ids, [i for i in rec.samples if i.startswith("e")])
    calls, seen = {}, []
    _fake_layer(monkeypatch, {"health": FakeView(rec, toks)}, calls)
    monkeypatch.setattr(LB, "build_all", lambda out, mock, mat, ids, **kw: seen.append(kw) or {"rows": []})
    BB.build(tmp_path, dom, False, gpus=[0, 1])
    kw = seen[-1]
    enc = kw["encoder_fn"](TL.StubTok())
    assert enc is kw["encoder_fn"](TL.StubTok()) and set(enc.items) == set(s_ids)    # one shared encoder
    mat = LB.material([("health", FakeView(rec, toks).records(s_ids))], s_ids, cap=K.CAP)
    pairs, check = kw["prof"].c1_plan(mat)
    texts, where, chk = kw["prof"].c1_texts(mat, pairs, check, enc)
    assert len(pairs) == 22 and len(texts) == 22 * 4 and [c["id"] for c in check] == ["s90", "s91", "s92"]
    assert kw["gpus"] == [0, 1] and kw["iter1_run"] is None


def test_s_extra_layout_and_material_sources(tmp_path, monkeypatch):
    from rse.b32 import common as CM
    from rse.i2 import score as SC2
    rec, toks = _records(_spec_with_e(3))
    s_ids = sorted(i for i in rec.samples if i.startswith("s"))
    dom = FakeDom(s_ids, [i for i in rec.samples if i.startswith("e")])
    rx, tx = _records({i: [("C", 300 + M, True), ("W", 300 + M, True), ("T", 700 + M, False), ("C", 300 + M, True)]
                       for i in s_ids},
                      j0=4, stage="s_extra:x", tag="zS")
    calls = {}
    views = {"health": FakeView(rec, toks), "s_extra": FakeView(rx, tx, blocks=(2, 3))}
    _fake_layer(monkeypatch, views, calls)
    BB.s_extra(tmp_path, dom, [0, 1], True)
    rs = calls["run_stage"][-1]
    assert rs["stage"] == "s_extra" and rs["label"] == "s_extra" and rs["role"] == "S" and rs["keep_tokens"]
    assert rs["blocks"] == {"zS": BB.S_EXTRA_BLOCKS} and rs["selection"] is None and rs["ids"] == s_ids
    assert rs["adapters"] == [{"name": "zS", "kind": "zero", "samples": 4}]
    P = CM.Paths(tmp_path)
    src, tok, info = BB.material_sources(tmp_path, dom, s_ids)
    assert [t for t, _ in src] == ["health"] and info["s_extra"] is None
    P.s_extra.mkdir(parents=True)
    (P.s_extra / "stage.json").write_text("{}")
    with pytest.raises(SystemExit, match="not complete"):
        BB.material_sources(tmp_path, dom, s_ids)
    (P.s_extra / SC2.COMPLETE).write_text("{}")
    monkeypatch.setattr(SC2, "verify_complete", lambda out: {})
    src, tok, info = BB.material_sources(tmp_path, dom, s_ids)
    assert [t for t, _ in src] == ["health", "s_extra"] and info["s_extra"] is not None
    mat = LB.material(src, s_ids, cap=K.CAP)
    assert BB.mixed_count(mat) == len(s_ids) and set(tok["s_extra"]()) == set(tx)
    views["s_extra"].blocks = [1, 2]
    with pytest.raises(SystemExit, match="reuses a health block"):
        BB.material_sources(tmp_path, dom, s_ids)
    # after the build: refused unless s_extra is complete (then reported, nothing run)
    P.build.mkdir(parents=True)
    (P.build / "candidates.json").write_text("{}")
    n = len(calls["run_stage"])
    assert BB.s_extra(tmp_path, dom, [0], True)["complete"] and len(calls["run_stage"]) == n
    (P.s_extra / SC2.COMPLETE).unlink()
    with pytest.raises(SystemExit, match="already built"):
        BB.s_extra(tmp_path, dom, [0], True)


class CodeLikeDom(FakeDom):
    """The code layout: S (T_S) on health_s, E (L_E) on health."""
    name = "code"
    role_names = {"S": "T_S", "E": "L_E"}

    def health_stages(self):
        return [("health", "E"), ("health_s", "S")]


def test_material_comes_from_the_S_stage_only(tmp_path, monkeypatch):
    """Code: the construction material is read from health_s (T_S), never from health (L_E, the selection stage);
    health_s must be complete; an E id in the S stage's records is refused by rse.lcb.build."""
    rec, toks = _records(_spec_with_e(3))
    s_ids = sorted(i for i in rec.samples if i.startswith("s"))
    e_ids = sorted(i for i in rec.samples if i.startswith("e"))
    dom = CodeLikeDom(s_ids, e_ids)

    class Boom(FakeView):
        def records(self, ids):
            raise AssertionError("the L_E selection stage was read for construction")
    calls = {}
    views = {"health_s": FakeView(rec, toks), "health": Boom(rec, toks)}
    _fake_layer(monkeypatch, views, calls)
    src, tok, info = BB.material_sources(tmp_path, dom, s_ids)
    assert info["health_stage"] == "health_s" and calls["verified"] == [str(tmp_path / "health_s")]
    mat = LB.material(src, s_ids, cap=K.CAP)
    assert set(mat) == set(s_ids)
    views["health_s"] = FakeView(rec, toks, restrict=False)           # a stage leaking E ids into the S records
    src, _, _ = BB.material_sources(tmp_path, dom, s_ids)
    with pytest.raises(LB.LeakRefused):
        LB.material(src, s_ids, cap=K.CAP)


def test_rows_and_build_state(tmp_path):
    b = tmp_path / "build"
    b.mkdir()
    cj = {"rows": [{"name": "T1", "status": "failed", "path": None},
                   {"name": "C1", "status": "ok", "path": "/elsewhere/build/C1/adapter.json"},
                   {"name": "R-C1", "status": "ok", "path": "x/R-C1/adapter.json"}]}
    (b / "candidates.json").write_text(json.dumps(cj))
    rs = BB.rows(tmp_path)
    assert rs["C1"]["path"] == str((b / "C1" / "adapter.json").resolve()) and Path(rs["R-C1"]["path"]).is_absolute()
    assert rs["T1"]["path"] is None and BB.build_state(tmp_path) == "candidates"
    cj["rows"][1]["status"] = "pair_unmatched"
    (b / "candidates.json").write_text(json.dumps(cj))
    assert BB.build_state(tmp_path) == "no_usable_candidate"
    with pytest.raises(SystemExit, match="run build first"):
        BB.rows(tmp_path / "nothing")
    assert BB.estimate_build(tmp_path, FakeDom([], []))["gpu_hours"] is None


# ---------------------------------------------------------------- tiny-model C1 on thinking-region texts
@needs_torch
def test_c1_numbers_on_thinking_region_texts(monkeypatch):
    import copy

    import torch

    from rse.i2 import build as B
    monkeypatch.setattr(BB, "C1_MIN_SPAN", 8)
    monkeypatch.setattr(BB, "C1_REGION_MAX", 24)
    monkeypatch.setattr(BB, "C1_END_MARGIN", 4)
    tok = TL.StubTok()
    spec = {"s0": [("C", 30, True), ("T", 40, False)], "s1": [("C", 20, True), ("W", 26, True), ("T", 50, False)],
            "s2": [("C", 40, True), ("T", 12, True)], "s3": [("C", 20, True), ("C", 22, True)],
            "s4": [("C", 25, True), ("T", 5, False)]}
    rec, toks = _records(spec)
    ids = sorted(spec)
    mat = LB.material([("health", rec)], ids, cap=K.CAP)
    items = {i: {"messages": [{"role": "user", "content": f"p {i}"}]} for i in ids}
    enc = LB.Encoder(tok, items, {"health": toks}, ids)
    prof = BB.profile("code")
    pairs, check = prof.c1_plan(mat)
    assert [p["id"] for p in pairs] == ["s0", "s1", "s2"] and [p["R"] for p in pairs] == [24, 16, 8]
    assert {c["id"] for c in check} == {"s3", "s4"}
    texts, where, chk = prof.c1_texts(mat, pairs, check, enc)
    model = TL._tiny(seed=3)
    st = TL.StubStore(model)
    mods = ["layers.0.mlp.down_proj", "layers.2.mlp.down_proj"]
    cfg = dict(prof.c1, amplitude_grid=[0.25, 1.0, 64.0])
    best1, amp1 = B._c1_compute_encoded([TL.Wk(model)], st, texts, where, chk, mods, cfg=cfg)
    best2, amp2 = B._c1_compute_encoded([TL.Wk(model), TL.Wk(copy.deepcopy(model))], st, texts, where, chk, mods,
                                        cfg=cfg)
    assert amp1["tried"] == amp2["tried"] and amp1["n_texts"] == len(texts) == 7
    assert amp1["truncated_texts"] == 3 and "thinking-prefix" in amp1["scale"]
    if best1 is not None:
        assert torch.equal(best1[1].delta(mods[0]), best2[1].delta(mods[0]))
    # the region activations are those of the full trajectory at the same positions (causal model)
    full = dict(texts[1], ids=texts[1]["ids"] + toks[("s0", 1)][24:], answer_end=texts[1]["answer_end"])
    a = TR.region_acts(model, st, [texts[1]], mods)[0]
    b = TR.region_acts(model, st, [full], mods)[0]
    assert torch.allclose(a[mods[0]][1], b[mods[0]][1], atol=1e-5)
