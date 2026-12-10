"""iter-2 v3 LiveCodeBench data layer (rse.lcb.sets / items / the extraction rule of rse.lcb.grade), CPU only.

Real data paths where the files exist (data/processed/lcb_v6.jsonl and the raw release files; skipped otherwise):
counts of the normalised file, the stored split re-derived, the L_T cut, item export / load / the L_T seal, and no
hidden-test text in any item file. Synthetic data for the split rules and the one-time rebalance."""
from __future__ import annotations

import base64
import json
import sys
import zlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.lcb import config as L  # noqa: E402
from rse.lcb import grade as LG  # noqa: E402
from rse.lcb import items as IT  # noqa: E402
from rse.lcb import sets as SE  # noqa: E402

NORM = L.processed_dir() / L.NORMALISED
need_data = pytest.mark.skipif(not NORM.exists() or not L.MANIFEST.exists(),
                               reason="data/processed/lcb_v6.jsonl or rse/data/sets_lcb.json missing")
need_raw = pytest.mark.skipif(not (L.raw_dir() / "test6.jsonl").exists(), reason="raw LiveCodeBench files missing")


# ---------------------------------------------------------------- contract constants
def test_contract_constants():
    assert L.ROLES == ("L_S", "L_E") and L.TEST_ROLE == "L_T"
    assert L.CAP_80K == 81920 and L.SEED == 42 and L.BLOCK_N == 2
    assert L.SELECTION_BLOCKS == [0, 1] and L.COMPARISON_FIRST_BLOCK == 2 and L.DATASET == "lcb_v6"
    assert not hasattr(L, "CAP_64K") and not hasattr(L, "CAP_120K")
    assert L.REPORT_CAPS[-1] == L.CAP_80K and L.PREFIX_CAPS == (16384, 32768, 65536)


# ---------------------------------------------------------------- normalised file
@need_data
def test_normalised_counts():
    rows = [json.loads(x) for x in NORM.read_text().splitlines() if x.strip()]
    rep = json.loads((L.processed_dir() / "lcb_v6_report.json").read_text())
    assert len(rows) == 1055 and len({r["id"] for r in rows}) == 1055
    assert all(r["id"].startswith("lcb/") for r in rows)
    assert rep["per_release_file"] == {"test.jsonl": 400, "test2.jsonl": 111, "test3.jsonl": 101, "test4.jsonl": 101,
                                       "test5.jsonl": 167, "test6.jsonl": 175}
    assert rep["date_min"].startswith("2023-05") and rep["date_max"].startswith("2025-04")
    assert sum(sum(v.values()) for v in rep["platform_x_difficulty"].values()) == 1055
    assert rep["private_tests_format"] == {"pickled-str": 1055}           # no pickle holds a global or a call
    for r in rows:                                                       # no hidden test in the normalised file
        assert "private_test_cases" not in r and "private_test_cases" not in r["metadata"]
    old = L.processed_dir() / "livecodebench.jsonl"                      # Paper B's 131-problem file untouched
    if old.exists():
        assert sum(1 for x in old.read_text().splitlines() if x.strip()) == 131


@need_data
def test_tests_index_covers_all():
    idx = IT.load_tests_index()
    rows = [json.loads(x)["id"] for x in NORM.read_text().splitlines() if x.strip()]
    assert sorted(idx) == sorted(rows)
    assert all(set(e) >= {"file", "line", "offset", "length", "sha256"} for e in idx.values())


# ---------------------------------------------------------------- the stored split
@need_data
def test_split_rederives_and_is_disjoint():
    v = SE.verify(rederive=True)
    assert v["ok"], v["problems"]
    m = SE.manifest()
    S, E = m["roles"]["L_S"], m["roles"]["L_E"]
    T = json.loads(L.SEALED_FILE.read_text())
    ex = m["excluded"]["ids"]
    assert len(ex) == 17 and not set(ex) & (set(S) | set(E) | set(T))       # ERRATA problems in no role
    assert len(S) == 300 and len(T) >= L.TEST_MIN and len(S) + len(E) + len(T) + len(ex) == 1055
    assert not (set(S) & set(E)) and not (set(S) & set(T)) and not (set(E) & set(T))
    assert sorted(SE.id_hash(i) for i in T) == m["sealed"]["id_sha256"] and SE.sha(T) == m["sealed"]["sha256"]
    assert "L_T" not in m["roles"]                                       # the manifest holds L_T hashes only


@need_data
def test_test_cut_is_newest_whole_contests_smallest():
    probs = [p for p in SE.problems() if not p.get("errata")]
    cons = SE.contests_of(probs)
    T = set(json.loads(L.SEALED_FILE.read_text()))
    tc = {p["contest_id"] for p in probs if p["id"] in T}
    for c in tc:                                                         # whole contests
        assert set(cons[c]["ids"]) <= T
    rest_dates = [cons[c]["date"] for c in cons if c not in tc]
    assert min(cons[c]["date"] for c in tc) >= max(rest_dates)          # newest
    cut = min(cons[c]["date"] for c in tc)
    for c in tc:                                                         # smallest: no boundary contest is spare
        if cons[c]["date"] == cut:
            assert len(T) - len(cons[c]["ids"]) < L.TEST_MIN
    for role in ("L_S", "L_E"):                                          # L_S / L_E keep contests whole too
        ids = set(SE.load(role)["ids"])
        for c in {p["contest_id"] for p in probs if p["id"] in ids}:
            assert set(cons[c]["ids"]) <= ids


@need_data
def test_load_refuses_test_role():
    with pytest.raises(PermissionError):
        SE.load("L_T")
    with pytest.raises(PermissionError):
        SE.load_test({"sealed_sha256": "x"})


# ---------------------------------------------------------------- split rules on synthetic problems
def _synth(n_contests=60, seed=0):
    import random
    rng = random.Random(seed)
    probs = []
    for c in range(n_contests):
        d = f"2024-{1 + c // 28:02d}-{1 + c % 28:02d}"
        plat = ["atcoder", "leetcode"][c % 2]
        for k in range(rng.choice([4, 6, 7])):
            probs.append({"id": f"p{c:03d}_{k}", "platform": plat, "difficulty": ["easy", "medium", "hard"][k % 3],
                          "contest_id": f"c{c:03d}", "date": d, "testtype": "stdin"})
    return probs


def test_pick_test_and_split_synthetic():
    probs = _synth()
    t = SE.pick_test(probs, n_min=60)
    cons = SE.contests_of(probs)
    assert t["n"] >= 60 and all(set(cons[c]["ids"]) <= set(t["ids"]) for c in t["contests"])
    rest = [p for p in probs if p["id"] not in set(t["ids"])]
    a = SE.split_rest(rest, target=100)
    b = SE.split_rest(rest, target=100)
    assert a["S"] == b["S"]                                              # deterministic
    assert abs(len(a["S"]) - 100) <= 3 and not set(a["S"]) & set(a["E"])
    assert sorted(a["S"] + a["E"]) == sorted(p["id"] for p in rest)


@need_data
def test_rebalance_once_and_refusals(tmp_path):
    man = tmp_path / "sets_lcb.json"
    man.write_text(L.MANIFEST.read_text())
    run = tmp_path / "run"
    (run / "build").mkdir(parents=True)
    (run / "build" / "candidates.json").write_text("{}")
    with pytest.raises(SystemExit, match="build record"):
        SE.rebalance(20, "S_to_E", "hard set short", run, path=man)
    (run / "build" / "candidates.json").unlink()
    with pytest.raises(SystemExit, match="reason"):
        SE.rebalance(20, "S_to_E", " ", run, path=man)
    rec = SE.rebalance(20, "S_to_E", "test: hard set short", run, path=man)
    m = SE.manifest(man)
    assert len(rec["moved_ids"]) >= 1 and set(rec["moved_ids"]) <= set(m["roles"]["L_E"])
    assert len(m["roles"]["L_S"]) == 300 - len(rec["moved_ids"])
    assert m["sha256"]["L_T"] == json.loads(L.MANIFEST.read_text())["sha256"]["L_T"]
    with pytest.raises(SystemExit, match="only one"):
        SE.rebalance(5, "S_to_E", "again", run, path=man)
    v = SE.verify(man, rederive=True)
    assert v["ok"], v["problems"]


# ---------------------------------------------------------------- items
@pytest.fixture(scope="module")
def items_dir(tmp_path_factory):
    if not NORM.exists() or not L.MANIFEST.exists():
        pytest.skip("LCB data missing")
    d = tmp_path_factory.mktemp("lcb_items")
    IT.export(d)
    return d


def test_items_load_roles(items_dir):
    for role in L.ROLES:
        rows = IT.load(role, items_dir)
        assert sorted(rows) == SE.load(role)["ids"]
        r = next(iter(rows.values()))
        assert r["reference"] == r["id"] and r["dataset"] == L.DATASET
        assert set(r["metadata"]) >= {"platform", "difficulty", "contest_id", "contest_date", "starter_code",
                                      "public_tests"}
        assert r["messages"][0] == {"role": "system", "content": IT.SYSTEM_MESSAGE_GENERIC}
        for x in rows.values():
            u = x["messages"][1]["content"]
            if x["metadata"]["starter_code"]:
                assert IT.FORMATTING_MESSAGE_WITH_STARTER_CODE in u and x["metadata"]["starter_code"] in u
            else:
                assert IT.FORMATTING_WITHOUT_STARTER_CODE in u and "# YOUR CODE HERE" in u
            assert u.endswith("### Answer: (use the provided format with backticks)\n\n")
    assert not IT.role_path(L.TEST_ROLE, items_dir).exists()


def test_items_test_role_sealed(items_dir, tmp_path, monkeypatch):
    with pytest.raises(PermissionError):
        IT.load("L_T", items_dir)
    monkeypatch.delenv(L.UNSEAL_ENV, raising=False)
    m = SE.manifest()
    body = {"unseal_test": True, "sealed_sha256": m["sealed"]["sha256"], "verdict": "pass"}
    import hashlib
    rec = dict(body, record_sha256=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())
    p = tmp_path / "gate_unseal.json"
    p.write_text(json.dumps(rec))
    with pytest.raises(PermissionError, match=L.UNSEAL_ENV):            # the record alone is not enough
        IT.load("L_T", items_dir, unseal=p)
    monkeypatch.setenv(L.UNSEAL_ENV, "1")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(rec, sealed_sha256="0" * 64)))
    with pytest.raises(PermissionError):                                 # edited record
        IT.load("L_T", items_dir, unseal=bad)
    d2 = tmp_path / "items2"
    import shutil
    shutil.copytree(items_dir, d2)
    IT.export_test_items(p, d2)
    rows = IT.load("L_T", d2, unseal=p)
    assert len(rows) == m["sealed"]["n"]


def _private_inputs(entry: dict) -> list:
    raw = L.raw_dir()
    r = LG.read_row(str(raw), entry["file"], entry["offset"], entry["length"], entry["sha256"])
    return [t["input"] for t in LG.decode_private(r["private_test_cases"])] + \
        [t["output"] for t in LG.decode_private(r["private_test_cases"])]


@need_raw
def test_no_hidden_test_text_in_item_files(items_dir):
    """Hidden tests of 30 problems per role (sha-ordered sample) must not occur in any item file (strings of >= 24
    characters that are not part of the public statement / public tests)."""
    import hashlib
    idx = IT.load_tests_index()
    text = "".join(IT.role_path(r, items_dir).read_text() for r in L.ROLES)
    text += (items_dir / "manifest.json").read_text()
    assert "private_test_cases" not in text
    for role in L.ROLES:
        rows = IT.load(role, items_dir)
        pick = sorted(rows, key=lambda i: hashlib.sha256(f"hidden|{i}".encode()).hexdigest())[:30]
        for i in pick:
            pub = json.dumps(rows[i], ensure_ascii=False)
            for s in _private_inputs(idx[i])[:40]:
                s = s.strip()
                if len(s) < 24 or s in rows[i]["prompt"] or s in pub:
                    continue
                assert json.dumps(s, ensure_ascii=False)[1:-1] not in text, f"hidden test text of {i} in item files"


# ---------------------------------------------------------------- prompt / extraction (official rules)
def test_prompt_constants_match_pinned_lcb():
    f = L.LCB_RUNNER / "lcb_runner" / "prompts" / "code_generation.py"
    if not f.exists():
        pytest.skip("eval/third_party/LiveCodeBench missing")
    src = f.read_text()
    for s in (IT.SYSTEM_MESSAGE_GENERIC, IT.FORMATTING_MESSAGE_WITH_STARTER_CODE, IT.FORMATTING_WITHOUT_STARTER_CODE):
        assert s in src
    u = IT.user_prompt("Q?", "")
    assert u == ("### Question:\nQ?\n\n### Format: " + IT.FORMATTING_WITHOUT_STARTER_CODE +
                 "\n```python\n# YOUR CODE HERE\n```\n\n### Answer: (use the provided format with backticks)\n\n")


def test_extract_code_official():
    assert LG.extract_code("no fence") == ""
    assert LG.extract_code("```python\na=1\n```\ntext\n```\nb=2\n```") == "b=2"
    assert LG.extract_code("x ```py\nc=3\n``` y") == "c=3"                # a line containing ``` counts
    assert LG.answer_region("<think>```python\nbad\n```</think>\nok") == "\nok"
    assert LG.program_of("<think>```python\nbad\n```\n</think>\n```python\ngood\n```\n") == "good"
    assert LG.program_of("<think>```python\nbad\n```\n</think>\nno code") == ""


def test_safe_unpickle_refuses_globals():
    import pickle
    s = base64.b64encode(zlib.compress(pickle.dumps(json.dumps([{"input": "1", "output": "2"}])))).decode()
    assert LG.decode_private(s) == [{"input": "1", "output": "2"}]
    evil = base64.b64encode(zlib.compress(pickle.dumps(print))).decode()
    with pytest.raises(pickle.UnpicklingError):
        LG.decode_private(evil)
