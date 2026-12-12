"""rchain code gate folds (rse/rchain/taco_folds.py): the mock manifest (refused outside RSE_MOCK=1, read by
rse.rchain.roles), deterministic order and chunking, the refcheck walk (blocked at an unchecked id, failures skipped),
n_folds < 5 when the eligible pool is small, manifest checks (overlap, T_S), FoldSource role refusals and metadata,
and the taco-folds CLI on the laptop."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.rchain import config as K  # noqa: E402
from rse.rchain import taco_folds as TF  # noqa: E402


@pytest.fixture
def mockman(tmp_path, monkeypatch):
    p = tmp_path / "sets_rchain_code_mock.json"
    TF.write_mock_folds_manifest(p)
    monkeypatch.setenv("RSE_MOCK", "1")
    monkeypatch.setenv("RSE_RCHAIN_MOCK_FOLDS_MANIFEST", str(p))
    return p


def test_mock_manifest_and_roles(mockman, monkeypatch):
    m = TF.manifest()
    assert m["mock"] and m["n_folds"] == K.N_FOLDS and all(len(v) == K.FOLD_N for v in m["folds"].values())
    allids = [i for v in m["folds"].values() for i in v]
    assert len(set(allids)) == len(allids) == K.N_FOLDS * K.FOLD_N
    assert all(i.startswith("taco/") and int(i.rsplit("/", 1)[1]) >= 200000 for i in allids)
    from rse.rchain import roles as RO
    f2 = RO.fold("code", 2)
    assert f2 == TF.fold(2) and f2["role"] == "rchain_code:G_2" and RO.n_folds("code") == 5
    monkeypatch.setenv("RSE_MOCK", "0")
    with pytest.raises(SystemExit, match="RSE_MOCK"):
        TF.manifest()


def test_order_chunk_walk_deterministic():
    ids = [f"taco/atcoder/{k}" for k in range(2000)]
    ts = ids[:100]
    o1, o2 = TF.ordered(ids, ts), TF.ordered(list(reversed(ids)), set(ts))
    assert o1 == o2 and not set(o1) & set(ts) and len(o1) == 1900
    assert o1 == sorted(o1, key=TF.order_key)
    rc = {"results": {i: {"ok": (n % 10 != 0)} for n, i in enumerate(o1)}}
    w = TF.walk(o1, rc)
    assert w["complete"] and len(w["ok"]) == 1500 and not w["exhausted"]
    assert not any(not rc["results"][i]["ok"] for i in w["ok"])
    ch = TF.chunk(w["ok"])
    assert ch["n_folds"] == 5 and ch["leftover"] == 0
    assert ch["folds"]["G_1"] == sorted(w["ok"][:300]) and ch["folds"]["G_5"] == sorted(w["ok"][1200:1500])
    assert TF.chunk(w["ok"]) == ch
    # an unchecked id stops the walk; the plan starts there
    rc2 = {"results": {i: {"ok": True} for i in o1[:400]}}
    w2 = TF.walk(o1, rc2)
    assert not w2["complete"] and w2["blocked_at"] == o1[400] and len(w2["ok"]) == 400
    plan = TF.plan_refcheck(o1, rc2)
    assert plan == o1[400:]                       # 1,100 more ok needed at 1 / 1.5: more than the 1,500 left
    rc3 = {"results": {i: {"ok": True} for i in o1[:1400]}}
    assert TF.plan_refcheck(o1, rc3) == o1[1400:1550]   # 100 more needed: 150 planned at 1 / 1.5


def test_small_pool_gives_fewer_folds():
    ids = [f"taco/codeforces/{k}" for k in range(1100)]
    order = TF.ordered(ids, [])
    rc = {"results": {i: {"ok": n % 11 != 0} for n, i in enumerate(order)}}
    w = TF.walk(order, rc)
    assert w["complete"] and w["exhausted"] and len(w["ok"]) == 1000
    ch = TF.chunk(w["ok"])
    assert ch["n_folds"] == 3 and ch["leftover"] == 100 and len(ch["folds"]) == 3
    assert TF.chunk(w["ok"][:250])["n_folds"] == 0


def test_check_manifest_problems(mockman):
    m = json.loads(Path(mockman).read_text())
    assert TF.check_manifest(m) == []
    g1 = m["folds"]["G_1"]
    assert any("T_S" in p for p in TF.check_manifest(m, ts_ids=[g1[0]]))
    bad = dict(m, folds=dict(m["folds"], G_2=g1))
    probs = TF.check_manifest(bad)
    assert any("overlaps" in p for p in probs) and any("sha256" in p for p in probs)
    assert any("n_folds" in p for p in TF.check_manifest(dict(m, n_folds=4)))


def test_foldsource_refuses_other_roles(mockman):
    src = TF.FoldSource()
    for role in ("T_S", "L_E", "rchain_code:G_0", "rchain_math:G_1", "rchain_code:G_1+T_S", "rchain_code:X"):
        with pytest.raises(SystemExit):
            src.load_items(role)
    assert TF.fold_index("rchain_code:G_3") == 3
    m = TF.manifest()
    ids = m["folds"]["G_1"][:3]
    meta = src.meta(ids, mock=True)
    assert sorted(meta) == sorted(ids) and all(set(v) == {"difficulty", "platform", "testtype", "taco_label"}
                                               for v in meta.values())
    with pytest.raises(SystemExit, match="G_9"):
        TF.fold(9)


def test_cli_mock_manifest(tmp_path, monkeypatch):
    from rse.rchain import cli as CL
    monkeypatch.setenv("RSE_MOCK", "1")
    out = tmp_path / "m.json"
    assert CL.main(["taco-folds", "mock-manifest", "--domain", "code", "--out", str(out), "--n-folds", "2"]) == 0
    m = json.loads(out.read_text())
    assert m["n_folds"] == 2 and m["mock"]
    monkeypatch.setenv("RSE_RCHAIN_MOCK_FOLDS_MANIFEST", str(out))
    assert CL.main(["taco-folds", "verify", "--domain", "code", "--mock"]) == 0
    assert CL.main(["taco-folds", "select", "--domain", "math"]) == 1
