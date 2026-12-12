"""rchain session data view (rse/rchain/views.py): math view from synthetic mock rows and from a mock items dir
(the verified E_a role file), verify (tamper refused), an existing view of another screen list refused, code row
conversion equal to the T_S scoring messages under evallib's 'apps' task, a mismatch refused, and the code sandbox
preflight (tests coverage of the screen ids)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.rchain import views as VW  # noqa: E402


def _screen(ids, role="E_a"):
    ids = sorted(ids)
    return {"role": role, "ids": ids, "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(), "n": len(ids)}


def test_math_view_synthetic_build_verify(tmp_path, monkeypatch):
    monkeypatch.setenv("RSE_ITEMS_DIR", str(tmp_path / "no_items"))
    ids = [f"dapo/00000000-0000-4000-8000-{k:012d}" for k in range(12)]
    man = VW.build(tmp_path / "R", "math", _screen(ids), True)
    v = tmp_path / "R" / "view"
    assert man["dataset"] == "simple_math_pool" and man["n"] == 12 and man["source"] == "synthetic (mock)"
    assert json.loads((v / "splits" / "simple_math_pool" / "pool.json").read_text()) == sorted(ids)
    assert (v / "splits" / "simple_math_eval" / "pool.json").read_text() == "[]"
    assert (v / "processed" / "simple_math_test.jsonl").read_text() == ""
    rows = [json.loads(x) for x in (v / "processed" / "simple_math_pool.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == sorted(ids) and all(r["split_pool"] == "pool" for r in rows)
    assert json.loads((v / "splits" / "MANIFEST.json").read_text())["rchain_view"] is True
    assert VW.verify(v) == man
    assert VW.build(tmp_path / "R", "math", _screen(ids), True) == man            # same screen: verified, unchanged
    with pytest.raises(SystemExit, match="another screen"):
        VW.build(tmp_path / "R", "math", _screen(ids[:-1]), True)
    with open(v / "processed" / "simple_math_pool.jsonl", "a") as f:
        f.write(json.dumps({"id": "dapo/extra", "split_pool": "pool"}) + "\n")
    with pytest.raises(SystemExit, match="differs from its manifest"):
        VW.verify(v)
    with pytest.raises(SystemExit):
        VW.build(tmp_path / "R2", "math", _screen(ids), False)                  # real: no E_a file -> refused


def test_math_view_from_items_dir(tmp_path, monkeypatch):
    """A mock items dir holding a verified E_a role file: the view rows are those raw rows (screen ids only)."""
    from rse import items as IT
    from rse import sets as SE
    d = tmp_path / "items"
    monkeypatch.setenv("RSE_ITEMS_DIR", str(d))
    sd = SE.load()
    ea = sorted(sd["roles"]["E_a"])
    p = IT.role_path("E_a", d)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps({"id": i, "prompt": f"problem {k}", "reference": str(k), "metadata": {}}) + "\n"
                         for k, i in enumerate(ea)))
    (d / "manifest.json").write_text(json.dumps({"roles": {"E_a": {"sha256": IT._sha_file(p),
                                                                   "ids_sha256": sd["sha256"]["E_a"]}}}))
    screen = ea[:50]
    man = VW.build(tmp_path / "R", "math", _screen(screen), True)
    assert man["source"] == "rse.items E_a role file"
    rows = [json.loads(x) for x in (tmp_path / "R" / "view" / "processed" / "simple_math_pool.jsonl").read_text()
            .splitlines()]
    assert [r["id"] for r in rows] == screen and rows[0]["prompt"].startswith("problem ")
    assert "messages" not in rows[0]


def test_code_row_conversion_equals_ts_messages(tmp_path):
    from rse.lcb import items as LI
    for sc in ("", "class Solution:\n    def f(self, a: int) -> int:\n        pass\n"):
        q = "Given n integers, print their sum.\n\nInput\nn then the numbers."
        ts = {"id": "taco/codeforces/42", "prompt": q, "messages": LI.messages(q, sc), "reference": "taco/codeforces/42",
              "metadata": {"starter_code": sc, "fn_name": "f" if sc else None, "testtype": "functional" if sc else "stdin",
                           "platform": "codeforces", "difficulty": "medium", "taco": {"label": "MEDIUM"}}}
        row = VW.code_view_row(ts, "print(1)")
        assert row["split_pool"] == "pool" and row["reference"] == "print(1)" and row["metadata"]["taco_label"] == "MEDIUM"
        assert VW.evallib_messages(row) == ts["messages"]
        assert VW.check_code_rows({ts["id"]: row}, {ts["id"]: ts}) == []
        bad = dict(row, metadata=dict(row["metadata"], starter_code=sc + "# x"))
        assert VW.check_code_rows({ts["id"]: bad}, {ts["id"]: ts}) == [ts["id"]]


def test_code_view_mock_and_mismatch_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("RSE_B32_MOCK_TACO_MANIFEST", raising=False)
    monkeypatch.setenv("RSE_MOCK", "1")
    ids = [f"taco/atcoder/{100000 + k}" for k in range(41)]
    man = VW.build(tmp_path / "R", "code", _screen(ids, "T_S"), True)
    assert man["dataset"] == "simple_code_pool" and man["source"].startswith("synthetic")
    assert VW.verify(tmp_path / "R" / "view")["ids_sha256"] == _screen(ids)["sha256"]
    orig = VW._mock_ts_rows

    def broken(ids):
        out = orig(ids)
        k = sorted(out)[3]
        out[k] = dict(out[k], messages=[{"role": "user", "content": "another prompt"}])
        return out
    monkeypatch.setattr(VW, "_mock_ts_rows", broken)
    with pytest.raises(SystemExit, match="another prompt than the T_S"):
        VW.build(tmp_path / "R2", "code", _screen(ids, "T_S"), True)
    assert not (tmp_path / "R2" / "view" / "manifest.json").exists()


def test_code_sandbox_preflight(tmp_path):
    aux = tmp_path / "aux"
    aux.mkdir()
    (aux / "taco_verified_tests.jsonl").write_text("".join(json.dumps({"id": f"taco/{k}", "input_output": {}}) + "\n"
                                                           for k in range(5)))
    assert VW.code_sandbox_preflight(["taco/1"], True)["checked"] is False
    ok = VW.code_sandbox_preflight(["taco/1", "taco/3"], False, aux_dir=aux, docker_check=lambda: True)
    assert ok["tests_found"] == 2
    with pytest.raises(SystemExit, match="no tests line"):
        VW.code_sandbox_preflight(["taco/1", "taco/atcoder/7"], False, aux_dir=aux, docker_check=lambda: True)
    with pytest.raises(SystemExit, match="not available"):
        VW.code_sandbox_preflight(["taco/1"], False, aux_dir=aux, docker_check=lambda: False)
