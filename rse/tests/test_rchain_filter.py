"""rse.rchain.filter (Part B): ranking and ties, ineligible reasons, the final-probe match by digest and the script
probe of unmatched candidates, the guard pass, the sealed record bound in the generation lock, an empty top. CPU only."""
from __future__ import annotations

import json
import os

import pytest

from rse import config as C  # noqa: F401
from rse.rchain import filter as FL


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("RSE_RCHAIN_") or k in ("RSE_I2_MOCK_SKILL", "RSE_MOCK_GUARD_REJECT", "RSI_DATA_VIEW"):
            monkeypatch.delenv(k, raising=False)


def _row(name, dC, rel, eligible=True, why=None):
    return {"name": name, "dC": dC, "rel_total": rel, "eligible": eligible, "why": why}


def test_rank_ties_and_ineligible():
    rows = [_row("CA_t05", 2.0, 0.05), _row("CA_t01", 4.0, 0.08), _row("CA_t03", 2.0, 0.03),
            _row("CA_t02", 2.0, 0.03), _row("CA_t00", None, None, False, "degenerate (guard v3)"),
            _row("CA_t04", -1.0, 0.01)]
    ranked, top = FL.rank(rows, 3)
    assert [r["name"] for r in ranked] == ["CA_t01", "CA_t02", "CA_t03", "CA_t05", "CA_t04", "CA_t00"]
    assert top == ["CA_t01", "CA_t02", "CA_t03"]
    assert ranked[-1]["rank"] is None and ranked[0]["rank"] == 1
    _, top2 = FL.rank([_row("CA_t00", None, None, False, "x")], 3)
    assert top2 == []


def _phase(tmp_path, monkeypatch):
    from rse.rchain import sessions as SS
    from rse.tests.test_rchain_sessions import make_experience, make_gen
    cp, gp = make_gen(tmp_path, monkeypatch)
    make_experience(cp, gp)
    monkeypatch.setenv(SS.MOCK_SESSIONS_ENV, "synthetic")
    SS.run_phase(cp, gp, session_gpus=[0, 1, 2, 3, 4], probe_gpus=[5, 6, 7], mock=True)
    return cp, gp


def test_filter_end_to_end(tmp_path, monkeypatch):
    from rse import runlock as RL
    from rse.b32 import common as CM
    from rse.rchain import probe as PR
    from rse.rchain import sessions as SS
    monkeypatch.setenv("RSE_MOCK_GUARD_REJECT", "^CA_t06$")      # read by the (mock) service process
    cp, gp = _phase(tmp_path, monkeypatch)
    try:
        rec = FL.run(cp, gp, mock=True, probe_gpus=[5, 6, 7])
    finally:
        SS.stop_service(gp, wait_s=60)
    CM.load_sealed(gp.filter, "test")
    by = {r["name"]: r for r in rec["ranked"]}
    assert len(by) == 8 and rec["n_editor"] == 8
    # odd threads with probes (1, 3, 5, 7) probed exactly their artifact; 0, 2, 4, 6 get a script probe
    for th in range(8):
        r = by[f"CA_t{th:02d}"]
        if th % 2 == 1:
            assert r["probe_kind"] == "editor" and r["probe_pid"].startswith(f"t{th:02d}_")
        elif r["name"] != "CA_t06":
            assert r["probe_kind"] == "script" and r["probe_pid"] == f"s_CA_t{th:02d}"
    assert rec["n_script_probes"] >= 3
    assert by["CA_t06"]["guard_reject"] and not by["CA_t06"]["eligible"] and "degenerate" in by["CA_t06"]["why"]
    assert all(by[n]["random"] == n.replace("CA_", "CAR_") for n in by)
    assert all(by[n]["random_guard_reject"] is False for n in by)
    el = [r for r in rec["ranked"] if r["eligible"]]
    assert len(el) == 7 and rec["top"] == [r["name"] for r in el[:3]]
    assert all(el[k]["dC"] >= el[k + 1]["dC"] for k in range(len(el) - 1))
    assert RL.load(gp.root)["rchain_filter"]["record_sha256"] == rec["record_sha256"]
    assert not SS.service_alive(gp)
    # the script probe's per-item file exists (the cards read it) and holds no ids
    it = PR.Layout(gp.probe).items("s_CA_t00").read_text()
    fr = json.loads(gp.frozen.read_text())
    assert not any(i in it for i in fr["probe"]["ids"])
    # resume: an existing record is verified and returned unchanged
    again = FL.run(cp, gp, mock=True, probe_gpus=[5, 6, 7])
    assert again["record_sha256"] == rec["record_sha256"]
    # an edited record is refused
    d = json.loads(gp.filter.read_text())
    d["top"] = ["CA_t06"]
    gp.filter.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited"):
        FL.run(cp, gp, mock=True, probe_gpus=[5, 6, 7])


def test_filter_empty_top_and_failed_candidates(tmp_path, monkeypatch):
    from rse.rchain import sessions as SS
    monkeypatch.setenv("RSE_MOCK_GUARD_REJECT", "^CA_t0[0234567]$")
    cp, gp = _phase(tmp_path, monkeypatch)
    cj = json.loads(gp.candidates.read_text())
    for r in cj["rows"]:
        if r["name"] in ("CA_t01", "CAR_t01"):
            r["status"] = "failed" if r["kind"] == "editor" else "source_failed"
    gp.candidates.write_text(json.dumps(cj))
    try:
        rec = FL.run(cp, gp, mock=True, probe_gpus=[5, 6, 7])
    finally:
        SS.stop_service(gp, wait_s=60)
    by = {r["name"]: r for r in rec["ranked"]}
    assert rec["top"] == [] and rec["n_eligible"] == 0
    assert by["CA_t01"]["why"] == "status failed" and by["CA_t01"]["probe_pid"] is None
    assert by["CA_t01"]["random_status"] == "source_failed"
    assert all("degenerate" in by[n]["why"] for n in by if n != "CA_t01")


def test_filter_needs_candidates(tmp_path, monkeypatch):
    from rse.tests.test_rchain_sessions import make_gen
    cp, gp = make_gen(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="step sessions"):
        FL.run(cp, gp, mock=True, probe_gpus=[5, 6, 7])
