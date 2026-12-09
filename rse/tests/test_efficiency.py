"""Efficiency changes of iter-1 that must not alter any measured number (scripts/rse/README.md "Efficiency"):
fixed --max-loras, parallel adapter loads in the old per-server order, descriptive throughput figures beside the
unchanged stop rule, de-duplicated record reads in rse.reference / rse.score. Run: python3 -I -m pytest -q rse/tests
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

_ENV_KEYS = ("FW01_MODEL", "FW01_BUDGET", "RSI_GDN_PREFILL_BACKEND", "RSE_CONFIRM_THROUGHPUT")
_old = {k: os.environ.get(k) for k in _ENV_KEYS}
from rse import config as C  # noqa: E402
from rse import readouts as R  # noqa: E402
from rse import reference as REF  # noqa: E402
from rse import score as SC  # noqa: E402
from rse import smoke as SM  # noqa: E402


def _restore_env():
    for _k, _v in _old.items():
        if _v is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _v


_restore_env()


@pytest.fixture(autouse=True)
def _env_guard():
    yield
    _restore_env()


def _eb_rows(n_per_arm: int = 12) -> list[dict]:
    """An E_b-shaped allocation: raw-native editors, attr editors each with a random-attr partner."""
    rows = []
    for k in range(n_per_arm):
        rows.append({"name": f"raw_{k:02d}", "kind": "editor", "arm": "raw-native", "status": "ok"})
        rows.append({"name": f"attr_{k:02d}", "kind": "editor", "arm": "attr", "status": "ok"})
        rows.append({"name": f"rnd_{k:02d}", "kind": "random", "arm": "random-attr", "status": "ok",
                     "paired_with": f"attr_{k:02d}"})
    return rows


# ---------------------------------------------------------------- 1. fixed --max-loras
def test_max_loras_constant_covers_eb_and_refuses_overflow():
    rows = _eb_rows()
    rep = SC.assign_replicas(rows, 7)
    need = SC.check_max_loras(rows, rep, 7, fresh=True)          # largest stage, with a fresh reference
    assert max(need) == 6 + 2 + 1 == SC.MAX_LORAS
    assert max(SC.check_max_loras(rows, rep, 7, fresh=False)) == 8
    # E_a (8 history + 8 random-history) and the smoke shapes fit too
    ea = [{"name": f"h{k}", "kind": "editor", "arm": "history", "status": "ok"} for k in range(8)]
    ea += [{"name": f"r{k}", "kind": "random", "arm": "random-history", "status": "ok", "paired_with": f"h{k}"}
           for k in range(8)]
    assert max(SC.check_max_loras(ea, SC.assign_replicas(ea, 7), 7, fresh=True)) <= SC.MAX_LORAS
    # a stage that would need more on one replica refuses (here: the same allocation on 5 GPUs)
    with pytest.raises(SystemExit, match="above the fixed --max-loras"):
        SC.check_max_loras(rows, SC.assign_replicas(rows, 5), 5, fresh=False)
    # allocation-based: a row that failed to build still counts (outcome-independent)
    rows2 = [dict(r, status="failed") if r["name"] == "raw_00" else r for r in rows]
    assert SC.lora_slots_needed(rows2, rep, 7, False) == SC.lora_slots_needed(rows, rep, 7, False)


def test_max_loras_used_by_every_scoring_and_calibration_launch():
    """Both server starts use the constant, and --max-loras stays outside the runtime identity (job lock, run lock,
    reference import compare effective_args)."""
    from fw01 import gen as G
    src_s = (REPO / "rse" / "score.py").read_text()
    src_d = (REPO / "rse" / "degen.py").read_text()
    assert "max_loras=MAX_LORAS" in src_s and "max(per)" not in src_s
    assert "max_loras=MAX_LORAS" in src_d and "max_loras=4" not in src_d
    a = G.effective_args(["vllm", "serve", "/m", "--max-loras", "4", "--max-lora-rank", "64"])
    b = G.effective_args(["vllm", "serve", "/m", "--max-loras", str(SC.MAX_LORAS), "--max-lora-rank", "64"])
    assert a == b


# ---------------------------------------------------------------- 4. adapter loads: parallel, same order per server
class _FakeServer:
    def __init__(self, k, log):
        self.k, self.log = k, log
        self.endpoint = f"http://127.0.0.1:{9000 + k}/v1"

    def load_lora(self, name, path):
        self.log.setdefault(self.k, []).append((name, str(path)))


def _old_loads(srvs, ads, rep, n_rep, fresh):
    """The sequential loop rse.score.run used before (verbatim logic)."""
    for name in ads:
        if name in rep:
            srvs[rep[name]].load_lora(name, Path(ads[name]))
    for k in range(n_rep):
        srvs[k].load_lora(SC.DRIFT, Path(ads[SC.DRIFT]))
        srvs[k].load_lora(SC.TINY, Path(ads[SC.TINY]))
        if fresh:
            srvs[k].load_lora(SC.ZERO.format(k=k), Path(ads[SC.ZERO.format(k=k)]))


@pytest.mark.parametrize("fresh", [False, True])
def test_parallel_adapter_loads_keep_each_servers_order(fresh):
    rows = _eb_rows()
    rep = SC.assign_replicas(rows, 7)
    ads = {SC.DRIFT: "/a/zero", SC.TINY: "/a/tiny"}
    ads.update({SC.ZERO.format(k=k): "/a/zero" for k in range(7)})
    ads.update({r["name"]: f"/a/{r['name']}" for r in rows if r["name"] != "attr_03"})   # one over the cap
    old, new = {}, {}
    _old_loads([_FakeServer(k, old) for k in range(7)], ads, rep, 7, fresh)
    SC.load_adapters([_FakeServer(k, new) for k in range(7)], ads, rep, 7, fresh)
    assert old == new and sum(len(v) for v in new.values()) == sum(len(v) for v in old.values())


def test_parallel_adapter_load_error_is_raised():
    class Bad(_FakeServer):
        def load_lora(self, name, path):
            if self.k == 3:
                raise RuntimeError("load failed")
            super().load_lora(name, path)
    rows = _eb_rows(2)
    rep = SC.assign_replicas(rows, 7)
    ads = {SC.DRIFT: "/z", SC.TINY: "/t", **{r["name"]: "/x" for r in rows}}
    log = {}
    with pytest.raises(RuntimeError, match="load failed"):
        SC.load_adapters([Bad(k, log) for k in range(7)], ads, rep, 7, False)
    assert all(k in log for k in range(7) if k != 3)                 # the other replicas still finished


# ---------------------------------------------------------------- 6. descriptive timings; the rule is unchanged
def test_progress_busy_time_does_not_touch_the_watchdog(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(SC.time, "time", lambda: t[0])
    p = SC.Progress()
    a = p.begin("http://h:1/v1/chat/completions")
    t[0] = 110.0
    b = p.begin("http://h:1/v1/completions")                          # BF on the same replica: still one busy span
    t[0] = 120.0
    p.end(a, True)
    t[0] = 130.0
    p.end(b, True)
    c = p.begin("http://h:2/v1/chat/completions")
    t[0] = 135.0
    assert p.busy_seconds() == {"http://h:1/v1": 30.0, "http://h:2/v1": 5.0}
    assert p.inflight == {("http://h:1/v1", "natural"): 0, ("http://h:1/v1", "bf"): 0, ("http://h:2/v1", "natural"): 1}
    assert p.stalled(135.0 + 10, 9.0) == [("http://h:2/v1", "natural")]
    p.end(c, False)
    srvs = [type("S", (), {"endpoint": "http://h:1/v1"})(), type("S", (), {"endpoint": "http://h:2/v1/"})()]
    rec = SC.phase_record({"setup": 1.04, "generation": 20.0}, p, srvs)
    assert rec["generation_seconds"] == 20.0 and rec["busy_replica_seconds"] == 35.0
    assert rec["busy_seconds_per_replica"] == {"0": 30.0, "1": 5.0} and "NOT used" in rec["note"]
    assert SC.phase_record({"setup": 1.0}, None, [])["busy_replica_seconds"] is None


def _ledger(d: Path, lines: list[dict]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / SC.LEDGER).write_text("".join(json.dumps(x) + "\n" for x in lines))
    return d


@pytest.mark.parametrize("factor", [1.1, 2.0])
def test_generation_only_figure_is_descriptive_and_rule_verdict_unchanged(tmp_path, monkeypatch, factor):
    monkeypatch.delenv(C.THROUGHPUT_CONFIRM_ENV, raising=False)
    n = 1000
    secs = C.GPU_H_PER_TRAJ_EST * n * factor * 3600 / 7
    base = [{"type": "open", "attempt": "a1", "started_ts": 0, "gpus": 7},
            {"type": "close", "attempt": "a1", "seconds": round(secs, 1), "gpus": 7,
             "gpu_hours": round(secs * 7 / 3600, 4), "new_trajectories": n}]
    with_t = [base[0], dict(base[1], descriptive={"note": SC.DESCRIPTIVE_NOTE, "generation_seconds": secs / 2,
                                                  "busy_replica_seconds": secs * 7 / 4})]
    da, db = _ledger(tmp_path / "plain" / "s", base), _ledger(tmp_path / "timed" / "s", with_t)
    ra = SM.check_throughput([da], mock=False, out=tmp_path / "rep_a")
    rb = SM.check_throughput([db], mock=False, out=tmp_path / "rep_b")
    rule = SM.throughput_rule([db], mock=False, out=tmp_path / "rep_c")
    keys = ("pass", "measured_text", "ratio", "gpu_hours", "new_trajectories")
    assert {k: ra[k] for k in keys} == {k: rb[k] for k in keys} == {k: rule[k] for k in keys}
    assert ra["pass"] is (factor <= 1 + C.THROUGHPUT_TOLERANCE)
    if not ra["pass"]:                                   # the stop file and the required confirmation: same values
        assert json.loads((tmp_path / "rep_a" / "throughput_stop.json").read_text())["measured_text"] == \
            json.loads((tmp_path / "rep_b" / "throughput_stop.json").read_text())["measured_text"]
        assert ra["confirmation"]["required"].split("@")[0] == rb["confirmation"]["required"].split("@")[0]
        assert "generation_only_descriptive" not in json.loads((tmp_path / "rep_b" / "throughput_stop.json").read_text())
    g = rb["generation_only_descriptive"]
    assert list(rb)[-1] == "generation_only_descriptive" and "NOT used" in g["note"]
    assert abs(g["generation_gpu_h_per_trajectory"] - rb["measured_gpu_h_per_trajectory"] / 2) < 1e-6
    assert abs(g["busy_replica_h_per_trajectory"] - rb["measured_gpu_h_per_trajectory"] / 4) < 1e-6
    ga = ra["generation_only_descriptive"]
    assert ga["generation_gpu_h_per_trajectory"] is None and ga["lines_without_timing"] == 1
    # an open attempt: the rule still refuses; the descriptive field is only appended
    _ledger(tmp_path / "open" / "s", base + [{"type": "open", "attempt": "a2", "started_ts": 1, "gpus": 7}])
    ro = SM.check_throughput([tmp_path / "open" / "s"], mock=False, out=tmp_path / "rep_o")
    assert ro["pass"] is False and ro["problem"] and "generation_only_descriptive" in ro


# ---------------------------------------------------------------- 5. record reads de-duplicated, same values
def test_reference_fingerprint_single_read_matches_separate_reads(tmp_path):
    src = REF.make_mock_reference(tmp_path / "src", "P")
    for n in [REF.PARENT] + REF.zero_names():
        jd = src / "gen" / n
        fp, recs = REF._fingerprint_and_records(jd)
        assert fp == REF.job_fingerprint(jd)
        assert fp["records_sha256"] == REF._sha(jd / "records.jsonl")
        assert recs == R.load_records(jd)
    vs = REF.verify_source(src, "P", True, None)
    assert vs["source_sha256"] == {n: REF._sha(src / "gen" / n / "records.jsonl")
                                   for n in [REF.PARENT] + REF.zero_names()}
    man = REF.import_reference(src, "P", tmp_path / "score", True, None)
    recount = sum(len(json.loads(x)["samples"]) for n in man["files"] for x in
                  (tmp_path / "score" / "reference" / "gen" / n / "records.jsonl").read_text().splitlines()
                  if x.strip())
    assert man["n_trajectories"] == recount > 0
    # the checks still fire: an edited copy is refused on resume
    p = tmp_path / "score" / "reference" / "gen" / "zero_r1" / "records.jsonl"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(SystemExit, match="changed after import"):
        REF.import_reference(src, "P", tmp_path / "score", True, None)


def test_n_trajectories_known_counts_equal_a_fresh_count(tmp_path):
    out = tmp_path / "score"
    for name, n_items in (("a", 3), ("b", 5)):
        d = out / "gen" / name
        d.mkdir(parents=True)
        (d / "records.jsonl").write_text("".join(json.dumps({"id": f"i{k}", "samples": [{"j": 0}, {"j": 1}]}) + "\n"
                                                 for k in range(n_items)))
    full = SC.n_trajectories(out, False)
    known = {str(out / "gen" / "a"): 6}
    assert full == 16 == SC.n_trajectories(out, False, known=known)
    assert SC.n_trajectories(out, False, known={str(out / "gen" / "a"): 999}) == 999 + 10   # 'a' is not re-read


def test_stage_gate_runs_the_reference_check_through_scores_only():
    """gates.run no longer repeats REF.verify_manifest right after R.Scores, which runs it with the same arguments."""
    src = (REPO / "rse" / "gates.py").read_text()
    body = src.split("def run(")[1].split("def require(")[0]
    assert "verify_manifest(" not in body.replace("REF.verify_manifest of", "") and "R.Scores(score_dir)" in body
    rd = (REPO / "rse" / "readouts.py").read_text()
    assert 'REF.verify_manifest(self.ref_manifest, self.dir, self.cj["eval_set"]' in rd
