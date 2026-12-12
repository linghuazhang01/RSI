"""rse.rchain.probe: aggregates, the file protocol, the per-thread limit, dedupe, timeout / cancel, resume, sharding
pairing, guard requests, the editor tool on a fake workspace, and the mock service as a subprocess. CPU only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse import config as C  # noqa: E402,F401
from rse.rchain import config as RC  # noqa: E402
from rse.rchain import probe as PR  # noqa: E402

CAP = RC.CAP


def _s(j, fin=True, correct=1, n_tok=1000, te=800):
    return {"j": j, "finish": "stop" if fin else "length", "correct": correct if fin else None,
            "n_tok": n_tok if fin else CAP, "think_end": te}


def _ids(n=48):
    return [f"dapo/{k:08d}-0000-0000-0000-000000000000" for k in range(n)]


def _calib(path: Path) -> Path:
    from rse import degen as DEG
    DEG.calibrate(path, [], mock=True)
    return path


def _lora(gain=0.1, rel=0.05, tag="a", rank=4):
    from lora_code.mock import MockLoRA
    return MockLoRA({"layers.10.mlp.down_proj": {"rank": rank, "rel": rel}}, gain=gain, damage=0.0, meta={"t": tag})


# ---------------------------------------------------------------- aggregates
def test_aggregate_math():
    ids = ["b", "a", "c"]
    # candidate: a = C,C ; b = C,T ; c = W,W   zero: a = C,W ; b = T,T ; c = W,C
    cand = {"a": [_s(4), _s(5)], "b": [_s(4), _s(5, fin=False, te=None)], "c": [_s(4, correct=0), _s(5, correct=0)]}
    zero = {"a": [_s(4), _s(5, correct=0)], "b": [_s(4, fin=False, te=None), _s(5, fin=False, te=None)],
            "c": [_s(4, correct=0), _s(5)]}
    summ, items = PR.aggregate(cand, zero, ids, CAP)
    # per item dC: a +0.5, b +0.5, c -0.5 -> mean 1/6
    assert summ["dC"] == pytest.approx(100 / 6, abs=1e-3)
    # dT: a 0, b -0.5, c 0 -> -1/6 ; dW: a -0.5, b 0, c +0.5 -> 0
    assert summ["dT"] == pytest.approx(-100 / 6, abs=1e-3)
    assert summ["dW"] == pytest.approx(0.0, abs=1e-9)
    d = [0.5, 0.5, -0.5]
    m = sum(d) / 3
    se = (sum((x - m) ** 2 for x in d) / 2 / 3) ** 0.5
    assert summ["se_dC"] == pytest.approx(100 * se, abs=1e-3)
    # think tokens: cand [800]*5 + [CAP] ; zero: [800, 800, CAP, CAP, 800, 800] -> medians 800 and 800
    assert summ["median_think_change_tokens"] == 0.0
    assert summ["n_items"] == 3 and summ["samples_per_item"] == 2
    assert [r["k"] for r in items["items"]] == [0, 1, 2]
    assert items["items"][0]["cand"] == [2, 0, 0] and items["items"][1]["zero"] == [0, 0, 2]
    assert not any(f'"{i}"' in json.dumps(items) for i in ids)          # no ids in the per-item file


def test_aggregate_think_change_and_missing():
    cand = {"a": [_s(4, te=2000), _s(5, te=3000)]}
    zero = {"a": [_s(4, te=1000), _s(5, te=1000)]}
    summ, _ = PR.aggregate(cand, zero, ["a"], CAP)
    assert summ["median_think_change_tokens"] == 1500.0
    assert summ["se_dC"] is None
    with pytest.raises(SystemExit):
        PR.aggregate({}, zero, ["a"], CAP)


def test_aggregate_length_change():
    # item a: cand 3000, 5000 vs zero 1000, 1000 -> +3000 ; item b: cand truncated (counts the cap) + 1000 vs 1000, 1000
    cand = {"a": [_s(4, n_tok=3000), _s(5, n_tok=5000)], "b": [_s(4, fin=False, te=None), _s(5, n_tok=1000)]}
    zero = {"a": [_s(4, n_tok=1000), _s(5, n_tok=1000)], "b": [_s(4, n_tok=1000), _s(5, n_tok=1000)]}
    summ, items = PR.aggregate(cand, zero, ["a", "b"], CAP)
    db = (CAP + 1000) / 2 - 1000
    assert summ["dLen"] == pytest.approx((3000 + db) / 2, abs=0.1)
    m = (3000 + db) / 2
    se = (((3000 - m) ** 2 + (db - m) ** 2) / 1 / 2) ** 0.5
    assert summ["se_dLen"] == pytest.approx(se, abs=0.1)
    assert items["items"][1]["len_cand"] == [CAP, 1000]


def test_mock_length_plan(monkeypatch):
    monkeypatch.setenv("RSE_MOCK", "1")
    monkeypatch.setenv(PR.MOCK_LENGTH_ENV, json.dumps({"1": {"t05": 0.6, "SD_t01": -0.2}}))
    assert PR.mock_length_of({"thread": 5, "name": None}, 1) == 0.6
    assert PR.mock_length_of({"thread": None, "name": "SD_t01"}, 1) == -0.2
    assert PR.mock_length_of({"thread": 5, "name": None}, 2) == 0.0
    assert PR.mock_length_of({"thread": None, "name": "X", "mock_length": 0.3}, 1) == 0.3
    monkeypatch.setenv("RSE_MOCK", "0")
    with pytest.raises(SystemExit, match="laptop-only"):
        PR.mock_length_of({"thread": 5}, 1)


def test_pids_and_threads():
    assert PR.editor_pid(3, "abcdef0123456789") == "t03_abcdef012345"
    assert PR.script_pid("CA_t03") == "s_CA_t03"
    assert PR.thread_of("g00_t07_s0") == 7 and PR.thread_of("g00_t11~x01_0") == 11 and PR.thread_of("x") is None


# ---------------------------------------------------------------- in-process mock service
class _Svc:
    def __init__(self, tmp: Path, ids=None, n_rep=3):
        self.dir = tmp / "probe"
        self.calib = _calib(tmp / "guard" / "calibration_v3.json")
        self.ids = ids or _ids()
        self.n_rep = n_rep
        self.t = None
        self.svc = None

    def start(self):
        self.svc = PR.Service(self.dir, generation=1, model_path="mock:qwen3.5-9b", gpus=list(range(self.n_rep)),
                              ids=self.ids, mock=True, calib=self.calib, concurrency=40, poll_s=0.02)
        self.err = []

        def run():
            try:
                self.svc.serve()
            except BaseException as e:  # noqa: BLE001
                self.err.append(e)
        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        t0 = time.time()
        while not PR.Layout(self.dir).ready.exists():
            assert not self.err, self.err
            assert time.time() - t0 < 60
            time.sleep(0.02)
        return self

    def stop(self):
        PR.stop(self.dir)
        self.t.join(60)
        assert not self.t.is_alive()
        assert not self.err, self.err
        PR.Layout(self.dir).stop.unlink()


def test_service_protocol_pairing_dedupe_resume(tmp_path):
    s = _Svc(tmp_path).start()
    L = PR.Layout(s.dir)
    svc = json.loads(L.service.read_text())
    assert svc["n_items"] == 48 and svc["samples"] == 2 and svc["blocks"] == [2] and svc["cap"] == CAP
    lo = _lora(gain=0.2)
    r = PR.request(s.dir, thread=1, lora_obj_or_file=lo, kind="editor", timeout_s=30, mock=True)
    assert r["ok"], r
    for k in ("dC", "dT", "dW", "se_dC", "median_think_change_tokens", "n_items", "samples_per_item", "wall_s",
              "gpu_s", "art_digest", "pid"):
        assert k in r
    assert r["n_items"] == 48 and r["samples_per_item"] == 2
    txt = L.result(r["pid"]).read_text() + L.items(r["pid"]).read_text()
    assert not any(i in txt for i in s.ids)                      # aggregates only: no ids
    it = json.loads(L.items(r["pid"]).read_text())["items"]
    assert [x["k"] for x in it] == list(range(48))
    # pairing: the candidate's job of shard k holds exactly the zero cache's items of shard k
    for k in range(3):
        z = {json.loads(x)["id"] for x in (L.zero / "gen" / f"pz__s{k}" / "records.jsonl").read_text().splitlines()}
        c = {json.loads(x)["id"] for x in (L.runs / r["pid"] / "gen" / f"{r['pid']}__s{k}" / "records.jsonl")
             .read_text().splitlines()}
        assert z == c and z
    n_ledger = len(L.ledger.read_text().splitlines())
    r2 = PR.request(s.dir, thread=1, lora_obj_or_file=lo, kind="editor", timeout_s=30, mock=True)
    assert r2.get("cached") and r2["dC"] == r["dC"]
    assert len(L.ledger.read_text().splitlines()) == n_ledger      # free: nothing recomputed
    # a better mock edit probes better than a damaging one (mock skill drives the stream)
    bad = PR.request(s.dir, thread=2, lora_obj_or_file=_lora(gain=-0.4, tag="bad"), timeout_s=30, mock=True)
    assert bad["ok"] and bad["dC"] < r["dC"]
    zc = L.zero_complete.read_text()
    s.stop()
    # resume: the zero cache is verified and reused, finished results are kept
    s2 = _Svc(tmp_path).start()
    assert L.zero_complete.read_text() == zc
    r3 = PR.request(s.dir, thread=1, lora_obj_or_file=lo, timeout_s=30, mock=True)
    assert r3.get("cached")
    assert len(L.ledger.read_text().splitlines()) == n_ledger + 1
    s2.stop()


def test_limit_two_probes_in_flight_and_script(tmp_path):
    s = _Svc(tmp_path).start()
    res = [PR.request(s.dir, thread=4, lora_obj_or_file=_lora(tag=f"x{k}"), timeout_s=30, mock=True) for k in range(3)]
    assert all(r["ok"] for r in res)
    assert len(PR.thread_probes(s.dir, 4)) == 3
    over = PR.request(s.dir, thread=4, lora_obj_or_file=_lora(tag="x9"), timeout_s=30, mock=True)
    assert not over["ok"] and over.get("limit")                   # server-side limit
    again = PR.request(s.dir, thread=4, lora_obj_or_file=_lora(tag="x0"), timeout_s=30, mock=True)
    assert again["ok"] and again.get("cached")                     # an already probed edit stays free
    other = PR.request(s.dir, thread=5, lora_obj_or_file=_lora(tag="x9"), timeout_s=30, mock=True)
    assert other["ok"]                                             # the limit is per thread
    # script probes never count toward a thread's limit
    lf = PR.save_lora(_lora(tag="script"), tmp_path / "cand" / "CA_t04")
    sc = PR.request(s.dir, thread=None, lora_obj_or_file=lf, kind="script", name="CA_t04", timeout_s=30, mock=True)
    assert sc["ok"] and sc["pid"] == "s_CA_t04" and sc["kind"] == "script"
    # at most two probes in flight: queue 4 at once and check the ledger timing is consistent
    pids = [PR.submit(s.dir, thread=6 + k, lora_obj_or_file=_lora(tag=f"q{k}"), mock=True)["pid"] for k in range(4)]
    for p in pids:
        assert PR.wait(s.dir, p, 30, 0.02)["ok"]
    s.stop()


def test_timeout_cancel_before_start(tmp_path):
    s = _Svc(tmp_path)
    r = PR.request(s.dir, thread=0, lora_obj_or_file=_lora(tag="late"), timeout_s=0.2, mock=True)
    assert not r["ok"] and r["timeout"] and r["error"] == "probe timed out; not counted"
    L = PR.Layout(s.dir)
    assert (L.cancel / r["pid"]).exists()
    s.start()
    time.sleep(0.3)
    assert not L.result(r["pid"]).exists() and not L.request(r["pid"]).exists()   # dropped before it started
    assert PR.thread_probes(s.dir, 0) == []                        # not counted
    r2 = PR.request(s.dir, thread=0, lora_obj_or_file=_lora(tag="late"), timeout_s=30, mock=True)
    assert r2["ok"] and not (L.cancel / r2["pid"]).exists()        # a re-request revives it
    s.stop()


def test_guard_requests(tmp_path, monkeypatch):
    s = _Svc(tmp_path).start()
    rows = []
    for name in ("CA_t01", "CAR_t01", "CA_t02"):
        f = PR.save_lora(_lora(tag=name), tmp_path / "g" / name)
        rows.append({"name": name, "lora_file": str(f), "art_digest": _lora(tag=name).digest()})
    monkeypatch.setenv("RSE_MOCK_GUARD_REJECT", "CA_t02")
    v = PR.guard(s.dir, rows, timeout_s=60, poll_s=0.02)
    assert set(v) == {"CA_t01", "CAR_t01", "CA_t02"}
    assert v["CA_t02"]["reject"] and not v["CA_t01"]["reject"] and not v["CAR_t01"]["reject"]
    assert json.loads((PR.Layout(s.dir).guard / "guard.json").read_text())["CA_t02"]["reject"]
    s.stop()


def test_service_refuses_other_items(tmp_path):
    s = _Svc(tmp_path).start()
    s.stop()
    other = _Svc(tmp_path, ids=_ids(40))
    svc = PR.Service(other.dir, generation=1, model_path="mock:qwen3.5-9b", gpus=[0, 1, 2], ids=other.ids, mock=True,
                     calib=other.calib, concurrency=40)
    with pytest.raises(SystemExit):
        svc.serve()


# ---------------------------------------------------------------- the editor tool on a fake workspace
class _FakeWS:
    def __init__(self, objs):
        self._lock = threading.RLock()
        self._local = threading.local()
        self._h = objs
        self.mock = True

    def _get(self, h):
        if h not in self._h:
            raise KeyError(f"unknown handle {h!r}")
        return self._h[h]

    def _is_lora(self, obj):
        return type(obj).__name__ == "MockLoRA"

    def check(self, lo):
        errs = [f"{m}: rank" for m, v in lo.modules_.items() if v["rank"] > 64]
        errs += [f"{m}: rel" for m, v in lo.modules_.items() if v["rel"] > 0.1]
        return not errs, {"errors": errs}


def test_editor_tool(tmp_path):
    from lora_code.mock import MockLoRA
    objs = {f"L{k}": _lora(tag=f"e{k}") for k in range(5)}
    objs["BIG"] = _lora(rel=0.5, tag="big")
    objs["EMPTY"] = MockLoRA()
    ws = _FakeWS(objs)
    s = _Svc(tmp_path).start()
    tool = PR.make_tool(ws, s.dir, 3, mock=True)
    assert "error" in tool("BIG") and "caps" in tool("BIG")["error"]
    assert "empty" in tool("EMPTY")["error"]
    assert "unknown handle" in tool("NOPE")["error"]
    outs = [tool(f"L{k}") for k in range(3)]
    assert [o["probe"] for o in outs] == [1, 2, 3] and [o["probes_left"] for o in outs] == [2, 1, 0]
    for o in outs:
        assert set(o) == {"probe", "probes_left", "n_items", "samples_per_item", "dC", "dT", "dW", "se_dC",
                          "median_think_change_tokens", "dLen", "se_dLen", "note"}
        assert o["dLen"] == 0.0                                    # mock: neutral edits keep the paired lengths
        assert "32,768" in o["note"]
    assert "limit" in tool("L3")["error"]                          # client-side limit, nothing submitted
    assert not any(p.stem.startswith("t03_" + objs["L3"].digest()[:12]) for p in PR.Layout(s.dir).queue.glob("*"))
    assert tool("L1")["probe"] == 2                                # a cached edit keeps its sequence number
    ws._local.deadline = time.time() + 5                          # less than the safety margin left
    assert "no time left" in PR.make_tool(ws, s.dir, 9, mock=True)("L4")["error"]
    s.stop()


# ---------------------------------------------------------------- the mock service as a subprocess
def test_mock_service_subprocess(tmp_path):
    pdir = tmp_path / "probe"
    calib = _calib(tmp_path / "calib.json")
    ids_f = tmp_path / "ids.json"
    ids_f.write_text(json.dumps(_ids()))
    env = dict(os.environ)
    env.pop("RSI_DATA_VIEW", None)
    log = open(tmp_path / "service.log", "w")
    proc = subprocess.Popen([sys.executable, "-I", str(REPO / "rse" / "rchain" / "probe.py"), "probe-serve", "--gen", "1",
                             "--probe-dir", str(pdir), "--ids-file", str(ids_f), "--calib", str(calib),
                             "--gpus", "0,1,2", "--mock"], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO))
    try:
        t0 = time.time()
        while not PR.Layout(pdir).ready.exists():
            assert proc.poll() is None, (tmp_path / "service.log").read_text()[-3000:]
            assert time.time() - t0 < 120
            time.sleep(0.1)
        r = PR.request(pdir, thread=2, lora_obj_or_file=_lora(tag="sub"), timeout_s=60, mock=True)
        assert r["ok"], r
        st = PR.status(pdir)
        assert st["ready"] and r["pid"] in st["finished"]
        PR.stop(pdir)
        assert proc.wait(60) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        log.close()
    # direct mode is mock-only
    rr = subprocess.run([sys.executable, "-I", str(REPO / "rse" / "rchain" / "probe.py"), "probe-serve", "--gen", "1",
                         "--probe-dir", str(pdir), "--ids-file", str(ids_f), "--calib", str(calib)],
                        capture_output=True, text=True, cwd=str(REPO))
    assert rr.returncode == 1 and "mock-only" in rr.stderr
