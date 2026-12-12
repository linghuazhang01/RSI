"""rchain closed-loop probe tool (idea.md 2.2; spec section 6): a file-queue service that scores a candidate edit on a
fixed probe subset of the screen role while the editor sessions run, and the client functions the editor tool, the
filter and the scripts use.

Service (one per generation, its own process on the probe GPUs, started by rse.rchain.sessions before the session
launch):

    python -I rse/rchain/cli.py probe-serve --domain D --chain-dir R --gen g --gpus <PROBE_GPUS> [--mock]

    probe/service.json   sealed: generation, model (M_g) path + fingerprint, gpus, probe ids hash, n_items 48,
                         samples 2, blocks [2], cap, concurrency, guard calibration
    probe/zero/          the zero-adapter cache 'pz' on the 48 probe items (blocks [2], sharded over the probe replicas
                         by rse.i2.score.shard_of; gen/pz__s<k>/), probe/zero/complete.json
    probe/ready          written once the servers are up and the zero cache is complete
    probe/queue/<pid>.json   requests (FIFO by submission time; at most PROBE_MAX_CONCURRENT probes in flight)
    probe/cancel/<pid>   a request not started yet is dropped; a running probe finishes and is cached
    probe/runs/<pid>/    the probe's exported PEFT dir and job dirs (gen/<pid>__s<k>/, same shards as the zero cache)
    probe/results/<pid>.json        aggregates only: dC, dT, dW (points), se_dC, median think change, dLen / se_dLen
                                    (change in mean generated tokens and its paired by-item SE), n, wall / GPU s
    probe/results/<pid>.items.json  per item (index into the sorted probe ids; no id, no text): C/W/T counts of the
                                    candidate and the zero cache, think lengths, generated lengths (the cards'
                                    bootstrap reads it)

Readouts at 48 items x 2 samples: the change in mean generated length is the high-signal readout (an edit that
derails generation moves it by thousands of tokens against a noise of a few hundred: iter-1 neutral edits +/-700,
catastrophic +3,700 to +11,000), while dC has a standard error of 3-4 points. The filter rejects a mean-length increase
above rse.rchain.config.LENGTH_INCREASE_MAX_TOKENS ('length_increase').
    probe/guard/         guard requests (rse.degen.check with the generation's calibration, controls on every replica)
    probe/ledger.jsonl   one line per probe / guard (pid, kind, wall_s, gpu_s, queue_wait_s)
    probe/stop           the service exits once the queue is drained (servers stopped in finally)

Pairing: a probe item's candidate samples and its zero samples come from the same replica (same shard map), the same
sample seeds (blocks [2]) and the same server processes (common random numbers within replica). The zero cache is
computed once at service start, not interleaved with each probe: probes only rank candidates, the decision is the
gate's (concurrent references).

Editor tool (registered by rse.rchain.hooks on every exploration ToolAPI, never on the final program api):
api.probe(lora) -> {'probe', 'probes_left', 'n_items', 'samples_per_item', 'dC', 'dT', 'dW', 'se_dC',
'median_think_change_tokens', 'dLen', 'se_dLen', 'note'} or {'error': ...}. At most PROBE_MAX_PER_SESSION distinct edits per thread
(client and server enforce it); re-probing an edit already probed returns its cached result for free; a timed-out
probe, a failed probe, an over-cap or empty edit is not counted.

RPC timeout (checked in eval/rsicore/sandbox.py and _sandbox_child.py): the sandbox child waits for a tool reply with
a blocking readline (no per-call timeout) and the parent serves tool calls synchronously; the only limit is the
run_python call's wall clock (editor.explore.timeout_s, capped by the proposal's wall time), checked between RPC
messages. A blocking api.probe therefore works when editor.explore.timeout_s >= PROBE_TIMEOUT_S + margin, which
rse.rchain.sessions sets (PROBE_TIMEOUT_S + 300); the tool never waits past the call's own deadline. No
probe_submit / probe_result fallback is needed.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

NOTE = ("percentage points vs the current model on {n} screen problems with the same seeds; truncation at {cap:,} "
        "tokens counts as a failure")
GUARD_PREFIX = "guard_"


# ---------------------------------------------------------------- constants / small helpers
def RC():
    from rse.rchain import config as _RC
    return _RC


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _sha_ids(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def _sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(p, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)


def _read(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def _sealed(obj: dict) -> dict:
    body = json.loads(json.dumps({k: v for k, v in obj.items() if k != "record_sha256"}, default=str))
    return dict(body, record_sha256=_sha(body))


def _check_sealed(d: dict, where) -> dict:
    if _sha({k: v for k, v in d.items() if k != "record_sha256"}) != d.get("record_sha256"):
        raise SystemExit(f"rse.rchain.probe: {where} was edited after it was written")
    return d


class Layout:
    """The files of one probe dir (gens/gNN/probe)."""

    def __init__(self, probe_dir):
        self.root = Path(probe_dir)
        self.service = self.root / "service.json"
        self.zero = self.root / "zero"
        self.zero_complete = self.zero / "complete.json"
        self.ready = self.root / "ready"
        self.queue = self.root / "queue"
        self.cancel = self.root / "cancel"
        self.results = self.root / "results"
        self.runs = self.root / "runs"
        self.work = self.root / "work"
        self.guard = self.root / "guard"
        self.ledger = self.root / "ledger.jsonl"
        self.stop = self.root / "stop"
        self.log = self.root / "service.log"
        self.failed = self.root / "failed.json"

    def result(self, pid: str) -> Path:
        return self.results / f"{pid}.json"

    def items(self, pid: str) -> Path:
        return self.results / f"{pid}.items.json"

    def request(self, pid: str) -> Path:
        return self.queue / f"{pid}.json"


def editor_pid(thread: int, digest: str) -> str:
    return f"t{int(thread):02d}_{str(digest)[:12]}"


def script_pid(name: str) -> str:
    return f"s_{name}"


def thread_of(cid_or_tag) -> int | None:
    """Thread index of a session cid / exploration tag ('g00_t03_...' -> 3)."""
    s = str(cid_or_tag or "")
    if "_t" not in s:
        return None
    try:
        return int(s.split("_t", 1)[1].split("_", 1)[0].split("~", 1)[0])
    except ValueError:
        return None


# ---------------------------------------------------------------- LoRA objects on disk
def _is_mock_obj(obj) -> bool:
    return type(obj).__name__ in ("MockLoRA", "MockWeightEdit") or hasattr(obj, "modules_")


def save_lora(obj, path_stem: Path) -> Path:
    """Save a LoRA object (mock: json, real: raw safetensors) next to `path_stem` -> the file."""
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    if _is_mock_obj(obj):
        p = path_stem.with_suffix(".json")
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(obj.to_json()))
        os.replace(tmp, p)
    else:
        p = path_stem.with_suffix(".safetensors")
        obj.save_raw(p)
    return p


def load_lora(path: Path, mock: bool):
    path = Path(path)
    if mock or path.suffix == ".json":
        from lora_code.mock import MockLoRA
        return MockLoRA.from_json(json.loads(path.read_text()))
    from lora_code.primitives.lora import LoRA
    return LoRA.load_raw(path)


def lora_facts(obj) -> dict:
    """modules / max_rank / mock skill (MockLoRA gain - damage) / mock rel_max of a LoRA object."""
    out = {"modules": sorted(obj.modules()), "max_rank": int(obj.max_rank()) if obj.modules() else 0}
    if _is_mock_obj(obj):
        out["mock_skill"] = round(float(getattr(obj, "gain", 0.0)) - float(getattr(obj, "damage", 0.0)), 6)
        out["rel_max"] = max((float(v.get("rel", 0.0)) for v in obj.modules_.values()), default=0.0)
        ml = (getattr(obj, "meta", None) or {}).get("mock_length")
        out["mock_length"] = float(ml) if ml is not None else None
    return out


MOCK_LENGTH_ENV = "RSE_RCHAIN_MOCK_LENGTH"


def mock_length_of(req: dict, g: int) -> float:
    """Mock only: the length multiplier - 1 of a probe request: $RSE_RCHAIN_MOCK_LENGTH {"<g>": {"<name>" | "tNN":
    x}} (editor probes are matched by their thread 'tNN', script probes by the candidate name), else the LoRA's own
    meta 'mock_length' (scripted seeds), else 0 (the zero cache's lengths exactly: fw01.gen pairs the mock length
    stream by item and seed when a job carries mock_length)."""
    v = os.environ.get(MOCK_LENGTH_ENV)
    if v:
        if os.environ.get("RSE_MOCK") != "1":
            raise SystemExit(f"rse.rchain.probe: {MOCK_LENGTH_ENV} is a laptop-only switch (RSE_MOCK=1)")
        plan = (json.loads(v) or {}).get(str(int(g))) or {}
        keys = [req.get("name")] + ([f"t{int(req['thread']):02d}"] if req.get("thread") is not None else [])
        for k in keys:
            if k in plan:
                return float(plan[k])
    return float(req.get("mock_length") or 0.0)


# ---------------------------------------------------------------- aggregates (pure)
def think_tokens(s: dict) -> int:
    """Thinking length of a sample: think_end when the thinking closed, else every generated token."""
    te = s.get("think_end")
    return int(te) if te is not None else int(s.get("n_tok") or 0)


def cwt_counts(samples: list, cap: int) -> list:
    from rse.i2.outcomes import outcome
    c = {"C": 0, "W": 0, "T": 0}
    for s in samples:
        c[outcome(s, cap)] += 1
    return [c["C"], c["W"], c["T"]]


def gen_tokens(s: dict, cap: int) -> int:
    """Generated tokens of a sample (a truncated sample counts the cap)."""
    return min(int(s.get("n_tok") or 0), int(cap))


def aggregate(cand: dict, zero: dict, ids: list, cap: int) -> tuple[dict, dict]:
    """Paired aggregates of a candidate's probe samples vs the zero cache on the same items -> (summary, items).
    dC / dT / dW = 100 x mean over items of (candidate rate - zero rate); se_dC = paired by-item SE (points);
    median_think_change_tokens = median think length of the candidate samples minus that of the zero samples;
    dLen = mean over items of (mean generated tokens of the candidate's samples - that of the zero samples), se_dLen
    its paired by-item SE (tokens; a truncated sample counts the cap).
    items = {'items': [{k, cand [C,W,T], zero [C,W,T], think_cand, think_zero, len_cand, len_zero}]} with k the index
    into sorted(ids)."""
    ids = sorted(ids)
    miss = [i for i in ids if not cand.get(i) or not zero.get(i)]
    if miss:
        raise SystemExit(f"rse.rchain.probe: {len(miss)} probe item(s) without samples")
    dc, dt, dw, tc, tz, rows, dl = [], [], [], [], [], [], []
    for k, i in enumerate(ids):
        a, b = cwt_counts(cand[i], cap), cwt_counts(zero[i], cap)
        na, nb = sum(a), sum(b)
        dc.append(a[0] / na - b[0] / nb)
        dw.append(a[1] / na - b[1] / nb)
        dt.append(a[2] / na - b[2] / nb)
        ta = [think_tokens(s) for s in sorted(cand[i], key=lambda s: int(s["j"]))]
        tb = [think_tokens(s) for s in sorted(zero[i], key=lambda s: int(s["j"]))]
        la = [gen_tokens(s, cap) for s in sorted(cand[i], key=lambda s: int(s["j"]))]
        lb = [gen_tokens(s, cap) for s in sorted(zero[i], key=lambda s: int(s["j"]))]
        dl.append(sum(la) / len(la) - sum(lb) / len(lb))
        tc += ta
        tz += tb
        rows.append({"k": k, "cand": a, "zero": b, "think_cand": ta, "think_zero": tb, "len_cand": la, "len_zero": lb})
    n = len(ids)

    def mean(x):
        return sum(x) / len(x)
    def se_of(x):
        mx = mean(x)
        return (sum((v - mx) ** 2 for v in x) / (n - 1) / n) ** 0.5 if n > 1 else None
    m = mean(dc)
    se = se_of(dc)
    sl = se_of(dl)
    summ = {"n_items": n, "samples_per_item": len(next(iter(cand.values()))),
            "dC": round(100.0 * m, 3), "dT": round(100.0 * mean(dt), 3), "dW": round(100.0 * mean(dw), 3),
            "se_dC": round(100.0 * se, 3) if se is not None else None,
            "median_think_change_tokens": round(statistics.median(tc) - statistics.median(tz), 1),
            "dLen": round(mean(dl), 1), "se_dLen": round(sl, 1) if sl is not None else None,
            "cand_C_pct": round(100.0 * sum(r["cand"][0] for r in rows) / max(1, sum(sum(r["cand"]) for r in rows)), 2),
            "zero_C_pct": round(100.0 * sum(r["zero"][0] for r in rows) / max(1, sum(sum(r["zero"]) for r in rows)), 2)}
    return summ, {"items": rows}


# ---------------------------------------------------------------- client
def thread_probes(probe_dir, thread: int) -> list[dict]:
    """The thread's counted probes: editor results that finished ok, one per distinct digest, oldest first."""
    L = Layout(probe_dir)
    out, seen = [], set()
    rows = []
    for p in sorted(L.results.glob("t*.json")) if L.results.exists() else []:
        if p.name.endswith(".items.json"):
            continue
        r = _read(p) or {}
        if r.get("kind") == "editor" and r.get("thread") == int(thread) and r.get("ok"):
            rows.append(r)
    for r in sorted(rows, key=lambda r: (float(r.get("finished_ts") or 0.0), r.get("pid") or "")):
        if r["art_digest"] not in seen:
            seen.add(r["art_digest"])
            out.append(r)
    return out


def submit(probe_dir, *, thread: int | None, lora_obj_or_file, kind: str = "editor", name: str | None = None,
           digest: str | None = None, cid: str | None = None, mock: bool = False) -> dict:
    """Write a probe request (idempotent). -> {'pid', 'cached': result | None}."""
    if kind not in ("editor", "script"):
        raise ValueError(f"probe kind {kind!r}")
    L = Layout(probe_dir)
    obj = None
    if isinstance(lora_obj_or_file, (str, Path)):
        lora_file = Path(lora_obj_or_file)
        if digest is None:
            obj = load_lora(lora_file, mock)
            digest = obj.digest()
    else:
        obj = lora_obj_or_file
        digest = digest or obj.digest()
        lora_file = None
    if kind == "editor":
        if thread is None:
            raise ValueError("an editor probe needs its thread")
        pid = editor_pid(thread, digest)
    else:
        if not name:
            raise ValueError("a script probe needs the candidate name")
        pid = script_pid(name)
    res = _read(L.result(pid))
    if res is not None and res.get("art_digest") == digest and res.get("ok"):
        return {"pid": pid, "cached": res}
    if res is not None:
        # a FAILED (or other-digest) result is never served from the cache (impl audit finding 6): it is removed and
        # the request is written again, so a retry / resume recomputes it
        L.result(pid).unlink(missing_ok=True)
        L.items(pid).unlink(missing_ok=True)
        L.request(pid).unlink(missing_ok=True)
    if lora_file is None or kind == "editor":
        src = obj if obj is not None else load_lora(lora_file, mock)
        lora_file = save_lora(src, L.work / pid / "lora")
    facts = lora_facts(obj if obj is not None else load_lora(lora_file, mock))
    (L.cancel / pid).unlink(missing_ok=True)       # a re-request after a timeout revives a dropped request
    req = {"pid": pid, "kind": kind, "thread": thread, "name": name, "cid": cid, "lora_file": str(lora_file),
           "art_digest": digest, "modules": facts["modules"], "max_rank": facts["max_rank"],
           "mock_skill": facts.get("mock_skill"), "rel_max": facts.get("rel_max"),
           "mock_length": facts.get("mock_length"),
           "submitted": time.time(), "submitted_utc": time.strftime("%FT%TZ", time.gmtime())}
    if not L.request(pid).exists():
        _dump(L.request(pid), req)
    return {"pid": pid, "cached": None}


def wait(probe_dir, pid: str, timeout_s: float, poll_s: float | None = None, digest: str | None = None) -> dict | None:
    L = Layout(probe_dir)
    poll = poll_s if poll_s is not None else 2.0
    t_end = time.time() + max(0.0, float(timeout_s))
    while True:
        r = _read(L.result(pid))
        if r is not None and (digest is None or r.get("art_digest") == digest):
            return r
        if L.failed.exists():
            return {"pid": pid, "ok": False, "error": f"probe service failed: {(_read(L.failed) or {}).get('error')}"}
        if time.time() >= t_end:
            return None
        time.sleep(poll)


def request(probe_dir, *, thread: int | None, lora_obj_or_file, kind: str = "editor", name: str | None = None,
            timeout_s: float | None = None, mock: bool = False, digest: str | None = None, cid: str | None = None,
            poll_s: float | None = None) -> dict:
    """Submit and wait (blocking). -> the result dict, or {'ok': False, 'error': 'probe timed out; not counted',
    'timeout': True} (a cancel marker is written; a probe already running still finishes and is cached)."""
    timeout_s = RC().PROBE_TIMEOUT_S if timeout_s is None else float(timeout_s)
    s = submit(probe_dir, thread=thread, lora_obj_or_file=lora_obj_or_file, kind=kind, name=name, digest=digest,
               cid=cid, mock=mock)
    if s["cached"] is not None:
        return dict(s["cached"], cached=True)
    r = wait(probe_dir, s["pid"], timeout_s, poll_s if poll_s is not None else (0.05 if mock else 2.0))
    if r is None:
        L = Layout(probe_dir)
        L.cancel.mkdir(parents=True, exist_ok=True)
        (L.cancel / s["pid"]).write_text(time.strftime("%FT%TZ", time.gmtime()))
        return {"pid": s["pid"], "ok": False, "timeout": True, "error": "probe timed out; not counted"}
    return r


def guard(probe_dir, rows: list[dict], timeout_s: float | None = None, poll_s: float | None = None) -> dict:
    """Degeneracy guard (v3, the generation's calibration) of rows [{name, lora_file, art_digest}] on the probe
    servers -> {name: {reject, n_bad, n_stable, calibration}}. Blocking."""
    L = Layout(probe_dir)
    L.queue.mkdir(parents=True, exist_ok=True)
    n = 1 + sum(1 for _ in L.queue.glob(f"{GUARD_PREFIX}*.json")) + sum(
        1 for p in (L.results.glob(f"{GUARD_PREFIX}*.json") if L.results.exists() else []))
    pid = f"{GUARD_PREFIX}{n}"
    while L.request(pid).exists() or L.result(pid).exists():
        n += 1
        pid = f"{GUARD_PREFIX}{n}"
    _dump(L.request(pid), {"pid": pid, "kind": "guard", "rows": [dict(r) for r in rows], "submitted": time.time(),
                           "submitted_utc": time.strftime("%FT%TZ", time.gmtime())})
    timeout_s = 4 * RC().PROBE_TIMEOUT_S if timeout_s is None else float(timeout_s)
    r = wait(probe_dir, pid, timeout_s, poll_s if poll_s is not None else 1.0)
    if r is None:
        raise SystemExit(f"rse.rchain.probe: guard request {pid} timed out after {timeout_s:.0f}s")
    if not r.get("ok"):
        raise SystemExit(f"rse.rchain.probe: guard request {pid} failed: {r.get('error')}")
    return r["guard"]


def stop(probe_dir) -> None:
    L = Layout(probe_dir)
    L.root.mkdir(parents=True, exist_ok=True)
    L.stop.write_text(time.strftime("%FT%TZ", time.gmtime()))


def status(probe_dir) -> dict:
    L = Layout(probe_dir)
    q = sorted(p.stem for p in L.queue.glob("*.json")) if L.queue.exists() else []
    done = {p.stem for p in L.results.glob("*.json") if not p.name.endswith(".items.json")} if L.results.exists() else set()
    return {"ready": L.ready.exists(), "stop": L.stop.exists(), "failed": _read(L.failed),
            "service": _read(L.service), "queued": [p for p in q if p not in done],
            "finished": sorted(done), "n_ledger": len(_ledger(L))}


def _ledger(L: Layout) -> list[dict]:
    if not L.ledger.exists():
        return []
    return [json.loads(x) for x in L.ledger.read_text().splitlines() if x.strip()]


def editor_view(res: dict, thread: int, probe_dir, cap: int | None = None) -> dict:
    """What the editor sees of a result (aggregates only)."""
    if not res.get("ok"):
        return {"error": str(res.get("error") or "probe failed; not counted")}
    probes = thread_probes(probe_dir, thread)
    seq = next((k + 1 for k, r in enumerate(probes) if r["art_digest"] == res.get("art_digest")), len(probes))
    rc = RC()
    return {"probe": seq, "probes_left": max(0, rc.PROBE_MAX_PER_SESSION - len(probes)),
            "n_items": res["n_items"], "samples_per_item": res["samples_per_item"],
            "dC": res["dC"], "dT": res["dT"], "dW": res["dW"], "se_dC": res.get("se_dC"),
            "median_think_change_tokens": res.get("median_think_change_tokens"),
            "dLen": res.get("dLen"), "se_dLen": res.get("se_dLen"),
            "note": NOTE.format(n=res["n_items"], cap=int(cap or rc.CAP))}


# ---------------------------------------------------------------- the editor tool
PROBE_DOC = ("probe(lora) -> {probe, probes_left, n_items, samples_per_item, dC, dT, dW, se_dC, "
             "median_think_change_tokens, dLen, se_dLen, note}: serve this LoRA on the current model and answer a fixed "
             "set of 48 "
             "screen problems (2 samples each, thinking on, at most 32,768 output tokens, the same seeds as the "
             "current model's cached answers on the same problems); returns only aggregate changes in percentage "
             "points (dC correct, dW wrong but finished, dT truncated) with the paired standard error of dC and the "
             "change of the median thinking length, and dLen = the change of the mean generated length in tokens with its "
             "standard error se_dLen (a truncated answer counts the full budget). dLen is the strongest early signal: "
             "edits that derailed the model lengthened its answers by thousands of tokens (noise: a few hundred), "
             "while dC has a noise of ~3-4 points; a submitted edit whose dLen exceeds +1,500 tokens is filtered out "
             "before the gate. Takes up to ~40 minutes. At most 3 distinct edits per session (probing an edit again "
             "is free); a failed or timed-out probe is not counted.")
PROBE_DOC_LEN_ON = "a submitted edit whose dLen exceeds +1,500 tokens is filtered out before the gate."
PROBE_DOC_LEN_OFF = "a submitted edit whose dLen exceeds +1,500 tokens is flagged in the records (not removed)."


def probe_doc(length_filter: bool) -> str:
    """The tool doc with the length sentence of the run's length-filter switch (default off: flagged only)."""
    return PROBE_DOC if length_filter else PROBE_DOC.replace(PROBE_DOC_LEN_ON, PROBE_DOC_LEN_OFF)


def make_tool(ws, probe_dir, thread: int, mock: bool, length_filter: bool = True):
    """The api.probe function of one session's exploration api (rse.rchain.hooks registers it)."""
    def probe(lora):
        rc = RC()
        with ws._lock:
            try:
                obj = ws._get(lora)
            except (KeyError, TypeError) as e:
                return {"error": f"probe: {e}"}
            if not ws._is_lora(obj):
                return {"error": "probe takes a LoRA handle (from new_lora / from_direction / load_edit ...); "
                                 "not counted"}
            if not obj.modules():
                return {"error": "probe: the edit is empty; not counted"}
            ok, rep = ws.check(obj)
            if not ok:
                return {"error": "probe: the edit fails the caps (rank <= 64, ||dW||/||W|| <= 0.1 per module): "
                                 + "; ".join(rep.get("errors", [])[:4]) + "; not counted"}
            digest = obj.digest()
            done = thread_probes(probe_dir, thread)
            if digest not in {r["art_digest"] for r in done} and len(done) >= rc.PROBE_MAX_PER_SESSION:
                return {"error": f"probe limit reached ({rc.PROBE_MAX_PER_SESSION} distinct edits per session); "
                                 "not counted"}
            pid = editor_pid(thread, digest)
            lora_file = save_lora(obj, Layout(probe_dir).work / pid / "lora")
        cid = str(getattr(ws._local, "cid", "") or "").split("~", 1)[0] or None
        deadline = getattr(ws._local, "deadline", None)
        budget = float(rc.PROBE_TIMEOUT_S)
        if deadline:
            budget = min(budget, float(deadline) - time.time() - 15.0)
        if budget <= 0:
            return {"error": "probe: no time left in this run_python call; not counted"}
        res = request(probe_dir, thread=thread, lora_obj_or_file=lora_file, kind="editor", timeout_s=budget,
                      mock=mock, digest=digest, cid=cid)
        return editor_view(res, thread, probe_dir)
    probe.__doc__ = probe_doc(length_filter)
    return probe


# ---------------------------------------------------------------- service
class Service:
    """The probe service of one generation (see the module doc). dom: an RchainDomain (gen_spec_base,
    install_grader, items); None only in mock mode (math base spec)."""

    def __init__(self, probe_dir, *, generation: int, model_path, gpus: list, ids: list, mock: bool, calib: Path,
                 concurrency: int, dom=None, role: str = "E_a", cap: int | None = None, poll_s: float | None = None,
                 items: dict | None = None, share_zero: list | None = None):
        rc = RC()
        self.L = Layout(probe_dir)
        self.g = int(generation)
        self.model_path = str(model_path)
        self.gpus = [int(x) for x in gpus]
        self.ids = sorted(ids)
        self.mock = bool(mock)
        self.calib = Path(calib)
        self.conc = int(concurrency)
        self.dom = dom
        self.role = role
        self.cap = int(cap or rc.CAP)
        self.samples = int(rc.PROBE_SAMPLES)
        self.blocks = [int(b) for b in rc.PROBE_BLOCKS]
        self.zname = rc.PROBE_ZERO
        self.max_conc = int(rc.PROBE_MAX_CONCURRENT)
        self.timeout = float(rc.PROBE_TIMEOUT_S)
        self.poll = poll_s if poll_s is not None else (0.05 if mock else 2.0)
        self.label = f"rchain_g{self.g:02d}_probe"
        self.items_override = items
        self.share_zero = list(share_zero or [])
        self.zero_shared_from = None
        self.srvs, self.eps, self.rt, self.fp = [], [], None, None
        self.restore = None
        self.grader_identity = None
        self.n_rep = max(1, len(self.gpus))
        from rse.i2 import score as S2
        self.shard = S2.shard_of(self.ids, self.n_rep)
        self.by_shard = {k: [i for i in self.ids if self.shard[i] == k] for k in range(self.n_rep)}
        self._items = None

    # ---- environment
    def base_spec(self) -> dict:
        if self.dom is not None:
            b = dict(self.dom.gen_spec_base(self.cap, False, self.grader_identity))
        elif self.mock:
            from rse import config as C
            b = {"dataset": "simple_math_pool", "cap": self.cap, "seed": C.SEED, "orig_caps": [], "bf": [],
                 "decoding": dict(C.DECODING), "block_n": 2, "keep_tokens": False}
        else:
            raise SystemExit("rse.rchain.probe: a real probe service needs the generation's RchainDomain")
        b.update(cap=self.cap, keep_tokens=False, runtime=self.rt)
        return b

    def items(self) -> dict | None:
        if self.mock:
            return None
        if self._items is None:
            it = self.items_override if self.items_override is not None else self.dom.items("S")
            miss = [i for i in self.ids if i not in it]
            if miss:
                raise SystemExit(f"rse.rchain.probe: {len(miss)} probe ids have no screen item row")
            self._items = {i: it[i] for i in self.ids}
        return self._items

    def record(self) -> dict:
        from rse import degen as DEG
        cal = DEG.load_calibration(self.calib)
        return {"generation": self.g, "model_path": self.model_path, "model_fingerprint": self.fp,
                "gpus": self.gpus, "n_replicas": self.n_rep, "probe_ids_sha256": _sha_ids(self.ids),
                "n_items": len(self.ids), "samples": self.samples, "blocks": self.blocks, "cap": self.cap,
                "concurrency": self.conc, "guard_calibration": cal["hash"], "mock": self.mock,
                "zero_adapter": self.zname, "shards_sha256": _sha(self.shard)}

    CORE = ("generation", "model_path", "model_fingerprint", "n_replicas", "probe_ids_sha256", "n_items", "samples",
            "blocks", "cap", "guard_calibration", "mock", "zero_adapter", "shards_sha256")

    def write_service(self) -> dict:
        rec = self.record()
        if self.L.service.exists():
            old = _check_sealed(_read(self.L.service) or {}, self.L.service)
            bad = [k for k in self.CORE if old.get(k) != rec.get(k)]
            if bad:
                raise SystemExit(f"rse.rchain.probe: {self.L.service} was written for another service (differs in "
                                 f"{bad}); a generation's probe dir is never reused for another model / item set")
            return old
        rec = _sealed(dict(rec, created=time.strftime("%FT%TZ", time.gmtime())))
        _dump(self.L.service, rec)
        return rec

    def start(self) -> None:
        from fw01 import gen as G
        from rse import config as C
        from rse import score as SC
        for d in (self.L.queue, self.L.cancel, self.L.results, self.L.runs, self.L.work, self.L.guard):
            d.mkdir(parents=True, exist_ok=True)
        self.fp = G.model_fingerprint(self.model_path, self.mock)
        self.write_service()
        if self.mock:
            from rse.reference import mock_runtime
            self.rt = mock_runtime()
            self.eps = [G.Endpoint(f"http://mock-probe-{k}/v1", self.conc) for k in range(self.n_rep)]
            self.zero_ads = SC.export([], self.L.zero, Path(self.model_path), True, 0)
        else:
            if not self.gpus:
                raise SystemExit("rse.rchain.probe: no probe GPUs")
            from fw01.score import start_servers
            C.gdn_backend()
            self.srvs = start_servers(Path(self.model_path), self.gpus, self.L.root, max_loras=9,
                                      extra=C.profile().server_args())
            self.zero_ads = SC.export([], self.L.zero, Path(self.model_path), False, 0)
            for s in self.srvs:
                s.load_lora(self.zname, Path(self.zero_ads[SC.DRIFT]))
                s.load_lora(SC.TINY, Path(self.zero_ads[SC.TINY]))
            self.rt = G.runtime_identity(self.srvs, False)
            self.eps = [G.Endpoint(s.endpoint, self.conc) for s in self.srvs]
            if self.dom is not None:
                if self.dom.name == "code":             # the LCB grader of the screen's tests source; its identity
                    from rse.lcb import grade as LG    # enters the job specs (as rse.lcb.score)
                    gr = self.dom.make_grader(self.L.root, "S")
                    gr.check_available()
                    self.grader_identity = gr.identity()
                    self.restore = LG.install(G, gr)
                else:
                    self.restore = self.dom.install_grader(G, self.L.root, "S")

    def close(self) -> None:
        if self.restore is not None:
            try:
                self.restore()
            except Exception:  # noqa: BLE001
                pass
            self.restore = None
        if self.srvs:
            from rsicore.servers import stop_servers
            stop_servers(self.srvs)
            self.srvs = []

    # ---- generation
    def _specs(self, name: str, kind: str, out: Path, dep: str | None, mock_skill, mock_length: float = 0.0) -> list:
        from rse.i2 import score as S2
        a = {"name": name, "kind": kind, "samples": self.samples, "blocks": self.blocks, "mock_skill": mock_skill}
        specs = S2.job_specs([a], {name: True}, self.by_shard, self.base_spec(), out, self.label, self.mock,
                             {name: dep}, self.fp)
        if self.mock:
            for sp in specs:
                sp["mock_length"] = float(mock_length)
        return specs

    def _jobs(self, specs: list) -> list:
        from rse.i2 import score as S2
        return S2._build_jobs(specs, self.role, self.mock, items=self.items())

    async def _generate(self, specs: list) -> list:
        from fw01 import gen as G
        jobs = self._jobs(specs)
        if self.mock:
            return await G.run_jobs(jobs, self.eps, self.timeout, mock=True)
        return await asyncio.wait_for(G.run_jobs(jobs, self.eps, self.timeout, mock=False), self.timeout + 300)

    def _records(self, out: Path, name: str) -> dict:
        from rse import readouts as R
        recs, bad = {}, []
        js = [2 * b + c for b in self.blocks for c in range(2)]
        for k, its in self.by_shard.items():
            if not its:
                continue
            jd = Path(out) / "gen" / f"{name}__s{k}"
            r = R.load_records(jd)
            bad += R.check_records(r, its, js, jd.name)
            recs.update({i: r[i] for i in its if i in r})
        if bad:
            raise SystemExit("rse.rchain.probe: incomplete: " + "; ".join(bad[:4]))
        return recs

    def adopt_zero(self) -> str | None:
        """Fork arms: copy a sibling arm's complete zero cache of the SAME service core (model, probe ids, blocks,
        shards; one generation's arms share them by construction) instead of recomputing it -> the source dir."""
        import shutil
        for d in self.share_zero or []:
            src = Layout(d)
            if Path(src.root).resolve() == Path(self.L.root).resolve() or not src.zero_complete.exists():
                continue
            other = _read(src.service) or {}
            mine = self.record()
            if any(other.get(k) != mine.get(k) for k in self.CORE if k != "generation") or \
                    other.get("generation") != mine.get("generation"):
                continue
            if self.L.zero.exists():
                shutil.rmtree(self.L.zero)
            shutil.copytree(src.zero, self.L.zero)
            return str(src.root)
        return None

    def zero_cache(self) -> dict:
        """The zero adapter's samples on the probe items (computed once; a complete cache is verified and reused)."""
        if not self.L.zero_complete.exists() and self.share_zero:
            self.zero_shared_from = self.adopt_zero()
        if self.L.zero_complete.exists():
            rec = _check_sealed(_read(self.L.zero_complete) or {}, self.L.zero_complete)
            want = {"ids_sha256": _sha_ids(self.ids), "model_fingerprint": self.fp, "blocks": self.blocks,
                    "shards_sha256": _sha(self.shard)}
            if any(rec.get(k) != v for k, v in want.items()):
                raise SystemExit(f"rse.rchain.probe: {self.L.zero_complete} belongs to another item set / model")
            for jn, h in rec["records_sha256"].items():
                p = self.L.zero / "gen" / jn / "records.jsonl"
                if not p.exists() or _sha_file(p) != h:
                    raise SystemExit(f"rse.rchain.probe: zero cache {jn} changed after completion")
            return self._records(self.L.zero, self.zname)
        specs = self._specs(self.zname, "zero", self.L.zero, None, 0.0)
        errs = asyncio.run(self._generate(specs))
        if errs:
            raise SystemExit(f"rse.rchain.probe: zero cache ended with {len(errs)} error(s): {errs[:2]}")
        recs = self._records(self.L.zero, self.zname)
        jobs = sorted(p.name for p in (self.L.zero / "gen").iterdir() if p.is_dir())
        _dump(self.L.zero_complete, _sealed({
            "ids_sha256": _sha_ids(self.ids), "model_fingerprint": self.fp, "blocks": self.blocks,
            "shards_sha256": _sha(self.shard), "n_items": len(self.ids),
            "records_sha256": {jn: _sha_file(self.L.zero / "gen" / jn / "records.jsonl") for jn in jobs},
            "finished": time.strftime("%FT%TZ", time.gmtime())}))
        return recs

    # ---- one probe
    def _export(self, req: dict, out: Path) -> tuple[str | None, str | None, str | None]:
        """-> (adapter dir, deployed digest, error)."""
        from rse import degen as DEG
        from rse import score as SC
        row = {"name": req["pid"], "status": "ok", "path": req["lora_file"], "art_digest": req["art_digest"],
               "edit": {"rel_max": req.get("rel_max") or 0.0}, "kind": "candidate", "paired_with": None}
        try:
            ads = SC.export([row], out, Path(self.model_path), self.mock, 0)
        except SystemExit as e:
            return None, None, f"export failed: {str(e.code)[:300]}"
        if row["status"] != "ok" or req["pid"] not in ads:
            return None, None, f"the edit is over the cap as deployed ({row.get('export_error')}); not counted"
        return ads[req["pid"]], DEG.deployed_digest(ads[req["pid"]], self.mock, None), None

    def limit_hit(self, req: dict, running: list | None = None) -> bool:
        """The per-session limit counts the thread's finished ok probes AND its probes still running (impl audit
        finding 12: a client-side timeout let a 4th distinct edit start while the 3rd was still running)."""
        if req.get("kind") != "editor":
            return False
        seen = {r["art_digest"] for r in thread_probes(self.L.root, int(req["thread"]))}
        for q in running or []:
            if q.get("kind") == "editor" and q.get("thread") == req.get("thread") and q.get("pid") != req.get("pid"):
                seen.add(q.get("art_digest"))
        return req["art_digest"] not in seen and len(seen) >= RC().PROBE_MAX_PER_SESSION

    async def run_probe(self, req: dict, zero: dict, running: list | None = None) -> dict:
        loop = asyncio.get_running_loop()
        t0 = time.time()
        pid = req["pid"]
        base = {"pid": pid, "kind": req.get("kind"), "thread": req.get("thread"), "name": req.get("name"),
                "cid": req.get("cid"), "art_digest": req.get("art_digest")}
        if self.limit_hit(req, running):
            return dict(base, ok=False, error=f"probe limit reached ({RC().PROBE_MAX_PER_SESSION} distinct edits per "
                                              "session); not counted", limit=True, wall_s=0.0, gpu_s=0.0)
        out = self.L.runs / pid
        ad, dep, err = await loop.run_in_executor(None, self._export, req, out)
        if err:
            return dict(base, ok=False, error=err, wall_s=round(time.time() - t0, 2), gpu_s=0.0)
        loaded = []
        try:
            if not self.mock:
                def load():
                    for s in self.srvs:
                        s.load_lora(pid, Path(ad))
                        loaded.append(s)
                await loop.run_in_executor(None, load)
            specs = self._specs(pid, "candidate", out, dep, req.get("mock_skill"),
                                mock_length_of(req, self.g) if self.mock else 0.0)
            errs = await self._generate(specs)
            if errs:
                return dict(base, ok=False, error=f"generation ended with {len(errs)} error(s); not counted",
                            wall_s=round(time.time() - t0, 2), gpu_s=round((time.time() - t0) * self.n_rep, 1))
            cand = await loop.run_in_executor(None, self._records, out, pid)
        except (SystemExit, asyncio.TimeoutError, Exception) as e:  # noqa: BLE001 - a probe failure is its result
            msg = str(getattr(e, "code", None) or e) or type(e).__name__
            return dict(base, ok=False, error=f"probe failed ({msg[:300]}); not counted",
                        wall_s=round(time.time() - t0, 2), gpu_s=round((time.time() - t0) * self.n_rep, 1))
        finally:
            if loaded:
                def unload():
                    for s in loaded:
                        try:
                            s.unload_lora(pid)
                        except Exception:  # noqa: BLE001
                            pass
                await loop.run_in_executor(None, unload)
        summ, items = aggregate(cand, zero, self.ids, self.cap)
        _dump(self.L.items(pid), dict(items, pid=pid, art_digest=req.get("art_digest"), ids_sha256=_sha_ids(self.ids)))
        wall = time.time() - t0
        return dict(base, ok=True, error=None, deployed_digest=dep, **summ, wall_s=round(wall, 2),
                    gpu_s=round(wall * self.n_rep / max(1, self.max_conc), 1))

    # ---- guard
    def run_guard(self, req: dict) -> dict:
        from rse import degen as DEG
        from rse import score as SC
        t0 = time.time()
        cal = DEG.load_calibration(self.calib)
        out = self.L.guard
        rows, ads = [], {}
        for r in req.get("rows") or []:
            rr = {"name": r["name"], "status": "ok", "path": r["lora_file"], "art_digest": r.get("art_digest"),
                  "edit": {"rel_max": r.get("rel_max") or 0.0}, "kind": "candidate", "paired_with": None}
            rows.append(rr)
        if rows:
            ads = SC.export(rows, out, Path(self.model_path), self.mock, 0)
        slots = max(1, 9 - 2 - self.max_conc)           # per replica: pz + guard_tiny + probes that may be loaded
        names = [r["name"] for r in rows if r["status"] == "ok" and r["name"] in ads]
        rep = {n: k % self.n_rep for k, n in enumerate(names)}
        dep = {n: DEG.deployed_digest(ads[n], self.mock, None) for n in names}
        verdicts = {}
        chunk = slots * self.n_rep
        for c0 in range(0, max(1, len(names)), chunk):
            part = names[c0:c0 + chunk]
            loaded = []
            try:
                if not self.mock:
                    for n in part:
                        self.srvs[rep[n]].load_lora(n, Path(ads[n]))
                        loaded.append(n)
                grows = [{"name": n, "buildable": True, "replica": rep[n], "digest": dep[n]} for n in part]
                controls = [{"name": nm, "buildable": True, "replica": k, "digest": None, "control": True}
                            for k in range(self.n_rep) for nm in (self.zname, SC.TINY)]
                got = asyncio.run(DEG.check(self.srvs, grows + controls, out, cal, self.mock))
                bad_ctl = [f"{c['name']}@{c['replica']}" for c in controls
                           if (got.get(DEG.guard_key(c)) or {}).get("reject") or not got.get(DEG.guard_key(c))]
                if bad_ctl:
                    return {"pid": req["pid"], "kind": "guard", "ok": False,
                            "error": f"guard controls rejected: {bad_ctl}", "wall_s": round(time.time() - t0, 2)}
                for n in part:
                    v = got.get(DEG.guard_key({"name": n, "replica": rep[n]})) or {}
                    verdicts[n] = {"reject": bool(v.get("reject")), "n_bad": v.get("n_bad"),
                                   "n_stable": v.get("n_stable"), "calibration": v.get("calibration")}
            finally:
                for n in loaded:
                    try:
                        self.srvs[rep[n]].unload_lora(n)
                    except Exception:  # noqa: BLE001
                        pass
        for r in rows:
            if r["name"] not in verdicts:            # not exportable as deployed: the zero edit, never accepted
                verdicts[r["name"]] = {"reject": True, "n_bad": None, "n_stable": None, "calibration": cal["hash"],
                                       "why": r.get("export_error") or "not exportable"}
        allv = dict((_read(out / "guard.json") or {}), **verdicts)
        _dump(out / "guard.json", allv)
        return {"pid": req["pid"], "kind": "guard", "ok": True, "error": None, "guard": verdicts,
                "wall_s": round(time.time() - t0, 2), "gpu_s": round((time.time() - t0) * self.n_rep, 1)}

    # ---- scheduling
    def pending(self) -> list[dict]:
        out = []
        for p in sorted(self.L.queue.glob("*.json")):
            if self.L.result(p.stem).exists():
                continue
            req = _read(p)
            if not req:
                continue
            if (self.L.cancel / p.stem).exists():
                p.unlink(missing_ok=True)            # dropped before it started (a re-request writes it again)
                continue
            out.append(req)
        return sorted(out, key=lambda r: (float(r.get("submitted") or 0), r["pid"]))

    def _finish(self, req: dict, res: dict) -> None:
        res = dict(res, finished=time.strftime("%FT%TZ", time.gmtime()), finished_ts=time.time())
        _dump(self.L.result(req["pid"]), res)
        wait_s = max(0.0, float(res.get("started_ts", time.time())) - float(req.get("submitted") or time.time()))
        with open(self.L.ledger, "a") as f:
            f.write(json.dumps({"pid": req["pid"], "kind": req.get("kind"), "ok": bool(res.get("ok")),
                                "wall_s": res.get("wall_s"), "gpu_s": res.get("gpu_s"),
                                "queue_wait_s": round(wait_s, 2), "finished": res["finished"]}) + "\n")

    async def serve_loop(self, zero: dict) -> None:
        running: dict = {}
        while True:
            for pid in [p for p, (_, t) in running.items() if t.done()]:
                req, t = running.pop(pid)
                try:
                    res = t.result()
                except Exception as e:  # noqa: BLE001
                    res = dict(pid=pid, kind=req.get("kind"), ok=False, error=f"probe crashed: {e}"[:400])
                self._finish(req, dict(res, started_ts=req.get("_started")))
            pend = [r for r in self.pending() if r["pid"] not in running]
            if not pend and not running and self.L.stop.exists():
                return
            for req in pend:
                if req.get("kind") == "guard":
                    if running:
                        break                         # a guard runs alone (its adapters need the LoRA slots)
                    started = time.time()
                    res = await asyncio.get_running_loop().run_in_executor(None, self.run_guard, req)
                    self._finish(req, dict(res, started_ts=started))
                    break
                if len(running) >= self.max_conc:
                    break
                req["_started"] = time.time()
                others = [q for q, _ in running.values()]
                running[req["pid"]] = (req, asyncio.ensure_future(self.run_probe(req, zero, others)))
            await asyncio.sleep(self.poll)

    def serve(self) -> int:
        try:
            self.start()
            zero = self.zero_cache()
            self.L.ready.write_text(time.strftime("%FT%TZ", time.gmtime()))
            print(f"[rchain probe] ready: {len(self.ids)} items, {self.n_rep} replica(s), mock={self.mock}", flush=True)
            asyncio.run(self.serve_loop(zero))
            print("[rchain probe] stop requested and queue drained: exit", flush=True)
            return 0
        except BaseException as e:
            msg = str(getattr(e, "code", None) or e) or type(e).__name__
            if not isinstance(e, KeyboardInterrupt):
                _dump(self.L.failed, {"error": msg[:2000], "at": time.strftime("%FT%TZ", time.gmtime())})
            raise
        finally:
            self.close()


# ---------------------------------------------------------------- service setup from a chain dir
def _gen_paths(chain_dir, g: int, domain: str | None = None, arm: str | None = None):
    from rse.rchain import paths as P
    cp = P.ChainPaths(Path(chain_dir), domain)
    return cp, cp.gen(int(g), arm=arm)


def _lock_core(run_dir) -> dict:
    from rse import runlock as RL
    return RL.load(Path(run_dir))["core"]


def concurrency_of(core: dict, cap: int) -> int:
    c = core.get("concurrency")
    if isinstance(c, dict):
        c = c.get(str(cap), c.get(cap))
    if c is None:
        raise SystemExit("rse.rchain.probe: the generation lock has no concurrency for the cap")
    return int(c)


def service_from_chain(chain_dir, g: int, domain: str, gpus: list, mock: bool, arm: str | None = None) -> Service:
    rc = RC()
    cp, gp = _gen_paths(chain_dir, g, domain, arm)
    core = _lock_core(gp.root)
    if int(core.get("generation", g)) != int(g):
        raise SystemExit(f"rse.rchain.probe: {gp.root} lock is for generation {core.get('generation')}")
    fr = _check_sealed(_read(gp.frozen) or {}, gp.frozen)
    ids = list((fr.get("probe") or {}).get("ids") or [])
    if not ids:
        raise SystemExit(f"rse.rchain.probe: {gp.frozen} has no probe ids")
    if (fr["probe"].get("sha256") or _sha_ids(ids)) != _sha_ids(ids):
        raise SystemExit(f"rse.rchain.probe: {gp.frozen} probe id hash mismatch")
    dom = None
    try:
        from rse.rchain.roles import RchainDomain
        dom = RchainDomain(domain, f"fold:{g}", model_path=core.get("model_path"), mock=mock)
    except ImportError:
        if not mock:
            raise
    role = dom.role_names["S"] if dom is not None else "E_a"
    share = []
    if arm is not None:
        arms_dir = Path(gp.gen_root) / "arms"
        share = [d / "probe" for d in sorted(arms_dir.iterdir()) if d.is_dir() and d.name != arm] \
            if arms_dir.exists() else []
    return Service(gp.probe, generation=g, model_path=core.get("model_path"), gpus=gpus, ids=ids, mock=mock,
                   calib=gp.guard_calib, concurrency=concurrency_of(core, rc.CAP), dom=dom, role=role,
                   share_zero=share)


# ---------------------------------------------------------------- CLI
def _cmd_serve(a) -> int:
    gpus = [int(x) for x in str(a.gpus).split(",") if x.strip()] if a.gpus else []
    if a.probe_dir:                                    # direct mode (tests / debugging): no chain dir needed
        if not a.mock:
            raise SystemExit("rse.rchain.probe: --probe-dir (direct mode) is mock-only; real runs use --chain-dir")
        ids = json.loads(Path(a.ids_file).read_text())
        svc = Service(a.probe_dir, generation=int(a.gen), model_path=a.model_path or "mock:qwen3.5-9b", gpus=gpus,
                      ids=ids, mock=True, calib=Path(a.calib), concurrency=int(a.concurrency or 40))
    else:
        if not a.mock and not _gpus_visible():
            print("[rchain probe] no visible GPU (nvidia-smi / CUDA): the probe service needs GPUs", file=sys.stderr)
            return 9
        from rse.rchain import config as RCm
        domain = a.domain or os.environ.get(RCm.DOMAIN_ENV)
        if domain not in RCm.DOMAINS:
            raise SystemExit(f"rse.rchain.probe: --domain must be one of {RCm.DOMAINS}")
        chain_dir = a.chain_dir or _default_chain_dir(domain)
        svc = service_from_chain(chain_dir, int(a.gen), domain, gpus, bool(a.mock), arm=a.arm)
    try:
        return svc.serve()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return 5
        raise


def _gpus_visible() -> bool:
    import shutil
    import subprocess
    if not shutil.which("nvidia-smi"):
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _default_chain_dir(domain: str) -> Path:
    try:
        from rse.rchain import paths as P
        return Path(P.default_root(domain))
    except (ImportError, AttributeError):
        from rse import config as C
        from rse.rchain import config as RCm
        v = os.environ.get(RCm.OUT_ENV)
        if v:
            return Path(v)
        return C.REPO / "experiment_records" / "rse_rchain" / domain / C.MODEL.replace(".", "")


def _cmd_status(a) -> int:
    if a.probe_dir:
        pdir = Path(a.probe_dir)
    else:
        from rse.rchain import config as RCm
        domain = a.domain or os.environ.get(RCm.DOMAIN_ENV)
        _, gp = _gen_paths(a.chain_dir or _default_chain_dir(domain), int(a.gen), domain, a.arm)
        pdir = gp.probe
    print(json.dumps(status(pdir), indent=1, default=str))
    return 0


def _add_common(p) -> None:
    p.add_argument("--domain", default=os.environ.get("RSE_RCHAIN_DOMAIN"))
    p.add_argument("--chain-dir")
    p.add_argument("--gen", type=int, required=True)
    p.add_argument("--gpus", default=None)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--probe-dir", help="direct mode (mock only): serve this probe dir without a chain dir")
    p.add_argument("--arm", default=None, help="a fork arm of the generation (rse.rchain.fork)")


def register(sub) -> None:
    """probe-serve, probe-status (rse/rchain/cli.py)."""
    p = sub.add_parser("probe-serve", help="run the probe service of one generation (on the probe GPUs)")
    _add_common(p)
    p.add_argument("--ids-file", help="direct mode: JSON list of probe ids")
    p.add_argument("--calib", help="direct mode: guard calibration file")
    p.add_argument("--model-path", help="direct mode: model path (mock: any)")
    p.add_argument("--concurrency", type=int, help="direct mode: requests per replica")
    p.set_defaults(func=_cmd_serve)
    p = sub.add_parser("probe-status", help="the probe service state of one generation")
    _add_common(p)
    p.set_defaults(func=_cmd_status)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="rse/rchain/probe.py")
    register(ap.add_subparsers(dest="cmd", required=True))
    a = ap.parse_args(argv)
    try:
        return int(a.func(a) or 0)
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            raise
        print(str(e.code), file=sys.stderr)
        return 1


if __name__ == "__main__":
    _ROOT = Path(__file__).resolve().parents[2]
    if sys.path and os.path.abspath(sys.path[0] or ".") == str(Path(__file__).resolve().parent):
        sys.path.pop(0)
    sys.path[:0] = [str(_ROOT), str(_ROOT / "eval")]
    from rse import config as _C  # noqa: E402,F401  (sets FW01_MODEL)
    sys.exit(main())
