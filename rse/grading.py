"""Grading in a hard-timeout subprocess (iter-1 decision 18; audit round 2 B4; the rse scoring stages only).

fw01.gen grades every answer synchronously inside its generation event loop (math_verify), so a parser that hangs
or crashes would stall a replica or turn into a silent 0. install(G) replaces, in the rse scoring process only (FW-01
is untouched), fw01.gen.grade / grade_legacy by calls into ONE persistent worker process with a hard per-call timeout,
and wraps fw01.gen.gen_block / bf_one so every grading call knows its UNIT:
    natural  (job, item, block = samples 2b, 2b+1, "natural")      BF  (job, item, sample j, cap, "bf")
Outcomes, kept apart:
  fault             timeout (worker killed and restarted) or worker death: GradingFault propagates, fw01.gen does not
                    save the unit (it stays to do and is retried on the next pass); one line
                    {"type": "fault", unit, ...} in <score>/grading_faults.jsonl.
  parser exception  math_verify raised while parsing / verifying (the old grade_math swallowed this into a 0): the
                    worker grades with the same calls WITHOUT the swallow and reports it; the sample gets 0 (the
                    grader semantics the reference trajectories were scored with) and the exception is recorded per
                    unit in <score>/grading_parser_exceptions.jsonl, counted in score_meta and the completion record.
  wrong answer      0, nothing recorded.
resolve(score_dir) settles faults: a fault unit whose records now hold a complete, schema-valid grading (natural:
both samples of the block, a 'stop' sample with correct in {0, 1}; BF: the sample's bf[cap]) gets a
{"type": "resolved"} line (the history is kept). Completion requires no unresolved fault (rse.score.write_complete,
rse.readouts.verify_score_dir recompute this from the log and the records, never from a flag).
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import multiprocessing as mp
import threading
import time
from pathlib import Path

TIMEOUT_S = 60.0
FAULTS = "grading_faults.jsonl"
PARSER_EXC = "grading_parser_exceptions.jsonl"
UNIT: contextvars.ContextVar = contextvars.ContextVar("rse_grading_unit", default=None)


class GradingFault(RuntimeError):
    pass


class ParserException(Exception):
    pass


def strict_grade(text, reference) -> int:
    """fw01.gen.grade (strip_thinking + evallib.graders.basic.grade_math) with the same math_verify calls, but an
    exception inside parse / verify raises ParserException instead of becoming a silent 0."""
    from evallib.common import strip_thinking
    from evallib.graders.basic import _mv, _mv_timeouts
    t = strip_thinking(text or "")
    parse, verify, *_ = _mv()
    if not (t or "").strip():
        return 0
    refs = reference if isinstance(reference, list) else [reference]
    gold_str = ", ".join(str(r) for r in refs)
    pt, vt = _mv_timeouts()
    try:
        g = parse(f"\\boxed{{{gold_str}}}", parsing_timeout=pt)
        p = parse(t, parsing_timeout=pt)
        if not p:
            return 0
        return int(bool(g) and bool(verify(g, p, timeout_seconds=vt)))
    except Exception as e:  # noqa: BLE001 - reported, never swallowed
        raise ParserException(f"{type(e).__name__}: {str(e)[:300]}") from None


def _worker(conn, fn_spec):
    import importlib
    import sys
    from pathlib import Path as _P
    root = _P(__file__).resolve().parents[1]
    for p in (str(root), str(root / "eval")):
        if p not in sys.path:
            sys.path.insert(0, p)
    fns = {k: getattr(importlib.import_module(m), v) for k, (m, v) in fn_spec.items()}
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        kind, text, ref = msg
        try:
            conn.send(("ok", int(fns[kind](text, ref))))
        except ParserException as e:
            conn.send(("parser_exception", str(e)))
        except Exception as e:  # noqa: BLE001 - reported to the parent as a grading fault
            conn.send(("err", f"{type(e).__name__}: {str(e)[:300]}"))


DEFAULT_SPEC = {"grade": ("rse.grading", "strict_grade"), "grade_legacy": ("fw01.gen", "grade_legacy")}


def _append(p: Path | None, rec: dict) -> None:
    if p is None:
        return
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")


class HardTimeoutGrader:
    """grade(kind, text, reference) in a worker process; kind = 'grade' | 'grade_legacy'. fn_spec = {kind: (module,
    function)}."""

    def __init__(self, fn_spec=None, timeout_s: float = TIMEOUT_S, fault_log: Path | None = None,
                 parser_log: Path | None = None):
        self.fn_spec = dict(fn_spec or DEFAULT_SPEC)
        self.timeout_s, self.fault_log, self.parser_log = float(timeout_s), fault_log, parser_log
        self.ctx = mp.get_context("spawn")
        self.proc = self.conn = None
        self.lock = threading.Lock()
        self.n_calls = self.n_faults = self.n_restarts = self.n_parser_exceptions = 0

    def _start(self):
        a, b = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_worker, args=(b, self.fn_spec), daemon=True)
        self.proc.start()
        self.conn = a

    def _kill(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.join(5)
        self.proc = self.conn = None
        self.n_restarts += 1

    def _fault(self, kind, text, ref, why):
        self.n_faults += 1
        _append(self.fault_log, {"type": "fault", "ts": time.strftime("%F %T"), "unit": UNIT.get(), "kind": kind,
                                 "error": why, "text_sha256": hashlib.sha256(str(text).encode()).hexdigest()[:16],
                                 "reference": str(ref)[:200]})
        raise GradingFault(f"grading fault ({kind}): {why}")

    def call(self, kind, text, ref) -> int:
        with self.lock:
            self.n_calls += 1
            if self.proc is None or not self.proc.is_alive():
                self._start()
            self.conn.send((kind, text, ref))
            if not self.conn.poll(self.timeout_s):
                self._kill()
                self._fault(kind, text, ref, f"timeout after {self.timeout_s:g}s (worker killed)")
            try:
                st, v = self.conn.recv()
            except (EOFError, OSError) as e:
                self._kill()
                self._fault(kind, text, ref, f"worker died ({type(e).__name__})")
            if st == "parser_exception":
                self.n_parser_exceptions += 1
                _append(self.parser_log, {"ts": time.strftime("%F %T"), "unit": UNIT.get(), "kind": kind, "error": v,
                                          "text_sha256": hashlib.sha256(str(text).encode()).hexdigest()[:16]})
                return 0
            if st != "ok":
                self._fault(kind, text, ref, v)
            return int(v)

    def close(self):
        with self.lock:
            if self.conn is not None:
                try:
                    self.conn.send(None)
                except (OSError, BrokenPipeError):
                    pass
            if self.proc is not None:
                self.proc.join(5)
                if self.proc.is_alive():
                    self.proc.kill()
            self.proc = self.conn = None


def install(G, fault_log: Path | None, timeout_s: float = TIMEOUT_S, parser_log: Path | None = None):
    """Swap fw01.gen's graders for the hard-timeout worker and tag every grading call with its unit; returns
    (grader, restore())."""
    if parser_log is None and fault_log is not None:
        parser_log = Path(fault_log).with_name(PARSER_EXC)
    g = HardTimeoutGrader(timeout_s=timeout_s, fault_log=fault_log, parser_log=parser_log)
    old = (G.grade, G.grade_legacy, G.gen_block, G.bf_one)
    G.grade = lambda text, ref: g.call("grade", text, ref)
    G.grade_legacy = lambda text, ref: g.call("grade_legacy", text, ref)
    gen_block0, bf_one0 = G.gen_block, G.bf_one

    async def gen_block(client, ep, job, tok, item_id, block, timeout):
        t = UNIT.set({"job": job.out.name, "item": item_id, "block": int(block), "block_n": int(job.block_n),
                      "phase": "natural"})
        try:
            return await gen_block0(client, ep, job, tok, item_id, block, timeout)
        finally:
            UNIT.reset(t)

    async def bf_one(client, ep, job, tok, item_id, j, cap, timeout, completion, prompt_ids):
        t = UNIT.set({"job": job.out.name, "item": item_id, "j": int(j), "cap": int(cap), "phase": "bf"})
        try:
            return await bf_one0(client, ep, job, tok, item_id, j, cap, timeout, completion, prompt_ids)
        finally:
            UNIT.reset(t)
    G.gen_block, G.bf_one = gen_block, bf_one

    def restore():
        G.grade, G.grade_legacy, G.gen_block, G.bf_one = old
        g.close()
    return g, restore


# ---------------------------------------------------------------- unit resolution
def unit_key(u: dict | None) -> str:
    u = u or {}
    if u.get("phase") == "bf":
        return f"{u.get('job')}|{u.get('item')}|j={u.get('j')}|cap={u.get('cap')}|bf"
    return f"{u.get('job')}|{u.get('item')}|block={u.get('block')}|natural"


def _log(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for x in p.read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            r.setdefault("type", "fault")            # round-1 lines (no type) are faults
            out.append(r)
    return out


def unit_graded(recs: dict, u: dict | None) -> bool:
    """Do the records (rse.readouts.load_records of the unit's job dir) hold a complete grading of the unit?"""
    from rse.readouts import sample_problems
    u = u or {}
    ss = recs.get(u.get("item")) or []
    if u.get("phase") == "bf":
        s = next((x for x in ss if int(x.get("j", -1)) == int(u.get("j", -2))), None)
        return bool(s) and (s.get("bf") or {}).get(str(u.get("cap"))) in (0, 1)
    if u.get("block") is None:
        return False
    n = int(u.get("block_n") or 2)
    want = list(range(n * int(u["block"]), n * int(u["block"]) + n))
    got = [x for x in ss if int(x.get("j", -1)) in want]
    return sorted(int(x["j"]) for x in got) == want and not any(sample_problems(x) for x in got)


def unresolved(score_dir: Path) -> list[dict]:
    """Fault units of <score>/grading_faults.jsonl without a complete grading in the records now."""
    from rse.readouts import load_records
    d = Path(score_dir)
    faults = [r for r in _log(d / FAULTS) if r["type"] == "fault"]
    cache, out, seen = {}, [], set()
    for f in faults:
        k = unit_key(f.get("unit"))
        if k in seen:
            continue
        seen.add(k)
        job = (f.get("unit") or {}).get("job")
        if job is None:
            out.append(f)                             # a fault without its unit cannot be settled
            continue
        if job not in cache:
            jd = d / "gen" / job
            if not jd.exists():
                jd = d / "reference" / "gen" / job
            cache[job] = load_records(jd)
        if not unit_graded(cache[job], f.get("unit")):
            out.append(f)
    return out


def resolve(score_dir: Path) -> dict:
    """Append a 'resolved' line for every fault unit that is now completely graded (once per unit); -> counts."""
    d = Path(score_dir)
    p = d / FAULTS
    log = _log(p)
    faults = {unit_key(r.get("unit")): r for r in log if r["type"] == "fault"}
    done = {r.get("key") for r in log if r["type"] == "resolved"}
    bad = {unit_key(r.get("unit")) for r in unresolved(d)}
    new = [k for k in faults if k not in bad and k not in done]
    for k in new:
        _append(p, {"type": "resolved", "ts": time.strftime("%F %T"), "key": k, "unit": faults[k].get("unit"),
                    "rule": "the unit's records now hold a complete, schema-valid grading"})
    return {"faults": len(faults), "resolved_now": len(new), "unresolved": sorted(bad)}


def parser_exceptions(score_dir: Path) -> int:
    p = Path(score_dir) / PARSER_EXC
    return sum(1 for x in p.read_text().splitlines() if x.strip()) if p.exists() else 0
