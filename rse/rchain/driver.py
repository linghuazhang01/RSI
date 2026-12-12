"""The generation driver (spec section 5): one command runs a generation end to end, resumable at every sub-step.

STEPS = lock, guard, health, freeze, experience, sessions, seeds, filter, gate, accept, merge, notes, done ('seeds':
the scripted seed candidates of rse.rchain.seeds, CPU; an empty record when the chain's seed mode is off for g).

gens/gNN/state.json = {"steps": {step: {"done": utc, "record": rel path, "record_sha256": sha}}}. Each finished step
writes gens/gNN/steps/<step>.json = {step, files: {rel path: sha256}} (the step's outputs that never change again)
and state.json records that record's hash. On resume every done step's record and every file it lists are re-hashed;
a mismatch is a refusal (exit 1). A done step is never redone. RSE_RCHAIN_MOCK_DIE_AFTER=<step> (mock) exits 1 right
after that step is newly marked (resume test).

A forked generation (gens/gNN/fork.json, rse.rchain.fork): 'experience' runs every arm through its filter, 'sessions'
/ 'seeds' / 'filter' record the continuing arm's records, 'gate' is the joint fork gate + readout + the continuing
arm's gate.json; the other steps are unchanged.

Cleanup (impl audit finding 7): whatever way a run_generation call ends (done, --until, a failure), a probe service of
the generation (or of its fork arms) that is still alive is stopped (probe/stop, then terminated); a rerun restarts it
(the zero cache and finished probes are reused).

Stop rule (stop_state): stopped after max_gens generations are done, after STOP_AFTER_EMPTY consecutive empty
generations, or when the next generation would need a fold that does not exist ('folds_exhausted').

Exit codes: 0 generation complete / loop ended by the stop rule; 1 refusal; 2 a scoring stage incomplete; 4 an earlier
generation is not done; 5 the probe service failed (Part B); 8 the stop rule is reached (no generation to run); 9 a
GPU step in a real run without visible GPUs.
"""
from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from rse.b32 import common as CM
from rse.rchain import config as K

STEPS = ("lock", "guard", "health", "freeze", "experience", "sessions", "seeds", "filter", "gate", "accept", "merge",
         "notes", "done")
GPU_STEPS = ("guard", "health", "sessions", "filter", "gate", "notes")


class Exit(SystemExit):
    """A SystemExit with a numeric code and a message (cli prints the message, returns the code)."""

    def __init__(self, code: int, msg: str):
        super().__init__(code)
        self.msg = msg


def die(code: int, msg: str):
    print(f"[rchain] {msg}", file=sys.stderr)
    raise Exit(code, msg)


def part(name: str):
    """A Part B / C module (rse.rchain.<name>), imported lazily (tests insert fakes into sys.modules)."""
    return importlib.import_module(f"rse.rchain.{name}")


def utc() -> str:
    return time.strftime("%FT%TZ", time.gmtime())


# ---------------------------------------------------------------- state
def load_state(gp) -> dict:
    if not gp.state.exists():
        return {"generation": gp.g, "steps": {}}
    return json.loads(gp.state.read_text())


def _rel(gp, p) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(gp.chain_root.resolve()))
    except ValueError:
        return str(p)


def _abs(gp, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else gp.chain_root / p


def verify_state(gp) -> dict:
    """Every done step's record (and the files it lists) still has its recorded hash; else refusal (exit 1)."""
    st = load_state(gp)
    for step, rec in (st.get("steps") or {}).items():
        p = _abs(gp, rec["record"])
        if not p.exists() or CM.sha_file(p) != rec["record_sha256"]:
            die(1, f"generation {gp.g}: the record of step {step} ({p}) changed or vanished after the step was done: "
                   "refused (investigate; a done step is never redone)")
        body = json.loads(p.read_text())
        for rel, h in (body.get("files") or {}).items():
            q = _abs(gp, rel)
            if not q.exists() or CM.sha_file(q) != h:
                die(1, f"generation {gp.g}: {q} (output of step {step}) changed or vanished after the step was done: "
                       "refused")
    return st


def mark(gp, step: str, files: list, extra: dict | None = None, mock: bool = False) -> dict:
    """Write steps/<step>.json and mark the step done in state.json."""
    body = {"step": step, "generation": gp.g, "done": utc(),
            "files": {_rel(gp, f): CM.sha_file(f) for f in files if f is not None and Path(f).exists()}}
    if extra:
        body["info"] = json.loads(json.dumps(extra, default=str))
    rp = gp.root / "steps" / f"{step}.json"
    CM.dump(rp, body)
    st = load_state(gp)
    st.setdefault("steps", {})[step] = {"done": body["done"], "record": _rel(gp, rp), "record_sha256": CM.sha_file(rp)}
    st["generation"] = gp.g
    CM.dump(gp.state, st)
    if mock:
        from rse.rchain import mock as MK
        if MK.die_after() == step:
            die(1, f"mock: RSE_RCHAIN_MOCK_DIE_AFTER={step}: exiting right after the step was marked (resume test)")
    return st


def is_done(gp, step: str) -> bool:
    return step in (load_state(gp).get("steps") or {})


# ---------------------------------------------------------------- stop rule
def chain_max_gens(cp) -> int:
    from rse import runlock as RL
    return int(RL.load(cp.root)["core"].get("max_gens") or K.MAX_GENS)


def chain_n_folds(cp) -> int:
    from rse import runlock as RL
    return int(RL.load(cp.root)["core"]["roles"]["n_folds"])


def gen_status(cp, g: int) -> str | None:
    from rse.rchain import record as RC
    e = RC.generation(cp, g)
    return (e or {}).get("status")


def stop_state(cp) -> dict:
    n_done, statuses = 0, []
    g = 1
    while cp.gen(g).state.exists() and is_done(cp.gen(g), "done"):
        n_done += 1
        statuses.append(gen_status(cp, g))
        g += 1
    ce = 0
    for s in reversed(statuses):
        if s != "empty":
            break
        ce += 1
    reason = None
    if ce >= K.STOP_AFTER_EMPTY:
        reason = "two_empty"
    elif n_done >= chain_max_gens(cp):
        reason = "max_gens"
    elif n_done + 1 > chain_n_folds(cp):
        reason = "folds_exhausted"
    return {"stopped": reason is not None, "reason": reason, "n_done": n_done, "consecutive_empty": ce}


def next_generation(cp) -> int | None:
    st = stop_state(cp)
    if st["stopped"]:
        return None
    return st["n_done"] + 1


# ---------------------------------------------------------------- GPU preflight
def require_gpus(mock: bool, what: str) -> None:
    """Real runs: fail fast (exit 9) before a GPU step when no GPU is visible."""
    if mock:
        return
    smi = shutil.which("nvidia-smi")
    ok = False
    if smi:
        try:
            ok = subprocess.run([smi, "-L"], capture_output=True, timeout=60).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
    if not ok:
        die(9, f"{what} needs GPUs, but nvidia-smi is missing or fails on this node: run it on the GPU server")


# ---------------------------------------------------------------- the generation
def model_in(cp, g: int) -> str:
    from rse import runlock as RL
    if g == 1:
        return RL.load(cp.root)["core"]["model_path"]
    prev = cp.gen(g - 1)
    if not prev.model_record.exists():
        die(4, f"generation {g - 1} has no model.json: it is not done")
    return json.loads(prev.model_record.read_text())["path"]


def check_model_in(cp, g: int, fingerprint: str) -> None:
    """M_g served by generation g is exactly what generation g - 1 wrote: its fingerprint equals model.json's and the
    chain record's model_out_fingerprint (a merged checkpoint changed or replaced between generations is refused)."""
    if g == 1:
        from rse import runlock as RL
        want = RL.load(cp.root)["core"]["model_fingerprint"]
        if fingerprint != want:
            die(1, f"generation 1: M_0 fingerprint {fingerprint} differs from the chain lock's {want}: refused")
        return
    prev = cp.gen(g - 1)
    rec = json.loads(prev.model_record.read_text())
    from rse.rchain import record as RC
    e = RC.generation(cp, g - 1) or {}
    for where, want in (("model.json", rec.get("fingerprint")), ("chain.json", e.get("model_out_fingerprint"))):
        if want != fingerprint:
            die(1, f"generation {g}: the fingerprint of M_{g} ({fingerprint}) differs from {where} of generation "
                   f"{g - 1} ({want}): the checkpoint changed after it was written; refused")


def _domain(cp, gp, mock):
    from rse import runlock as RL
    from rse.rchain import roles as RR
    core = RL.load(gp.root)["core"]
    return RR.RchainDomain(core["domain"], f"fold:{gp.g}", model_path=core["model_path"], mock=mock)


def step_lock(cp, gp, mock, gpus):
    from rse.rchain import lock as LK
    nxt = next_generation(cp)
    if nxt is None:
        st = stop_state(cp)
        die(8, f"the stop rule is reached ({st['reason']}, {st['n_done']} generations done): nothing to run")
    if gp.g != nxt:
        die(4, f"generation {gp.g} requested, the next generation of this chain is {nxt}")
    mp = model_in(cp, gp.g)
    lk = LK.create_gen(cp, gp.g, mp, mock)
    check_model_in(cp, gp.g, lk["core"]["model_fingerprint"])
    from rse.rchain import record as RC
    RC.update_generation(cp, gp.g, {"status": "in_progress", "model_in": mp,
                                    "model_in_fingerprint": lk["core"]["model_fingerprint"], "fold": f"G_{gp.g}"})
    rp = gp.root / "steps" / "lock_core.json"
    CM.dump(rp, {"core": lk["core"], "core_sha": lk["core_sha"]})
    return [rp], {"model_path": mp, "core_sha": lk["core_sha"]}


def step_guard(cp, gp, mock, gpus):
    from rse import degen as DEG
    from rse import runlock as RL
    from rse.rchain import lock as LK
    lk = LK.verify_gen(gp, mock)
    prev = cp.gen(gp.g - 1) if gp.g > 1 else None
    if prev is not None and prev.lock.exists() and \
            RL.load(prev.root)["core"]["model_fingerprint"] == lk["core"]["model_fingerprint"] and \
            DEG.state(prev.guard, prev.root)["complete"]:
        gp.guard.mkdir(parents=True, exist_ok=True)
        for f in (DEG.CALIB_NAME, DEG.STABILITY):
            shutil.copy2(prev.guard / f, gp.guard / f)
        cal = DEG.load_calibration(gp.guard_calib)
        RL.add(gp.root, "guard_calibration", cal["hash"])
        DEG.require_state(gp.guard, gp.root)
        return [gp.guard_calib, gp.guard / DEG.STABILITY], {"copied_from": prev.g, "calibration": cal["hash"]}
    require_gpus(mock, "the guard calibration")
    r = DEG.run_calibration(gp.guard, None if mock else lk["core"]["model_path"], list(gpus), mock, run_dir=gp.root)
    if not r.get("stability_pass"):
        die(1, f"generation {gp.g}: the guard stability check failed ({gp.guard}/guard_stability.json)")
    return [gp.guard_calib, gp.guard / DEG.STABILITY], {"calibration": r.get("calibration")}


def step_health(cp, gp, mock, gpus):
    from rse.rchain import health as HL
    from rse.rchain import lock as LK
    lk = LK.verify_gen(gp, mock)
    dom = _domain(cp, gp, mock)
    require_gpus(mock, "the health stage")
    r = HL.run_health(gp, dom, gpus, mock, LK.concurrency(lk))
    if r.get("errors"):
        die(2, f"generation {gp.g}: health stage {r.get('failed_stage')} ended with errors or incomplete: rerun to "
               "resume")
    from rse.i2 import score as SC2
    return [gp.root / st / SC2.COMPLETE for st, _ in dom.health_stages()], r


def step_freeze(cp, gp, mock, gpus):
    from rse.rchain import health as HL
    from rse.rchain import lock as LK
    LK.verify_gen(gp, mock)
    rec = HL.freeze(gp, _domain(cp, gp, mock), mock)
    return [gp.frozen, gp.diagnosis], {"n_H": rec["H"]["n"], "n_V": rec["V"]["n"], "probe_n": rec["probe"]["n"]}


def step_experience(cp, gp, mock, gpus):
    r = part("experience").build(cp, gp, mock=mock)
    files = [gp.experience / "inputs.json"]
    if r and r.get("text_file"):
        files.append(Path(r["text_file"]))
    from rse.rchain import experience as EX
    files.append(gp.experience / EX.PRIOR_FILE)        # N_0 (generation 1; mark() skips a file that does not exist)
    return files, r


def step_sessions(cp, gp, mock, gpus):
    ses, prb = K.gpu_split(gpus)
    require_gpus(mock, "the session phase")
    r = part("sessions").run_phase(cp, gp, session_gpus=ses, probe_gpus=prb, mock=mock)
    if not gp.candidates.exists():
        die(1, f"generation {gp.g}: the session phase wrote no {gp.candidates}")
    return [gp.candidates], r


def step_seeds(cp, gp, mock, gpus):
    rec = part("seeds").build(cp, gp, mock=mock)
    return [gp.seeds_record], {"mode": rec.get("mode"), "enabled": rec.get("enabled"),
                               "seeds": [r["name"] for r in rec.get("rows") or [] if r.get("kind") == "seed"],
                               "status": {r["name"]: r.get("status") for r in rec.get("rows") or []}}


def step_filter(cp, gp, mock, gpus):
    require_gpus(mock, "the filter")
    r = part("filter").run(cp, gp, mock=mock, probe_gpus=K.gpu_split(gpus)[1])
    if not gp.filter.exists():
        die(1, f"generation {gp.g}: the filter wrote no {gp.filter}")
    return [gp.filter], {"top": (r or {}).get("top") if isinstance(r, dict) else None}


def step_gate(cp, gp, mock, gpus):
    from rse.rchain import gate as GT
    require_gpus(mock, "the gate")
    r = GT.run(cp, gp, gpus, mock, n_boot=n_boot(mock))
    if r.get("errors"):
        die(2, f"generation {gp.g}: gate stage {r.get('stage')} ended with errors or incomplete: rerun to resume")
    rec = r["record"]
    return [gp.gate_record], {"accepted": rec.get("accepted"), "skipped": rec.get("skipped")}


def step_accept(cp, gp, mock, gpus):
    from rse.rchain import gate as GT
    a = GT.decide(gp)
    return [gp.accept], {"accepted": a["name"]}


def step_merge(cp, gp, mock, gpus):
    from rse.rchain import merge as MG
    rec = MG.run(cp, gp, gpus, mock)
    return [gp.model_record], {"source": rec["source"], "path": rec["path"]}


def step_notes(cp, gp, mock, gpus):
    rec = json.loads(gp.model_record.read_text())
    part("cards").build(cp, gp, n_boot=n_boot(mock), mock=mock)
    require_gpus(mock, "the notes writer")
    meta = part("notes").write(cp, gp, writer_model_path=rec["path"], gpu=list(gpus)[0], mock=mock)
    files = [p for p in (gp.cards / "cards.json", gp.cards / "ledger.json", gp.notes) if p.exists()]
    return files, {"notes_meta": meta}


def step_done(cp, gp, mock, gpus):
    from rse.rchain import record as RC
    acc = json.loads(gp.accept.read_text())
    status = "accepted" if acc.get("accepted") else "empty"
    RC.update_generation(cp, gp.g, {"status": status,
                                    "notes_sha256": CM.sha_file(gp.notes) if gp.notes.exists() else None})
    RC.set_stop(cp, stop_state_after(cp, gp.g, status))
    return [], {"status": status}


def stop_state_after(cp, g: int, status: str) -> dict:
    """The stop state once generation g is marked done with `status` (chain.json is updated before the mark)."""
    st = stop_state(cp)
    n_done = st["n_done"] + (0 if is_done(cp.gen(g), "done") else 1)
    statuses = [gen_status(cp, k) for k in range(1, n_done + 1)]
    statuses[-1] = status
    ce = 0
    for s in reversed(statuses):
        if s != "empty":
            break
        ce += 1
    reason = None
    if ce >= K.STOP_AFTER_EMPTY:
        reason = "two_empty"
    elif n_done >= chain_max_gens(cp):
        reason = "max_gens"
    elif n_done + 1 > chain_n_folds(cp):
        reason = "folds_exhausted"
    return {"stopped": reason is not None, "reason": reason, "n_done": n_done, "consecutive_empty": ce}


STEP_FN = {"lock": step_lock, "guard": step_guard, "health": step_health, "freeze": step_freeze,
           "experience": step_experience, "sessions": step_sessions, "seeds": step_seeds, "filter": step_filter,
           "gate": step_gate, "accept": step_accept, "merge": step_merge, "notes": step_notes, "done": step_done}


def step_fn(gp, step: str):
    """The function of a step: a forked generation's experience / sessions / seeds / filter / gate are the fork's."""
    if Path(gp.fork_record).exists() and step in ("experience", "sessions", "seeds", "filter", "gate"):
        from rse.rchain import fork as FK
        return {"experience": FK.step_arms, "sessions": FK.step_promote("sessions"),
                "seeds": FK.step_promote("seeds"), "filter": FK.step_promote("filter"),
                "gate": FK.step_gate}[step]
    return STEP_FN[step]


def stop_probe_services(cp, gp) -> list:
    """Stop every live probe service of generation gp (and of its fork arms) -> the stopped dirs."""
    from rse.rchain import sessions as SS
    out = []
    dirs = [gp]
    if Path(gp.fork_record).exists():
        from rse.rchain import fork as FK
        fk = FK.load(gp) or {}
        dirs += [cp.gen(gp.g, arm=a["arm"]) for a in fk.get("arms") or []]
    else:
        dirs = [cp.gen(gp.g)]
    for x in dirs:
        rec = SS._read(Path(x.probe) / "service.pid") or {}
        if SS._alive(rec.get("pid")):
            try:
                SS.stop_service(x, wait_s=60.0)
                out.append(str(x.probe))
            except Exception:  # noqa: BLE001 - cleanup must not mask the real error
                pass
    return out


def n_boot(mock: bool) -> int:
    import os
    v = os.environ.get("RSE_N_BOOT")
    if v and mock:
        return int(v)
    return K.N_BOOT


def run_generation(cp, g: int, *, gpus: list, mock: bool, until: str | None = None) -> dict:
    """Run generation g from its first step that is not done, up to and including `until` (default: done)."""
    from rse.rchain import lock as LK
    from rse.rchain import mock as MK
    MK.refuse_outside_mock()
    if until is not None and until not in STEPS:
        die(1, f"unknown step {until!r} (steps {STEPS})")
    LK.verify_chain(cp, mock)
    gp = cp.gen(g)
    if not gp.state.exists() or not is_done(gp, "lock"):
        # a generation that has not started: it must be the next one (step_lock checks), and the previous one done
        pass
    else:
        verify_state(gp)
    ran = []
    try:
        for step in STEPS:
            if is_done(gp, step):
                if until == step:
                    break
                continue
            if step != "lock":
                verify_state(gp)
            t0 = time.time()
            files, info = step_fn(gp, step)(cp, gp, mock, list(gpus))
            mark(gp, step, files, dict(info or {}, seconds=round(time.time() - t0, 1)) if isinstance(info, dict)
                 else {"info": info, "seconds": round(time.time() - t0, 1)}, mock=mock)
            ran.append(step)
            print(f"[rchain] generation {g}: step {step} done", file=sys.stderr)
            if until == step:
                break
    finally:
        stopped = stop_probe_services(cp, gp)
        if stopped:
            print(f"[rchain] generation {g}: probe service(s) stopped on exit: {stopped}", file=sys.stderr)
    st = load_state(gp)
    return {"generation": g, "ran": ran, "done": [s for s in STEPS if s in st.get("steps", {})],
            "complete": "done" in st.get("steps", {}), "status": gen_status(cp, g)}


def loop(cp, gpus: list, mock: bool) -> dict:
    """Run next_generation until the stop rule holds."""
    from rse.rchain import lock as LK
    from rse.rchain import record as RC
    LK.verify_chain(cp, mock)
    runs = []
    while True:
        g = next_generation(cp)
        if g is None:
            st = stop_state(cp)
            RC.set_stop(cp, st)
            print(f"[rchain] stop rule: {st['reason']} after {st['n_done']} generation(s) "
                  f"({st['consecutive_empty']} trailing empty)")
            return {"runs": runs, "stop": st}
        runs.append(run_generation(cp, g, gpus=gpus, mock=mock))


def gen_state(cp, g: int | None) -> dict:
    gs = []
    k = 1
    while cp.gen(k).root.exists():
        gp = cp.gen(k)
        st = load_state(gp)
        gs.append({"g": k, "done": [s for s in STEPS if s in st.get("steps", {})],
                   "next_step": next((s for s in STEPS if s not in st.get("steps", {})), None),
                   "status": gen_status(cp, k)})
        k += 1
    out = {"generations": gs, "stop": stop_state(cp), "next_generation": next_generation(cp)}
    if g is not None:
        out["generation"] = next((x for x in gs if x["g"] == g), None)
    return out


# ---------------------------------------------------------------- CLI
def _gpus(a) -> list:
    return CM.gpus(a.gpus)


def _cmd_gen(a) -> int:
    from rse.rchain import cli as CL
    cp = CL.chain_paths(a)
    g = a.g if a.g is not None else next_generation(cp)
    if g is None:
        st = stop_state(cp)
        die(8, f"the stop rule is reached ({st['reason']}): no generation left to run")
    r = run_generation(cp, int(g), gpus=_gpus(a), mock=a.mock, until=a.until)
    print(json.dumps(r))
    return 0


def _cmd_gen_state(a) -> int:
    from rse.rchain import cli as CL
    print(json.dumps(gen_state(CL.chain_paths(a), a.g), indent=1))
    return 0


def _cmd_loop(a) -> int:
    from rse.rchain import cli as CL
    r = loop(CL.chain_paths(a), _gpus(a), a.mock)
    print(json.dumps(r["stop"]))
    return 0


def _cmd_status(a) -> int:
    from rse import runlock as RL
    from rse.rchain import cli as CL
    from rse.rchain import record as RC
    cp = CL.chain_paths(a)
    lk = RL.load(cp.root)
    rec = RC.load(cp) if cp.record.exists() else None
    print(json.dumps({"chain": str(cp.root), "domain": lk["core"]["domain"], "core_sha": lk["core_sha"],
                      "max_gens": lk["core"]["max_gens"], "n_folds": lk["core"]["roles"]["n_folds"],
                      "generations": (rec or {}).get("generations"), "stop": stop_state(cp),
                      "next_generation": next_generation(cp),
                      "final": json.loads(cp.final_paths().record.read_text()).get("verdict")
                      if cp.final_paths().record.exists() else None}, indent=1, default=str))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("gen", help="run one generation end to end (resumable)")
    CL.add_common(p, gpu=True)
    p.add_argument("--g", type=int, default=None, help="generation (default: the next one)")
    p.add_argument("--until", choices=STEPS, default=None)
    p.set_defaults(func=_cmd_gen)
    p = sub.add_parser("gen-state", help="per generation: steps done, next step; the stop state")
    CL.add_common(p)
    p.add_argument("--g", type=int, default=None)
    p.set_defaults(func=_cmd_gen_state)
    p = sub.add_parser("loop", help="generations until the stop rule")
    CL.add_common(p, gpu=True)
    p.set_defaults(func=_cmd_loop)
    p = sub.add_parser("status", help="chain summary")
    CL.add_common(p)
    p.set_defaults(func=_cmd_status)
