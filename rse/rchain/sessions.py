"""The session phase of one rchain generation (spec section 7): probe service + one lora_code sessions-only launch +
collect.

run_phase(cp, gp, session_gpus=, probe_gpus=, mock=):
  1. the GPU split is checked (non-empty, disjoint; the scripts derive it with rse.rchain.config.gpu_split);
  2. the probe service of the generation is started on the probe GPUs (a subprocess, log probe/service.log; pid in
     probe/service.pid) and must write probe/ready (exit 5 when it dies or times out);
  3. ONE lora_code sessions-only launch on the session GPUs (as iter-1's scripts/rse/common.sh sessions()):
        RSI_DATA_VIEW=R/view ./run_rsi.sh --paper B --domain <d> --gens 1 --model <M_g> --seed 42 --gpus <session>
          --run-id rchain_gNN --runs-dir gens/gNN/sessions --config plan/configs/run/B_math_r30_nosig.yaml
          --config rse/configs/rchain_sessions.yaml <fw01/profile.py --session-sets> <rchain overrides>
          <rse.* sets> --set hardware=b300 [--mock]
     (resumable by run id: a finished launch is skipped by lora_code itself);
  4. rse.collect.collect([gens/gNN/sessions/rchain_gNN], gens/gNN/collect, eval_set 'rchain_gNN', model_path=M_g),
     then every row gets 'generation' and the editor rows the chain arm (collect labels a non-'main' stage 'history');
  5. phase.json (commands, GPU split, wall times) and a row 'g<NN>_sessions' in R/gpu_hours.tsv charged to ALL GPUs
     of the phase (session + probe: the probe cost is charged to the generation).
The probe service keeps running: the filter step needs it (rse.rchain.filter stops it; ensure_service restarts a
dead one on resume). Probe switch off (open loop): no probe service during the sessions (the filter starts it for
its script probes) and the phase is charged to the session GPUs only.

Session memory plan (rse.rchain.config.session_plan; impl audit finding 10.1): vLLM budget per main replica and the
tool placement (RSE_RCHAIN_SESSION_VLLM_GIB, RSE_RCHAIN_TOOLS_ON=replicas|train), checked before the launch (exit 3
with the reason; real runs) and recorded in phase.json.

Synthetic backend (mock only, RSE_RCHAIN_MOCK_SESSIONS=synthetic): instead of the lora_code launch, the same on-disk
artifacts a sessions-only launch writes (run_config.yaml, state.json, gen_00/rse_allocation.json, rse_session.json,
candidates.jsonl, programs/<cid>.py with a valid construction note, rse_notes.jsonl freeze records,
editor/thread_<k>.jsonl, MockLoRA artifacts), with mock probes submitted through rse.rchain.probe.request.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from rse import config as C

PILOT_CFG = "plan/configs/run/B_math_r30_nosig.yaml"
SESSIONS_CFG = "rse/configs/rchain_sessions.yaml"
MOCK_SESSIONS_ENV = "RSE_RCHAIN_MOCK_SESSIONS"
READY_TIMEOUT_ENV = "RSE_RCHAIN_PROBE_READY_S"
READY_TIMEOUT_S = 3 * 3600                    # servers + the zero cache (48 items x 2 samples at 32k): UNMEASURED
MOCK_READY_TIMEOUT_S = 180
WARMUP_ENV = "RSE_RCHAIN_PARALLEL_WARMUP"      # on (default): probe service and editor side warm up concurrently
PRESTART_MAX_S = 12 * 3600                    # barrier: longest wait for a deferred service start (fork pre-warm)


def parallel_warmup(env: dict | None = None) -> bool:
    v = (os.environ if env is None else env).get(WARMUP_ENV, "on")
    if v not in ("on", "off"):
        raise PhaseError(1, f"{WARMUP_ENV} must be on or off, got {v!r}")
    return v == "on"


def wait_ready(gp, mock: bool, timeout_s: float | None = None) -> dict:
    """The barrier of the session phase (review round 2, item 12a): block until the generation's probe service wrote
    probe/ready. A deferred start (no service.pid yet: a fork arm pre-warmed while the previous arm's filter holds the
    probe GPUs) is waited for up to PRESTART_MAX_S; once started, up to the ready timeout. Death / failure: exit 5."""
    from rse.rchain import probe as PR
    L = PR.Layout(gp.probe)
    tmax = float(timeout_s if timeout_s is not None else os.environ.get(
        READY_TIMEOUT_ENV, MOCK_READY_TIMEOUT_S if mock else READY_TIMEOUT_S))
    t0 = time.time()
    t_start = None
    while not L.ready.exists():
        rec = _read(L.root / "service.pid") or {}
        if rec.get("pid"):
            t_start = t_start or time.time()
            if L.failed.exists() or not _alive(rec.get("pid")):
                if L.ready.exists():
                    break
                raise PhaseError(5, f"the probe service died before it was ready (log {L.log}; "
                                    f"{(_read(L.failed) or {}).get('error', '')[:400]})")
            if time.time() - t_start > tmax:
                raise PhaseError(5, f"the probe service was not ready after {tmax:.0f}s (log {L.log})")
        elif time.time() - t0 > (PRESTART_MAX_S if not mock else tmax):
            raise PhaseError(5, "the probe service was never started (deferred start timed out)")
        time.sleep(0.05 if mock else 5.0)
    return {"waited_s": round(time.time() - t0, 1)}


class PhaseError(SystemExit):
    """A refusal of the session phase with the CLI exit code (5: probe service; 1: launch / collect)."""

    def __init__(self, code: int, msg: str):
        print(f"[rchain sessions] {msg}", file=sys.stderr, flush=True)
        super().__init__(code)
        self.msg = msg


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _dump(p, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)


def _read(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def python() -> str:
    """The interpreter of the probe service (the scripts export RSI_PYTHON; else this one)."""
    return os.environ.get("RSI_PYTHON") or sys.executable


def check_split(session_gpus: list, probe_gpus: list) -> None:
    s, p = [int(x) for x in session_gpus], [int(x) for x in probe_gpus]
    bad = []
    if not s or not p:
        bad.append(f"empty GPU set (session {s}, probe {p})")
    if set(s) & set(p):
        bad.append(f"session GPUs {s} and probe GPUs {p} overlap")
    if len(set(s)) != len(s) or len(set(p)) != len(p):
        bad.append("a GPU is listed twice")
    if bad:
        raise PhaseError(1, "GPU split refused: " + "; ".join(bad))


# ---------------------------------------------------------------- the probe service
def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    try:                                           # a zombie child counts as dead
        r = os.waitpid(int(pid), os.WNOHANG)
        return r == (0, 0)
    except ChildProcessError:
        return True
    except OSError:
        return False


def service_cmd(cp, gp, probe_gpus: list, mock: bool) -> list:
    dom = _core(cp)["domain"]
    cmd = [python(), "-I", str(C.REPO / "rse" / "rchain" / "cli.py"), "probe-serve", "--domain", dom,
           "--chain-dir", str(cp.root), "--gen", str(gp.g), "--gpus", ",".join(str(int(x)) for x in probe_gpus)]
    if getattr(gp, "arm", None):
        cmd += ["--arm", gp.arm]
    return cmd + (["--mock"] if mock else [])


def service_alive(gp) -> bool:
    rec = _read(Path(gp.probe) / "service.pid") or {}
    return _alive(rec.get("pid")) and (Path(gp.probe) / "ready").exists()


def ensure_service(cp, gp, probe_gpus: list, mock: bool, timeout_s: float | None = None, wait: bool = True) -> dict:
    """Start the generation's probe service unless a live one is ready; wait for probe/ready (exit 5 on death /
    timeout; wait=False: return right after the start, the session launch's barrier waits). -> {'pid', 'started',
    'cmd'}."""
    from rse.rchain import probe as PR
    L = PR.Layout(gp.probe)
    pidf = L.root / "service.pid"
    rec = _read(pidf) or {}
    if _alive(rec.get("pid")) and L.ready.exists() and not L.stop.exists():
        return {"pid": rec["pid"], "started": False, "cmd": rec.get("cmd")}
    if _alive(rec.get("pid")):                     # alive but stopping / not ready: wait for it to go away
        _terminate(int(rec["pid"]))
    L.root.mkdir(parents=True, exist_ok=True)
    for f in (L.ready, L.stop, L.failed):
        f.unlink(missing_ok=True)
    cmd = service_cmd(cp, gp, probe_gpus, mock)
    env = dict(os.environ)
    env.pop("RSI_DATA_VIEW", None)                 # the service reads the screen items through RchainDomain
    log = open(L.log, "a")
    log.write(f"\n=== {time.strftime('%FT%TZ', time.gmtime())} start: {' '.join(cmd)}\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(C.REPO), env=env,
                            start_new_session=True)
    log.close()
    _dump(pidf, {"pid": proc.pid, "cmd": cmd, "started": time.strftime("%FT%TZ", time.gmtime()),
                 "gpus": [int(x) for x in probe_gpus]})
    if not wait:
        return {"pid": proc.pid, "started": True, "cmd": cmd, "ready_s": None, "deferred_wait": True}
    tmax = float(timeout_s if timeout_s is not None else os.environ.get(
        READY_TIMEOUT_ENV, MOCK_READY_TIMEOUT_S if mock else READY_TIMEOUT_S))
    t0 = time.time()
    while not L.ready.exists():
        rc = proc.poll()
        if rc is not None:
            raise PhaseError(5, f"the probe service exited with code {rc} before it was ready (log {L.log}; "
                                f"{(_read(L.failed) or {}).get('error', '')[:400]})")
        if time.time() - t0 > tmax:
            _terminate(proc.pid)
            raise PhaseError(5, f"the probe service was not ready after {tmax:.0f}s (log {L.log}); stopped")
        time.sleep(0.1 if mock else 5.0)
    return {"pid": proc.pid, "started": True, "cmd": cmd, "ready_s": round(time.time() - t0, 1)}


def _terminate(pid: int, wait_s: float = 60.0) -> None:
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (OSError, ProcessLookupError):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    t0 = time.time()
    while _alive(pid) and time.time() - t0 < wait_s:
        time.sleep(0.2)
    if _alive(pid):
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            pass


def stop_service(gp, wait_s: float = 600.0) -> dict:
    """probe/stop, then wait for the service to drain and exit (killed after wait_s)."""
    from rse.rchain import probe as PR
    PR.stop(gp.probe)
    rec = _read(Path(gp.probe) / "service.pid") or {}
    pid = rec.get("pid")
    t0 = time.time()
    while _alive(pid) and time.time() - t0 < wait_s:
        time.sleep(0.1)
    killed = False
    if _alive(pid):
        _terminate(int(pid))
        killed = True
    return {"pid": pid, "stopped": True, "killed": killed, "wait_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- launch arguments
def _core(cp) -> dict:
    from rse import runlock as RL
    return RL.load(cp.root)["core"]


def binding(cp, gp, mock: bool) -> dict:
    from rse.rchain import lock as LK
    ch = LK.verify_chain(cp, mock)
    gl = LK.verify_gen(gp, mock)
    inp = _read(Path(gp.experience) / "inputs.json") or {}
    if not inp.get("inputs_sha256"):
        raise PhaseError(4, f"{gp.experience}/inputs.json missing (step experience)")
    if not gl.get("guard_calibration"):
        raise PhaseError(4, f"{gp.root}: no guard calibration in the generation lock (step guard)")
    return {"run_lock": gl["core_sha"], "chain_core_sha": ch["core_sha"], "gen_core_sha": gl["core_sha"],
            "experience_sha256": inp["inputs_sha256"], "guard_calibration": gl["guard_calibration"]}


def session_model(gp, mock: bool) -> str:
    """--model of the launch: M_g (the generation lock's model path); mock: the model key (the mock editor)."""
    from rse import runlock as RL
    mp = RL.load(gp.root)["core"]["model_path"]
    if mock or str(mp).startswith("mock:"):
        return C.MODEL
    return str(mp)


def memory_args(plan: dict) -> list[str]:
    """--set values of the session memory plan (real runs)."""
    gib = int(plan["replica_vllm_gib"])
    args = json.dumps(["--rsi-gpu-memory-gib", str(gib), "--gpu-memory-utilization", "0.55", "--max-model-len",
                       "131072", "--max-num-seqs", "64", "--max-logprobs", "20"])
    out = [f"server.main_args={args}"]
    if plan["tools_on"] == "replicas":
        out += ["gpu_layout.tools_on_replicas=true", f"gpu_layout.replica_vllm_gib={gib}"]
    else:
        out += ["gpu_layout.tools_on_replicas=false"]
    return out


def check_plan(mock: bool) -> dict:
    """The session memory plan on this node's cards; real runs refuse (exit 3) a plan with problems."""
    from rse.rchain import config as RC
    card = None
    if not mock:
        from rse.lcb import config as L
        card = L.gpu_total_gib(RC.gpu_split()[0])
    plan = RC.session_plan(card)
    print(f"[rchain sessions] {RC.plan_text(plan)}", file=sys.stderr, flush=True)
    if plan["problems"] and not mock:
        raise PhaseError(3, "the session memory plan is refused: " + "; ".join(plan["problems"]))
    return plan


def overrides(cp, gp, *, mock: bool, arm: str, n_screen: int, bind: dict, plan: dict | None = None) -> list[str]:
    """The --set values of the launch after the profile's session sets (spec section 2), in order."""
    from rse.rchain import config as RC
    from rse.rchain import lock as LK
    exp = Path(gp.experience)
    k = RC.K_SESSIONS
    explore_s = RC.PROBE_TIMEOUT_S + 300
    out = [f"decoding.screen.max_tokens={RC.CAP}", f"decoding.gate.max_tokens={RC.CAP}",
           f"simple.screen_n={int(n_screen)}",
           f"search.threads={k}", f"search.max_candidates={k}", "search.steps=1",
           f"mock_overrides.search.threads={k}", f"mock_overrides.search.max_candidates={k}",
           f"editor.explore.timeout_s={explore_s}",
           f"editor.proposal_wall_s={2400 + RC.PROBE_MAX_PER_SESSION * explore_s}",
           f"fw01.screen_ids_file={cp.screen_ids}"]
    if not mock:
        out += memory_args(plan or RC.session_plan(None))
    out += ["rse.stage=rchain", f"rse.generation={gp.g}", f"rse.chain_dir={cp.root}",
            f"rse.mock={'true' if mock else 'false'}", f'rse.arms=["{arm}"]',
            f"rse.history_dir.{arm}={exp / arm}", f"rse.experience.{arm}={exp / (arm + '.txt')}",
            f"rse.probe_dir={gp.probe}"]
    if getattr(gp, "arm", None):
        out.append(f"rse.fork_arm={gp.arm}")
    sw = LK.effective_switches(cp, gp)
    out += [f"rse.switches.{k}={sw[k]}" for k in sorted(sw)]
    out += [f"rse.binding.{key}={bind[key]}" for key in sorted(bind)]
    return out


def profile_sets() -> list[str]:
    from fw01 import profile as P
    return list(P.session_sets())


def launch_cmd(cp, gp, *, session_gpus: list, mock: bool, arm: str, n_screen: int, bind: dict,
               plan: dict | None = None) -> list[str]:
    dom = _core(cp)["domain"]
    cmd = [str(C.REPO / "run_rsi.sh"), "--paper", "B", "--domain", dom, "--gens", "1",
           "--model", session_model(gp, mock), "--seed", str(C.SEED),
           "--gpus", ",".join(str(int(x)) for x in session_gpus), "--run-id", f"rchain_g{gp.g:02d}",
           "--runs-dir", str(gp.sessions), "--config", PILOT_CFG, "--config", SESSIONS_CFG]
    for s in profile_sets() + overrides(cp, gp, mock=mock, arm=arm, n_screen=n_screen, bind=bind, plan=plan):
        cmd += ["--set", s]
    for s in getattr(gp, "smoke_sets", None) or []:      # cli.py smoke only (rse.rchain.smoke: a short session)
        cmd += ["--set", s]
    cmd += ["--set", "hardware=b300"]
    return cmd + (["--mock"] if mock else [])


def launch_env(cp) -> dict:
    env = dict(os.environ)
    env["RSI_DATA_VIEW"] = str(cp.view)
    env["RSE_MODEL"] = C.MODEL
    env["FW01_MODEL"] = C.MODEL
    env.pop("FW01_BUDGET", None)
    return env


def search_done(gp) -> bool:
    st = _read(Path(gp.session_run) / "state.json") or {}
    return any(str(k).endswith("/search") for k in st)


# ---------------------------------------------------------------- collect
def collect(cp, gp, mock: bool) -> dict:
    """rse.collect.collect over the generation's launch, then the chain arm / generation on every row (idempotent)."""
    from rse import collect as CL
    from rse import runlock as RL
    from rse.rchain import config as RC
    from rse.rchain import lock as LK
    core = _core(cp)
    sw = LK.effective_switches(cp, gp)
    arm = RC.EXPERIENCE_ARMS[sw["experience"]]
    p = Path(gp.candidates)
    cj = _read(p)
    if cj and (cj.get("rchain") or {}).get("generation") == gp.g:
        return cj
    mp = RL.load(gp.root)["core"]["model_path"]
    CL.collect([Path(gp.session_run)], Path(gp.collect), eval_set=f"rchain_g{gp.g:02d}", mock=mock,
               model_path=None if mock else mp)
    cj = json.loads(p.read_text())
    for r in cj["rows"]:
        r["generation"] = gp.g
        if r.get("kind") == "editor":
            r["arm"] = arm
    arms_ = {}
    for r in cj["rows"]:
        arms_.setdefault(r["arm"], []).append(r["name"])
    cj["allocation"]["arms"] = {a: sorted(v) for a, v in sorted(arms_.items())}
    cj["rchain"] = {"generation": gp.g, "arm": arm, "domain": core["domain"], "model_path": mp,
                    "fork_arm": getattr(gp, "arm", None), "switches": sw,
                    "rule": "rse.collect rows; editor rows relabelled with the chain arm, every row with the generation"}
    _dump(p, cj)
    return cj


# ---------------------------------------------------------------- gpu hours
def gpu_hours_row(cp, label: str, seconds: float, n_gpus: int, rc: int, mock: bool) -> None:
    p = Path(cp.gpu_hours)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text("label\tseconds\tgpus\tgpu_hours\tfinished_utc\texit\tmock\tgdn_backend\n")
    with open(p, "a") as f:
        f.write(f"{label}\t{int(seconds)}\t{round(float(n_gpus), 2):g}\t{seconds * n_gpus / 3600:.2f}\t"
                f"{time.strftime('%FT%TZ', time.gmtime())}\t{int(rc)}\t{int(bool(mock))}\t{C.gdn_backend()}\n")


# ---------------------------------------------------------------- the phase
def run_phase(cp, gp, *, session_gpus: list, probe_gpus: list, mock: bool, probe_gate=None) -> dict:
    """probe_gate: a threading.Event set when the probe GPUs are free (fork pre-warm: the previous arm's filter); the
    session side starts at once, the probe service when the event is set, the proposals at the barrier."""
    check_split(session_gpus, probe_gpus)
    if not mock and not _gpus_visible():
        raise PhaseError(9, "no visible GPU (nvidia-smi / CUDA): the session phase needs GPUs")
    synthetic = os.environ.get(MOCK_SESSIONS_ENV, "lora") == "synthetic"
    if os.environ.get(MOCK_SESSIONS_ENV) not in (None, "", "lora", "synthetic"):
        raise PhaseError(1, f"{MOCK_SESSIONS_ENV} must be 'lora' or 'synthetic'")
    if synthetic and not mock:
        raise PhaseError(3, f"{MOCK_SESSIONS_ENV}=synthetic is a mock-only switch (RSE_MOCK=1)")
    from rse.rchain import config as RC
    from rse.rchain import lock as LK
    sw = LK.effective_switches(cp, gp)
    arm = RC.EXPERIENCE_ARMS[sw["experience"]]
    probe = sw.get("probe", "on") != "off"
    bind = binding(cp, gp, mock)
    plan = check_plan(mock)
    screen = json.loads(Path(cp.screen_ids).read_text())
    phase_p = Path(gp.sessions) / "phase.json"
    phase = _read(phase_p) or {"generation": gp.g, "attempts": []}
    att = {"started": time.strftime("%FT%TZ", time.gmtime()), "session_gpus": [int(x) for x in session_gpus],
           "probe_gpus": [int(x) for x in probe_gpus] if probe else [], "backend": "synthetic" if synthetic else
           "lora_code", "mock": bool(mock), "fork_arm": getattr(gp, "arm", None), "switches": sw,
           "session_memory_plan": plan}
    phase["attempts"].append(att)
    _dump(phase_p, phase)
    t0 = time.time()
    rc = 0
    svc = {}
    par = parallel_warmup()
    att["parallel_warmup"] = par
    gate_wait = 0.0

    def start_probe(wait: bool):
        nonlocal gate_wait
        if probe_gate is not None:
            tg = time.time()
            probe_gate.wait()
            gate_wait = time.time() - tg
        return ensure_service(cp, gp, probe_gpus, mock, wait=wait)
    try:
        done = (not synthetic) and search_done(gp)
        if probe and (done or not par):
            svc = start_probe(True)                         # sequential warm-up (or a finished launch: the filter)
        elif not probe:
            svc = {"skipped": "probe switch off (open loop): no probe service during the sessions"}
        else:
            svc = None
        att["probe_service"] = svc
        att["probe_ready_s"] = round(time.time() - t0, 1)
        _dump(phase_p, phase)
        if synthetic:
            if svc is None:
                att["probe_service"] = start_probe(False)
                att["barrier"] = wait_ready(gp, mock)       # the launch's barrier, emulated
            att["synthetic"] = synthetic_sessions(cp, gp, bind=bind, arm=arm, switches=sw)
        elif done:
            att["launch"] = {"skipped": "the launch's search is finished (state.json)"}
        else:
            cmd = launch_cmd(cp, gp, session_gpus=session_gpus, mock=mock, arm=arm, n_screen=len(screen), bind=bind,
                             plan=plan)
            att["launch_cmd"] = cmd
            _dump(phase_p, phase)
            Path(gp.logs).mkdir(parents=True, exist_ok=True)
            t1 = time.time()
            env = launch_env(cp)
            deferred = svc is None and probe_gate is not None
            if svc is None and not deferred:                # parallel warm-up: the service starts, the launch at once
                svc = att["probe_service"] = start_probe(False)
            if deferred:
                env["RSE_RCHAIN_PROBE_DEFERRED"] = "1"
            with open(Path(gp.logs) / "sessions.log", "a") as log:
                proc = subprocess.Popen(cmd, cwd=str(C.REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    if deferred:                            # fork pre-warm: the service when the probe GPUs are free
                        att["probe_service"] = start_probe(False)
                        _dump(phase_p, phase)
                    rcode = proc.wait()
                except BaseException:
                    _terminate(proc.pid)
                    raise
            att["launch"] = {"exit": rcode, "wall_s": round(time.time() - t1, 1)}
            att["barrier"] = _read(Path(gp.sessions) / "barrier.json")
            _dump(phase_p, phase)
            if rcode != 0 or not search_done(gp):
                rc = rcode or 1
                raise PhaseError(1, f"the session launch ended with exit {rcode} (log {gp.logs}/sessions.log); "
                                    "rerun resumes it")
        cj = collect(cp, gp, mock)
        att["collect"] = {"n_rows": len(cj["rows"]), "candidates_sha256": hashlib.sha256(
            Path(gp.candidates).read_bytes()).hexdigest()}
    except SystemExit as e:
        rc = rc or (e.code if isinstance(e.code, int) else 1)
        att["error"] = getattr(e, "msg", None) or str(e.code)
        raise
    finally:
        wall = time.time() - t0
        att["wall_s"] = round(wall, 1)
        att["probe_gate_wait_s"] = round(gate_wait, 1)
        att["finished"] = time.strftime("%FT%TZ", time.gmtime())
        _dump(phase_p, phase)
        lab = f"g{gp.g:02d}_sessions" + (f"_{gp.arm}" if getattr(gp, "arm", None) else "")
        # the probe GPUs are charged from the service start on (a fork pre-warm waits while another arm holds them)
        gpu_h_gpus = len(session_gpus) + ((len(probe_gpus) * (wall - gate_wait) / wall) if (probe and wall > 0) else 0)
        gpu_hours_row(cp, lab, wall, gpu_h_gpus, rc, mock)
    return {"generation": gp.g, "arm": arm, "fork_arm": getattr(gp, "arm", None), "switches": sw,
            "candidates": str(gp.candidates), "n_rows": len(cj["rows"]),
            "phase": str(phase_p), "probe_service_pid": (att.get("probe_service") or {}).get("pid"), "wall_s": round(wall, 1)}


def _gpus_visible() -> bool:
    import shutil
    if not shutil.which("nvidia-smi"):
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# ---------------------------------------------------------------- synthetic mock backend
SYNTH_PROGRAM = """CONSTRUCTION_NOTE = {note}


def main(api):
    mods = [m['module'] for m in api.modules(leaf='down_proj')][:2]
    lo = api.new_lora()['lora']
    s = api.svd(mods[0], k=4)
    lo = api.scale_singular(lo, mods[0], s['handle'], [0], [{scale}])['lora']
    return {{'lora': lo}}
"""


def _synth_note(th: int, arm: str) -> dict:
    return {"诊断": f"Synthetic session {th} ({arm}): read the diagnosis table of my own answers on the screen problems; "
                    "most lost points are truncated answers on long problems, some are wrong finished answers.",
            "假设": "A small low-rank change of a mid-layer MLP output can favour lines of thought that finish within "
                    "the budget without making correct answers longer.",
            "构造": "Built the change with svd and scale_singular on one mid-layer down_proj at a small scale.",
            "自检": "Checked that the program returns a non-empty LoRA within the rank and norm limits and probed it.",
            "预期": f"gain: +{0.5 + 0.1 * (th % 5):.1f} points; length: {'shorter' if th % 2 else 'same'}"}


def synthetic_sessions(cp, gp, *, bind: dict, arm: str, switches: dict | None = None) -> dict:
    """Mock only: the artifacts of a finished sessions-only launch for every thread, with th % 4 mock probes per
    thread through the probe service (the last one of the submitted artifact for odd threads)."""
    from lora_code.mock import MockLoRA
    from rse import hooks as RHK
    from rse.rchain import config as RC
    from rse.rchain import hooks as HK
    from rse.rchain import probe as PR
    rd = Path(gp.session_run)
    gd = rd / "gen_00"
    if search_done(gp):
        return {"skipped": "synthetic launch already finished"}
    (gd / "programs").mkdir(parents=True, exist_ok=True)
    (gd / "editor").mkdir(parents=True, exist_ok=True)
    (gd / "candidates").mkdir(parents=True, exist_ok=True)
    sw = dict(switches or {})
    cfg = {"rse": {"stage": "rchain", "generation": gp.g, "chain_dir": str(cp.root), "mock": True, "arms": [arm],
                   "experience": {arm: str(Path(gp.experience) / f"{arm}.txt")},
                   "history_dir": {arm: str(Path(gp.experience) / arm)}, "probe_dir": str(gp.probe),
                   "fork_arm": getattr(gp, "arm", None), "switches": sw, "binding": dict(bind)},
           "decoding": {"screen": {"max_tokens": RC.CAP}, "gate": {"max_tokens": RC.CAP}}}
    import yaml
    (rd / "run_config.yaml").write_text(yaml.safe_dump({"model_path": session_model(gp, True), "mock": True,
                                                         "seed": C.SEED, "paper": "B", "synthetic": True,
                                                         "paper_cfg": cfg}))
    k = RC.K_SESSIONS
    assign = HK.assign_arms(cfg, k, 4)
    HK.write_allocation(gd, cfg, assign, C.SEED)
    seeds = {th: HK.editor_seed(cfg, C.SEED, th) for th in assign}
    HK.write_session(gd, cfg, assign, seeds, {th: th % 4 for th in assign})
    rows, probes = [], 0
    for th in sorted(assign):
        cid = f"g00_t{th:02d}_s0"
        scale = round(0.97 - 0.01 * th, 3)
        note = _synth_note(th, arm)
        prog = SYNTH_PROGRAM.format(note=json.dumps(note, ensure_ascii=False), scale=scale)
        (gd / "programs" / f"{cid}.py").write_text(prog)
        rel = round(0.01 + 0.004 * th, 4)
        layer = 10 + th % 8
        lo = MockLoRA({f"layers.{layer}.mlp.down_proj": {"rank": 4, "rel": rel}}, gain=0.01 * (th % 3),
                      damage=0.005 * (th % 2), ops=[["svd_scale", scale]], meta={"synthetic": True, "thread": th})
        art_p = gd / "candidates" / f"{cid}.json"
        art_p.write_text(json.dumps(lo.to_json()))
        n = HK.mock_probes(th) if sw.get("probe", "on") != "off" else 0
        calls = []
        for j in range(n):
            last = j == n - 1 and th % 2 == 1
            obj = lo if last else MockLoRA(lo.modules_, lo.gain + 0.002 * (j + 1), lo.damage,
                                           lo.ops + [["try", j]], lo.meta)
            res = PR.request(gp.probe, thread=th, lora_obj_or_file=obj, kind="editor", mock=True, cid=cid,
                             timeout_s=120)
            probes += 1
            calls.append({"role": "assistant", "tool_calls": [{"name": "run_python", "arguments": {
                "code": "print('probe', api.probe(lo))"}}], "probe_result": PR.editor_view(res, th, gp.probe)
                if res.get("ok") else res})
        with open(gd / "editor" / f"thread_{th}.jsonl", "w") as f:
            for c in calls:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        art = {"cid": cid, "path": str(art_p), "keep": False, "modules": len(lo.modules()), "max_rank": lo.max_rank(),
               "digest": lo.digest(), "kind": "lora", "tools_used": {"svd": 1, "scale_singular": 1, "new_lora": 1,
                                                                     "modules": 1},
               "strategy": "svd_scale", "seconds": 0.1, "explore_gpu_s": 0.0, "build_gpu_s": 0.0,
               "budget_exhausted": False,
               "edit": {"groups": [{"type": "mlp.down_proj", "layers": [layer], "n": 1, "rank": 4, "rel_norm": rel}]}}
        art2, err = RHK.after_build(gd, cid, th, arm, prog, art, None)
        rows.append({"cid": cid, "thread": th, "step": 0, "program": f"programs/{cid}.py", "artifact": art2,
                     "error": err, "cost": {}})
    with open(gd / "candidates.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    _dump(rd / "state.json", {"gen00/search": {"done": time.strftime("%FT%TZ", time.gmtime()), "synthetic": True,
                                               "n": len(rows)}})
    return {"threads": len(rows), "probes": probes, "run_dir": str(rd)}
