"""Accuracy-step job queue, baseline selection and time estimate (2026-12-12; run_accuracy.sh drives it). Standard
library only, Python 3.9.

    python -I edit_code/extra/acc_queue.py prov --results DIR --name N --hash H --tasks "$TASKS"
        -> exit 0: acc_<N> holds this config's complete results at these TASKS; 2: another config's results; 1: else
    python -I edit_code/extra/acc_queue.py run --jobs FILE --results DIR --tasks "$TASKS" --gpus 0,..,7 \
        [--per-model 2] [--eval-cmd edit_code/extra/eval_tasks.sh] [--version V] [--widen 1]
        FILE: one job per line, NAME<TAB>MODEL_DIR<TAB>CONFIG_HASH, in queue order
    python -I edit_code/extra/acc_queue.py select --extra $X --prefix final[_<tag>] --mode MODE [--no-b5a]
        -> one line per baseline: NAME<TAB>KIND<TAB>KL<TAB>STATUS<TAB>CONFIG_FILE<TAB>NOTE ('-' = empty)
    python -I edit_code/extra/acc_queue.py check --jobs FILE --results DIR --tasks "$TASKS" [--allow-errors]
        -> exit 0 when every job's results are complete (--allow-errors: generation errors tolerated; ACC_ALLOW_FAILED)
    python -I edit_code/extra/acc_queue.py errors --results DIR [--names bf16 q0] [--tasks "$TASKS"]
        -> per task the generation errors of existing results (summary.json, generation_failed records); exit 1 if any
    python -I edit_code/extra/acc_queue.py estimate --results DIR --refs bf16 q0 --tasks "$TASKS" --gpus ... \
        --models N --extra $X [--modes all best-per-kind top:3 none] [--current MODE]

Queue (run). The GPUs are a pool; a model gets --per-model of them (ACC_GPUS_PER_MODEL, default 2: four models at a
time on 8 GPUs; 8 = the old layout, one model on all GPUs), its own HTTP port (--port-base + i) and data-parallel RPC
port (--rpc-base + i), its own log (acc_<name>/queue_eval.log) and served name (= its result name); a finished model's
GPUs go to the next job at once. Jobs start in file order (run_accuracy.sh: the registered models first, then the
baselines by report-set KL, lowest first). Widening (--widen 1, default): when the number of jobs to run is not a
multiple of the number of slots, the first r = jobs mod slots jobs (all of them when fewer than the slots) share ALL
GPUs at once (multiples of --per-model, as even as possible) and the rest runs in full waves, instead of a last wave
with most GPUs idle (17 models on 4 slots: one model on 8 GPUs, then 4 x 4). A job whose results are complete
(prov 0) is skipped; one holding another config's results (prov 2) stops the queue before anything starts.
provenance.json is written when a job STARTS (status "running", with the queue layout) and finalised at its end
("done" when the eval command exits 0 and incomplete_reasons() is empty: every task of TASKS in summary.json with
its sample count as decoding.n, n_generation_errors 0 (2026-12-12, audit: a failed generation is graded 0 = a wrong
answer, never acceptable) and its <task>.jsonl; else "failed", with the reasons); a running / failed
record of the same config counts as incomplete (it is redone), one of another config is never overwritten. Every
job runs in its own session (process group). (audit) When a job ends, its whole group is ended (TERM, then KILL
after --kill-grace s, whatever the leader's state: vLLM's EngineCore / data-parallel workers outlive the leader) and
its GPUs / ports return to the pool only when nvidia-smi lists no compute process on those GPUs and the ports bind
(up to --release-timeout s). (audit 2, plainest behaviour for an unattended day on a shared node) When that cannot be
confirmed, the queue HALTS: no new job starts, the running ones finish, exit 1 naming the GPUs / ports and the models
not started (a rerun skips the complete ones). Zombies (unreaped orphans, e.g. in a container without a reaping
init) do not count as alive. Any error inside the queue stops the running jobs before it is raised. NO_GPU_CHECK=1
skips nvidia-smi (CPU tests); ACC_NVIDIA_SMI overrides its path; GPUS may be indices or GPU UUIDs. On SIGTERM /
SIGINT / SIGHUP (not when ignored, as under nohup) the queue stops all jobs (TERM, KILL after --kill-grace s, all
groups at once, no wait for the GPUs to show free) and marks them failed.
A failing model does not stop the others; the queue exits 1 at the end when any failed, listing them.
Provenance (both files written atomically): name, config_hash, tasks, model, version, status, started_utc,
finished_utc, wall_seconds, layout = {queue: gpus_per_model, gpus, slot GPUs, port, rpc port, widened; eval:
eval_tasks.sh's layout.json (data-parallel size, tasks in parallel, sequence cap, vLLM arguments)}.

Selection (select). Baseline kinds b6 (tool_random), b5b (EvoPress, best_gpuh.json endpoint), b5a (if present and
not --no-b5a), tpe2 (Solver-TPE dedupe v2), arch (archive search); a seed = a directory <kind>_s<k> under $X; its
config = configs/<prefix>/<name>.json, the file final_compare.py picks wrote from the same endpoint the report-set KL
was scored on. KL = mean over the report-set repeats of heldout_math (<prefix>_heldout_math_r*/scores.json, the
rows the old BEST rule read; they exist only after run_final.sh, i.e. after the freeze). Order: KL ascending (no KL
last), ties by name. Modes (ACC_BASELINES, pinned in the freeze manifest): all; none; best (the old rule: the
lowest-KL b5a_ / b6_ seed); best-per-kind (the lowest-KL seed of every kind run); top:K (the K lowest-KL configs).
STATUS: evaluate | excluded (the mode left it out) | no_pick (directory without a picked config file) | not_run (a
kind without any directory: one line, NAME = the kind).

Estimate. Reads only acc_<ref>/summary.json (per task generation_seconds, decoding.n, units, usage when recorded),
acc_<ref>/<task>.jsonl output lengths when usage is not recorded (characters / CHARS_PER_TOKEN) and vllm.log
timestamps (server start-up); see estimate() for the assumptions it prints.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

KINDS = ("b6", "b5b", "b5a", "tpe2", "arch")        # 2026-12-12: the search-baseline kinds that get accuracy
BLIND_PARTS = ("report_kl", "report_sets")


def utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


def say(*x) -> None:
    print(f"[acc_queue] {time.strftime('%H:%M:%S')} " + " ".join(str(v) for v in x), flush=True)


def task_names(tasks: str) -> list[str]:
    return [t.split(":", 1)[0] for t in tasks.split() if t.strip()]


def read_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def write_json_atomic(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


# ----------------------------------------------------------------------------------------------------- provenance
def task_pairs(tasks: str) -> list[tuple[str, int]]:
    return [(t.split(":", 1)[0], int(t.split(":", 1)[1]) if ":" in t else 1) for t in tasks.split() if t.strip()]


def incomplete_reasons(d: Path, tasks: str, allow_errors: bool = False) -> list[str]:
    """(2026-12-12, audit) why d does not hold complete results at TASKS ([] = complete): for every task, its
    summary.json entry with decoding.n equal to the task's sample count, n_generation_errors == 0 (a failed
    generation is graded 0 = a wrong answer: never acceptable) and its <task>.jsonl. allow_errors (audit 2, only
    for `check --allow-errors`, ACC_ALLOW_FAILED=1): generation errors are not a reason."""
    d = Path(d)
    s = read_json(d / "summary.json")
    if not isinstance(s, dict):
        return ["no summary.json"]
    out = []
    for t, n in task_pairs(tasks):
        e = s.get(t)
        if not isinstance(e, dict):
            out.append(f"{t}: not in summary.json")
            continue
        dn = int(((e.get("decoding") or {}).get("n")) or 0)
        if dn != n:
            out.append(f"{t}: decoding.n {dn} != {n}")
        ne = int(e.get("n_generation_errors") or 0)
        if ne and not allow_errors:
            out.append(f"{t}: {ne} generation error(s)")
        if not (d / f"{t}.jsonl").is_file():
            out.append(f"{t}: no {t}.jsonl")
    return out


def prov_status(d: Path, h: str, tasks: str) -> int:
    """0: d holds this config's complete results at these TASKS (provenance.json with this hash and TASKS, status
    'done' or none (written before 2026-12-12, after a finished evaluation), and incomplete_reasons() empty); 2:
    another config's results (a provenance.json with another hash, whatever its status); 1: otherwise (absent, same
    config at other TASKS, running / failed, no provenance, incomplete or with generation errors)."""
    d = Path(d)
    if not d.is_dir():
        return 1
    r = read_json(d / "provenance.json") or {}
    if r.get("config_hash") not in (None, h):
        return 2
    ok = (r.get("config_hash") == h and r.get("tasks") == tasks and r.get("status", "done") == "done"
          and not incomplete_reasons(d, tasks))
    return 0 if ok else 1


def complete_summary(d: Path, tasks: str) -> bool:
    return not incomplete_reasons(d, tasks)


def count_errors(results: Path, names: list[str], tasks: str | None = None) -> int:
    """(2026-12-12, audit) generation errors in existing result directories (CPU; reads summary.json and the
    <task>.jsonl files only): per task n_generation_errors of summary.json and the records with status
    generation_failed (each was graded 0); prints a table, returns the total number of failed records."""
    total = 0
    print(f"{'result':16s} {'task':13s} {'n':>3s} {'records':>8s} {'summary errors':>15s} {'generation_failed':>18s}")
    for name in names:
        d = Path(results) / f"acc_{name}"
        s = read_json(d / "summary.json") or {}
        ts = [t for t, _ in task_pairs(tasks)] if tasks else sorted(k for k, v in s.items() if isinstance(v, dict))
        if not s:
            print(f"{name:16s} (no summary.json in {d})")
        for t in ts:
            e = s.get(t) or {}
            nrec = nfail = 0
            p = d / f"{t}.jsonl"
            if p.is_file():
                with open(p) as f:
                    for line in f:
                        if line.strip():
                            nrec += 1
                            nfail += json.loads(line).get("status") == "generation_failed"
            total += nfail
            print(f"{name:16s} {t:13s} {int(((e.get('decoding') or {}).get('n')) or 0):3d} {nrec:8d} "
                  f"{str(e.get('n_generation_errors', 'n/a')):>15s} {nfail:18d}")
    print(f"total records with a failed generation (scored 0 by the graders): {total}")
    return total


def check_jobs(a) -> int:
    """(2026-12-12, audit 2) `check`: every job of --jobs complete at --tasks (with --allow-errors: generation errors
    tolerated, everything else still required); prints the incomplete ones and the generation-error counts; exit 1
    when any job is incomplete."""
    bad, names = 0, []
    for line in Path(a.jobs).read_text().splitlines():
        if line.strip():
            names.append(line.split("\t")[0])
    for n in names:
        why = incomplete_reasons(Path(a.results) / f"acc_{n}", a.tasks, a.allow_errors)
        if why:
            bad += 1
            say(f"{n}: incomplete: {'; '.join(why)}")
    count_errors(Path(a.results), names, a.tasks)
    return 1 if bad else 0


# --------------------------------------------------------------------------------------------------------- policy
def first_wave_widths(n_jobs: int, n_gpus: int, per_model: int, widen: bool = True) -> list[int]:
    """Widths of the jobs started together on ALL GPUs before the regular waves (see the header): [] when widening
    is off, there is no job, or the jobs fill whole waves; else r = n_jobs mod slots (all jobs when fewer than the
    slots) widths, multiples of per_model, summing to slots x per_model, as even as possible (wider ones first)."""
    slots = n_gpus // per_model
    if not widen or n_jobs <= 0 or slots <= 1:
        return []
    r = n_jobs if n_jobs < slots else n_jobs % slots
    if r == 0:
        return []
    base, extra = divmod(slots, r)
    return [(base + (1 if i < extra else 0)) * per_model for i in range(r)]


def simulate(durations, n_gpus: int, per_model: int, widen: bool = True, startup: float = 0.0) -> float:
    """Makespan of the queue policy of run(): durations(width) -> list of job durations in queue order is given as a
    list of callables (one per job: width -> seconds). Same dispatch as run(): a widened first wave, then greedy
    per_model widths in order as GPUs free up."""
    jobs = list(durations)
    widths = first_wave_widths(len(jobs), n_gpus, per_model, widen)
    free = n_gpus
    t = 0.0
    running = []      # (end, width)
    i = 0
    for w in widths:
        running.append((t + startup + jobs[i](w), w))
        free -= w
        i += 1
    while i < len(jobs) or running:
        while i < len(jobs) and free >= per_model:
            running.append((t + startup + jobs[i](per_model), per_model))
            free -= per_model
            i += 1
        running.sort()
        end, w = running.pop(0)
        t = max(t, end)
        free += w
    return t


# ------------------------------------------------------------------------------------------------------------ run
def parse_gpus(spec: str) -> list[str]:
    """(2026-12-12, audit) GPU ids of --gpus: stripped, non-empty, no duplicates (a duplicate would put two servers
    on one GPU)."""
    gs = [g.strip() for g in spec.split(",") if g.strip()]
    dup = sorted({g for g in gs if gs.count(g) > 1})
    if dup:
        raise SystemExit(f"[acc_queue] --gpus {spec!r}: duplicate GPU id(s) {', '.join(dup)}")
    if not gs:
        raise SystemExit(f"[acc_queue] --gpus {spec!r}: no GPU")
    return gs


def group_members(pgid: int) -> dict | None:
    """(2026-12-12, audit 2) {pid: state} of the processes in process group pgid ("Z" = zombie); None when it cannot
    be listed. Linux: /proc/<pid>/stat; elsewhere `ps -A -o pid=,pgid=,stat=` (as eval/rsicore/servers.py)."""
    out = {}
    if os.path.isdir("/proc/self"):
        try:
            names = os.listdir("/proc")
        except OSError:
            return None
        for n in names:
            if not n.isdigit():
                continue
            try:
                with open(f"/proc/{n}/stat", "rb") as f:
                    st = f.read().decode("utf-8", "replace")
            except OSError:
                continue                                  # exited meanwhile
            fields = st[st.rfind(")") + 2:].split()       # comm may contain spaces / parentheses
            if len(fields) >= 3 and fields[2] == str(pgid):
                out[int(n)] = fields[0]
        return out
    try:
        res = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    for ln in res.stdout.splitlines():
        x = ln.split()
        if len(x) >= 3 and x[0].isdigit() and x[1] == str(pgid):
            out[int(x[0])] = x[2]
    return out


def group_alive(pgid: int, proc=None) -> bool:
    """True while a NON-zombie process of group pgid exists (2026-12-12, audit 2: killpg(pgid, 0) also succeeds for a
    group holding only zombies, e.g. orphans in a container whose PID 1 does not reap them; those hold no GPU memory
    and no port). proc (the job's leader, our child) is reaped first. Unknown (process table unreadable) = alive."""
    if proc is not None:
        proc.poll()
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:                     # macOS: EPERM while the group holds a zombie; ask the process table
        pass
    m = group_members(pgid)
    if m is None:
        return True
    return any(not st.startswith("Z") for st in m.values())


def signal_group(pgid: int, sig, proc=None) -> None:
    """killpg(pgid, sig); on EPERM (macOS, zombie leader) each live member instead."""
    if proc is not None:
        proc.poll()
    try:
        os.killpg(pgid, sig)
        return
    except ProcessLookupError:
        return
    except PermissionError:
        pass
    for pid, st in (group_members(pgid) or {}).items():
        if not st.startswith("Z"):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass


def wait_groups(groups, timeout: float) -> bool:
    """Wait up to timeout s until every (pgid, proc) group is empty (zombies ignored); True when they all are."""
    t_end = time.time() + timeout
    while True:
        if not any(group_alive(g, p) for g, p in groups):
            return True
        if time.time() >= t_end:
            return False
        time.sleep(0.2)


def reap_group(pgid: int, grace: float, proc=None) -> bool:
    """(2026-12-12, audit) end every process of a job's process group (its own session): SIGTERM when any is left,
    up to `grace` s, then SIGKILL, whatever the state of the group leader (vLLM's EngineCore / data-parallel workers
    outlive the `vllm serve` leader and hold the GPU memory). True when the group is empty at the end."""
    if not group_alive(pgid, proc):
        return True
    signal_group(pgid, signal.SIGTERM, proc)
    if wait_groups([(pgid, proc)], grace):
        return True
    signal_group(pgid, signal.SIGKILL, proc)
    return wait_groups([(pgid, proc)], 30)


def busy_gpus(gpus: list[str], smi: str = "nvidia-smi") -> list[str] | None:
    """(2026-12-12, audit) the GPUs of `gpus` (nvidia-smi indices, as CUDA_VISIBLE_DEVICES uses them on these nodes,
    or GPU UUIDs) on which nvidia-smi lists a compute process; None when nvidia-smi fails."""
    try:
        idx = subprocess.run([smi, "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=60, check=True).stdout
        apps = subprocess.run([smi, "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    uuid = {}
    for ln in idx.splitlines():
        if "," in ln:
            i, u = [x.strip() for x in ln.split(",", 1)]
            uuid[u] = i
    used = set()
    for ln in apps.splitlines():
        if "," in ln:
            u = ln.split(",", 1)[0].strip()
            used.add(u)                                  # (audit 2) GPUS given as UUIDs (GPU-...) ...
            if u in uuid:
                used.add(uuid[u])                        # ... or as indices
    return [g for g in gpus if g in used]


def port_free(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as so:
        so.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            so.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


class Queue:
    def __init__(self, a):
        self.a = a
        self.gpus = parse_gpus(a.gpus)
        self.k = a.per_model
        if self.k < 1 or self.k > len(self.gpus):
            raise SystemExit(f"[acc_queue] --per-model {self.k}: between 1 and {len(self.gpus)} (the GPUs: {a.gpus})")
        self.slots = len(self.gpus) // self.k
        if len(self.gpus) % self.k:
            say(f"note: {len(self.gpus) % self.k} GPU(s) of {a.gpus} unused ({self.k} per model)")
        self.results = Path(a.results).resolve()
        self.running = {}        # name -> dict(proc, gpus, port_i, t0, job)
        self.free = list(self.gpus[: self.slots * self.k])
        self.free_ports = list(range(len(self.gpus)))
        self.failed, self.done, self.quarantined = [], [], []
        self.stop = False
        self.halt = ""           # (audit 2) set when a job's GPUs / ports could not be confirmed free: no new starts
        self.gpu_check = os.environ.get("NO_GPU_CHECK", "0") != "1"
        self.smi = os.environ.get("ACC_NVIDIA_SMI", "nvidia-smi")
        if self.gpu_check and busy_gpus(self.gpus, self.smi) is None:
            raise SystemExit("[acc_queue] nvidia-smi failed: GPU release cannot be checked (NO_GPU_CHECK=1 only for "
                             "CPU tests)")

    def jobs(self) -> list[tuple[str, str, str]]:
        out, seen = [], set()
        for line in Path(self.a.jobs).read_text().splitlines():
            if not line.strip():
                continue
            name, model, h = line.split("\t")[:3]
            if name in seen:
                continue
            seen.add(name)
            out.append((name, model, h))
        return out

    def prov_record(self, name, model, h, status, layout, t0, t1=None, rc=None, why=None) -> dict:
        r = {"name": name, "config_hash": h, "tasks": self.a.tasks, "model": model, "version": self.a.version,
             "status": status, "started_utc": utc(t0), "layout": layout}
        if t1 is not None:
            r.update(finished_utc=utc(t1), wall_seconds=round(t1 - t0, 1), exit_code=rc)
        if why:
            r["incomplete"] = why
        return r

    def launch(self, job, width: int, widened: bool):
        name, model, h = job
        if len(self.free) < width or not self.free_ports:      # (audit 2) can_launch() is checked before
            raise RuntimeError(f"launch of {name}: {len(self.free)} free GPU(s), {len(self.free_ports)} port slot(s)")
        gp = self.free[:width]
        del self.free[:width]
        pi = self.free_ports.pop(0)
        port, rpc = self.a.port_base + pi, self.a.rpc_base + pi
        d = self.results / f"acc_{name}"
        d.mkdir(parents=True, exist_ok=True)
        lay = {"queue": {"gpus_per_model": self.k, "gpus": ",".join(gp), "n_gpus": width, "port": port,
                         "dp_rpc_port": rpc, "widened_first_wave": widened, "pool": ",".join(self.gpus)}}
        t0 = time.time()
        write_json_atomic(d / "provenance.json", self.prov_record(name, model, h, "running", lay, t0))
        env = dict(os.environ, TASKS=self.a.tasks, ACC_RESULTS=str(self.results), ACC_CONFIG_HASH=h,
                   ACC_DP_RPC_PORT=str(rpc), ACC_GPUS_PER_MODEL=str(self.k))
        log = open(d / "queue_eval.log", "ab")
        log.write(f"\n==== {utc(t0)} {self.a.eval_cmd} {model} {name} {','.join(gp)} {port}\n".encode())
        log.flush()
        try:
            p = subprocess.Popen([self.a.eval_cmd, model, name, ",".join(gp), str(port)], stdout=log,
                                 stderr=subprocess.STDOUT, env=env, start_new_session=True)
        except OSError as e:          # not executable / not found: this job fails, the others go on
            say(f"cannot start {self.a.eval_cmd} for {name}: {e}")
            p = subprocess.Popen([sys.executable, "-c", "raise SystemExit(127)"], start_new_session=True)
        finally:
            log.close()
        self.running[name] = {"proc": p, "gpus": gp, "port_i": pi, "t0": t0, "job": job, "lay": lay}
        say(f"start {name} on GPUs {','.join(gp)} port {port}{' (widened first wave)' if widened else ''}; "
            f"log {d / 'queue_eval.log'}")

    def release(self, name: str, r: dict) -> bool:
        """(2026-12-12, audit) give a finished job's GPUs and ports back only when they are really free: its process
        group empty (TERM, then KILL; zombies ignored), nvidia-smi without compute processes on its GPUs and its ports
        bindable, waited for up to --release-timeout s. (audit 2, plainest behaviour for an unattended day on a shared
        node) When that cannot be confirmed, nothing of this job is given back and the queue HALTS: no new job starts,
        the running ones finish, the exit code is 1 with the reason; a rerun skips the complete models. Breaks off
        (False) when a signal stops the queue (its GPUs are never reused then)."""
        pgid, proc = r["proc"].pid, r["proc"]
        empty = reap_group(pgid, self.a.kill_grace, proc)
        t_end = time.time() + self.a.release_timeout
        busy, ports_ok = [], False
        while not self.stop:
            if self.gpu_check:
                b = busy_gpus(r["gpus"], self.smi)
                busy = list(r["gpus"]) if b is None else b      # nvidia-smi failing: treated as busy
            ports_ok = port_free(self.a.port_base + r["port_i"]) and port_free(self.a.rpc_base + r["port_i"])
            if empty and not busy and ports_ok:
                self.free += r["gpus"]
                self.free.sort(key=lambda g: self.gpus.index(g))
                self.free_ports.append(r["port_i"])
                self.free_ports.sort()
                return True
            if time.time() >= t_end:
                break
            time.sleep(min(2.0, self.a.poll if self.a.poll > 0 else 0.05))
            empty = empty or not group_alive(pgid, proc)
        if self.stop:
            return False
        why = []
        if not empty:
            why.append(f"process group {pgid} did not end")
        if busy:
            why.append(f"nvidia-smi still lists compute processes on GPU(s) {','.join(busy)}")
        if not ports_ok:
            why.append(f"port {self.a.port_base + r['port_i']} / {self.a.rpc_base + r['port_i']} still bound")
        msg = f"after {name} (GPUs {','.join(r['gpus'])}): {'; '.join(why)} after {self.a.release_timeout:.0f} s"
        self.quarantined.append(msg)
        if not self.halt:
            self.halt = msg
        say(f"RELEASE NOT CONFIRMED {msg}: no new job starts; the running ones finish")
        return False

    def finish(self, name, rc, release: bool = True):
        r = self.running.pop(name)
        name, model, h = r["job"]
        d = self.results / f"acc_{name}"
        why = incomplete_reasons(d, self.a.tasks)
        ok = rc == 0 and not why
        lay = dict(r["lay"])
        ev = read_json(d / "layout.json")
        if ev is not None:
            lay["eval"] = ev
        t1 = time.time()
        write_json_atomic(d / "provenance.json", self.prov_record(name, model, h, "done" if ok else "failed", lay,
                                                                  r["t0"], t1, rc, None if ok else why))
        (self.done if ok else self.failed).append(name)
        say(f"{'done' if ok else 'FAILED'} {name} after {t1 - r['t0']:.0f} s (exit {rc}"
            f"{'' if ok or not why else '; ' + '; '.join(why[:3])}); {len(self.running)} running")
        if release:
            self.release(name, r)

    def kill_all(self, why: str):
        """Stop every running job: TERM to every group, up to --kill-grace s for all of them together, KILL, up to
        30 s more for all together; (audit 2) no wait for nvidia-smi / ports (the queue exits and reuses nothing).
        Jobs are marked failed; a group still alive at the end is reported (exit 1)."""
        rs = list(self.running.items())
        for _, r in rs:
            signal_group(r["proc"].pid, signal.SIGTERM, r["proc"])
        groups = [(r["proc"].pid, r["proc"]) for _, r in rs]
        if not wait_groups(groups, self.a.kill_grace):
            for _, r in rs:                               # the whole group, whether the leader exited or not
                signal_group(r["proc"].pid, signal.SIGKILL, r["proc"])
            wait_groups(groups, 30)
        for name, r in rs:
            try:
                rc = r["proc"].wait(timeout=5)
            except subprocess.TimeoutExpired:
                rc = None
            if group_alive(r["proc"].pid, r["proc"]):
                self.quarantined.append(f"process group {r['proc'].pid} of {name} still alive after SIGKILL "
                                        f"(GPUs {','.join(r['gpus'])}): check nvidia-smi")
                say(f"WARNING {self.quarantined[-1]}")
            say(f"{name}: stopped ({why})")
            self.finish(name, rc, release=False)

    def can_launch(self, width: int) -> bool:
        return (not self.stop and not self.halt and len(self.free) >= width and bool(self.free_ports))

    def run(self) -> int:
        todo = []
        for job in self.jobs():
            st = prov_status(self.results / f"acc_{job[0]}", job[2], self.a.tasks)
            if st == 2:
                raise SystemExit(f"[acc_queue] {self.results / ('acc_' + job[0])} holds another config's results: "
                                 "not overwritten; nothing started")
            if st == 0:
                say(f"skip {job[0]}: complete for this config hash and TASKS")
                continue
            todo.append(job)
        if not todo:
            say("nothing to evaluate")
            return 0

        def handler(sig, _frame):
            self.stop = True
            self.why = signal.Signals(sig).name
        sigs = [signal.SIGTERM, signal.SIGINT]
        if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:      # nohup: SIGHUP stays ignored
            sigs.append(signal.SIGHUP)
        old = {s: signal.signal(s, handler) for s in sigs}
        widths = first_wave_widths(len(todo), len(self.gpus), self.k, self.a.widen)
        say(f"{len(todo)} model(s) on {len(self.gpus)} GPU(s), {self.k} per model ({self.slots} at a time)"
            + (f"; first wave widened: {widths}" if widths else ""))
        i = 0
        try:
            for w in widths:
                if not self.can_launch(w):
                    break
                self.launch(todo[i], w, True)
                i += 1
                self.sleep(self.a.stagger if i < len(todo) else 0)
            while (i < len(todo) or self.running) and not self.stop:
                while i < len(todo) and self.can_launch(self.k):
                    self.launch(todo[i], self.k, False)
                    i += 1
                    self.sleep(self.a.stagger if i < len(todo) and self.can_launch(self.k) else 0)
                for name in [n for n, r in self.running.items() if r["proc"].poll() is not None]:
                    self.finish(name, self.running[name]["proc"].returncode)
                    if self.stop:
                        break
                if i < len(todo) and not self.running and not self.stop and not self.can_launch(self.k):
                    break                                 # halted (or no GPUs / port slot left): nothing can start
                if self.running and not self.stop:
                    self.sleep(self.a.poll)
            if self.stop:
                self.kill_all(f"signal {getattr(self, 'why', '?')}")
                say(f"stopped by signal; not started: {', '.join(j[0] for j in todo[i:]) or '-'}")
                return 130
        except BaseException as e:                        # (audit 2) never leave servers behind on a bug
            if self.running:
                say(f"queue error {type(e).__name__}: {e}; stopping the {len(self.running)} running job(s)")
                self.kill_all(f"queue error {type(e).__name__}")
            raise
        finally:
            for s, h in old.items():
                signal.signal(s, h)
        if i < len(todo):
            left = [j[0] for j in todo[i:]]
            self.failed += left
            say(f"HALTED: {self.halt or f'{len(self.free)} free GPU(s) / {len(self.free_ports)} port slot(s) left'}"
                f". Not started: {', '.join(left)}. Check nvidia-smi / the ports, then rerun the same command (the "
                "complete models are skipped).")
        say(f"finished: {len(self.done)} done, {len(self.failed)} failed"
            + (f" ({', '.join(self.failed)}: see their queue_eval.log / vllm.log)" if self.failed else "")
            + (f"; release not confirmed: {'; '.join(self.quarantined)}" if self.quarantined else ""))
        return 1 if self.failed or self.quarantined else 0

    def sleep(self, s: float):
        t_end = time.time() + s
        while time.time() < t_end and not self.stop:
            time.sleep(min(0.2, max(0.0, t_end - time.time())))


# ------------------------------------------------------------------------------------------------------ selection
def guard(p) -> Path:
    """The KL rows read here are heldout_math scores.json files of final_compare.py (run_final.sh's report-set
    scoring, after the freeze); nothing under report_kl/ or report_sets/ is read."""
    if any(b in str(p) for b in BLIND_PARTS):
        raise SystemExit(f"[acc_queue] refusing to read {p} (report_kl / report_sets path)")
    return Path(p)


def heldout_kl(X: Path, prefix: str) -> dict:
    """cid -> mean over the report-set repeats of the heldout_math KL (rows with kl None skipped), as the old BEST
    rule of run_accuracy.sh computed it."""
    rows = {}
    for f in sorted(glob.glob(str(X / f"{prefix}_heldout_math_r*" / "scores.json"))):
        for r in (read_json(guard(f)) or {}).get("rows", []):
            if r.get("kl") is not None:
                rows.setdefault(r["cid"], []).append(float(r["kl"]))
    return {k: sum(v) / len(v) for k, v in rows.items()}


def valid_mode(mode: str) -> bool:
    """all, none, best, best-per-kind or top:K with K >= 1 written without leading zeros (freeze_manifest.py's rule)."""
    return mode in ("all", "none", "best", "best-per-kind") or bool(re.fullmatch(r"top:[1-9][0-9]*", mode or ""))


def select(X: Path, prefix: str, mode: str, no_b5a: bool = False) -> list[dict]:
    """Every baseline seed with its kind, KL, status and config file (see the header), in queue order (KL ascending,
    no KL last, ties by name), the not_run kinds last."""
    if not valid_mode(mode):
        raise SystemExit(f"[acc_queue] ACC_BASELINES={mode!r}: all, none, best, best-per-kind or top:K (K >= 1)")
    X = Path(X)
    kl = heldout_kl(X, prefix)
    seeds, notrun = [], []
    for kind in KINDS:
        if kind == "b5a" and no_b5a:
            notrun.append({"name": kind, "kind": kind, "kl": None, "status": "not_run", "config": "",
                           "note": "B5(a) not run (NO_B5A=1)"})
            continue
        dirs = sorted(d for d in glob.glob(str(X / f"{kind}_s*")) if os.path.isdir(d))
        if not dirs:
            notrun.append({"name": kind, "kind": kind, "kl": None, "status": "not_run", "config": "",
                           "note": f"no {kind}_s* directory"})
            continue
        for d in dirs:
            name = os.path.basename(d)
            cf = X / "configs" / prefix / f"{name}.json"
            note = "" if cf.is_file() else f"no {cf.relative_to(X)} (not picked by run_final.sh)"
            if kind == "arch" and cf.is_file() and not (Path(d) / "best_gen05.json").is_file():
                note = "stopped before generation 5 (picked from best.json; not in the kind mean)"   # audit
            seeds.append({"name": name, "kind": kind, "kl": kl.get(name), "config": str(cf) if cf.is_file() else "",
                          "status": "candidate" if cf.is_file() else "no_pick", "note": note})
    seeds.sort(key=lambda r: (r["kl"] is None, r["kl"] if r["kl"] is not None else 0.0, r["name"]))
    cand = [r for r in seeds if r["status"] == "candidate"]
    if mode == "all":
        chosen = {r["name"] for r in cand}
    elif mode == "none":
        chosen = set()
    elif mode == "best":            # the old rule: lowest mean heldout_math KL among the b5a_ / b6_ rows
        best = old_best_of(kl, no_b5a)
        if best and not any(r["name"] == best for r in cand):
            raise SystemExit(f"[acc_queue] ACC_BASELINES=best: the lowest-KL seed {best} has no picked config "
                             f"(configs/{prefix}/{best}.json) or no directory; refusing to evaluate another one")
        chosen = {best} if best else set()
    elif mode == "best-per-kind":
        chosen = set()
        for kind in KINDS:
            ks = [r for r in cand if r["kind"] == kind and r["kl"] is not None]
            if ks:
                chosen.add(ks[0]["name"])
    else:
        chosen = {r["name"] for r in [r for r in cand if r["kl"] is not None][: int(mode.split(":")[1])]}
    for r in cand:
        r["status"] = "evaluate" if r["name"] in chosen else "excluded"
    return seeds + notrun


def old_best_of(kl: dict, no_b5a: bool = False) -> str:
    """The old BEST rule on KL rows: lowest mean heldout_math KL among the b5a_ / b6_ rows ('' if none); (2026-12-12,
    audit) under NO_B5A the b6_ rows only (a stale b5a_ row is not B5(a) of this design). Ties by name."""
    pre = ("b6_",) if no_b5a else ("b5a_", "b6_")
    old = {k: v for k, v in kl.items() if k.startswith(pre)}
    return min(sorted(old), key=lambda k: old[k]) if old else ""


def old_best(X: Path, prefix: str, no_b5a: bool = False) -> str:
    """The old registered BEST row (see old_best_of)."""
    return old_best_of(heldout_kl(Path(X), prefix), no_b5a)


# ------------------------------------------------------------------------------------------------------- estimate
CHARS_PER_TOKEN = 3.6                  # assumption when usage is not recorded (English + LaTeX reasoning, Qwen BPE)
DEFAULT_TOKENS = {"aime24": 14000, "aime25": 14000, "math500": 4500, "gpqa_diamond": 8000, "ifeval": 1500}
LOG_TS = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d)")


def startup_seconds(log: Path) -> float | None:
    """vLLM start-up from vllm.log: first timestamp to 'Application startup complete' (None if not found)."""
    try:
        lines = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        return None
    first = end = None
    for ln in lines:
        m = LOG_TS.search(ln)
        if not m:
            continue
        t = time.mktime(time.strptime("2026-" + m.group(1), "%Y-%m-%d %H:%M:%S"))
        if first is None:
            first = t
        if "startup complete" in ln.lower():
            end = t
            break
    return end - first if first is not None and end is not None and end >= first else None


def measure(d: Path, tasks: list[tuple[str, int]]) -> dict:
    """Per task of a reference result directory: samples per item, sequences, generation seconds, output tokens
    (usage, else characters / CHARS_PER_TOKEN), fresh / cached requests; whether the tasks ran in parallel (then
    generation_seconds overlap: usage.parallel_wall_seconds is the model's generation wall time); the GPUs it ran
    on (layout.json, None when unrecorded) and the server start-up."""
    s = read_json(Path(d) / "summary.json") or {}
    lay = read_json(Path(d) / "layout.json") or {}
    out = {"tasks": {}, "startup_s": startup_seconds(Path(d) / "vllm.log"), "parallel_wall_s": None,
           "n_gpus": lay.get("n_gpus")}
    for t, _n in tasks:
        e = s.get(t)
        if not isinstance(e, dict):
            continue
        n = int(((e.get("decoding") or {}).get("n")) or 1)
        units = int(e.get("n_units") or 0)
        u = e.get("usage") or {}
        if u.get("tasks_parallel"):
            out["parallel_wall_s"] = max(out["parallel_wall_s"] or 0.0, float(u.get("parallel_wall_seconds") or 0))
        toks, src = u.get("completion_tokens"), "usage"
        if not toks:
            toks, src = None, None
            p = Path(d) / f"{t}.jsonl"
            if p.is_file():
                ch = 0
                with open(p) as f:
                    for line in f:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        for k in ("raw_output", "reasoning"):
                            v = r.get(k)
                            for x in (v if isinstance(v, list) else [v]):
                                ch += len(x) if isinstance(x, str) else 0
                toks, src = ch / CHARS_PER_TOKEN, f"chars/{CHARS_PER_TOKEN}"
        if "requests_cached" in u:                      # per task (2026-12-12); else the client's (per task too
            cached, fresh = u.get("requests_cached"), u.get("requests_fresh")    # in the sequential path)
        else:
            cs = e.get("client_stats") or {}
            cached, fresh = cs.get("cache_hits"), cs.get("requests")
        out["tasks"][t] = {"n": n, "units": units, "sequences": n * units, "gen_s": e.get("generation_seconds"),
                           "tokens": toks, "tokens_src": src, "cached": cached, "fresh": fresh,
                           "parallel": bool(u.get("tasks_parallel"))}
    return out


def estimate(a) -> int:
    """(2026-12-12, audit) projected hours. Per model the useful GPU work W (GPU-seconds) is derived from the
    references: sequential tasks: W = sum over tasks of generation_seconds x (target n / measured n) x measured GPUs
    x e_old; tasks in parallel: the model's generation wall time split over the tasks by their output tokens (else
    sequences), scaled the same way, x measured GPUs x e_new. Then old layout = W / (GPUs x e_old) per model, one
    after another; new layout = W / (width x e_new) per model, the queue simulated. Reads no report-set file: the
    baseline seeds are counted from their directories only."""
    tasks = [(t.split(":")[0], int(t.split(":")[1]) if ":" in t else 1) for t in a.tasks.split()]
    gpus = parse_gpus(a.gpus)
    G = len(gpus)
    if not 1 <= a.per_model <= G:
        raise SystemExit(f"[acc_queue] ACC_GPUS_PER_MODEL={a.per_model}: between 1 and the {G} GPU(s) of {a.gpus}")
    e_old, e_new, tps = a.eff_old, a.eff_new, a.tokens_per_gpu_s
    print("Accuracy-step time estimate (CPU only; UNVERIFIED projection, see the assumptions below)")
    print(f"target TASKS: {a.tasks}; {G} GPU(s), {a.per_model} per model in the new layout")
    meas = {}
    for name in a.refs:
        d = Path(a.results) / f"acc_{name}"
        if d.is_dir():
            meas[name] = measure(d, tasks)
    print("\nMeasured on the noise step's reference results:")
    print(f"  {'ref':6s} {'task':13s} {'n':>3s} {'seq':>6s} {'gen h':>7s} {'Mtok':>7s} {'tok/seq':>8s} "
          f"{'fresh':>6s} {'cached':>6s}  tokens from")
    W, how = {}, {}
    for name, m in meas.items():
        gm = a.measured_gpus or m["n_gpus"] or 8
        par = m["parallel_wall_s"]
        for t, r in m["tasks"].items():
            gh = f"{r['gen_s'] / 3600:.2f}" if r["gen_s"] else "n/a"
            mt = f"{r['tokens'] / 1e6:.2f}" if r["tokens"] else "n/a"
            ts = f"{r['tokens'] / max(1, r['sequences']):.0f}" if r["tokens"] else "n/a"
            print(f"  {name:6s} {t:13s} {r['n']:3d} {r['sequences']:6d} {gh:>7s} {mt:>7s} {ts:>8s} "
                  f"{str(r['fresh']):>6s} {str(r['cached']):>6s}  {r['tokens_src'] or '-'}"
                  + ("  (tasks in parallel: overlapping)" if r["parallel"] else ""))
        print(f"  {name:6s} measured on {gm} GPU(s) ({'layout.json' if m['n_gpus'] and not a.measured_gpus else 'assumed'})"
              f"; tasks {'in parallel, wall %.2f h' % (par / 3600) if par else 'one after another'}; vLLM start-up: "
              f"{('%.0f s' % m['startup_s']) if m['startup_s'] else 'not found in vllm.log'}")
        mostly_cached = any(r["cached"] and r["fresh"] is not None and r["cached"] > r["fresh"]
                            for r in m["tasks"].values())
        if mostly_cached:
            print(f"  {name:6s} mostly cached responses: its timing is not used")
            continue
        if par:
            wt = {t: (r["tokens"] or r["sequences"]) for t, r in m["tasks"].items()}
            tot = sum(wt.values()) or 1
            for t, n in tasks:
                r = m["tasks"].get(t)
                if r and r["n"]:
                    W.setdefault(t, []).append(par * wt[t] / tot * n / r["n"] * gm * e_new)
        else:
            for t, n in tasks:
                r = m["tasks"].get(t)
                if r and r["gen_s"] and r["n"]:
                    W.setdefault(t, []).append(r["gen_s"] * n / r["n"] * gm * e_old)
    work = {}
    for t, n in tasks:
        if W.get(t):
            work[t], how[t] = sum(W[t]) / len(W[t]), "measured"
        else:
            units = {"aime24": 30, "aime25": 30, "math500": 500, "gpqa_diamond": 198, "ifeval": 271}.get(t, 100)
            work[t] = units * n * DEFAULT_TOKENS.get(t, 4000) / tps
            how[t] = f"formula: {units} items x {n} x {DEFAULT_TOKENS.get(t, 4000)} tok / {tps:.0f} tok/s per GPU"
    starts = [m["startup_s"] for m in meas.values() if m["startup_s"]]
    st = sum(starts) / len(starts) if starts else a.startup_s
    Wm = sum(work.values())
    print("\nUseful GPU work per model at the target counts (GPU-hours):")
    for t, _ in tasks:
        print(f"  {t:13s} {work[t] / 3600:7.2f}  ({how[t]})")
    print(f"  {'sum':13s} {Wm / 3600:7.2f}  + server start-up {st / 60:.1f} min ({'measured' if starts else 'assumed'})")
    X = Path(a.extra)
    seeds = []
    for kind in KINDS:
        if kind == "b5a" and a.no_b5a:
            continue
        seeds += sorted(os.path.basename(d) for d in glob.glob(str(X / f"{kind}_s*")) if os.path.isdir(d))
    kinds = {x.rsplit("_s", 1)[0] for x in seeds}

    def count(mode):           # only the counts: which seeds is decided by the report-set KL after run_final.sh
        if mode == "all":
            return len(seeds)
        if mode == "none":
            return 0
        if mode == "best":
            return int(any(x.startswith(("b6_",) if a.no_b5a else ("b5a_", "b6_")) for x in seeds))
        if mode == "best-per-kind":
            return len(kinds)
        return min(int(mode.split(":")[1]), len(seeds))
    modes = list(dict.fromkeys(a.modes))
    for m in modes:
        if not valid_mode(m):
            raise SystemExit(f"[acc_queue] mode {m!r}: all, none, best, best-per-kind or top:K")
    print(f"\nProjected wall time (hours) on {G} GPUs; registered models (Q_0, method runs, B4(c)) to evaluate: "
          f"{a.models}; baseline seed directories: {len(seeds)} of {len(kinds)} kind(s) ({', '.join(seeds) or '-'}):")
    print(f"  {'ACC_BASELINES':22s} {'models':>6s} {'old layout':>11s} {'new layout':>11s}")
    for mode in modes:
        n = a.models + count(mode)
        old = n * (Wm / (G * e_old) + st)
        new = simulate([lambda w: Wm / (w * e_new)] * n, G, a.per_model, a.widen, st) if n else 0.0
        print(f"  {mode + (' (current)' if mode == a.current else ''):22s} {n:6d} {old / 3600:11.1f} "
              f"{new / 3600:11.1f}")
    if a.complete:
        print(f"  ({a.complete} registered model(s) already complete for this config and TASKS are skipped and not "
              "counted)")
    print("\nAssumptions: generation time scales linearly with the samples per item; GPU busy fraction e_old="
          f"{e_old} (one model on all GPUs, tasks one after another) and e_new={e_new} (several models, tasks in "
          f"parallel) (ACC_EST_EFF_OLD / ACC_EST_EFF_NEW); per-GPU decode speed equal in both layouts (independent "
          f"data-parallel engines); start-up {st / 60:.1f} min per model; formula rows: {tps:.0f} tok/s per GPU "
          "(ACC_EST_TOKS); exports (score_configs.py --export-dir, before the queue) and grading not included; every "
          "model assumed as long as the references (quantized models may think longer or shorter).")
    return 0


# ----------------------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prov")
    p.add_argument("--results", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--hash", required=True)
    p.add_argument("--tasks", required=True)
    p = sub.add_parser("run")
    p.add_argument("--jobs", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--per-model", type=int, default=2)
    p.add_argument("--eval-cmd", default="edit_code/extra/eval_tasks.sh")
    p.add_argument("--version", default="registered")
    p.add_argument("--port-base", type=int, default=8100)
    p.add_argument("--rpc-base", type=int, default=29600)
    p.add_argument("--widen", type=int, default=1)
    p.add_argument("--stagger", type=float, default=20.0, help="seconds between two starts (disk / port races)")
    p.add_argument("--poll", type=float, default=10.0)
    p.add_argument("--kill-grace", type=float, default=60.0)
    p.add_argument("--release-timeout", type=float, default=600.0,
                   help="wait this long for a finished job's GPUs (nvidia-smi) and ports to be free, else quarantine")
    p = sub.add_parser("select")
    p.add_argument("--extra", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--no-b5a", action="store_true")
    p = sub.add_parser("best")
    p.add_argument("--extra", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--no-b5a", action="store_true")
    p = sub.add_parser("check")
    p.add_argument("--jobs", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--allow-errors", action="store_true")
    p = sub.add_parser("errors")
    p.add_argument("--results", required=True)
    p.add_argument("--names", nargs="+", default=["bf16", "q0"])
    p.add_argument("--tasks", default=None)
    p = sub.add_parser("estimate")
    p.add_argument("--results", required=True)
    p.add_argument("--refs", nargs="*", default=["bf16", "q0"])
    p.add_argument("--tasks", required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--per-model", type=int, default=2)
    p.add_argument("--widen", type=int, default=1)
    p.add_argument("--models", type=int, required=True, help="registered models to evaluate (Q_0, method, B4(c))")
    p.add_argument("--complete", type=int, default=0)
    p.add_argument("--extra", required=True, help="$X: the baseline seed directories are counted there")
    p.add_argument("--prefix", default="final")
    p.add_argument("--no-b5a", action="store_true")
    p.add_argument("--modes", nargs="*", default=["all", "best-per-kind", "top:3", "none"])
    p.add_argument("--current", default="all", help="the ACC_BASELINES in effect (marked)")
    p.add_argument("--measured-gpus", type=int, default=0)
    p.add_argument("--eff-old", type=float, default=0.7)
    p.add_argument("--eff-new", type=float, default=0.9)
    p.add_argument("--tokens-per-gpu-s", type=float, default=1000.0)
    p.add_argument("--startup-s", type=float, default=300.0)
    a = ap.parse_args(argv)
    if a.cmd == "prov":
        return prov_status(Path(a.results) / f"acc_{a.name}", a.hash, a.tasks)
    if a.cmd == "run":
        return Queue(a).run()
    if a.cmd == "select":
        for r in select(Path(a.extra), a.prefix, a.mode, a.no_b5a):
            kl = "-" if r["kl"] is None else f"{r['kl']:.8g}"      # '-' = empty (bash read collapses empty fields)
            print("\t".join([r["name"], r["kind"], kl, r["status"], r["config"] or "-", r["note"] or "-"]))
        return 0
    if a.cmd == "best":
        print(old_best(Path(a.extra), a.prefix, a.no_b5a))
        return 0
    if a.cmd == "check":
        return check_jobs(a)
    if a.cmd == "errors":
        return 1 if count_errors(Path(a.results), a.names, a.tasks) else 0
    return estimate(a)


if __name__ == "__main__":
    sys.exit(main())
