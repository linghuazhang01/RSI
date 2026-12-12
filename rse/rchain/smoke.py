"""The H800 smoke (review round 2, item 10): `cli.py smoke` / scripts/rse/rchain_smoke.sh, BEFORE the chain's prepare.

Its OWN chain dir (<chain>_smoke: own chain lock, generation 1 only), screen items only (no fold / final / bench item
is touched). Steps (resumable: each writes smoke/<step>.json and is skipped when present):
  lock      the smoke chain's generation-1 lock (rse.rchain.driver.step_lock) and guard calibration (step_guard);
  frozen    a smoke frozen.json with only the probe subset (PROBE_N screen items; the probe service's role is the
            screen), and a smoke experience text: no history, an instruction to call api.acts and api.svd once in the
            first run_python call, probe once, then submit;
  sessions  ONE short session launch at the planned memory (rse.rchain.sessions.run_phase: the real launcher, the
            session memory plan, tools on the replicas, the probe service on the probe GPUs), K_SESSIONS threads,
            proposal wall SMOKE_WALL_S; afterwards the tool logs are read: acts and svd called under load?;
  probe     one editor-style probe (thread 0) of the first built candidate through the still-running probe service,
            then the service stops;
  multi     a joint scoring stage with SMOKE_N_ADAPTERS LoRAs (deployed-matched randoms of the first built candidate,
            distinct seeds) + the zero adapter per replica on SMOKE_N_ITEMS screen items x 2 samples, max_loras as the
            fork gate plans them, run as a concurrency SWEEP (24 .. 40 requests per replica, the same requests, one
            server set): per point cold start / guard / generation / drain seconds (the stage ledger), tokens/s from
            the tokens generated in this run only, and a replay check against the first point (same (model, item,
            block, child) keys, outcome agreement); the recommended fork-gate concurrency = the fastest comparable
            point without errors (read by the fork only with RSE_RCHAIN_FORK_CONCURRENCY=measured);
  report    smoke.json: peak memory per GPU (nvidia-smi poll during every step), per vLLM log the max KV-cache usage and
            preemption lines, probe queue / run / timeout figures (probe ledger), the session barrier, every check;
            `measured` is what rse.rchain.estimate reads (copied to the main chain dir with --for-chain).
Mock (CPU tests): synthetic sessions, mock probe service, mock adapters, synthetic memory figures (marked mock).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from rse.b32 import common as CM
from rse.rchain import config as K

SMOKE_WALL_S = 1500
SMOKE_INSTRUCTION = (
    "## Smoke test of the infrastructure (not a real generation)\n"
    "This session only tests the tools under load. In your FIRST run_python call: pick one MLP output module of a "
    "middle layer (api.output_matrices), call api.acts(module=m, k=4) and api.svd(module=m, k=8), build a small "
    "edit of that module (e.g. api.scale_singular with factors 0.98), save it, probe it once (api.probe) and submit "
    "it as your final program. Keep the session short.")
KV_RE = re.compile(r"GPU KV cache usage:\s*([\d.]+)%")
STEPS = ("lock", "frozen", "sessions", "probe", "multi", "report")


class MemPoll:
    """Peak memory.used per GPU (MiB) by polling nvidia-smi every `every_s` (real runs)."""

    def __init__(self, every_s: float = 5.0, mock: bool = False):
        self.peak: dict = {}
        self.every = every_s
        self.mock = mock
        self._stop = threading.Event()
        self._t = None

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                     timeout=20).stdout
                for line in out.strip().splitlines():
                    i, used, tot = [x.strip() for x in line.split(",")]
                    p = self.peak.setdefault(i, {"peak_mib": 0, "total_mib": int(float(tot))})
                    p["peak_mib"] = max(p["peak_mib"], int(float(used)))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self._stop.wait(self.every)

    def __enter__(self):
        if not self.mock:
            self._t = threading.Thread(target=self._poll, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=30)


def _gp(cp):
    return cp.gen(1)


def _done(cp, step):
    p = Path(cp.root) / "smoke" / f"{step}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _save(cp, step, obj):
    p = Path(cp.root) / "smoke" / f"{step}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=str))
    return obj


def step_lock(cp, gpus, mock):
    from rse.rchain import driver as DR
    gp = _gp(cp)
    out = {}
    if not gp.lock.exists():
        out["lock"] = DR.step_lock(cp, gp, mock, gpus)[1]
    out["guard"] = DR.step_guard(cp, gp, mock, gpus)[1]
    return out


def step_frozen(cp, mock):
    import random as _r
    from rse.history import _write_dir
    from rse.rchain import probe as PR
    gp = _gp(cp)
    screen = sorted(json.loads(Path(cp.screen_ids).read_text()))
    ids = sorted(_r.Random(7041).sample(screen, min(K.PROBE_N, len(screen))))
    CM.dump(gp.frozen, CM.sealed({"generation": 1, "smoke": True, "probe": {"ids": ids, "n": len(ids),
                                                                            "sha256": PR._sha_ids(ids)}}))
    exp = Path(gp.experience)
    from rse.rchain import lock as LK
    arm = K.EXPERIENCE_ARMS[LK.effective_switches(cp, gp)["experience"]]
    (exp / arm).mkdir(parents=True, exist_ok=True)
    _write_dir(exp / arm, [], {}, {})
    (exp / f"{arm}.txt").write_text(SMOKE_INSTRUCTION)
    body = {"arm": arm, "text_file": str(exp / f"{arm}.txt"), "history_dir": str(exp / arm), "smoke": True}
    body["inputs_sha256"] = CM.sha(body)
    CM.dump(exp / "inputs.json", CM.sealed(body))
    return {"probe_ids": len(ids), "arm": arm}


def tool_calls(gp) -> dict:
    """Counts of api.acts / api.svd calls in the launch's tool logs and programs (any file under sessions/)."""
    n = {"acts": 0, "svd": 0, "probe": 0}
    for p in Path(gp.sessions).rglob("*"):
        if p.is_file() and p.suffix in (".jsonl", ".json", ".py") and p.stat().st_size < 50_000_000:
            t = p.read_text(errors="ignore")
            for k in n:
                n[k] += len(re.findall(rf"api\.{k}\(|\"tool\":\s*\"{k}\"", t))
    return n


def step_sessions(cp, gpus, mock):
    from rse.rchain import sessions as SE
    gp = _gp(cp)
    gp.smoke_sets = [f"editor.proposal_wall_s={SMOKE_WALL_S}", "editor.explore.timeout_s=900"]
    ses, prb = K.gpu_split(gpus)
    r = SE.run_phase(cp, gp, session_gpus=ses, probe_gpus=prb, mock=mock)
    calls = tool_calls(gp)
    rows = json.loads(Path(gp.candidates).read_text())["rows"]
    built = [x["name"] for x in rows if x.get("kind") == "editor" and x.get("status") == "ok"]
    return {"wall_s": r.get("wall_s"), "n_rows": r.get("n_rows"), "built": built, "tool_calls": calls,
            "acts_and_svd_under_load": bool(calls["acts"] and calls["svd"]) if not mock else "mock (not checked)",
            "session_gpus": ses, "probe_gpus": prb}


def _first_built(gp) -> dict:
    rows = json.loads(Path(gp.candidates).read_text())["rows"]
    ok = [x for x in rows if x.get("kind") == "editor" and x.get("status") == "ok" and x.get("path")]
    if not ok:
        raise SystemExit("rse.rchain smoke: no session built a candidate: the probe and multi-LoRA steps need one "
                         "(see the sessions log; rerun resumes)")
    return ok[0]


def step_probe(cp, gpus, mock):
    from rse.rchain import probe as PR
    from rse.rchain import sessions as SE
    gp = _gp(cp)
    src = _first_built(gp)
    try:
        SE.ensure_service(cp, gp, K.gpu_split(gpus)[1], mock)
        t0 = time.time()
        r = PR.request(gp.probe, thread=0, lora_obj_or_file=src["path"], kind="editor", name="smoke_probe",
                       mock=mock, digest=src.get("art_digest"))
        wall = time.time() - t0
    finally:
        SE.stop_service(gp)
    return {"source": src["name"], "ok": bool(r.get("ok")), "wall_s": round(wall, 1),
            "result": {k: r.get(k) for k in ("dC", "dLen", "se_dC", "n_items", "error", "cached")}}


def build_adapters(gp, src: dict, n: int, mock: bool) -> list:
    """n deployed-matched random LoRAs of src (distinct seeds) -> scoring rows SM_00 ..."""
    from rse import collect as CO
    from rse.i2 import build as B
    out = Path(gp.gen_root) / "smoke_adapters"
    rows = []
    store = None if mock else B._store(src.get("model_path") or B._model_path())
    for k in range(n):
        name = f"SM_{k:02d}"
        d = out / name
        rp = d / "row.json"
        if rp.exists():
            rows.append(json.loads(rp.read_text()))
            continue
        d.mkdir(parents=True, exist_ok=True)
        seed = B._seed("rchain:smoke", k, src.get("art_digest"))
        if mock:
            from lora_code.mock import MockLoRA
            lo, rep = CO.random_deployed(MockLoRA.from_json(json.loads(Path(src["path"]).read_text())), seed,
                                         mock=True)
            p = d / "adapter.json"
            p.write_text(json.dumps(lo.to_json()))
        else:
            from lora_code.primitives.lora import LoRA
            lo, rep = CO.random_deployed(LoRA.load_raw(Path(src["path"])), seed, mock=False)
            p = d / "adapter.safetensors"
            lo.save_raw(p)
        row = B.row_of(name, "random", p, "ok", mock, store, paired_with=src["name"], seed=seed)
        rp.write_text(json.dumps(row, default=str))
        rows.append(row)
    return rows


SWEEP = (24, 28, 32, 36, 40)            # requests per replica on the 24-adapter joint-gate configuration


def _raw_samples(stage: Path) -> dict:
    """{(job, item, j): sample} of every job dir of a stage (raw records.jsonl; partial stages included)."""
    from rse.readouts import load_records
    out = {}
    gen = Path(stage) / "gen"
    if gen.exists():
        for d in sorted(gen.iterdir()):
            if d.is_dir():
                for i, ss in load_records(d).items():
                    for x in ss:
                        out[(d.name.rsplit("__s", 1)[0], i, int(x["j"]))] = x
    return out


def _last_close(stage: Path) -> dict:
    from rse import score as SC
    p = Path(stage) / SC.LEDGER
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    return next((r for r in reversed(rows) if r.get("type") == "close"), {})


def replay_check(a: dict, b: dict) -> dict:
    """Outcomes per (model, item, block, child) of two runs of the same requests: identical keys, agreement of the
    graded outcome (C / W / T) and the mean |dn_tok|. vLLM batching is not bit-deterministic: 'comparable' =
    same keys and outcome agreement >= 0.9 (descriptive)."""
    keys = sorted(set(a) & set(b))
    if not keys or set(a) != set(b):
        return {"same_keys": set(a) == set(b), "n": len(keys), "comparable": False}

    def oc(s):
        return "T" if s.get("finish") == "length" else ("C" if s.get("correct") == 1 else "W")
    agree = sum(oc(a[k]) == oc(b[k]) for k in keys) / len(keys)
    dtok = sum(abs(int(a[k].get("n_tok") or 0) - int(b[k].get("n_tok") or 0)) for k in keys) / len(keys)
    return {"same_keys": True, "n": len(keys), "outcome_agreement": round(agree, 4), "mean_abs_dtok": round(dtok, 1),
            "comparable": agree >= 0.9}


def step_multi(cp, gpus, mock):
    import random as _r
    from rse import runlock as RL
    from rse.i2 import score as SC2
    from rse.rchain import roles as RO
    gp = _gp(cp)
    src = _first_built(gp)
    ads = build_adapters(gp, src, K.SMOKE_N_ADAPTERS, mock)
    screen = sorted(json.loads(Path(cp.screen_ids).read_text()))
    ids = sorted(_r.Random(7042).sample(screen, min(K.SMOKE_N_ITEMS, len(screen))))
    lk = RL.load(gp.root)
    core = lk["core"]
    served = len(ads) + 2
    dom = RO.RchainDomain(core["domain"], "fold:1", model_path=core["model_path"], mock=mock)
    rows = [dict({k: v for k, v in a.items() if k != "mock_skill"}) for a in ads] + [{"name": "z0", "kind": "zero"}]
    blocks = {a["name"]: [2] for a in ads}
    blocks["z0"] = [3]
    n_rep = max(1, len(gpus))
    points, first = [], None
    with SC2.server_pool():                 # one server set for the whole sweep (same requests, client-side change)
        for c in SWEEP:
            st = Path(gp.gen_root) / f"smoke_multi_c{c}"
            before = _raw_samples(st)
            t0 = time.time()
            try:
                meta = dom.score(st, run_dir=gp.root, label=f"rchain_smoke_multi_c{c}", role="S", ids=ids,
                                 adapters=rows, blocks=blocks, selection=None, keep_tokens=False, gpus=list(gpus),
                                 mock=mock, cap=K.CAP, concurrency=int(c), max_lora_rank=64, max_loras=served)
            except SystemExit as e:
                points.append({"concurrency": c, "error": str(e.code)[:300]})
                break
            wall = time.time() - t0
            after = _raw_samples(st)
            new = {k: v for k, v in after.items() if k not in before}
            tok = sum(int(v.get("n_tok") or 0) for v in new.values())
            cl = _last_close(st)
            d = cl.get("descriptive") or {}
            ph = d.get("phase_seconds") or {}
            busy = list((d.get("busy_seconds_per_replica") or {}).values())
            gen_s = float(d.get("generation_seconds") or ph.get("generation") or wall)
            pt = {"concurrency": c, "errors": (meta or {}).get("errors"), "new_samples": len(new),
                  "new_tokens": tok, "wall_s": round(wall, 1),
                  "cold_start_s": ph.get("setup"), "guard_s": ph.get("guard"), "generation_s": round(gen_s, 1),
                  "drain_s": round(gen_s - min(busy), 1) if busy else None,
                  "servers": (meta or {}).get("servers"),
                  "tokens_per_s_per_replica": round(tok / max(gen_s, 1e-9) / n_rep, 1)}
            if first is None:
                first = after
                pt["replay"] = "reference"
            else:
                pt["replay"] = replay_check(first, after)
            points.append(pt)
            if (meta or {}).get("errors"):
                break
    ok = [p for p in points if not p.get("error") and not p.get("errors")
          and (p.get("replay") == "reference" or (p.get("replay") or {}).get("comparable"))]
    best = max(ok, key=lambda p: p["tokens_per_s_per_replica"]) if ok else None
    p24 = next((p for p in points if p["concurrency"] == SWEEP[0]), {})
    return {"n_adapters": len(ads), "served_loras_per_replica": served, "n_items": len(ids),
            "samples": len(first or {}), "replicas": n_rep, "first_point_new_samples": p24.get("new_samples"), "sweep": points,
            "tokens_per_s_per_replica": (best or {}).get("tokens_per_s_per_replica"),
            "recommended_fork_concurrency": (best or {}).get("concurrency"),
            "recommendation_rule": "the highest tokens/s per replica among sweep points without errors whose replay "
                                   "is comparable to the first point (same keys, outcome agreement >= 0.9)"}


def server_logs(root) -> dict:
    """Per vLLM server log: max KV-cache usage (%) and the number of preemption lines."""
    out = {}
    for p in Path(root).rglob("*.log"):
        try:
            t = p.read_text(errors="ignore")
        except OSError:
            continue
        vals = [float(x) for x in KV_RE.findall(t)]
        pre = len(re.findall(r"preempt", t, re.I))
        if vals or pre:
            out[str(p.relative_to(root))] = {"kv_max_pct": max(vals) if vals else None, "preemption_lines": pre}
    return out


def probe_timing(gp) -> dict:
    from rse.rchain import probe as PR
    p = Path(PR.Layout(gp.probe).root) / "ledger.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    pr = [r for r in rows if r.get("kind") in ("editor", "script")]
    return {"n": len(pr), "queue_wait_s": [r.get("queue_wait_s") for r in pr], "run_s": [r.get("wall_s") for r in pr],
            "timeouts": sum(1 for r in pr if "timed out" in str(r.get("error") or ""))}


def run(cp, gpus: list, mock: bool, for_chain: str | None = None) -> dict:
    steps = {}
    with MemPoll(mock=mock) as mp:
        for step in STEPS[:-1]:
            prev = _done(cp, step)
            if prev is not None:
                steps[step] = prev
                continue
            fn = {"lock": lambda: step_lock(cp, gpus, mock), "frozen": lambda: step_frozen(cp, mock),
                  "sessions": lambda: step_sessions(cp, gpus, mock), "probe": lambda: step_probe(cp, gpus, mock),
                  "multi": lambda: step_multi(cp, gpus, mock)}[step]
            steps[step] = _save(cp, step, dict(fn(), peak_memory_mib_so_far=dict(mp.peak)))
        peak = dict(mp.peak)
    if mock:
        peak = {str(g): {"peak_mib": 61000, "total_mib": 81559, "mock": True} for g in gpus}
    kv = server_logs(cp.root)
    m = steps["multi"]
    checks = {"guard_calibrated": bool((steps["lock"].get("guard") or {}).get("calibration")) or mock,
              "sessions_built_a_candidate": bool(steps["sessions"]["built"]),
              "acts_and_svd_under_load": steps["sessions"]["acts_and_svd_under_load"],
              "editor_probe_ok": steps["probe"]["ok"],
              "multi_lora_stage_complete": m["samples"] == m["n_items"] * 2 * (m["n_adapters"] + 1),
              "concurrency_recommended": m.get("recommended_fork_concurrency") is not None,
              "peak_memory_below_total": all(v["peak_mib"] < v["total_mib"] for v in peak.values()) if peak else None}
    out = {"steps": steps, "peak_memory_mib": peak, "server_logs_kv_preemption": kv, "checks": checks,
           "probe_timing": probe_timing(_gp(cp)), "mock": bool(mock),
           "passed": all(v is not False for v in checks.values()),
           "measured": {"tokens_per_s_per_replica_multi_lora": m["tokens_per_s_per_replica"],
                        "multi_lora_served": m["served_loras_per_replica"],
                        "recommended_fork_concurrency": m.get("recommended_fork_concurrency"),
                        "source": str(cp.root), "mock": bool(mock)},
           "written": time.strftime("%FT%TZ", time.gmtime())}
    (Path(cp.root) / "smoke.json").write_text(json.dumps(out, indent=1))
    if for_chain:
        Path(for_chain).mkdir(parents=True, exist_ok=True)
        (Path(for_chain) / "smoke.json").write_text(json.dumps(out, indent=1))
    return out


def _cmd(a) -> int:
    from rse.rchain import cli as CL
    r = run(CL.chain_paths(a), [int(x) for x in str(a.gpus).split(",") if x.strip()], a.mock, a.for_chain)
    print(json.dumps({"passed": r["passed"], "checks": r["checks"], "measured": r["measured"],
                      "peak_memory_mib": r["peak_memory_mib"],
                      "server_logs_kv_preemption": r["server_logs_kv_preemption"]}))
    return 0 if r["passed"] else 1


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("smoke", help="the H800 smoke in its own chain dir (before prepare)")
    CL.add_common(p, gpu=True)
    p.add_argument("--for-chain", default=None, help="copy smoke.json (the measured throughput) into this chain dir")
    p.set_defaults(func=_cmd)
