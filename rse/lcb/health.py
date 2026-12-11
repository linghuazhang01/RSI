"""Steps A (run lock) and B (base-model health check) of plan v3.1 on LiveCodeBench.

    prepare        run lock <run>/run_lock.json (core: model + fingerprint, mock, backend, grader identity, L_S u L_E
                   and L_T hashes, tests index, prompt format, tokenizer, LCB config); item files verified (hash only)
    guard          guard v3 calibration + stability for this run (rse.degen.run_calibration, the iter-1 rule)   GPU
    health         zero adapter on L_S u L_E, 4 samples per item (blocks SELECTION_BLOCKS), cap 80k, through
                   rse.lcb.score.run (stage <run>/health); token ids kept for both roles (candidate construction
                   needs the L_S ids; one stage = one server launch, the L_E ids cost disk only)                                                       GPU
    health-report  <run>/analysis/health.json + health.md + health_w_audit.jsonl (module functions below)

The L_E health samples ARE the selection samples of L_E's hard set (>= 1 W among the 4 samples at 80k; seeds
block 0-1 = rse.lcb.config.SELECTION); every comparison stage starts at COMPARISON_FIRST_BLOCK. health.json records
the hard set (ids + sha256 + the stage spec hash it was selected on) for the candidate stages.

Health gate (plan table, step B): health-report writes <run>/health/gate.json {pass, effective_pass, W_share,
T_share, n_hard, thresholds, failed, reasons, suggested_rebalance, health stage spec hash, split hashes, override}.
`cli.py health-gate` exits 5 unless it passes; the only way past a failed gate is the explicit, recorded override
`cli.py health-gate-override --accept W,T,hard --reason TEXT` (gate_override.json + the run lock). lock() -- the
run-lock check every rse.lcb.stage step calls -- refuses once the health stage is complete unless the CURRENT gate
passes or is overridden (mock runs: only when a gate.json exists), so build / eval cannot skip it.

Run lock: the core holds the grader identity WITHOUT the docker image id (lcb_grader; CPU-only steps never call
docker) and the image id separately (lcb_grader_image_id, compared by the scoring stages, which start a grader).
lcb_concurrency = $RSE_LCB_CONCURRENCY or the default for the detected card (rse.lcb.config.serving_plan);
lcb_split_prepare / lcb_rebalance (added fields) hold the L_S / L_E hashes every step compares.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

from rse import config as C
from rse.lcb import config as L

ITERATION = "iter-2 v3 lcb"
HEALTH_ADAPTER = "zero"


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)


class Paths:
    def __init__(self, run_dir: Path):
        self.run = Path(run_dir)
        self.guard = self.run / "guard"
        self.calib = self.guard / "calibration_v3.json"
        self.health = self.run / "health"
        self.analysis = self.run / "analysis"
        self.gate = self.health / "gate.json"
        self.gate_override = self.health / "gate_override.json"
        self.done = self.run / "done"


# ---------------------------------------------------------------- run lock
def grader_identity(backend: str, live: bool) -> dict:
    """rse.lcb.grade.LcbGrader.identity() of the grader the scoring stages build (procs = rse.lcb.config.grade_procs(),
    so the pool size that sets CPU contention is locked too); live=False leaves out the docker image id, and no docker
    command runs (the CPU-only steps: gate, report, hard-check, estimate ...). live=True (prepare, scoring) adds it.
    """
    from rse.lcb import grade as LG
    if backend == "fake":
        return {"version": LG.GRADER_VERSION, "backend": "fake"}
    return LG.LcbGrader(backend, index={}, procs=L.grade_procs()).identity(live=live or backend != "docker")


def lock_want(mock: bool, live: bool = False) -> dict:
    """Run-lock core fields every LCB stage re-derives and compares. The L_S / L_E split itself is not in the core
    (the one-time rebalance may move contests between them; lock() compares it with lcb_split_prepare /
    lcb_rebalance); their union, L_T, the tests index, the prompt format, the grader and the LCB constants are.
    live: also the docker image id of the grader (lcb_grader_image_id; prepare)."""
    from fw01 import gen as G  # noqa: F401  (FW01_MODEL set by rse.config)
    from rse.lcb import grade as LG
    from rse.lcb import items as IT
    from rse.lcb import sets as SE
    m = SE.manifest()
    backend = LG.backend_default(mock)
    out = {"iteration": ITERATION, "mock": bool(mock), "model": C.MODEL, "backend": C.gdn_backend(),
           "lcb_config": L.config_digest(), "lcb_grader": grader_identity(backend, False),
           "lcb_union_sha256": SE.sha(m["roles"]["L_S"] + m["roles"]["L_E"]),
           "lcb_test_sha256": m["sealed"]["sha256"], "lcb_tests_index_sha256": m["source"]["tests_index"]["sha256"],
           "lcb_prompt_version": IT.PROMPT_VERSION, "lcb_concurrency": L.concurrency(),
           "tokenizer_sha256": None if mock else os.environ.get(C.TOKENIZER_SHA_ENV)}
    if live:
        out["lcb_grader_image_id"] = grader_identity(backend, True).get("image_id")
    return out


def split_now() -> dict:
    from rse.lcb import sets as SE
    m = SE.manifest()
    return {"L_S": m["sha256"]["L_S"], "L_E": m["sha256"]["L_E"]}


def prepare(run_dir: Path, mock: bool, model_path: str | None = None) -> dict:
    from fw01 import gen as G
    from rse import runlock as RL
    from rse.lcb import items as IT
    from rse.lcb import sets as SE
    v = SE.verify(rederive=True)
    if not v["ok"]:
        raise SystemExit(f"rse.lcb prepare: the split does not verify: {v['problems']}")
    man = IT.verify() if not mock or IT.role_path("L_S").exists() else None
    if mock and man is None:
        man = {"mock": "no item files (mock generation reads none)"}
    tok_sha = None
    if mock:
        fp = f"mock:{C.MODEL}"
    else:
        from rsicore.config import resolve_model

        from rse import note as N
        ck = Path(resolve_model(str(model_path or C.MODEL)))
        fp = G.model_fingerprint(ck, False)
        tok_sha = N.tokenizer_fingerprint(ck)
        if os.environ.get(C.TOKENIZER_SHA_ENV) != tok_sha:
            raise SystemExit("rse.lcb prepare: RSE_TOKENIZER_SHA is not the checkpoint's tokenizer (common.sh sets it)")
        from rse.cli import _location_problems
        bad, _ = _location_problems({"heldout_items": IT.role_path("L_E").parent, "run_dir": str(run_dir)}, mock)
        if bad:
            raise SystemExit("rse.lcb prepare: held-out material is readable by the sandbox:\n  - " + "\n  - ".join(bad))
    want = lock_want(mock, live=True)
    # explicit $RSE_LCB_CONCURRENCY, else the default for the detected card (refused when unreadable on a real run)
    want["lcb_concurrency"], plan = L.prepare_concurrency(L.concurrency_env(),
                                                          None if mock else L.gpu_total_gib(_env_gpus()), mock)
    if plan is not None and plan.get("checked"):
        print(f"[lcb] serving plan: {plan['total_gib']} GiB cards, KV pool ~{plan['kv_capacity_tokens']} tokens, "
              f"concurrency {want['lcb_concurrency']} requests / replica (a-priori safe {plan['safe_concurrency']})",
              file=sys.stderr)
    core = dict(want, model_fingerprint=fp, tokenizer_sha256=tok_sha)
    lk = RL.create(Path(run_dir), core)
    if "lcb_split_prepare" not in lk:                # added once; a re-prepare after the rebalance keeps it
        RL.add(Path(run_dir), "lcb_split_prepare", split_now())
    if plan is not None and "lcb_serving_plan" not in RL.load(Path(run_dir)):
        RL.add(Path(run_dir), "lcb_serving_plan", plan)
    if plan is not None and plan.get("checked") and not plan.get("fits"):
        print(f"[lcb] WARNING: concurrency {want['lcb_concurrency']} per replica is above the a-priori safe value "
              f"{plan['safe_concurrency']} for a {plan['total_gib']} GiB card (KV pool ~{plan['kv_capacity_tokens']} "
              "tokens): expect preemption; the health probe will measure it", file=sys.stderr)
    return {"run_lock": str(RL.path(Path(run_dir))), "core_sha": lk["core_sha"], "items": man, "split": v,
            "concurrency": core["lcb_concurrency"], "serving_plan": plan}


def _env_gpus() -> list:
    return [int(x) for x in (os.environ.get("RSE_GPUS") or "").split(",") if x.strip().isdigit()]


def check_split(lk: dict, allow_pending: bool = False) -> None:
    """The L_S / L_E hashes now = the run's: lcb_rebalance['after'] when the run recorded the rebalance, else
    lcb_split_prepare. A rebalance recorded for ANOTHER run dir (or none) leaves this run's split unchanged, so it is
    refused here; allow_pending (the rebalance command itself) accepts the 'before' state of a recorded rebalance whose
    manifest write was interrupted."""
    cur = split_now()
    rb, sp = lk.get("lcb_rebalance"), lk.get("lcb_split_prepare")
    want = rb["after"] if rb else sp
    if want is None or want == cur:
        return
    if rb and cur == rb["before"]:
        if allow_pending:
            return
        raise SystemExit("rse.lcb: the run lock records a rebalance that rse/data/sets_lcb.json does not show yet (an "
                         "interrupted rebalance): rerun the same `rse/lcb/cli.py rebalance` command to finish it")
    raise SystemExit(f"rse.lcb: the L_S / L_E split changed since this run fixed it (run lock "
                     f"{'lcb_rebalance' if rb else 'lcb_split_prepare'} {json.dumps({k: v[:12] for k, v in want.items()})}"
                     f", rse/data/sets_lcb.json {json.dumps({k: v[:12] for k, v in cur.items()})}): a rebalance made "
                     "for another run dir, or an edited manifest -- refused")


def lock(run_dir: Path, mock: bool, require_gate: bool | None = None, allow_pending_rebalance: bool = False) -> dict:
    """The run-lock check of every LCB step: core fields (grader without the docker image id; lcb_concurrency only
    when $RSE_LCB_CONCURRENCY is set), the split (check_split) and -- require_gate None = automatic: once the health
    stage is complete (mock: and a gate.json exists) -- the current health gate (gate_state). The health-stage steps
    themselves (guard, health, health-report, override, rebalance, the scorer) pass require_gate=False."""
    from rse import runlock as RL
    lk = RL.load(Path(run_dir))
    if lk["core"].get("iteration") != ITERATION:
        raise SystemExit(f"rse.lcb: {run_dir} is not an iter-2 v3 LCB run dir (iteration {lk['core'].get('iteration')})")
    want = lock_want(mock)
    if L.concurrency_env() is None:
        want.pop("lcb_concurrency")
    out = RL.verify(Path(run_dir), **want)
    check_split(out, allow_pending_rebalance)
    if require_gate is None:
        P = Paths(run_dir)
        require_gate = (P.health / "score_complete.json").exists() and (not mock or P.gate.exists())
    if require_gate:
        gate_state(run_dir)
    return out


def guard(run_dir: Path, gpus: list, mock: bool) -> dict:
    from rse import degen as DEG
    lk = lock(run_dir, mock, require_gate=False)
    if not mock:                                     # before any server, as rse.lcb.score.run does
        bad = L.card_mismatch(lk.get("lcb_serving_plan"), L.gpu_total_gib(gpus))
        if bad:
            raise SystemExit(f"rse.lcb guard: {bad}")
    P = Paths(run_dir)
    r = DEG.run_calibration(P.guard, None if mock else C.MODEL, gpus, mock, run_dir=Path(run_dir))
    if not r["stability_pass"]:
        raise SystemExit(f"rse.lcb guard: the stability check failed ({P.guard}/guard_stability.json)")
    return r


# ---------------------------------------------------------------- health scoring
def health_ids() -> list:
    from rse.lcb import sets as SE
    return sorted(SE.load("L_S")["ids"] + SE.load("L_E")["ids"])


def health_adapters() -> list:
    return [{"name": HEALTH_ADAPTER, "kind": "zero", "samples": len(L.SELECTION_BLOCKS) * L.BLOCK_N}]


def health(run_dir: Path, gpus: list, mock: bool) -> dict:
    from rse.lcb import score as LS
    lock(run_dir, mock, require_gate=False)
    P = Paths(run_dir)
    return LS.run(P.health, label="health", role="L_S+L_E", ids=health_ids(), adapters=health_adapters(),
                  cap=L.CAP_80K, blocks_by_adapter={HEALTH_ADAPTER: list(L.SELECTION_BLOCKS)}, mock=mock,
                  keep_tokens=True, gpus=gpus, selection=None, run_dir=Path(run_dir))


# ---------------------------------------------------------------- report
def _pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def _cwt(samples: list, cap: int) -> dict:
    from rse.i2.outcomes import outcome
    n = len(samples)
    c = {"C": 0, "W": 0, "T": 0}
    for s in samples:
        c[outcome(s, cap)] += 1
    return {"n": n, **{k: v for k, v in c.items()}, **{f"{k}_pct": _pct(v, n) for k, v in c.items()}}


def _percentiles(xs: list) -> dict:
    if not xs:
        return {}
    s = sorted(xs)

    def q(p):
        return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
    return {"n": len(s), "p10": q(.1), "p25": q(.25), "p50": q(.5), "p75": q(.75), "p90": q(.9), "p95": q(.95),
            "p99": q(.99), "max": s[-1], "mean": round(sum(s) / len(s), 1)}


def _grades_log(stage: Path) -> dict:
    """{(job, item, j): line} of <stage>/lcb_grades.jsonl (the last line of a unit wins; the job is part of the key, so
    the adapters of a multi-adapter stage sharing (item, j) are all counted). A truncated LAST line (a killed
    process) is skipped; a damaged line elsewhere still raises."""
    from rse.lcb.grade import LOG_NAME
    p = Path(stage) / LOG_NAME
    out = {}
    if p.exists():
        lines = p.read_text().splitlines()
        for n, x in enumerate(lines):
            if x.strip():
                try:
                    r = json.loads(x)
                except json.JSONDecodeError:
                    if n == len(lines) - 1:
                        continue
                    raise
                out[(r.get("job"), r["item"], int(r["j"]))] = r
    return out


def _by_item_j(glog: dict) -> dict:
    return {(i, j): r for (_, i, j), r in glog.items()}


def _answers(stage: Path) -> dict:
    """{(item, j): answer_text} from the health job dirs' records (last line of an item wins)."""
    out = {}
    for d in sorted((Path(stage) / "gen").glob(f"{HEALTH_ADAPTER}__s*")):
        last = {}
        for x in (d / "records.jsonl").read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                last[r["id"]] = r["samples"]
        for i, ss in last.items():
            for s in ss:
                out[(i, int(s["j"]))] = s.get("answer_text")
    return out


def _retry_report(stage: Path) -> dict:
    """rse.lcb.grade.retry_report of the stage's grades log: isolated re-runs of time-limit verdicts (pool idle) and
    how many verdicts they changed (CPU contention in the main pass)."""
    from rse.lcb import grade as LG
    return LG.retry_report(Path(stage) / LG.LOG_NAME)


def efficiency(stage: Path, samples_by_item: dict, n_rep_hint: int | None = None) -> dict:
    """Measured throughput of a scoring stage (all passes of its ledger): trajectories per GPU-hour, generated tokens
    per second per replica (tokens of the replica's shard / its busy seconds), the idle share per replica
    (1 - busy / generation wall seconds), and the grading CPU seconds per graded sample."""
    from rse import score as SC
    stage = Path(stage)
    closes = [e for e in SC.ledger_entries(stage) if e.get("type") == "close"]
    gen_s = sum(float(((e.get("descriptive") or {}).get("generation_seconds")) or 0) for e in closes)
    busy = {}
    for e in closes:
        for k, v in (((e.get("descriptive") or {}).get("busy_seconds_per_replica")) or {}).items():
            busy[str(k)] = busy.get(str(k), 0.0) + float(v)
    shard = json.loads((stage / "shards.json").read_text())["shard"] if (stage / "shards.json").exists() else {}
    tok = {}
    for i, ss in samples_by_item.items():
        k = str(shard.get(i))
        tok[k] = tok.get(k, 0) + sum(int(s.get("n_tok") or 0) for s in ss)
    gh = sum(float(e.get("gpu_hours") or 0) for e in closes)
    n_traj = sum(len(v) for v in samples_by_item.values())
    glog = _grades_log(stage)
    cpu = sum(float(r.get("cpu_s") or 0) for r in glog.values())
    per = {}
    for k in sorted(set(tok) | set(busy), key=lambda x: (len(x), x)):
        b = busy.get(k)
        per[k] = {"tokens": tok.get(k, 0), "busy_s": round(b, 1) if b is not None else None,
                  "tokens_per_s": round(tok.get(k, 0) / b, 1) if b else None,
                  "idle_share": round(1 - b / gen_s, 4) if (b is not None and gen_s) else None}
    gr = [e.get("grading") or {} for e in closes]
    conc = next((e.get("concurrency_per_replica") for e in closes if e.get("concurrency_per_replica")), None)
    from rse.lcb import score as LS
    probe = LS.summarize_probe(LS.load_probe(stage), conc)
    return {"probe": probe, "passes": len(closes), "gpu_hours": round(gh, 4), "trajectories": n_traj,
            "trajectories_per_gpu_hour": round(n_traj / gh, 1) if gh else None,
            "generation_wall_s": round(gen_s, 1), "per_replica": per,
            "grading_cpu_s": round(cpu, 1), "graded_samples": len(glog),
            "grading_cpu_s_per_sample": round(cpu / len(glog), 3) if glog else None,
            "programs_executed": sum(int(g.get("executed") or 0) for g in gr),
            "grading_cache_hits": sum(int(g.get("cache_hits") or 0) for g in gr),
            "grading_faults": sum(int(g.get("faults") or 0) for g in gr),
            "timeout_reruns": _retry_report(stage),
            "concurrency_per_replica": next((e.get("concurrency_per_replica") for e in closes
                                             if e.get("concurrency_per_replica")), None),
            "note": "mock: synthetic timings" if any(e.get("mock") for e in closes) else None}


def report(run_dir: Path, mock: bool, n_audit: int = 30) -> dict:
    """health.json / health.md / health_w_audit.jsonl from the complete health stage (module doc)."""
    from rse.lcb import score as LS
    from rse.lcb import sets as SE
    from rse.lcb.grade import program_of
    P = Paths(run_dir)
    lock(run_dir, mock, require_gate=False)
    rec = LS.records(P.health, HEALTH_ADAPTER)
    st = json.loads((P.health / "stage.json").read_text())
    m = SE.manifest()
    role_of = {i: r for r in L.ROLES for i in m["roles"][r]}
    meta = SE.problems_meta(role_of)                 # L_S u L_E rows only: no L_T line is parsed
    ids = sorted(rec.samples)
    if sorted(role_of) != ids:
        raise SystemExit("rse.lcb health-report: the health stage does not cover exactly L_S u L_E")
    samples = {i: [s for _, s in rec.samples[i]] for i in ids}
    cap = L.CAP_80K
    allss = [s for i in ids for s in samples[i]]

    def group(keyf):
        g = {}
        for i in ids:
            g.setdefault(keyf(i), []).extend(samples[i])
        return {k: _cwt(v, cap) for k, v in sorted(g.items())}
    from rse.i2.outcomes import outcome
    per_item = {i: [outcome(s, cap) for s in samples[i]] for i in ids}
    hard = {r: sorted(i for i in m["roles"][r] if "W" in per_item[i]) for r in L.ROLES}
    mixed_S = sorted(i for i in m["roles"]["L_S"] if "W" in per_item[i] and "C" in per_item[i])
    anyC_S = sorted(i for i in m["roles"]["L_S"] if "C" in per_item[i])
    led = json.loads(json.dumps(__import__("rse.score", fromlist=["ledger_state"]).ledger_state(P.health)))
    n_traj = len(allss)
    glog = _grades_log(P.health)
    glog_ij = _by_item_j(glog)
    cpu = round(sum(float(r.get("cpu_s") or 0) for r in glog.values()), 1)
    tot = _cwt(allss, cap)
    gate_rows = [
        {"metric": "W share of all samples (80k)", "value": tot["W_pct"], "rule": f">= {L.GATE['W_min_pct']}%",
         "pass": tot["W_pct"] is not None and tot["W_pct"] >= L.GATE["W_min_pct"],
         "if_fail": "the problem set does not fit: stop and choose another"},
        {"metric": "T share (80k)", "value": tot["T_pct"], "rule": f"<= {L.GATE['T_max_pct']}%",
         "pass": tot["T_pct"] is not None and tot["T_pct"] <= L.GATE["T_max_pct"],
         "if_fail": "use only low-truncation difficulty strata, or reconsider the 80k cap (user decision)"},
        {"metric": "hard items in L_E (>= 1 W of 4)", "value": len(hard["L_E"]), "rule": f">= {L.GATE['hard_L_E_min']}",
         "pass": len(hard["L_E"]) >= L.GATE["hard_L_E_min"],
         "if_fail": "one rebalance L_S -> L_E (rse/lcb/cli.py rebalance), before any candidate build"},
        {"metric": "grading defect rate (30 W items, multi-agent audit)", "value": None, "rule": "<= 10%",
         "pass": None, "if_fail": "exclusion rules, then re-check (manual audit of health_w_audit.jsonl)"}]
    suggestion = None
    if len(hard["L_E"]) < L.GATE["hard_L_E_min"]:
        rate = len(hard["L_S"]) / max(1, len(m["roles"]["L_S"]))
        need = L.GATE["hard_L_E_min"] - len(hard["L_E"])
        k = int(-(-need // max(rate, 1e-9))) if rate > 0 else None
        suggestion = {"hard_rate_L_S": round(rate, 4), "hard_short_by": need, "k_problems": k}
        if k and k < len(m["roles"]["L_S"]) and not m.get("rebalance"):
            try:
                pl = SE.plan_rebalance(k, "S_to_E", m)
                moved = set(pl["moved_ids"])
                suggestion.update(moved_contests=pl["moved_contests"], moved_problems=len(moved),
                                  hard_moved=sum(1 for i in moved if i in set(hard["L_S"])),
                                  command=f"python -I rse/lcb/cli.py rebalance --run-dir {run_dir} --k {k} "
                                          "--direction S_to_E --reason '<why>'")
            except SystemExit as e:
                suggestion["error"] = str(e)
    # 30 finished-wrong items for the manual defect audit (one W sample per item, seeded)
    wlist = sorted(i for i in ids if "W" in per_item[i])
    rng = random.Random("lcb:health:w_audit")
    pick = sorted(rng.sample(wlist, min(n_audit, len(wlist))))
    answers = {} if mock else _answers(P.health)
    audit = []
    for i in pick:
        js = [int(s["j"]) for s in samples[i] if outcome(s, cap) == "W"]
        j = min(js)
        g = glog_ij.get((i, j)) or {}
        txt = answers.get((i, j))
        audit.append({"id": i, "role": role_of[i], "j": j, "platform": meta[i]["platform"],
                      "difficulty": meta[i]["difficulty"], "answer_text": txt,
                      "program": program_of(txt) if txt is not None else None,
                      "failure": g.get("fail"), "n_tests": g.get("n_tests"),
                      "note": "mock run: no answer text" if mock else None})
    P.analysis.mkdir(parents=True, exist_ok=True)
    with open(P.analysis / "health_w_audit.jsonl", "w") as f:
        for a in audit:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    out = {"mock": bool(mock), "stage": str(P.health), "stage_spec_sha256": st["spec_sha256"],
           "cap": cap, "samples_per_item": len(L.SELECTION_BLOCKS) * L.BLOCK_N, "n_items": len(ids),
           "trajectories": n_traj, "overall": tot,
           "by_role": group(lambda i: role_of[i]), "by_platform": group(lambda i: meta[i]["platform"]),
           "by_difficulty": group(lambda i: meta[i]["difficulty"]),
           "by_role_difficulty": group(lambda i: f"{role_of[i]}|{meta[i]['difficulty']}"),
           "prefix": {str(c): _cwt(allss, c) for c in L.REPORT_CAPS},
           "tokens_all": _percentiles([int(s["n_tok"]) for s in allss]),
           "tokens_stop": _percentiles([int(s["n_tok"]) for s in allss if s.get("finish") == "stop"]),
           "hard": {r: len(v) for r, v in hard.items()}, "mixed_L_S": len(mixed_S), "any_C_L_S": len(anyC_S),
           "hard_set": {"L_E": {"ids": hard["L_E"], "sha256": SE.sha(hard["L_E"]), "n": len(hard["L_E"]),
                                "rule": ">= 1 W among the 4 health samples at 80k (zero adapter)",
                                "selection": L.SELECTION, "selected_on_stage_spec": st["spec_sha256"],
                                "split_sha256": m["sha256"]["L_E"]},
                        "L_S_hard_ids_sha256": SE.sha(hard["L_S"])},
           "selection_note": "the L_E health samples ARE the hard-set selection samples (seed blocks 0-1, 80k); "
                             f"comparison stages start at block {L.COMPARISON_FIRST_BLOCK}",
           "efficiency": efficiency(P.health, samples),
           "cost": {"gpu_hours": led["gpu_hours"], "gpu_hours_per_trajectory":
                    round(led["gpu_hours"] / n_traj, 5) if n_traj else None,
                    "grading_cpu_seconds": cpu, "grading_cpu_s_per_graded": round(cpu / len(glog), 2) if glog else None,
                    "graded_programs": len(glog), "ledger": led},
           "gate": gate_rows, "rebalance_suggestion": suggestion, "rebalance_done": m.get("rebalance"),
           "w_audit": {"file": str(P.analysis / "health_w_audit.jsonl"), "n": len(audit),
                       "rule": "random.Random('lcb:health:w_audit').sample(items with >= 1 W, 30); first W sample",
                       "note": "failure summaries carry no hidden-test text (rse.lcb.grade.summarize)"},
           "written": time.strftime("%F %T")}
    out["gate_record"] = write_gate(run_dir, tot, len(hard["L_E"]), st["spec_sha256"], suggestion)
    out["serving"] = out["efficiency"]["probe"]
    _dump(P.analysis / "health.json", out)
    (P.analysis / "health.md").write_text(report_md(out))
    return {k: out[k] for k in ("overall", "hard", "mixed_L_S", "gate", "gate_record")}


# ---------------------------------------------------------------- health gate (enforced)
GATE_RULES = ("W", "T", "hard")
ACCEPT_ENV = "RSE_LCB_ACCEPT_HEALTH_GATE"         # = rse.lcb.stage.HEALTH_GATE_ENV (its build-time override)
SHORT_HARD_ENV = "RSE_LCB_ACCEPT_SHORT_HARD"       # = rse.lcb.stage.SHORT_HARD_ENV (the hard rule only)
STAGE_OVERRIDE_KEY = "lcb_health_gate_override"   # run-lock key rse.lcb.stage writes when an env override is used


def _gate_eval(tot: dict, n_hard: int) -> tuple[list, list]:
    G = L.GATE
    failed, reasons = [], []
    if tot["W_pct"] is None or tot["W_pct"] < G["W_min_pct"]:
        failed.append("W")
        reasons.append(f"W share {tot['W_pct']}% < {G['W_min_pct']}%: the problem set does not fit (plan: stop and "
                       "choose another set)")
    if tot["T_pct"] is None or tot["T_pct"] > G["T_max_pct"]:
        failed.append("T")
        reasons.append(f"T share {tot['T_pct']}% > {G['T_max_pct']}%: use only low-truncation strata or reconsider "
                       "the 80k cap (user decision)")
    if n_hard < G["hard_L_E_min"]:
        failed.append("hard")
        reasons.append(f"{n_hard} hard L_E items < {G['hard_L_E_min']}: the one-time rebalance (rse/lcb/cli.py "
                       "rebalance, before any construction), then rerun lcb_01_health.sh")
    return failed, reasons


def _override_ok(ov: dict | None, failed: list, spec: str, split: dict) -> bool:
    return bool(ov) and ov.get("health_stage_spec_sha256") == spec and ov.get("split_sha256") == split \
        and set(failed) <= set(ov.get("accept") or [])


def write_gate(run_dir: Path, tot: dict, n_hard: int, spec: str, suggestion) -> dict:
    """<run>/health/gate.json from the report's numbers (module doc); an override is honoured only when it was made
    for this health stage, this split and covers every failed rule."""
    P = Paths(run_dir)
    failed, reasons = _gate_eval(tot, n_hard)
    split = split_now()
    ov = json.loads(P.gate_override.read_text()) if P.gate_override.exists() else None
    ok_ov = _override_ok(ov, failed, spec, split) if failed else False
    g = {"pass": not failed, "effective_pass": (not failed) or ok_ov, "W_share": tot["W_pct"], "T_share": tot["T_pct"],
         "n_hard": n_hard, "thresholds": dict(L.GATE), "failed": failed, "reasons": reasons,
         "suggested_rebalance": suggestion, "health_stage_spec_sha256": spec, "split_sha256": split,
         "override": ov if ok_ov else None,
         "override_ignored": bool(ov is not None and failed and not ok_ov) or None,
         "note": "the grading-defect audit (30 W items, <= 10%) is manual and not part of this record",
         "written": time.strftime("%F %T")}
    _dump(P.gate, g)
    return g


def gate_state(run_dir: Path) -> dict:
    """The current health gate: gate.json exists, was written for the health stage and split now in force, and
    passes (or carries a valid recorded override) -> the record; SystemExit with the reasons otherwise."""
    from rse import runlock as RL
    P = Paths(run_dir)
    if not P.gate.exists():
        raise SystemExit(f"rse.lcb: the health gate has not been evaluated ({P.gate} missing): run "
                         "`rse/lcb/cli.py health-report` (scripts/rse/lcb_01_health.sh)")
    g = json.loads(P.gate.read_text())
    st = json.loads((P.health / "stage.json").read_text())
    if g.get("health_stage_spec_sha256") != st.get("spec_sha256") or g.get("split_sha256") != split_now():
        raise SystemExit(f"rse.lcb: {P.gate} is stale (another health stage or split, e.g. after the rebalance): rerun "
                         "scripts/rse/lcb_01_health.sh (the complete health stage is not regenerated)")
    if g.get("pass"):
        return g
    ov = g.get("override")
    if g.get("effective_pass") and ov and _override_ok(ov, g["failed"], st["spec_sha256"], split_now()):
        key = override_key(g["split_sha256"])
        if RL.load(Path(run_dir)).get(key) == _override_lock_value(ov):
            return g
    st_ov = RL.load(Path(run_dir)).get(STAGE_OVERRIDE_KEY)
    if isinstance(st_ov, dict) and all(st_ov.get(k) == g.get(k) for k in ("W_share", "T_share", "n_hard")):
        return dict(g, accepted_by_run_lock=STAGE_OVERRIDE_KEY)   # recorded by rse.lcb.stage (env override at build)
    if os.environ.get(SHORT_HARD_ENV) == "1" and g.get("failed") and set(g["failed"]) <= {"hard"}:
        print(f"[lcb] health gate failed on the hard count only, accepted by {SHORT_HARD_ENV}=1 (the user's decision)",
              file=sys.stderr)
        return dict(g, accepted_by_env=SHORT_HARD_ENV)
    if os.environ.get(ACCEPT_ENV) == "1":         # rse.lcb.stage's build-time override (it records it in the run lock)
        print(f"[lcb] health gate failed, accepted by {ACCEPT_ENV}=1 (the user's decision): "
              + "; ".join(g.get("reasons") or []), file=sys.stderr)
        return dict(g, accepted_by_env=ACCEPT_ENV)
    raise SystemExit("rse.lcb: the health gate FAILED (" + "; ".join(g.get("reasons") or ["?"]) + f"). {P.gate}. "
                     "Nothing after the health stage may run. The only way on without fixing it is the explicit, "
                     "recorded override: python -I rse/lcb/cli.py health-gate-override --run-dir " + str(run_dir)
                     + f" --accept {','.join(g.get('failed') or [])} --reason '<the user decision>'")


def override_key(split: dict) -> str:
    return f"lcb_health_gate_override_{split['L_E'][:12]}"


def _override_lock_value(ov: dict) -> dict:
    return {k: ov[k] for k in ("accept", "failed", "values", "health_stage_spec_sha256", "split_sha256", "reason")}


def override_gate(run_dir: Path, mock: bool, accept: list, reason: str) -> dict:
    """The explicit override of a failed health gate (a user decision): recorded in <run>/health/gate_override.json
    and once in the run lock; valid only for this health stage and split, and only when it names every failed rule."""
    from rse import runlock as RL
    lock(run_dir, mock, require_gate=False)
    P = Paths(run_dir)
    if not P.gate.exists():
        raise SystemExit(f"rse.lcb: {P.gate} missing: run health-report first")
    g = json.loads(P.gate.read_text())
    st = json.loads((P.health / "stage.json").read_text())
    if g.get("health_stage_spec_sha256") != st.get("spec_sha256") or g.get("split_sha256") != split_now():
        raise SystemExit(f"rse.lcb: {P.gate} is stale: rerun health-report before overriding")
    acc = sorted({a.strip() for a in accept if a.strip()})
    bad = [a for a in acc if a not in GATE_RULES]
    if bad:
        raise SystemExit(f"rse.lcb: unknown gate rule(s) {bad} (rules {GATE_RULES})")
    if not g["failed"]:
        raise SystemExit("rse.lcb: the health gate passes: nothing to override")
    if not set(g["failed"]) <= set(acc):
        raise SystemExit(f"rse.lcb: --accept must name every failed rule {g['failed']} (given {acc})")
    if not reason or not reason.strip():
        raise SystemExit("rse.lcb: an override needs a reason (the user decision)")
    ov = {"accept": acc, "failed": g["failed"], "reason": reason.strip(),
          "values": {"W_share": g["W_share"], "T_share": g["T_share"], "n_hard": g["n_hard"]},
          "health_stage_spec_sha256": g["health_stage_spec_sha256"], "split_sha256": g["split_sha256"],
          "utc": time.strftime("%FT%TZ", time.gmtime())}
    RL.add(Path(run_dir), override_key(g["split_sha256"]), _override_lock_value(ov))
    _dump(P.gate_override, ov)
    g.update(effective_pass=True, override=ov, override_ignored=None)
    _dump(P.gate, g)
    return g


# ---------------------------------------------------------------- rebalance (run-level checks) / eval concurrency
def rebalance_check(run_dir: Path, mock: bool) -> dict:
    """The run-level preconditions of the one-time rebalance (plan v3.1: after the health check, before any
    construction, only when L_E has fewer than 80 hard items): this run's run lock verifies, the health stage is
    complete, its gate is current and fails on the hard count."""
    P = Paths(run_dir)
    lock(run_dir, mock, require_gate=False, allow_pending_rebalance=True)
    if not (P.health / "score_complete.json").exists():
        raise SystemExit(f"rse.lcb rebalance: the health stage {P.health} is not complete")
    if not P.gate.exists():
        raise SystemExit(f"rse.lcb rebalance: {P.gate} missing: run health-report first (the rebalance is decided on "
                         "the complete health check)")
    g = json.loads(P.gate.read_text())
    st = json.loads((P.health / "stage.json").read_text())
    if g.get("health_stage_spec_sha256") != st.get("spec_sha256") or g.get("split_sha256") != split_now():
        raise SystemExit(f"rse.lcb rebalance: {P.gate} is stale: rerun health-report")
    if g["n_hard"] >= L.GATE["hard_L_E_min"]:
        raise SystemExit(f"rse.lcb rebalance: L_E has {g['n_hard']} hard items (>= {L.GATE['hard_L_E_min']}): plan "
                         "v3.1 allows the rebalance only for a short hard set")
    return g


def after_rebalance(run_dir: Path) -> list:
    """The health report / gate completion records of the scripts are void after the split changed (gate.json is
    stale by its split hash): remove them so lcb_01_health.sh recomputes the report and the gate."""
    P = Paths(run_dir)
    gone = []
    for n in ("health_report", "health_gate"):
        p = P.done / f"{n}.json"
        if p.exists():
            p.unlink()
            gone.append(str(p))
    return gone


EVAL_LABELS = ("eval", "eval_rest")


def set_eval_concurrency(run_dir: Path, mock: bool, value: int, reason: str) -> dict:
    """Requests per replica of the evaluation stages (labels EVAL_LABELS), recorded once in the run lock
    (lcb_concurrency_eval) before any of them has a stage record. Result-neutral: seeds, n, cap and the item ->
    replica layout are unchanged; each stage records its own value in stage.json."""
    from rse import runlock as RL
    lock(run_dir, mock, require_gate=False)
    if int(value) < 1:
        raise SystemExit("rse.lcb: concurrency must be >= 1")
    if not reason or not reason.strip():
        raise SystemExit("rse.lcb: set-eval-concurrency needs a reason")
    for lab in EVAL_LABELS:
        if (Path(run_dir) / lab / "stage.json").exists():
            raise SystemExit(f"rse.lcb: {run_dir}/{lab} already has a stage record: its concurrency is fixed")
    RL.add(Path(run_dir), "lcb_concurrency_eval", int(value))
    rec = {"value": int(value), "reason": reason.strip(), "utc": time.strftime("%FT%TZ", time.gmtime())}
    _dump(Paths(run_dir).analysis / "concurrency_eval.json", rec)
    return rec


def report_md(h: dict) -> str:
    def row(name, d):
        return f"| {name} | {d['n']} | {d['C_pct']} | {d['W_pct']} | {d['T_pct']} |"
    L_ = ["# LCB health check (step B)" + (" -- MOCK RUN (synthetic numbers)" if h["mock"] else ""), "",
          f"zero adapter, {h['n_items']} items (L_S u L_E) x {h['samples_per_item']} samples, cap {h['cap']}; "
          f"{h['trajectories']} trajectories. {h['selection_note']}.", "",
          "| group | samples | C % | W % | T % |", "|---|---|---|---|---|", row("all", h["overall"])]
    for sec in ("by_role", "by_platform", "by_difficulty", "by_role_difficulty"):
        for k, d in h[sec].items():
            L_.append(row(f"{sec[3:]}: {k}", d))
    L_ += ["", "Prefix readouts (strict: finished within the cap):", "", "| cap | C % | W % | T % |", "|---|---|---|---|"]
    for c, d in h["prefix"].items():
        L_.append(f"| {c} | {d['C_pct']} | {d['W_pct']} | {d['T_pct']} |")
    L_ += ["", f"Tokens (all samples): {h['tokens_all']}", f"Tokens (finished): {h['tokens_stop']}", "",
           f"Hard items (>= 1 W of 4): L_E {h['hard']['L_E']}, L_S {h['hard']['L_S']}; mixed L_S items (>= 1 C and "
           f">= 1 W) {h['mixed_L_S']}; L_S items with >= 1 C {h['any_C_L_S']}.", "",
           f"Cost: {h['cost']['gpu_hours']} GPU-h ({h['cost']['gpu_hours_per_trajectory']} per trajectory); grading "
           f"{h['cost']['grading_cpu_seconds']} CPU-s over {h['cost']['graded_programs']} programs.", "",
           f"Efficiency (for sizing later stages): {h['efficiency']['trajectories_per_gpu_hour']} trajectories / GPU-h; "
           f"grading {h['efficiency']['grading_cpu_s_per_sample']} CPU-s per graded sample "
           f"({h['efficiency']['programs_executed']} executed, {h['efficiency']['grading_cache_hits']} cache hits); "
           f"concurrency {h['efficiency']['concurrency_per_replica']} requests / replica; isolated time-limit "
           f"re-runs {h['efficiency'].get('timeout_reruns')}.", "",
           "| replica | tokens | busy s | tokens/s | idle share |", "|---|---|---|---|---|"]
    for k, v in h["efficiency"]["per_replica"].items():
        L_.append(f"| {k} | {v['tokens']} | {v['busy_s']} | {v['tokens_per_s']} | {v['idle_share']} |")
    L_ += ["", "| gate | value | rule | pass | if not |", "|---|---|---|---|---|"]
    for g in h["gate"]:
        L_.append(f"| {g['metric']} | {g['value']} | {g['rule']} | {g['pass']} | {g['if_fail']} |")
    gr = h.get("gate_record") or {}
    L_ += ["", f"HEALTH GATE: {'PASS' if gr.get('pass') else ('OVERRIDDEN' if gr.get('effective_pass') else 'FAIL')}"
           + (f" -- {'; '.join(gr.get('reasons') or [])}" if gr.get("reasons") else "") + " (health/gate.json)"]
    if h.get("rebalance_suggestion"):
        L_ += ["", f"Rebalance suggestion: {json.dumps(h['rebalance_suggestion'])}"]
    pr = (h.get("efficiency") or {}).get("probe") or {}
    if pr.get("samples"):
        L_ += ["", f"Serving probe (vLLM /metrics every {pr.get('interval_s')} s): running sequences mean "
               f"{pr.get('running_mean')} (steady {pr.get('running_steady')}) of {pr.get('max_num_seqs')}, waiting "
               f"{pr.get('waiting_mean')}, KV usage mean {pr.get('kv_usage_mean')} p95 {pr.get('kv_usage_p95')}, "
               f"preemptions {pr.get('preemptions')}, {pr.get('tokens_per_s')} generated tokens/s per replica, KV pool "
               f"{pr.get('kv_capacity_tokens')} tokens."]
    rc = pr.get("recommendation") or {}
    if rc:
        L_ += [f"EVAL CONCURRENCY RECOMMENDATION: {rc.get('value')} requests / replica ({rc.get('action')}: "
               f"{rc.get('why')}); apply with `python -I rse/lcb/cli.py set-eval-concurrency --run-dir <run> --value "
               f"{rc.get('value')} --reason '...'` before lcb_03_eval.sh (result-neutral)."]
    L_ += ["", f"Defect audit sample: {h['w_audit']['file']} ({h['w_audit']['n']} items)."]
    return "\n".join(L_) + "\n"
