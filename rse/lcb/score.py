"""LiveCodeBench scoring stage: a thin layer over rse.i2.score with the dataset, item loader and grader switched.

Reused unchanged from rse.i2.score: shard layout (sha256('i2shard|' + id) round robin, frozen in shards.json), the
seed plan check (check_seed_plan: selection blocks never reused, zero adapters disjoint, a matched random = its
source's blocks), stage.json (a stage is never relabelled), job specs (one fw01.gen job per adapter and shard,
the zero adapters = one served LoRA), the completion record (write_complete / verify_complete: every job exactly
its items x samples, no unresolved grading fault), records(), and through it rse.score's export / guard / supervised
generation / throughput ledger. rse.i2.score.run itself hard-codes the math dataset, the math item loader and the
math grader (rse.grading.install), so run() below is a copy of it with exactly these three things replaced (see
the request in the iter-2 v3 report): dataset tag rse.lcb.config.DATASET, items rse.lcb.items.load (L_S, L_E, the
union 'L_S+L_E', L_T only with an unseal record), grader rse.lcb.grade.install (code execution in a sandbox; faults
logged in the rse.grading format so rse.grading.resolve / unresolved settle them). Mock (RSE_MOCK=1 / mock=True):
fw01.gen's deterministic mock generation, no item file and no grader are touched (as rse.i2.score in mock).

The run dir (`run_dir`, default: the nearest parent of stage_dir holding run_lock.json) must hold the run lock of
`rse/lcb/cli.py prepare` and the guard calibration <run_dir>/guard/calibration_v3.json (`guard`).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import time
from pathlib import Path

from rse import config as C
from rse.i2 import config as K
from rse.i2 import score as SC2
from rse.lcb import config as L

COMPLETE = SC2.COMPLETE


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def load_items(role: str, items_dir: Path | None = None, unseal=None) -> dict:
    """{id: row} of 'L_S', 'L_E', 'L_S+L_E' (both files, each verified) or 'L_T' (unseal record required)."""
    from rse.lcb import items as IT
    out = {}
    for r in role.split("+"):
        rows = IT.load(r, items_dir, unseal=unseal if r == L.TEST_ROLE else None)
        dup = set(out) & set(rows)
        if dup:
            raise SystemExit(f"rse.lcb.score: {len(dup)} ids in two roles")
        out.update(rows)
    return out


def check_context(ids: list, role: str, cap: int, mock: bool, tokenizer_dir: str | None = None, tokenizer=None,
                  items: dict | None = None, unseal=None) -> dict:
    """rse.i2.score.check_context with the LCB items (prompt tokens + cap + BF_SLACK <= max_model_len; real: the
    checkpoint tokenizer and chat template with thinking on; mock: 512)."""
    worst = 0
    if mock:
        worst = 512
    else:
        items = items if items is not None else load_items(role, unseal=unseal)
        miss = [i for i in ids if i not in items]
        if miss:
            raise SystemExit(f"rse.lcb.score: {len(miss)} ids of role {role} have no item row (e.g. {miss[0]})")
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir or os.environ[C.TOKENIZER_ENV])
        for i in ids:
            txt = tokenizer.apply_chat_template(items[i]["messages"], tokenize=False, add_generation_prompt=True,
                                                enable_thinking=True)
            worst = max(worst, len(tokenizer(txt, add_special_tokens=False)["input_ids"]))
    need = worst + int(cap) + K.BF_SLACK
    if need > K.MAX_MODEL_LEN:
        raise SystemExit(f"rse.lcb.score: the longest prompt ({worst} tokens) + cap {cap} + {K.BF_SLACK} = {need} > "
                         f"max_model_len {K.MAX_MODEL_LEN}: refusing before any server starts")
    return {"max_prompt_tokens": worst, "cap": int(cap), "need": need, "max_model_len": K.MAX_MODEL_LEN,
            "mock_estimate": bool(mock)}


def build_jobs(specs: list, role: str, mock: bool, items: dict | None = None, unseal=None) -> list:
    """fw01.gen jobs; real: the role's LCB item rows, every id present (items injected by tests)."""
    from fw01 import gen as G
    if mock:
        return G.build_jobs(specs, mock=True)
    items = items if items is not None else load_items(role, unseal=unseal)
    miss = sorted({i for s in specs for i in s["ids"] if i not in items})
    if miss:
        raise SystemExit(f"rse.lcb.score: {len(miss)} ids of role {role} have no item row (e.g. {miss[0]})")
    return [G.Job(dict(s, mock=False), {i: items[i] for i in s["ids"]}) for s in specs]


DIFF_RANK = {"hard": 0, "medium": 1, "easy": 2}
# expected generated tokens per sample before any health sample exists (the order matters, not the scale): thinking
# length grows with difficulty; LeetCode (functional, short statements) runs shorter than AtCoder / Codeforces
DIFF_TOKENS = {"hard": 40000.0, "medium": 20000.0, "easy": 8000.0}
PLATFORM_FACTOR = {"leetcode": 0.8, "atcoder": 1.0, "codeforces": 1.1}
UNKNOWN_TOKENS = 20000.0


def prior_cost(ids: list, meta: dict | None = None) -> dict:
    """{id: expected tokens per sample} from difficulty x platform (meta: rse.lcb.sets.problems_meta rows; ids without
    metadata -- synthetic mock ids -- get UNKNOWN_TOKENS)."""
    meta = meta or {}
    out = {}
    for i in ids:
        m = meta.get(i)
        out[i] = UNKNOWN_TOKENS if m is None else \
            DIFF_TOKENS.get(m.get("difficulty"), UNKNOWN_TOKENS) * PLATFORM_FACTOR.get(m.get("platform"), 1.0)
    return out


def _meta_or_none(ids: list, mock: bool) -> dict:
    """problems_meta of the ids (L_T lines never parsed); the normalised file may be absent only in mock runs."""
    from rse.lcb import sets as SE
    try:
        return SE.problems_meta(ids)
    except SystemExit:
        if mock:
            return {}
        raise


def health_cost(run_dir: Path | None, ids: list) -> dict:
    """{id: mean n_tok of its health samples} for the ids the complete health stage holds (the measured prior of every
    later stage); {} when there is no complete health stage."""
    if run_dir is None:
        return {}
    hd = Path(run_dir) / "health"
    if not (hd / COMPLETE).exists():
        return {}
    from rse.lcb import health as H
    rec = SC2.records(hd, H.HEALTH_ADAPTER)
    want = set(ids)
    return {i: sum(float(s["n_tok"]) for _, s in ss) / len(ss) for i, ss in rec.samples.items() if i in want and ss}


def stage_cost(ids: list, run_dir: Path | None, label: str, mock: bool, meta_fn=None) -> tuple[dict, str]:
    """Expected tokens per sample of every id: the health stage's measured mean for later stages, else (the health
    stage itself, or ids it lacks) the difficulty x platform prior. meta_fn(ids): the metadata of an injected item
    source (default rse.lcb.sets.problems_meta)."""
    meas = {} if label == "health" else health_cost(run_dir, ids)
    rest = [i for i in ids if i not in meas]
    pri = prior_cost(rest, ((meta_fn(rest) if meta_fn is not None else _meta_or_none(rest, mock))
                            if len(meas) < len(ids) else {}))
    src = "health mean n_tok" if meas and not pri else ("difficulty x platform prior" if not meas else
                                                         "health mean n_tok + prior for the rest")
    return dict(pri, **meas), src


def shard_of(ids: list, n_rep: int, cost: dict | None = None) -> dict:
    """Static item -> replica layout balanced by expected work: greedy longest-processing-time (items by expected
    tokens descending, ties by sha256('lcbshard|' + id); each to the replica with the least expected work so far,
    ties the lowest index). Every adapter's item i stays on one replica (within-replica comparison with the
    contemporaneous zero adapters; resume continues each job dir on its own replica), so the balance is static: a
    shared work queue across replicas would move a job dir's items between servers. cost None: every id the same
    (= round robin in sha256 order)."""
    cost = cost or {}
    order = sorted(ids, key=lambda i: (-float(cost.get(i, 1.0)), hashlib.sha256(f"lcbshard|{i}".encode()).hexdigest()))
    load = [0.0] * n_rep
    cnt = [0] * n_rep
    out = {}
    for i in order:
        k = min(range(n_rep), key=lambda r: (load[r], cnt[r], r))
        out[i] = k
        load[k] += float(cost.get(i, 1.0))
        cnt[k] += 1
    return out


def frozen_shards(out: Path, ids: list, n_rep: int, gpu_ids: list, cost: dict | None = None,
                  cost_source: str | None = None) -> dict:
    """rse.i2.score.frozen_shards with the expected-work layout (shard_of); same file and refusal rules; the cost
    prior's hash is recorded and compared on resume (a complete health stage never changes, so neither does it)."""
    p = out / "shards.json"
    want = {"n_replicas": n_rep, "ids_sha256": _sha(sorted(ids)), "shard": shard_of(ids, n_rep, cost)}
    if p.exists():
        rec = json.loads(p.read_text())
        if {k: rec.get(k) for k in want} != want:
            raise SystemExit(f"{p}: frozen for another item list / replica count / layout")
        if rec.get("gpus") is not None and rec["gpus"] != gpu_ids:
            raise SystemExit(f"{p}: frozen for the ordered GPUs {rec['gpus']}, this launch has {gpu_ids}")
        return rec
    exp = {}
    for i, k in want["shard"].items():
        exp[str(k)] = exp.get(str(k), 0.0) + float((cost or {}).get(i, 1.0))
    rec = dict(want, gpus=gpu_ids, layout="expected-work LPT (rse.lcb.score.shard_of)", cost_source=cost_source,
               cost_sha256=_sha({i: round(float(v), 1) for i, v in (cost or {}).items()}),
               expected_tokens_per_sample_by_replica={k: round(v) for k, v in sorted(exp.items())},
               created=time.strftime("%F %T"))
    p.write_text(json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------- serving probe (vLLM /metrics)
PROBE_NAME = "metrics_probe.jsonl"
_METRICS = {"running": ("vllm:num_requests_running",), "waiting": ("vllm:num_requests_waiting",),
            "kv_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
            "preemptions": ("vllm:num_preemptions_total", "vllm:num_preemptions"),
            "gen_tokens": ("vllm:generation_tokens_total", "vllm:generation_tokens")}


def parse_metrics(text: str) -> dict:
    """The probe's fields from a Prometheus text exposition (sums over label sets; the first name of each tuple that
    is present wins), plus the KV pool size from vllm:cache_config_info (num_gpu_blocks x block_size)."""
    import re
    rx = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)')
    lx = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')
    vals: dict = {}
    pool = None
    for line in text.splitlines():
        mm = rx.match(line)
        if not mm:
            continue
        name, labels, v = mm.group(1), mm.group(2) or "", mm.group(3)
        try:
            x = float(v)
        except ValueError:
            continue
        vals[name] = vals.get(name, 0.0) + x
        if name == "vllm:cache_config_info":
            kv = dict(lx.findall(labels))
            try:
                pool = int(float(kv["num_gpu_blocks"])) * int(float(kv["block_size"]))
            except (KeyError, ValueError):
                pass
    out = {}
    for k, names in _METRICS.items():
        for n in names:
            if n in vals:
                out[k] = vals[n]
                break
    if pool:
        out["kv_capacity_tokens"] = pool
    return out


async def probe_loop(eps: list, out: Path, stop, interval: float) -> int:
    """Scrape every endpoint's /metrics every `interval` s until `stop` (asyncio.Event) is set; one line per (replica,
    sample) appended to <stage>/metrics_probe.jsonl. Descriptive only: nothing reads it to decide anything, a failed
    scrape is skipped. Returns the number of lines written."""
    import httpx
    n = 0
    async with httpx.AsyncClient(trust_env=False, timeout=10.0) as cl:
        while True:
            ts = time.time()
            rows = []
            for k, e in enumerate(eps):
                try:
                    r = await cl.get(e.base + "/metrics")
                    row = parse_metrics(r.text)
                except Exception:  # noqa: BLE001
                    continue
                rows.append(dict(row, replica=k, ts=round(ts, 1), interval_s=interval))
            if rows:
                with open(Path(out) / PROBE_NAME, "a") as f:
                    for row in rows:
                        f.write(json.dumps(row) + "\n")
                n += len(rows)
            try:
                await asyncio.wait_for(stop.wait(), interval)
                return n
            except asyncio.TimeoutError:
                pass


def load_probe(stage: Path) -> list:
    p = Path(stage) / PROBE_NAME
    out = []
    if p.exists():
        for x in p.read_text().splitlines():
            try:
                out.append(json.loads(x))
            except json.JSONDecodeError:
                continue
    return out


def _q(xs: list, p: float):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def summarize_probe(rows: list, concurrency: int | None, max_num_seqs: int | None = None) -> dict:
    """Per-stage readout of the probe: running / waiting sequences, KV usage (mean, p95, max), preemptions (counter
    increase per replica, summed), generated tokens / s per replica, the KV pool, and the recommendation for the
    evaluation stages (recommend_concurrency). 'steady' = samples of the first 80% of each replica's window (the
    drain at the end of a stage has fewer requests than the client cap)."""
    mx = int(max_num_seqs or L.SERVING["max_num_seqs"])
    out = {"samples": len(rows), "max_num_seqs": mx, "concurrency": concurrency,
           "interval_s": rows[0].get("interval_s") if rows else None}
    if not rows:
        return dict(out, recommendation=None, note="no probe samples (mock run, or /metrics unreachable)")
    by = {}
    for r in rows:
        by.setdefault(r.get("replica"), []).append(r)
    run, wait, kv, steady, pre, tps, pool = [], [], [], [], 0.0, [], []
    for k, rs in by.items():
        rs = sorted(rs, key=lambda r: r["ts"])
        t0, t1 = rs[0]["ts"], rs[-1]["ts"]
        for r in rs:
            if "running" in r:
                run.append(r["running"])
                if t1 == t0 or r["ts"] <= t0 + 0.8 * (t1 - t0):
                    steady.append(r["running"])
            if "waiting" in r:
                wait.append(r["waiting"])
            if "kv_usage" in r:
                kv.append(r["kv_usage"])
            if r.get("kv_capacity_tokens"):
                pool.append(r["kv_capacity_tokens"])
        pc = [r["preemptions"] for r in rs if "preemptions" in r]
        if len(pc) >= 2:
            pre += max(0.0, pc[-1] - pc[0])
        gt = [(r["ts"], r["gen_tokens"]) for r in rs if "gen_tokens" in r]
        if len(gt) >= 2 and gt[-1][0] > gt[0][0]:
            tps.append((gt[-1][1] - gt[0][1]) / (gt[-1][0] - gt[0][0]))
    mean = (lambda xs: round(sum(xs) / len(xs), 3) if xs else None)
    out.update(replicas=len(by), running_mean=mean(run), running_steady=_q(steady, 0.5), waiting_mean=mean(wait),
               kv_usage_mean=mean(kv), kv_usage_p95=_q(kv, 0.95), kv_usage_max=max(kv) if kv else None,
               preemptions=int(pre), tokens_per_s=round(sum(tps) / len(tps), 1) if tps else None,
               kv_capacity_tokens=min(pool) if pool else None)
    out["recommendation"] = recommend_concurrency(out, concurrency, mx)
    return out


def recommend_concurrency(p: dict, concurrency: int | None, max_num_seqs: int = 128, block_n: int = L.BLOCK_N) -> dict:
    """Requests per replica for the evaluation stages from the health probe. Lower when vLLM preempted or the KV pool
    ran >= 95% full (scale by 0.8 / KV p95, at most x0.75 after any preemption). Raise when the steady running count
    stays below 85% of --max-num-seqs with an empty queue and KV p95 < 75%: the n = 2 siblings leave slots idle, so
    target max_num_seqs / (running per request), but keep the projected KV p95 <= 85% (KV ~ running sequences);
    never raise without a KV-usage reading. Else keep. Result-neutral (batching only). max_num_seqs is the server
    flag (fixed at 128 for every stage: it is part of the run lock's runtime key, so it cannot follow a per-stage
    concurrency; the client's requests x n bound the running sequences below it on a small card)."""
    c = int(concurrency or 0)
    if not c or p.get("running_steady") is None:
        return {"value": c or None, "action": "keep", "why": "no running-sequence samples"}
    kvp = p.get("kv_usage_p95")
    run = float(p["running_steady"])
    if (p.get("preemptions") or 0) > 0 or (kvp is not None and kvp >= 0.95):
        f = 0.8 / kvp if kvp else 0.75
        if (p.get("preemptions") or 0) > 0:
            f = min(f, 0.75)
        v = max(4, int(c * f) // 4 * 4)
        return {"value": v, "action": "lower", "why": f"{p.get('preemptions')} preemptions, KV p95 {kvp}"}
    if kvp is None or kvp <= 0:
        # no (usable) KV-usage reading -- a 0.0 p95 with sequences running is a metrics quirk, not an empty pool: a
        # raise would be bounded by --max-num-seqs alone (up to ~2.5x the requests), which an 80 GB card's KV pool
        # cannot hold; keep the measured-safe value
        what = "no KV usage samples" if kvp is None else f"KV p95 {kvp} (not a usable reading)"
        return {"value": c, "action": "keep", "why": f"steady {run:g} of {max_num_seqs} running, {what} "
                "(no raise without a KV reading)"}
    if run < 0.85 * max_num_seqs and (p.get("waiting_mean") or 0) < 1 and kvp < 0.75:
        per_req = max(run / c, 1.0)
        target = min(math.ceil(max_num_seqs / per_req), int(run * 0.85 / kvp / per_req))
        v = max(c, min(target, block_n * max_num_seqs) // 8 * 8)
        if v > c:
            return {"value": v, "action": "raise", "why": f"steady {run:g} of {max_num_seqs} sequences running at {c} "
                    f"requests ({per_req:.2f} per request), queue empty, KV p95 {kvp}"}
    return {"value": c, "action": "keep", "why": f"steady {run:g} of {max_num_seqs} running, KV p95 {kvp}"}


def default_gpus() -> list:
    return [int(x) for x in (os.environ.get("RSE_GPUS") or "0,1,2,3,4,5,6,7").split(",") if x.strip()]


def find_run_dir(stage_dir: Path) -> Path:
    from rse import runlock as RL
    p = Path(stage_dir).resolve()
    for q in [p.parent] + list(p.parent.parents):
        if (q / RL.NAME).exists():
            return q
    raise SystemExit(f"rse.lcb.score: no run_lock.json above {stage_dir} (python -I rse/lcb/cli.py prepare)")


def with_blocks(adapters: list, blocks_by_adapter: dict | None) -> list:
    """adapters with 'blocks' (and 'samples' = len(blocks) * BLOCK_N) from blocks_by_adapter."""
    out = []
    for a in adapters:
        a = dict(a)
        if blocks_by_adapter and a["name"] in blocks_by_adapter:
            a["blocks"] = [int(b) for b in blocks_by_adapter[a["name"]]]
        if a.get("blocks") is None:
            raise SystemExit(f"rse.lcb.score: adapter {a['name']} has no seed blocks")
        a.setdefault("samples", len(a["blocks"]) * L.BLOCK_N)
        out.append(a)
    return out


def check_lcb_seed_rules(adapters: list, label: str, role: str, selection: dict | None) -> None:
    """Every L_E stage other than the health check (whose samples ARE the selection samples) starts at
    COMPARISON_FIRST_BLOCK and declares the selection blocks."""
    if label == "health":
        return
    if "L_E" in role.split("+"):
        low = [a["name"] for a in adapters if min(a["blocks"]) < L.COMPARISON_FIRST_BLOCK]
        if low:
            raise SystemExit(f"rse.lcb.score: {low} use seed blocks below {L.COMPARISON_FIRST_BLOCK} on L_E (the "
                             "selection blocks of the hard set)")
        if selection is None:
            raise SystemExit("rse.lcb.score: a comparison stage on L_E must pass selection=rse.lcb.config.SELECTION")


def run_concurrency(lk: dict, label: str) -> int:
    """Requests per replica of a stage: the run lock's lcb_concurrency_eval for the evaluation stages when recorded
    (rse/lcb/cli.py set-eval-concurrency), else lcb_concurrency (prepare). Each stage records its value in stage.json."""
    from rse.lcb import health as H
    if label in H.EVAL_LABELS and lk.get("lcb_concurrency_eval"):
        return int(lk["lcb_concurrency_eval"])
    return int(lk["core"].get("lcb_concurrency") or L.DEFAULT_CONCURRENCY)


def job_grader(gid: dict) -> str:
    """The grader identity a fw01.gen job lock records (a resume under another grader or sandbox image is refused)."""
    return "lcb:" + "|".join(f"{k}={gid.get(k)}" for k in ("version", "backend", "timeout_s", "grade_py_sha256",
                                                           "testing_util_sha256", "image_id") if k in gid)


def run(stage_dir, *, label: str, role: str, ids: list, adapters: list, cap: int, blocks_by_adapter: dict | None,
        mock: bool, keep_tokens: bool = False, gpus: list | None = None, selection: dict | None = None,
        run_dir: Path | None = None, guard_calib: Path | None = None, unseal=None, concurrency: int | None = None,
        timeout: float = 6 * 3600, lock_fn=None, concurrency_fn=None, source=None,
        model_path: str | Path | None = None, max_lora_rank: int = 64, max_loras: int | None = None) -> dict:
    """Score `adapters` on `ids` of `role` at `cap` (stage record = score_meta.json content; score_complete.json when
    complete). adapters: rse.i2.score.run's rows ({name, kind 'zero' | 'candidate', path, art_digest, edit, status,
    paired_with, mock_skill}); blocks_by_adapter {name: [blocks]} sets their seed blocks. selection: the seed scheme
    of the hard set's selection samples (rse.lcb.config.SELECTION) for comparison stages on L_E; the health stage
    (label 'health') passes None. gpus default: $RSE_GPUS or 0..7. lock_fn(run_dir, mock): the run-lock check of the
    calling pipeline (default rse.lcb.health.lock(run_dir, mock, require_gate=False)); concurrency_fn(lock, label):
    the requests per replica the run lock gives this stage (default run_concurrency). Both are injected by rse.b32,
    whose run lock is not an iter-2 v3 LCB lock; the defaults leave this pipeline unchanged. source: an item source
    other than LiveCodeBench graded by the same LCB grader code (rse.b32: the TACO-Verified construction role T_S), an
    object with .dataset (the stage's dataset tag), .load_items(role) -> {id: row}, .make_grader(out) -> LcbGrader
    (its own tests index and tests dir) and .meta(ids, mock) -> {id: {difficulty, platform}}; None = LiveCodeBench
    (load_items, rse.lcb.grade.make_grader with the LCB tests index). One stage has exactly one source.
    model_path / max_lora_rank / max_loras: as rse.i2.score.run (served base checkpoint, default M_0; vLLM LoRA
    limits, defaults 64 / K.MAX_LORAS; spec keys added only for non-default arguments; rows carry 'tau_cap')."""
    from fw01 import gen as G
    from rse import degen as DEG
    from rse import grading as GR
    from rse import runlock as RL
    from rse import score as SC
    from rse.lcb import grade as LG
    out = Path(stage_dir)
    gpus = list(gpus) if gpus is not None else default_gpus()
    run_dir = Path(run_dir) if run_dir is not None else find_run_dir(out)
    guard_calib = Path(guard_calib) if guard_calib is not None else run_dir / "guard" / "calibration_v3.json"
    backend = C.gdn_backend()
    cal = DEG.load_calibration(guard_calib)
    if lock_fn is None:
        from rse.lcb import health as H
        H.lock(run_dir, mock, require_gate=False)    # the stage steps calling this checked the health gate
    else:
        lock_fn(run_dir, mock)
    lock = RL.verify(run_dir, mock=bool(mock), backend=backend, guard_calibration=cal["hash"])
    DEG.require_state(guard_calib.parent, run_dir)
    want_c = (concurrency_fn or run_concurrency)(lock, label)
    if concurrency is not None and int(concurrency) != want_c:
        raise SystemExit(f"rse.lcb.score: concurrency {concurrency} per replica, the run lock gives {want_c} for "
                         f"stage label {label!r} (lcb_concurrency / lcb_concurrency_eval)")
    concurrency = want_c
    if not mock:                                     # before any server: the card prepare sized the concurrency for
        bad = L.card_mismatch(lock.get("lcb_serving_plan"), L.gpu_total_gib(gpus))
        if bad:
            raise SystemExit(f"rse.lcb.score: {bad}")
    n_rep = len(gpus)
    adapters = with_blocks(adapters, blocks_by_adapter)
    names = [a["name"] for a in adapters]
    if len(set(names)) != len(names):
        raise SystemExit(f"rse.lcb.score: duplicate adapter names {names}")
    check_lcb_seed_rules(adapters, label, role, selection)
    bl = SC2.check_seed_plan(adapters, selection)
    adapters = [dict(a, blocks=bl[a["name"]]) for a in adapters]
    dataset = L.DATASET if source is None else source.dataset
    if source is not None and any(r in tuple(L.ROLES) + (L.TEST_ROLE,) for r in role.split("+")):
        raise SystemExit(f"rse.lcb.score: role {role} is LiveCodeBench; an injected item source "
                         f"({source.dataset}) never grades it")
    src_items = None
    if not mock and source is not None:
        src_items = source.load_items(role)
    grader = None
    if not mock:
        grader = LG.make_grader(False, out) if source is None else source.make_grader(out)
        grader.check_available()
    gid = grader.identity() if grader else {"backend": "mock (fw01.gen mock generation; nothing graded)"}
    if grader is not None and "lcb_grader_image_id" in lock["core"] \
            and gid.get("image_id") != lock["core"]["lcb_grader_image_id"]:
        raise SystemExit(f"rse.lcb.score: grader image {gid.get('image_id')} is not the run lock's "
                         f"{lock['core']['lcb_grader_image_id']} (the sandbox image changed since prepare)")
    spec = {"label": label, "role": role, "dataset": dataset, "ids_sha256": _sha(sorted(ids)), "n_items": len(ids),
            "cap": int(cap), "orig_caps": [], "bf_caps": [], "decoding": dict(C.DECODING), "seed": C.SEED,
            "block_n": K.BLOCK_N, "keep_tokens": bool(keep_tokens), "selection": selection,
            "concurrency_per_replica": concurrency, "adapters": [{k: a.get(k) for k in ("name", "kind", "samples", "art_digest", "blocks", "paired_with")}
                         for a in adapters],
            "run_lock_core_sha": lock["core_sha"], "guard_calibration": cal["hash"], "mock": bool(mock),
            "grader": {k: gid.get(k) for k in ("version", "backend", "timeout_s", "grade_py_sha256",
                                                "testing_util_sha256", "image_id", "procs", "limits", "image")
                       if k in gid}}
    n_loras = int(max_loras) if max_loras is not None else K.MAX_LORAS
    spec.update(SC2.nondefault_spec(G.model_fingerprint(Path(model_path), mock) if model_path is not None else None,
                                    max_lora_rank, max_loras))
    srec = SC2.stage_record(out, spec)
    gpu_ids = SC.gpu_identity(gpus, mock)
    if (out / COMPLETE).exists():
        SC2.verify_complete(out)
        print(json.dumps({"complete": True, "stage": str(out)}))
        return {"complete": True, "errors": 0, "skipped_complete": True}
    cost, cost_src = stage_cost(ids, run_dir, label, mock,
                                meta_fn=None if source is None else (lambda x: source.meta(x, mock)))
    sh = frozen_shards(out, ids, n_rep, gpu_ids, cost, cost_src)
    shard = sh["shard"]
    by_shard = {k: [i for i in ids if shard[i] == k] for k in range(n_rep)}
    ctx = check_context(ids, role, cap, mock, unseal=unseal, items=src_items)
    n_served = SC2.served_count(adapters)
    if n_served > n_loras:
        raise SystemExit(f"rse.lcb.score: {n_served} served adapters per replica > --max-loras {n_loras}")
    rows = [{"name": a["name"], "status": a.get("status", "ok"), "path": a.get("path"), "art_digest": a.get("art_digest"),
             "edit": a.get("edit") or {}, "kind": a["kind"], "paired_with": a.get("paired_with"),
             "tau_cap": a.get("tau_cap")}
            for a in adapters if a["kind"] != "zero"]
    if model_path is not None:
        model_path = Path(model_path)
    elif not mock:
        from rsicore.config import resolve_model
        model_path = Path(resolve_model(C.MODEL))
    SC.settle_stale(out, False)
    attempt = hashlib.sha256(f"{out}|{time.time()}|{os.getpid()}".encode()).hexdigest()[:12]
    SC._append_ledger(out, {"type": "open", "attempt": attempt, "started": time.strftime("%F %T"),
                            "started_ts": time.time(), "gpus": n_rep, "mock": bool(mock),
                            "trajectories_before": SC2.n_traj(out)})
    t0 = time.time()
    srvs, errs, stalled, restore = [], [], None, None
    n_before = SC2.n_traj(out)
    phase = {}
    prog = None if mock else SC.Progress()
    usable, guard_replica, cand = {}, {}, list(rows)
    try:
        zname = next((a["name"] for a in adapters if a["kind"] == "zero"), None)

        def prepare():
            ads = SC.export(rows, out, model_path, mock, 0)
            for a in adapters:
                if a["kind"] == "zero":
                    ads[a["name"]] = ads[SC.DRIFT]
            dep = SC.freeze_deployed(out, {n: DEG.deployed_digest(x, mock, None) for n, x in ads.items()})
            return ads, dep, G.model_fingerprint(model_path, mock)
        if mock:
            ads, dep, fp = prepare()
            from rse.reference import mock_runtime
            rt = mock_runtime()
        else:
            from concurrent.futures import ThreadPoolExecutor

            from fw01.score import start_servers
            ex = ThreadPoolExecutor(max_workers=1)
            fut = ex.submit(prepare)
            try:
                srvs = start_servers(model_path, gpus, out, max_loras=n_loras, max_rank=int(max_lora_rank),
                                     extra=C.profile().server_args())
            finally:
                ex.shutdown(wait=True)
            ads, dep, fp = fut.result()
            load = SC2.served_names(adapters, ads) + [SC.TINY]

            def one(k):
                for n in load:
                    srvs[k].load_lora(n, Path(ads[n]))
            with ThreadPoolExecutor(max_workers=n_rep) as ex2:
                futs = [ex2.submit(one, k) for k in range(n_rep)]
            for f in futs:
                f.result()
            rt = G.runtime_identity(srvs, mock)
        RL.add(run_dir, "runtime", RL.runtime_key(rt, mock))
        phase["setup"] = time.time() - t0
        guard_replica = {r["name"]: n % n_rep for n, r in enumerate(sorted(cand, key=lambda r: r["name"]))}
        grows = [{"name": r["name"], "buildable": r["status"] == "ok" and r["name"] in ads,
                  "replica": guard_replica[r["name"]], "digest": dep.get(r["name"])} for r in cand]
        controls = [{"name": n, "buildable": True, "replica": k, "digest": dep.get(n), "control": True}
                    for k in range(n_rep) for n in ([zname] if zname else []) + [SC.TINY]]
        guards = asyncio.run(DEG.check(srvs, grows + controls, out, cal, mock))
        bad_ctl = [f"{c['name']}@{c['replica']}" for c in controls
                   if (guards.get(DEG.guard_key(c)) or {}).get("reject") or not guards.get(DEG.guard_key(c))]
        if bad_ctl:
            raise SystemExit(f"rse.lcb.score: guard controls rejected: {bad_ctl}; stop (no candidate is scored)")
        for r in cand:
            g = guards.get(DEG.guard_key({"name": r["name"], "replica": guard_replica[r["name"]]})) or {}
            ok = r["status"] == "ok" and r["name"] in ads and bool(g) and not g.get("reject")
            usable[r["name"]] = ok
            r["guard"] = {k: g.get(k) for k in ("n_bad", "n_stable", "reject", "calibration")} if g else None
            if r["status"] == "ok" and not ok:
                r["status"] = "degenerate" if g.get("reject") else r.get("status")
        phase["guard"] = time.time() - t0 - phase["setup"]
        base = {"dataset": dataset, "cap": int(cap), "seed": C.SEED, "orig_caps": [], "bf": [],
                "decoding": dict(C.DECODING), "block_n": K.BLOCK_N, "runtime": rt, "keep_tokens": bool(keep_tokens),
                # fw01.gen: the job lock carries the LCB grader (not the math grader), no answer-region readout of
                # truncated samples at the cap (T is decided by finish / n_tok), longest expected items first
                "grader": job_grader(gid), "cap_readout": False,
                "priority": {i: round(float(cost.get(i, 0.0)), 1) for i in ids}}
        specs = SC2.job_specs(adapters, usable, by_shard, base, out, label, mock, dep, fp)
        if not mock:
            restore = LG.install(G, grader)
        jobs = build_jobs(specs, role, mock, unseal=unseal, items=src_items)
        eps = [G.Endpoint(s.endpoint, concurrency) for s in srvs]
        t_gen = time.time()
        try:
            async def gen_then_close():
                stop, ptask = None, None
                iv = float(os.environ.get(L.PROBE_ENV) or L.PROBE_S)
                if not mock and iv > 0:
                    stop = asyncio.Event()
                    ptask = asyncio.ensure_future(probe_loop(eps, out, stop, iv))
                try:
                    return await SC.supervised(jobs, eps, timeout,
                                               float(os.environ.get(SC.NO_PROGRESS_ENV, SC.NO_PROGRESS_S)),
                                               float(os.environ.get(SC.DEADLINE_ENV, SC.DEADLINE_S)), mock, prog)
                finally:
                    if ptask is not None:
                        stop.set()
                        try:
                            await asyncio.wait_for(ptask, 30)
                        except Exception:  # noqa: BLE001 - descriptive only
                            ptask.cancel()
                    if grader is not None:
                        await grader.aclose()          # grading workers stopped inside their event loop
            errs = asyncio.run(gen_then_close())
        except SC.Stalled as e:
            stalled = str(e)
            errs = [{"error": stalled}]
        finally:
            phase["generation"] = time.time() - t_gen
    finally:
        gstats = dict(getattr(restore, "stats", {}) or {})
        if restore is not None:
            restore()
        if srvs:
            from rsicore.servers import stop_servers
            stop_servers(srvs)
        secs = time.time() - t0
        SC._append_ledger(out, {"type": "close", "attempt": attempt, "finished": time.strftime("%F %T"),
                                "seconds": round(secs, 1), "gpus": n_rep, "gpu_hours": round(secs * n_rep / 3600, 4),
                                "new_trajectories": max(0, SC2.n_traj(out) - n_before), "mock": bool(mock),
                                "errors": len(errs), "stalled": stalled,
                                "descriptive": SC.phase_record(phase, prog, srvs),
                                "grading": dict(gstats, cpu_s=round(grader.cpu_s, 1) if grader else 0.0,
                                                calls=grader.n_calls if grader else 0,
                                                executed=grader.n_executed if grader else 0,
                                                cache_hits=grader.n_cache_hits if grader else 0,
                                                faults=grader.n_faults if grader else 0,
                                                procs=grader.procs if grader else 0),
                                "concurrency_per_replica": concurrency,
                                "probe": summarize_probe([r for r in load_probe(out) if r.get("ts", 0) >= t0],
                                                         concurrency)})
    meta = {"label": label, "role": role, "dataset": dataset, "cap": int(cap), "n_items": len(ids),
            "errors": len(errs), "stalled": stalled, "mock": bool(mock), "context": ctx,
            "throughput": SC.ledger_state(out), "usable": usable, "status": {r["name"]: r["status"] for r in cand},
            "guard": {r["name"]: r.get("guard") for r in cand}, "guard_replica": guard_replica,
            "gdn_prefill_backend": backend, "max_loras": n_loras, "served_per_replica": n_served,
            "gpu_identity": gpu_ids, "blocks": bl, "stage_spec_sha256": srec["spec_sha256"], "grader": gid}
    if not mock:
        meta["grading"] = {"faults": GR.resolve(out), "this_pass": gstats}
    (out / "score_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    if not errs:
        try:
            SC2.write_complete(out, adapters, usable, ids, n_rep)
        except SystemExit as e:
            meta["errors"] = 1
            meta["incomplete"] = str(e)[:2000]
            (out / "score_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: meta.get(k) for k in ("label", "n_items", "errors", "stalled")}))
    return meta


def records(stage_dir, adapter_name: str, stage_tag: str | None = None):
    """rse.i2.outcomes.Records of one adapter of a complete stage (all its shards): per item, per sample finish,
    n_tok, correct, j (seed = sample_seed(stage seed, j, block_n)). = rse.i2.score.records."""
    return SC2.records(Path(stage_dir), adapter_name, stage_tag)


verify_complete = SC2.verify_complete
