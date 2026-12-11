#!/usr/bin/env python
"""Unified evaluation client for OpenAI-compatible endpoints (vLLM incl. multi-LoRA).

Example:
  eval/.venv/bin/python -I eval/run_eval.py --task gsm8k --pool gate \
      --endpoint http://NODE:8000/v1 --model qwen3.8-27b-r0 [--lora math_lora_v3] \
      --out eval/results/r0_gate

  --task may be a comma-separated list; (2026-12-12) an item NAME:N sets that task's samples per item (as --n).
  --tasks-parallel runs them all at once on one client (else one after another, as before). --lora sends the LoRA name as the request `model`
  (vLLM multi-LoRA addressing); --model is still recorded. Results:
  <out>/<task>.jsonl (one record per unit/item, with per-sample raw outputs, parsed answers, scores)
  <out>/summary.json (accuracy, n, task-specific breakdowns, decoding config, provenance)
"""
import argparse
import asyncio
import importlib.metadata as md
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own package (works under python -I)

import yaml  # noqa: E402

from evallib.client import ChatClient, choice_view  # noqa: E402
from evallib.common import EVAL_DIR, load_items, strip_thinking  # noqa: E402
from evallib.summary import summarize, update_summary  # noqa: E402
from evallib.tasks import load_tasks  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="task name(s), comma-separated (see configs/tasks.yaml)")
    ap.add_argument("--pool", required=True, choices=["pool", "gate", "test", "search", "reserve"])
    ap.add_argument("--endpoint", required=True, help="e.g. http://host:8000/v1")
    ap.add_argument("--model", required=True, help="served base model name")
    ap.add_argument("--lora", default=None, help="served LoRA adapter name (vLLM --lora-modules name)")
    ap.add_argument("--out", default=None, help="run directory (default eval/results/<run_id>)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--config", default=str(EVAL_DIR / "configs" / "tasks.yaml"))
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--seed", type=int, default=None,
                    help="override the task/default sampling seed sent to the server (only sent when temperature > 0)")
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--top-k", type=int, help="top-k sampling (sent only when set and temperature > 0)")
    ap.add_argument("--n", type=int)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--thinking", choices=["on", "off"], default=None)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the endpoint key (optional)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--cache-tag", default="", help="extra cache key (use when a model name is reused)")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N items (sorted by id)")
    ap.add_argument("--ids-file", default=None, help="JSON list of item ids to restrict to")
    ap.add_argument("--no-sandbox", action="store_true", help="never launch the Docker code sandbox")
    ap.add_argument("--sandbox-parallel", type=int, default=4)
    ap.add_argument("--judge-endpoint", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--quiet", action="store_true")
    # 2026-12-12 (accuracy step speed-up; none of these changes a payload, seed or grader)
    ap.add_argument("--tasks-parallel", action="store_true",
                    help="all tasks of --task in flight together on one client; each graded when its last response is in")
    ap.add_argument("--max-inflight-seqs", type=int, default=None,
                    help="cap on sequences in flight (requests weighted by n): the server's engines x --max-num-seqs")
    ap.add_argument("--cache-owner", default=None,
                    help="config hash: the cache tag gets '|cfg=<hash>' (never reuses untagged / other configs' cache)")
    ap.add_argument("--adopt-cache", action="store_true",
                    help="with --cache-owner: reuse the untagged cache (only for the finished BF16 / Q_0 noise runs)")
    ap.add_argument("--fail-on-errors", action="store_true",
                    help="exit 3 when any generation request failed after its retries (outputs still written)")
    ap.add_argument("--timeout-retries", type=int, default=1,
                    help="retries after a read timeout (other retryable errors: --retries)")
    return ap.parse_args(argv)


def decoding_for(task_cfg, defaults, a):
    d = {k: task_cfg.get(k, defaults.get(k)) for k in
         ("temperature", "top_p", "top_k", "n", "max_tokens", "max_tokens_thinking", "thinking", "seed",
          "send_chat_template_kwargs")}
    if a.temperature is not None:
        d["temperature"] = a.temperature
    if a.seed is not None:
        d["seed"] = a.seed
    if a.top_p is not None:
        d["top_p"] = a.top_p
    if getattr(a, "top_k", None) is not None:
        d["top_k"] = a.top_k
    if a.n is not None:
        d["n"] = a.n
    if a.thinking is not None:
        d["thinking"] = a.thinking == "on"
    if a.max_tokens is not None:
        d["max_tokens"] = d["max_tokens_thinking"] = a.max_tokens
    d["effective_max_tokens"] = d["max_tokens_thinking"] if d["thinking"] else d["max_tokens"]
    return d


def build_payload(req, dec, served_name):
    p = {"model": served_name, "messages": req["messages"], "temperature": dec["temperature"],
         "top_p": dec["top_p"], "max_tokens": dec["effective_max_tokens"], "n": dec["n"]}
    if dec["temperature"] > 0 and dec.get("seed") is not None:
        p["seed"] = dec["seed"]
    if dec["temperature"] > 0 and dec.get("top_k") is not None:   # vLLM extra sampling parameter
        p["top_k"] = int(dec["top_k"])
    if req.get("tools"):
        p["tools"] = req["tools"]
        p["tool_choice"] = "auto"
    if dec.get("send_chat_template_kwargs", True):
        p["chat_template_kwargs"] = {"enable_thinking": bool(dec["thinking"])}
    return p


def run_judge(task, records, items_by_id, jcfg, a, out_dir):
    """Optional judge pass for mt_bench / alpaca_eval."""
    from evallib.graders import judge as J
    endpoint = a.judge_endpoint or jcfg.get("endpoint")
    if not endpoint:
        return {"judge": "skipped (no --judge-endpoint); scores are null"}
    model = a.judge_model or jcfg["model"]
    jc = ChatClient(endpoint, concurrency=a.concurrency, api_key_env=jcfg.get("api_key_env"),
                    use_cache=not a.no_cache, cache_tag="judge")
    payloads, slots = [], []
    if task.cfg["grader"] == "mt_bench_judge":
        by_item = {}
        for r in records:
            by_item.setdefault(r["id"], {})[r["unit_id"]] = r
        for iid, units in by_item.items():
            ans = [strip_thinking(units[u]["raw_output"] or "") for u in ("turn1", "turn2")]
            for t, msgs in enumerate(J.mt_bench_judge_messages(items_by_id[iid], ans)):
                payloads.append({"model": model, "messages": msgs, "temperature": jcfg["temperature"],
                                 "max_tokens": jcfg["max_tokens"]})
                slots.append(units["turn1" if t == 0 else "turn2"])
        resps = asyncio.run(jc.run_all(payloads, progress=not a.quiet))
        for r, resp in zip(slots, resps):
            ch = choice_view(resp)
            rating = J.parse_rating(ch[0]["content"]) if ch else None
            r["score"], r["sample_scores"], r["status"] = rating, [rating], "judged" if rating is not None else "judge_failed"
            r["judge_output"] = ch[0]["content"] if ch else resp.get("_error")
    else:
        flags = []
        for r in records:
            msgs, model_is_m = J.alpaca_judge_messages(items_by_id[r["id"]], strip_thinking(r["raw_output"] or ""))
            payloads.append({"model": model, "messages": msgs, "temperature": 1.0, "max_tokens": 1,
                             "logprobs": True, "top_logprobs": 5})
            slots.append(r)
            flags.append(model_is_m)
        resps = asyncio.run(jc.run_all(payloads, progress=not a.quiet))
        for r, resp, f in zip(slots, resps, flags):
            ch = choice_view(resp)
            p = J.alpaca_preference(ch[0], resp, f) if ch else None
            r["score"], r["sample_scores"], r["status"] = p, [p], "judged" if p is not None else "judge_failed"
    return {"judge": {"endpoint": endpoint, "model": model, "client_stats": jc.stats}}


def task_list(spec, default_n):
    """(2026-12-12) --task items: NAME or NAME:N (N = samples per item for that task, as --n; NAME alone: --n)."""
    out = []
    for x in [t.strip() for t in spec.split(",") if t.strip()]:
        name, _, n = x.partition(":")
        out.append((name, int(n) if n else default_n))
    return out


def usage_of(resps, t_start, t_end):
    """(2026-12-12) tokens and timing of one task's generation (for run_accuracy.sh estimate): sums of the server's
    usage fields over the responses (cached responses included: they keep their usage), responses truncated at
    max_tokens, mean request latency of the fresh responses, start / end wall clock."""
    pt = ct = nlen = nseq = ncached = nfresh = nerr = 0
    lat = []
    for r in resps:
        if "_error" in r:
            nerr += 1
            continue
        if r.get("_cached"):
            ncached += 1
        else:
            nfresh += 1
        u = r.get("usage") or {}
        pt += int(u.get("prompt_tokens") or 0)
        ct += int(u.get("completion_tokens") or 0)
        for ch in r.get("choices", []):
            nseq += 1
            nlen += ch.get("finish_reason") == "length"
        if "_latency_s" in r and not r.get("_cached"):
            lat.append(r["_latency_s"])
    return {"prompt_tokens": pt, "completion_tokens": ct, "sequences": nseq, "finish_length": nlen,
            "requests_fresh": nfresh, "requests_cached": ncached, "requests_failed": nerr,
            "mean_latency_s": round(sum(lat) / len(lat), 1) if lat else None,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_end))}


def main(argv=None):
    a = parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    tasks = load_tasks(cfg)
    run_id = a.run_id or time.strftime("%Y%m%d-%H%M%S") + f"_{(a.lora or a.model).replace('/', '_')}"
    out_dir = Path(a.out) if a.out else EVAL_DIR / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    served = a.lora or a.model
    ids = json.load(open(a.ids_file)) if a.ids_file else None
    cache_tag = a.cache_tag
    if a.cache_owner:      # 2026-12-12 (audit): an owner-tagged run never reuses untagged / other configs' generations
        from evallib.client import owner_tag
        cache_tag += owner_tag(a.cache_owner, a.adopt_cache)
        if a.adopt_cache:
            print(f"[cache] --adopt-cache: {served} reuses the untagged generation cache (owner {a.cache_owner})")

    preps = []
    for tname, n in task_list(a.task, a.n):
        if tname not in tasks:
            sys.exit(f"unknown task {tname}; available: {sorted(tasks)}")
        task = tasks[tname]
        allowed = task.cfg.get("allowed_pools")
        if allowed and a.pool not in allowed:
            sys.exit(f"task {tname} only supports pools {allowed}")
        items = sorted(load_items(task.dataset, a.pool, ids), key=lambda r: r["id"])
        if a.limit:
            items = items[: a.limit]
        if not items:
            print(f"[{tname}] no items in pool {a.pool}; skipping")
            continue
        ta = argparse.Namespace(**{**vars(a), "n": n})
        preps.append((tname, task, items, decoding_for(task.cfg, cfg["defaults"], ta)))

    def client():
        return ChatClient(a.endpoint, concurrency=a.concurrency, retries=a.retries, timeout=a.timeout,
                          api_key_env=a.api_key_env, use_cache=not a.no_cache, cache_tag=cache_tag,
                          max_inflight_seqs=a.max_inflight_seqs, timeout_retries=a.timeout_retries)

    if a.tasks_parallel and len(preps) > 1 and all(t.stages == 1 for _, t, _, _ in preps):
        # 2026-12-12: every task's requests in flight together on one client (one semaphore, one FIFO sequence cap),
        # queued in --task order (eval_tasks.sh: AIME first, the longest generations). (audit) Grading runs after
        # the event loop has ended (main thread, nothing stalls the requests); per task: generation_seconds = from
        # the common start to its last response (overlapping, NOT additive), usage.parallel_wall_seconds = the
        # whole generation, usage.requests_fresh / requests_cached its own counts (client_stats: shared). Payloads,
        # seeds and per-task outputs are those of the sequential path (same build_payload, records in item-id order).
        c = client()
        t0 = time.time()
        reqs = {}
        for tname, task, items, dec in preps:
            reqs[tname] = [(it["id"], uid, build_payload(req, dec, served))
                           for it in items for uid, req in task.units(it, 0, {})]
            if not a.quiet:
                print(f"[{tname}] pool={a.pool} items={len(items)} stage=0 requests={len(reqs[tname])} model={served} "
                      "(tasks in parallel)")
        res = asyncio.run(c.run_groups([(p[0], [x[2] for x in reqs[p[0]]]) for p in preps]))
        wall = time.time() - t0
        n_err = 0
        for tname, task, items, dec in preps:   # (audit) graded after the event loop ended, on the main thread
            resps, t_done = res[tname]
            outputs = {it["id"]: {} for it in items}
            errors = []
            for (iid, uid, _), resp in zip(reqs[tname], resps):
                if "_error" in resp:
                    errors.append({"id": iid, "unit": uid, "error": resp["_error"]})
                outputs[iid][uid] = choice_view(resp)
            n_err += len(errors)
            finish_task(a, cfg, task, tname, items, dec, outputs, errors, t_done, c, served, out_dir,
                        dict(usage_of(resps, t0, t0 + t_done), tasks_parallel=True,
                             parallel_wall_seconds=round(wall, 1), cache_tag=cache_tag))
        return fail_exit(a, n_err)

    n_err = 0
    for tname, task, items, dec in preps:
        c = client()
        t0 = time.time()
        outputs = {it["id"]: {} for it in items}
        errors = []
        allresps = []
        for stage in range(task.stages):
            reqs = []
            for it in items:
                for uid, req in task.units(it, stage, outputs[it["id"]]):
                    reqs.append((it["id"], uid, build_payload(req, dec, served)))
            if not a.quiet:
                print(f"[{tname}] pool={a.pool} items={len(items)} stage={stage} requests={len(reqs)} model={served}")
            resps = asyncio.run(c.run_all([p for _, _, p in reqs], progress=not a.quiet))
            allresps += resps
            for (iid, uid, _), resp in zip(reqs, resps):
                if "_error" in resp:
                    errors.append({"id": iid, "unit": uid, "error": resp["_error"]})
                outputs[iid][uid] = choice_view(resp)
        t1 = time.time()
        n_err += len(errors)
        finish_task(a, cfg, task, tname, items, dec, outputs, errors, t1 - t0, c, served, out_dir,
                    dict(usage_of(allresps, t0, t1), tasks_parallel=False, cache_tag=cache_tag))
    return fail_exit(a, n_err)


def fail_exit(a, n_err):
    """(2026-12-12, audit) --fail-on-errors: exit 3 when any request still failed after its retries. The outputs are
    written either way (n_generation_errors in summary.json), but such a result must not be used: a failed
    generation is recorded as score 0 by the graders (tasks.py make_record), i.e. it would count as a wrong answer.
    Only successful responses are cached, so a rerun re-sends exactly the failed requests."""
    if a.fail_on_errors and n_err:
        print(f"[run_eval] {n_err} request(s) failed after retries: exit 3 (--fail-on-errors); rerun to retry them",
              file=sys.stderr, flush=True)
        return 3
    return 0


def finish_task(a, cfg, task, tname, items, dec, outputs, errors, gen_s, client, served, out_dir, usage):
    """Grade one task's outputs, write <out>/<task>.jsonl and its summary.json entry (as before; 2026-12-12: split
    out of main() so the parallel path writes exactly what the sequential one does, plus 'usage')."""
    records = []
    for it in items:
        for r in task.grade(it, outputs[it["id"]]):
            g = task.cfg["grader"]
            if g in ("teval", "metatool", "apibank"):
                r["group"] = it["metadata"][{"teval": "subset", "metatool": "task", "apibank": "level"}[g]]
            records.append(r)

    extra = {}
    if task.cfg["grader"] in ("humanevalplus", "mbppplus", "livecodebench", "apps"):
        from evallib.graders import code as C
        C.write_samples(task.cfg["grader"], out_dir / "sandbox", records)
        per = None if a.no_sandbox else C.run_sandbox(task.cfg["grader"], out_dir / "sandbox", a.sandbox_parallel)
        if per is None:
            extra["sandbox"] = {"status": "PENDING (Docker unavailable or --no-sandbox)",
                                "command": C.pending_command(task.name, out_dir)}
            print(f"[{tname}] code execution PENDING. Run later:\n  {extra['sandbox']['command']}")
        else:
            key = (lambda r: r["id"].split("/", 1)[1]) if task.cfg["grader"] == "livecodebench" else (lambda r: r["id"])
            for r in records:
                res = per.get(key(r), [])
                r["sample_scores"] = [float(x["plus"]) for x in res]
                r["metrics"] = res
                r["score"] = sum(r["sample_scores"]) / len(res) if res else 0.0
                r["status"] = "ok"
            extra["sandbox"] = {"status": "done"}
        for r in records:
            r.pop("_codes", None)
    if task.cfg.get("optional_judge"):
        extra.update(run_judge(task, records, {it["id"]: it for it in items}, cfg["judge"], a, out_dir))

    with open(out_dir / f"{tname}.jsonl", "w") as f:
        for r in records:
            r["prompt_id"] = r["id"]
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    extra.update({
        "pool": a.pool, "model": a.model, "lora": a.lora, "served_model_name": served, "endpoint": a.endpoint,
        "decoding": dec, "generation_seconds": round(gen_s, 1), "client_stats": dict(client.stats),
        "n_generation_errors": len(errors), "generation_errors_sample": errors[:5],
        "limit": a.limit, "ids_file": a.ids_file, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "versions": {p: _ver(p) for p in ("math-verify", "bfcl-eval", "ifbench", "httpx")},
        "usage": usage,          # 2026-12-12: tokens, truncations, timing (client_stats: shared across parallel tasks)
    })
    summ = summarize(task, records, extra)
    update_summary(out_dir, tname, summ)
    acc = summ["accuracy"]
    print(f"[{tname}] accuracy={'NA' if acc is None else f'{acc:.4f}'} n={summ['n']} "
          f"pending={summ['n_pending']} errors={len(errors)} -> {out_dir / (tname + '.jsonl')}", flush=True)


def _ver(p):
    try:
        return md.version(p)
    except Exception:
        return None


if __name__ == "__main__":
    sys.exit(main())
