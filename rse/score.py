"""Offline scoring of iter-0 candidates (idea §2.1 / §2.4, plan §2.2 / §2.3 / §2.1 check 4-5).

    python -I rse/cli.py score --out SCORE_DIR --gpus 0,...,6 [--mock] [--label-topics]

One natural trajectory per sample at the wide cap (64k); the 16k reading is cut from the same trajectory (fw01.gen
records, ladder schema); BF-64k is materialised for samples still thinking at 63.5k and reported separately.
Thinking on, T 0.6 / top-p 0.95 / top-k 20, seed 42. Samples per problem: 2 for every candidate, random direction and
zero adapter = ONE seed block of n = 2 (fw01.gen block_n = 2: exactly two trajectories); parent base: 4 blocks of 2 =
8 samples (block 0 has the candidates' seeds).

Layout (7 replicas = 7 GPUs, TP 1, LoRA on): every candidate goes to ONE replica, its matched random direction to the
same replica; candidates are spread so each replica holds a balanced mix of arms (greedy by load over arm-interleaved
pairs); a zero adapter zero_r<k> runs on EVERY replica k (each candidate's reference = the zero adapter of its own
replica, same time block); the parent base (no adapter) runs on all replicas as the A/A check. All jobs of a stage
are submitted together, so the arms are interleaved in time on every GPU.
Unusable = status failed / over_cap (rse.collect) or rejected by the degeneracy guard (fw01.degeneracy): not scored,
counted as the zero edit by the analysis. Resumable: fw01.gen skips finished (item, block) pairs; exports / guards are
cached by adapter digest.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from rse import config as C

BASE_NAME = "m0"
ZERO = "zero_r{k}"
PARENT = "parent"


def _read(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def assign_replicas(rows: list[dict], n: int) -> dict:
    """{name: replica} for every row with status ok: units = (editor, its random partner); units ordered so the arms
    interleave, each unit to the least-loaded replica (ties -> lowest index). Deterministic."""
    ok = {r["name"]: r for r in rows if r["status"] == "ok"}
    units, by_arm = [], {}
    for r in rows:
        if r["status"] != "ok" or r["kind"] != "editor":
            continue
        partner = [x["name"] for x in rows if x.get("paired_with") == r["name"] and x["status"] == "ok"]
        by_arm.setdefault(r["arm"], []).append([r["name"]] + partner)
    arms = sorted(by_arm)
    while any(by_arm.values()):
        for a in arms:
            if by_arm[a]:
                units.append(by_arm[a].pop(0))
    load = [0] * n
    out = {}
    for u in units:
        k = min(range(n), key=lambda i: (load[i], i))
        for name in u:
            out[name] = k
        load[k] += len(u)
    for name in ok:
        if name not in out:                      # a random direction whose source is not ok cannot happen; keep safe
            k = min(range(n), key=lambda i: (load[i], i))
            out[name], load[k] = k, load[k] + 1
    return out


# ---------------------------------------------------------------- adapters
def zero_lora(model_path: Path):
    """A zero adapter (B = 0) on every layer's mlp.down_proj, rank 8: the current model through the LoRA decoding
    path (the reference of every candidate on its replica)."""
    import torch

    from lora_code.primitives.lora import LoRA
    from lora_code.primitives.weights import WeightStore
    st = WeightStore(model_path)
    g = torch.Generator().manual_seed(0)
    lo = LoRA(meta={"rse": "zero_adapter"})
    for m in [m for m in st.modules() if m.endswith("mlp.down_proj")]:
        out_f, in_f = st.shape(m)
        lo.add(m, torch.randn((8, in_f), generator=g) / in_f ** 0.5, torch.zeros((out_f, 8)))
    return lo, st


def export(rows: list[dict], out: Path, model_path: Path, mock: bool, n_rep: int) -> dict:
    """PEFT dirs for every ok row (+ the zero adapters); returns {name: adapter dir}."""
    ads = {}
    if mock:
        for r in rows:
            if r["status"] == "ok":
                ads[r["name"]] = str(out / "adapters" / r["name"])
        for k in range(n_rep):
            ads[ZERO.format(k=k)] = str(out / "adapters" / "zero")
        return ads
    from lora_code.primitives.lora import LoRA, save_peft
    zl, store = zero_lora(model_path)
    zd = out / "adapters" / "zero"
    if not (zd / "adapter_model.safetensors").exists():
        save_peft(zl, zd, store, base_model=str(model_path), dtype="bfloat16")
    for k in range(n_rep):
        ads[ZERO.format(k=k)] = str(zd)
    for r in rows:
        if r["status"] != "ok":
            continue
        d = out / "adapters" / r["name"]
        lo = LoRA.load_raw(Path(r["path"]))
        dig = lo.digest()
        if r.get("art_digest") and dig != r["art_digest"]:
            raise SystemExit(f"{r['name']}: {r['path']} digest {dig} != recorded {r['art_digest']}")
        stamp = d / "rse_digest.txt"
        if not stamp.exists() or stamp.read_text().strip() != dig:
            save_peft(lo, d, store, base_model=str(model_path), dtype="bfloat16", tau=C.TAU)
            stamp.write_text(dig)
        ads[r["name"]] = str(d)
    return ads


# ---------------------------------------------------------------- topic labels (E_a / P, M_0 offline)
TOPICS = ("algebra", "geometry", "number theory", "combinatorics")
TOPIC_PROMPT = ("Classify the following math problem into exactly one topic: algebra, geometry, number theory, "
                "combinatorics. Reply with the topic only.\n\nProblem:\n{problem}")


def parse_topic(text: str) -> str:
    t = (text or "").lower()
    hits = [x for x in TOPICS if x in t]
    return hits[0] if len(hits) == 1 else "unlabeled"


def mock_topic(item_id: str) -> str:
    import hashlib
    return TOPICS[int(hashlib.sha256(f"topic|{item_id}".encode()).hexdigest()[:6], 16) % 4]


def label_topics(ids: list[str], out_file: Path, endpoints: list[str] | None, mock: bool) -> dict:
    """{id: topic}, labelled once by M_0 (greedy, thinking off, 16 tokens) and cached in out_file. Only the labels are
    stored (the card counts topics; no problem text, answer or id reaches a card)."""
    have = _read(out_file, {}) or {}
    todo = [i for i in ids if i not in have]
    if todo and mock:
        have.update({i: mock_topic(i) for i in todo})
    elif todo:
        import httpx

        from fw01.gen import load_items
        items = load_items("simple_math_pool", todo)

        async def run():
            sem = asyncio.Semaphore(64)
            async with httpx.AsyncClient(timeout=600, trust_env=False) as cl:
                async def one(k, i):
                    body = {"model": BASE_NAME, "max_tokens": 16, "temperature": 0.0,
                            "messages": [{"role": "user", "content": TOPIC_PROMPT.format(problem=items[i]["prompt"])}],
                            "chat_template_kwargs": {"enable_thinking": False}}
                    async with sem:
                        r = await cl.post(endpoints[k % len(endpoints)].rstrip("/") + "/chat/completions", json=body)
                    r.raise_for_status()
                    have[i] = parse_topic(r.json()["choices"][0]["message"].get("content"))
                await asyncio.gather(*(one(k, i) for k, i in enumerate(todo)))
        asyncio.run(run())
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(have, indent=0, sort_keys=True))
    return have


# ---------------------------------------------------------------- run
def job_specs(rows, rep, ids, out: Path, n_rep: int, mock: bool, fp: str) -> list[dict]:
    tight, wide = C.caps()
    base = {"dataset": "simple_math_pool", "ids": ids, "cap": wide, "seed": C.SEED, "orig_caps": [tight, wide],
            "bf": [wide], "decoding": dict(C.DECODING), "block_n": 2}
    specs = [dict(base, model=BASE_NAME, label=PARENT, out=str(out / "gen" / PARENT),
                  blocks=list(range(C.PARENT_SAMPLES // 2)), identity=f"m0:{fp}", mock_skill=0.0 if mock else None)]
    for k in range(n_rep):
        z = ZERO.format(k=k)
        specs.append(dict(base, model=z, tok_model=BASE_NAME, label=z, out=str(out / "gen" / z), blocks=[0],
                          endpoints=[k], identity=f"zero:{fp}", mock_skill=0.0 if mock else None))
    for r in rows:
        if r.get("usable"):
            specs.append(dict(base, model=r["name"], tok_model=BASE_NAME, label=r["name"], out=str(out / "gen" / r["name"]),
                              blocks=[0], endpoints=[rep[r["name"]]], identity=r.get("art_digest"),
                              mock_skill=r.get("mock_skill") if mock else None))
    if not mock:
        for s in specs:
            s.pop("mock_skill", None)
    return specs


def run(out: Path, gpus: list[int], mock: bool, concurrency: int = 32, timeout: float = 4 * 3600,
        label_topics_flag: bool = False, only_guard: bool = False) -> dict:
    from fw01 import gen as G
    from fw01.score import _guards
    from rse import sets as SE
    cj = json.loads((out / "candidates.json").read_text())
    if bool(cj["mock"]) != bool(mock):
        raise SystemExit(f"{out}: collected mock={cj['mock']}, this launch mock={mock}")
    rows = cj["rows"]
    n_rep = len(gpus)
    ids = SE.role(cj["eval_set"])
    rep = assign_replicas(rows, n_rep)
    model_path = Path(cj["model_path"]) if cj.get("model_path") else None
    if not mock:
        from rsicore.config import resolve_model
        model_path = Path(resolve_model(str(model_path)))
    ads = export(rows, out, model_path, mock, n_rep)
    fp = G.model_fingerprint(model_path, mock)
    t0 = time.time()
    srvs = []
    errs = []
    try:
        if not mock:
            from fw01.score import start_servers
            per = [sum(1 for r in rows if rep.get(r["name"]) == k) + 1 for k in range(n_rep)]
            srvs = start_servers(model_path, gpus, out, max_loras=max(per), extra=C.profile().server_args())
            for name, k in rep.items():
                srvs[k].load_lora(name, Path(ads[name]))
            for k in range(n_rep):
                srvs[k].load_lora(ZERO.format(k=k), Path(ads[ZERO.format(k=k)]))
        grows = [{"name": r["name"], "buildable": r["status"] == "ok", "replica": rep.get(r["name"]),
                  "digest": r.get("art_digest") or f"mock:{r['name']}"} for r in rows]
        guards = asyncio.run(_guards(srvs, grows, out, mock))
        for r in rows:
            g = guards.get(r["name"]) or {}
            r["replica"] = rep.get(r["name"])
            r["usable"] = bool(r["status"] == "ok" and g and not g.get("reject"))
            if r["status"] == "ok" and not r["usable"]:
                r["status"] = "degenerate"
        if label_topics_flag:
            label_topics(ids, out / "topics.json", [s.endpoint for s in srvs] if srvs else None, mock)
        if not only_guard:
            specs = job_specs(rows, rep, ids, out, n_rep, mock, fp)
            rt = G.runtime_identity(srvs, mock)
            specs = [dict(s, runtime=rt) for s in specs]
            jobs = G.build_jobs(specs, mock=mock)
            eps = [G.Endpoint(s.endpoint, concurrency) for s in srvs]
            errs = asyncio.run(G.run_jobs(jobs, eps, timeout, mock=mock))
    finally:
        if srvs:
            from rsicore.servers import stop_servers
            stop_servers(srvs)
    secs = time.time() - t0
    n_traj = 0
    for d in (out / "gen").glob("*/records.jsonl") if (out / "gen").exists() else []:
        n_traj += sum(len(json.loads(x).get("samples", [])) for x in d.read_text().splitlines() if x.strip())
    gpu_h = secs * n_rep / 3600
    meta = {"finished": time.strftime("%F %T"), "seconds": round(secs, 1), "gpus": gpus, "gpu_hours": round(gpu_h, 3),
            "n_trajectories": n_traj, "gpu_h_per_trajectory": (gpu_h / n_traj) if n_traj and not mock else None,
            "eval_set": cj["eval_set"], "replicas": rep, "errors": len(errs), "mock": mock, "describe": C.describe(),
            "server_args": C.profile().server_args(), "usable": {r["name"]: r.get("usable") for r in rows}}
    (out / "score_meta.json").write_text(json.dumps(meta, indent=1))
    (out / "candidates.json").write_text(json.dumps(cj, indent=1, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("seconds", "gpu_hours", "n_trajectories", "errors")}))
    return meta
