"""iter-2 scoring stage (research-plan/iter-2/plan.md §3.2, §3.3; §5 item 5): a set of adapters + zero adapters on a
frozen item list at one natural cap, every adapter loaded on EVERY replica and the items spread over the replicas
by item (shard k = the items dealt round robin in the order of SHA-256('i2shard|' + id); one job dir per adapter and
shard: <stage>/gen/<adapter>__s<k>). Every adapter's item i is generated on the same replica, so the comparison with
the contemporaneous zero adapters is within replica. Decoding, fw01.gen seed blocks of n = 2, guard v3 and the edit
caps are iter-1's; WHICH blocks each adapter uses is laid out by rse.i2.stage1 under the rules of rse.i2.config
(selection blocks never reused, zero adapters disjoint, candidate = its matched random = z0's blocks) and checked
here (check_seed_plan) before any server starts. The zero adapters of a stage are one served LoRA.

Reused from iter-1 (rse.score / rse.degen / rse.grading): PEFT export (and the over-cap-as-deployed rule), the zero
adapter and guard_tiny, server start, the guard check with controls on every replica, the supervised generation,
the hard-timeout grader with its fault log, the throughput ledger (open / close attempts, stale settlement).

    stage.json            what this stage scores: role, item list hash, cap, per adapter its blocks / digest / kind
    shards.json           frozen item -> replica (and the GPU identity); a resume on another layout is refused
    deployed_adapters.json, degeneracy_v3.jsonl, guard_controls.jsonl, throughput.jsonl, grading_faults.jsonl
    score_complete.json   only when every job holds exactly its items x samples, no unresolved grading fault
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

from rse import config as C
from rse.i2 import config as K

COMPLETE = "score_complete.json"


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def shard_of(ids: list, n_rep: int) -> dict:
    order = sorted(ids, key=lambda i: hashlib.sha256(f"i2shard|{i}".encode()).hexdigest())
    return {i: k % n_rep for k, i in enumerate(order)}


def job_name(adapter: str, k: int) -> str:
    return f"{adapter}__s{k}"


def blocks_of(n_samples: int, first: int = 0) -> list:
    if n_samples % K.BLOCK_N or n_samples <= 0:
        raise SystemExit(f"rse.i2.score: {n_samples} samples is not a positive multiple of the block size {K.BLOCK_N}")
    return list(range(first, first + n_samples // K.BLOCK_N))


def adapter_blocks(a: dict) -> list:
    """The seed blocks of an adapter: its explicit 'blocks' (rse.i2.stage1 lays them out) or blocks 0.. (legacy)."""
    b = [int(x) for x in a["blocks"]] if a.get("blocks") is not None else blocks_of(int(a["samples"]))
    if len(b) * K.BLOCK_N != int(a["samples"]) or len(set(b)) != len(b):
        raise SystemExit(f"rse.i2.score: {a['name']}: blocks {b} do not give {a['samples']} distinct samples")
    return b


def check_seed_plan(adapters: list, selection: dict | None) -> dict:
    """rse.i2.config seed rules, before any server starts: (1) no adapter uses a block of the stage's selection
    samples (same seed: the items are the hard set selected on them); (2) the zero adapters never share a block;
    (3) a matched random uses exactly its source candidate's blocks. Returns {name: blocks}."""
    bl = {a["name"]: adapter_blocks(a) for a in adapters}
    bad = []
    if selection:
        if int(selection["seed"]) != int(C.SEED) or int(selection["block_n"]) != K.BLOCK_N:
            bad.append(f"selection seed scheme {selection} is not this stage's (seed {C.SEED}, block_n {K.BLOCK_N})")
        sel = set(int(b) for b in selection["blocks"])
        for n, b in bl.items():
            if sel & set(b):
                bad.append(f"{n} uses selection block(s) {sorted(sel & set(b))}")
    zs = [a["name"] for a in adapters if a["kind"] == "zero"]
    for x in range(len(zs)):
        for y in range(x + 1, len(zs)):
            ov = set(bl[zs[x]]) & set(bl[zs[y]])
            if ov:
                bad.append(f"zero adapters {zs[x]} and {zs[y]} share block(s) {sorted(ov)}")
    for a in adapters:
        src = a.get("paired_with")
        if src and src in bl and bl[src] != bl[a["name"]]:
            bad.append(f"{a['name']} uses blocks {bl[a['name']]}, its source {src} {bl[src]} (must be equal)")
    if bad:
        raise SystemExit("rse.i2.score: seed plan refused:\n  - " + "\n  - ".join(bad))
    return bl


def check_context(ids: list, role: str, cap: int, mock: bool, tokenizer_dir: str | None = None, tokenizer=None,
                  items: dict | None = None) -> dict:
    """prompt tokens + cap + BF_SLACK <= max_model_len for every item (real: the checkpoint tokenizer and chat template
    with thinking on; mock: a fixed stand-in of 512 prompt tokens, no items are read). Refuses otherwise.
    tokenizer / items: injected by tests (real path with a stub tokenizer)."""
    from rse.i2 import sets2 as S2
    worst = 0
    if mock:
        worst = 512
    else:
        items = items if items is not None else S2.load_items(role)
        miss = [i for i in ids if i not in items]
        if miss:
            raise SystemExit(f"rse.i2.score: {len(miss)} ids of role {role} have no item row (e.g. {miss[0]})")
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir or os.environ[C.TOKENIZER_ENV])
        tok = tokenizer
        for i in ids:
            msgs = items[i]["messages"]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            worst = max(worst, len(tok(txt, add_special_tokens=False)["input_ids"]))
    need = worst + int(cap) + K.BF_SLACK
    if need > K.MAX_MODEL_LEN:
        raise SystemExit(f"rse.i2.score: the longest prompt ({worst} tokens) + cap {cap} + {K.BF_SLACK} = {need} > "
                         f"max_model_len {K.MAX_MODEL_LEN}: refusing before any server starts")
    return {"max_prompt_tokens": worst, "cap": int(cap), "need": need, "max_model_len": K.MAX_MODEL_LEN,
            "mock_estimate": bool(mock)}


def frozen_shards(out: Path, ids: list, n_rep: int, gpu_ids: list) -> dict:
    p = out / "shards.json"
    want = {"n_replicas": n_rep, "ids_sha256": _sha(sorted(ids)), "shard": shard_of(ids, n_rep)}
    if p.exists():
        rec = json.loads(p.read_text())
        if {k: rec.get(k) for k in want} != want:
            raise SystemExit(f"{p}: frozen for another item list / replica count (a trajectory file is never "
                             "continued on another replica)")
        if rec.get("gpus") is not None and rec["gpus"] != gpu_ids:
            raise SystemExit(f"{p}: frozen for the ordered GPUs {rec['gpus']}, this launch has {gpu_ids}")
        return rec
    rec = dict(want, gpus=gpu_ids, created=time.strftime("%F %T"))
    p.write_text(json.dumps(rec, indent=1))
    return rec


def stage_record(out: Path, spec: dict) -> dict:
    """stage.json: written on the first pass; a later pass with another spec is refused."""
    p = out / "stage.json"
    spec = json.loads(json.dumps(spec, default=str))
    if p.exists():
        old = json.loads(p.read_text())
        if old["spec_sha256"] != _sha(spec):
            diff = sorted(k for k in set(old["spec"]) | set(spec) if old["spec"].get(k) != spec.get(k))
            raise SystemExit(f"{p}: this stage was started with another spec (differs in {diff}); a stage is never "
                             "relabelled: use a new stage dir")
        return old
    rec = {"spec": spec, "spec_sha256": _sha(spec), "created": time.strftime("%F %T")}
    out.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))
    return rec


def _mock_skill(name: str, stage_label: str, default) -> float | None:
    """Mock only: RSE_I2_MOCK_SKILL='{"<stage label>": {"<adapter>": skill}}' (synthetic accuracy offset)."""
    v = os.environ.get("RSE_I2_MOCK_SKILL")
    if not v:
        return default
    d = json.loads(v).get(stage_label) or {}
    return float(d[name]) if name in d else default


def served_names(adapters: list, ads: dict) -> list:
    """LoRA names loaded on every replica: each exported candidate, and the zero adapter ONCE (under the first zero
    adapter's name; every zero-adapter job sends its requests there)."""
    cand = [a["name"] for a in adapters if a["kind"] != "zero" and a["name"] in ads]
    z = [a["name"] for a in adapters if a["kind"] == "zero"][:1]
    return cand + z


def served_count(adapters: list) -> int:
    """Served LoRA slots per replica at most: candidates + one zero adapter + guard_tiny."""
    return sum(1 for a in adapters if a["kind"] != "zero") + min(1, sum(1 for a in adapters if a["kind"] == "zero")) + 1


def job_specs(adapters: list, usable: dict, by_shard: dict, base: dict, out: Path, label: str, mock: bool, dep: dict,
              fp: str) -> list:
    """One fw01.gen job per (scored adapter, shard): its own seed blocks (adapter['blocks']), its own job dir. Served
    model: a candidate's own LoRA name; every zero adapter -> the one served zero LoRA. Mock: the served name is the
    WEIGHTS identity ('zero:<fingerprint>' or the deployed digest), so fw01.gen's mock stream depends on (item, sample
    seed, weights) exactly like a seeded vLLM request: two zero adapters given the same seeds would produce the same
    trajectories (impl-audit B2: the mock no longer hides a duplicated reference)."""
    zname = next((a["name"] for a in adapters if a["kind"] == "zero"), None)
    specs = []
    for a in adapters:
        if a["kind"] != "zero" and not usable.get(a["name"]):
            continue
        ident = f"zero:{fp}" if a["kind"] == "zero" else f"{dep.get(a['name'])}"
        served = zname if a["kind"] == "zero" else a["name"]
        ms = None
        if mock:
            served = f"mockw:{ident}"
            ms = _mock_skill(a["name"], label, 0.0 if a["kind"] == "zero" else a.get("mock_skill", 0.0))
        for k in sorted(by_shard):
            if not by_shard[k]:
                continue
            s = dict(base, model=served, tok_model="m0", label=a["name"], ids=by_shard[k],
                     out=str(Path(out) / "gen" / job_name(a["name"], k)), blocks=adapter_blocks(a), endpoints=[k],
                     identity=f"{ident}|shard={k}")
            if mock:
                s["mock_skill"] = ms
            specs.append(s)
    return specs


# ---------------------------------------------------------------- server reuse across adjacent stages (item 12b)
REUSE_ENV = "RSE_RCHAIN_REUSE_SERVERS"
_POOL: dict = {"depth": 0, "key": None, "srvs": None, "loaded": {}, "stage": None, "n_starts": 0}


class server_pool:
    """`with server_pool():` adjacent run() calls of the SAME checkpoint and server configuration keep one set of
    servers (gate H -> V, the joint fork gate, the final's selection -> H -> V -> stacked screen check). Each stage
    still writes its own record, verifies its deployed digests and runs its guard; any difference in checkpoint
    fingerprint, tokenizer, max rank, max LoRAs, server flags or ordered GPU identity, or a LoRA name already loaded
    with another deployed digest, restarts the servers. RSE_RCHAIN_REUSE_SERVERS=off: every stage starts its own."""

    def __enter__(self):
        self.on = os.environ.get(REUSE_ENV, "on") != "off"
        if os.environ.get(REUSE_ENV, "on") not in ("on", "off"):
            raise SystemExit(f"{REUSE_ENV} must be on or off")
        if self.on:
            _POOL["depth"] += 1
        return _POOL

    def __exit__(self, *exc):
        if self.on:
            _POOL["depth"] -= 1
            if _POOL["depth"] <= 0:
                _POOL["depth"] = 0
                release_pool()
        return False


def pool_active() -> bool:
    return _POOL["depth"] > 0


def release_pool() -> None:
    """Stop the pooled servers (also before anything else needs the GPUs, e.g. a guard calibration)."""
    srvs = _POOL.get("srvs")
    _POOL.update(key=None, srvs=None, loaded={}, stage=None)
    if srvs:
        from rsicore.servers import stop_servers
        stop_servers(srvs)


def pool_key(model_fp: str, gpu_ids: list, n_loras: int, max_rank: int, extra: list) -> dict:
    return {"model_fingerprint": model_fp, "tokenizer": os.environ.get("RSE_TOKENIZER_SHA"),
            "gpu_identity": [dict(g) for g in gpu_ids], "max_loras": int(n_loras), "max_lora_rank": int(max_rank),
            "server_args": [str(x) for x in extra]}


def reuse_decision(prev_key: dict | None, prev_loaded: dict, key: dict, want: dict) -> tuple[bool, str]:
    """(reuse?, reason). want / prev_loaded: {served LoRA name: deployed digest}."""
    if prev_key is None:
        return False, "no pooled servers"
    diff = sorted(k for k in key if key[k] != prev_key.get(k))
    if diff:
        return False, "differs in " + ", ".join(diff)
    clash = sorted(n for n in want if n in prev_loaded and prev_loaded[n] != want[n])
    if clash:
        return False, f"LoRA name(s) loaded with another deployed digest: {clash}"
    return True, "same checkpoint and server configuration"


def run(out: Path, *, label: str, role: str, ids: list, cap: int, adapters: list, gpus: list, mock: bool,
        guard_calib: Path, run_dir: Path, orig_caps: list | None = None, bf_caps: list | None = None,
        selection: dict | None = None, keep_tokens: bool = True, concurrency: int = 32,
        timeout: float = 6 * 3600, model_path: str | Path | None = None, max_lora_rank: int = 64,
        max_loras: int | None = None, priority: dict | None = None) -> dict:
    """priority: {item id: expected generated tokens} (item 12c): items are submitted longest-expected first within
    the fixed (adapter, shard) endpoints (fw01.gen's job priority; order only: the samples, seeds and the item ->
    shard map are unchanged); recorded as the stage's order policy.
    adapters: [{name, kind: 'zero' | 'candidate', samples, blocks (seed blocks; rse.i2.stage1 lays them out), path
    (raw LoRA / mock json; candidates), art_digest, edit (facts), status ('ok' | ...), paired_with}]. Zero adapters
    are never guard-rejected (they are guard controls); they are ONE served adapter (the zero LoRA, loaded once per
    replica under the first zero adapter's name) and differ only by their seed blocks. selection: the seed scheme of
    the hard set's selection samples ({seed, blocks, block_n}); no adapter may use those blocks. Returns the stage
    meta; writes score_complete.json when complete.
    model_path: the served base checkpoint (default None = resolve_model(C.MODEL), M_0; rse.rchain passes a merged
    M_g; mock: only feeds the mock model fingerprint). max_lora_rank / max_loras: vLLM --max-lora-rank / --max-loras
    (defaults 64 / K.MAX_LORAS). A row's optional 'tau_cap' replaces C.TAU in the PEFT export's served-norm check.
    The stage spec gains base_model_fingerprint / max_lora_rank / max_loras keys only for non-default arguments, so
    every existing stage.json (and its resume) is unchanged."""
    orig_caps = list(K.ORIG_CAPS if orig_caps is None else orig_caps)
    bf_caps = list(K.BF_CAPS if bf_caps is None else bf_caps)
    from fw01 import gen as G
    from rse import degen as DEG
    from rse import grading as GR
    from rse import runlock as RL
    from rse import score as SC
    out = Path(out)
    backend = C.gdn_backend()
    cal = DEG.load_calibration(Path(guard_calib))
    lock = RL.verify(run_dir, mock=bool(mock), backend=backend, guard_calibration=cal["hash"])
    DEG.require_state(Path(guard_calib).parent, run_dir)
    n_rep = len(gpus)
    names = [a["name"] for a in adapters]
    if len(set(names)) != len(names):
        raise SystemExit(f"rse.i2.score: duplicate adapter names {names}")
    if bf_caps and not keep_tokens:
        raise SystemExit("rse.i2.score: a BF pass needs the token ids (keep_tokens)")
    bl = check_seed_plan(adapters, selection)
    adapters = [dict(a, blocks=bl[a["name"]]) for a in adapters]
    n_loras = int(max_loras) if max_loras is not None else K.MAX_LORAS
    base_fp = None
    if model_path is not None:
        base_fp = G.model_fingerprint(Path(model_path), mock)
    spec = {"label": label, "role": role, "ids_sha256": _sha(sorted(ids)), "n_items": len(ids), "cap": int(cap),
            "orig_caps": list(orig_caps), "bf_caps": list(bf_caps), "decoding": dict(C.DECODING), "seed": C.SEED,
            "block_n": K.BLOCK_N, "keep_tokens": bool(keep_tokens), "selection": selection,
            "adapters": [{k: a.get(k) for k in ("name", "kind", "samples", "art_digest", "blocks", "paired_with")}
                         for a in adapters],
            "run_lock_core_sha": lock["core_sha"], "guard_calibration": cal["hash"], "mock": bool(mock)}
    spec.update(nondefault_spec(base_fp, max_lora_rank, max_loras))
    if priority:                         # item 12c: the order policy is part of the stage record (resume: same order)
        spec["order_policy"] = {"policy": "longest_expected_first", "priority_sha256": _sha(
            {i: round(float(priority.get(i, 0.0)), 1) for i in sorted(ids)})}
    srec = stage_record(out, spec)
    gpu_ids = SC.gpu_identity(gpus, mock)
    if (out / COMPLETE).exists():
        verify_complete(out)
        print(json.dumps({"complete": True, "stage": str(out)}))
        return {"complete": True, "errors": 0, "skipped_complete": True}
    sh = frozen_shards(out, ids, n_rep, gpu_ids)
    shard = sh["shard"]
    by_shard = {k: [i for i in ids if shard[i] == k] for k in range(n_rep)}
    ctx = check_context(ids, role, cap, mock)
    n_served = served_count(adapters)
    if n_served > n_loras:
        raise SystemExit(f"rse.i2.score: {n_served} served adapters (candidates + one zero + guard_tiny) per replica > "
                         f"--max-loras {n_loras}")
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
                            "trajectories_before": n_traj(out)})
    t0 = time.time()
    srvs, errs, stalled, restore = [], [], None, None
    n_before = n_traj(out)
    phase = {}
    pooled = pool_active()
    srv_rec = {"pooled": pooled}
    ok_exit = False
    prog = None if mock else SC.Progress()
    try:
        zname = next((a["name"] for a in adapters if a["kind"] == "zero"), None)

        def prepare():
            ads = SC.export(rows, out, model_path, mock, 0)
            for a in adapters:
                if a["kind"] == "zero":
                    ads[a["name"]] = ads[SC.DRIFT]
            dep = SC.freeze_deployed(out, {n: DEG.deployed_digest(x, mock, None) for n, x in ads.items()})
            return ads, dep, G.model_fingerprint(model_path, mock)
        extra = [] if mock else list(C.profile().server_args())
        if mock:
            ads, dep, fp = prepare()
            from rse.reference import mock_runtime
            rt = mock_runtime()
            if pooled:                     # the decision is recorded in mock too (no servers exist)
                key = pool_key(fp, gpu_ids, n_loras, int(max_lora_rank), extra)
                want = {n: dep.get(n) for n in served_names(adapters, ads) + [SC.TINY]}
                reuse, why = reuse_decision(_POOL["key"], _POOL["loaded"], key, want)
                srv_rec.update(reused=reuse, reason=why, previous_stage=_POOL["stage"] if reuse else None)
                _POOL.update(key=key, loaded=want, stage=str(out))
                _POOL["n_starts"] += 0 if reuse else 1
        elif pooled and _POOL["srvs"]:
            ads, dep, fp = prepare()
            key = pool_key(fp, gpu_ids, n_loras, int(max_lora_rank), extra)
            load = served_names(adapters, ads) + [SC.TINY]
            want = {n: dep.get(n) for n in load}
            reuse, why = reuse_decision(_POOL["key"], _POOL["loaded"], key, want)
            srv_rec.update(reused=reuse, reason=why, previous_stage=_POOL["stage"] if reuse else None)
            if reuse:
                srvs = _POOL["srvs"]
                drop = [n for n in _POOL["loaded"] if n not in want]
                new = [n for n in load if n not in _POOL["loaded"]]
                for s in srvs:
                    for n in drop:
                        s.unload_lora(n)
                    for n in new:
                        s.load_lora(n, Path(ads[n]))
                srv_rec.update(unloaded=drop, loaded=new, kept=[n for n in load if n in _POOL["loaded"]])
            else:
                release_pool()
                from fw01.score import start_servers
                srvs = start_servers(model_path, gpus, out, max_loras=n_loras, max_rank=int(max_lora_rank),
                                     extra=extra)
                for s in srvs:
                    for n in load:
                        s.load_lora(n, Path(ads[n]))
                _POOL["n_starts"] += 1
            _POOL.update(key=key, srvs=srvs, loaded=want, stage=str(out))
            rt = G.runtime_identity(srvs, mock)
        else:
            # the CPU export (PEFT dirs, norm checks) runs in a worker thread while the servers start, as in
            # rse.score (the --max-loras value is fixed, so the servers need none of its results)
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
            load = served_names(adapters, ads) + [SC.TINY]

            def one(k):
                for n in load:
                    srvs[k].load_lora(n, Path(ads[n]))
            with ThreadPoolExecutor(max_workers=n_rep) as ex2:
                futs = [ex2.submit(one, k) for k in range(n_rep)]
            for f in futs:
                f.result()
            rt = G.runtime_identity(srvs, mock)
            if pooled:
                _POOL.update(key=pool_key(fp, gpu_ids, n_loras, int(max_lora_rank), extra), srvs=srvs,
                             loaded={n: dep.get(n) for n in load}, stage=str(out))
                _POOL["n_starts"] += 1
                srv_rec.update(reused=False, reason="no pooled servers")
        RL.add(run_dir, "runtime", RL.runtime_key(rt, mock))
        phase["setup"] = time.time() - t0
        cand = [r for r in rows]
        guard_replica = {r["name"]: n % n_rep for n, r in enumerate(sorted(cand, key=lambda r: r["name"]))}
        grows = [{"name": r["name"], "buildable": r["status"] == "ok" and r["name"] in ads,
                  "replica": guard_replica[r["name"]], "digest": dep.get(r["name"])} for r in cand]
        controls = [{"name": n, "buildable": True, "replica": k, "digest": dep.get(n), "control": True}
                    for k in range(n_rep) for n in ([zname] if zname else []) + [SC.TINY]]
        guards = asyncio.run(DEG.check(srvs, grows + controls, out, cal, mock))
        bad_ctl = [f"{c['name']}@{c['replica']}" for c in controls
                   if (guards.get(DEG.guard_key(c)) or {}).get("reject") or not guards.get(DEG.guard_key(c))]
        if bad_ctl:
            raise SystemExit(f"rse.i2.score: guard controls rejected: {bad_ctl}; stop (no candidate is scored)")
        usable = {}
        for r in cand:
            g = guards.get(DEG.guard_key({"name": r["name"], "replica": guard_replica[r["name"]]})) or {}
            ok = r["status"] == "ok" and r["name"] in ads and bool(g) and not g.get("reject")
            usable[r["name"]] = ok
            r["guard"] = {k: g.get(k) for k in ("n_bad", "n_stable", "reject", "calibration")} if g else None
            if r["status"] == "ok" and not ok:
                r["status"] = "degenerate" if g.get("reject") else r.get("status")
        phase["guard"] = time.time() - t0 - phase["setup"]
        base = {"dataset": "simple_math_pool", "cap": int(cap), "seed": C.SEED, "orig_caps": list(orig_caps),
                "bf": list(bf_caps), "decoding": dict(C.DECODING), "block_n": K.BLOCK_N, "runtime": rt,
                "keep_tokens": bool(keep_tokens)}
        if priority:
            base["priority"] = {i: round(float(priority.get(i, 0.0)), 1) for i in ids}
        specs = job_specs(adapters, usable, by_shard, base, out, label, mock, dep, fp)
        if not mock:
            _, restore = GR.install(G, out / GR.FAULTS)
        jobs = _build_jobs(specs, role, mock)
        eps = [G.Endpoint(s.endpoint, concurrency) for s in srvs]
        t_gen = time.time()
        try:
            errs = asyncio.run(SC.supervised(jobs, eps, timeout, float(os.environ.get(SC.NO_PROGRESS_ENV, SC.NO_PROGRESS_S)),
                                             float(os.environ.get(SC.DEADLINE_ENV, SC.DEADLINE_S)), mock, prog))
        except SC.Stalled as e:
            stalled = str(e)
            errs = [{"error": stalled}]
        finally:
            phase["generation"] = time.time() - t_gen
        ok_exit = True
    finally:
        if restore is not None:
            restore()
        if srvs and not (pooled and ok_exit and _POOL.get("srvs") is srvs):
            from rsicore.servers import stop_servers
            stop_servers(srvs)
            if _POOL.get("srvs") is srvs:
                _POOL.update(key=None, srvs=None, loaded={}, stage=None)
        secs = time.time() - t0
        SC._append_ledger(out, {"type": "close", "attempt": attempt, "finished": time.strftime("%F %T"),
                                "seconds": round(secs, 1), "gpus": n_rep, "gpu_hours": round(secs * n_rep / 3600, 4),
                                "new_trajectories": max(0, n_traj(out) - n_before), "mock": bool(mock),
                                "errors": len(errs), "stalled": stalled, "servers": srv_rec,
                                "descriptive": SC.phase_record(phase, prog, srvs)})
    meta = {"label": label, "role": role, "cap": int(cap), "n_items": len(ids), "errors": len(errs),
            "stalled": stalled, "mock": bool(mock), "context": ctx, "throughput": SC.ledger_state(out),
            "usable": usable, "status": {r["name"]: r["status"] for r in cand},
            "guard": {r["name"]: r.get("guard") for r in cand}, "guard_replica": guard_replica,
            "gdn_prefill_backend": backend, "max_loras": n_loras, "served_per_replica": n_served,
            "gpu_identity": gpu_ids, "blocks": bl, "servers": srv_rec,
            "order_policy": ("longest expected first (priority = expected generated tokens per item)" if priority
                             else "seeded shuffle (fw01.gen)"),
            "stage_spec_sha256": srec["spec_sha256"]}
    if not mock:
        meta["grading"] = {"parser_exceptions": GR.parser_exceptions(out), "faults": GR.resolve(out)}
    (out / "score_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    if not errs:
        try:
            write_complete(out, adapters, usable, ids, n_rep)
        except SystemExit as e:
            meta["errors"] = 1
            meta["incomplete"] = str(e)[:2000]
            (out / "score_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: meta.get(k) for k in ("label", "n_items", "errors", "stalled")}))
    return meta


def nondefault_spec(base_fp: str | None, max_lora_rank: int, max_loras: int | None) -> dict:
    """The stage-spec keys of non-default serving arguments (rse.rchain): base_model_fingerprint when a model_path was
    given, max_lora_rank when != 64, max_loras when given and != K.MAX_LORAS. {} for the defaults (existing stage
    specs stay byte-identical)."""
    out = {}
    if base_fp is not None:
        out["base_model_fingerprint"] = base_fp
    if int(max_lora_rank) != 64:
        out["max_lora_rank"] = int(max_lora_rank)
    if max_loras is not None and int(max_loras) != K.MAX_LORAS:
        out["max_loras"] = int(max_loras)
    return out


def _build_jobs(specs: list, role: str, mock: bool, items: dict | None = None) -> list:
    """fw01.gen jobs; real: the role's item rows (rse.i2.sets2.load_items; items injected by tests), every id present."""
    from fw01 import gen as G
    if mock:
        return G.build_jobs(specs, mock=True)
    from rse.i2 import sets2 as S2
    items = items if items is not None else S2.load_items(role)
    miss = sorted({i for s in specs for i in s["ids"] if i not in items})
    if miss:
        raise SystemExit(f"rse.i2.score: {len(miss)} ids of role {role} have no item row (e.g. {miss[0]})")
    return [G.Job(dict(s, mock=False), {i: items[i] for i in s["ids"]}) for s in specs]


def n_traj(out: Path) -> int:
    from rse.readouts import load_records
    return sum(sum(len(v) for v in load_records(d).values()) for d in (Path(out) / "gen").glob("*") if d.is_dir()) \
        if (Path(out) / "gen").exists() else 0


def expected_jobs(adapters: list, usable: dict, n_rep: int, shard: dict) -> dict:
    """{job dir name: (items, want j list)} of every adapter that must be scored."""
    out = {}
    for a in adapters:
        if a["kind"] != "zero" and not usable.get(a["name"]):
            continue
        js = [K.BLOCK_N * b + c for b in adapter_blocks(a) for c in range(K.BLOCK_N)]
        for k in range(n_rep):
            its = sorted(i for i, s in shard.items() if s == k)
            if its:
                out[job_name(a["name"], k)] = (its, js)
    return out


def write_complete(out: Path, adapters: list, usable: dict, ids: list, n_rep: int) -> dict:
    from rse import grading as GR
    from rse import readouts as R
    GR.resolve(out)
    un = GR.unresolved(out)
    if un:
        raise SystemExit(f"{out}: {len(un)} unresolved grading fault unit(s)")
    shard = json.loads((out / "shards.json").read_text())["shard"]
    bad = []
    for jn, (its, js) in expected_jobs(adapters, usable, n_rep, shard).items():
        bad += R.check_records(R.load_records(out / "gen" / jn), its, js, jn)
    if bad:
        raise SystemExit(f"{out}: incomplete: " + "; ".join(bad[:5]))
    rec = {"finished": time.strftime("%F %T"), "stage_sha256": _sha_file(out / "stage.json"),
           "shards_sha256": _sha_file(out / "shards.json"), "usable": usable,
           "deployed_sha256": _sha_file(out / "deployed_adapters.json"),
           "records_sha256": {jn: _sha_file(out / "gen" / jn / "records.jsonl")
                              for jn in expected_jobs(adapters, usable, n_rep, shard)}}
    (out / COMPLETE).write_text(json.dumps(rec, indent=1))
    return rec


# item 12f: a complete stage is hashed once per read-only snapshot and process; its parsed records are reused.
# The snapshot = (path, size, mtime_ns, inode) of every file of the stage's top level and of its job dirs: any write
# (resume, a new grading fault, a replaced records file) changes it and forces a full re-verification.
_VERIFIED: dict = {}
_RECORDS: dict = {}


def _snapshot(out: Path) -> tuple:
    files = [p for p in Path(out).iterdir() if p.is_file()]
    gen = Path(out) / "gen"
    if gen.exists():
        files += [p for d in gen.iterdir() if d.is_dir() for p in d.iterdir() if p.is_file()]
    for sub in (Path(out) / "grading_faults",):
        if sub.exists():
            files += [p for p in sub.rglob("*") if p.is_file()]
    out_ = []
    for p in sorted(files):
        st = p.stat()
        out_.append((str(p), st.st_size, st.st_mtime_ns, st.st_ino))
    return tuple(out_)


def verify_complete(out: Path) -> dict:
    out = Path(out)
    p = out / COMPLETE
    if not p.exists():
        raise SystemExit(f"{out}: no {COMPLETE} (the stage is not complete; rerun its script to resume)")
    key = str(out.resolve())
    snap = _snapshot(out)
    hit = _VERIFIED.get(key)
    if hit is not None and hit[0] == snap:
        return hit[1]
    rec = _verify_complete(out, p)
    _VERIFIED[key] = (snap, rec)
    return rec


def _verify_complete(out: Path, p: Path) -> dict:
    rec = json.loads(p.read_text())
    bad = []
    for name, f in (("stage_sha256", "stage.json"), ("shards_sha256", "shards.json"),
                    ("deployed_sha256", "deployed_adapters.json")):
        if rec.get(name) != _sha_file(out / f):
            bad.append(f"{f} changed after completion")
    for jn, h in rec["records_sha256"].items():
        rp = out / "gen" / jn / "records.jsonl"
        if not rp.exists() or _sha_file(rp) != h:
            bad.append(f"{jn}: records changed after completion")
    from rse import grading as GR
    if GR.unresolved(out):
        bad.append("unresolved grading faults")
    if bad:
        raise SystemExit(f"rse.i2: stage {out} does not verify:\n  - " + "\n  - ".join(bad[:20]))
    return rec


def records(out: Path, adapter: str, stage_tag: str | None = None):
    """rse.i2.outcomes.Records of one adapter of a complete stage (all its shards)."""
    import copy

    from rse.i2 import outcomes as O
    rec = verify_complete(out)
    ck = (str(Path(out).resolve()), adapter, stage_tag)
    snap = _VERIFIED[str(Path(out).resolve())][0]
    hit = _RECORDS.get(ck)
    if hit is not None and hit[0] == snap:
        r = copy.copy(hit[1])
        r.samples = {k: list(v) for k, v in hit[1].samples.items()}
        return r
    st = json.loads((Path(out) / "stage.json").read_text())
    dirs = [Path(out) / "gen" / jn for jn in rec["records_sha256"] if jn.rsplit("__s", 1)[0] == adapter]
    if not dirs:
        raise SystemExit(f"rse.i2: {adapter} has no scored job in {out}")
    r = O.Records.from_job_dirs(stage_tag or f"{st['spec']['label']}:{st['spec_sha256'][:12]}", adapter, dirs,
                                source=adapter, seed=int(st["spec"]["seed"]),
                                block_n=int(st["spec"].get("block_n", K.BLOCK_N)))
    _RECORDS[ck] = (snap, r)
    out_r = copy.copy(r)
    out_r.samples = {k: list(v) for k, v in r.samples.items()}
    return out_r


def spec_adapter(out: Path, name: str) -> dict | None:
    """The stage spec's entry of one adapter (name, kind, samples, art_digest, blocks)."""
    st = json.loads((Path(out) / "stage.json").read_text())
    return next((a for a in st["spec"]["adapters"] if a["name"] == name), None)
