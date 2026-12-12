"""Offline scoring of iter-1 candidates (idea §2.1 / §2.4; research-plan/iter-1 plan §2, §3.1, §4).

    python -I rse/cli.py score --out SCORE_DIR --gpus 0,...,6 --guard-calib OUT/guard/calibration_v3.json
                               (--reference ITER0_SCORE_DIR | --fresh-reference) [--mock] [--label-topics]

One natural trajectory per sample at the wide cap (64k); the 32k and 16k readings are prefixes of the same trajectory
(fw01.gen records); BF-64k is materialised for samples still thinking at 63.5k and reported separately. Thinking on,
T 0.6 / top-p 0.95 / top-k 20, seed 42; 2 samples per problem (ONE fw01.gen seed block of n = 2).

iter-1:
- reference = the pooled zero adapters of <score>/reference: imported from an iter-0 score dir with the full
  fingerprint check, bound to the run lock's source hashes (rse.reference; --reference), or generated here
  (--fresh-reference);
- one fresh zero adapter per stage (zero_drift, loaded on every replica, its items spread over all of them): the drift
  check; guard controls (zero_drift and a tiny random direction on EVERY replica, in the same guard batch as the
  candidates) must all pass or the stage stops (the guard only measures output degeneracy, and must not reject
  near-zero edits under the real batching);
- degeneracy guard v3 with the run's single calibration file (hash verified against the run lock); verdicts cached
  per (name, DEPLOYED adapter content digest, replica, calibration);
- a random direction is scored on its OWN guard result (C2);
- replicas (decision 3; audit round 2 B8): computed ONCE from the allocation before the guard. Every arm walks the
  SAME pre-registered replica order from its start (unit k of an arm -> order[k mod n]; units = editors sorted by name,
  each with its random partner), so both editor arms get the same quota on the same replicas (12 on 7: replicas
  order[0..4] get 2, order[5..6] get 1, for raw-native AND attr) and random-attr sits with its attr source. Persisted in
  replicas.json with the ORDERED physical GPU identity (index + UUID where nvidia-smi reports it) and the deployed
  adapter digests; a resume on another GPU count, order or identity, or with a changed deployed adapter, is refused.
  Written into every job lock (identity "<digest>|replica=k"); per-replica allocated / scored counts in score_meta;
- export (decision 11): an adapter whose served (bf16) norm exceeds the cap is recorded (status over_cap_deployed)
  and counted as the zero edit; the stage continues;
- items (decision 7): every job reads only its role's item file (rse.items), never the shared pool;
- grading (decision 18) in a hard-timeout subprocess (rse.grading): a grading fault is recorded separately and leaves
  the (item, block) to do; per-replica no-progress deadline and a stage deadline (finished blocks are kept);
- throughput (decision 10; audit round 2 B7): before any server starts a pass OPENS an attempt in throughput.jsonl
  ({"type": "open", attempt, start time, trajectories on disk}) and SETTLES it at the end ({"type": "close",
  seconds incl. server start, GPUs, NEW trajectories}); an attempt left open by a hard kill is settled by the next
  pass before it starts anything (end = the last file write in the score dir, marked estimated); a rerun of a
  complete stage starts nothing and adds nothing; the smoke throughput check refuses an open attempt or a missing
  ledger. A close line also carries a 'descriptive' field (phase_record: generation-only seconds, busy
  replica-seconds) that no rule reads;
- completion (decision 2): score_complete.json (records / candidates hashes, the scoring CONTRACT: reference kind,
  source and version, GPU count and identity, calibration, run lock) only when every job is complete, there are no
  errors and no UNRESOLVED grading fault (rse.grading.resolve settles a fault unit once its grading is complete);
  the completion fast path re-checks the contract of the current call and refuses a different one (a reference is
  re-run only through a NEW versioned score dir: --fresh-reference --reference-version TAG, recorded once in the
  run lock's reference_versions); rse.readouts.verify_score_dir checks it before cards and analysis.
Unusable = failed / over_cap / over_cap_deployed / source not built or rejected by the guard: not scored, the zero edit.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

from rse import config as C

BASE_NAME = "m0"
ZERO = "zero_r{k}"
PARENT = "parent"
DRIFT = C.DRIFT_ZERO
TINY = "guard_tiny"
NO_PROGRESS_ENV, DEADLINE_ENV = "RSE_NO_PROGRESS_S", "RSE_STAGE_DEADLINE_S"
NO_PROGRESS_S, DEADLINE_S = 2 * 3600, 48 * 3600
# --max-loras of EVERY rse scoring and guard-calibration server (efficiency, iter-1): one value, so a later launch can
# reuse the torch.compile cache of an earlier one (the cache key changes with the flag; the benefit is to be confirmed
# on the server). It covers the largest stage: E_b puts up to 6 candidates on a replica (12 per editor arm on 7
# replicas, random-attr with its source) + the 2 guard controls (zero_drift, guard_tiny) + 1 fresh zero adapter
# (--fresh-reference) = 9 (the value the old per-stage max(...) + 3 gave E_b). --max-loras is not part of the runtime
# identity (fw01.gen._VOLATILE_FLAGS / effective_args), so job locks, the run lock and the reference import are
# unaffected. A stage that would need more refuses before anything starts (lora_slots_needed / check_max_loras).
MAX_LORAS = 9


def _read(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def _sha_bytes(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def apply_guard(rows: list[dict], guards: dict, rep: dict | None = None) -> None:
    """Usable = built within the caps (status ok) and not rejected by the row's OWN guard verdict (C2: a random
    direction is never invalidated through its source). A built row rejected by the guard becomes 'degenerate'."""
    for r in rows:
        g = guards.get(r["name"]) or {}
        r["replica"] = (rep or {}).get(r["name"])
        r["guard"] = {k: g.get(k) for k in ("n_bad", "n_stable", "reject", "calibration")} if g else None
        r["usable"] = bool(r["status"] == "ok" and g and not g.get("reject"))
        if r["status"] == "ok" and not r["usable"]:
            r["status"] = "degenerate"


def assign_replicas(rows: list[dict], n: int, order: list[int] | None = None) -> dict:
    """{name: replica} for EVERY allocated row (outcome-independent, decision 3; audit round 2 B8): units = (editor,
    its random partner), sorted by editor name within arm; EVERY arm starts at the beginning of the same pre-registered
    replica order (unit k -> order[k mod n]), so the editor arms get equal quotas on the same replicas and an attr
    candidate and its random partner share a replica."""
    order = list(order if order is not None else range(n))
    if sorted(order) != list(range(n)):
        raise SystemExit(f"rse.score: replica order {order} is not a permutation of 0..{n - 1}")
    partner = {r["paired_with"]: r["name"] for r in rows if r.get("paired_with")}
    by_arm = {}
    for r in sorted((r for r in rows if r["kind"] == "editor"), key=lambda r: r["name"]):
        by_arm.setdefault(r["arm"], []).append([r["name"]] + ([partner[r["name"]]] if r["name"] in partner else []))
    out = {}
    for a in sorted(by_arm):
        for k, unit in enumerate(by_arm[a]):
            for name in unit:
                out[name] = order[k % n]
    for r in rows:                              # a random row always has its source (collect enforces the pairing)
        if r["name"] not in out:
            raise SystemExit(f"rse.score: {r['name']} has no allocated source for its replica")
    return out


def replica_counts(rows: list[dict], rep: dict, n: int, only_usable: bool = False) -> dict:
    out = {k: {} for k in range(n)}
    for r in rows:
        if only_usable and not r.get("usable"):
            continue
        k = rep.get(r["name"])
        if k is not None:
            out[k][r["arm"]] = out[k].get(r["arm"], 0) + 1
    return {str(k): v for k, v in out.items()}


def lora_slots_needed(rows: list[dict], rep: dict, n: int, fresh: bool) -> list[int]:
    """Adapters resident per replica, from the ALLOCATION (outcome-independent, an upper bound of what is loaded):
    every allocated row on that replica + zero_drift + guard_tiny (+ its fresh zero_r<k>)."""
    return [sum(1 for r in rows if rep.get(r["name"]) == k) + 2 + (1 if fresh else 0) for k in range(n)]


def check_max_loras(rows: list[dict], rep: dict, n: int, fresh: bool, max_loras: int = MAX_LORAS) -> list[int]:
    need = lora_slots_needed(rows, rep, n, fresh)
    if need and max(need) > max_loras:
        k = need.index(max(need))
        raise SystemExit(f"rse.score: replica {k} would hold {need[k]} adapters, above the fixed --max-loras "
                         f"{max_loras} (rse.score.MAX_LORAS); refusing before any server starts")
    return need


def gpu_identity(gpus: list[int], mock: bool) -> list[dict]:
    """The ordered physical GPUs of this launch: [{index, uuid}] (nvidia-smi; uuid None where it is not reported)."""
    if mock:
        return [{"index": int(g), "uuid": f"mock-gpu-{int(g)}"} for g in gpus]
    import subprocess
    uu = {}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=60)
        for line in r.stdout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit():
                uu[int(parts[0])] = parts[1]
    except (OSError, subprocess.SubprocessError):
        pass
    return [{"index": int(g), "uuid": uu.get(int(g))} for g in gpus]


def frozen_replicas(out: Path, cj: dict, n_rep: int, gpu_ids: list[dict] | None = None) -> dict:
    """replicas.json: computed once from the allocation (before any guard verdict), reused on resume; the ordered GPU
    identity is frozen with it and must be the same on every resume."""
    p = out / "replicas.json"
    alloc_sha = hashlib.sha256(json.dumps(cj.get("allocation") or {}, sort_keys=True).encode()).hexdigest()
    if p.exists():
        rec = json.loads(p.read_text())
        if rec.get("allocation_sha256") != alloc_sha:
            raise SystemExit(f"{p}: computed for another allocation; refusing to reassign replicas")
        if int(rec.get("n_replicas")) != int(n_rep):
            raise SystemExit(f"{p}: frozen for {rec.get('n_replicas')} replicas, this launch has {n_rep} GPUs "
                             "(a trajectory file is never continued on another replica)")
        if gpu_ids is not None and rec.get("gpus") is not None and rec["gpus"] != gpu_ids:
            raise SystemExit(f"{p}: frozen for the ordered GPUs {rec['gpus']}, this launch has {gpu_ids} (another "
                             "order or another physical GPU: a trajectory file is never continued elsewhere)")
        return rec
    order = list(range(n_rep))
    rep = assign_replicas(cj["rows"], n_rep, order)
    rec = {"n_replicas": n_rep, "allocation_sha256": alloc_sha, "replicas": rep, "replica_order": order,
           "gpus": gpu_ids, "per_replica_arm_counts_allocated": replica_counts(cj["rows"], rep, n_rep),
           "created": time.strftime("%F %T")}
    p.write_text(json.dumps(rec, indent=1))
    return rec


def freeze_deployed(out: Path, digests: dict) -> dict:
    """deployed_adapters.json: the deployed (exported PEFT) digest of every adapter of this score dir, frozen on the
    first pass; a resume whose adapter differs is refused."""
    p = out / "deployed_adapters.json"
    digests = {k: v for k, v in digests.items() if v is not None}
    if p.exists():
        old = json.loads(p.read_text())
        bad = sorted(k for k in set(old) & set(digests) if old[k] != digests[k])
        if bad:
            raise SystemExit(f"{p}: deployed adapter(s) {bad[:5]} differ from the first pass (refusing to continue "
                             "their trajectories)")
        new = dict(old, **{k: v for k, v in digests.items() if k not in old})
    else:
        new = digests
    p.write_text(json.dumps(new, indent=1, sort_keys=True))
    return new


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


def adapter_digest(d: Path) -> str:
    """Content digest of a deployed adapter dir (every file's bytes, sorted by name)."""
    h = hashlib.sha256()
    for f in sorted(x for x in Path(d).rglob("*") if x.is_file() and x.name != "rse_digest.txt"):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def row_tau(r: dict) -> float:
    """The served-norm cap of a row: its 'tau_cap' when given (rse.rchain's stacked final adapters), else C.TAU."""
    t = r.get("tau_cap")
    return float(t) if t is not None else C.TAU


def export(rows: list[dict], out: Path, model_path: Path, mock: bool, n_rep: int) -> dict:
    """PEFT dirs for every ok row, the zero adapter (zero_drift; zero_r<k> for a fresh reference) and the tiny guard
    control; returns {name: adapter dir}. A row whose served norm exceeds the cap becomes over_cap_deployed (the
    zero edit) and is recorded; the stage continues."""
    ads = {DRIFT: str(out / "adapters" / "zero"), TINY: str(out / "adapters" / TINY)}
    if mock:
        for name, body in ((DRIFT, {"rse": "zero"}), (TINY, {"rse": "tiny"})):
            d = Path(ads[name])
            d.mkdir(parents=True, exist_ok=True)
            (d / "adapter.json").write_text(json.dumps(body))
        for r in rows:
            if r["status"] == "ok":
                d = out / "adapters" / r["name"]
                d.mkdir(parents=True, exist_ok=True)
                (d / "adapter.json").write_text(json.dumps({"name": r["name"], "digest": r.get("art_digest")}))
                if float((r.get("edit") or {}).get("rel_max") or 0) > row_tau(r) * 1.01:
                    r.update(status="over_cap_deployed", export_error="served ||dW||/||W|| above the cap (mock)")
                    continue
                ads[r["name"]] = str(d)
        for k in range(n_rep):
            ads[ZERO.format(k=k)] = ads[DRIFT]
        pair_deployed(rows, ads)
        return ads
    from lora_code.primitives.lora import LoRA, save_peft

    from rse.degen import tiny_and_broken
    zl, store = zero_lora(model_path)
    zd = out / "adapters" / "zero"
    if not (zd / "adapter_model.safetensors").exists():
        save_peft(zl, zd, store, base_model=str(model_path), dtype="bfloat16")
    td = out / "adapters" / TINY
    if not (td / "adapter_model.safetensors").exists():
        tiny, _ = tiny_and_broken(store, seeds=(7,))
        save_peft(tiny[0], td, store, base_model=str(model_path), dtype="bfloat16")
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
        try:
            if not stamp.exists() or stamp.read_text().strip() != dig:
                save_peft(lo, d, store, base_model=str(model_path), dtype="bfloat16", tau=row_tau(r))
                stamp.write_text(dig)
        except ValueError as e:                # served-dtype cap / finiteness: this candidate only
            r.update(status="over_cap_deployed", export_error=str(e)[:300])
            continue
        ads[r["name"]] = str(d)
    pair_deployed(rows, ads)
    return ads


def adapter_plan(ads: dict, rep: dict, n_rep: int, fresh: bool) -> list[list[tuple[str, str]]]:
    """Per replica, the (name, adapter dir) loads in the order they were always issued: first the candidates placed
    on it (in the order of `ads`), then zero_drift, guard_tiny and (fresh reference) its zero_r<k>."""
    plan = [[] for _ in range(n_rep)]
    for name in ads:
        if name in rep:
            plan[rep[name]].append((name, ads[name]))
    for k in range(n_rep):
        plan[k] += [(DRIFT, ads[DRIFT]), (TINY, ads[TINY])]
        if fresh:
            plan[k].append((ZERO.format(k=k), ads[ZERO.format(k=k)]))
    return plan


def load_adapters(srvs, ads: dict, rep: dict, n_rep: int, fresh: bool) -> None:
    """Load every replica's adapters: replicas in parallel (independent server processes), the loads WITHIN one
    server sequential and in adapter_plan's fixed order. The first error is raised after every replica finished."""
    from concurrent.futures import ThreadPoolExecutor
    plan = adapter_plan(ads, rep, n_rep, fresh)

    def one(k):
        for name, d in plan[k]:
            srvs[k].load_lora(name, Path(d))
    with ThreadPoolExecutor(max_workers=max(1, n_rep)) as ex:
        futs = [ex.submit(one, k) for k in range(n_rep)]
    for f in futs:
        f.result()


def pair_deployed(rows: list[dict], ads: dict) -> None:
    """A random direction whose source is over its cap AS DEPLOYED is not scored either (same rule as a source over the
    cap at build: the pair counts as two zero edits; rse.collect matches the random direction from below the source's
    deployed norm, so a deployable source never loses its partner)."""
    src = {r["name"]: r for r in rows}
    for r in rows:
        s_ = src.get(r.get("paired_with") or "")
        if s_ is not None and s_["status"] == "over_cap_deployed" and r["status"] == "ok":
            r.update(status="source_over_cap_deployed",
                     not_built_reason="source exceeds the cap as deployed: the pair counts as two zero edits")
            ads.pop(r["name"], None)


# ---------------------------------------------------------------- topic labels (E_a / P, M_0 offline)
TOPICS = ("algebra", "geometry", "number theory", "combinatorics")
TOPIC_PROMPT = ("Classify the following math problem into exactly one topic: algebra, geometry, number theory, "
                "combinatorics. Reply with the topic only.\n\nProblem:\n{problem}")


def parse_topic(text: str) -> str:
    t = (text or "").lower()
    hits = [x for x in TOPICS if x in t]
    return hits[0] if len(hits) == 1 else "unlabeled"


def mock_topic(item_id: str) -> str:
    return TOPICS[int(hashlib.sha256(f"topic|{item_id}".encode()).hexdigest()[:6], 16) % 4]


def label_topics(ids: list[str], out_file: Path, endpoints: list[str] | None, mock: bool, role: str | None = None) -> dict:
    """{id: topic}, labelled once by M_0 (greedy, thinking off, 16 tokens) and cached in out_file. Only the labels are
    stored (the card counts topics; no problem text, answer or id reaches a card). Texts from the role's item file."""
    have = _read(out_file, {}) or {}
    todo = [i for i in ids if i not in have]
    if todo and mock:
        have.update({i: mock_topic(i) for i in todo})
    elif todo:
        import httpx

        from rse import items as IT
        items = IT.load(role)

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


# ---------------------------------------------------------------- jobs
def _mock_drift_skill() -> float:
    """Mock only: RSE_MOCK_DRIFT_SKILL shifts the fresh zero adapter's synthetic accuracy (tests of the drift stop)."""
    import os
    return float(os.environ.get("RSE_MOCK_DRIFT_SKILL") or 0.0)


def job_specs(rows, rep, ids, out: Path, n_rep: int, mock: bool, fp: str, fresh_reference: bool = False) -> list[dict]:
    tight, wide = C.caps()
    base = {"dataset": "simple_math_pool", "ids": ids, "cap": wide, "seed": C.SEED, "orig_caps": [tight, wide],
            "bf": [wide], "decoding": dict(C.DECODING), "block_n": 2}
    specs = [dict(base, model=DRIFT, tok_model=BASE_NAME, label=DRIFT, out=str(out / "gen" / DRIFT), blocks=[0],
                  endpoints=list(range(n_rep)), identity=f"zero:{fp}", mock_skill=_mock_drift_skill() if mock else None)]
    if fresh_reference:
        from rse.reference import MOCK_PARENT_MODEL
        specs.append(dict(base, model=MOCK_PARENT_MODEL if mock else BASE_NAME, tok_model=BASE_NAME, label=PARENT,
                          out=str(out / "reference" / "gen" / PARENT),
                          blocks=list(range(C.PARENT_SAMPLES // 2)), identity=f"m0:{fp}",
                          mock_skill=0.0 if mock else None))
        for k in range(C.REFERENCE_SOURCE_REPLICAS):
            z = ZERO.format(k=k)
            specs.append(dict(base, model=z, tok_model=BASE_NAME, label=z, out=str(out / "reference" / "gen" / z),
                              blocks=[0], endpoints=[k % n_rep], identity=f"zero:{fp}", mock_skill=0.0 if mock else None))
    for r in rows:
        if r.get("usable"):
            specs.append(dict(base, model=r["name"], tok_model=BASE_NAME, label=r["name"], out=str(out / "gen" / r["name"]),
                              blocks=[0], endpoints=[rep[r["name"]]],
                              identity=f"{r.get('art_digest')}|replica={rep[r['name']]}",
                              mock_skill=r.get("mock_skill") if mock else None))
    if not mock:
        for s in specs:
            s.pop("mock_skill", None)
    return specs


def build_jobs(specs: list[dict], role: str, mock: bool) -> list:
    """fw01.gen Jobs with the items of the role's own file (rse.items): the shared pool is never read here."""
    from fw01 import gen as G
    if mock:
        return G.build_jobs(specs, mock=True)
    from rse import items as IT
    items = IT.load(role)
    return [G.Job(dict(s, mock=False), {i: items[i] for i in s["ids"]}) for s in specs]


def n_samples(job) -> int:
    return sum(len((r or {}).get("samples", [])) for r in job.recs.values())


class Stalled(RuntimeError):
    pass


POLL_S = 30.0                                    # watchdog poll interval (seconds)


class Progress:
    """Per actual endpoint and phase (natural = /chat/completions, bf = /completions): requests in flight and the
    time of the last completed response or of the moment the endpoint became busy (audit round 2: a shared drift job
    on a healthy replica must not refresh a stuck one, and a stuck BF pass must be seen)."""

    def __init__(self):
        self.inflight, self.mark = {}, {}
        # descriptive only (throughput ledger; never read by the watchdog or any rule): per endpoint, any phase, the
        # wall seconds with at least one generation / BF request in flight
        self.busy_n, self.busy_since, self.busy_s = {}, {}, {}

    def busy_seconds(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        out = dict(self.busy_s)
        for u, n in self.busy_n.items():
            if n > 0:
                out[u] = out.get(u, 0.0) + (now - self.busy_since[u])
        return out

    @staticmethod
    def key(url: str):
        u = str(url).rstrip("/")
        if u.endswith("/chat/completions"):
            return u[: -len("/chat/completions")], "natural"
        if u.endswith("/completions"):
            return u[: -len("/completions")], "bf"
        return None

    def begin(self, url: str):
        k = self.key(url)
        if k is None:
            return None
        if not self.inflight.get(k):
            self.mark[k] = time.time()
        self.inflight[k] = self.inflight.get(k, 0) + 1
        u = k[0]
        if not self.busy_n.get(u):
            self.busy_since[u] = time.time()
        self.busy_n[u] = self.busy_n.get(u, 0) + 1
        return k

    def end(self, k, ok: bool):
        if k is None:
            return
        self.inflight[k] = max(0, self.inflight.get(k, 1) - 1)
        if ok:
            self.mark[k] = time.time()
        u = k[0]
        if self.busy_n.get(u):
            self.busy_n[u] -= 1
            if not self.busy_n[u]:
                self.busy_s[u] = self.busy_s.get(u, 0.0) + (time.time() - self.busy_since[u])

    def stalled(self, now: float, no_progress_s: float) -> list:
        return [k for k, n in self.inflight.items() if n > 0 and now - self.mark.get(k, now) > no_progress_s]


def install_progress(G, prog: Progress):
    """Wrap fw01.gen.post (every generation / BF request goes through it) to feed `prog`; returns restore()."""
    post0 = G.post

    async def post(client, url, body, *, timeout, **kw):
        k = prog.begin(url)
        ok = False
        try:
            r = await post0(client, url, body, timeout=timeout, **kw)
            ok = True
            return r
        finally:
            prog.end(k, ok)
    G.post = post

    def restore():
        G.post = post0
    return restore


async def supervised(jobs, eps, timeout: float, no_progress_s: float, deadline_s: float, mock: bool,
                     prog: Progress | None = None):
    """fw01.gen.run_jobs under a per-endpoint, per-phase no-progress deadline and a stage deadline (finished blocks
    are on disk already: gen_block appends every item when its block is done)."""
    from fw01 import gen as G
    if mock:
        return await G.run_jobs(jobs, eps, timeout, mock=True)
    prog = prog or Progress()
    restore = install_progress(G, prog)
    try:
        task = asyncio.create_task(G.run_jobs(jobs, eps, timeout, mock=False))
        t0 = time.time()
        while not task.done():
            await asyncio.wait({task}, timeout=POLL_S)
            now = time.time()
            bad = prog.stalled(now, no_progress_s)
            if bad:
                task.cancel()
                raise Stalled(f"endpoint {bad[0][0]} ({bad[0][1]} phase): requests in flight and no response for "
                              f"{no_progress_s:.0f}s (stopped; finished blocks kept)")
            if now - t0 > deadline_s:
                task.cancel()
                raise Stalled(f"stage deadline {deadline_s:.0f}s passed (stopped; finished blocks kept)")
        return task.result()
    finally:
        restore()


# ---------------------------------------------------------------- throughput ledger (attempts)
LEDGER = "throughput.jsonl"


def ledger_entries(out: Path) -> list[dict]:
    p = Path(out) / LEDGER
    if not p.exists():
        return []
    rows = []
    for x in p.read_text().splitlines():
        if x.strip():
            e = json.loads(x)
            e.setdefault("type", "close")             # round-1 lines: one settled pass each
            rows.append(e)
    return rows


def ledger_state(out: Path) -> dict:
    """{passes (settled), open: [attempt ids without a close], gpu_hours, new_trajectories, estimated}."""
    es = ledger_entries(out)
    opened = {e["attempt"]: e for e in es if e["type"] == "open"}
    closed = [e for e in es if e["type"] == "close"]
    shut = {e.get("attempt") for e in closed}
    return {"passes": len(closed), "open": sorted(a for a in opened if a not in shut),
            "gpu_hours": round(sum(float(e.get("gpu_hours") or 0) for e in closed), 6),
            "new_trajectories": int(sum(int(e.get("new_trajectories") or 0) for e in closed)),
            "estimated": sum(1 for e in closed if e.get("estimated")), "exists": (Path(out) / LEDGER).exists()}


def _append_ledger(out: Path, rec: dict) -> None:
    with open(Path(out) / LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


DESCRIPTIVE_NOTE = ("descriptive only, NOT used by the smoke throughput rule (which reads seconds / gpu_hours / "
                    "new_trajectories of this line, unchanged)")


def phase_record(phase: dict, prog: "Progress | None", srvs) -> dict:
    """The 'descriptive' field of a ledger close line: wall seconds per phase of the pass (setup = export + server
    start + adapter loads, guard, topics, jobs = job start-up, generation = the natural + BF generation run only) and,
    real runs, per replica the seconds with >= 1 generation / BF request in flight (busy replica-seconds). Never
    raises (it is written from the ledger's finally block)."""
    try:
        return _phase_record(phase, prog, srvs)
    except Exception as e:  # noqa: BLE001
        return {"note": DESCRIPTIVE_NOTE, "error": str(e)[:300]}


def _phase_record(phase: dict, prog, srvs) -> dict:
    busy = prog.busy_seconds() if prog is not None else None
    per = None
    if busy is not None:
        idx = {str(s.endpoint).rstrip("/"): k for k, s in enumerate(srvs or [])}
        per = {str(idx.get(u, u)): round(v, 1) for u, v in sorted(busy.items(), key=lambda x: str(idx.get(x[0], x[0])))}
    return {"note": DESCRIPTIVE_NOTE, "phase_seconds": {k: round(v, 1) for k, v in phase.items()},
            "generation_seconds": round(phase["generation"], 1) if "generation" in phase else None,
            "busy_replica_seconds": round(sum(busy.values()), 1) if busy is not None else None,
            "busy_seconds_per_replica": per}


def n_trajectories(out: Path, fresh: bool, known: dict | None = None) -> int:
    """Trajectories on disk. known = {job dir (str): count} already counted from the same, unchanged records files in
    this call (rse.score.run, after generation ended): those are not parsed again."""
    n = 0
    globs = list((Path(out) / "gen").glob("*/records.jsonl"))
    if fresh:
        globs += list((Path(out) / "reference" / "gen").glob("*/records.jsonl"))
    for d in globs:
        if known and str(d.parent) in known:
            n += int(known[str(d.parent)])
            continue
        from rse.readouts import load_records
        n += sum(len(v) for v in load_records(d.parent).values())
    return n


def settle_stale(out: Path, fresh: bool) -> list[dict]:
    """Close every attempt left open by a hard kill (before this pass starts anything): end = the last write of any
    file of the score dir after the attempt started (lower bound of its GPU time), trajectories = on disk now minus at
    its start; marked estimated."""
    es = ledger_entries(out)
    shut = {e.get("attempt") for e in es if e["type"] == "close"}
    done = []
    for e in es:
        if e["type"] != "open" or e["attempt"] in shut:
            continue
        t0 = float(e["started_ts"])
        last = t0
        for f in Path(out).rglob("*"):
            try:
                if f.is_file() and f.name != LEDGER:
                    m = f.stat().st_mtime
                    if m >= t0:
                        last = max(last, m)
            except OSError:
                pass
        secs = max(0.0, last - t0)
        new = max(0, n_trajectories(out, fresh) - int(e.get("trajectories_before") or 0))
        rec = {"type": "close", "attempt": e["attempt"], "finished": time.strftime("%F %T"), "seconds": round(secs, 1),
               "gpus": e["gpus"], "gpu_hours": round(secs * int(e["gpus"]) / 3600, 4), "new_trajectories": new,
               "mock": e.get("mock"), "estimated": True,
               "settled": "by the next pass: the attempt was killed; end = last file write in the score dir"}
        _append_ledger(out, rec)
        done.append(rec)
    return done


# ---------------------------------------------------------------- completion
def contract(cj: dict, n_rep: int, gpu_ids: list[dict], cal_hash: str, lock: dict | None, fresh: bool,
             reference: Path | None, version: str) -> dict:
    """What a completion record certifies; the fast path refuses a call with another contract."""
    return {"eval_set": cj["eval_set"], "n_replicas": int(n_rep), "gpus": gpu_ids, "guard_calibration": cal_hash,
            "run_lock_core_sha": (lock or {}).get("core_sha"),
            "reference": {"kind": "fresh" if fresh else "imported", "source": None if fresh else str(reference),
                          "version": version}}


def write_complete(out: Path, cj: dict, cal_hash: str, man: dict | None, rep_rec: dict, lock: dict | None,
                   ctr: dict | None = None) -> dict:
    from rse import grading as GR
    from rse import readouts as R
    (out / "candidates.json").write_text(json.dumps(cj, indent=1, ensure_ascii=False))
    res = GR.resolve(out)                             # settle the fault units whose grading is now complete
    R.verify_score_dir(out, cj["eval_set"], require_complete=False)   # reads only: the fault log is unchanged
    names = [r["name"] for r in cj["rows"] if r.get("usable")] + [DRIFT]
    rec = {"eval_set": cj["eval_set"], "finished": time.strftime("%F %T"), "guard_calibration": cal_hash,
           "reference_manifest_sha256": (man or {}).get("sha256"), "replicas_sha256": hashlib.sha256(
               json.dumps(rep_rec["replicas"], sort_keys=True).encode()).hexdigest(),
           "run_lock_core_sha": (lock or {}).get("core_sha"), "contract": ctr,
           "grading": {"faults_resolved": res["faults"], "parser_exceptions": GR.parser_exceptions(out)},
           "candidates_sha256": _sha_bytes(out / "candidates.json"),
           "records_sha256": {n: _sha_bytes(out / "gen" / n / "records.jsonl") for n in names}}
    (out / R.COMPLETE).write_text(json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------- run
def run(out: Path, gpus: list[int], mock: bool, concurrency: int = 32, timeout: float = 4 * 3600,
        label_topics_flag: bool = False, only_guard: bool = False, guard_calib: Path | None = None,
        reference: Path | None = None, fresh_reference: bool = False, reference_version: str | None = None) -> dict:
    from fw01 import gen as G
    from rse import degen as DEG
    from rse import readouts as R
    from rse import reference as REF
    from rse import runlock as RL
    from rse import sets as SE
    backend = C.gdn_backend()
    cj = json.loads((out / "candidates.json").read_text())
    if bool(cj["mock"]) != bool(mock):
        raise SystemExit(f"{out}: collected mock={cj['mock']}, this launch mock={mock}")
    if guard_calib is None:
        raise SystemExit("rse.score: --guard-calib is required (the run's single v3 calibration file)")
    cal = DEG.load_calibration(Path(guard_calib))
    root = RL.find_out(out)
    if root is None:
        raise SystemExit(f"rse.score: no run_lock.json above {out} (the smoke preflight creates it)")
    lock = RL.verify(root, model=C.MODEL, mock=bool(mock), backend=backend, guard_calibration=cal["hash"])
    DEG.require_state(Path(guard_calib).parent, root)        # calibration, lock binding and stability all complete
    prev = _read(out / "score_meta.json", {}) or {}
    if prev.get("guard_calibration") and prev["guard_calibration"] != cal["hash"]:
        raise SystemExit(f"{out}: scored before with guard calibration {prev['guard_calibration']}, now {cal['hash']}")
    if fresh_reference == (reference is not None):
        raise SystemExit("rse.score: give exactly one of --reference DIR / --fresh-reference")
    if fresh_reference and not reference_version:
        raise SystemExit("rse.score: --fresh-reference needs --reference-version TAG (a re-run reference is a new, "
                         "versioned score dir)")
    version = reference_version if fresh_reference else RL.IMPORTED_REFERENCE
    n_rep = len(gpus)
    gpu_ids = gpu_identity(gpus, mock)
    ctr = contract(cj, n_rep, gpu_ids, cal["hash"], lock, fresh_reference, reference, version)
    # a complete stage is not rerun (no servers, nothing appended to the throughput ledger) -- under the SAME contract
    if (out / R.COMPLETE).exists():
        try:
            comp = R.verify_score_dir(out, cj["eval_set"])["complete"]
        except SystemExit as e:
            raise SystemExit(f"{out}: a completion record exists but does not verify ({e}); investigate before "
                             "rescoring") from None
        if json.loads(json.dumps(ctr, default=str)) != comp.get("contract"):
            diff = sorted(k for k in ctr if ctr.get(k) != (comp.get("contract") or {}).get(k))
            raise SystemExit(f"{out}: complete under another scoring contract (differs in {diff}); a complete stage is "
                             "never re-labelled. To re-run a reference use a NEW versioned score dir (scripts/rse: "
                             "RSE_REF_VERSION_<ROLE>=<tag>)")
        RL.check_reference_version(root, cj["eval_set"], version)
        print(json.dumps({"complete": True, "score_dir": str(out)}))
        return dict(prev, errors=0, skipped_complete=True)
    RL.add_reference_version(root, cj["eval_set"], version)
    rows = cj["rows"]
    for r in rows:                              # build state (collect) and guard / export state are kept apart
        r.setdefault("status_collect", r["status"])
        r["status"] = r["status_collect"]
        r.pop("export_error", None)
        r.pop("not_built_reason_deployed", None)
    ids = SE.role(cj["eval_set"])
    model_path = Path(cj["model_path"]) if cj.get("model_path") else None
    if not mock:
        from rsicore.config import resolve_model
        model_path = Path(resolve_model(str(model_path)))
    locked_src = None if fresh_reference else ((lock["core"].get("references") or {}).get(cj["eval_set"]))
    if locked_src is not None and locked_src.get("fresh"):
        raise SystemExit(f"rse.score: the run lock says {cj['eval_set']} gets a fresh reference; --reference refused")
    if not fresh_reference and locked_src is None:
        raise SystemExit(f"rse.score: the run lock has no reference source for {cj['eval_set']}")
    man = None if fresh_reference else REF.import_reference(Path(reference), cj["eval_set"], out, mock,
                                                            str(model_path) if model_path else None,
                                                            locked_source=locked_src)
    rep_rec = frozen_replicas(out, cj, n_rep, gpu_ids)
    rep = rep_rec["replicas"]
    cj["replica_assignment"] = {k: rep_rec.get(k) for k in ("n_replicas", "allocation_sha256", "replicas",
                                                             "replica_order", "gpus")}
    check_max_loras(rows, rep, n_rep, fresh_reference)   # fixed --max-loras: refuse before the ledger / any server
    settle_stale(out, fresh_reference)          # an attempt killed earlier is settled before anything starts
    attempt = hashlib.sha256(f"{out}|{time.time()}|{os.getpid()}".encode()).hexdigest()[:12]
    _append_ledger(out, {"type": "open", "attempt": attempt, "started": time.strftime("%F %T"),
                         "started_ts": time.time(), "gpus": n_rep, "mock": bool(mock),
                         "trajectories_before": n_trajectories(out, fresh_reference)})
    t0 = time.time()
    srvs, errs, stalled = [], [], None
    rt = REF.mock_runtime() if mock else None
    restore = None
    n_before, n_new, n_now = {}, {}, {}
    phase = {}                                  # descriptive wall seconds per phase (ledger; not used by any rule)
    prog = None if mock else Progress()

    def prepare():
        """CPU only: PEFT export, deployed digests, model fingerprint (no server is touched)."""
        a = export(rows, out, model_path, mock, n_rep)
        d = freeze_deployed(out, {n: DEG.deployed_digest(x, mock, None) for n, x in a.items()})
        return a, d, G.model_fingerprint(model_path, mock)
    try:
        if mock:
            ads, dep, fp = prepare()
        else:
            # the CPU export runs in a worker thread while the servers start (they need none of its results: the
            # --max-loras value is fixed); everything after this block sees both finished, exactly as before
            from concurrent.futures import ThreadPoolExecutor

            from fw01.score import start_servers
            ex = ThreadPoolExecutor(max_workers=1)
            fut = ex.submit(prepare)
            try:
                srvs = start_servers(model_path, gpus, out, max_loras=MAX_LORAS, extra=C.profile().server_args())
            finally:
                ex.shutdown(wait=True)          # the export is always finished (or failed) before going on
            ads, dep, fp = fut.result()
            load_adapters(srvs, ads, rep, n_rep, fresh_reference)
            rt = G.runtime_identity(srvs, mock)
        phase["setup"] = time.time() - t0
        RL.add(root, "runtime", RL.runtime_key(rt, mock))
        if man is not None:
            REF.verify_runtime(man, rt, mock)
        grows = [{"name": r["name"], "buildable": r["status"] == "ok", "replica": rep.get(r["name"]),
                  "digest": dep.get(r["name"])} for r in rows]
        controls = [{"name": n, "buildable": True, "replica": k, "digest": dep.get(n), "control": True}
                    for k in range(n_rep) for n in (DRIFT, TINY)]
        t_g = time.time()
        guards = asyncio.run(DEG.check(srvs, grows + controls, out, cal, mock))
        phase["guard"] = time.time() - t_g
        bad_ctl = [f"{c['name']}@replica{c['replica']}" for c in controls
                   if (guards.get(DEG.guard_key(c)) or {}).get("reject") or not guards.get(DEG.guard_key(c))]
        if bad_ctl:
            raise SystemExit(f"rse.score: guard controls rejected under the scoring batch: {bad_ctl}. The guard is "
                             "not reliable on this launch; stop (no candidate is scored)")
        apply_guard(rows, {r["name"]: guards.get(DEG.guard_key(r)) for r in grows}, rep)
        if label_topics_flag:
            t_l = time.time()
            label_topics(ids, out / "topics.json", [s.endpoint for s in srvs] if srvs else None, mock, cj["eval_set"])
            phase["topics"] = time.time() - t_l
        if not only_guard:
            t_b = time.time()
            specs = job_specs(rows, rep, ids, out, n_rep, mock, fp, fresh_reference)
            specs = [dict(s, runtime=rt) for s in specs]
            if not mock:
                from rse import grading as GR
                _, restore = GR.install(G, out / GR.FAULTS)
            jobs = build_jobs(specs, cj["eval_set"], mock)
            n_before = {str(j.out): n_samples(j) for j in jobs}
            eps = [G.Endpoint(s.endpoint, concurrency) for s in srvs]
            phase["jobs"] = time.time() - t_b
            t_gen = time.time()
            try:
                errs = asyncio.run(supervised(jobs, eps, timeout, float(os.environ.get(NO_PROGRESS_ENV, NO_PROGRESS_S)),
                                              float(os.environ.get(DEADLINE_ENV, DEADLINE_S)), mock, prog))
            except Stalled as e:
                stalled = str(e)
                errs = [{"error": stalled}]
            finally:
                phase["generation"] = time.time() - t_gen
            for j in jobs:                      # what this pass generated (records on disk are the truth)
                n_now[str(j.out)] = sum(len(v) for v in R.load_records(j.out).values())
                n_new[str(j.out)] = n_now[str(j.out)] - n_before.get(str(j.out), 0)
            if fresh_reference and not errs:
                man = REF.fresh_manifest(out, cj["eval_set"], mock=mock, model_path=str(model_path) if model_path else None)
    finally:
        if restore is not None:
            restore()
        if srvs:
            from rsicore.servers import stop_servers
            stop_servers(srvs)
        secs = time.time() - t0
        new_traj = int(sum(max(v, 0) for v in n_new.values()))
        _append_ledger(out, {"type": "close", "attempt": attempt, "finished": time.strftime("%F %T"),
                             "seconds": round(secs, 1), "gpus": n_rep, "gpu_hours": round(secs * n_rep / 3600, 4),
                             "new_trajectories": new_traj, "mock": bool(mock), "errors": len(errs),
                             "stalled": stalled, "descriptive": phase_record(phase, prog, srvs)})
    n_traj = n_trajectories(out, fresh_reference, known=n_now)     # the job dirs just counted are not re-parsed
    led = ledger_state(out)
    meta = {"finished": time.strftime("%F %T"), "seconds": round(secs, 1), "gpus": gpus, "gpu_identity": gpu_ids,
            "gpu_hours": led["gpu_hours"], "n_trajectories": n_traj, "throughput_ledger": led,
            "gpu_h_per_trajectory": (led["gpu_hours"] / led["new_trajectories"]) if led["new_trajectories"] and not mock
            else None,
            "eval_set": cj["eval_set"], "replicas": rep, "errors": len(errs), "stalled": stalled, "mock": mock,
            "describe": C.describe(), "server_args": C.profile().server_args(), "gdn_prefill_backend": backend,
            "max_loras": None if mock else MAX_LORAS,
            "runtime": rt, "guard": "v3", "guard_calibration": cal["hash"], "guard_stable_prompts": cal["stable"],
            "per_replica_arm_counts": {"allocated": replica_counts(rows, rep, n_rep),
                                       "scored": replica_counts(rows, rep, n_rep, only_usable=True)},
            "reference": {"fresh": bool(fresh_reference), "manifest_sha256": (man or {}).get("sha256"),
                          "source": (man or {}).get("source"), "version": version},
            "contract": ctr, "run_lock_core_sha": lock.get("core_sha"),
            "drift_zero": DRIFT, "usable": {r["name"]: r.get("usable") for r in rows},
            "status": {r["name"]: r["status"] for r in rows}}
    if not mock:
        from rse import grading as GR
        meta["grading"] = {"parser_exceptions": GR.parser_exceptions(out), "faults": GR.resolve(out)}
    (out / "score_meta.json").write_text(json.dumps(meta, indent=1))
    (out / "candidates.json").write_text(json.dumps(cj, indent=1, ensure_ascii=False))
    if not errs and not only_guard:
        try:
            write_complete(out, cj, cal["hash"], man, rep_rec, lock, ctr)
        except SystemExit as e:
            meta["errors"] = 1
            meta["incomplete"] = str(e)[:2000]
            (out / "score_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta.get(k) for k in ("seconds", "gpu_hours", "n_trajectories", "errors", "stalled")}))
    return meta
