"""The three scripted candidates of iter-2 stage 1 and their matched randoms (research-plan/iter-2/plan.md §3.2).

    <build>/T1/  <build>/C1/  <build>/F1/  <build>/R-T1/ ...   adapter (raw LoRA safetensors; mock: json) +
                                                               build_record.json (inputs, hashes, facts, numbers)
    <build>/candidates.json                                    rows in the iter-1 collect format (name, kind, status,
                                                               path, art_digest, edit facts, paired_with)
Every adapter is checked against the iter-1 caps (rank <= 64, per-module ||dW||/||W|| <= 0.1: rse.collect.over_cap);
a candidate over the caps or failing to build is recorded (status failed / over_cap) and is the zero edit; its random
partner is then not built ('source_<status>'). Matched random = rse.collect.random_deployed (same modules, ranks and
deployed per-module norms, from below) with the seed sha256('iter2:random:<name>:<digest>'). A random that cannot be
matched within the deployed-norm band makes BOTH sides 'pair_unmatched' = two zero edits (as iter-1
rse.collect.randoms).

'failed' is recorded ONLY for the pre-defined construction outcomes (ConstructionFailure: no training example, no mixed
item / no check item, a zero contrastive direction, no amplitude on the grid passes the rule). Any other exception (CUDA
OOM, I/O, NCCL, a non-finite activation or norm = rse.i2.train.BuildInfraError, a code error) aborts the build step
WITHOUT writing candidates.json or that candidate's build_record.json, so a rerun retries it; candidates whose
build_record.json holds a row are kept on resume after their adapter digest is re-checked.

Real runs with >= 2 GPUs: T1 trains on the first GPU while C1's forward passes are sharded over the others, at the same
time (build_all). C1's per-text results are gathered by index and accumulated in the fixed serial order, so C1 equals
the one-GPU path up to the per-device determinism of the forward kernels (identical GPUs run the same kernels; not
guaranteed by CUDA in general).

T1  training data = S items' own samples (M_0's S answers at 64k, the iter-1 run's baseline file, hash pinned in
    S_BASELINE_SHA256) with finish 'stop' AND graded correct, ONE per item chosen with random.Random('<pick_seed>|<id>')
    (not the shortest); rank 16 on all language-model linear modules the editor may edit (the export's allowed
    leaves); hyperparameters rse.i2.config.T1 (fixed before any hard-set score); projected to rel_cap.
C1  the 28 S items with both C and W samples (strict: 'stop' and graded); per item and layer L in 10..21:
    d_i = mean over its C samples of the answer-region mean output of layers.L.mlp.down_proj minus the same over its W
    samples; d_L = normalised mean over items; key k_L = mean answer-region input over all those samples; dW_L =
    a * m_L * d_L k_L^T / ||k_L||^2 (lora_code.primitives.construct.from_direction with alpha = a * m_L, m_L = the
    mean over all those samples of ||the sample's answer-region MEAN output vector|| of the layer: the norm of the
    per-sample mean, NOT the mean per-token norm; rse.i2.config.C1['amplitude_scale']), each module projected to
    rel_cap. Answer region = the tokens of the text after </think> (the appended eos excluded); texts are not cut
    (C1['max_tokens_text'] None). Amplitude a: the LARGEST value of the grid whose mean answer-region NLL on CHECK
    items (S items not among the 28, one correct sample each, seeded) is at most 1% above the zero edit's
    (rse.i2.config.C1); none -> the build fails (recorded).
F1  iter-1's H_t03: the LoRA file of the iter-1 run (runs/rse_hist/gen_00/loras/g00_t3_s00.safetensors) with its
    recorded digest 52c8dbdda88ea9c3; the released iter-1 data hold the program (load_edit of a saved exploration
    edit), the lineage (5 scale_singular + 1 from_direction whose direction comes from model activations on two S
    items) but not the weights, and the activations cannot be recomputed bit for bit, so F1 is taken from the run
    directory on the server (RSE_I2_ITER1_RUN); absent or another digest -> refused. The program file
    (gen_00/programs/<cid>.py) must be present with its recorded sha256; RSE_I2_F1_ALLOW_NO_PROGRAM=1 accepts a missing
    program file explicitly and records program_checked False in the row (the LoRA digest stays binding).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import threading
from pathlib import Path

from rse import config as C
from rse.i2 import config as K

S_BASELINE_SHA256 = "01a12641d7c7ec3a0508e067d4a3010ed1360c43b812bf42ffae36f3d6e0ce4e"
S_BASELINE_REL = "runs/rse_hist/baseline/gate/simple_math_pool/simple_math_pool.jsonl"
BUILD_ORDER = ("T1", "C1", "F1")


class ConstructionFailure(Exception):
    """A pre-defined construction outcome (plan §3.4): recorded as status 'failed' (the zero edit), kept on resume.
    `record` = extra facts for the candidate's build_record.json."""

    def __init__(self, msg: str, record: dict | None = None):
        super().__init__(msg)
        self.record = record or {}


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _seed(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


# ---------------------------------------------------------------- S baseline (M_0's answers)
def load_s_baseline(path: Path, check_hash: bool = True) -> list:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"rse.i2.build: the S baseline {p} is missing (the iter-1 run's {S_BASELINE_REL})")
    if check_hash and _sha_file(p) != S_BASELINE_SHA256:
        raise SystemExit(f"rse.i2.build: {p} is not the iter-1 S baseline (sha256 differs from {S_BASELINE_SHA256})")
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    from rse import sets as SE
    s_ids = set(SE.role("S"))
    if {r["id"] for r in rows} != s_ids:
        raise SystemExit(f"rse.i2.build: {p} does not hold exactly the S items")
    return rows


def sample_outcomes(row: dict) -> list:
    """Per sample 'C' / 'W' / 'T' (strict: 'stop' and graded >= 1; a 'length' sample is T whatever its grade)."""
    out = []
    for fin, sc in zip(row["finish_reason"], row["sample_scores"]):
        if fin != "stop":
            out.append("T")
        else:
            out.append("C" if float(sc) >= 1.0 else "W")
    return out


def t1_training_set(rows: list, pick_seed: str = K.T1["pick_seed"]) -> list:
    out = []
    for r in sorted(rows, key=lambda r: r["id"]):
        oc = sample_outcomes(r)
        ok = [k for k, o in enumerate(oc) if o == "C"]
        if not ok:
            continue
        k = random.Random(f"{pick_seed}|{r['id']}").choice(ok)
        out.append({"id": r["id"], "sample": k, "reasoning": r["reasoning"][k] or "", "content": r["raw_output"][k] or "",
                    "chars": len(r["reasoning"][k] or "") + len(r["raw_output"][k] or "")})
    return out


def c1_pairs(rows: list) -> list:
    """The S items with >= 1 C and >= 1 W sample (strict): [{id, C: [k], W: [k]}]."""
    out = []
    for r in sorted(rows, key=lambda r: r["id"]):
        oc = sample_outcomes(r)
        c = [k for k, o in enumerate(oc) if o == "C"]
        w = [k for k, o in enumerate(oc) if o == "W"]
        if c and w:
            out.append({"id": r["id"], "C": c, "W": w})
    return out


def c1_check_items(rows: list, exclude: set, n: int, seed: str) -> list:
    """S items not used for construction with >= 1 C sample: n of them (seeded), each with one C sample (seeded)."""
    cand = []
    for r in sorted(rows, key=lambda r: r["id"]):
        if r["id"] in exclude:
            continue
        c = [k for k, o in enumerate(sample_outcomes(r)) if o == "C"]
        if c:
            cand.append((r["id"], random.Random(f"{seed}|check|{r['id']}").choice(c)))
    pick = sorted(random.Random(f"{seed}|check").sample(cand, min(n, len(cand))))
    return [{"id": i, "sample": k} for i, k in pick]


def length_summary(xs: list) -> dict:
    import numpy as np
    a = np.array(xs, dtype=float)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "mean": round(float(a.mean()), 1), "p10": float(np.percentile(a, 10)),
            "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)), "max": float(a.max())}


def t1_lengths(rows: list, data: list, length_fn) -> dict:
    """Output-length distribution BEFORE training (plan §3.2 T1 row), measured by length_fn(reasoning, content): the
    chosen training samples vs all strict-correct S samples of M_0 (the population they were drawn from) vs all
    finished ('stop') S samples."""
    by = {r["id"]: r for r in rows}
    chosen = [length_fn(x["reasoning"], x["content"]) for x in data]
    allc, stop = [], []
    for r in sorted(rows, key=lambda r: r["id"]):
        for k, o in enumerate(sample_outcomes(r)):
            if o in ("C", "W"):
                v = length_fn(r["reasoning"][k] or "", r["raw_output"][k] or "")
                stop.append(v)
                if o == "C":
                    allc.append(v)
    assert all(x["id"] in by for x in data)
    return {"chosen": length_summary(chosen), "all_correct": length_summary(allc), "all_stop": length_summary(stop)}


T1_AFTER_NOTE = ("the AFTER-training output-length distribution (M_0 + T1 vs the zero adapters) is a property of "
                 "generations: it is read from the H_dev screening trajectories (n_tok of T1 vs the zero adapters) on "
                 "the server, not at build time")


# ---------------------------------------------------------------- facts / caps
def facts(path: Path, mock: bool, store=None) -> dict:
    from rse import collect as CO
    return CO.edit_facts(Path(path), mock, store)


def row_of(name: str, kind: str, path, status: str, mock: bool, store=None, **kw) -> dict:
    r = {"name": name, "kind": kind, "arm": "scripted" if kind == "editor" else "random", "status": status,
         "path": str(path) if path else None, "art_digest": None, "edit": None, **kw}
    if status == "ok":
        from rse import collect as CO
        f = facts(path, mock, store)
        r["edit"] = f
        bad = CO.over_cap(f)
        if bad:
            r.update(status="over_cap", not_built_reason="; ".join(bad))
        r["art_digest"] = _digest(path, mock)
    return r


def _digest(path: Path, mock: bool) -> str:
    if mock:
        from lora_code.mock import MockLoRA
        return MockLoRA.from_json(json.loads(Path(path).read_text())).digest()
    from lora_code.primitives.lora import LoRA
    return LoRA.load_raw(Path(path)).digest()


def mock_adapter(path: Path, modules: dict, meta: dict) -> Path:
    from lora_code.mock import MockLoRA
    lo = MockLoRA(modules=modules, meta=meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lo.to_json()))
    return path


# ---------------------------------------------------------------- the builders
def build_t1(out: Path, s_rows: list, mock: bool, model_path: str | None = None, log=None, device: str = "cuda:0",
             ready: threading.Event | None = None) -> dict:
    """ready: when given (concurrent build), training starts only after it is set, i.e. after the C1 replicas have
    loaded (transformers' from_pretrained switches process-global state while it builds a model)."""
    d = Path(out) / "T1"
    d.mkdir(parents=True, exist_ok=True)
    data = t1_training_set(s_rows)
    if not data:
        raise ConstructionFailure("T1: no S item has a finished ('stop') and correct sample: no training data")
    rec = {"name": "T1", "config": K.T1, "n_items_with_correct": len(data),
           "data_sha256": hashlib.sha256(json.dumps([(x["id"], x["sample"]) for x in data]).encode()).hexdigest(),
           "train_chars": length_summary([x["chars"] for x in data]), "picked": [(x["id"], x["sample"]) for x in data],
           "length_before": {"chars": t1_lengths(s_rows, data, lambda r, c: len(r or "") + len(c or ""))},
           "length_after": T1_AFTER_NOTE}
    if mock:
        mods = {f"layers.{L}.{leaf}": {"rank": 16, "rel": 0.05} for L in range(32)
                for leaf in ("mlp.down_proj", "mlp.up_proj", "self_attn.o_proj")}
        p = mock_adapter(d / "adapter.json", mods, {"rse": "mock T1"})
        rec["mock"] = True
    else:
        import torch

        from lora_code.primitives.train import HFModel
        from lora_code.primitives.weights import WeightStore
        from rse import items as IT
        from rse.i2 import train as TR
        store = WeightStore(Path(model_path))
        hf = HFModel(model_path, store, device=device, max_len=1 << 20)
        try:
            with _on_device(device):
                tok = hf.tokenizer
                s_items = IT.load("S")
                enc = [TR.encode_example(tok, s_items[x["id"]]["messages"], x["reasoning"], x["content"],
                                         K.T1["max_seq_tokens"]) for x in data]
                rec["train_tokens"] = length_summary([e["n_target"] for e in enc])
                rec["truncated"] = sum(e["truncated"] for e in enc)
                rec["length_before"]["tokens"] = t1_lengths(s_rows, data,
                                                            lambda r, c: TR.completion_tokens(tok, r, c))
                mods = allowed_modules(store)
                model = hf.model
                if ready is not None:
                    ready.wait()
                lo, info = TR.train_lora(model, store, enc, K.T1, mods, log=log)
                rec["train"] = info
                rec["projection"] = TR.project_cap(lo, store, K.T1["rel_cap"])
                lo.meta = {"rse": "iter2 T1", "data_sha256": rec["data_sha256"]}
                p = d / "adapter.safetensors"
                lo.save_raw(p)
        finally:
            hf.release()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    row = row_of("T1", "editor", p, "ok", mock, None if mock else _store(model_path))
    rec["row"] = row
    (d / "build_record.json").write_text(json.dumps(rec, indent=1, default=str))
    return row


def allowed_modules(store) -> list:
    """Every language-model linear module the serving export accepts (the editor's edit space)."""
    from lora_code.primitives.naming import VLLM_LORA_LEAVES, parse_short
    return [m for m in store.modules() if m.startswith("layers.") and parse_short(m)[2] in VLLM_LORA_LEAVES]


def _store(model_path):
    from lora_code.primitives.weights import WeightStore
    return WeightStore(Path(model_path))


def build_c1(out: Path, s_rows: list, mock: bool, model_path: str | None = None, log=None,
             devices: list | None = None, ready: threading.Event | None = None) -> dict:
    """devices: the GPUs C1's forward passes are sharded over (default ['cuda:0']); ready (concurrent build): set once
    every C1 replica has loaded (or on any exit)."""
    try:
        d = Path(out) / "C1"
        d.mkdir(parents=True, exist_ok=True)
        pairs = c1_pairs(s_rows)
        used = {p["id"] for p in pairs}
        check = c1_check_items(s_rows, used, K.C1["check_items"], K.C1["construction_seed"])
        rec = {"name": "C1", "config": K.C1, "n_pairs": len(pairs), "pairs": pairs, "check_items": check,
               "modules": [f"layers.{L}.{K.C1['leaf']}" for L in K.C1["layers"]]}
        if len(pairs) != K.C1["n_construction"]:
            rec["note"] = f"{len(pairs)} mixed items, the plan says {K.C1['n_construction']}"
        if not pairs:
            raise ConstructionFailure("C1: no S item has both a C and a W sample", rec)
        if not check:
            raise ConstructionFailure("C1: no check item (S item outside the construction set with a C sample)", rec)
        if mock:
            if ready is not None:
                ready.set()
            mods = {m: {"rank": 1, "rel": 0.04} for m in rec["modules"]}
            p = mock_adapter(d / "adapter.json", mods, {"rse": "mock C1"})
            rec["amplitude"] = {"chosen": 1.0, "mock": True}
        else:
            p, amp = _c1_real(d, s_rows, pairs, check, rec, model_path, log, devices or ["cuda:0"], ready)
            rec["amplitude"] = amp
        row = row_of("C1", "editor", p, "ok", mock, None if mock else _store(model_path))
        rec["row"] = row
        (d / "build_record.json").write_text(json.dumps(rec, indent=1, default=str))
        return row
    finally:
        if ready is not None:
            ready.set()


def _c1_real(d, s_rows, pairs, check, rec, model_path, log, devices, ready=None):
    import torch

    from lora_code.primitives.train import HFModel
    from rse import items as IT
    store = _store(model_path)
    hfs = [HFModel(model_path, store, device=dv, max_len=1 << 20) for dv in devices]
    try:
        tok = hfs[0].tokenizer
        for h in hfs:                      # load every replica now (serialised by HFModel's load lock)
            with _on_device(h.device):
                _ = h.model
        if ready is not None:
            ready.set()
        best, amp = _c1_compute(hfs, store, tok, IT.load("S"), s_rows, pairs, check, rec["modules"], log)
    finally:
        for h in hfs:
            h.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if best is None:
        raise ConstructionFailure("C1: no amplitude on the grid keeps the check-item NLL within 1% of the zero edit",
                                  dict(rec, amplitude=amp))
    amp["chosen"] = best[0]
    p = d / "adapter.safetensors"
    best[1].save_raw(p)
    return p, amp


def _c1_compute(workers, store, tok, s_items: dict, s_rows, pairs, check, modules, log=None):
    """C1's numbers (module doc). workers: objects with .model and .device (HFModel replicas; one = the serial path);
    every per-text forward pass is independent, results are gathered by index and accumulated in the serial order.
    -> ((a, LoRA) or None, amplitude record)."""
    from rse.i2 import train as TR
    if len({id(w.model) for w in workers}) != len(workers):
        raise ValueError("C1: workers must hold distinct model replicas (forward hooks are per model instance)")
    by = {r["id"]: r for r in s_rows}

    def enc(i, k):
        r = by[i]
        return TR.encode_example(tok, s_items[i]["messages"], r["reasoning"][k] or "", r["raw_output"][k] or "",
                                 K.C1["max_tokens_text"])
    texts, where = [], []
    for pi, p in enumerate(pairs):
        for side in ("C", "W"):
            for k in p[side]:
                where.append((pi, side))
                texts.append(enc(p["id"], k))
    chk = [enc(x["id"], x["sample"]) for x in check]
    return _c1_compute_encoded(workers, store, texts, where, chk, modules, log)


def _c1_compute_encoded(workers, store, texts: list, where: list, chk: list, modules, log=None, cfg: dict | None = None):
    """The C1 numbers from ALREADY ENCODED texts (each {ids, answer_start, answer_end, n_answer, truncated}):
    texts[n] belongs to construction item where[n][0] (an index 0..P-1) on side where[n][1] ('C' / 'W'); chk = the
    encoded check texts. cfg: the C1 settings (default rse.i2.config.C1, read at call time; rse.lcb.build passes its
    own). Shared by _c1_compute (iter-2 math, text encoding) and rse.lcb.build (LiveCodeBench, token-id encoding)."""
    import torch

    from lora_code.primitives.construct import from_direction
    from lora_code.primitives.lora import LoRA
    from rse.i2 import train as TR
    cfg = K.C1 if cfg is None else cfg
    if len({id(w.model) for w in workers}) != len(workers):
        raise ValueError("C1: workers must hold distinct model replicas (forward hooks are per model instance)")
    for e in texts + chk:                 # fail before any GPU work: no text may leave a region mean empty
        TR._answer_slice(e)
    n_pairs = len({pi for pi, _ in where})
    if sorted({pi for pi, _ in where}) != list(range(n_pairs)):
        raise ValueError("C1: construction item indices must be 0..P-1")
    acts = _pmap(workers, texts, lambda w, e: TR.region_acts(w.model, store, [e], modules)[0])
    dirs = {m: [] for m in modules}
    keys = {m: [] for m in modules}
    onorm = {m: [] for m in modules}
    for pi in range(n_pairs):
        ac = [a for a, (j, s) in zip(acts, where) if j == pi and s == "C"]
        aw = [a for a, (j, s) in zip(acts, where) if j == pi and s == "W"]
        for m in modules:
            mc = torch.stack([a[m][1] for a in ac]).mean(0)
            mw = torch.stack([a[m][1] for a in aw]).mean(0)
            dirs[m].append(mc - mw)
            keys[m] += [a[m][0] for a in ac + aw]
            onorm[m] += [float(a[m][1].norm()) for a in ac + aw]
    lo_unit = {}
    for m in modules:
        dm = torch.stack(dirs[m]).mean(0)
        km = torch.stack(keys[m]).mean(0)
        if not (bool(torch.isfinite(dm).all()) and bool(torch.isfinite(km).all())):
            raise TR.BuildInfraError(f"C1: non-finite direction or key at {m}")
        if float(dm.norm()) <= 0 or float(km.norm()) <= 0:
            raise ConstructionFailure(f"C1: the contrastive direction or key of {m} is zero")
        lo_unit[m] = (dm / dm.norm(), km, sum(onorm[m]) / len(onorm[m]))
    grid = list(cfg["amplitude_grid"])
    los, projs = [], []
    for a in grid:
        lo = LoRA(meta={"rse": "iter2 C1", "amplitude": a})
        for m, (dd, kk, mn) in lo_unit.items():
            from_direction(lo, m, dd, kk, float(a) * mn, shape=store.shape(m))
        projs.append(TR.project_cap(lo, store, cfg["rel_cap"]))
        los.append(lo)
    # every (edit, check text) NLL is one independent task: zero edit first, then the grid in order
    tasks = [(lo, e) for lo in [None] + los for e in chk]
    terms = _pmap(workers, tasks, lambda w, t: TR.region_nll_terms(w.model, store, [t[1]], lora=t[0])[0])
    n = len(chk)
    base_nll = TR.mean_nll(terms[:n])
    tried = []
    best = None
    for gi, a in enumerate(grid):
        nll = TR.mean_nll(terms[(gi + 1) * n:(gi + 2) * n])
        ok = nll <= base_nll * 1.01
        tried.append({"a": a, "nll": nll, "ok": ok, "rel_max": max(v[1] for v in projs[gi].values())})
        if log:
            log(f"C1 amplitude {a}: NLL {nll:.4f} (zero edit {base_nll:.4f}) {'ok' if ok else 'above 1%'}")
        if ok:
            best = (a, los[gi])
    amp = {"zero_edit_nll": base_nll, "tried": tried, "rule": cfg["amplitude_rule"],
           "scale": cfg["amplitude_scale"], "m_L": {m: v[2] for m, v in lo_unit.items()},
           "n_texts": len(texts), "n_check": n, "truncated_texts": sum(bool(e["truncated"]) for e in texts + chk),
           "answer_tokens": length_summary([e["n_answer"] for e in texts + chk]),
           "text_tokens": length_summary([len(e["ids"]) for e in texts + chk]), "workers": len(workers)}
    return best, amp


def _on_device(device):
    """Context: make `device` the current CUDA device of this thread (kernels that launch on the current device, e.g.
    triton, then run where the tensors are); a no-op for CPU."""
    import contextlib
    if isinstance(device, str) and device.startswith("cuda"):
        import torch
        return torch.cuda.device(device)
    return contextlib.nullcontext()


def _pmap(workers: list, tasks: list, fn) -> list:
    """[fn(worker, task)] in task order; one thread per worker pulls the next task (one worker = a plain loop). The
    first exception stops the other workers after their current task and is re-raised."""
    if len(workers) == 1:
        with _on_device(getattr(workers[0], "device", None)):
            return [fn(workers[0], t) for t in tasks]
    import queue
    q = queue.Queue()
    for i in range(len(tasks)):
        q.put(i)
    res = [None] * len(tasks)
    errs = []

    def run(w):
        with _on_device(getattr(w, "device", None)):
            while not errs:
                try:
                    i = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    res[i] = fn(w, tasks[i])
                except BaseException as e:  # noqa: BLE001 - re-raised in the caller
                    errs.append(e)
                    return
    th = [threading.Thread(target=run, args=(w,), daemon=True) for w in workers]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if errs:
        raise errs[0]
    return res


def build_f1(out: Path, mock: bool, iter1_run: str | None) -> dict:
    d = Path(out) / "F1"
    d.mkdir(parents=True, exist_ok=True)
    rec = {"name": "F1", "source": K.F1}
    if mock:
        mods = {f"layers.{L}.mlp.down_proj": {"rank": 1, "rel": r} for L, r in
                ((3, 0.0449), (6, 0.0007), (20, 0.0355), (21, 0.037), (22, 0.0354), (24, 0.0304))}
        p = mock_adapter(d / "adapter.json", mods, {"rse": "mock F1 (H_t03)"})
        rec["mock"] = True
    else:
        if not iter1_run:
            raise SystemExit("rse.i2.build: F1 needs RSE_I2_ITER1_RUN = the iter-1 run dir on this server "
                             f"(experiment_records/rse_iter1/qwen3.5-9b); it must hold {K.F1['lora_rel']}")
        src = Path(iter1_run) / K.F1["lora_rel"]
        prog = Path(iter1_run) / "runs/rse_hist/gen_00/programs" / f"{K.F1['cid']}.py"
        if not src.exists():
            raise SystemExit(f"rse.i2.build: F1 cannot be rebuilt: {src} is absent (the released iter-1 data hold the "
                             "program and lineage, not the weights; the activation-derived direction of layer 6 cannot "
                             "be recomputed bit for bit)")
        if not prog.exists() and os.environ.get("RSE_I2_F1_ALLOW_NO_PROGRAM") != "1":
            raise SystemExit(f"rse.i2.build: F1's program file {prog} is absent, so its lineage cannot be checked "
                             "(sha256 " + K.F1["program_sha256"][:12] + "...); copy it from the iter-1 run, or set "
                             "RSE_I2_F1_ALLOW_NO_PROGRAM=1 to accept the LoRA digest alone (recorded as "
                             "program_checked False)")
        if prog.exists() and hashlib.sha256(prog.read_bytes()).hexdigest() != K.F1["program_sha256"]:
            raise SystemExit(f"rse.i2.build: {prog} is not H_t03's program (sha256 differs)")
        from lora_code.primitives.lora import LoRA
        lo = LoRA.load_raw(src)
        if lo.digest() != K.F1["art_digest"]:
            raise SystemExit(f"rse.i2.build: {src} digest {lo.digest()} != H_t03's recorded {K.F1['art_digest']}")
        p = d / "adapter.safetensors"
        shutil.copyfile(src, p)
        rec.update(copied_from=str(src), program_checked=prog.exists())
    row = row_of("F1", "editor", p, "ok", mock, None if mock else _store(_model_path()),
                 **({} if mock else {"program_checked": bool(rec["program_checked"])}))
    if not mock and row.get("art_digest") != K.F1["art_digest"]:
        raise SystemExit("rse.i2.build: the copied F1 changed digest")
    rec["row"] = row
    (d / "build_record.json").write_text(json.dumps(rec, indent=1, default=str))
    return row


def _model_path() -> str:
    from rsicore.config import resolve_model
    return str(resolve_model(C.MODEL))


def build_random(out: Path, src: dict, mock: bool, seed_ns: str = "iter2:random") -> dict:
    """seed_ns: the namespace of the digest-keyed seed sha256('<seed_ns>:<name>:<digest>') (rse.lcb.build passes its
    own, so an LCB random never reuses an iter-2 random's seed)."""
    from rse import collect as CO
    name = K.RANDOM_OF[src["name"]]
    if src["status"] != "ok":
        return {"name": name, "kind": "random", "arm": "random", "paired_with": src["name"],
                "status": "source_" + src["status"], "path": None, "art_digest": None, "edit": None,
                "not_built_reason": f"source {src['status']}: nothing to match"}
    seed = _seed(seed_ns, src["name"], src["art_digest"])
    d = Path(out) / name
    d.mkdir(parents=True, exist_ok=True)
    if mock:
        from lora_code.mock import MockLoRA
        lo, rep = CO.random_deployed(MockLoRA.from_json(json.loads(Path(src["path"]).read_text())), seed, mock=True)
        p = d / "adapter.json"
        p.write_text(json.dumps(lo.to_json()))
    else:
        from lora_code.primitives.lora import LoRA
        lo, rep = CO.random_deployed(LoRA.load_raw(Path(src["path"])), seed, mock=False)
        p = d / "adapter.safetensors"
        lo.save_raw(p)
    if not rep["ok"]:
        return {"name": name, "kind": "random", "arm": "random", "paired_with": src["name"], "status": "pair_unmatched",
                "path": None, "deployed_match": rep, "art_digest": None, "edit": None}
    row = row_of(name, "random", p, "ok", mock, None if mock else _store(_model_path()), paired_with=src["name"],
                 seed=seed, deployed_match=rep)
    (d / "build_record.json").write_text(json.dumps({"row": row}, indent=1, default=str))
    return row


def build_devices(gpus=None) -> list:
    """The build's CUDA devices: `gpus` (ids) if given, else RSE_GPUS (the scripts' list), else every visible GPU."""
    if gpus is None and os.environ.get("RSE_GPUS"):
        gpus = [g for g in os.environ["RSE_GPUS"].split(",") if g.strip()]
    if gpus is None:
        import torch
        gpus = list(range(torch.cuda.device_count()))
    if not gpus:
        raise SystemExit("rse.i2.build: no GPU for the real build")
    return [g if str(g).startswith("cuda") else f"cuda:{int(g)}" for g in gpus]


def _kept_row(out: Path, name: str, mock: bool):
    """The row of a finished build_record.json (resume), its adapter digest re-checked; None if not built yet."""
    rp = Path(out) / name / "build_record.json"
    if not rp.exists():
        return None
    row = json.loads(rp.read_text()).get("row")
    if not row:
        return None
    if row.get("status") in ("ok", "over_cap") and row.get("path"):
        p = Path(out) / name / Path(row["path"]).name
        if not p.exists():
            raise SystemExit(f"rse.i2.build: {name}: {rp} is kept but its adapter {p} is missing (remove the record "
                             "to rebuild)")
        if _digest(p, mock) != row.get("art_digest"):
            raise SystemExit(f"rse.i2.build: {name}: adapter {p} digest differs from its build record (remove the "
                             "record to rebuild)")
        row = dict(row, path=str(p))
    return row


def _failed_row(name: str, e: ConstructionFailure) -> dict:
    return {"name": name, "kind": "editor", "arm": "scripted", "status": "failed", "path": None, "art_digest": None,
            "edit": None, "error": f"construction failure: {str(e)[:500]}"}


def run_builders(out: Path, jobs: dict, concurrent: tuple = ()) -> dict:
    """{name: row}. The jobs in `concurrent` run at the same time (threads), the rest after them in order. A
    ConstructionFailure is recorded (failed row + build_record.json, kept on resume); any other exception is re-raised
    after the concurrent jobs have all finished (so a finished partner keeps its record), and no later job starts."""
    out = Path(out)
    rows, errs = {}, []

    def one(name):
        try:
            rows[name] = jobs[name]()
        except ConstructionFailure as e:
            row = _failed_row(name, e)
            (out / name).mkdir(parents=True, exist_ok=True)
            rec = dict(e.record, name=name, construction_failure=str(e), row=row)
            (out / name / "build_record.json").write_text(json.dumps(rec, indent=1, default=str))
            rows[name] = row
        except BaseException as e:  # noqa: BLE001 - infrastructure: re-raised below, nothing frozen
            errs.append((name, e))
    conc = [n for n in jobs if n in concurrent]
    if len(conc) > 1:
        th = [threading.Thread(target=one, args=(n,), daemon=True) for n in conc]
        for t in th:
            t.start()
        for t in th:
            t.join()
    else:
        for n in conc:
            one(n)
    for n in jobs:
        if errs:
            break
        if n not in conc:
            one(n)
    if errs:
        name, e = errs[0]
        if isinstance(e, SystemExit) or not isinstance(e, Exception):
            raise e
        raise RuntimeError(f"rse.i2.build: {name} stopped by an infrastructure error (not recorded; rerun the build "
                           f"step to retry): {type(e).__name__}: {str(e)[:500]}") from e
    return rows


def build_all(out: Path, mock: bool, s_baseline: str | None, iter1_run: str | None, log=None,
              gpus: list | None = None) -> dict:
    """Resumable: a candidate whose build_record.json holds a row is kept (its adapter digest re-checked).
    Real runs: T1 on the first build GPU and C1 sharded over the others at the same time (>= 2 GPUs), else serial."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cj_p = out / "candidates.json"
    if cj_p.exists():
        cj = json.loads(cj_p.read_text())
        verify_built(out, cj, mock)
        return cj
    if not mock and not s_baseline:
        raise SystemExit("rse.i2.build: a real build needs the iter-1 S baseline (s_baseline); mock rows are for --mock")
    s_rows = load_s_baseline(Path(s_baseline), check_hash=not mock) if s_baseline else mock_s_rows()
    mp = None if mock else _model_path()
    devs = ["cpu"] if mock else build_devices(gpus)
    t1_dev, c1_devs = (devs[0], devs[1:]) if len(devs) >= 2 else (devs[0], devs[:1])
    kept = {n: _kept_row(out, n, mock) for n in BUILD_ORDER}
    todo = [n for n in BUILD_ORDER if kept[n] is None]
    concurrent = ("T1", "C1") if (not mock and len(devs) >= 2 and {"T1", "C1"} <= set(todo)) else ()
    if not concurrent:
        c1_devs = devs                             # C1 alone (T1 kept / one GPU): every build GPU
    ready = threading.Event() if concurrent else None
    jobs = {"T1": lambda: build_t1(out, s_rows, mock, mp, log, device=t1_dev, ready=ready),
            "C1": lambda: build_c1(out, s_rows, mock, mp, log, devices=c1_devs, ready=ready),
            "F1": lambda: build_f1(out, mock, iter1_run)}
    built = run_builders(out, {n: jobs[n] for n in todo}, concurrent)
    rows = [kept[n] or built[n] for n in BUILD_ORDER]
    for r in list(rows):
        rr = build_random(out, r, mock)
        rows.append(rr)
        if rr["status"] == "pair_unmatched":       # iter-1 rse.collect.randoms: BOTH sides count as zero edits
            r.update(status="pair_unmatched", pair_unmatched=rr.get("deployed_match"),
                     not_built_reason="its matched random cannot be built within the deployed-norm band: the pair "
                                      "counts as two zero edits")
    for r in rows:
        r["usable_build"] = r["status"] == "ok"
        if mock:
            r["mock_skill"] = 0.0
    cj = {"stage": "iter2-stage1", "mock": bool(mock), "model": C.MODEL, "rows": rows,
          "s_baseline_sha256": S_BASELINE_SHA256 if not mock else None, "created": __import__("time").strftime("%F %T")}
    cj_p.write_text(json.dumps(cj, indent=1, default=str))
    return cj


def verify_built(out: Path, cj: dict, mock: bool) -> None:
    for r in cj["rows"]:
        if r["status"] == "ok":
            p = Path(out) / r["name"] / Path(r["path"] or "").name if r.get("path") else None
            if p is None or not p.exists():
                raise SystemExit(f"rse.i2.build: {r['name']}: adapter {p} missing")
            if _digest(p, mock) != r["art_digest"]:
                raise SystemExit(f"rse.i2.build: {r['name']}: adapter changed after the build (digest)")


def mock_s_rows() -> list:
    """Mock: synthetic S baseline rows (4 samples per S item; ~10% mixed items)."""
    from rse import sets as SE
    out = []
    for i in SE.role("S"):
        h = int(hashlib.sha256(f"mockS|{i}".encode()).hexdigest()[:8], 16)
        fin = ["stop" if (h >> k) % 13 else "length" for k in range(4)]
        sc = [("1.0" if (h >> (k + 5)) % 7 else "0.0") for k in range(4)]
        out.append({"id": i, "finish_reason": fin, "sample_scores": sc, "reasoning": ["mock reasoning"] * 4,
                    "raw_output": ["\n\n\\boxed{0}"] * 4})
    return out
