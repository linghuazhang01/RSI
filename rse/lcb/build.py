"""Candidate construction for the LiveCodeBench v6 switch (research-plan/iter-2/plan-v3-livecodebench.md, revision v3.1):
T1 self-distillation and C1 within-item contrastive direction, each with a matched random, built from L_S ONLY.

    <run>/build/T1/  <run>/build/C1/  <run>/build/R-T1/  <run>/build/R-C1/  (<run>/build/F1/: descriptive extra only)
        adapter (raw LoRA safetensors; mock: json) + build_record.json (inputs, hashes, facts, numbers)
    <run>/build/candidates.json   rows in the iter-1 collect format + the construction material it was built from

Machinery reused by import from rse.i2.build / rse.i2.train (audited 2026-12-10): caps check (rank <= 64, per-module
||dW||/||W|| <= 0.1), export format, ConstructionFailure (a pre-defined construction outcome, recorded as 'failed' =
the zero edit) vs any other exception (infrastructure: nothing is frozen, a rerun retries), resume with the adapter
digest re-checked, T1 training (rse.i2.train.train_lora: rank 16, the rse.i2.config.T1 hyperparameters, projected to
rel_cap 0.098), the C1 activation / NLL code and amplitude rule (rse.i2.build._c1_compute_encoded), the matched random
(rse.collect.random_deployed: same modules, ranks and deployed per-module norms) with a digest-keyed seed
sha256('lcb:random:<name>:<digest>'), the unmatched-random rule (both sides 'pair_unmatched' = two zero edits) and the
concurrent T1 (first GPU(s)) || C1 (the other GPUs) schedule.

What is new for code generation:

Construction material = the zero-adapter samples of the health stage on L_S (blocks 0-1, 80k, 4 per item), plus those
of the optional extra sampling stage 's_extra' (L_S only, more blocks, 80k) when it exists. Each sample is C / W / T
by rse.i2.outcomes.outcome at 80k (C = finished and passes every hidden test). The TEXT of a sample is its generated
token ids (the scoring stage keeps them: tokens/block*.jsonl.gz), never re-tokenised text: the prompt ids are the
server's (or, when the server did not return them, the chat template with thinking on), the completion ids are what
the model generated, and the answer region starts exactly at the sample's recorded think_end (one past '</think>',
checked against the '</think>' token ids).

Answer region (decision, fixed before any activation was computed): ALL completion tokens after '</think>', the final
stop token excluded (the model never reads its own stop token as input). It is NOT restricted to the fenced code block:
(a) on LiveCodeBench the text after '</think>' is the program plus a short explanation, the program being most of it;
(b) cutting at markdown fences needs a character-to-token alignment of decoded text, a new failure mode that the token-id
path avoids; (c) it keeps the C1 definition of rse.i2 (the text after '</think>'). No text is cut (no token limit:
the 32,768 cut of the first implementation was a blocker); a sample whose answer region would be empty (never closed
'</think>', or closed it as its last token before stopping) has no answer region and is not a construction text: that
is the pre-stated rule below, not a silent drop.

T1  one sample per L_S item that has >= 1 C sample WITH an answer region, chosen with random.Random('lcb:T1:pick|<id>')
    among those C samples (source stage, j); trained on prompt (masked) + the whole completion (reasoning, '</think>',
    code answer, stop token; an eos is appended when the completion does not end with a stop token). A C sample without
    an answer region (never closed '</think>', or nothing after it) is skipped by this stated rule (2026-12-10 audit:
    picking it made the encoding fail with BuildInfraError on every rerun); the number skipped is recorded
    (build_record.json 't1_skipped').
C1  mixed items = L_S items with >= 1 C and >= 1 W sample whose answer region is non-empty (both sides); per item and
    layer L in 10..21: d_i = mean over its C samples of the answer-region mean output of layers.L.mlp.down_proj minus
    the same over its W samples; the rest as rse.i2 (rse/i2/build.py module doc). Check items for the amplitude rule =
    L_S items outside the mixed set with >= 1 C sample (64 of them, seeded; one C sample each, seeded).
    MIN_MIXED = 20 (stated before any sample was seen): with only 4 health samples per item the mixed set may be small;
    below 20 mixed items `build` stops BEFORE any GPU work and tells the operator to run `s-extra` (more zero-adapter
    samples on L_S; L_S is never an evaluation role, so its blocks are free). If s_extra exists and the count is still
    below 20, C1 is a recorded construction failure (the zero edit).

Leak guards: every id that enters construction must be an L_S id (require_ids_in); the material builder refuses a
record set holding any other id, so an L_E / L_T id or outcome cannot reach this module (rse/tests/test_lcb_stage.py).

Concurrent T1 || C1 build (2026-12-10 audit fixes): (a) every construction text is encoded ONCE in the main thread
before any builder thread starts (pre_encode; the HF fast tokenizer is not thread-safe and the shared Encoder's caches
are not either; the Encoder also takes a lock, as a second guard); the builder threads never touch a tokenizer.
(b) T1 loads its model BEFORE it waits for C1 (as rse.i2.build): from_pretrained switches process-global state and is
serialised by HFModel's load lock, so every load is finished before any forward / backward pass starts.
Separate processes per GPU were not chosen: they would need the material, the encodings and the records passed
between processes for no gain once (a) and (b) hold. RSE_LCB_BUILD_SERIAL=1 builds T1 then C1 (all GPUs to C1), the
fallback switch; the schedule used is recorded in candidates.json. A T1 whose trained LoRA has a module with
||dW|| = 0 (a hook that never ran) is an infrastructure error, not a silent zero edit. Each candidate's
build_record.json carries the construction config digest and the material hash; a kept record whose hashes differ
from the current material is refused (no T1 and C1 from different material).

80 GB cards (8 x H800, 2026-12-10; result-neutral: the same texts, order, seeds, steps and rules): T1's model is split
evenly over the first 2 GPUs (t1_gpu_count, $RSE_LCB_T1_GPUS) and C1 shards over the other 6 (device_plan); both start
with a preflight on their LONGEST text (rse.i2.train.train_lora preflight=True, c1_preflight) so an out-of-memory
failure stops the build minutes in, with the fallback named ($RSE_LCB_T1_GPUS=3 / $RSE_LCB_C1_GPUS_PER_REPLICA=2).

Build profiles (2026-12-12, rse/b32): the builders (_stamp, build_t1, build_c1, pre_encode, build_all) take an optional
`prof` (BuildProfile) that supplies the construction config (T1 / C1 dicts, minimum mixed count, random seed namespace,
digest), the C1 plan and text encoder, the mixed count, the T1 device count and the record tags. prof=None means
lcb_profile(), which is built at call time from this module's globals, so the LiveCodeBench build is unchanged
(byte-identical records). rse.b32.build supplies a profile whose C1 uses a thinking-prefix region.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rse import config as C
from rse.i2 import build as B
from rse.i2 import config as K2

CAP_MATERIAL = 81920                    # the health / s_extra cap (= rse.lcb.config.CAP_80K)
MIN_MIXED = 20
RANDOM_NS = "lcb:random"
CANDIDATES = ("T1", "C1")
RANDOM_OF = {"T1": "R-T1", "C1": "R-C1"}
MOCK_FAIL_ENV = "RSE_LCB_MOCK_BUILD_FAIL"           # mock only: 'T1,C1' -> recorded construction failures
SERIAL_ENV = "RSE_LCB_BUILD_SERIAL"                 # '1': T1 then C1 (no concurrent build), the fallback switch
T1_GPUS_ENV = "RSE_LCB_T1_GPUS"                     # GPUs the T1 training model is split across (see t1_gpu_count)
SMALL_CARD_GIB = 120                                # below this card size T1 trains on 2 GPUs by default
C1_SPLIT_ENV = "RSE_LCB_C1_GPUS_PER_REPLICA"        # fallback only: GPUs per C1 model replica (default 1)

T1 = dict(K2.T1, pick_seed="lcb:T1:pick")
C1 = dict(K2.C1, construction_seed="lcb:C1:split", n_construction=None, min_mixed=MIN_MIXED,
          answer_region="all completion tokens after '</think>' (the final stop token excluded); not restricted to "
                        "the fenced code block; token ids as generated (no re-tokenisation, no cut)",
          amplitude_rule="largest a on the grid (each module projected to ||dW||/||W|| <= 0.098) whose mean "
                         "answer-region NLL on the check items (L_S items outside the mixed set, one C sample each) "
                         "is at most 1% above the zero edit's")


class LeakRefused(SystemExit):
    """An id outside L_S reached candidate construction."""


class TooFewMixed(SystemExit):
    """Fewer than MIN_MIXED mixed L_S items and no extra sampling yet: stop before any GPU work."""


def config_digest() -> str:
    return hashlib.sha256(json.dumps({"T1": T1, "C1": C1, "min_mixed": MIN_MIXED, "random_ns": RANDOM_NS,
                                      "cap": CAP_MATERIAL}, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class BuildProfile:
    """What a construction run is parameterised by (rse.lcb: lcb_profile(); rse.b32.build.profile(domain)).
    name: candidates.json 'stage' = f'{name}-build'; t1 / c1: the T1 / C1 config dicts (recorded, digested, used by
    training and the C1 numbers); c1_plan(mat) -> (pairs, check items); c1_texts(mat, pairs, check, encoder) ->
    (texts, where, chk) for rse.i2.build._c1_compute_encoded; mixed_count(mat) -> the mixed-item count of the
    TooFewMixed rule; t1_gpus(n_devs, total_gib) -> T1's device count; too_few_msg(n) -> the TooFewMixed message;
    meta_tag: the LoRA / mock adapter 'rse' meta prefix; material_cap: the outcome cap of the construction material;
    t1_gpus_env: the env var t1_gpus reads (named in the T1 preflight's out-of-memory / tight-memory messages)."""
    name: str
    t1: dict
    c1: dict
    min_mixed: int
    random_ns: str
    digest: Callable[[], str]
    c1_plan: Callable[[dict], tuple]
    c1_texts: Callable[..., tuple]
    mixed_count: Callable[[dict], int]
    t1_gpus: Callable[[int, "float | None"], int]
    too_few_msg: Callable[[int], str]
    meta_tag: str
    material_cap: int
    t1_gpus_env: str = T1_GPUS_ENV


def _lcb_too_few(n: int) -> str:
    return (f"rse.lcb.build: only {n} mixed L_S items (>= 1 C and >= 1 W with an "
            f"answer region) among the health samples, below the pre-stated minimum {MIN_MIXED}. "
            "Run the optional extra sampling on L_S first (s-extra: zero adapter, 80k, more blocks; "
            "scripts: RSE_LCB_S_EXTRA=1 bash scripts/rse/lcb_02_build.sh), then build again. Nothing "
            "was built.")


def lcb_profile() -> BuildProfile:
    """The LiveCodeBench profile, built AT CALL TIME from the module globals (tests monkeypatch MIN_MIXED, mutate T1 /
    C1 in place and patch t1_gpu_count / card_gib): prof=None in every builder means exactly this."""
    return BuildProfile(name="lcb", t1=T1, c1=C1, min_mixed=MIN_MIXED, random_ns=RANDOM_NS, digest=config_digest,
                        c1_plan=c1_plan, c1_texts=c1_texts, mixed_count=lambda mat: len(c1_pairs(mat)),
                        t1_gpus=t1_gpu_count, too_few_msg=_lcb_too_few, meta_tag="lcb", material_cap=CAP_MATERIAL)


def require_ids_in(ids, allowed, what: str) -> None:
    allowed = set(allowed)
    bad = sorted({str(i) for i in ids} - {str(a) for a in allowed})
    if bad:
        raise LeakRefused(f"rse.lcb.build: {len(bad)} id(s) outside the construction role (L_S) reached {what} (e.g. "
                          f"{bad[0]}): candidate construction may only touch the construction role (rse.lcb: L_S; "
                          "rse.b32: the domain's S, code T_S); refused")


# ---------------------------------------------------------------- construction material (records only)
def material(sources: list, s_ids, cap: int = CAP_MATERIAL) -> dict:
    """{id: [sample]} over L_S from [(tag, Records)] (health first, then s_extra). sample = {src, j, o (C/W/T at cap),
    te (think_end), n_tok, answer_ok}. Refuses a record set holding any id outside s_ids (the caller restricts the
    health records to L_S BEFORE they reach here)."""
    from rse.i2 import outcomes as O
    s_ids = list(s_ids)
    out = {i: [] for i in s_ids}
    for tag, rec in sources:
        require_ids_in(rec.samples.keys(), s_ids, f"the construction material ({tag})")
        for i, lst in rec.samples.items():
            for _, s in sorted(lst, key=lambda x: int(x[1]["j"])):
                o = O.outcome(s, cap)
                te = s.get("think_end")
                n = int(s.get("n_tok") or 0)
                # answer region non-empty: '</think>' closed and >= 1 token after it besides the final stop token
                ok = o in ("C", "W") and te is not None and n - int(te) >= 2
                out[i].append({"src": tag, "j": int(s["j"]), "o": o, "te": None if te is None else int(te), "n_tok": n,
                               "answer_ok": bool(ok)})
    return out


def material_summary(mat: dict) -> dict:
    n = {"C": 0, "W": 0, "T": 0}
    no_ans = {"C": 0, "W": 0}
    for lst in mat.values():
        for s in lst:
            n[s["o"]] += 1
            if s["o"] in no_ans and not s["answer_ok"]:
                no_ans[s["o"]] += 1
    return {"items": len(mat), "samples": sum(n.values()), "outcomes": n, "finished_without_answer_region": no_ans,
            "items_with_C": sum(1 for v in mat.values() if any(s["o"] == "C" for s in v)),
            "mixed_items": len(c1_pairs(mat)),
            "by_source": {t: sum(1 for v in mat.values() for s in v if s["src"] == t)
                          for t in sorted({s["src"] for v in mat.values() for s in v})}}


def t1_training_set(mat: dict, pick_seed: str = T1["pick_seed"]) -> list:
    """One C sample per item among its C samples WITH an answer region (seeded choice among (src, j));
    [{id, src, j, n_tok, te}]. A C sample without an answer region is never picked (t1_skipped counts them)."""
    out = []
    for i in sorted(mat):
        cs = sorted((s["src"], s["j"]) for s in mat[i] if s["o"] == "C" and s["answer_ok"])
        if not cs:
            continue
        src, j = random.Random(f"{pick_seed}|{i}").choice(cs)
        s = next(x for x in mat[i] if x["src"] == src and x["j"] == j)
        out.append({"id": i, "src": src, "j": j, "n_tok": s["n_tok"], "te": s["te"]})
    return out


def t1_skipped(mat: dict) -> dict:
    """What the T1 answer-region rule left out: C samples without an answer region, and items whose every C sample
    lacks one (so the item gives no T1 example)."""
    n_s = sum(1 for v in mat.values() for s in v if s["o"] == "C" and not s["answer_ok"])
    items = sorted(i for i, v in mat.items() if any(s["o"] == "C" for s in v)
                   and not any(s["o"] == "C" and s["answer_ok"] for s in v))
    return {"rule": "a C sample without an answer region (no '</think>', or nothing after it) is not a T1 text",
            "C_samples_skipped": n_s, "items_skipped": len(items), "items_skipped_ids": items[:50]}


def material_sha(mat: dict) -> str:
    """Hash of the construction material (ids, source stage, j, outcome, think_end, n_tok of every sample)."""
    return _sha([(i, [(s["src"], s["j"], s["o"], s["te"], s["n_tok"]) for s in mat[i]]) for i in sorted(mat)])


def c1_pairs(mat: dict) -> list:
    """Mixed items: >= 1 C and >= 1 W sample with a non-empty answer region; [{id, C: [(src, j)], W: [(src, j)]}]."""
    out = []
    for i in sorted(mat):
        c = [(s["src"], s["j"]) for s in mat[i] if s["o"] == "C" and s["answer_ok"]]
        w = [(s["src"], s["j"]) for s in mat[i] if s["o"] == "W" and s["answer_ok"]]
        if c and w:
            out.append({"id": i, "C": c, "W": w})
    return out


def c1_check_items(mat: dict, exclude: set, n: int, seed: str) -> list:
    cand = []
    for i in sorted(mat):
        if i in exclude:
            continue
        c = sorted((s["src"], s["j"]) for s in mat[i] if s["o"] == "C" and s["answer_ok"])
        if c:
            cand.append((i, random.Random(f"{seed}|check|{i}").choice(c)))
    pick = sorted(random.Random(f"{seed}|check").sample(cand, min(n, len(cand))))
    return [{"id": i, "src": sj[0], "j": sj[1]} for i, sj in pick]


def _sample(mat, i, src, j) -> dict:
    return next(s for s in mat[i] if s["src"] == src and s["j"] == j)


def t1_lengths(mat: dict, data: list) -> dict:
    """Completion-token lengths BEFORE training (n_tok of the records): chosen vs all C vs all finished samples."""
    chosen = [x["n_tok"] for x in data]
    allc = [s["n_tok"] for v in mat.values() for s in v if s["o"] == "C"]
    stop = [s["n_tok"] for v in mat.values() for s in v if s["o"] in ("C", "W")]
    return {"unit": "completion tokens", "chosen": B.length_summary(chosen), "all_correct": B.length_summary(allc),
            "all_finished": B.length_summary(stop)}


# ---------------------------------------------------------------- token-id encoding
def _tok_ids(tok, text: str) -> list:
    return list(tok(text, add_special_tokens=False)["input_ids"]) if text else []


def default_stop_ids(tok) -> set:
    out = set()
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int):
        out.add(eos)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    unk = getattr(tok, "unk_token_id", None)
    if conv is not None:
        for t in ("<|im_end|>", "<|endoftext|>"):
            try:
                v = conv(t)
            except Exception:  # noqa: BLE001 - a tokenizer without that token
                v = None
            if isinstance(v, int) and v != unk and v >= 0:
                out.add(v)
    return out


def encode_ids(prompt_ids: list, completion: list, think_end: int, stop_ids: set, eos: int | None,
               close_ids: list | None = None) -> dict:
    """{ids, labels, n_prompt, n_target, truncated, answer_start, answer_end, n_answer, ends_stop} from token ids (the
    rse.i2.train.encode_example format, so rse.i2.train.train_lora / region_acts / region_nll take it unchanged).
    ids = prompt + completion (+ eos when the completion does not end with a stop token); labels = -100 on the prompt.
    Answer region = completion[think_end:], the final stop token excluded; think_end is checked against the
    '</think>' ids (close_ids) when given. An empty answer region or an inconsistent think_end is an infrastructure
    error (rse.i2.train.BuildInfraError)."""
    from rse.i2 import train as TR
    comp = [int(x) for x in completion]
    p = [int(x) for x in prompt_ids]
    if think_end is None or not 0 < int(think_end) <= len(comp):
        raise TR.BuildInfraError(f"think_end {think_end} outside the completion ({len(comp)} tokens)")
    te = int(think_end)
    if close_ids:
        m = len(close_ids)
        if te < m or comp[te - m:te] != list(close_ids):
            raise TR.BuildInfraError(f"think_end {te} is not just past the '</think>' ids {list(close_ids)}")
    ends_stop = bool(comp) and comp[-1] in stop_ids
    ids = p + comp + ([] if ends_stop or not isinstance(eos, int) else [int(eos)])
    a0 = len(p) + te
    a1 = len(p) + len(comp) - (1 if ends_stop else 0)
    e = {"ids": ids, "labels": [-100] * len(p) + ids[len(p):], "n_prompt": len(p), "n_target": len(ids) - len(p),
         "truncated": False, "answer_start": a0, "answer_end": a1, "n_answer": a1 - a0, "ends_stop": ends_stop}
    TR._answer_slice(e)
    return e


class Encoder:
    """Encodes material samples from their generated token ids. tokens: {src: {(id, j): completion ids,
    (id, 'prompt'): prompt ids}} (the scoring stages' token files; rse.lcb.stage.Health.tokens); items: L_S rows
    (messages) for the chat-template fallback when a stage did not keep the server's prompt ids."""

    def __init__(self, tok, items: dict, tokens: dict, s_ids, stop_ids: set | None = None):
        require_ids_in(items.keys(), s_ids, "the encoder's item rows")
        for src, t in tokens.items():
            require_ids_in({k[0] for k in t}, s_ids, f"the encoder's token ids ({src})")
        self.tok, self.items, self.tokens = tok, items, tokens
        self.close = _tok_ids(tok, "</think>")
        self.stop = set(stop_ids) if stop_ids else default_stop_ids(tok)
        eos = getattr(tok, "eos_token_id", None)
        self.eos = eos if isinstance(eos, int) else None
        self.prompt_source = {"server": 0, "template": 0, "template_differs_from_server": 0}
        self._prompts, self._enc = {}, {}           # cache: T1 and C1 share one Encoder (rse.lcb.stage.build)
        # the HF fast tokenizer and these caches are not thread-safe: one call at a time (build_all also encodes
        # everything in the main thread before any builder thread starts, so this lock is the second guard)
        self._lock = threading.RLock()

    def _template(self, i) -> list:
        txt = self.tok.apply_chat_template(self.items[i]["messages"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=True)
        return _tok_ids(self.tok, txt)

    def prompt(self, i: str, src: str) -> list:
        key = (i, src)
        with self._lock:
            if key not in self._prompts:
                self._prompts[key] = self._prompt(i, src)
            return self._prompts[key]

    def _prompt(self, i: str, src: str) -> list:
        srv = self.tokens.get(src, {}).get((i, "prompt"))
        if srv is not None:
            self.prompt_source["server"] += 1
            if i in self.items and self._template(i) != list(srv):
                self.prompt_source["template_differs_from_server"] += 1
            return list(srv)
        self.prompt_source["template"] += 1
        return self._template(i)

    def encode(self, i: str, src: str, j: int, think_end: int) -> dict:
        key = (i, src, int(j), think_end)
        with self._lock:
            if key not in self._enc:
                self._enc[key] = self._encode(i, src, j, think_end)
            return self._enc[key]

    def _encode(self, i: str, src: str, j: int, think_end: int) -> dict:
        from rse.i2 import train as TR
        comp = self.tokens.get(src, {}).get((i, int(j)))
        if comp is None:
            raise TR.BuildInfraError(f"no generated token ids for {i} j={j} in stage {src} (the stage must keep "
                                     "its token ids: keep_tokens)")
        return encode_ids(self.prompt(i, src), comp, think_end, self.stop, self.eos, self.close)


# ---------------------------------------------------------------- builders
def _mock_fail(name: str, mock: bool, rec: dict | None = None) -> None:
    if mock and name in [x.strip() for x in os.environ.get(MOCK_FAIL_ENV, "").split(",")]:
        raise B.ConstructionFailure(f"{name}: mock construction failure ({MOCK_FAIL_ENV})", rec)


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _stamp(mat: dict, prof: BuildProfile | None = None) -> dict:
    """The provenance every candidate build_record.json carries (checked when a kept record is reused)."""
    prof = prof or lcb_profile()
    return {"config_digest": prof.digest(), "material_sha256": material_sha(mat)}


def zero_modules(lo) -> list:
    """Modules whose ||dW|| is not > 0 (zero or non-finite): a training hook that never ran leaves B = 0."""
    return [m for m in lo.modules() if not float(lo.fro_norm(m)) > 0]


def t1_gpu_count(n_devs: int, total_gib: float | None) -> int:
    """GPUs of the T1 training model. Result-neutral (the same model, split layer by layer; the same texts, order,
    seed and steps). Estimate for Qwen3.5-9B (32 layers, hidden 4096 and MLP 12,288 assumed, bf16, gradient
    checkpointing per decoder layer, rank-16 fp32 LoRA hooks on every linear leaf, chunked loss of 4,096 positions)
    on the longest ~82k-token text: weights 18 GB + one stored layer input per layer (32 x 82k x 4096 x 2 B = 21.5 GB)
    + one layer recomputed in backward (an independent audit, conservative: ~36-39 GiB -- the hooks keep one fp32
    copy of the input per hooked linear leaf, plus the MLP and gated-delta-net saved tensors, which assume the
    flash-linear-attention kernels; the torch fallback needs more) + loss chunk (~10 GB, not at the same time): it does
    not fit one 80 GB card (H800 / H20 / A100), so the default is 2 GPUs on a card under SMALL_CARD_GIB and 1 on a
    larger card. On 2 x 80 GB the audit puts the peak at ~60-70 GiB per card (~59-62 allocated, more reserved once the
    allocator fragments over 2k-82k-token texts; lcb_02_build.sh sets expandable_segments): it may not fit, and
    RSE_LCB_T1_GPUS=3 may realistically be needed. total_gib None = 1 (build_all passes 0.0 for a CUDA card of unknown
    size, so a real build then splits T1 over 2). $RSE_LCB_T1_GPUS overrides (1..n_devs). The preflight pass of
    train_lora measures the real peak before any training step."""
    v = os.environ.get(T1_GPUS_ENV, "").strip()
    if v:
        if not v.isdigit() or not 1 <= int(v) <= max(1, n_devs):
            raise SystemExit(f"rse.lcb.build: {T1_GPUS_ENV}={v!r} must be an integer in 1..{n_devs}")
        return int(v)
    want = 2 if (total_gib is not None and total_gib < SMALL_CARD_GIB) else 1
    return max(1, min(want, n_devs))


def device_plan(devs: list, nt: int) -> tuple:
    """(T1 devices, C1 devices for the concurrent build): T1 = the first nt devices, C1 = the rest; C1's list is
    EMPTY when nothing is left (nt >= len(devs)): then there is no concurrent build and C1 runs after T1 on every
    device (build_all). 8 GPUs, nt 2 -> T1 [0, 1], C1 [2..7]; 2 GPUs, nt 2 -> T1 [0, 1], C1 [] (serial)."""
    devs = list(devs)
    if not devs:
        raise SystemExit("rse.lcb.build: no build device")
    nt = max(1, min(int(nt), len(devs)))
    return devs[:nt], devs[nt:]


def card_gib(devs) -> float | None:
    """Smallest total memory (GiB) of the CUDA devices in `devs` ('cuda:N', torch numbering); torch first (it sees
    CUDA_VISIBLE_DEVICES the same way the build does), nvidia-smi (rse.lcb.config.gpu_total_gib) as the fallback;
    None when `devs` holds no CUDA device or nothing answers."""
    idx = [int(str(d).split(":")[1]) for d in devs if str(d).startswith("cuda:")]
    if not idx:
        return None
    try:
        import torch
        if torch.cuda.is_available():
            return round(min(torch.cuda.get_device_properties(i).total_memory for i in idx) / 2 ** 30, 1)
    except Exception:  # noqa: BLE001 - fall back to nvidia-smi
        pass
    from rse.lcb import config as L
    return L.gpu_total_gib(idx)


def c1_gpus_per_replica(n_devs: int) -> int:
    """GPUs per C1 model replica: 1 (default: C1 runs one whole model per card, no gradients; estimate at ~82k tokens:
    weights 18 GB + one layer's activations with the fp32 answer-region hook input ~10-15 GB + loss chunk ~6 GB =
    ~35-40 GB of 80). $RSE_LCB_C1_GPUS_PER_REPLICA=2 is the documented FALLBACK when the C1 preflight runs out of
    memory: each replica is then split evenly over 2 GPUs (fewer replicas, the same texts and numbers)."""
    v = os.environ.get(C1_SPLIT_ENV, "").strip()
    if not v:
        return 1
    if not v.isdigit() or not 1 <= int(v) <= max(1, n_devs):
        raise SystemExit(f"rse.lcb.build: {C1_SPLIT_ENV}={v!r} must be an integer in 1..{n_devs} (the C1 GPUs)")
    return int(v)


def c1_replica_groups(devices: list, per: int) -> list:
    """C1's model replicas as device groups of `per` GPUs each (a remainder of fewer than `per` GPUs stays idle)."""
    per = max(1, int(per))
    groups = [list(devices[k:k + per]) for k in range(0, len(devices) - per + 1, per)]
    if not groups:
        raise SystemExit(f"rse.lcb.build: {len(devices)} C1 GPU(s) cannot hold one replica of {per} GPUs "
                         f"({C1_SPLIT_ENV})")
    return groups


def build_t1(out: Path, mat: dict, mock: bool, encoder_fn=None, model_path: str | None = None, log=None,
             device: str = "cuda:0", ready: threading.Event | None = None, encoded: list | None = None,
             t1_loaded: threading.Event | None = None, devices: list | None = None,
             prof: BuildProfile | None = None) -> dict:
    """encoded: the T1 texts already encoded in the main thread (build_all pre_encode; then no tokenizer is touched
    here); otherwise encoder_fn(tokenizer) encodes them (serial callers, tests). Concurrent build: t1_loaded is set
    once T1's model is loaded (or T1 stopped), and C1 starts computing only after it; T1 trains only after `ready`
    (C1 loaded): every from_pretrained is finished before any forward / backward pass. prof: the build profile
    (None = lcb_profile())."""
    try:
        return _build_t1(out, mat, mock, encoder_fn, model_path, log, device, ready, encoded, t1_loaded, devices,
                         prof)
    finally:
        if t1_loaded is not None:
            t1_loaded.set()


def _build_t1(out, mat, mock, encoder_fn, model_path, log, device, ready, encoded, t1_loaded, devices=None,
              prof: BuildProfile | None = None) -> dict:
    prof = prof or lcb_profile()
    t1cfg = prof.t1
    d = Path(out) / "T1"
    d.mkdir(parents=True, exist_ok=True)
    data = t1_training_set(mat, t1cfg["pick_seed"])
    rec = {"name": "T1", "config": t1cfg, **_stamp(mat, prof), "t1_skipped": t1_skipped(mat)}
    if not data:
        raise B.ConstructionFailure("T1: no L_S item has a C sample with an answer region: no training data", rec)
    _mock_fail("T1", mock, rec)
    rec.update({"n_items_with_correct": len(data),
                "data_sha256": _sha([(x["id"], x["src"], x["j"]) for x in data]),
                "picked": [(x["id"], x["src"], x["j"]) for x in data], "length_before": t1_lengths(mat, data),
                "length_after": "the after-training generation lengths are read from the evaluation trajectories "
                                "(analysis/gate.json lengths: T1 vs the pooled zero adapters)"})
    if mock:
        mods = {f"layers.{L}.{leaf}": {"rank": 16, "rel": 0.05} for L in range(32)
                for leaf in ("mlp.down_proj", "mlp.up_proj", "self_attn.o_proj")}
        p = B.mock_adapter(d / "adapter.json", mods, {"rse": f"mock {prof.meta_tag} T1"})
        rec["mock"] = True
    else:
        import torch

        from lora_code.primitives.train import HFModel
        from lora_code.primitives.weights import WeightStore
        from rse.i2 import train as TR
        store = WeightStore(Path(model_path))
        split = [dv for dv in (devices or []) if dv]
        hf = HFModel(model_path, store, device=device, max_len=1 << 20, devices=split if len(split) > 1 else None,
                     balanced=True)
        rec["devices"] = split or [device]
        try:
            with B._on_device(device):
                if encoded is None:
                    enc_obj = encoder_fn(hf.tokenizer)
                    enc = [enc_obj.encode(x["id"], x["src"], x["j"], x["te"]) for x in data]
                    rec["prompt_source"] = dict(enc_obj.prompt_source)
                else:
                    enc = list(encoded)
                    if len(enc) != len(data):
                        raise TR.BuildInfraError(f"T1: {len(enc)} pre-encoded texts for {len(data)} picked samples")
                    rec["prompt_source"] = "shared encoder (main thread, T1 + C1 texts): candidates.json encoding"
                rec["train_tokens"] = B.length_summary([e["n_target"] for e in enc])
                mods = B.allowed_modules(store)
                # load BEFORE waiting for C1 (rse.i2.build): from_pretrained switches process-global state (default
                # dtype; serialised by HFModel's load lock); C1 computes only after t1_loaded and T1 only after ready,
                # so no load overlaps any forward / backward pass
                model = hf.model
                if t1_loaded is not None:
                    t1_loaded.set()
                if ready is not None:
                    ready.wait()
                lo, info = TR.train_lora(model, store, enc, t1cfg, mods, log=log, preflight=True,
                                         t1_gpus_env=prof.t1_gpus_env)
                rec["train"] = info
                zm = zero_modules(lo)
                if zm:
                    raise TR.BuildInfraError(f"T1: {len(zm)} of {len(lo.modules())} trained modules have ||dW|| = 0 "
                                             f"or non-finite after training (e.g. {zm[0]}): their hooks never ran or "
                                             "received no gradient; not saved as a silent zero edit")
                rec["projection"] = TR.project_cap(lo, store, t1cfg["rel_cap"])
                lo.meta = {"rse": f"{prof.meta_tag} T1", "data_sha256": rec["data_sha256"]}
                p = d / "adapter.safetensors"
                lo.save_raw(p)
        finally:
            hf.release()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    row = B.row_of("T1", "editor", p, "ok", mock, None if mock else B._store(model_path))
    rec["row"] = row
    (d / "build_record.json").write_text(json.dumps(rec, indent=1, default=str))
    return row


def c1_texts(mat: dict, pairs: list, check: list, encoder) -> tuple:
    """(texts, where, chk) for rse.i2.build._c1_compute_encoded; every text checked before any forward pass."""
    texts, where = [], []
    for pi, p in enumerate(pairs):
        for side in ("C", "W"):
            for src, j in p[side]:
                where.append((pi, side))
                texts.append(encoder.encode(p["id"], src, j, _sample(mat, p["id"], src, j)["te"]))
    chk = [encoder.encode(x["id"], x["src"], x["j"], _sample(mat, x["id"], x["src"], x["j"])["te"]) for x in check]
    return texts, where, chk


def c1_plan(mat: dict) -> tuple:
    """(pairs, check items) of C1 (seeded)."""
    pairs = c1_pairs(mat)
    check = c1_check_items(mat, {p["id"] for p in pairs}, C1["check_items"], C1["construction_seed"])
    return pairs, check


def build_c1(out: Path, mat: dict, mock: bool, encoder_fn=None, model_path: str | None = None, log=None,
             devices: list | None = None, ready: threading.Event | None = None, encoded: tuple | None = None,
             t1_loaded: threading.Event | None = None, per_replica: int = 1,
             prof: BuildProfile | None = None) -> dict:
    """encoded: (texts, where, chk) already encoded in the main thread (build_all pre_encode); t1_loaded
    (concurrent build): C1 computes only after T1's model load finished. per_replica: GPUs per model replica
    (c1_gpus_per_replica; 1 = one whole model per card). prof: the build profile (None = lcb_profile())."""
    try:
        prof = prof or lcb_profile()
        c1cfg = prof.c1
        d = Path(out) / "C1"
        d.mkdir(parents=True, exist_ok=True)
        pairs, check = prof.c1_plan(mat)
        rec = {"name": "C1", "config": c1cfg, **_stamp(mat, prof), "n_mixed": len(pairs),
               "min_mixed": prof.min_mixed, "pairs": pairs, "check_items": check,
               "modules": [f"layers.{L}.{c1cfg['leaf']}" for L in c1cfg["layers"]]}
        if len(pairs) < prof.min_mixed:
            raise B.ConstructionFailure(f"C1: {len(pairs)} mixed L_S items after the extra sampling, below the "
                                        f"pre-stated minimum {prof.min_mixed}", rec)
        if not check:
            raise B.ConstructionFailure("C1: no check item (L_S item outside the mixed set with a C sample)", rec)
        _mock_fail("C1", mock, rec)
        if mock:
            if ready is not None:
                ready.set()
            mods = {m: {"rank": 1, "rel": 0.04} for m in rec["modules"]}
            p = B.mock_adapter(d / "adapter.json", mods, {"rse": f"mock {prof.meta_tag} C1"})
            rec["amplitude"] = {"chosen": 1.0, "mock": True}
        else:
            p, amp = _c1_real(d, mat, pairs, check, rec, encoder_fn, model_path, log, devices or ["cuda:0"], ready,
                              encoded, t1_loaded, per_replica, prof)
            rec["amplitude"] = amp
        row = B.row_of("C1", "editor", p, "ok", mock, None if mock else B._store(model_path))
        rec["row"] = row
        (d / "build_record.json").write_text(json.dumps(rec, indent=1, default=str))
        return row
    finally:
        if ready is not None:
            ready.set()


def c1_preflight(workers, store, texts: list, chk: list, modules: list, log=None, tag: str = "lcb") -> dict:
    """Before C1's numbers: on the first replica, the forward passes C1 makes (answer-region activations, then the
    answer-region NLL with LoRA hooks on the C1 modules, here an all-zero rank-1 LoRA) on the LONGEST text, results
    discarded (no-grad, no state: the C1 numbers are the same with and without it). A CUDA out-of-memory error becomes
    a BuildInfraError that names the length and the fallback, minutes into the build instead of somewhere in it.
    tag: the profile's meta tag (the all-zero LoRA's 'rse' meta)."""
    import gc
    import time

    import torch

    from lora_code.primitives.lora import LoRA
    from rse.i2 import train as TR
    e = max(list(texts) + list(chk), key=lambda x: len(x["ids"]))
    n = len(e["ids"])
    w = workers[0]
    zero = LoRA(meta={"rse": f"{tag} C1 preflight (all zero)"})
    for m in modules:
        out_f, in_f = store.shape(m)
        zero.factors[m] = (torch.zeros(1, in_f), torch.zeros(out_f, 1))
    t0 = time.time()
    err = None
    with B._on_device(getattr(w, "device", None)):
        cards = TR.model_cuda_devices(w.model) if torch.cuda.is_available() else []
        for c in cards:
            torch.cuda.reset_peak_memory_stats(c)
        try:
            TR.region_acts(w.model, store, [e], modules)
            TR.region_nll_terms(w.model, store, [e], lora=zero)
        except Exception as ex:  # noqa: BLE001 - only an out-of-memory error is converted, the rest re-raised
            if not TR.is_oom(ex):
                raise
            err = f"{type(ex).__name__}: {str(ex)[:200]}"
    if err is not None:
        gc.collect()
        if cards:
            torch.cuda.empty_cache()
        k = len(cards) or 1
        fix = (f"set {C1_SPLIT_ENV}={k + 1} (each replica split over {k + 1} GPUs; the same texts and numbers) and "
               "run the build again" if k < 2 else
               f"one replica already spans {k} GPUs ({C1_SPLIT_ENV}); report it with the peak memory (a larger split "
               f"leaves fewer replicas: {C1_SPLIT_ENV}={k + 1} is the next step)")
        msg = (f"C1 preflight: out of GPU memory on the longest construction text ({n} tokens), one replica on "
               f"{k} GPU(s): {fix}; a finished T1 is kept ({err})")
        if log:
            log(msg)
        raise TR.BuildInfraError(msg)
    peak = {f"cuda:{c}": round(torch.cuda.max_memory_allocated(c) / 2 ** 30, 1) for c in cards}
    out = {"tokens": n, "seconds": round(time.time() - t0, 1), "peak_gib": peak}
    if log:
        log(f"C1 preflight: longest text {n} tokens, peak GPU memory {peak} GiB, {out['seconds']} s")
    return out


def _c1_real(d, mat, pairs, check, rec, encoder_fn, model_path, log, devices, ready=None, encoded=None,
             t1_loaded=None, per_replica=1, prof: BuildProfile | None = None):
    prof = prof or lcb_profile()
    import torch

    from lora_code.primitives.train import HFModel
    from rse.i2 import train as TR
    store = B._store(model_path)
    groups = c1_replica_groups(list(devices), per_replica)
    hfs = [HFModel(model_path, store, device=g[0], max_len=1 << 20, devices=g, balanced=True) if len(g) > 1
           else HFModel(model_path, store, device=g[0], max_len=1 << 20) for g in groups]
    pins = []
    try:
        if encoded is None:
            enc = encoder_fn(hfs[0].tokenizer)
            texts, where, chk = prof.c1_texts(mat, pairs, check, enc)  # before loading: an encoding error costs no GPU
            psrc = dict(enc.prompt_source)
        else:
            texts, where, chk = encoded
            psrc = "shared encoder (main thread, T1 + C1 texts): candidates.json encoding"
        for h in hfs:
            with B._on_device(h.device):
                _ = h.model
        if t1_loaded is not None:          # no from_pretrained (T1's) may run while C1 computes
            t1_loaded.wait()
        if ready is not None:
            ready.set()
        for h in hfs:                      # split replicas (fallback): each submodule runs on its GPU as current
            pins += TR.pin_split_devices(h.model)
        pre = c1_preflight(hfs, store, texts, chk, rec["modules"], log, tag=prof.meta_tag)
        best, amp = B._c1_compute_encoded(hfs, store, texts, where, chk, rec["modules"], log, cfg=prof.c1)
        amp["prompt_source"] = psrc
        amp["preflight"] = pre
        amp["replica_devices"] = groups
    finally:
        for hd in pins:
            hd.remove()
        for h in hfs:
            h.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if best is None:
        raise B.ConstructionFailure("C1: no amplitude on the grid keeps the check-item NLL within 1% of the zero edit",
                                    dict(rec, amplitude=amp))
    amp["chosen"] = best[0]
    p = d / "adapter.safetensors"
    best[1].save_raw(p)
    return p, amp


def pre_encode(mat: dict, enc_obj, names, prof: BuildProfile | None = None) -> dict:
    """Encode every construction text of the builders in `names` (main thread, before any builder thread starts):
    {'T1': [encoding], 'C1': (texts, where, chk)}. A builder that will stop with its pre-defined construction failure
    (no T1 data; too few mixed items / no check item) is skipped here, so it fails exactly as before.
    prof: the build profile (None = lcb_profile())."""
    prof = prof or lcb_profile()
    out = {}
    if "T1" in names:
        data = t1_training_set(mat, prof.t1["pick_seed"])
        if data:
            out["T1"] = [enc_obj.encode(x["id"], x["src"], x["j"], x["te"]) for x in data]
    if "C1" in names:
        pairs, check = prof.c1_plan(mat)
        if len(pairs) >= prof.min_mixed and check:
            out["C1"] = prof.c1_texts(mat, pairs, check, enc_obj)
    return out


def _load_tokenizer(model_path: str):
    """The model's tokenizer (HFModel.tokenizer: no model weights are loaded)."""
    from lora_code.primitives.train import HFModel
    return HFModel(model_path, None, device="cpu").tokenizer


def _check_kept(out: Path, name: str, row, stamp: dict) -> None:
    """A kept T1 / C1 record must come from this construction config and this material (2026-12-10 audit: T1 kept
    from the health-only material while C1 was rebuilt after s-extra)."""
    if row is None or name not in CANDIDATES:
        return
    rec = json.loads((Path(out) / name / "build_record.json").read_text())
    bad = [k for k in stamp if rec.get(k) != stamp[k]]
    if bad:
        raise SystemExit(f"rse.lcb.build: {name}: the kept {Path(out) / name / 'build_record.json'} was built with "
                         f"another {' / '.join(bad)} (construction config or material, e.g. before s-extra); both "
                         f"candidates must come from the same material: remove {Path(out) / name} to rebuild it")


def _f1_descriptive(out: Path, mock: bool, iter1_run: str) -> dict:
    """F1 is a descriptive extra: any failure becomes a failed descriptive row, never a stop of the gated build."""
    try:
        return dict(B.build_f1(out, mock, iter1_run), descriptive=True)
    except (Exception, SystemExit) as e:  # noqa: BLE001 - descriptive only
        return {"name": "F1", "kind": "editor", "arm": "scripted", "status": "failed", "path": None,
                "art_digest": None, "edit": None, "descriptive": True,
                "error": f"F1 (descriptive extra) not built: {type(e).__name__}: {str(e)[:400]}"}


def build_all(out: Path, mock: bool, mat: dict, s_ids, *, have_extra: bool, info: dict, encoder_fn=None,
              iter1_run: str | None = None, gpus: list | None = None, log=None, tokenizer_fn=None,
              prof: BuildProfile | None = None) -> dict:
    """Resumable (a candidate whose build_record.json holds a row is kept, its digest re-checked; candidates.json, once
    written, is verified and returned). info: the material's provenance (stage hashes, L_S hash), written into
    candidates.json. F1 (iter-1's math candidate) is built only when iter1_run is given, as a DESCRIPTIVE extra.
    prof: the build profile (None = lcb_profile(), the LiveCodeBench build)."""
    prof = prof or lcb_profile()
    require_ids_in(mat.keys(), s_ids, "build_all")           # before anything is written
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cj_p = out / "candidates.json"
    if cj_p.exists():
        cj = json.loads(cj_p.read_text())
        B.verify_built(out, cj, mock)
        if cj.get("config_digest") != prof.digest():
            raise SystemExit("rse.lcb.build: candidates.json was built with another construction config")
        return cj
    summ = dict(material_summary(mat), mixed_items=prof.mixed_count(mat))
    if summ["mixed_items"] < prof.min_mixed and not have_extra:
        raise TooFewMixed(prof.too_few_msg(summ["mixed_items"]))
    if not mock and encoder_fn is None:
        raise SystemExit("rse.lcb.build: a real build needs the token-id encoder")
    mp = None if mock else B._model_path()
    devs = ["cpu"] if mock else B.build_devices(gpus)
    gib = None if mock else card_gib(devs)
    # CUDA cards of unknown size are treated as small (T1 split over 2, the safe side); the record keeps None
    size = 0.0 if gib is None and any(str(d).startswith("cuda:") for d in devs) else gib
    t1_devs, c1_devs = device_plan(devs, 1 if mock else prof.t1_gpus(len(devs), size))
    t1_dev = t1_devs[0]
    per_replica = 1 if mock else c1_gpus_per_replica(len(devs))
    order = CANDIDATES + (("F1",) if iter1_run else ())
    stamp = _stamp(mat, prof)
    kept = {n: B._kept_row(out, n, mock) for n in order}
    for n in order:
        _check_kept(out, n, kept[n], stamp)
    todo = [n for n in order if kept[n] is None]
    serial = os.environ.get(SERIAL_ENV) == "1"
    concurrent = ("T1", "C1") if (not mock and not serial and c1_devs and {"T1", "C1"} <= set(todo)) else ()
    if not concurrent:
        c1_devs = list(devs)                       # C1 alone (serial / T1 kept / no GPU left): every build GPU
    if "C1" in todo and not mock:
        c1_replica_groups(c1_devs, per_replica)    # fail now (before any load) if C1 cannot form one replica
    ready = threading.Event() if concurrent else None              # C1 loaded -> T1 may train
    t1_loaded = threading.Event() if concurrent else None          # T1 loaded -> C1 may compute
    randoms = {}
    pre = {}
    if not mock and {"T1", "C1"} & set(todo):
        # every text encoded HERE, in the main thread, before any builder thread starts (the tokenizer and the
        # encoder are not thread-safe); an encoding error stops the build before any GPU work
        tok = (tokenizer_fn or _load_tokenizer)(mp)
        enc_obj = encoder_fn(tok)
        pre = pre_encode(mat, enc_obj, [n for n in todo if n in CANDIDATES], prof)
        info = dict(info, encoding={"prompt_source": dict(enc_obj.prompt_source), "where": "main thread, before the "
                                    "builders", "texts": {k: (len(v) if k == "T1" else len(v[0]) + len(v[2]))
                                                          for k, v in pre.items()}})

    def with_random(name, fn):
        """Build the candidate, then at once its matched random (CPU) while the partner job still runs."""
        row = fn()
        randoms[name] = B.build_random(out, row, mock, seed_ns=prof.random_ns)
        return row
    jobs = {"T1": lambda: with_random("T1", lambda: build_t1(out, mat, mock, encoder_fn, mp, log, device=t1_dev,
                                                             ready=ready, encoded=pre.get("T1"),
                                                             t1_loaded=t1_loaded, devices=t1_devs, prof=prof)),
            "C1": lambda: with_random("C1", lambda: build_c1(out, mat, mock, encoder_fn, mp, log, devices=c1_devs,
                                                             ready=ready, encoded=pre.get("C1"),
                                                             t1_loaded=t1_loaded, per_replica=per_replica,
                                                             prof=prof)),
            "F1": lambda: _f1_descriptive(out, mock, iter1_run)}
    built = B.run_builders(out, {n: jobs[n] for n in todo}, concurrent)
    pre.clear()                                  # free the encodings before the randoms / records
    rows = [kept[n] or built[n] for n in order]
    for r in [r for r in rows if r["name"] in CANDIDATES]:
        rr = randoms.get(r["name"])
        if rr is None or rr.get("paired_with") != r["name"] or (r["status"] != "ok" and rr["status"] == "ok"):
            rr = B.build_random(out, r, mock, seed_ns=prof.random_ns)   # kept / failed candidates (no work)
        rows.append(rr)
        if rr["status"] == "pair_unmatched":
            r.update(status="pair_unmatched", pair_unmatched=rr.get("deployed_match"),
                     not_built_reason="its matched random cannot be built within the deployed-norm band: the pair "
                                      "counts as two zero edits")
    for r in rows:
        r["usable_build"] = r["status"] == "ok"
        if r["name"] == "F1":
            r["descriptive"] = True
        if mock:
            r["mock_skill"] = 0.0
    cj = {"stage": f"{prof.name}-build", "mock": bool(mock), "model": C.MODEL, "rows": rows,
          "config_digest": prof.digest(),
          "material": dict(info, summary=summ, material_sha256=stamp["material_sha256"], t1_skipped=t1_skipped(mat)),
          "min_mixed": prof.min_mixed,
          "schedule": {"concurrent": list(concurrent), "serial_switch": serial, "t1_device": t1_dev,
                       "t1_devices": list(t1_devs), "card_gib": gib, "c1_gpus_per_replica": per_replica,
                       "c1_devices": list(c1_devs), "built_now": list(todo), "kept": [n for n in order if kept[n]]},
          "created": __import__("time").strftime("%F %T")}
    cj_p.write_text(json.dumps(cj, indent=1, default=str))
    return cj
