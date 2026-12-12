"""FW-01 one-shot high-cap generation with token-level records (K1) and the BF pass (K8).

    python -I -m fw01.gen --spec jobs.json            # several jobs share the endpoints (keeps the GPUs busy)
    python -I -m fw01.gen --endpoint URL [--endpoint URL ...] --model NAME --dataset simple_math_pool \
        --ids-file ids.json --out DIR --cap 65536 --blocks 0 [--seed 42] [--bf 65536] [--orig-caps 16384,32768]

Why not eval/run_eval.py: it keeps only text, reasoning and finish_reason per sample (evallib/client.py choice_view),
so a 16k reading cannot be cut out of a 64k trajectory exactly and BF cannot continue from token ids. Here every
request asks vLLM (0.24) for `return_token_ids`; the record keeps the completion length, where </think> closed, the
full-text grade, the original-scorer grade of the text cut at each requested cap, and the BF grade per cap.

Sampling (02 §2): Qwen3 thinking, T 0.6 / top-p 0.95 / top-k 20, n = 4 per request = one "seed block". vLLM gives
the k-th child of an n > 1 request the seed (request seed + k) (v1 parallel sampling), so blocks must not use adjacent
request seeds: block b uses block_seed(seed, b) = seed + 1000·b, i.e. sample seeds seed + 1000·b + k, never shared
between blocks (impl-00 round 1, claude C1 / codex #6). Candidates use block 0; the parent M_0 uses blocks 0..3 (16
samples), so its block 0 is aligned with the candidates' samples (same seeds). Sample index j = 4·b + k.

Grading is the project's own: evallib.common.strip_thinking + evallib.graders.basic.grade_math (math_verify 0.9.0),
the same calls MathTask.grade_text makes. The original 16k scorer (eval/rsicore/evaluate.py _normalise) zeroes a
sample cut inside thinking and grades one cut after </think>; `orig` reproduces that on the cut text.

Output (DIR): records.jsonl (one line per item: {"id", "samples": [...]}, ladder schema, see fw01.ladder), meta.json,
tokens/*.jsonl.gz (prompt / completion token ids, --keep-tokens), errors.jsonl. Resumable: finished (item, block)
pairs are skipped; BF is (re)done for any triggered sample that lacks it.
Retained per sample (audit-02 #16): the native answer text (`answer_text`, the server's split), the decoded answer
region of every cut reading (`orig_text`), the forced answer (`bf_text`, `bf_finish`), the stop state (`state`: stop /
cut_thinking / cut_answer) and, with spec split_check (E0 smoke), the text comparison of the server split with the
ids (`split_check`). Identity: job_lock.json (resume must match: items, decoding, BF protocol, grader version and the
serving runtime = vLLM version + effective launch flags + VLLM_* env) and manifest.json (one entry per launch:
generation code / runtime and scoring code / grader, kept apart).
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import profile as _P  # noqa: E402

BLOCK_N = 4
SEED_STRIDE = 1000
DEFAULT_DECODING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "thinking": True}


def block_seed(seed: int, block: int) -> int:
    return int(seed) + SEED_STRIDE * int(block)


def sample_seed(seed: int, j: int, block_n: int = BLOCK_N) -> int:
    """The seed vLLM uses for sample j (block j // n, child j % n, n = the job's samples per block, default 4); also
    the BF continuation's seed for that sample."""
    return block_seed(seed, int(j) // int(block_n)) + int(j) % int(block_n)


BLOCK_N_MAX = 16


def job_block_n(spec: dict) -> int:
    """Samples per seed block of a job (spec "block_n"; default BLOCK_N = 4, FW-01's design). rse iter-0
    (research-plan/iter-0/plan.md §2.1 check 4): 2 samples per problem = one block of n = 2, so exactly two
    trajectories are generated (BLOCK_N = 4 would generate four and keep them all)."""
    n = int(spec.get("block_n", BLOCK_N))
    if not 1 <= n <= BLOCK_N_MAX:
        raise SystemExit(f"{spec.get('out')}: block_n must be 1..{BLOCK_N_MAX}, got {n}")
    return n


# ---------------------------------------------------------------- grading (project code)
def grade(text: str | None, reference) -> int:
    from evallib.common import strip_thinking
    from evallib.graders.basic import grade_math
    s, _ = grade_math(strip_thinking(text or ""), reference)
    return int(s >= 1.0)


def grade_legacy(text: str | None, reference) -> int:
    """The grader used before 2026-12-05 (evallib.graders.basic.grade_math_legacy), stored in s["legacy"] only to
    compare with records it scored (E1 A-1: the pilot's server-recorded 16k test score)."""
    from evallib.common import strip_thinking
    from evallib.graders.basic import grade_math_legacy
    s, _ = grade_math_legacy(strip_thinking(text or ""), reference)
    return int(s >= 1.0)


def grader_version() -> str:
    """Grader identity for the job lock (audit-02 #16 / M17): the rule name, the source hash of the grading code
    (evallib/graders/basic.py + evallib/common.py) and the versions of the parsing stack."""
    import hashlib
    import importlib.metadata as md
    from evallib.graders.basic import GRADER_VERSION
    ev = Path(__file__).resolve().parents[1] / "eval" / "evallib"
    h = hashlib.sha256(b"".join((ev / f).read_bytes() for f in ("graders/basic.py", "common.py"))).hexdigest()[:12]
    vers = []
    for pkg in ("math-verify", "latex2sympy2_extended", "antlr4-python3-runtime", "sympy"):
        try:
            vers.append(f"{pkg}={md.version(pkg)}")
        except md.PackageNotFoundError:
            vers.append(f"{pkg}=missing")
    return f"{GRADER_VERSION}; src {h}; " + " ".join(vers)


def grade_answer_only(text: str | None, reference) -> int:
    """Grade text that is answer text already, without strip_thinking (kept for callers that need it; the cut answer
    region and the BF continuation use grade(), impl-00 round 1 agy MAJOR-3: a second <think> opened after </think>
    and cut at the cap is dropped by strip_thinking, as the original scorer does)."""
    from evallib.graders.basic import grade_math
    s, _ = grade_math(text or "", reference)
    return int(s >= 1.0)


BF_INJECT = "\n</think>\n\n"     # RP's BF injection (Paper_Plan.md §2.5 L308, SPEC:134-140), tokenised by the server


def cut_in_thinking(content: str | None, reasoning: str | None) -> bool:
    """A max_tokens cut happened while the model was still thinking, judged from the server's split (audit-01 #3).
    Under vLLM's qwen3 reasoning parser an unterminated thinking is filed under `reasoning` and `content` is empty;
    without a parser (or an older one) the whole text, without </think>, comes back as `content` and `reasoning` is
    empty. The old test `not reasoning and "</think>" not in content` only covered the second case and called every
    qwen3-parser thinking cut a cut 'while answering'. Here: no </think> in the content AND (no answer text, or no
    reasoning at all)."""
    c, r = str(content or ""), str(reasoning or "")
    return "</think>" not in c and (not c.strip() or not r.strip())


SPECIAL_TEXT = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")


def norm_answer(text: str | None) -> str:
    """Answer text normalised for the split check (audit-02 #17): chat special tokens removed, whitespace collapsed
    (the reasoning parser strips the newlines after </think>; /detokenize keeps the EOS token's text)."""
    t = str(text or "")
    for sp in SPECIAL_TEXT:
        t = t.replace(sp, "")
    return " ".join(t.split())


def stop_state(fin: str | None, te, thinking: bool) -> str:
    """'stop' (natural stop) | 'cut_thinking' (max_tokens with the thinking still open) | 'cut_answer' (max_tokens
    after </think>, or with thinking off) -- from the token ids, not from the server's text split."""
    if fin == "stop":
        return "stop"
    return "cut_thinking" if (thinking and te is None) else "cut_answer"


# ---------------------------------------------------------------- HTTP
class Endpoint:
    """One server. Its semaphore is created per event loop: callers may run several asyncio.run() passes over the same
    endpoints (impl-00 round 2, codex: an asyncio.Semaphore with waiters is bound to the loop that first used it)."""

    def __init__(self, url: str, concurrency: int):
        self.url = url.rstrip("/")
        self.base = self.url[:-3] if self.url.endswith("/v1") else self.url
        self.concurrency = int(concurrency)
        self._sems: dict = {}
        self.inflight = 0

    @property
    def sem(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        s = self._sems.get(id(loop))
        if s is None or s[0] is not loop:
            s = self._sems[id(loop)] = (loop, asyncio.Semaphore(self.concurrency))
        return s[1]


async def post(client, url: str, body: dict, *, timeout: float, retries: int = 6) -> dict:
    import httpx
    delay = 2.0
    last = None
    for attempt in range(retries + 1):
        try:
            r = await client.post(url, json=body, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:400]}"
            if r.status_code < 500 and r.status_code not in (408, 409, 429):
                break
        except (httpx.HTTPError, json.JSONDecodeError) as e:   # noqa: PERF203
            last = f"{type(e).__name__}: {e}"
        await asyncio.sleep(delay + random.random())
        delay = min(delay * 2, 120)
    raise RuntimeError(f"{url}: {last}")


class Tok:
    """</think> token id and detokenisation through the server (vLLM /tokenize, /detokenize), cached per model."""

    def __init__(self):
        self.close_ids: dict[str, list[int]] = {}
        self.inject_ids: dict[str, list[int]] = {}

    async def inject(self, client, ep: Endpoint, model: str) -> list[int]:
        if model not in self.inject_ids:
            r = await post(client, ep.base + "/tokenize", {"model": model, "prompt": BF_INJECT,
                                                         "add_special_tokens": False}, timeout=60)
            self.inject_ids[model] = list(r["tokens"])
        return self.inject_ids[model]

    async def close(self, client, ep: Endpoint, model: str) -> list[int]:
        if model not in self.close_ids:
            r = await post(client, ep.base + "/tokenize", {"model": model, "prompt": "</think>",
                                                         "add_special_tokens": False}, timeout=60)
            self.close_ids[model] = list(r["tokens"])
        return self.close_ids[model]

    async def open(self, client, ep: Endpoint, model: str) -> list[int]:
        """Token ids of "<think>" (thinking off must not open a thinking block either, audit-02 #17)."""
        key = "open:" + model
        if key not in self.close_ids:
            r = await post(client, ep.base + "/tokenize", {"model": model, "prompt": "<think>",
                                                         "add_special_tokens": False}, timeout=60)
            self.close_ids[key] = list(r["tokens"])
        return self.close_ids[key]

    @staticmethod
    async def text(client, ep: Endpoint, model: str, ids: list[int]) -> str:
        r = await post(client, ep.base + "/detokenize", {"model": model, "tokens": ids}, timeout=300)
        return r.get("prompt", "")


def find_sub(seq: list[int], sub: list[int]) -> int | None:
    """Index just past the first occurrence of `sub` in `seq` (= tokens up to and including </think>)."""
    n, m = len(seq), len(sub)
    if m == 0:
        return None
    first = sub[0]
    for i in range(n - m + 1):
        if seq[i] == first and seq[i:i + m] == sub:
            return i + m
    return None


def items_hash(ids: list, items: dict) -> str:
    """sha256 (16 hex) of the job's items as sent: ids, chat messages and references, in id order."""
    h = hashlib.sha256()
    for i in sorted(ids):
        it = items.get(i) or {}
        h.update(json.dumps([i, it.get("messages"), str(it.get("reference"))], sort_keys=True).encode())
    return h.hexdigest()[:16]


def model_fingerprint(path, mock: bool = False) -> str:
    """Content fingerprint of a checkpoint directory (sha256 of every file's bytes, 16 hex), cached by path, sizes and
    mtimes in ~/.cache/fw01_fingerprints.json; a single file (adapter) is hashed directly. Ties a records directory
    to the weights it was generated with (impl-00 round 2, codex / claude N3)."""
    if mock:
        return f"mock:{path}"
    p = Path(path).resolve()
    files = sorted(x for x in (p.rglob("*") if p.is_dir() else [p]) if x.is_file())
    stamp = json.dumps([[str(x.relative_to(p) if p.is_dir() else x.name), x.stat().st_size, int(x.stat().st_mtime)]
                        for x in files])
    cache = Path.home() / ".cache" / "fw01_fingerprints.json"
    try:
        known = json.loads(cache.read_text()) if cache.exists() else {}
    except (OSError, json.JSONDecodeError):
        known = {}
    key = f"{p}|{hashlib.sha256(stamp.encode()).hexdigest()}"
    if key in known:
        return known[key]
    h = hashlib.sha256()
    for x in files:
        h.update(str(x.relative_to(p) if p.is_dir() else x.name).encode())
        with open(x, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
    fp = h.hexdigest()[:16]
    try:      # atomic (round-2 C-m4): re-read, merge, write a unique temp file, replace -- never a half-written cache
        cache.parent.mkdir(parents=True, exist_ok=True)
        try:
            known = json.loads(cache.read_text()) if cache.exists() else {}
        except (OSError, json.JSONDecodeError):
            known = {}
        known[key] = fp
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}.{random.randrange(1 << 30)}.tmp")
        tmp.write_text(json.dumps(known, indent=1))
        os.replace(tmp, cache)
    except OSError:
        pass
    return fp


# ---------------------------------------------------------------- runtime / code identity (audit-02 #16, M17)
_VLLM_VERSION: dict = {}


def vllm_version() -> str:
    """vLLM version of the serving stack: the package in this interpreter, else `<vllm> --version` of the binary the
    servers are launched with (rsicore.servers._vllm_cmd, honours RSI_VLLM). Raises when neither works."""
    if "v" in _VLLM_VERSION:
        return _VLLM_VERSION["v"]
    import importlib.metadata as md
    try:
        v = md.version("vllm")
    except md.PackageNotFoundError:
        import subprocess
        from rsicore.servers import _vllm_cmd
        try:
            r = subprocess.run(_vllm_cmd() + ["--version"], capture_output=True, text=True, timeout=300)
            v = (r.stdout.strip().splitlines() or [""])[-1].strip()
        except (OSError, subprocess.SubprocessError) as e:
            raise RuntimeError(f"cannot determine the vLLM version ({e}); the job lock needs it") from None
        if r.returncode != 0 or not v:
            raise RuntimeError(f"cannot determine the vLLM version: {r.stderr[-400:]}")
    _VLLM_VERSION["v"] = v
    return v


# launch flags that do not change what a request decodes to: where the server listens, and how many adapters it
# keeps resident (E2 scoring loads more adapters per replica as groups are added; the parent's records must resume)
_VOLATILE_FLAGS = {"--port": 1, "--host": 1, "--max-loras": 1}


def effective_args(cmd: list[str]) -> list[str]:
    """A vLLM launch command reduced to the flags that define the decoding path (binary path, port, host and
    --max-loras dropped)."""
    cmd = [str(x) for x in cmd]
    if "serve" in cmd:
        cmd = cmd[cmd.index("serve"):]
    out, skip = [], 0
    for x in cmd:
        if skip:
            skip -= 1
            continue
        k = x.split("=", 1)[0]
        if k in _VOLATILE_FLAGS:
            skip = 0 if "=" in x else _VOLATILE_FLAGS[k]
            continue
        out.append(x)
    return out


def runtime_identity(servers, mock: bool = False) -> dict:
    """Serving runtime of a launch for the job lock: the vLLM version, the effective launch arguments (one entry per
    distinct replica command; replicas differ only in port and GPU) and the VLLM_* environment. Resume compares it,
    so records generated under another vLLM or other flags are never mixed with new ones (audit-02 #16 / M17)."""
    if mock:
        return {"mock": True}
    if not servers:
        raise RuntimeError("runtime_identity: no servers (a real job needs the launch it runs on)")
    args = sorted({json.dumps(effective_args(s.command())) for s in servers})
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("VLLM_") and k != "VLLM_PORT"}
    if any(getattr(s, "enable_lora", False) for s in servers):
        env.setdefault("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "True")     # set by VLLMServer.start
    return {"vllm": vllm_version(), "args": [json.loads(a) for a in args], "env": env}


def external_runtime(urls: list[str]) -> dict:
    """Runtime identity of servers this process did not launch (CLI --endpoint): their /version answers. Launch flags
    are unknown here and are marked so; a resume must hit servers that report the same."""
    import httpx
    vers = []
    for u in urls:
        base = u.rstrip("/")[:-3] if u.rstrip("/").endswith("/v1") else u.rstrip("/")
        try:
            vers.append(str(httpx.get(base + "/version", timeout=30, trust_env=False).json().get("version")))
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"{u}/version: {e}; cannot identify the serving runtime") from None
    return {"vllm": sorted(set(vers)), "args": "external server: launch flags not known to fw01.gen"}


CODE_PARTS = {"fw01": "fw01/*.py", "grading": ("eval/evallib/graders/basic.py", "eval/evallib/common.py"),
              "serving": ("eval/rsicore/servers.py",), "adapter_export": ("lora_code/primitives/lora.py",
                                                                           "lora_code/primitives/naming.py")}


def code_manifest() -> dict:
    """sha256 (16 hex) per code component a record depends on: the fw01 package, the grading code, the server
    launcher and the PEFT export (audit-02 #16: code_hash() used to scan fw01/*.py only)."""
    out = {}
    for name, pat in CODE_PARTS.items():
        files = sorted((REPO / "fw01").glob("*.py")) if name == "fw01" else [REPO / p for p in pat]
        h = hashlib.sha256()
        for p in files:
            h.update(str(p.relative_to(REPO)).encode())
            h.update(p.read_bytes() if p.exists() else b"<missing>")
        out[name] = h.hexdigest()[:16]
    return out


# ---------------------------------------------------------------- one job
class Job:
    def __init__(self, spec: dict, items: dict):
        self.model = spec["model"]                     # served name (base model or LoRA adapter name)
        self.tok_model = spec.get("tok_model", self.model)
        self.out = Path(spec["out"])
        self.ids = list(spec["ids"])
        self.blocks = [int(b) for b in spec.get("blocks", [0])]
        self.block_n = job_block_n(spec)
        self.mock_skill = spec.get("mock_skill")          # mock only: accuracy offset of this model (rse)
        # mock only (rse.rchain probe): length multiplier - 1; when set, the length stream is paired by (item, seed)
        # across models (a neutral edit then has exactly the zero adapter's lengths)
        self.mock_length = spec.get("mock_length")
        self.cap = int(spec["cap"])
        self.seed = int(spec.get("seed", 42))
        self.dec = dict(DEFAULT_DECODING, **(spec.get("decoding") or {}))
        # spec 'cap_readout' (default True): also decode + grade the answer region of a truncated sample at the cap
        # itself; False (LiveCodeBench: T is decided by finish / n_tok) skips that /detokenize call
        self.orig_caps = sorted({int(c) for c in spec.get("orig_caps", [_P.K16, _P.K32, _P.K64]) if int(c) <= self.cap}
                                | ({self.cap} if spec.get("cap_readout", True) else set()))
        self.bf_caps = sorted({int(c) for c in spec.get("bf", []) if int(c) <= self.cap})
        self.keep_tokens = bool(spec.get("keep_tokens", True))
        if self.bf_caps and not self.keep_tokens:       # the BF pass continues from the kept token ids (C-m4)
            raise SystemExit(f"{spec.get('out')}: BF at {self.bf_caps} needs the token ids; do not pass "
                             "--no-keep-tokens / keep_tokens: false with --bf")
        # E0 split check (audit-02 #17): decode the answer region of every native completion from its token ids and
        # compare it with the server's own reasoning / content split (smoke calibration runs only: one /detokenize
        # per sample)
        self.split_check = bool(spec.get("split_check"))
        self.mock = bool(spec.get("mock"))
        if not self.mock and not spec.get("runtime"):
            raise SystemExit(f"{spec.get('out')}: a real job needs spec['runtime'] (fw01.gen.runtime_identity of its "
                             "servers) for the job lock (audit-02 #16)")
        # endpoint affinity: indices into the endpoint list that may serve this job (a LoRA adapter is loaded only on
        # its own replica; None = any endpoint, e.g. the base model)
        self.ep_idx = [int(x) for x in spec["endpoints"]] if spec.get("endpoints") is not None else None
        # optional dispatch priority per item (higher first; e.g. expected trajectory length, so the longest requests
        # do not start last and leave the replica draining): order only, not part of the job lock
        self.priority = {str(k): float(v) for k, v in (spec.get("priority") or {}).items()}
        self.items = items
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()
        self.meta = {"model": self.model, "cap": self.cap, "blocks": self.blocks, "seed": self.seed,
                     "seed_stride": SEED_STRIDE, "decoding": self.dec, "orig_caps": self.orig_caps,
                     "bf_caps": self.bf_caps, "n_items": len(self.ids), "dataset": spec.get("dataset"),
                     "spec": spec.get("label"), "block_n": self.block_n}
        # what the records in this directory were generated with; a resume must match it exactly (impl-00 #12).
        # Round 2 (codex): the identity carries the weights' fingerprint (model_fingerprint / adapter digest), the
        # items (prompt text and reference: the template version), and the BF protocol
        from fw01 import ladder as LD
        # audit-02 #16: the scorer is part of the identity; spec 'grader' = another scorer's identity string (the
        # LiveCodeBench grader of rse.lcb.score), default the math grader
        self.lock_info = {"grader": spec.get("grader") or grader_version(),
                          "model": self.model, "tok_model": self.tok_model, "cap": self.cap, "seed": self.seed,
                          "seed_stride": SEED_STRIDE, "decoding": self.dec, "orig_caps": self.orig_caps,
                          "dataset": spec.get("dataset"), "pool": spec.get("pool", "pool"),
                          "mock": bool(spec.get("mock")), "identity": spec.get("identity"),
                          "items": items_hash(self.ids, items),
                          "bf_protocol": {"inject": BF_INJECT, "room": LD.BF_ROOM, "trigger_offset": LD.BF_ROOM},
                          # audit-02 #16: the serving runtime (vLLM version, effective launch flags, VLLM_* env)
                          "runtime": spec.get("runtime") or {"mock": True},
                          "split_check": self.split_check, "keep_tokens": self.keep_tokens}
        if self.block_n != BLOCK_N:          # only then: the locks of existing n = 4 job dirs stay unchanged
            self.lock_info["block_n"] = self.block_n
        self._check_lock()
        self._manifest(spec)
        self.recs = self._load()
        if self.keep_tokens and not spec.get("mock"):
            self._repair_tokens()

    def _manifest(self, spec: dict):
        """manifest.json: one entry per launch on this directory, generation and scoring identity kept apart
        (audit-02 #16): generation = runtime + code that produces the token streams and the BF continuations;
        scoring = grader version + grading code. The lock (resume) checks the runtime and the grader; the manifest
        also records the code hashes, so a resume under changed fw01 code is visible in the records."""
        p = self.out / "manifest.json"
        try:
            hist = json.loads(p.read_text()) if p.exists() else []
        except (OSError, json.JSONDecodeError):
            hist = []
        code = code_manifest()
        hist.append({"started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "generation": {"runtime": self.lock_info["runtime"], "code": {k: code[k] for k in
                                                                                    ("fw01", "serving",
                                                                                     "adapter_export")},
                                    "identity": spec.get("identity"), "model": self.model},
                     "scoring": {"grader": self.lock_info["grader"], "code": code["grading"]}})
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(hist, indent=1, default=str))
        os.replace(tmp, p)

    def _repair_tokens(self):
        """Resume safety for the token files (impl-00 round 1, agy MAJOR-4). A process killed while appending a gzip
        member leaves a damaged member; anything appended after it would be unreadable. So before generating:
        (1) rewrite each token file with its readable prefix (atomic replace); (2) a block with a sample whose BF is
        still to run but whose token ids are not readable is dropped from the records, so todo() regenerates it (a
        block whose BF is complete keeps its records; smoke checks that read tokens fail loudly instead).
        A job with nothing left to do (no (item, block) to generate, no BF to run) is skipped: this run appends
        nothing to its token files and needs none of its token ids, so neither (1) nor (2) can change anything
        (readers of a damaged file keep its readable prefix either way: load_tokens / fw01.analyze.load_tokens)."""
        if not self.todo() and not self.bf_todo():
            return
        d = self.out / "tokens"
        have = set()
        for p in (sorted(d.glob("block*.jsonl.gz")) if d.exists() else []):
            good, damaged = [], False
            try:
                with gzip.open(p, "rt") as f:
                    for line in f:
                        try:
                            t = json.loads(line)
                        except json.JSONDecodeError:
                            damaged = True
                            break
                        good.append(line if line.endswith("\n") else line + "\n")
                        have.add((t["id"], int(t["j"])))
            except (EOFError, OSError) as e:
                damaged = True
                print(f"[fw01.gen] {p}: damaged ({e}); keeping its readable prefix", file=sys.stderr)
            if damaged:
                tmp = p.with_name(p.name + ".tmp")
                with gzip.open(tmp, "wt") as f:
                    f.writelines(good)
                os.replace(tmp, p)
        dropped = 0
        pending = {(i, j) for (i, j, c) in self.bf_todo()}     # BF still to run: these samples need their ids
        for i, r in self.recs.items():
            bad = {int(s["j"]) // self.block_n for s in r.get("samples", [])
                   if (i, int(s["j"])) in pending and (i, int(s["j"])) not in have}
            if bad:
                r["samples"] = [s for s in r["samples"] if int(s["j"]) // self.block_n not in bad]
                dropped += len(bad)
        if dropped:
            print(f"[fw01.gen] {self.out}: {dropped} block(s) without readable token ids are regenerated",
                  file=sys.stderr)
            self.compact()          # persisted now (C-m4), not only at the end of the run

    def _check_lock(self):
        p = self.out / "job_lock.json"
        if not p.exists() and (self.out / "records.jsonl").exists():
            raise SystemExit(f"{self.out}: records without a job_lock.json (made by older code or another tool); "
                             "use a new output directory")
        if p.exists():
            old = json.loads(p.read_text())
            diff = {k: (old.get(k), v) for k, v in self.lock_info.items() if old.get(k) != v}
            if diff:
                raise SystemExit(f"{self.out}: existing records were made with different settings {diff}; "
                                 "use a new output directory")
        else:
            p.write_text(json.dumps(self.lock_info, indent=1, default=str))

    def _load(self) -> dict:
        """records.jsonl (later lines win); a truncated last line (killed process) is skipped."""
        recs = {}
        p = self.out / "records.jsonl"
        if p.exists():
            lines = p.read_text().splitlines()
            for n, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    if n == len(lines) - 1:
                        # drop it from the file too, before the next append lands after it (codex r2)
                        print(f"[fw01.gen] {p}: dropping a truncated last line", file=sys.stderr)
                        tmp = p.with_name(p.name + ".tmp")
                        tmp.write_text("".join(x + "\n" for x in lines[:-1]))
                        os.replace(tmp, p)
                        continue
                    raise
                recs[r["id"]] = r
        return recs

    def todo(self) -> list[tuple[str, int]]:
        """(item, block) pairs without exactly the n samples j = nb..nb+n-1 (n = block_n, default 4)."""
        out, n = [], self.block_n
        for i in self.ids:
            js = sorted(int(s["j"]) for s in (self.recs.get(i) or {}).get("samples", []))
            out += [(i, b) for b in self.blocks
                    if [j for j in js if j // n == b] != list(range(n * b, n * b + n))]
        return out

    def bf_todo(self) -> list[tuple[str, int, int]]:
        from fw01 import ladder as LD
        out = []
        for i in self.ids:
            for s in (self.recs.get(i) or {}).get("samples", []):
                for c in self.bf_caps:
                    if LD.bf_triggered(s, c) and str(c) not in (s.get("bf") or {}):
                        out.append((i, int(s["j"]), c))
        return out

    async def save(self, item_id: str):
        async with self.lock:
            r = self.recs[item_id]
            r["samples"].sort(key=lambda s: s["j"])
            with open(self.out / "records.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")

    def compact(self):
        """Rewrite records.jsonl with one line per item (resume appends)."""
        p = self.out / "records.jsonl"
        tmp = p.with_name("records.jsonl.compact.tmp")
        with open(tmp, "w") as f:
            for i in self.ids:
                if i in self.recs:
                    f.write(json.dumps(self.recs[i]) + "\n")
        os.replace(tmp, p)


# ---------------------------------------------------------------- generation
async def gen_block(client, ep: Endpoint, job: Job, tok: Tok, item_id: str, block: int, timeout: float):
    it = job.items[item_id]
    body = {"model": job.model, "messages": it["messages"], "n": job.block_n, "max_tokens": job.cap,
            "temperature": job.dec["temperature"], "top_p": job.dec["top_p"], "top_k": int(job.dec["top_k"]),
            "seed": block_seed(job.seed, block), "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": bool(job.dec.get("thinking", True))}}
    if job.dec.get("min_p") is not None:
        body["min_p"] = job.dec["min_p"]
    async with ep.sem:
        r = await post(client, ep.url + "/chat/completions", body, timeout=timeout)
    close = await tok.close(client, ep, job.tok_model)
    prompt_ids = r.get("prompt_token_ids")
    if job.keep_tokens and job.bf_caps and prompt_ids is None:      # fail now, not hours later in the BF pass
        raise RuntimeError("server did not return prompt_token_ids (needed for the BF continuation)")
    thinking = bool(job.dec.get("thinking", True))
    opener = None if thinking else await tok.open(client, ep, job.tok_model)
    samples, toks = [], []
    chs = sorted(r["choices"], key=lambda c: c.get("index", 0))
    if [c.get("index") for c in chs] != list(range(job.block_n)):
        raise RuntimeError(f"expected choices 0..{job.block_n - 1}, got {[c.get('index') for c in chs]}")
    for k, ch in enumerate(chs):
        msg = ch.get("message") or {}
        ids = ch.get("token_ids")
        if ids is None:
            raise RuntimeError("server did not return token_ids (needs vLLM >= 0.10.2 and return_token_ids)")
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        n_tok, fin = len(ids), ch.get("finish_reason")
        if fin not in ("stop", "length"):
            raise RuntimeError(f"unexpected finish_reason {fin!r} (aborted request?)")
        te = find_sub(ids, close) if thinking else 0
        s = {"j": job.block_n * block + k, "n_tok": n_tok, "finish": fin, "think_end": te, "correct": None,
             "orig": {}, "bf": {}}
        answer = content
        if (not thinking and not content.strip() and reasoning.strip() and find_sub(ids, close) is None
                and "<think>" not in reasoning):
            # thinking off: the whole output is the answer; a reasoning parser that files an output without </think>
            # under reasoning_content must not turn it into a silent 0 (impl-00 round 1, agy MAJOR-3). Only when the
            # model emitted no think tags at all (round 2, agy); the decoded completion is compared with the text that
            # is graded (round 2, codex), and both are counted by the smoke check.
            answer, s["parser_misroute"] = reasoning, True
            dec = await Tok.text(client, ep, job.tok_model, ids)
            s["misroute_text_matches_ids"] = dec.strip() == reasoning.strip()
        s["legacy"] = {"orig": {}}       # the pre-2026-12-05 grader on the same texts (A-1 reproduction only)
        # the native answer region as the server split it (audit-02 #16 / M17: kept with the record, so every grade
        # can be re-derived; the cut answer regions and the BF continuations are kept below)
        s["answer_text"] = answer
        s["orig_text"] = {}
        if fin == "stop":
            s["correct"] = grade(answer, it["reference"])
            s["legacy"]["correct"] = grade_legacy(answer, it["reference"])
            s["empty"] = not answer.strip()             # stopped with no answer text (parser / format problem)
        for c in job.orig_caps:
            if (fin == "stop" and n_tok <= c) or te is None or te > c:
                continue                       # finished within c (graded in full) or thinking still open (= 0)
            if te >= c:                        # closed exactly at the cap: an empty answer region (claude r2 N4)
                s["orig"][str(c)] = 0
                s["legacy"]["orig"][str(c)] = 0
                s["orig_text"][str(c)] = ""
                continue
            # the original scorer grades the answer text after </think>; decode exactly that region (impl-00 #4)
            text = await Tok.text(client, ep, job.tok_model, ids[te:c])
            s["orig"][str(c)] = grade(text, it["reference"])
            s["legacy"]["orig"][str(c)] = grade_legacy(text, it["reference"])
            s["orig_text"][str(c)] = text
        st = stop_state(fin, te, thinking)
        s["state"] = st
        if fin == "length":
            # what the original 16k scorer gives this sample from the server's own split (eval/rsicore/evaluate.py
            # _normalise: a cut inside the thinking scores 0; else the content is graded). Every native length sample,
            # closed or not (impl-00 round 2, codex #5). The thinking test reads the qwen3 parser's split correctly
            # (audit-01 #3: an unterminated thinking is in `reasoning` with an empty `content`)
            ct = thinking and cut_in_thinking(content, reasoning)
            s["orig_server"] = 0 if ct else grade(answer, it["reference"])
            s["legacy"]["orig_server"] = 0 if ct else grade_legacy(answer, it["reference"])
            s["orig_server_closed"] = te is not None
            s["server_cut_thinking"] = bool(ct)
        if job.split_check:
            # audit-02 #17: on THIS native completion, the answer region decoded from the token ids (after </think>;
            # the whole completion with thinking off) must equal the server's answer text, in every stop state; a
            # thinking cut must leave the server's answer text empty
            if st == "cut_thinking":
                ours = ""
            elif te is None:            # thinking on, stopped without ever closing </think>
                ours = ""
            elif fin == "length" and str(n_tok) in s["orig_text"]:
                ours = s["orig_text"][str(n_tok)]
            else:
                ours = await Tok.text(client, ep, job.tok_model, ids[te:]) if te < n_tok else ""
            s["split_check"] = {"state": st, "match": norm_answer(ours) == norm_answer(answer),
                                "server_says_thinking_cut": bool(fin == "length" and thinking
                                                                 and cut_in_thinking(content, reasoning)),
                                "ids_text": ours if norm_answer(ours) != norm_answer(answer) else None}
        if not thinking:
            s["think_tag"] = find_sub(ids, close) is not None    # thinking off must never emit </think> (smoke)
            s["think_open_tag"] = find_sub(ids, opener) is not None   # ... nor open a thinking block
        s["chars"] = {"content": len(content), "reasoning": len(reasoning)}
        samples.append(s)
        if job.keep_tokens:
            toks.append({"id": item_id, "j": s["j"], "prompt": prompt_ids if k == 0 else None, "completion": ids})
    async with job.lock:
        rec = job.recs.setdefault(item_id, {"id": item_id, "samples": []})
        rec["samples"] = [x for x in rec["samples"] if int(x["j"]) // job.block_n != block] + samples
        if prompt_ids is not None:
            rec["n_prompt"] = len(prompt_ids)
        if toks:
            with gzip.open(job.out / "tokens" / f"block{block}.jsonl.gz", "at") as f:
                for t in toks:
                    f.write(json.dumps(t) + "\n")
    await job.save(item_id)


async def bf_one(client, ep: Endpoint, job: Job, tok: Tok, item_id: str, j: int, cap: int, timeout: float,
                 completion: list[int], prompt_ids: list[int]):
    """Forced answer: prompt + the first (cap − 1,024) completion tokens (or all of them, if shorter) + the tokens of
    "\n</think>\n\n" (RP's injection, Paper_Plan §2.5), continued for at most 1,024 tokens through /v1/completions
    with integer token ids (RP L348's BF, K8)."""
    from fw01 import ladder as LD
    it = job.items[item_id]
    trig = LD.bf_trigger(cap)
    inject = await tok.inject(client, ep, job.tok_model)
    cut = completion[:min(len(completion), trig)]     # a triggered sample has no </think> in its first trig tokens
    body = {"model": job.model, "prompt": list(prompt_ids) + list(cut) + list(inject), "max_tokens": LD.BF_ROOM,
            "temperature": job.dec["temperature"], "top_p": job.dec["top_p"], "top_k": int(job.dec["top_k"]),
            "seed": sample_seed(job.seed, j, job.block_n) + 500000}
    async with ep.sem:
        r = await post(client, ep.url + "/completions", body, timeout=timeout)
    ch = r["choices"][0]
    if ch.get("finish_reason") not in ("stop", "length"):      # an aborted continuation is not a zero (codex r2)
        raise RuntimeError(f"BF continuation ended with finish_reason {ch.get('finish_reason')!r}")
    text = ch.get("text") or ""
    v = grade(text, it["reference"])
    async with job.lock:
        for s in job.recs[item_id]["samples"]:
            if int(s["j"]) == j:
                s.setdefault("bf", {})[str(cap)] = v
                s.setdefault("bf_tokens", {})[str(cap)] = int(r.get("usage", {}).get("completion_tokens", 0))
                # the forced answer itself (audit-02 #16 / M17: BF used to keep only its grade and length)
                s.setdefault("bf_text", {})[str(cap)] = text
                s.setdefault("bf_finish", {})[str(cap)] = ch.get("finish_reason")
                s.setdefault("legacy", {}).setdefault("bf", {})[str(cap)] = grade_legacy(text, it["reference"])
    await job.save(item_id)


def load_tokens(job: Job) -> dict:
    """Token files are appended gzip members. Job._repair_tokens rewrites a damaged file to its readable prefix at
    start-up (and regenerates the blocks that lost their ids), so a damaged member here only follows a kill during
    this run; it ends the read of that file and the affected samples are reported as missing for BF."""
    out = {}
    d = job.out / "tokens"
    for p in sorted(d.glob("block*.jsonl.gz")):
        try:
            with gzip.open(p, "rt") as f:
                for line in f:
                    try:
                        t = json.loads(line)
                    except json.JSONDecodeError:
                        break
                    out[(t["id"], int(t["j"]))] = t
                    if t.get("prompt") is not None:
                        out[(t["id"], "prompt")] = t["prompt"]
        except (EOFError, OSError) as e:
            print(f"[fw01.gen] {p}: truncated ({e}); kept what was readable", file=sys.stderr)
    return out


# ---------------------------------------------------------------- scheduler
async def run_jobs(jobs: list[Job], endpoints: list[Endpoint], timeout: float, mock: bool = False):
    import httpx
    if mock:
        return mock_jobs(jobs)
    tok = Tok()
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=256)
    async with httpx.AsyncClient(limits=limits, trust_env=False) as client:
        # generation: interleave jobs so one job's long tail does not idle the GPUs; least-loaded endpoint first
        tasks = [(job, i, b) for job in jobs for (i, b) in job.todo()]
        random.Random(0).shuffle(tasks)
        if any(job.priority for job in jobs):        # stable: the seeded order breaks ties
            tasks.sort(key=lambda t: -t[0].priority.get(t[1], 0.0))
        errs = []

        def allowed(job):
            return [endpoints[k] for k in job.ep_idx] if job.ep_idx is not None else endpoints

        async def one(job, i, b):
            ep = min(allowed(job), key=lambda e: e.inflight)
            ep.inflight += 1
            try:
                await gen_block(client, ep, job, tok, i, b, timeout)
            except Exception as e:  # noqa: BLE001
                errs.append({"job": job.model, "id": i, "block": b, "error": str(e)[:500]})
            finally:
                ep.inflight -= 1
        t0 = time.time()
        for job in jobs:
            (job.out / "tokens").mkdir(exist_ok=True)
        await asyncio.gather(*(one(*t) for t in tasks))
        t_gen = time.time() - t0
        # BF pass (needs the token ids of the triggered samples)
        bf_tasks = []
        for job in jobs:
            todo = job.bf_todo()
            if not todo:
                continue
            toks = load_tokens(job)
            for (i, j, c) in todo:
                comp, pr = toks.get((i, j)), toks.get((i, "prompt"))
                if comp is None or pr is None:
                    errs.append({"job": job.model, "id": i, "j": j, "error": f"BF@{c}: token ids not kept"})
                    continue
                bf_tasks.append((job, i, j, c, comp["completion"], pr))

        async def bone(job, i, j, c, comp, pr):
            ep = min(allowed(job), key=lambda e: e.inflight)
            ep.inflight += 1
            try:
                await bf_one(client, ep, job, tok, i, j, c, timeout, comp, pr)
            except Exception as e:  # noqa: BLE001
                errs.append({"job": job.model, "id": i, "j": j, "error": f"BF@{c}: {str(e)[:400]}"})
            finally:
                ep.inflight -= 1
        await asyncio.gather(*(bone(*t) for t in bf_tasks))
        for job in jobs:
            job.compact()
            # generation-pass and BF-pass wall times apart, and how many blocks this pass generated / lost, so a unit
            # price excludes BF and failed requests (C-m4, fw01.smoke)
            left = set(job.todo())
            n_ok = sum(1 for (j_, i, b) in tasks if j_ is job and (i, b) not in left)
            job.meta.update(seconds=round(time.time() - t0, 1), gen_seconds=round(t_gen, 1),
                            bf_seconds=round(time.time() - t0 - t_gen, 1), blocks_generated=n_ok,
                            blocks_failed=sum(1 for e in errs if e["job"] == job.model and "block" in e),
                            endpoints=[e.url for e in endpoints],
                            finished=time.strftime("%Y-%m-%dT%H:%M:%S"), code=code_hash(),
                            code_manifest=code_manifest(), runtime=job.lock_info["runtime"],
                            incomplete=len(job.todo()), bf_missing=len(job.bf_todo()))
            (job.out / "meta.json").write_text(json.dumps(job.meta, indent=1))
            if errs:
                with open(job.out / "errors.jsonl", "a") as f:
                    for e in errs:
                        if e["job"] == job.model:
                            f.write(json.dumps(e) + "\n")
        return errs


def code_hash() -> str:
    """One hash over code_manifest(): fw01, grading code, server launcher, PEFT export (audit-02 #16)."""
    return hashlib.sha256(json.dumps(code_manifest(), sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- mock (no server): a plausible length / accuracy model
def mock_jobs(jobs: list[Job]) -> list:
    """Deterministic synthetic samples for pipeline tests: per (model, item) an accuracy and a length scale; lengths
    lognormal, truncated at the cap; thinking closes at ~85% of the length; some never close (loops)."""
    from fw01 import ladder as LD
    for job in jobs:
        for (i, b) in job.todo():
            h = int(hashlib.sha256(f"{job.model}|{job.out.parent.name}|{i}".encode()).hexdigest()[:8], 16)
            hi = int(hashlib.sha256(f"item|{i}".encode()).hexdigest()[:8], 16)
            p_item = 0.25 + 0.7 * ((hi % 1000) / 1000)              # item difficulty shared by models
            skill = (h % 200 - 100) / 2000.0                        # ±5 points by model
            if job.mock_skill is not None:                          # rse mock: the candidate's own mock quality
                skill = float(job.mock_skill)
            scale = 6000 + (hi % 9000)
            samples = []
            nb = job.block_n
            for k in range(nb):
                # one random stream per sample seed (as vLLM: the same seed gives the same trajectory at any cap,
                # the cap only cuts it); distinct blocks / seeds never share a stream
                rng = random.Random(h * 1000 + 7919 * sample_seed(job.seed, nb * b + k, nb))
                loop = rng.random() < 0.01
                n = int(rng.lognormvariate(0, 0.6) * scale)
                if job.mock_length is not None:              # paired length stream (rse.rchain probe mock)
                    lrng = random.Random(hi * 1000 + 7919 * sample_seed(job.seed, nb * b + k, nb))
                    loop = lrng.random() < 0.01
                    n = int(lrng.lognormvariate(0, 0.6) * scale * (1.0 + float(job.mock_length)))
                fin = (not loop) and n <= job.cap
                n_tok = n if fin else job.cap
                te = None if loop else int(n * 0.85)
                if te is not None and te > n_tok:
                    te = None
                if not job.dec.get("thinking", True):
                    te = 0                     # thinking off: the whole completion is the answer (as gen_block)
                u_corr, u_orig, u_bf = rng.random(), rng.random(), rng.random()   # drawn whatever the cap
                corr = int(u_corr < min(max(p_item + skill, 0), 1)) if fin else None
                s = {"j": nb * b + k, "n_tok": n_tok, "finish": "stop" if fin else "length",
                     "think_end": te, "correct": corr, "orig": {}, "bf": {}}
                if fin:
                    s["empty"] = False
                for c in job.orig_caps:
                    if (fin and n_tok <= c) or te is None or te > c:
                        continue
                    s["orig"][str(c)] = int(u_orig < 0.5 * (p_item + skill))
                if not fin and te is not None and te <= job.cap and str(job.cap) in s["orig"]:
                    s["orig_server"] = s["orig"][str(job.cap)]
                if not job.dec.get("thinking", True):
                    s["think_end"], s["think_tag"], s["think_open_tag"] = 0, False, False
                s["state"] = stop_state(s["finish"], s["think_end"], bool(job.dec.get("thinking", True)))
                if job.split_check:          # mock: no server text to compare; recorded as such
                    s["split_check"] = {"state": s["state"], "match": True, "mock": True}
                for c in job.bf_caps:
                    if LD.bf_triggered(s, c):
                        s["bf"][str(c)] = int(u_bf < 0.3)
                samples.append(s)
            rec = job.recs.setdefault(i, {"id": i, "samples": []})
            rec["samples"] = [x for x in rec["samples"] if int(x["j"]) // nb != b] + samples
        job.compact()
        job.meta.update(mock=True, code=code_hash(), incomplete=0, bf_missing=0, gen_seconds=0.0, bf_seconds=0.0,
                        blocks_generated=len(job.ids) * len(job.blocks), blocks_failed=0)
        (job.out / "meta.json").write_text(json.dumps(job.meta, indent=1))
    return []


# ---------------------------------------------------------------- CLI
def math_template() -> str:
    """The project's math prompt (eval/configs/tasks.yaml templates.math_cot; MathTask.units): one user message, no
    system message. Read from the config so a template change upstream is picked up, never retyped here."""
    import yaml
    return yaml.safe_load((REPO / "eval" / "configs" / "tasks.yaml").read_text())["templates"]["math_cot"]


def load_items(dataset: str, ids: list[str], pool: str = "pool") -> dict:
    from evallib.common import load_items as _li
    rows = _li(dataset, pool=pool, ids=ids)
    tpl = math_template()
    for r in rows:                     # processed simple_math_* rows carry messages = null (MathTask renders them)
        if not r.get("messages"):
            r["messages"] = [{"role": "user", "content": tpl.format(problem=r["prompt"])}]
    got = {r["id"]: r for r in rows}
    missing = [i for i in ids if i not in got]
    if missing:
        raise SystemExit(f"{dataset}: {len(missing)} ids not found (first {missing[:3]})")
    return got


def build_jobs(specs: list[dict], mock: bool = False) -> list[Job]:
    jobs, cache = [], {}
    for s in specs:
        ids = s["ids"] if isinstance(s["ids"], list) else json.loads(Path(s["ids"]).read_text())
        s = dict(s, ids=ids, mock=bool(mock))
        if mock:
            items = {i: {"messages": [], "reference": "0"} for i in ids}
        else:
            key = (s.get("dataset", "simple_math_pool"), s.get("pool", "pool"))
            if key not in cache:
                cache[key] = {}
            need = [i for i in ids if i not in cache[key]]
            if need:
                cache[key].update(load_items(key[0], need, key[1]))
            items = {i: cache[key][i] for i in ids}
        jobs.append(Job(s, items))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", help="JSON file: {'endpoints': [...], 'jobs': [job, ...]} (job keys as below)")
    ap.add_argument("--endpoint", action="append", default=[])
    ap.add_argument("--model")
    ap.add_argument("--dataset", default="simple_math_pool")
    ap.add_argument("--pool", default="pool")
    ap.add_argument("--ids-file")
    ap.add_argument("--out")
    ap.add_argument("--cap", type=int, default=_P.K64)
    ap.add_argument("--blocks", default="0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--orig-caps", default=f"{_P.K16},{_P.K32},{_P.K64}")
    ap.add_argument("--bf", default="", help="caps whose BF pass to run, e.g. 65536 or 16384,65536")
    ap.add_argument("--no-keep-tokens", action="store_true")
    ap.add_argument("--concurrency", type=int, default=32, help="requests in flight per endpoint (each n = 4)")
    ap.add_argument("--timeout", type=float, default=4 * 3600)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    if a.no_keep_tokens and a.bf:
        ap.error("--no-keep-tokens cannot be combined with --bf: the BF pass continues from the kept token ids")
    if a.spec:
        spec = json.loads(Path(a.spec).read_text())
        endpoints, specs = spec.get("endpoints", a.endpoint), spec["jobs"]
    else:
        dec = {"thinking": a.thinking == "on"}
        for k, v in (("temperature", a.temperature), ("top_p", a.top_p), ("top_k", a.top_k)):
            if v is not None:
                dec[k] = v
        specs = [{"model": a.model, "dataset": a.dataset, "pool": a.pool, "ids": a.ids_file, "out": a.out,
                  "cap": a.cap, "blocks": [int(b) for b in a.blocks.split(",")], "seed": a.seed, "decoding": dec,
                  "orig_caps": [int(c) for c in a.orig_caps.split(",") if c],
                  "bf": [int(c) for c in a.bf.split(",") if c], "keep_tokens": not a.no_keep_tokens}]
        endpoints = a.endpoint
    if not a.mock:          # servers this CLI did not start: identified by their /version (audit-02 #16)
        rt = external_runtime(endpoints) if endpoints else None
        specs = [dict(s, runtime=s.get("runtime") or rt) for s in specs]
    jobs = build_jobs(specs, mock=a.mock)
    eps = [Endpoint(u, a.concurrency) for u in endpoints]
    if not eps and not a.mock:
        raise SystemExit("no --endpoint")
    errs = asyncio.run(run_jobs(jobs, eps, a.timeout, mock=a.mock))
    for job in jobs:
        print(json.dumps({"out": str(job.out), "items": len(job.recs), "incomplete": len(job.todo()),
                          "bf_missing": len(job.bf_todo())}), flush=True)
    if errs:
        print(f"[fw01.gen] {len(errs)} errors (errors.jsonl in each job dir)", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
