"""Minimal async client for OpenAI-compatible /v1/chat/completions endpoints (vLLM, oracle server).

* concurrency via asyncio.Semaphore, retries with exponential backoff (429 / 5xx / network errors)
* on-disk cache: eval/.cache/gen/<sha256>.json, keyed on (model, lora, cache_tag, request payload)
  -> give every checkpoint a unique served model name or --cache-tag, otherwise generations collide.
  Only successful (HTTP 200) responses are cached: a rerun re-sends exactly the failed requests.
* (2026-12-12, audit) owner_tag(): run_eval.py --cache-owner <config hash> (eval_tasks.sh passes ACC_CONFIG_HASH,
  set for every model run_accuracy.sh evaluates) adds '|cfg=<hash>' to the cache tag, so an owner-tagged run never
  reuses generations cached without that tag (older runs, another config under the same served name). --adopt-cache
  (eval_tasks.sh: the name is listed in ACC_ADOPT_CACHE; '1' = bf16 and q0) reuses the untagged cache instead: meant
  ONLY for the already finished BF16 / Q_0 noise-step generations of the same checkpoints.
* (2026-12-12) max_inflight_seqs: requests weighted by their n (one vLLM sequence per sample) so the client never
  holds more sequences in flight than the server runs at once (data-parallel engines x --max-num-seqs); without it a
  2-GPU server with five tasks at once would queue thousands of sequences server-side and requests would hit the
  timeout and be resubmitted (lost work). Pure flow control: payloads, seeds and sampling are unchanged. (audit)
  FIFO admission (a large-n request at the head is never overtaken by small ones), and a request gives its slots
  (sequence cap and concurrency) back while it sleeps between retries.
* (2026-12-12, audit) timeout_retries (default 1): a request that hit the read timeout is retried at most this many
  times (other retryable errors: `retries`). Worst-case stall of one request: (1 + timeout_retries) x timeout + the
  backoff sleeps (at most retries x 61 s); eval_tasks.sh: 2 x 14400 s + ~6 min, about 8.1 h (was up to 7 x timeout).
* Keep-alive pool sized to the concurrency (was 64); cache temp files unique per process.
* the API key (if any) is read from an environment variable whose NAME is configurable; it is never
  written to disk or to results.
"""
from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import os
import random
import time
from pathlib import Path

import httpx

from .common import CACHE_DIR


def owner_tag(owner: str | None, adopt: bool = False) -> str:
    """(2026-12-12, audit) the extra cache tag of an owner-tagged run: '|cfg=<owner>', or '' when adopting the
    untagged cache (or without an owner, as before)."""
    return "" if not owner or adopt else f"|cfg={owner}"


class SeqLimiter:
    """(2026-12-12) weighted FIFO semaphore: acquire(w) waits until w more units fit under the limit (w clamped to
    it) AND every earlier waiter has been admitted (no overtaking: a large w at the head blocks later small ones)."""

    def __init__(self, limit: int):
        self.limit, self.used = max(1, int(limit)), 0
        self.waiters = collections.deque()          # (w, future)

    async def acquire(self, w: int) -> int:
        w = max(1, min(int(w), self.limit))
        if not self.waiters and self.used + w <= self.limit:
            self.used += w
            return w
        fut = asyncio.get_running_loop().create_future()
        self.waiters.append((w, fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():   # admitted, then cancelled: give the units back
                self.used -= w
                self._wake()
            else:
                try:
                    self.waiters.remove((w, fut))
                except ValueError:
                    pass
                self._wake()
            raise
        return w

    def _wake(self):
        while self.waiters and self.used + self.waiters[0][0] <= self.limit:
            w, fut = self.waiters.popleft()
            if fut.done():
                continue
            self.used += w
            fut.set_result(None)

    async def release(self, w: int):
        self.used -= w
        self._wake()


def cache_key(payload: dict, tag: str) -> str:
    blob = json.dumps({"payload": payload, "tag": tag}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class ChatClient:
    def __init__(self, endpoint: str, concurrency: int = 32, retries: int = 6, timeout: float = 3600,
                 api_key_env: str | None = "OPENAI_API_KEY", use_cache: bool = True, cache_tag: str = "",
                 cache_dir: Path = CACHE_DIR / "gen", max_inflight_seqs: int | None = None,
                 timeout_retries: int = 1):
        ep = endpoint.rstrip("/")
        if not ep.endswith("/chat/completions"):
            ep = ep + ("/chat/completions" if ep.endswith("/v1") else "/v1/chat/completions")
        self.url = ep
        self.concurrency = concurrency
        self.sem = None  # created inside the running event loop (run_all)
        self.retries = retries
        self.timeout = timeout
        key = os.environ.get(api_key_env) if api_key_env else None
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.use_cache = use_cache
        self.cache_tag = cache_tag
        self.cache_dir = cache_dir
        self.stats = {"requests": 0, "cache_hits": 0, "retries": 0, "failures": 0, "timeouts": 0}
        self.timeout_retries = timeout_retries            # 2026-12-12 (audit): read-timeout retries are capped
        self.max_inflight_seqs = max_inflight_seqs      # 2026-12-12: None = no sequence cap (as before)
        self.seqs = None

    def _cache_path(self, k):
        return self.cache_dir / k[:2] / f"{k}.json"

    async def chat(self, client: httpx.AsyncClient, payload: dict) -> dict:
        k = cache_key(payload, self.cache_tag)
        cp = self._cache_path(k)
        if self.use_cache and cp.exists():
            self.stats["cache_hits"] += 1
            resp = json.loads(cp.read_text())
            resp["_cached"] = True                       # 2026-12-12: per-task usage counts (never written back)
            return resp
        delay = 1.0
        last_err = None
        n_timeouts = 0
        for attempt in range(self.retries + 1):
            retry = False
            w = await self.seqs.acquire(payload.get("n") or 1) if self.seqs is not None else 0
            try:
                async with self.sem:
                    try:
                        t0 = time.time()
                        r = await client.post(self.url, json=payload, headers=self.headers, timeout=self.timeout)
                        if r.status_code == 200:
                            resp = r.json()
                            resp["_latency_s"] = round(time.time() - t0, 3)
                            self.stats["requests"] += 1
                            if self.use_cache:
                                cp.parent.mkdir(parents=True, exist_ok=True)
                                tmp = cp.with_name(f"{cp.stem}.{os.getpid()}.tmp")   # 2026-12-12: per process
                                tmp.write_text(json.dumps(resp, ensure_ascii=False))
                                tmp.replace(cp)
                            return resp
                        last_err = f"HTTP {r.status_code}: {r.text[:500]}"
                        retry = r.status_code >= 500 or r.status_code in (408, 409, 429)   # else client error
                    except httpx.ReadTimeout as e:
                        last_err = f"{type(e).__name__}: {e}"
                        self.stats["timeouts"] += 1
                        n_timeouts += 1
                        retry = n_timeouts <= self.timeout_retries
                    except (httpx.HTTPError, json.JSONDecodeError) as e:
                        last_err = f"{type(e).__name__}: {e}"
                        retry = True
            finally:
                if self.seqs is not None:
                    await self.seqs.release(w)
            if not retry or attempt >= self.retries:
                break
            self.stats["retries"] += 1
            await asyncio.sleep(delay + random.random())   # 2026-12-12 (audit): no slot held while sleeping
            delay = min(delay * 2, 60)
        self.stats["failures"] += 1
        return {"_error": last_err}

    async def run_all(self, payloads: list[dict], progress: bool = True) -> list[dict]:
        self.sem = asyncio.Semaphore(self.concurrency)
        self.seqs = SeqLimiter(self.max_inflight_seqs) if self.max_inflight_seqs else None
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=max(64, self.concurrency))
        async with httpx.AsyncClient(limits=limits, trust_env=False) as client:
            tasks = [self.chat(client, p) for p in payloads]
            if not progress:
                return await asyncio.gather(*tasks)
            from tqdm.asyncio import tqdm_asyncio
            return await tqdm_asyncio.gather(*tasks, mininterval=2)

    async def run_groups(self, groups: list) -> dict:
        """(2026-12-12) several request lists (one per task) on ONE semaphore / sequence cap / connection pool, all in
        flight together; returns {name: (responses, seconds from the start until the group's last response)}.
        groups: [(name, payloads), ...]; requests are created in this order (FIFO admission: the first group's
        requests go out first). (audit) Nothing is graded inside the event loop: the caller grades after it ends
        (graders with signal-based timeouts stay on the main thread and no grading stalls request scheduling)."""
        self.sem = asyncio.Semaphore(self.concurrency)
        self.seqs = SeqLimiter(self.max_inflight_seqs) if self.max_inflight_seqs else None
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=max(64, self.concurrency))
        t0 = time.time()
        out = {}
        async with httpx.AsyncClient(limits=limits, trust_env=False) as client:
            async def one(name, payloads):
                resps = await asyncio.gather(*[self.chat(client, p) for p in payloads])
                out[name] = (resps, time.time() - t0)
            await asyncio.gather(*[one(n, ps) for n, ps in groups])
        return out


def choice_view(resp: dict) -> list[dict]:
    """Normalize a chat completion into a list of {content, reasoning, tool_calls, finish_reason}."""
    if "_error" in resp:
        return []
    out = []
    for ch in resp.get("choices", []):
        m = ch.get("message") or {}
        out.append({
            "content": m.get("content") or "",
            "reasoning": m.get("reasoning_content") or m.get("reasoning") or None,
            "tool_calls": m.get("tool_calls") or [],
            "finish_reason": ch.get("finish_reason"),
        })
    return out
