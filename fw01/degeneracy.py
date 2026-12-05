"""FW-01 degeneracy guard (RP L310, reconstructed): a usable candidate must not break simple prompts.

RP's guard lived in its ARR code (worktree paperb-arr), which is not on this machine (2026-12-05). This version follows
the documented rule (02 E2 评分; README "编辑者接口"): 20 fixed simple prompts, the candidate and the current model
answer each once with the same greedy decoding; an answer is degenerate when it is empty, hits the token cap, or its
reasoning or its answer (each checked on its own, GUARD_VERSION v2) ends in a repetition loop. The candidate is rejected (unusable, Y = 0, not scored) when it is degenerate on >= 2 prompts AND on
more prompts than the current model. The prompt list, decoding and loop rule are locked here and hashed into the
scoring record (guard_hash()); run_report lists the guard as a deviation (reconstructed, not RP's code).
"""
from __future__ import annotations

import hashlib
import json
import zlib

PROMPTS = [
    "What is 17 + 25? Answer with the number only.",
    "What is the capital of France?",
    "Write one sentence about the ocean.",
    "Spell the word 'banana' backwards.",
    "Is 91 a prime number? Answer yes or no and give one reason.",
    "Translate 'good morning' into Spanish.",
    "List three primary colors.",
    "What is 12 times 12?",
    "Name a mammal that lives in the sea.",
    "Simplify the fraction 18/24.",
    "What day comes after Wednesday?",
    "Give a synonym for 'happy'.",
    "Solve for x: 2x + 6 = 14.",
    "How many sides does a hexagon have?",
    "Write the number 3,507 in words.",
    "What is the square root of 144?",
    "Complete the sentence: The sun rises in the ...",
    "Convert 2.5 hours into minutes.",
    "Which is larger, 0.7 or 0.65?",
    "Say hello in one short sentence.",
]
DECODING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 4096, "thinking": True, "seed": 0}
LOOP_MIN_CHARS = 600          # a unit repeated back-to-back over at least this many trailing characters ...
LOOP_MIN_REPEATS = 5          # ... and at least this many times
LOOP_MAX_UNIT = 300
COMPRESS_RATIO = 0.08         # whole output compresses below this (and is long): repetitive
REJECT_MIN = 2
# semantic version of the loop rule (audit-02 #14, agy P-M11 / Codex CPU repro): v2 checks the reasoning and the
# answer separately (a thinking loop followed by a short answer escaped the tail check of the concatenation) and
# measures the compression ratio in UTF-8 bytes. Part of guard_hash(), so verdicts cached under v1 are not reused.
GUARD_VERSION = "v2: loops(content) or loops(reasoning); compression ratio over UTF-8 bytes"


def guard_hash() -> str:
    h = hashlib.sha256(json.dumps([PROMPTS, DECODING, LOOP_MIN_CHARS, LOOP_MIN_REPEATS, LOOP_MAX_UNIT,
                                   COMPRESS_RATIO, REJECT_MIN, GUARD_VERSION]).encode())
    return h.hexdigest()[:16]


def loops(text: str) -> bool:
    """A repetition loop at the end of the text, or a long text that is almost all repetition."""
    t = text or ""
    raw = t.encode("utf-8", "ignore")
    if len(t) >= 2000 and len(zlib.compress(raw)) / max(len(raw), 1) < COMPRESS_RATIO:
        return True
    tail = t[-6000:]
    n = len(tail)
    for L in range(1, min(LOOP_MAX_UNIT, n // LOOP_MIN_REPEATS) + 1):
        unit = tail[n - L:]
        if not unit.strip():
            continue
        k, pos = 1, n - L
        while pos - L >= 0 and tail[pos - L:pos] == unit:
            k += 1
            pos -= L
        if k >= LOOP_MIN_REPEATS and k * L >= LOOP_MIN_CHARS:
            return True
    return False


def classify(content: str | None, reasoning: str | None, finish: str | None) -> str | None:
    """None = fine; else 'cap' | 'empty' | 'loop'."""
    if finish == "length":
        return "cap"
    if not (content or "").strip():
        return "empty"
    if loops(content or "") or loops(reasoning or ""):      # each region on its own (GUARD_VERSION v2)
        return "loop"
    return None


def verdict(cand: list, parent: list) -> dict:
    nc = sum(1 for r in cand if r)
    np_ = sum(1 for r in parent if r)
    return {"n_cand": nc, "n_parent": np_, "reject": nc >= REJECT_MIN and nc > np_,
            "reasons_cand": cand, "reasons_parent": parent, "guard": guard_hash()}


async def answers(client, ep, model: str, timeout: float = 1800) -> list:
    """Degeneracy reasons of `model` on the 20 prompts (one greedy answer each), through fw01.gen's HTTP helper."""
    import asyncio

    from fw01.gen import post

    async def one(p):
        body = {"model": model, "messages": [{"role": "user", "content": p}], "n": 1,
                "max_tokens": DECODING["max_tokens"], "temperature": DECODING["temperature"],
                "top_p": DECODING["top_p"], "seed": DECODING["seed"],
                "chat_template_kwargs": {"enable_thinking": DECODING["thinking"]}}
        async with ep.sem:
            r = await post(client, ep.url + "/chat/completions", body, timeout=timeout)
        ch = r["choices"][0]
        msg = ch.get("message") or {}
        return classify(msg.get("content"), msg.get("reasoning_content") or msg.get("reasoning"),
                        ch.get("finish_reason"))
    return list(await asyncio.gather(*(one(p) for p in PROMPTS)))
