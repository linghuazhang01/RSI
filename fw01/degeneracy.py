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


async def answers(client, ep, model: str, timeout: float = 1800, decoding: dict | None = None,
                  prompts: list | None = None) -> list:
    """Degeneracy reasons of `model` on the 20 prompts (one greedy answer each), through fw01.gen's HTTP helper.
    decoding / prompts (rse iter-1 v3 rule): another cap or a subset of PROMPTS; the defaults are the v2 guard's."""
    import asyncio

    from fw01.gen import post
    dec = dict(DECODING if decoding is None else decoding)
    plist = PROMPTS if prompts is None else list(prompts)

    async def one(p):
        body = {"model": model, "messages": [{"role": "user", "content": p}], "n": 1,
                "max_tokens": dec["max_tokens"], "temperature": dec["temperature"],
                "top_p": dec["top_p"], "seed": dec["seed"],
                "chat_template_kwargs": {"enable_thinking": dec["thinking"]}}
        async with ep.sem:
            r = await post(client, ep.url + "/chat/completions", body, timeout=timeout)
        ch = r["choices"][0]
        msg = ch.get("message") or {}
        return classify(msg.get("content"), msg.get("reasoning_content") or msg.get("reasoning"),
                        ch.get("finish_reason"))
    return list(await asyncio.gather(*(one(p) for p in plist)))


# ---------------------------------------------------------------- v3 rule (rse iter-1, research-plan/iter-1 §3.1)
# The v2 rule above stays as it is for FW-01 (guard_hash() unchanged). iter-0 showed that on Qwen3.5-9B the parent
# itself is flaky on the 20 prompts (1 / 4 / 3 / 2 bad prompts in four runs: open-ended prompts think past 4,096 tokens
# and batched greedy decoding is not reproducible), so "bad on >= 2 prompts and on more than the parent's one run"
# rejected ~80% of the candidates. v3: the parent answers the 20 prompts V3_PARENT_RUNS times (greedy, 16,384 tokens);
# the stable set = the prompts on which the parent is fine in every run (fewer than V3_MIN_STABLE: stop and add prompts);
# a candidate answers the stable prompts once and is rejected iff it is bad (empty / cap / loop, the v2 classify())
# on >= V3_REJECT_MIN of them. The stable set, the parent runs and the rule are hashed (calibration_hash) into every
# verdict; all scoring stages of one run must use the same calibration file.
V3_PARENT_RUNS = 8
V3_MAX_TOKENS = 16384
V3_MIN_STABLE = 12
V3_REJECT_MIN = 3
DECODING_V3 = dict(DECODING, max_tokens=V3_MAX_TOKENS)
GUARD_VERSION_V3 = ("v3: parent x8 greedy at 16384 tokens; stable = fine in all 8 runs (>= 12 prompts); candidate once "
                    "on the stable set; reject iff bad (empty / cap / loop, loop rule v2) on >= 3 stable prompts")


def rule_v3() -> dict:
    return {"version": GUARD_VERSION_V3, "parent_runs": V3_PARENT_RUNS, "decoding": DECODING_V3,
            "min_stable": V3_MIN_STABLE, "reject_min": V3_REJECT_MIN,
            "loop": [LOOP_MIN_CHARS, LOOP_MIN_REPEATS, LOOP_MAX_UNIT, COMPRESS_RATIO, GUARD_VERSION],
            "prompts_sha256": hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest()[:16]}


def calibration_hash(cal: dict) -> str:
    body = {k: cal.get(k) for k in ("rule", "parent_runs", "stable")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


class CalibrationError(RuntimeError):
    pass


def calibrate_v3(parent_runs: list) -> dict:
    """parent_runs: V3_PARENT_RUNS lists of 20 classify() reasons. -> calibration record (stable prompt indices,
    the runs, the rule, its hash). Fewer than V3_MIN_STABLE stable prompts raises CalibrationError."""
    runs = [list(r) for r in parent_runs]
    if len(runs) != V3_PARENT_RUNS or any(len(r) != len(PROMPTS) for r in runs):
        raise CalibrationError(f"v3 calibration needs {V3_PARENT_RUNS} parent runs of {len(PROMPTS)} prompts, got "
                               f"{[len(r) for r in runs]}")
    stable = [k for k in range(len(PROMPTS)) if all(r[k] is None for r in runs)]
    cal = {"rule": rule_v3(), "parent_runs": runs, "stable": stable,
           "parent_bad_per_run": [sum(1 for x in r if x) for r in runs],
           "flaky": [k for k in range(len(PROMPTS)) if any(r[k] for r in runs)]}
    cal["hash"] = calibration_hash(cal)
    if len(stable) < V3_MIN_STABLE:
        raise CalibrationError(f"only {len(stable)} stable prompts (the parent is fine in all {V3_PARENT_RUNS} runs on "
                               f"{stable}); v3 needs >= {V3_MIN_STABLE}: add prompts and recalibrate "
                               f"(bad per run {cal['parent_bad_per_run']})")
    return cal


def verify_calibration(cal: dict) -> str:
    """Recompute the hash of a stored calibration (and its rule against this code); returns the hash or raises.
    The stable set is re-derived from the stored parent runs (exactly V3_PARENT_RUNS runs of len(PROMPTS) reasons): a
    record whose 'stable' list is not what its own parent runs give (e.g. empty runs with a made-up list) fails."""
    if not cal or cal.get("rule") != json.loads(json.dumps(rule_v3())):
        raise CalibrationError("the calibration was made under another v3 rule / prompt list / decoding")
    runs = cal.get("parent_runs")
    if (not isinstance(runs, list) or len(runs) != V3_PARENT_RUNS
            or any(not isinstance(r, list) or len(r) != len(PROMPTS) for r in runs)):
        raise CalibrationError(f"calibration must keep {V3_PARENT_RUNS} parent runs of {len(PROMPTS)} reasons each "
                               f"(got {[len(r) for r in runs] if isinstance(runs, list) else type(runs).__name__})")
    derived = [k for k in range(len(PROMPTS)) if all(r[k] is None for r in runs)]
    if list(cal.get("stable") or []) != derived:
        raise CalibrationError(f"stored stable set {cal.get('stable')} is not the one its parent runs give {derived}")
    h = calibration_hash(cal)
    if h != cal.get("hash"):
        raise CalibrationError(f"calibration hash mismatch (stored {cal.get('hash')}, recomputed {h})")
    if len(cal.get("stable") or []) < V3_MIN_STABLE:
        raise CalibrationError("calibration has fewer than V3_MIN_STABLE stable prompts")
    return h


def stable_prompts(cal: dict) -> list[str]:
    return [PROMPTS[k] for k in cal["stable"]]


def verdict_v3(cand: list, cal: dict) -> dict:
    """cand = classify() reasons of the candidate on the stable prompts (in cal['stable'] order)."""
    if len(cand) != len(cal["stable"]):
        raise ValueError(f"v3 verdict needs one reason per stable prompt ({len(cal['stable'])}), got {len(cand)}")
    nb = sum(1 for r in cand if r)
    return {"n_bad": nb, "n_stable": len(cal["stable"]), "reject": nb >= V3_REJECT_MIN, "reasons_cand": list(cand),
            "stable": list(cal["stable"]), "calibration": cal["hash"], "guard": "v3"}
