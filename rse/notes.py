"""Experience notes written by M_0 from the attribution cards (idea §2.7, U3; plan §2.2) and their script validator.

M_0 reads all cards (8 editor + 8 random) and the ledger and writes the notes: <= 1,500 tokens; entries
    [编辑类] or [流程类] 条件 → 结论 → 证据（数字与区间）→ 置信度 / 建议
about half edit-type entries, half process entries; no problem text or answer. The validator checks:
  leak       exact-string (any problem's full text; any non-numeric reference answer of >= 6 chars; any problem id)
             and 8-gram overlap (word 8-grams of any problem text) against E_a, E_b, S, P problems;
  numbers    every number in the notes is traceable to the cards / ledger text (same value at 2 decimals, or the
             1-decimal rounding of one, or an integer that occurs there);
  证据不足   an entry quoting an interval that crosses 0 carries 证据不足;
  format     entries with the arrow structure; |edit - process| <= 1, both present;
  length     <= 1,500 tokens.
On failure M_0 is re-prompted with the violations, at most EXP_NOTES_RETRIES times; then the stage fails. Every
attempt and its violations are logged (the violation rate is a diagnostic, plan §3).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from rse import config as C
from rse.note import token_count

NUM = re.compile(r"(?<![A-Za-z_\d.])[+-]?\d+(?:\.\d+)?")
INTERVAL = re.compile(r"\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]")
ENTRY = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+(.*)$")

PROMPT = """You are the model whose weights were edited. Below are the attribution cards of the history pool: {n_ed}
candidate edits written by earlier sessions of yourself and {n_rnd} matched random directions (same modules, ranks and
norms), each scored on held-out problems, plus the evidence ledger that aggregates them. Write EXPERIENCE NOTES for the
next editing sessions.

Rules:
- At most {max_tok} tokens in total.
- Each entry is one bullet line of the form
  - [编辑类] condition → conclusion → evidence (numbers and intervals copied from the cards / ledger) → confidence / advice
  or the same with [流程类]. [编辑类] entries say which kinds of edits work where; [流程类] entries say how to find good
  edits (diagnosis, tools, checks). Write about as many [编辑类] as [流程类] entries.
- Copy every number exactly as it appears in the cards or ledger; do not compute new numbers.
- If an interval you cite contains 0, the entry must say 证据不足.
- Never quote a problem, an answer or a problem id.

{cards}

{ledger}
"""


def allowed_numbers(*texts: str) -> set[float]:
    out = set()
    for t in texts:
        for x in NUM.findall(t):
            try:
                out.add(round(float(x), 2))
            except ValueError:
                pass
    return out


def number_ok(x: float, allowed: set[float]) -> bool:
    x = round(x, 2)
    if x in allowed or -x in allowed:
        return True
    return any(abs(round(a, 1) - x) < 1e-9 or abs(round(-a, 1) - x) < 1e-9 for a in allowed)


def ngrams(text: str, n: int = 8) -> set[tuple]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[k:k + n]) for k in range(len(w) - n + 1)}


class LeakIndex:
    def __init__(self, items: dict[str, dict]):
        """items = {id: {"prompt", "reference"}}."""
        self.texts = [" ".join(str(v.get("prompt") or "").split()).lower() for v in items.values()]
        self.answers = {str(v.get("reference") or "").strip() for v in items.values()}
        self.answers = {a for a in self.answers if len(a) >= 6 and not re.fullmatch(r"[+-]?\d+(\.\d+)?", a)}
        self.grams = set()
        for t in self.texts:
            self.grams |= ngrams(t)
        self.ids = {i.split("/", 1)[-1] for i in items}

    def check(self, notes: str) -> list[str]:
        low = " ".join(notes.split()).lower()
        out = []
        for t in self.texts:
            if len(t) >= 20 and t in low:
                out.append("a problem text appears verbatim")
                break
        hit = [a for a in self.answers if a in notes]
        if hit:
            out.append(f"{len(hit)} reference answer string(s) appear")
        g = ngrams(notes) & self.grams
        if g:
            out.append(f"{len(g)} word 8-gram(s) shared with problem texts, e.g. {' '.join(sorted(g)[0])!r}")
        if any(i in notes for i in self.ids):
            out.append("a problem id appears")
        return out


def entries(notes: str) -> list[str]:
    return [m.group(1) for m in (ENTRY.match(x) for x in notes.splitlines()) if m]


def validate(notes: str, allowed: set[float], leak: LeakIndex | None) -> dict:
    v = {"leak": [], "numbers": [], "insufficient": [], "format": [], "length": []}
    n = token_count(notes)
    if n > C.EXP_NOTES_MAX_TOKENS:
        v["length"].append(f"{n} tokens > {C.EXP_NOTES_MAX_TOKENS}")
    if leak is not None:
        v["leak"] = leak.check(notes)
    for x in NUM.findall(notes):
        if not number_ok(float(x), allowed):
            v["numbers"].append(f"{x} not found in the cards / ledger")
    es = entries(notes)
    ned = sum(1 for e in es if "[编辑类]" in e)
    npr = sum(1 for e in es if "[流程类]" in e)
    if not es:
        v["format"].append("no bullet entries")
    for e in es:
        if e.count("→") < 3 or ("[编辑类]" not in e and "[流程类]" not in e):
            v["format"].append(f"entry not in the form [类] 条件 → 结论 → 证据 → 建议: {e[:60]!r}")
        for a, b in INTERVAL.findall(e):
            if float(a) <= 0.0 <= float(b) and C.INSUFFICIENT not in e:
                v["insufficient"].append(f"interval [{a}, {b}] crosses 0 without {C.INSUFFICIENT}: {e[:60]!r}")
    if es and (ned == 0 or npr == 0 or abs(ned - npr) > 1):
        v["format"].append(f"{ned} [编辑类] vs {npr} [流程类] entries (about half each, both present)")
    v["ok"] = not any(v[k] for k in ("leak", "numbers", "insufficient", "format", "length"))
    v["tokens"] = n
    return v


def problem_items(mock: bool) -> dict:
    """E_a, E_b, S, P problems for the leak scan (texts stay in this process; nothing is written)."""
    from rse import sets as SE
    ids = []
    for r in ("E_a", "E_b", "S", "P"):
        ids += SE.role(r)
    try:
        from lora_code.common import load_records
        recs = load_records("simple_math_pool", ids)
        return {i: {"prompt": (recs.get(i) or {}).get("prompt"), "reference": (recs.get(i) or {}).get("reference")}
                for i in ids}
    except Exception as e:  # noqa: BLE001
        if not mock:
            raise SystemExit(f"rse.notes: problem texts not readable for the leak scan ({e})") from None
        return {i: {"prompt": "", "reference": ""} for i in ids}


# ---------------------------------------------------------------- writers
def mock_writer(cards_md: str, ledger: dict, attempt: int, inject_violation: bool = False) -> str:
    """Deterministic notes built from the ledger rows (numbers copied verbatim); inject_violation makes the first
    attempt invent a number (tests of the retry path)."""
    from rse.cards import fmt_ci
    ed = [r for r in ledger["by_edit"] if r["edit_type"] != "random_like (matched)"][:3]
    pr = ledger["by_process"][:3]
    L = ["# 经验笔记（M_0 写，第 0 代）"]
    k = min(len(ed), len(pr)) or 1
    for r in ed[:k]:
        tag = f" {C.INSUFFICIENT}" if r.get("tag") else ""
        L.append(f"- [编辑类] {r['edit_type']} 在 {r['layer_band']} 层、{r['module']} → 平均增益 {fmt_ci(r).split(' ')[0]} → "
                 f"证据 {fmt_ci(r)}（n={r['n']}）{tag} → {'低' if tag else '中'}置信度，{'先小规模验证' if tag else '可优先尝试'}")
    for r in pr[:k]:
        tag = f" {C.INSUFFICIENT}" if r.get("tag") else ""
        L.append(f"- [流程类] {r['feature']}={r['value']} → 对应候选的平均增益 {fmt_ci(r).split(' ')[0]} → 证据 "
                 f"{fmt_ci(r)}（n={r['n']}）{tag} → {'低' if tag else '中'}置信度")
    if inject_violation and attempt == 0:
        L.append("- [编辑类] 任意 → 一定涨 → 证据 +12.34 [+11.11, +13.57] → 高")
    return "\n".join(L)


def http_writer(endpoint: str, model: str, max_tokens: int = 32768, seed: int = C.SEED):
    import httpx

    def write(messages: list[dict]) -> str:
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": C.DECODING["temperature"],
                "top_p": C.DECODING["top_p"], "top_k": C.DECODING["top_k"], "seed": seed,
                "chat_template_kwargs": {"enable_thinking": True}}
        r = httpx.post(endpoint.rstrip("/") + "/chat/completions", json=body, timeout=3600, trust_env=False)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        return (msg.get("content") or "").split("</think>")[-1].strip()
    return write


def write_notes(card_dir: Path, writer, mock: bool, retries: int = C.EXP_NOTES_RETRIES) -> dict:
    cards_md = (card_dir / "cards.md").read_text()
    ledger_md = (card_dir / "ledger.md").read_text()
    ledger = json.loads((card_dir / "ledger.json").read_text())
    cards = json.loads((card_dir / "cards.json").read_text())
    allowed = allowed_numbers(cards_md, ledger_md)
    leak = LeakIndex(problem_items(mock))
    prompt = PROMPT.format(n_ed=sum(c["kind"] == "editor" for c in cards), n_rnd=sum(c["kind"] == "random" for c in cards),
                           max_tok=C.EXP_NOTES_MAX_TOKENS, cards=cards_md, ledger=ledger_md)
    msgs = [{"role": "user", "content": prompt}]
    log = []
    for attempt in range(1 + retries):
        text = writer(msgs, attempt) if getattr(writer, "wants_attempt", False) else writer(msgs)
        v = validate(text, allowed, leak)
        log.append({"attempt": attempt, "validation": v, "text": text})
        if v["ok"]:
            break
        problems = [f"{k}: {x}" for k in ("leak", "numbers", "insufficient", "format", "length") for x in v[k]]
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user", "content": "Your notes failed the script check:\n- " + "\n- ".join(problems[:30])
                        + "\nRewrite the complete notes following every rule."}]
    (card_dir / "notes_attempts.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    if not log[-1]["validation"]["ok"]:
        raise SystemExit(f"rse.notes: the notes failed the check after {len(log)} attempts ({card_dir}/notes_attempts.json)")
    (card_dir / "notes.md").write_text(log[-1]["text"] + "\n")
    rate = {k: sum(1 for a in log if a["validation"][k]) / len(log) for k in ("leak", "numbers", "insufficient",
                                                                              "format", "length")}
    meta = {"attempts": len(log), "violation_rate_per_attempt": rate, "tokens": log[-1]["validation"]["tokens"]}
    (card_dir / "notes_meta.json").write_text(json.dumps(meta, indent=1))
    return meta
