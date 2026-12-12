"""Experience notes written by M_0 from the attribution cards (idea §2.7, U3) and their script validator.

M_0 reads all cards (8 editor + 8 random) and the ledger and writes the notes: <= 1,500 tokens (checkpoint
tokenizer, rse.note.token_count); STRUCTURED entries (iter-1 decision 16), one bullet line each:
    - [编辑类|流程类] 条件 → 结论 → 证据 <numbers copied from the cited cards / group> （依据 E2；n=3） → 方向: 尝试，<advice>
  依据   the cards (e.g. H_t01, HR_t03) or ledger groups (E1 ..., F1 ...) the entry rests on (required);
  n=k    must equal the support the SCRIPT derives from 依据 (the distinct cards behind the cited cards / groups);
  方向   explicit field: 尝试 (what can be tried) or 避免 (what to avoid); at least half the entries 尝试.
The script derives from 依据 the support, the actual layer set (union of the cited cards' edited layers) and the
admissible intervals (the cited group's interval / the cited cards' card intervals) and checks the text against them:
a quoted interval that is not one of those, a layer set that is not the derived one, an n that is not the derived
support, are violations. Audit round 2: each entry is bound to ONE evidence metric through fixed fields: 依据 names
exactly one card or ledger group, the 证据 field quotes exactly one "<point> [<lo>, <hi>]" triple that equals (sign
included) one metric of that card / group, n equals that card's / group's support, and every other signed or decimal
number in the entry is a violation (a card's +2.10 reported as -2.10, or an unrelated card cited to pad n, fails).
A 方向: 尝试 entry whose advice is an avoidance (避免 / 不要 / 勿 / avoid / do not ...) is a violation. Other checks:
  leak       exact-string (problem text, non-numeric reference answers of >= 6 chars, problem ids) and word 8-gram
             overlap with the problems the WRITER COULD HAVE SEEN or leaked: E_a (scored on), P (smoke), S (its own
             training items). E_b is NOT used in the write / re-prompt loop (iter-1 decision 6): after the main-arm
             inputs are frozen, blind_audit() checks the published texts against E_b once; a hit invalidates the round;
  numbers    every number traceable to the cards / ledger text;
  证据不足   an entry quoting an interval that crosses 0 carries 证据不足; support 1 -> 证据不足 and none of
             高置信度 / 禁止 / 必须 (high confidence / never / must);
  status     a candidate status (退化 / 失败 / 超上限 ...) is not an experience conclusion;
  layers     no single band label (早 / 中 / 晚期层, early / late layers, ...);
  format     only entry lines (plus '#' headings and blank lines); arrow structure; |编辑类 - 流程类| <= 1, both present;
  length     <= 1,500 tokens.
Re-prompts: at most EXP_NOTES_RETRIES; each re-prompt carries only the original prompt, the last attempt and a
length-limited list of problems (FEEDBACK_MAX_ITEMS items, FEEDBACK_MAX_CHARS characters), so the context stays
bounded. Every attempt and its violations are logged (the violation rate is a diagnostic).
"""
from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path

from rse import config as C
from rse.note import layer_sets, token_count

NUM = re.compile(r"(?<![A-Za-z_\d.])[+-]?\d+(?:\.\d+)?")
INTERVAL = re.compile(r"\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]")
ENTRY = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+(.*)$")
REF_TOKEN = r"(?:[A-Za-z]+_t\d+|[EF]\d+)"
REFS_RE = re.compile(rf"依据\s*[:：]?\s*({REF_TOKEN}(?:\s*[,，、/和及]\s*{REF_TOKEN})*)")
DIR_RE = re.compile(r"方向\s*[:：]\s*(尝试|避免)")
FEEDBACK_MAX_ITEMS = 10
FEEDBACK_MAX_CHARS = 1500

PROMPT = """You are the model whose weights were edited. Below are the attribution cards of the history pool: {n_ed}
candidate edits written by earlier sessions of yourself and {n_rnd} matched random directions (same modules, ranks and
norms), each scored on held-out problems, plus the evidence ledger that aggregates them (groups E1 ..., F1 ...).
Write EXPERIENCE NOTES for the next editing sessions.

Rules:
- At most {max_tok} tokens in total. Only bullet entries (and an optional '#' title line); no other prose.
- Each entry is ONE bullet line of exactly this form
  - [编辑类] condition → conclusion → 证据 <point> [<lo>, <hi>]（依据 <ONE id>；n=<k>）→ 方向: 尝试 or 避免, advice
  or the same with [流程类]. 依据 names exactly ONE card (e.g. H_t01) or ONE ledger group (e.g. E2); the 证据 field
  copies exactly one number with its interval from that card / group, sign included (e.g. +1.23 [+0.40, +2.05]);
  n=<k> is that group's n (1 for a single card). [编辑类] entries say which kinds of edits work where; [流程类] entries
  say how to find good edits. Write about as many of each.
- Quote no other signed or decimal number; do not compute new numbers.
- If an interval you cite contains 0, the entry must say 证据不足.
- An entry with n=1 must say 证据不足 and must not say 高置信度, 禁止 or 必须.
- A candidate's status (degenerate, failed to build, over the cap) is not an editing experience: do not write entries
  about it (do not use the words 退化 / 失败 / 超上限 / degenerate / failed).
- Describe layers only by the actual edited layer set of the cited cards (e.g. 第 3、7、11 层), never by a single label
  such as early / middle / late layers (早期 / 中期 / 晚期层).
- 方向: 尝试 for what can be tried (a positive action, never an avoidance in disguise), 方向: 避免 for what to avoid;
  at least half of the entries must be 方向: 尝试.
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


SUPPORT_RE = re.compile(r"\bn\s*[=＝]\s*(\d+)", re.I)
STRONG = ("高置信度", "禁止", "必须", "high confidence", "never", "must")
STATUS_WORDS = ("退化", "失败", "超上限", "超出上限", "超过上限", "无法构建", "构建失败", "degenerate", "degeneracy", "failed",
                "failure", "over_cap", "over cap", "over the cap", "source_failed")
BAND_RE = re.compile(r"(早期|中期|晚期|早段|中段|晚段|前段|后段|浅层|深层|底层|顶层|[早中晚后]层|前部层|后部层|"
                     r"\b(?:early|middle|mid|late|shallow|deep|lower|upper|final)[- ]?(?:layers?|band|blocks?)\b|"
                     r"\blayer[- ]band)", re.I)
RULE_KEYS = ("leak", "numbers", "insufficient", "format", "length", "support", "status", "layers", "advice",
             "evidence")


TRIPLE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]")
POINTISH = re.compile(r"(?<![A-Za-z_\d.])(?:[+-]\d+(?:\.\d+)?|\d+\.\d+)")
AVOID_RE = re.compile(r"(避免|不要|别再|勿|禁止|不应|不宜|不可|切忌|放弃|停止|远离|\bavoid|\bdo not\b|\bdon't\b|\bnever\b|"
                      r"\brefrain|\bstop\b)", re.I)
_DASHES = {"\u2212": "-", "\u2013": "-", "\u2014": "-", "\uff0d": "-", "\uff0b": "+", "\ufe63": "-", "\u2010": "-",
           "\u2011": "-", "\u2012": "-"}
LAYERTXT = re.compile(r"第\s*[\d、,，\s\u2013\u2014\-]+\s*层")


def _norm_signs(t: str) -> str:
    """Every dash / minus look-alike -> '-' (a sign hidden in an en dash is still a sign), layer-set texts removed
    first (their ranges use an en dash)."""
    return "".join(_DASHES.get(ch, ch) for ch in LAYERTXT.sub(" ", t))


def entry_fields(e: str) -> list[str]:
    return [x.strip() for x in e.split("→")]


# ---------------------------------------------------------------- evidence (what the script derives from 依据)
class Evidence:
    """cards = {name: {"layers": [...], "intervals": [(lo, hi), ...]}}; groups = {id: {"cards": [...],
    "interval": (lo, hi), "n": k}} (ledger rows by_edit -> E1.., by_process -> F1..)."""

    def __init__(self, cards: dict, groups: dict):
        self.cards, self.groups = cards, groups

    @classmethod
    def from_files(cls, cards: list[dict], ledger: dict) -> "Evidence":
        cs = {}
        for c in cards:
            nums = {k: v for k, v in (c.get("numbers") or {}).items() if isinstance(v, dict) and "lo" in v}
            ivs = [(round(v["lo"], 2), round(v["hi"], 2)) for v in nums.values()]
            cs[c["card"]] = {"layers": list((c.get("edit") or {}).get("layers") or []), "intervals": ivs,
                             "triples": {k: (round(v["mean"], 2), round(v["lo"], 2), round(v["hi"], 2))
                                         for k, v in nums.items() if "mean" in v}}
        gs = {}
        for r in list(ledger.get("by_edit") or []) + list(ledger.get("by_process") or []):
            if r.get("id"):
                gs[r["id"]] = {"cards": list(r["cards"]), "interval": (round(r["lo"], 2), round(r["hi"], 2)),
                               "n": int(r["n"]), "layer_ids": [int(x) for x in (r.get("layer_ids") or [])],
                               "triples": ({"Δacc@64k": (round(r["mean"], 2), round(r["lo"], 2), round(r["hi"], 2))}
                                           if "mean" in r else {})}
        return cls(cs, gs)

    def triples(self, ref: str) -> dict:
        return dict(((self.groups.get(ref) or self.cards.get(ref) or {}).get("triples")) or {})

    def support_of(self, ref: str) -> int:
        return int(self.groups[ref]["n"]) if ref in self.groups else (1 if ref in self.cards else 0)

    def derive(self, refs: list[str]) -> dict:
        unknown = [r for r in refs if r not in self.cards and r not in self.groups]
        cards, ivs = set(), set()
        for r in refs:
            if r in self.groups:
                cards |= set(self.groups[r]["cards"])
                ivs.add(self.groups[r]["interval"])
            elif r in self.cards:
                cards.add(r)
                ivs |= set(self.cards[r]["intervals"])
        layers = set()
        for c in cards:
            layers |= set((self.cards.get(c) or {}).get("layers") or [])
        for r in refs:
            # a ledger group's own layer list (rse.rchain: its cards may be of earlier generations, '<name>@g<k>',
            # absent from this generation's cards; impl audit finding 8)
            layers |= set((self.groups.get(r) or {}).get("layer_ids") or [])
        return {"unknown": unknown, "support": len(cards), "layers": layers, "intervals": ivs}


def validate(notes: str, allowed: set[float], leak: LeakIndex | None, evidence: Evidence | None = None) -> dict:
    v = {k: [] for k in RULE_KEYS}
    n = token_count(notes)
    if n > C.EXP_NOTES_MAX_TOKENS:
        v["length"].append(f"{n} tokens > {C.EXP_NOTES_MAX_TOKENS}")
    if leak is not None:
        v["leak"] = leak.check(notes)
    allowed = set(allowed) | ({float(k) for k in range(1, len(evidence.cards) + 1)} if evidence else set())
    for x in NUM.findall(notes):
        if not number_ok(float(x), allowed):
            v["numbers"].append(f"{x} not found in the cards / ledger")
    for line in notes.splitlines():
        if line.strip() and not ENTRY.match(line) and not line.lstrip().startswith("#"):
            v["format"].append(f"text outside the bullet entries: {line.strip()[:60]!r}")
    es = entries(notes)
    ned = sum(1 for e in es if "[编辑类]" in e)
    npr = sum(1 for e in es if "[流程类]" in e)
    if not es:
        v["format"].append("no bullet entries")
    n_try = 0
    for e in es:
        en = _norm_signs(e)
        if e.count("→") < 3 or ("[编辑类]" not in e and "[流程类]" not in e):
            v["format"].append(f"entry not in the form [类] 条件 → 结论 → 证据 → 方向: entry {e[:60]!r}")
        for a, b in INTERVAL.findall(en):
            if float(a) <= 0.0 <= float(b) and C.INSUFFICIENT not in e:
                v["insufficient"].append(f"interval [{a}, {b}] crosses 0 without {C.INSUFFICIENT}: {e[:60]!r}")
        sup = [int(x) for x in SUPPORT_RE.findall(e)]
        if not sup:
            v["support"].append(f"entry without its support n=<number of candidates>: {e[:60]!r}")
        elif min(sup) <= 1:
            if C.INSUFFICIENT not in e:
                v["support"].append(f"entry supported by one candidate (n=1) without {C.INSUFFICIENT}: {e[:60]!r}")
            strong = [w for w in STRONG if w.lower() in e.lower()]
            if strong:
                v["support"].append(f"entry supported by one candidate uses {strong}: {e[:60]!r}")
        st = [w for w in STATUS_WORDS if w.lower() in e.lower()]
        if st:
            v["status"].append(f"a candidate status ({st}) used as experience: {e[:60]!r}")
        if BAND_RE.search(e):
            v["layers"].append(f"layer band label {BAND_RE.search(e).group(0)!r} instead of the actual layer set: "
                               f"{e[:60]!r}")
        dm = DIR_RE.search(e)
        if not dm:
            v["advice"].append(f"entry without the field 方向: 尝试 | 避免: {e[:60]!r}")
        elif dm.group(1) == "尝试":
            advice = e[dm.end():]
            if AVOID_RE.search(advice):
                v["advice"].append(f"方向: 尝试 wraps an avoidance ({AVOID_RE.search(advice).group(0)!r}): {e[:60]!r}")
            else:
                n_try += 1
        if evidence is None:
            continue
        # ---- structured evidence (decision 16): the script derives support, layer set and intervals from 依据
        rm = REFS_RE.search(e)
        if not rm:
            v["evidence"].append(f"entry without 依据 <cards / ledger groups>: {e[:60]!r}")
            continue
        refs = re.findall(REF_TOKEN, rm.group(1))
        d = evidence.derive(refs)
        if d["unknown"]:
            v["evidence"].append(f"依据 names unknown cards / groups {d['unknown']}: {e[:60]!r}")
            continue
        # ---- audit round 2: ONE evidence metric per entry, bound through fixed fields
        if len(set(refs)) != 1:
            v["evidence"].append(f"依据 must name exactly one card or ledger group (got {refs}): {e[:60]!r}")
        trip = [(round(float(a), 2), round(float(b), 2), round(float(c), 2)) for a, b, c in TRIPLE.findall(en)]
        if len(trip) != 1:
            v["evidence"].append(f"the 证据 field must quote exactly one '<point> [<lo>, <hi>]' (got {len(trip)}): "
                                 f"{e[:60]!r}")
        else:
            allowed_t = {t: (r, k) for r in set(refs) for k, t in evidence.triples(r).items()}
            if trip[0] not in allowed_t:
                v["evidence"].append(f"{trip[0][0]:+.2f} [{trip[0][1]:+.2f}, {trip[0][2]:+.2f}] is not a metric (value, "
                                     f"sign and interval) of the cited {sorted(set(refs))}: {e[:60]!r}")
            elif sup and any(k != evidence.support_of(allowed_t[trip[0]][0]) for k in sup):
                v["evidence"].append(f"n={sup[0]} but the quoted metric of {allowed_t[trip[0]][0]} rests on "
                                     f"{evidence.support_of(allowed_t[trip[0]][0])} candidate(s): {e[:60]!r}")
        rest = TRIPLE.sub(" ", en)
        free = POINTISH.findall(rest)
        if free:
            v["evidence"].append(f"signed / decimal number(s) {free[:3]} outside the bound 证据 field: {e[:60]!r}")
        if sup and any(k != d["support"] for k in sup):
            v["evidence"].append(f"n={sup[0]} but 依据 {refs} rests on {d['support']} candidate(s): {e[:60]!r}")
        if d["support"] <= 1 and (C.INSUFFICIENT not in e or [w for w in STRONG if w.lower() in e.lower()]):
            v["support"].append(f"依据 {refs} rests on one candidate: 证据不足 required, no strong words: {e[:60]!r}")
        for a, b in INTERVAL.findall(en):
            if (round(float(a), 2), round(float(b), 2)) not in d["intervals"]:
                v["evidence"].append(f"interval [{a}, {b}] is not an interval of the cited {refs}: {e[:60]!r}")
        for ls in layer_sets(e):
            if ls != d["layers"]:
                v["evidence"].append(f"layer set {sorted(ls)} is not the cited cards' edited layers "
                                     f"{sorted(d['layers'])}: {e[:60]!r}")
    if es and (ned == 0 or npr == 0 or abs(ned - npr) > 1):
        v["format"].append(f"observed {ned} [编辑类], {npr} [流程类]; required: both present, "
                           "counts differ by at most 1")
    if es and 2 * n_try < len(es):
        v["advice"].append(f"only {n_try} of {len(es)} entries are 方向: 尝试; at least half must be")
    v["ok"] = not any(v[k] for k in RULE_KEYS)
    v["tokens"] = n
    return v


def problem_items(mock: bool, roles=("E_a", "P", "S")) -> dict:
    """Problems of `roles` from the per-role item files (rse.items; texts stay in this process, nothing is written).
    The write / re-prompt loop uses E_a, P, S only; E_b is read by blind_audit() alone."""
    from rse import items as IT
    out = {}
    try:
        for r in roles:
            for i, it in IT.load(r).items():
                out[i] = {"prompt": it.get("prompt"), "reference": it.get("reference")}
        return out
    except SystemExit as e:
        if not mock:
            raise SystemExit(f"rse.notes: problem texts not readable for the leak scan ({e})") from None
        from rse import sets as SE
        return {i: {"prompt": "", "reference": ""} for r in roles for i in SE.role(r)}


def blind_audit(texts: dict[str, str], mock: bool) -> dict:
    """ONE leak check of the frozen main-arm inputs against E_b (problem texts, answers, ids). -> {ok, hits}."""
    leak = LeakIndex(problem_items(mock, roles=("E_b",)))
    hits = {k: leak.check(t) for k, t in texts.items()}
    hits = {k: h for k, h in hits.items() if h}
    return {"ok": not hits, "hits": hits, "n_texts": len(texts), "role": "E_b"}


# ---------------------------------------------------------------- writers
def mock_writer(cards_md: str, ledger: dict, attempt: int, inject_violation: bool = False) -> str:
    """Deterministic structured notes built from the ledger rows (依据 = the group id, n = the group's n, the group's
    interval, the actual layer set, 证据不足 when n=1 or the interval crosses 0, 方向: 尝试); inject_violation makes the
    first attempt break the rules (an invented number, a status conclusion, a layer band, n=1 at high confidence,
    a wrong support count: tests of the retry path)."""
    from rse.cards import fmt_ci
    ed = [r for r in ledger["by_edit"] if r["edit_type"] not in ("random_like (matched)", "failed (zero edit)")][:3]
    pr = ledger["by_process"][:3]
    L = ["# 经验笔记（M_0 写，第 0 代）"]
    k = min(len(ed), len(pr)) or 1
    for r in ed[:k]:
        weak = bool(r.get("tag")) or int(r["n"]) <= 1
        tag = f" {C.INSUFFICIENT}" if weak and not r.get("tag") else ""
        L.append(f"- [编辑类] {r['edit_type']} 在{r['layers']}、{r['module']} → 平均增益为正 → 证据 {fmt_ci(r)}{tag}"
                 f"（依据 {r['id']}；n={r['n']}） → 方向: 尝试，{'先小规模验证' if weak else '同类编辑'}")
    for r in pr[:k]:
        weak = bool(r.get("tag")) or int(r["n"]) <= 1
        tag = f" {C.INSUFFICIENT}" if weak and not r.get("tag") else ""
        L.append(f"- [流程类] {r['feature']}={r['value']} → 对应候选的平均增益 → 证据 {fmt_ci(r)}{tag}"
                 f"（依据 {r['id']}；n={r['n']}） → 方向: 尝试，保持这一做法")
    if inject_violation and attempt == 0:
        L.append("- [编辑类] 任意晚期层 → 退化的候选一定涨 → 证据 +12.34 [+11.11, +13.57]（依据 E1；n=1） → 高置信度，禁止其他做法")
    return "\n".join(L)


def http_writer(endpoint: str, model: str, max_tokens: int = 16384, seed: int = C.SEED, timeout_s: float = 1800,
                request_log: Path | None = None):
    import httpx

    if max_tokens <= 0:
        raise ValueError("notes generation needs a positive token budget")
    # Keep thinking enabled while reserving room for the notes themselves. An
    # unlimited thinking section can otherwise consume every generation token.
    answer_reserve = min(2048, max_tokens // 4)
    thinking_budget = max_tokens - answer_reserve
    requests = []
    note_attempt = -1

    def write(messages: list[dict]) -> str:
        nonlocal note_attempt
        note_attempt += 1
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": C.DECODING["temperature"],
                "top_p": C.DECODING["top_p"], "top_k": C.DECODING["top_k"], "seed": seed,
                "thinking_token_budget": thinking_budget,
                "chat_template_kwargs": {"enable_thinking": True}}
        prompt_sha = hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        while True:
            r = httpx.post(endpoint.rstrip("/") + "/chat/completions", json=body, timeout=timeout_s, trust_env=False)
            r.raise_for_status()
            result = r.json()
            choice = result["choices"][0]
            reason = choice.get("finish_reason")
            content = choice["message"].get("content") or ""
            usage = result.get("usage") or {}
            requests.append({"note_attempt": note_attempt, "prompt_sha256": prompt_sha, "seed": seed,
                             "max_tokens": body["max_tokens"], "finish_reason": reason,
                             "thinking_token_budget": thinking_budget,
                             "prompt_tokens": usage.get("prompt_tokens"),
                             "completion_tokens": usage.get("completion_tokens"), "content_chars": len(content)})
            if request_log is not None:
                dest = Path(request_log)
                temp = dest.with_name(dest.name + ".partial")
                temp.write_text(json.dumps(requests, indent=1) + "\n")
                temp.replace(dest)
            if reason == "stop":
                return content.split("</think>")[-1].strip()
            if reason != "length":
                raise RuntimeError(f"rse.notes: generation did not finish normally ({reason!r})")
            # Thinking can consume the HTTP generation budget before any notes
            # exist. Extend that SAME seeded request, rather than feeding an
            # empty/partial answer into the scientific note-validation loop.
            # At most 3 HTTP calls; the final-notes cap and re-prompts are unchanged.
            prompt_tokens = usage.get("prompt_tokens")
            if type(prompt_tokens) is not int or prompt_tokens < 0:
                raise RuntimeError("rse.notes: truncated response lacks a usable prompt-token count")
            ceiling = min(4 * max_tokens, C.CAP_WIDE, C.max_model_len() - prompt_tokens)
            budget = min(2 * body["max_tokens"], ceiling)
            if budget <= body["max_tokens"]:
                raise RuntimeError(f"rse.notes: generation truncated at its bounded budget "
                                   f"({body['max_tokens']} tokens); no complete notes to validate")
            body = dict(body, max_tokens=budget)
    write.generation_policy = {"initial_max_tokens": max_tokens, "thinking_token_budget": thinking_budget,
                               "answer_reserve_tokens": answer_reserve,
                               "max_generation_tokens": min(4 * max_tokens, C.CAP_WIDE), "seed": seed}
    return write


def feedback(v: dict) -> str:
    probs = [f"{k}: {x}"[:160] for k in RULE_KEYS for x in v[k]]
    out, n = [], 0
    for p in probs[:FEEDBACK_MAX_ITEMS]:
        if n + len(p) > FEEDBACK_MAX_CHARS:
            break
        out.append(p)
        n += len(p)
    more = len(probs) - len(out)
    return ("Your notes failed the script check:\n- " + "\n- ".join(out) + (f"\n(+{more} more problems)" if more else "")
            + "\nRewrite the complete notes following every rule.")


def write_notes(card_dir: Path, writer, mock: bool, retries: int = C.EXP_NOTES_RETRIES,
                prompt_template: str | None = None, leak_items: dict | None = None) -> dict:
    """prompt_template: a PROMPT-like template with the same fields ({n_ed}, {n_rnd}, {max_tok}, {cards}, {ledger});
    leak_items: {id: {prompt, reference}} the leak scan uses. None (both) = PROMPT and problem_items(mock) (E_a, P,
    S), exactly the iter-1 behaviour (rse.rchain passes its own prompt and its screen + gate-fold problems)."""
    cards_md = (card_dir / "cards.md").read_text()
    ledger_md = (card_dir / "ledger.md").read_text()
    ledger = json.loads((card_dir / "ledger.json").read_text())
    cards = json.loads((card_dir / "cards.json").read_text())
    allowed = allowed_numbers(cards_md, ledger_md)
    leak = LeakIndex(problem_items(mock) if leak_items is None else leak_items)
    ev = Evidence.from_files(cards, ledger)
    prompt = (PROMPT if prompt_template is None else prompt_template).format(
                           n_ed=sum(c.get("kind") == "editor" for c in cards),
                           n_rnd=sum(c.get("kind") == "random" for c in cards),
                           max_tok=C.EXP_NOTES_MAX_TOKENS, cards=cards_md, ledger=ledger_md)
    first = [{"role": "user", "content": prompt}]
    msgs = first
    log = []
    for attempt in range(1 + retries):
        text = writer(msgs, attempt) if getattr(writer, "wants_attempt", False) else writer(msgs)
        v = validate(text, allowed, leak, ev)
        log.append({"attempt": attempt, "validation": v, "text": text})
        # A later transport failure must not erase completed proposals or their
        # rule violations; rejected staging is the durable audit record.
        dest = card_dir / "notes_attempts.json"
        temp = dest.with_name(dest.name + ".partial")
        temp.write_text(json.dumps(log, indent=1, ensure_ascii=False))
        temp.replace(dest)
        if v["ok"]:
            break
        # bounded context: the original prompt, the last attempt and a length-limited problem list only
        msgs = first + [{"role": "assistant", "content": text[:20000]}, {"role": "user", "content": feedback(v)}]
    if not log[-1]["validation"]["ok"]:
        raise SystemExit(f"rse.notes: the notes failed the check after {len(log)} attempts ({card_dir}/notes_attempts.json)")
    (card_dir / "notes.md").write_text(log[-1]["text"] + "\n")
    rate = {k: sum(1 for a in log if a["validation"][k]) / len(log) for k in RULE_KEYS}
    meta = {"attempts": len(log), "violation_rate_per_attempt": rate, "tokens": log[-1]["validation"]["tokens"],
            "rules": list(RULE_KEYS), "final_ok": True, "leak_roles_in_loop": ["E_a", "P", "S"],
            "tokenizer": "checkpoint" if __import__("os").environ.get(C.TOKENIZER_ENV) else "conservative estimate"}
    if leak_items is not None:
        meta["leak_roles_in_loop"] = "caller-supplied problems"
        meta["leak_items_n"] = len(leak_items)
    if prompt_template is not None:
        meta["prompt_template_sha256"] = hashlib.sha256(prompt_template.encode()).hexdigest()
    if hasattr(writer, "generation_policy"):
        meta["generation_policy"] = writer.generation_policy
    (card_dir / "notes_meta.json").write_text(json.dumps(meta, indent=1))
    return meta
