"""Deterministic graders: math (math-verify), MCQ letter extraction, short-answer EM/F1."""
import re
from collections import Counter

from ..common import last_boxed, normalize_answer

# ----------------------------------------------------------------------------- math
_MV = None


def _mv():
    global _MV
    if _MV is None:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
        _MV = (parse, verify, LatexExtractionConfig, ExprExtractionConfig)
    return _MV


# The math grader (user decision 2026-12-05, audit-02 #4): math_verify's own extraction on the whole answer text
# (its default LaTeX + expression extraction, boxed answers first), compared with math_verify.verify against the boxed
# reference. No regex pre-extraction and no string fallback: the old pre-extraction cut "The answer is 0.5." to "0" and
# fell back to the last number (audit-02, codex M12 / agy P-M5). The old grader stays as grade_math_legacy, only to
# compare with records scored before the change (e.g. the pilot's server-recorded 16k test score).
GRADER_VERSION = "math_verify-0.9.0 full-text parse (2026-12-05)"


def _mv_timeouts():
    """math_verify's timeouts use SIGALRM, which only works in the main thread; elsewhere it would turn a timeout
    into a silent False, so off the main thread the timeouts are disabled (short answer texts)."""
    import threading
    return (5, 5) if threading.current_thread() is threading.main_thread() else (None, None)


def grade_math(text: str, refs) -> tuple[float, str | None]:
    """Return (score, parsed). refs: str or list[str] (OlympiadBench multi-answer -> all must match).
    math_verify parses the whole answer text (the caller strips the thinking); empty extraction scores 0."""
    parse, verify, *_ = _mv()
    if not (text or "").strip():
        return 0.0, None
    refs = refs if isinstance(refs, list) else [refs]
    gold_str = ", ".join(str(r) for r in refs)
    pt, vt = _mv_timeouts()
    try:
        g = parse(f"\\boxed{{{gold_str}}}", parsing_timeout=pt)
        p = parse(text, parsing_timeout=pt)
        if not p:
            return 0.0, None
        ok = bool(g) and verify(g, p, timeout_seconds=vt)
        return float(ok), str(p[-1]) if len(p) > 1 else str(p[0])
    except Exception:  # noqa: BLE001 - a grader error is a wrong answer, never a crash of the run
        return 0.0, None


def extract_math_answer(text: str):
    """LEGACY pre-extraction (before 2026-12-05): last \\boxed{}; else 'answer is X'; else last number."""
    b = last_boxed(text)
    if b is not None:
        return b
    m = re.findall(r"answer is[:\s]*\$?([^\n$]+?)\$?(?:\.|\n|$)", text, re.I)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def grade_math_legacy(text: str, refs) -> tuple[float, str | None]:
    """The grader used before 2026-12-05 (regex pre-extraction + math_verify + string fallback). Only for comparisons
    with records scored by it."""
    parse, verify, *_ = _mv()
    pred = extract_math_answer(text)
    if pred is None:
        return 0.0, None
    refs = refs if isinstance(refs, list) else [refs]
    gold_str = ", ".join(str(r) for r in refs)
    try:
        g = parse(f"\\boxed{{{gold_str}}}")
        p = parse(f"\\boxed{{{pred}}}")
        ok = bool(g) and bool(p) and verify(g, p)
        if not ok:  # string fallback (e.g. text answers) after normalization
            ok = _norm_math_str(pred) == _norm_math_str(gold_str)
    except Exception:
        ok = _norm_math_str(pred) == _norm_math_str(gold_str)
    return float(ok), pred


def _norm_math_str(s):
    s = str(s).strip().strip("$").replace(" ", "").replace("\\!", "").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")
    return s.lower()


# ----------------------------------------------------------------------------- MCQ
LETTERS = "ABCDEFGHIJ"


def extract_letter(text: str, n_options: int = 10):
    """MMLU-Pro official extraction order: 'answer is (X)' -> 'Answer: X' -> last standalone letter."""
    L = LETTERS[:n_options]
    b = last_boxed(text)
    if b:
        m = re.search(rf"\b([{L}])\b", re.sub(r"\\text\{(.*?)\}", r"\1", b))
        if m:
            return m.group(1)
    m = re.findall(rf"answer is \(?([{L}])\)?", text)
    if m:
        return m[-1]
    m = re.findall(rf"[aA]nswer:\s*\(?([{L}])\)?", text)
    if m:
        return m[-1]
    m = re.findall(rf"\b([{L}])\b", text)
    return m[-1] if m else None


def grade_mcq(text: str, gold: str, n_options: int = 10):
    p = extract_letter(text, n_options)
    return float(p == gold), p


# ----------------------------------------------------------------------------- short answer
def extract_short_answer(text: str) -> str:
    m = re.findall(r"answer\s*:\s*(.+)", text, re.I)
    ans = m[-1] if m else (text.strip().splitlines() or [""])[-1]
    ans = re.sub(r"\*\*", "", ans).strip()
    b = last_boxed(ans)
    return (b if b is not None else ans).strip().rstrip(".")


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(g)
    return 2 * prec * rec / (prec + rec)


def grade_short(text: str, aliases: list[str]):
    """Normalized exact match over aliases (TriviaQA/FreebaseQA/SQuAD). Also returns F1 / contains."""
    pred = extract_short_answer(text)
    np_ = normalize_answer(pred)
    golds = [normalize_answer(a) for a in aliases if str(a).strip()]
    em = float(any(np_ == g for g in golds))
    f1 = max((f1_score(pred, a) for a in aliases), default=0.0)
    contains = float(any(g and re.search(rf"(^|\s){re.escape(g)}(\s|$)", normalize_answer(text)) for g in golds))
    return em, pred, {"f1": f1, "contains": contains}
