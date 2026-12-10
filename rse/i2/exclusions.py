"""Hard-set exclusions (research-plan/iter-2/plan.md §3.1 item 2): items whose 'wrong' answers are not failures of
reasoning (an answer-format / grader mismatch, a problem or gold-answer defect) are removed from a hard set.

Two sources, applied in this order and recorded per item with the reason:
  1. RULES, applied identically to every hard set (H_dev and every newly screened set). They read only the item
     (problem text, gold answer) and the base model's SELECTION samples, never a candidate's outcome:
       R1 format_mismatch   a finished selection sample graded W whose final boxed answer, normalised (spaces, $,
                            \\text{}, degree signs, a trailing ':00' / '.0', thousands separators, a leading 'x='),
                            equals the normalised gold answer: the grader, not the model, is wrong;
       R2 gold_float        the gold answer is an integer of >= 17 digits that a float64 round trip leaves unchanged
                            (the signature of a gold value that went through a float: e.g. ...842 stored as ...848);
       R3 figure_missing    the problem refers to a figure / diagram ('figure', 'shown', 'diagram', '如图'), carries
                            no figure code ([asy] / asy block), AND no finished selection sample is correct (many
                            'as shown' problems are solvable from the text: the base solving one shows it is).
  2. A REVIEWED LIST (rse/i2/data/exclusions_v1.json) for H_dev only: per item the judgement and the one-line reason from
     the step-0 audit of the hard items the base never got right (research-plan/iter-2/step0/grading_audit.md), checked
     by a blind second opinion; every disagreement was resolved by computation (research-plan/iter-2/step0/rejudge.md).
     Policy: an item is excluded when its resolved judgement is defective (problem_or_gold: gold wrong, ill-posed or
     missing information; format_or_grader: grader / format / convention mismatch) or 'unresolved' (a hard set must not
     hold items whose gold cannot be trusted); it is kept only as 'genuinely_hard' (gold right, base wrong). It is
     frozen with its hash; it never grows from candidate results. A newly screened set (H_conf) gets the rules and,
     optionally, its own reviewed list made from the base selection samples BEFORE any confirmation trajectory exists
     (rse.i2.stage1.hconf_freeze records its hash).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from rse.i2 import config as K

REVIEWED = K.DATA / "exclusions_v1.json"
EXCLUDE_JUDGEMENTS = ("format_or_grader", "problem_or_gold", "unresolved")
KEEP_JUDGEMENTS = ("genuinely_hard",)          # 'unclear' (kept in revision 1) is no longer accepted: unresolved = excluded
FIGURE_RE = re.compile(r"\b(figure|diagram|shown below|as shown|pictured)\b|如图|图中|下图", re.I)
ASY_RE = re.compile(r"\[asy\]|```asy|\\begin\{asy\}", re.I)


def last_boxed(text: str | None) -> str | None:
    from evallib.common import last_boxed as lb
    return lb(text or "")


def norm_answer(a: str | None) -> str:
    if a is None:
        return ""
    s = str(a)
    s = re.sub(r"\\(text|mathrm|textbf|mbox)\s*\{([^{}]*)\}", r"\2", s)
    s = s.replace("$", "").replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    s = re.sub(r"\^\s*\{?\\circ\}?|°|\\degree", "", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"^[a-zA-Z]=", "", s)
    s = re.sub(r":00$", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", s)
    s = re.sub(r"\.0+$", "", s)
    s = s.rstrip(".")
    return s


def rule_hits(item: dict, selection_samples: list) -> list[dict]:
    """The rules that exclude `item` ({'id', 'prompt', 'reference'}), given the base's selection samples (fw01.gen sample
    records with 'answer_text'; samples without text are skipped by R1)."""
    hits = []
    gold = str(item.get("reference"))
    g = norm_answer(gold)
    for s in selection_samples:
        if s.get("finish") == "stop" and s.get("correct") == 0 and s.get("answer_text") is not None:
            b = last_boxed(s.get("answer_text"))
            if b is not None and g and norm_answer(b) == g:
                hits.append({"rule": "R1_format_mismatch", "detail": f"boxed {b!r} normalises to the gold {gold!r}"})
                break
    if re.fullmatch(r"-?\d{17,}", gold.strip()):
        v = int(gold.strip())
        if int(float(v)) == v:
            hits.append({"rule": "R2_gold_float", "detail": f"{len(gold.strip().lstrip('-'))}-digit gold survives a "
                                                            "float64 round trip"})
    p = item.get("prompt") or ""
    never_right = not any(s.get("finish") == "stop" and s.get("correct") == 1 for s in selection_samples)
    if FIGURE_RE.search(p) and not ASY_RE.search(p) and never_right:
        hits.append({"rule": "R3_figure_missing", "detail": "refers to a figure, none in the text"})
    return hits


def load_reviewed(path: Path = REVIEWED) -> dict:
    d = json.loads(Path(path).read_text())
    body = json.dumps(d["items"], sort_keys=True, ensure_ascii=False)
    if hashlib.sha256(body.encode()).hexdigest() != d.get("items_sha256"):
        raise SystemExit(f"rse.i2.exclusions: {path} was edited after review (items hash mismatch)")
    for it in d["items"]:
        if it["judgement"] not in EXCLUDE_JUDGEMENTS + KEEP_JUDGEMENTS:
            raise SystemExit(f"rse.i2.exclusions: {it['id']}: unknown judgement {it['judgement']!r}")
    return d


def write_reviewed(items: list[dict], path: Path, meta: dict) -> dict:
    items = sorted(items, key=lambda x: x["id"])
    d = dict(meta, items=items,
             items_sha256=hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
    Path(path).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    return d


def apply(hard_ids: list, items: dict, selection: dict, reviewed: dict | None = None) -> dict:
    """{kept: [...], excluded: [{id, source, reasons}], ...}. items: {id: row}; selection: {id: [samples]}."""
    rev = {it["id"]: it for it in (reviewed or {}).get("items", [])}
    kept, excl = [], []
    for i in hard_ids:
        reasons = [dict(h, source="rule") for h in rule_hits(items[i], selection.get(i, []))]
        r = rev.get(i)
        if r is not None and r["judgement"] in EXCLUDE_JUDGEMENTS:
            reasons.append({"rule": "reviewed", "source": "reviewed", "judgement": r["judgement"],
                            "detail": r["reason"]})
        if reasons:
            excl.append({"id": i, "reasons": reasons})
        else:
            kept.append(i)
    return {"kept": kept, "excluded": excl, "n_hard": len(hard_ids), "n_kept": len(kept), "n_excluded": len(excl),
            "reviewed_sha256": (reviewed or {}).get("items_sha256"),
            "rules": ["R1_format_mismatch", "R2_gold_float", "R3_figure_missing"]}
