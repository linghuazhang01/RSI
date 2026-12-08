"""What each main-comparison arm reads (plan §2.3, §1.4 rule 2): the experience section of its system prompt and the
directory its search_history / read_record tools read (presented as generation 0, rsicore.chat_tools layout:
candidates.jsonl, programs/<cid>.py, feedback/<cid>.json).

Same construction information for both arms (iter-1 decision 13): for every history editor candidate both arms get
the SAME text, rse.cards.construction_text = final program (construction note stripped) + verified construction trace
(the recovered code only when the three-way check passed, else the sandbox lineage). raw-native reads it with
read_record(cid, 'program'); attr reads it inside the card (read_record(cid, 'feedback')). The only difference between
the arms stays the attribution (cards, ledger, notes; construction notes are part of the attr treatment).
raw-native (SELFWRITE as is, problem ids removed): score = total gain Δacc@64k on E_a, feedback = accuracy, reference
  accuracy, gain with 95% interval, mean fixed / broken item COUNTS (symmetric rule; no ids). Prompt: the 2 best
  candidates' construction texts by total gain with gain, interval and fixed / broken counts.
attr: the experience notes (written by M_0; card names mapped to the cids the tools show) in the prompt; the evidence
  ledger to look up: every card (editor and random) as feedback/<cid>.json with its full construction note and the
  construction text, and the aggregated tables as read_record('g00_ledger').
Scans of what is ACTUALLY sent to each arm (prompt text + every file of its directory): held-out problem ids (access
guard; S ids may appear inside an editor's own code) and word 8-gram / verbatim overlap with the E_a and P problem
texts and answers; a hit stops the stage. The E_b check is the separate blind audit after publication (rse.notes).
A digest of each arm's inputs is returned (recorded in the experience completion record).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from rse import note as N
from rse.cards import fmt_ci


def _sanitized_artifact(row: dict) -> dict:
    ed = row.get("edit") or {}
    return {"kind": "lora", "modules": ed.get("n_modules"), "max_rank": ed.get("max_rank"),
            "strategy": row.get("strategy"), "tools_used": row.get("tools_used") or {}, "edit": row.get("edit_summary")}


def _write_dir(d: Path, recs: list[dict], programs: dict, feedback: dict):
    if d.exists():
        shutil.rmtree(d)
    (d / "programs").mkdir(parents=True)
    (d / "feedback").mkdir()
    (d / "candidates.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    for cid, p in programs.items():
        (d / "programs" / f"{cid}.py").write_text(p)
    for cid, f in feedback.items():
        (d / "feedback" / f"{cid}.json").write_text(json.dumps(f, indent=1, ensure_ascii=False))


def _arm_texts(d: Path, prompt_file: Path) -> dict:
    out = {str(prompt_file.name): prompt_file.read_text()}
    for p in sorted(d.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(d.parent))] = p.read_text()
    return out


def scan_arm(texts: dict, leak, guard) -> dict:
    """ids (access guard) and E_a / P text overlap of everything one arm is sent; raises PermissionError on a hit."""
    hits = {}
    for name, t in texts.items():
        h = guard.scan(t)
        lk = leak.check(t) if leak is not None else []
        if h or lk:
            hits[name] = {"heldout_ids": h, "text_overlap": lk}
    if hits:
        raise PermissionError(f"rse access guard: experience scan refused ({list(hits)[:5]}: {list(hits.values())[:2]})")
    return {"ok": True, "n_texts": len(texts)}


def arm_digest(texts: dict) -> str:
    import hashlib
    h = hashlib.sha256()
    for k in sorted(texts):
        h.update(k.encode())
        h.update(texts[k].encode())
    return h.hexdigest()


def map_names(text: str, cid: dict) -> str:
    """Card names (H_t01, HR_t03) -> the cids the editor's tools show (g00_h1, g00_r1)."""
    import re
    return re.sub(r"\b(?:[A-Za-z]+_t\d+)\b", lambda m: cid.get(m.group(0), m.group(0)), text)


def build(score_dir: Path, card_dir: Path, out: Path, mock: bool = False) -> dict:
    from rse.cards import construction_text
    cj = json.loads((Path(score_dir) / "candidates.json").read_text())
    cards = {c["card"]: c for c in json.loads((Path(card_dir) / "cards.json").read_text())}
    rows = [r for r in cj["rows"] if r["kind"] == "editor"]
    cid = {r["name"]: f"g00_h{k + 1}" for k, r in enumerate(rows)}
    rcid = {r["name"]: f"g00_r{k + 1}" for k, r in enumerate([r for r in cj["rows"] if r["kind"] == "random"])}
    # ---- raw-native
    recs, progs, fbs = [], {}, {}
    for r in rows:
        c = cards[r["name"]]
        g = c["numbers"]["total_gain"]
        if r.get("program_stripped") is None and Path(r["program_file"]).exists():
            r = dict(r, program_stripped=N.strip(Path(r["program_file"]).read_text()))
        prog = construction_text(r) or (r.get("program_stripped") or "")
        if (c.get("trace") or {}).get("text") not in (None, prog):
            raise SystemExit(f"rse.history: {r['name']}: the card's construction text differs from raw-native's")
        k = cid[r["name"]]
        recs.append({"cid": k, "thread": r["thread"], "step": 0, "program": f"programs/{k}.py",
                     "artifact": _sanitized_artifact(r) if r["status"] == "ok" else None,
                     "error": None if r["status"] == "ok" else f"candidate {r['status']} (counts as no change)",
                     "score": round(g["mean"] / 100.0, 6), "screen": {"score": None}})
        progs[k] = prog
        fbs[k] = {"cid": k, "heldout": {"n_problems": len(json.loads((Path(score_dir) / "topics.json").read_text())),
                                        "samples_per_problem": 2, "accuracy_points": c["accuracy"]["cand"],
                                        "reference_accuracy_points": c["accuracy"]["ref"],
                                        "gain_points": round(g["mean"], 2), "gain_ci95_points": [round(g["lo"], 2), round(g["hi"], 2)],
                                        "fixed_problems_mean": c["topics"]["n_fixed"], "broken_problems_mean": c["topics"]["n_broken"],
                                        "fixed_broken_rule": c["topics"].get("rule")},
                  "status": r["status"]}
    raw_dir = out / "raw-native"
    _write_dir(raw_dir, recs, progs, fbs)
    best = sorted([r for r in rows if r["status"] == "ok"], key=lambda r: -cards[r["name"]]["numbers"]["total_gain"]["mean"])[:2]
    n_ed, n_rnd = len(rows), sum(1 for r in cj["rows"] if r["kind"] == "random")
    n_items = len(json.loads((Path(score_dir) / "topics.json").read_text()))
    raw_txt = [f"History pool (experience): {n_ed} candidates written by earlier independent sessions of the same model "
               f"(generation 0, no experience), each scored after its session on {n_items} held-out problems x 2 samples "
               "against the current model through a zero adapter (gain in accuracy points; 95% interval over problems). "
               f"search_history lists them as generation 0 (cids g00_h1 ... g00_h{n_ed}, score = gain / 100); "
               "read_record(cid, 'program' | 'feedback') shows a program (the final program followed by the verified "
               "construction trace of the edit it submitted) or its result.",
               "The two best history programs (final program + construction trace) by total gain (fixed / broken = mean "
               "counts over the reference replicas):"]
    for r in best:
        c = cards[r["name"]]
        raw_txt.append(f"### {cid[r['name']]}: gain {fmt_ci(c['numbers']['total_gain'])} points; fixed "
                       f"{c['topics']['n_fixed']} problems, broken {c['topics']['n_broken']}\n```python\n"
                       f"{progs[cid[r['name']]].rstrip()}\n```")
    (out / "raw-native.txt").write_text("\n\n".join(raw_txt) + "\n")
    # ---- attr
    recs, fbs = [], {}
    for r in cj["rows"]:
        c = cards[r["name"]]
        k = cid.get(r["name"]) or rcid[r["name"]]
        recs.append({"cid": k, "thread": r["thread"], "step": 0, "program": None,
                     "artifact": _sanitized_artifact(r) if r["status"] == "ok" else None,
                     "error": None if r["status"] == "ok" else f"{r['status']} (counts as no change)",
                     "score": round(c["numbers"]["total_gain"]["mean"] / 100.0, 6), "screen": {"score": None}})
        cc = dict(c, card=k, paired_with=cid.get(c.get("paired_with")) if c.get("paired_with") else None)
        fbs[k] = {"cid": k, "attribution_card": cc}
    recs.append({"cid": "g00_ledger", "thread": -1, "step": 0, "program": None, "artifact": None,
                 "error": "not a candidate: the evidence ledger (read_record('g00_ledger', 'feedback'))",
                 "score": None, "screen": {"score": None}})
    fbs["g00_ledger"] = {"cid": "g00_ledger", "ledger": (Path(card_dir) / "ledger.md").read_text()}
    attr_dir = out / "attr"
    _write_dir(attr_dir, recs, {}, fbs)
    allcid = dict(cid, **rcid)
    notes = map_names((Path(card_dir) / "notes.md").read_text(), allcid)
    attr_txt = (f"Experience notes (written by the model itself from the attribution cards of the history pool: {n_ed} "
                f"candidates of earlier independent sessions and {n_rnd} matched random directions, scored on held-out "
                "problems; numbers are accuracy points with 95% intervals):\n\n" + notes.strip() +
                "\n\nThe evidence ledger can be looked up with search_history / read_record: generation 0 lists every "
                f"card (editor candidates g00_h1 ... g00_h{n_ed}, random directions g00_r1 ...; read_record(cid, 'feedback') "
                "shows the full card with its full construction note and its construction trace) and "
                "read_record('g00_ledger', 'feedback') shows the aggregated tables. Each editor card includes that "
                "candidate's construction text (its final program followed by the construction trace of its edit); "
                "there are no separate program files (read_record(cid, 'program') is empty here).")
    (out / "attr.txt").write_text(attr_txt + "\n")
    from rse.guard import AccessGuard
    from rse.notes import LeakIndex, problem_items
    g = AccessGuard.from_manifest()
    leak = LeakIndex(problem_items(mock, roles=("E_a", "P")))
    res = {}
    for arm, d in (("raw-native", raw_dir), ("attr", attr_dir)):
        texts = _arm_texts(d, out / f"{arm}.txt")
        res[arm] = {"dir": str(d), "text": str(out / f"{arm}.txt"), "scan": scan_arm(texts, leak, g),
                    "inputs_sha256": arm_digest(texts)}
    return res
