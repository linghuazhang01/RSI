"""What each main-comparison arm reads (plan §2.3, §1.4 rule 2): the experience section of its system prompt and the
directory its search_history / read_record tools read (presented as generation 0, rsicore.chat_tools layout:
candidates.jsonl, programs/<cid>.py, feedback/<cid>.json).

raw-native (SELFWRITE as is, problem ids removed): the 8 history editor candidates -- program (construction note
  stripped: notes are the attr treatment), score = total gain Δacc@64k on E_a, feedback = accuracy, reference accuracy,
  gain with 95% interval, fixed / broken item COUNTS (no ids). Prompt: the 2 best programs by total gain with gain,
  interval and fixed / broken counts.
attr: the experience notes (written by M_0) in the prompt; the evidence ledger to look up: every card (editor and
  random) as feedback/<cid>.json with its construction note, and the aggregated tables as read_record('g00_ledger');
  no programs.
Both directories are scanned by the access guard after writing (no held-out problem id may be in them).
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


def _scan(d: Path):
    from rse.guard import AccessGuard
    g = AccessGuard.from_manifest()
    for p in d.rglob("*"):
        if p.is_file():
            g.check_text(p.read_text(), str(p))


def build(score_dir: Path, card_dir: Path, out: Path) -> dict:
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
        prog = N.strip(Path(r["program_file"]).read_text()) if Path(r["program_file"]).exists() else ""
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
                                        "fixed_problems": c["topics"]["n_fixed"], "broken_problems": c["topics"]["n_broken"]},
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
               "read_record(cid, 'program' | 'feedback') shows a program or its result.",
               "The two best history programs by total gain:"]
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
    notes = (Path(card_dir) / "notes.md").read_text()
    attr_txt = (f"Experience notes (written by the model itself from the attribution cards of the history pool: {n_ed} "
                f"candidates of earlier independent sessions and {n_rnd} matched random directions, scored on held-out "
                "problems; numbers are accuracy points with 95% intervals):\n\n" + notes.strip() +
                "\n\nThe evidence ledger can be looked up with search_history / read_record: generation 0 lists every "
                f"card (editor candidates g00_h1 ... g00_h{n_ed}, random directions g00_r1 ...; read_record(cid, 'feedback') "
                "shows the full card with its construction note) and read_record('g00_ledger', 'feedback') shows the "
                "aggregated tables. Programs are not part of the ledger.")
    (out / "attr.txt").write_text(attr_txt + "\n")
    for d in (raw_dir, attr_dir):
        _scan(d)
    from rse.guard import AccessGuard
    g = AccessGuard.from_manifest()
    for f in ("raw-native.txt", "attr.txt"):
        g.check_text((out / f).read_text(), f)
    return {"raw-native": {"dir": str(raw_dir), "text": str(out / "raw-native.txt")},
            "attr": {"dir": str(attr_dir), "text": str(out / "attr.txt")}}
