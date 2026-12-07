"""Collect the candidates of iter-0 session launches and build their matched random directions.

Per candidate (one per editor session = allocated attempt, plan §1.3 "按分配尝试计"): arm, program, the frozen
construction note (hash re-verified against the program), the edit description parsed from the built LoRA (layers,
modules, rank, per-module ||dW||/||W||, edit type = Paper B's classify() strategy), the tools used (session log +
program), the note's consistency flag (rse.note.consistency), process features, and the status:
    ok | failed (no build / empty / no valid note / error) | over_cap (rank > 64 or ||dW||/||W|| > 0.1 on a module)
failed and over_cap count as the zero edit (idea §2.4); degeneracy is decided at scoring (rse.score).
Matched random direction (fw01.arms.random_like: same modules, ranks and per-module Frobenius norm, Gaussian
directions): every history editor candidate (plan §2.2) / every attr candidate (random-attr, plan §2.3). The partner
of a failed / over-cap candidate is not built and counts as the zero edit too (its pair difference is then 0 - 0).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rse import config as C
from rse import note as N

PREFIX = {("history", "none"): "H", ("smoke_history", "none"): "sH", ("main", "raw-native"): "RN",
          ("main", "attr"): "AT", ("smoke_main", "raw-native"): "sRN", ("smoke_main", "attr"): "sAT"}
RANDOM_PREFIX = {"H": "HR", "sH": "sHR", "AT": "RA", "sAT": "sRA"}
RANDOM_ARM = {"H": "random-history", "sH": "random-history", "AT": "random-attr", "sAT": "random-attr"}


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _seed(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def edit_facts(path: Path, mock: bool, store=None) -> dict:
    """{modules, layers, leaves, ranks, max_rank, rel_max, rel: {module: ||dW||/||W||}, n_modules}."""
    if mock:
        d = json.loads(Path(path).read_text())
        mods = {m: {"rank": int(v.get("rank", 1)), "rel": float(v.get("rel", 0.0))} for m, v in d["modules"].items()}
        gain, damage = float(d.get("gain", 0)), float(d.get("damage", 0))
    else:
        from lora_code.primitives.lora import LoRA
        lo = LoRA.load_raw(Path(path))
        mods = {}
        for m in lo.modules():
            w = float(store.norm(m)) if store is not None else float("nan")
            mods[m] = {"rank": int(lo.rank(m)), "rel": float(lo.fro_norm(m)) / max(w, 1e-30)}
        gain = damage = None
    layers = sorted({int(m.split(".")[1]) for m in mods if m.split(".")[0] == "layers"})
    leaves = sorted({m.split(".")[-1] for m in mods})
    blocks = sorted({".".join(m.split(".")[2:]) for m in mods})
    out = {"modules": sorted(mods), "n_modules": len(mods), "layers": layers, "leaves": leaves, "types": blocks,
           "ranks": sorted({v["rank"] for v in mods.values()}), "max_rank": max((v["rank"] for v in mods.values()),
                                                                              default=0),
           "rel_max": max((v["rel"] for v in mods.values()), default=0.0),
           "rel_total": sum(v["rel"] ** 2 for v in mods.values()) ** 0.5,
           "rel": {m: round(v["rel"], 6) for m, v in mods.items()}}
    if mock:
        out["mock_gain"], out["mock_damage"] = gain, damage
    return out


def over_cap(facts: dict) -> list[str]:
    bad = []
    if facts["max_rank"] > C.RANK_CAP:
        bad.append(f"rank {facts['max_rank']} > {C.RANK_CAP}")
    if facts["rel_max"] > C.TAU:
        bad.append(f"||dW||/||W|| {facts['rel_max']:.4f} > {C.TAU}")
    return bad


def _session(rd: Path) -> dict:
    p = rd / "gen_00" / "rse_session.json"
    if not p.exists():
        raise SystemExit(f"{rd}: no gen_00/rse_session.json (not an rse launch)")
    return json.loads(p.read_text())


def frozen_notes(gd: Path) -> dict:
    out = {}
    for r in _jsonl(gd / "rse_notes.jsonl"):
        out[r["cid"]] = r                     # the last build record of a cid (an infra retry rebuilds it)
    return out


def collect(run_dirs: list[Path], out: Path, eval_set: str, mock: bool, model_path: str | None = None) -> dict:
    import yaml
    store = None
    rows = []
    stages = set()
    for rd in run_dirs:
        rd = Path(rd)
        lock = yaml.safe_load((rd / "run_config.yaml").read_text())
        if bool(lock.get("mock")) != bool(mock):
            raise SystemExit(f"{rd}: run mode mock={lock.get('mock')} but collect mock={mock}")
        model_path = model_path or lock.get("model_path")
        sess = _session(rd)
        stg = sess["stage"]
        stages.add(stg)
        gd = rd / "gen_00"
        notes = frozen_notes(gd)
        st = json.loads((rd / "state.json").read_text()) if (rd / "state.json").exists() else {}
        if not any(k.endswith("/search") for k in st):
            raise SystemExit(f"{rd}: the session search is not finished (state.json)")
        if not mock and store is None:
            from lora_code.primitives.weights import WeightStore
            store = WeightStore(Path(model_path))
        for r in sorted(_jsonl(gd / "candidates.jsonl"), key=lambda r: r.get("thread", 0)):
            th = int(r.get("thread", 0))
            arm = sess["threads"][str(th)]["arm"]
            prefix = PREFIX[(stg, arm)]
            prog_p = gd / (r.get("program") or f"programs/{r['cid']}.py")
            program = prog_p.read_text() if prog_p.exists() else ""
            nt, nerr = N.extract(program)
            fr = notes.get(r["cid"])
            note_ok = nt is not None and not N.validate(nt)
            if fr and fr.get("sha256") and nt is not None and N.freeze(nt) != fr["sha256"]:
                raise SystemExit(f"{rd} {r['cid']}: the construction note changed after it was frozen")
            art = r.get("artifact") or {}
            row = {"name": f"{prefix}_t{th:02d}", "arm": arm if stg.endswith("main") else "history",
                   "kind": "editor", "stage": stg, "cid": r["cid"], "thread": th, "run_dir": str(rd),
                   "seed": sess["threads"][str(th)].get("seed"), "session_replica": sess["threads"][str(th)].get("replica"),
                   "program_file": str(prog_p), "program_sha256": hashlib.sha256(program.encode()).hexdigest(),
                   "path": art.get("path"), "art_digest": art.get("digest"), "error": r.get("error"),
                   "strategy": art.get("strategy"), "tools_used": art.get("tools_used") or {},
                   "edit_summary": art.get("edit"), "note": nt, "note_valid": bool(note_ok),
                   "note_sha256": (fr or {}).get("sha256"), "note_error": nerr,
                   "cost": r.get("cost") or {}}
            buildable = bool(art.get("path")) and int(art.get("modules") or 0) > 0 and not r.get("error") and note_ok
            session = N.session_calls(gd / "editor" / f"thread_{th}.jsonl")
            ptools = N.program_calls(program, art.get("tools_used"))
            row["session_calls"] = session
            row["program_tools"] = ptools
            # the session's tool calls, then the final program's own calls in source order (the program also
            # diagnoses / constructs when it runs)
            row["process"] = N.process_features(session + N.API_CALL.findall(N.strip(program)))
            facts = edit_facts(Path(art["path"]), mock, store) if buildable else None
            row["edit"] = facts
            if facts is not None:
                row["edit"]["type"] = art.get("strategy") or "unknown"
                bad = over_cap(facts)
                row["status"] = "over_cap" if bad else "ok"
                row["cap_detail"] = bad
            else:
                row["status"] = "failed"
            if nt is not None:
                row["consistency"] = N.consistency(nt, session, ptools, facts or {})
            else:
                row["consistency"] = {"consistent": False, "flag": "无说明", "mismatches": ["no note"], "n_claims": 0}
            if mock and facts is not None:
                row["mock_skill"] = round(float(facts["mock_gain"]) - float(facts["mock_damage"]), 6)
            rows.append(row)
    if len(stages) != 1:
        raise SystemExit(f"rse.collect: runs of several stages {sorted(stages)}; collect one stage per score dir")
    stg = stages.pop()
    out.mkdir(parents=True, exist_ok=True)
    rows += randoms(rows, out, mock)
    seen = set()
    for r in rows:
        if r["name"] in seen:
            raise SystemExit(f"duplicate candidate name {r['name']}")
        seen.add(r["name"])
    cj = {"stage": stg, "eval_set": eval_set, "mock": bool(mock), "model": C.MODEL, "model_path": model_path,
          "runs": [str(x) for x in run_dirs], "rows": rows}
    (out / "candidates.json").write_text(json.dumps(cj, indent=1, ensure_ascii=False))
    by = {}
    for r in rows:
        by.setdefault(r["arm"], {}).setdefault(r["status"], 0)
        by[r["arm"]][r["status"]] += 1
    print(json.dumps({"stage": stg, "eval_set": eval_set, "by_arm": by}, ensure_ascii=False))
    return cj


def randoms(rows: list[dict], out: Path, mock: bool) -> list[dict]:
    from fw01.arms import random_like
    res = []
    for r in rows:
        pre = r["name"].split("_t")[0]
        if pre not in RANDOM_PREFIX:
            continue
        name = f"{RANDOM_PREFIX[pre]}_t{r['thread']:02d}"
        row = {"name": name, "arm": RANDOM_ARM[pre], "kind": "random", "stage": r["stage"], "paired_with": r["name"],
               "thread": r["thread"], "status": "source_" + r["status"] if r["status"] != "ok" else "ok",
               "path": None, "edit": None, "note": None, "error": None}
        if r["status"] == "ok":
            seed = _seed("iter0:random", r["name"], r.get("art_digest"))
            d = out / "random"
            d.mkdir(parents=True, exist_ok=True)
            if mock:
                from lora_code.mock import MockLoRA
                src = MockLoRA.from_json(json.loads(Path(r["path"]).read_text()))
                lo = random_like(src, seed, mock=True)
                p = d / f"{name}.json"
                p.write_text(json.dumps(lo.to_json()))
            else:
                from lora_code.primitives.lora import LoRA
                lo = random_like(LoRA.load_raw(Path(r["path"])), seed)
                p = d / f"{name}.safetensors"
                lo.save_raw(p)
            row.update(path=str(p), seed=seed, art_digest=lo.digest(),
                       edit={k: r["edit"][k] for k in ("modules", "n_modules", "layers", "leaves", "types", "ranks",
                                                       "max_rank", "rel_max", "rel_total", "rel")},
                       strategy="random_like (matched)")
            row["edit"]["type"] = "random_like (matched)"
            if mock:
                row["mock_skill"] = 0.0
        res.append(row)
    return res
