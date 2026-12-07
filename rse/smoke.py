"""Smoke step (plan §2.1): on P, the first 2 sessions of every editor arm. Any failed check stops at engineering
repair (the idea is not changed).

  1 build       built and non-empty >= 1/2 per editor arm (none / raw-native / attr)
  2 isolation   every session launch's gen_00/rse_guard_check.json: all tools called with E_a / E_b / P / sealed ids
                refused, the S positive control passed; plus the history / ledger directories scanned
  3 note        every built candidate's note has the five fields; the consistency checker ran on every candidate
  4 generation  every job at cap 64k; exactly 2 samples per item (j = 0, 1) for candidates / random / zero, 8 for the
                parent; trajectories run naturally past 16k; served context >= 64k + prompt (and, real runs, the
                checkpoint's max_position_embeddings >= that)
  5 throughput  measured GPU-hours per trajectory vs the plan's 0.0015; > 30% above -> STOP and ask the user
"""
from __future__ import annotations

import json
from pathlib import Path

from rse import config as C
from rse import readouts as R


def check_build(score_dirs: list[Path]) -> dict:
    per = {}
    for d in score_dirs:
        for r in json.loads((Path(d) / "candidates.json").read_text())["rows"]:
            if r["kind"] != "editor":
                continue
            a = r["arm"] if r["arm"] != "history" else "none"
            per.setdefault(a, [0, 0])
            per[a][0] += 1
            per[a][1] += int(r["status"] in ("ok", "degenerate", "over_cap") and bool(r.get("path")))
    ok = all(n > 0 and b / n >= 0.5 for n, b in per.values()) and set(per) >= {"none", "raw-native", "attr"}
    return {"pass": bool(ok), "built_of_allocated": {a: f"{b}/{n}" for a, (n, b) in per.items()}}


def check_isolation(run_dirs: list[Path], history_out: Path | None) -> dict:
    rows = {}
    ok = True
    for rd in run_dirs:
        p = Path(rd) / "gen_00" / "rse_guard_check.json"
        if not p.exists():
            rows[str(rd)] = "missing"
            ok = False
            continue
        g = json.loads(p.read_text())
        rows[str(rd)] = {"pass": g["pass"], "calls": g["n_calls"], "refused": g["n_refused"],
                         "control": g["positive_control"], "roles": sorted({r["role"] for r in g["rows"]})}
        ok &= bool(g["pass"]) and {"E_a", "E_b", "sealed"} <= set(rows[str(rd)]["roles"])
    if history_out is not None:
        from rse.guard import AccessGuard
        gd = AccessGuard.from_manifest()
        for p in Path(history_out).rglob("*"):
            if p.is_file() and gd.scan(p.read_text()):
                ok = False
                rows[str(p)] = "held-out id found"
    return {"pass": bool(ok), "launches": rows}


def check_notes(score_dirs: list[Path]) -> dict:
    n = valid = ran = 0
    flags = {}
    for d in score_dirs:
        for r in json.loads((Path(d) / "candidates.json").read_text())["rows"]:
            if r["kind"] != "editor":
                continue
            n += 1
            if r.get("path"):
                valid += int(bool(r.get("note_valid")))
            c = r.get("consistency") or {}
            ran += int("flag" in c)
            flags[c.get("flag")] = flags.get(c.get("flag"), 0) + 1
    built = sum(1 for d in score_dirs for r in json.loads((Path(d) / "candidates.json").read_text())["rows"]
                if r["kind"] == "editor" and r.get("path"))
    return {"pass": built > 0 and valid == built and ran == n, "candidates": n, "built_with_valid_note": f"{valid}/{built}",
            "consistency_ran": f"{ran}/{n}", "flags": flags}


def check_generation(score_dirs: list[Path], mock: bool, model_path: str | None) -> dict:
    tight, wide = C.caps()
    bad, past16, total, mx = [], 0, 0, 0
    for d in score_dirs:
        for jd in sorted((Path(d) / "gen").glob("*")):
            meta = json.loads((jd / "meta.json").read_text()) if (jd / "meta.json").exists() else {}
            if int(meta.get("cap") or 0) != wide:
                bad.append(f"{jd.name}: cap {meta.get('cap')}")
            want = C.PARENT_SAMPLES if jd.name == "parent" else 2
            for i, ss in R.load_records(jd).items():
                js = sorted(int(s["j"]) for s in ss)
                if js != list(range(want)):
                    bad.append(f"{jd.name}: an item has samples {js}, want 0..{want - 1}")
                    break
                for s in ss:
                    total += 1
                    mx = max(mx, int(s["n_tok"]))
                    past16 += int(s.get("finish") == "stop" and int(s["n_tok"]) > tight)
    mml = C.max_model_len()
    ctx = {"served_max_model_len": mml, "need": wide + 2048, "ok": mml >= wide + 2048}
    if not mock and model_path:
        from rsicore.config import resolve_model
        cfg = json.loads((Path(resolve_model(model_path)) / "config.json").read_text())
        mpe = cfg.get("max_position_embeddings") or (cfg.get("text_config") or {}).get("max_position_embeddings")
        ctx["checkpoint_max_position_embeddings"] = mpe
        ctx["ok"] = bool(ctx["ok"] and mpe and int(mpe) >= mml)
        ctx["num_hidden_layers"] = cfg.get("num_hidden_layers") or (cfg.get("text_config") or {}).get("num_hidden_layers")
    elif mock:
        ctx["note"] = "mock: the checkpoint context is NOT verified (GPU server only)"
    # a trajectory longer than 16k tokens shows the generation is not cut at the tight cap (finished_after_16k is
    # reported; on 50 x 2 problems it may legitimately be small)
    ok = not bad and total > 0 and mx > tight and ctx["ok"]
    return {"pass": bool(ok), "problems": bad[:10], "samples": total, "max_n_tok": mx,
            "finished_after_16k": past16, "context": ctx}


def check_throughput(score_dirs: list[Path], mock: bool) -> dict:
    h = n = 0.0
    for d in score_dirs:
        m = json.loads((Path(d) / "score_meta.json").read_text())
        h += m["gpu_hours"]
        n += m["n_trajectories"]
    if mock or not n:
        return {"pass": True, "measured": None, "note": "mock: no GPU time (measured on the server)"}
    per = h / n
    ratio = per / C.GPU_H_PER_TRAJ_EST
    return {"pass": ratio <= 1 + C.THROUGHPUT_TOLERANCE, "measured_gpu_h_per_trajectory": per,
            "plan_estimate": C.GPU_H_PER_TRAJ_EST, "ratio": ratio,
            "action": "STOP: more than 30% above the plan's estimate; ask the user before continuing"
            if ratio > 1 + C.THROUGHPUT_TOLERANCE else "ok: replace plan §6's estimate with the measured value"}


def run(run_dirs: list[Path], score_dirs: list[Path], history_out: Path | None, out: Path, mock: bool,
        model_path: str | None = None) -> dict:
    rep = {"build": check_build(score_dirs), "isolation": check_isolation(run_dirs, history_out),
           "note": check_notes(score_dirs), "generation": check_generation(score_dirs, mock, model_path),
           "throughput": check_throughput(score_dirs, mock), "mock": mock}
    rep["pass"] = all(rep[k]["pass"] for k in ("build", "isolation", "note", "generation", "throughput"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    L = ["# iter-0 smoke (plan §2.1)" + ("  [MOCK]" if mock else ""), ""]
    for k in ("build", "isolation", "note", "generation", "throughput"):
        L.append(f"- {k}: {'PASS' if rep[k]['pass'] else 'FAIL'} -- " +
                 json.dumps({x: v for x, v in rep[k].items() if x != 'pass'}, ensure_ascii=False)[:600])
    L.append(f"\n**overall: {'PASS' if rep['pass'] else 'FAIL (stop at engineering repair)'}**")
    (out / "smoke_report.md").write_text("\n".join(L) + "\n")
    return rep
