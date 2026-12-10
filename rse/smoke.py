"""Smoke step (iter-0 plan §2.1 + research-plan/iter-1 plan §4.1): on P, the first 2 sessions of every editor arm.
Any failed check stops at engineering repair (the idea is not changed).

  1 build       built and non-empty >= 1/2 per editor arm (none / raw-native / attr)
  2 isolation   every session launch's gen_00/rse_guard_check.json: all tools called with E_a / E_b / P ids and with
                synthetic forbidden ids refused, the sealed hashes all in the guard (the sealed list is never read), the
                S positive control passed; plus the published experience scanned
  3 note        every built candidate's note has the five fields (and its freeze record); the consistency checker ran
  4 generation  every score dir is COMPLETE (rse.readouts.verify_score_dir: the full job list = every usable row + the
                drift zero adapter, job locks, exactly the eval set's items, exactly j = 0, 1; completion record);
                trajectories run naturally past 16k; served context >= 64k + prompt (and, real runs, the checkpoint's
                max_position_embeddings >= that)
  5 throughput  GPU-hours per trajectory from the per-pass throughput ledgers (rse.score: seconds and NEW trajectories
                recorded when the work was done; a rerun of a complete stage adds nothing) vs the plan's 0.00335; more
                than 30% above -> STOP and write report/throughput_stop.json. Continuing needs the user's confirmation
                of THIS on-disk report: RSE_CONFIRM_THROUGHPUT=<value>@<sha256[:16] of throughput_stop.json>.
                Appended to the check's report, descriptive only (no rule reads it): generation_only_descriptive =
                GPU-h of the generation phase alone and busy replica-hours per new trajectory
  6 guard       iter-1: the v3 calibration exists (stable set re-derived from its 8 x 20 parent runs, hash = the run
                lock's); 7 zero adapters + 3 tiny random directions pass, the broken adapter is rejected
  7 trace       iter-1: every built candidate has a sandbox lineage; a FIXED load-chain probe (save / load / save
                through the real Workspace tools with lineage on, then rse.trace) must pass the three-way check; among
                the session candidates whose final program uses load_edit, >= 80% pass
  8 notes       iter-1: the smoke notes passed the validator with the iter-1 rules (structured evidence included), and
                the validator refuses a deliberately rule-breaking note (each new rule fires)
  9 p_gate      iter-1 decision 4: A/A and drift on P passed before the smoke cards (rse.gates)
"""
from __future__ import annotations

import hashlib
import json
import os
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
            per[a][1] += int((r.get("status_collect") or r["status"]) in ("ok", "over_cap") and bool(r.get("path")))
    ok = all(n > 0 and b / n >= 0.5 for n, b in per.values()) and set(per) >= {"none", "raw-native", "attr"}
    return {"pass": bool(ok), "built_of_allocated": {a: f"{b}/{n}" for a, (n, b) in per.items()}}


def check_isolation(run_dirs: list[Path], history_out: Path | None, mock: bool = False) -> dict:
    """Access guard (ids) per launch, plus audit round 2 B3: every launch's editor-sandbox probe passed
    (gen_00/rse_isolation_check.json: the canary next to the held-out role files neither readable nor listable, no
    network), the trace-replay sandbox passes the same probe now, and the held-out files lie under a root the sandbox
    denies."""
    from rse import isolation as ISO
    from rse import items as IT
    rows = {}
    ok = True
    for rd in run_dirs:
        ip = Path(rd) / "gen_00" / "rse_isolation_check.json"
        iso = json.loads(ip.read_text()) if ip.exists() else {"pass": False, "error": "missing"}
        rows[f"{rd}#editor_sandbox_probe"] = {"pass": bool(iso.get("pass")),
                                              "leaks": {a: v.get("leaks") for a, v in (iso.get("arms") or {}).items()},
                                              "network_isolation": iso.get("network_isolation")}
        ok &= bool(iso.get("pass"))
    rp = ISO.replay_probe(IT.canary_path())
    rows["replay_sandbox_probe"] = {"pass": bool(rp.get("pass")), "leaks": rp.get("leaks"), "error": rp.get("error"),
                                    "native_open_informational": (rp.get("probes") or {}).get("native_open_informational")}
    ok &= bool(rp.get("pass"))
    loc = IT.heldout_location()
    rows["heldout_location"] = loc
    ok &= bool(loc["ok"])
    for rd in run_dirs:
        p = Path(rd) / "gen_00" / "rse_guard_check.json"
        if not p.exists():
            rows[str(rd)] = "missing"
            ok = False
            continue
        g = json.loads(p.read_text())
        rows[str(rd)] = {"pass": g["pass"], "calls": g["n_calls"], "refused": g["n_refused"],
                         "control": g["positive_control"], "roles": sorted({r["role"] for r in g["rows"]})}
        rows[str(rd)]["sealed_hash_membership"] = g.get("sealed_hash_membership")
        ok &= bool(g["pass"]) and {"E_a", "E_b", "synthetic"} <= set(rows[str(rd)]["roles"]) and \
            bool((g.get("sealed_hash_membership") or {}).get("ok"))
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
        try:                                    # the FULL expected job list, not only the job dirs that exist
            R.verify_score_dir(Path(d))
        except SystemExit as e:
            bad.append(str(e)[:400])
        man = {}
        mp_ = Path(d) / "reference" / "reference_manifest.json"
        if mp_.exists():
            man = json.loads(mp_.read_text())
        own = list((Path(d) / "gen").glob("*"))
        if man.get("fresh"):                    # a reference generated by THIS run counts; an imported one never does
            own += list((Path(d) / "reference" / "gen").glob("*"))
        for jd in sorted(own):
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
    return {"pass": bool(ok), "problems": bad[:10], "samples_this_run": total, "max_n_tok_this_run": mx,
            "finished_after_16k_this_run": past16, "context": ctx,
            "evidence": "this run's own trajectories only (imported reference trajectories are not counted)"}


def throughput_inputs(score_dirs: list[Path]) -> tuple[float, int, str]:
    """(GPU-hours, new trajectories, sha256 of the ledgers) from the settled attempts of the throughput ledgers."""
    from rse import score as SC
    h, n, dig = 0.0, 0, hashlib.sha256()
    for d in score_dirs:
        p = Path(d) / SC.LEDGER
        txt = p.read_text() if p.exists() else ""
        dig.update(str(Path(d).name).encode())
        dig.update(txt.encode())
        st = SC.ledger_state(Path(d))
        h += st["gpu_hours"]
        n += st["new_trajectories"]
    return h, n, dig.hexdigest()


def ledger_problems(score_dirs: list[Path]) -> list[str]:
    """A missing ledger or an attempt that was opened and never settled makes the measurement unusable (B7)."""
    from rse import score as SC
    bad = []
    for d in score_dirs:
        st = SC.ledger_state(Path(d))
        if not st["exists"] or not st["passes"]:
            bad.append(f"{d}: no throughput ledger (or no settled attempt)")
        if st["open"]:
            bad.append(f"{d}: throughput attempt(s) {st['open']} opened and never settled")
    return bad


def generation_only(score_dirs: list[Path]) -> dict:
    """DESCRIPTIVE ONLY (never read by the stop rule, the confirmation or the authorization): from the 'descriptive'
    field of the settled ledger lines (rse.score.phase_record), the GPU-hours of the generation phase alone (natural +
    BF generation run x GPUs; without export, server start, adapter loads, guard, topic labels, job start-up) and the
    busy replica-hours (>= 1 generation request in flight on that replica), each per NEW trajectory of the same
    lines. Lines without the field (killed and settled later, or older code) are counted in `lines_without_timing`."""
    from rse import score as SC
    gen_h = busy_h = 0.0
    n_all = n_gen = n_busy = 0
    lines = missing = no_busy = 0
    for d in score_dirs:
        for e in SC.ledger_entries(Path(d)):
            if e["type"] != "close":
                continue
            lines += 1
            new = int(e.get("new_trajectories") or 0)
            n_all += new
            ds = e.get("descriptive") or {}
            if ds.get("generation_seconds") is None:
                missing += 1
                continue
            gen_h += float(ds["generation_seconds"]) * int(e.get("gpus") or 0) / 3600
            n_gen += new
            if ds.get("busy_replica_seconds") is None:
                no_busy += 1
            else:
                busy_h += float(ds["busy_replica_seconds"]) / 3600
                n_busy += new
    return {"note": "descriptive only: NOT used by the throughput stop rule above (which uses the full pass time incl. "
                    "export, server start and guard); for the user's judgement of a stop",
            "generation_gpu_hours": round(gen_h, 4), "new_trajectories_with_timing": n_gen,
            "generation_gpu_h_per_trajectory": (gen_h / n_gen) if n_gen else None,
            "busy_replica_hours": round(busy_h, 4) if lines - missing - no_busy > 0 else None,
            "busy_replica_h_per_trajectory": (busy_h / n_busy) if n_busy else None,
            "plan_estimate": C.GPU_H_PER_TRAJ_EST, "settled_lines": lines, "lines_without_timing": missing,
            "lines_without_busy_time": no_busy, "new_trajectories_all_lines": n_all}


def check_throughput(score_dirs: list[Path], mock: bool, out: Path | None = None) -> dict:
    """The stop rule (throughput_rule, unchanged) plus, appended last, the descriptive generation-only figures."""
    res = throughput_rule(score_dirs, mock, out)
    try:
        res["generation_only_descriptive"] = generation_only(score_dirs)
    except Exception as e:  # noqa: BLE001  (a descriptive figure never changes or breaks the check)
        res["generation_only_descriptive"] = {"note": "descriptive only", "error": str(e)[:300]}
    return res


def throughput_rule(score_dirs: list[Path], mock: bool, out: Path | None = None) -> dict:
    h, n, inputs = throughput_inputs(score_dirs)
    lp = ledger_problems(score_dirs)
    if lp:
        return {"pass": False, "measured": None, "problem": lp, "ledgers_sha256": inputs}
    if mock:
        return {"pass": True, "measured": None, "note": "mock: no GPU time (measured on the server)",
                "ledgers_sha256": inputs}
    if not n:
        return {"pass": False, "measured": None, "problem": "no trajectories in the throughput ledgers: unmeasurable"}
    per = h / n
    ratio = per / C.GPU_H_PER_TRAJ_EST
    over = ratio > 1 + C.THROUGHPUT_TOLERANCE
    res = {"pass": not over, "measured_gpu_h_per_trajectory": per, "measured_text": f"{per:.5f}",
           "plan_estimate": C.GPU_H_PER_TRAJ_EST, "ratio": ratio, "gpu_hours": h, "new_trajectories": n,
           "ledgers_sha256": inputs}
    if not over:
        res["action"] = "ok: replace plan §7's estimate with the measured value"
        return res
    stop = Path(out) / "throughput_stop.json" if out is not None else None
    rec = None
    if stop is not None:
        if stop.exists():
            rec = json.loads(stop.read_text())
        if rec is None or rec.get("ledgers_sha256") != inputs:
            rec = {"measured_text": f"{per:.5f}", "ratio": ratio, "ledgers_sha256": inputs,
                   "score_dirs": [str(d) for d in score_dirs]}
            stop.parent.mkdir(parents=True, exist_ok=True)
            stop.write_text(json.dumps(rec, indent=1))
    need = f"{per:.5f}@{hashlib.sha256(stop.read_bytes()).hexdigest()[:16]}" if stop is not None else None
    conf = os.environ.get(C.THROUGHPUT_CONFIRM_ENV)
    confirmed = bool(conf and need and conf.strip() == need)
    res["confirmation"] = {"env": C.THROUGHPUT_CONFIRM_ENV, "given": conf, "required": need,
                           "report": str(stop) if stop is not None else None, "matches_this_run": confirmed}
    res["action"] = ("confirmed for this run by the user (value and hash of this run's failed report)" if confirmed
                     else f"STOP: {ratio:.2f}x the plan's estimate (> 1.30x). Ask the user; continue only with "
                          f"{C.THROUGHPUT_CONFIRM_ENV}={need}")
    return res


def check_guard(guard_dir: Path | None) -> dict:
    if guard_dir is None:
        return {"pass": False, "problem": "no guard dir given"}
    from rse import degen as DEG
    p = Path(guard_dir) / DEG.CALIB_NAME
    try:
        cal = DEG.load_calibration(p)
    except SystemExit as e:
        return {"pass": False, "problem": str(e)}
    sp = Path(guard_dir) / "guard_stability.json"
    if not sp.exists():
        return {"pass": False, "problem": f"{sp} missing", "calibration": cal["hash"]}
    st = json.loads(sp.read_text())
    ok = bool(st.get("pass")) and st.get("calibration") == cal["hash"]
    from rse import runlock as RL
    rd = RL.find_out(Path(guard_dir))
    try:
        if rd is None:
            raise SystemExit("no run_lock.json")
        RL.verify(rd, guard_calibration=cal["hash"])
    except SystemExit as e:
        return {"pass": False, "problem": f"guard calibration not the run lock's: {e}", "calibration": cal["hash"]}
    return {"pass": ok, "calibration": cal["hash"], "stable_prompts": len(cal["stable"]),
            "parent_bad_per_run": cal.get("parent_bad_per_run"),
            "rows": [{k: r[k] for k in ("name", "n_bad", "reject", "expected_reject", "ok")} for r in st.get("rows", [])]}


def trace_probe(work: Path, mock: bool = True, model_path: str | None = None, store=None) -> dict:
    """A FIXED save / load / save chain through the lora_code Workspace tools (lineage on, as in an rse launch), a
    session transcript of it, then rse.trace on the final load-only program: must pass the three-way check. Real runs
    (audit round 2): the REAL weight store of the run's checkpoint (CPU: svd -> scale_singular -> save_edit ->
    load_edit -> svd -> scale_singular -> save_edit, a real LoRA saved as safetensors and loaded back); MockStore only
    with --mock."""
    import shutil

    from lora_code.primitives.train import TrainData
    from lora_code.tools import Workspace, _write_lineage

    from rse import collect as CO
    from rse import trace as T
    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    gd = work / "gen_00"
    (gd / "editor").mkdir(parents=True)
    train = TrainData({f"t/{i}": {"messages": [{"role": "user", "content": "q"}], "target": "a", "source": "gold"}
                       for i in range(8)})
    if not mock and store is None:
        from lora_code.primitives.weights import WeightStore
        from rsicore.config import resolve_model
        store = WeightStore(Path(resolve_model(str(model_path))))
    if mock:
        from lora_code.mock import MockStore
        store = MockStore()
    if not mock:
        return _trace_probe_real(gd, store, train)
    ws = Workspace(mock=True, store=store, train=train, cfg={"lora": {"rank_cap": 64, "norm_cap_tau": 0.1}},
                   out_dir=gd, budget={"gpu_seconds": 500})
    ws.lineage_on = True
    api = ws.build_api()
    mods = [m for m in ws.store.modules() if m.endswith("down_proj")][:2]
    code1 = (f"a1 = api.acts({mods[0]!r}, ids=['t/1', 't/2'])['handle']\n"
             f"a2 = api.acts({mods[0]!r}, ids=['t/3'])['handle']\n"
             "d = api.direction(a1 + '.out_mean', a2 + '.out_mean')['vector']\n"
             "lo = api.new_lora()['lora']\n"
             f"lo = api.from_direction(lo, {mods[0]!r}, d, a1 + '.in_mean', 0.05)['lora']\n"
             "api.save_edit(lo, 'probe_part')")
    code2 = ("lo2 = api.load_edit(name='probe_part')['lora']\n"
             f"s = api.svd({mods[1]!r}, k=4)['handle']\n"
             f"lo3 = api.scale_singular(lo2, {mods[1]!r}, s, [0], [0.9])['lora']\n"
             "api.save_edit(lo3, 'probe_final')")
    cid = "g00_t0_s00"
    rows = []
    ws.begin_program(cid + "~x")
    a1 = api.call("acts", {"module": mods[0], "ids": ["t/1", "t/2"]})["handle"]
    a2 = api.call("acts", {"module": mods[0], "ids": ["t/3"]})["handle"]
    d = api.call("direction", {"a": a1 + ".out_mean", "b": a2 + ".out_mean"})["vector"]
    lo = api.call("new_lora", {})["lora"]
    lo = api.call("from_direction", {"lora": lo, "module": mods[0], "direction": d, "key": a1 + ".in_mean",
                                     "alpha": 0.05})["lora"]
    api.call("save_edit", {"handle": lo, "name": "probe_part"})
    rows.append({"role": "tool", "name": "run_python", "r": 1, "args": {"code": code1},
                 "content": json.dumps({"ok": True, "stdout": "", "tool_calls": {"save_edit": 1}})})
    lo2 = api.call("load_edit", {"name": "probe_part"})["lora"]
    s = api.call("svd", {"module": mods[1], "k": 4})["handle"]
    lo3 = api.call("scale_singular", {"lora": lo2, "module": mods[1], "svd": s, "idx": [0], "factors": [0.9]})["lora"]
    api.call("save_edit", {"handle": lo3, "name": "probe_final"})
    rows.append({"role": "tool", "name": "run_python", "r": 2, "args": {"code": code2},
                 "content": json.dumps({"ok": True, "stdout": "", "tool_calls": {"save_edit": 1}})})
    ws.end_program(cid + "~x")
    ws.begin_program(cid)
    lo4 = api.call("load_edit", {"name": "probe_final"})["lora"]
    obj = ws._get(lo4)
    _write_lineage(ws, cid, {"lora": lo4})
    ws.end_program(cid)
    (gd / "editor" / "thread_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = gd / "obj.json"
    p.write_text(json.dumps(obj.to_json()))
    facts = CO.edit_facts(p, mock=True)
    (gd / "diagnostics.json").write_text(json.dumps({"rows": [
        {"module": m, "layer": int(m.split(".")[1]), "leaf": m.split(".")[-1], "out": 64, "in": 64}
        for m in ws.store.modules()]}))
    tr = T.candidate_trace(gd, 0, cid, "def main(api):\n    return {'lora': api.load_edit('probe_final')['lora']}\n",
                           facts)
    return {"pass": bool(tr["check"]["pass"]), "flag": tr["check"]["flag"],
            "three_way": {k: tr["check"][k] for k in ("slice_lineage", "lineage_artifact", "slice_artifact")},
            "notes": tr["notes"][:4], "detail": {k: v for k, v in tr["check"]["detail"].items()
                                                  if k != "slice_artifact"}}


def _trace_probe_real(gd: Path, store, train) -> dict:
    from lora_code.tools import Workspace, _write_lineage

    from rse import collect as CO
    from rse import trace as T
    ws = Workspace(mock=False, store=store, train=train, cfg={"lora": {"rank_cap": 64, "norm_cap_tau": 0.1}},
                   out_dir=gd, budget={"gpu_seconds": 500})
    ws.lineage_on = True
    api = ws.build_api()
    mods = [m for m in store.modules() if m.endswith("down_proj")][:2]
    if len(mods) < 2:
        mods = store.modules()[:2]
    code1 = (f"s = api.svd({mods[0]!r}, k=4)['handle']\n"
             "lo = api.new_lora()['lora']\n"
             f"lo = api.scale_singular(lo, {mods[0]!r}, s, [0], [0.95])['lora']\n"
             "api.save_edit(lo, 'probe_part')")
    code2 = ("lo2 = api.load_edit(name='probe_part')['lora']\n"
             f"s2 = api.svd({mods[1]!r}, k=4)['handle']\n"
             f"lo3 = api.scale_singular(lo2, {mods[1]!r}, s2, [0], [0.9])['lora']\n"
             "api.save_edit(lo3, 'probe_final')")
    cid = "g00_t0_s00"
    rows = []
    ws.begin_program(cid + "~x")
    s1 = api.call("svd", {"module": mods[0], "k": 4})["handle"]
    lo = api.call("new_lora", {})["lora"]
    lo = api.call("scale_singular", {"lora": lo, "module": mods[0], "svd": s1, "idx": [0], "factors": [0.95]})["lora"]
    api.call("save_edit", {"handle": lo, "name": "probe_part"})
    rows.append({"role": "tool", "name": "run_python", "r": 1, "args": {"code": code1},
                 "content": json.dumps({"ok": True, "stdout": "", "tool_calls": {"save_edit": 1}})})
    lo2 = api.call("load_edit", {"name": "probe_part"})["lora"]
    s2 = api.call("svd", {"module": mods[1], "k": 4})["handle"]
    lo3 = api.call("scale_singular", {"lora": lo2, "module": mods[1], "svd": s2, "idx": [0], "factors": [0.9]})["lora"]
    api.call("save_edit", {"handle": lo3, "name": "probe_final"})
    rows.append({"role": "tool", "name": "run_python", "r": 2, "args": {"code": code2},
                 "content": json.dumps({"ok": True, "stdout": "", "tool_calls": {"save_edit": 1}})})
    ws.end_program(cid + "~x")
    ws.begin_program(cid)
    lo4 = api.call("load_edit", {"name": "probe_final"})["lora"]
    obj = ws._get(lo4)
    _write_lineage(ws, cid, {"lora": lo4})
    ws.end_program(cid)
    (gd / "editor" / "thread_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = gd / "probe_final.safetensors"
    obj.save_raw(p)                                       # a real LoRA on disk, read back by the trace check
    facts = CO.edit_facts(p, mock=False, store=store)
    (gd / "diagnostics.json").write_text(json.dumps({"rows": [
        {"module": m, "layer": int(m.split(".")[1]), "leaf": m.split(".")[-1], "out": store.shape(m)[0],
         "in": store.shape(m)[1]} for m in store.modules() if m.split(".")[0] == "layers"]}))
    tr = T.candidate_trace(gd, 0, cid, "def main(api):\n    return {'lora': api.load_edit('probe_final')['lora']}\n",
                           facts)
    return {"pass": bool(tr["check"]["pass"]) and facts["n_modules"] == 2, "flag": tr["check"]["flag"],
            "real_lora": {"path": str(p), "modules": facts["modules"], "ranks": facts["ranks"]},
            "three_way": {k: tr["check"][k] for k in ("slice_lineage", "lineage_artifact", "slice_artifact")},
            "notes": tr["notes"][:4]}


def check_trace(score_dirs: list[Path], min_rate: float = 0.8, probe_dir: Path | None = None, mock: bool = True,
                model_path: str | None = None) -> dict:
    built = with_lin = 0
    load_rows, unbuilt_rows, passed = [], [], 0
    for d in score_dirs:
        for r in json.loads((Path(d) / "candidates.json").read_text())["rows"]:
            if r["kind"] != "editor":
                continue
            tr = r.get("trace") or {}
            is_built = bool(r.get("path") and (r.get("status_collect") or r.get("status")) in ("ok", "over_cap"))
            if is_built:
                built += 1
                with_lin += int(bool(tr.get("lineage_source")))
            if tr.get("needs_trace"):
                ok = bool((tr.get("check") or {}).get("pass"))
                if not is_built:
                    unbuilt_rows.append({"name": r["name"], "status": r.get("status_collect") or r.get("status"),
                                         "flag": (tr.get("check") or {}).get("flag")})
                    continue
                load_rows.append({"name": r["name"], "flag": (tr.get("check") or {}).get("flag"), "pass": ok})
                passed += int(ok)
    rate = passed / len(load_rows) if load_rows else None
    lin_ok = built > 0 and with_lin == built
    try:
        probe = trace_probe(probe_dir or (Path(score_dirs[0]).parent / "trace_probe"), mock=mock, model_path=model_path)
    except Exception as e:  # noqa: BLE001 - a probe that cannot run is a failure, never a pass
        probe = {"pass": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    ok = lin_ok and probe["pass"] and (rate is None or rate >= min_rate)
    return {"pass": bool(ok), "built_with_lineage": f"{with_lin}/{built}", "load_chain_probe": probe,
            "load_edit_candidates": len(load_rows), "three_way_pass_rate": rate, "rows": load_rows,
            "unbuilt_load_edit_candidates": unbuilt_rows,
            "note": None if load_rows else "no smoke session candidate used load_edit: only the fixed probe exercised it"}


BAD_NOTES = ("- [编辑类] 晚期层 → 退化的候选一定涨 → +1.00 [+0.50, +1.50]（依据 E1；n=1） → 高置信度，禁止其他做法\n"
             "- [流程类] 先诊断 → 有效 → +1.00 [+0.50, +1.50]（依据 F1；n=4） → 避免不诊断\n"
             "这是列表之外的正文")


def check_notes_rules(card_dir: Path | None) -> dict:
    from rse import notes as NO
    ev = NO.Evidence({"H_t00": {"layers": [3], "intervals": [(0.5, 1.5)]}, "H_t01": {"layers": [7], "intervals": []}},
                     {"E1": {"cards": ["H_t00", "H_t01"], "interval": (0.4, 1.5), "n": 2},
                      "F1": {"cards": ["H_t00"], "interval": (0.5, 1.5), "n": 1}})
    v = NO.validate(BAD_NOTES, NO.allowed_numbers("1.00 0.50 1.50 1 4"), None, ev)
    fired = {k: bool(v[k]) for k in ("support", "status", "layers", "advice", "evidence", "format")}
    meta = {}
    if card_dir is not None and (Path(card_dir) / "notes_meta.json").exists():
        meta = json.loads((Path(card_dir) / "notes_meta.json").read_text())
    ran = set(NO.RULE_KEYS) <= set(meta.get("rules") or []) and bool(meta.get("final_ok"))
    return {"pass": bool(ran and all(fired.values())), "smoke_notes_passed_iter1_rules": ran,
            "attempts": meta.get("attempts"), "rules_fire_on_bad_note": fired}


def check_p_gate(score_dirs: list[Path], n_boot: int = C.N_BOOT) -> dict:
    """The P stage gate (A/A + drift) of the first P scoring before the smoke cards, and (audit round 2) the drift
    check of EVERY P scoring of this run (the second one's fresh zero adapter too)."""
    from rse import gates as GA
    out = {"pass": True, "drift": {}}
    try:
        g = GA.require(Path(score_dirs[0]), "P")
        out["aa"] = (g.get("aa") or {}).get("pooled_zero_minus_parent")
    except SystemExit as e:
        return {"pass": False, "problem": str(e)[:400]}
    for d in score_dirs:
        try:
            sc = R.Scores(Path(d))
            dr = R.drift_check(sc, n_boot)
            out["drift"][str(d)] = {"pass": dr["pass"], "new_minus_pooled_points": dr.get("new_minus_pooled_points")}
            out["pass"] &= bool(dr["pass"])
        except SystemExit as e:
            out["drift"][str(d)] = {"pass": False, "problem": str(e)[:300]}
            out["pass"] = False
    return out


def run(run_dirs: list[Path], score_dirs: list[Path], history_out: Path | None, out: Path, mock: bool,
        model_path: str | None = None, guard_dir: Path | None = None, card_dir: Path | None = None) -> dict:
    from rse import runlock as RL
    root = RL.find_out(Path(score_dirs[0]))
    if root is None:
        raise SystemExit("rse.smoke: no run lock above the score dirs")
    lock = RL.load(root)
    modes = {str(d): bool(json.loads((Path(d) / "candidates.json").read_text()).get("mock")) for d in score_dirs}
    if bool(lock["core"].get("mock")) != bool(mock) or any(v != bool(mock) for v in modes.values()):
        raise SystemExit(f"rse.smoke: --mock={mock} but the run lock says mock={lock['core'].get('mock')} and the score "
                         f"dirs {modes}: a smoke report is written only in the run's own mode")
    if len(score_dirs) != 2:
        raise SystemExit("rse.smoke: both P score dirs of this run are required (history and main)")
    rep = {"build": check_build(score_dirs), "isolation": check_isolation(run_dirs, history_out, mock),
           "note": check_notes(score_dirs), "generation": check_generation(score_dirs, mock, model_path),
           "throughput": check_throughput(score_dirs, mock, out), "guard": check_guard(guard_dir),
           "trace": check_trace(score_dirs, probe_dir=Path(out) / "trace_probe", mock=mock, model_path=model_path),
           "notes_rules": check_notes_rules(card_dir), "p_gate": check_p_gate(score_dirs), "mock": mock}
    rep["pass"] = all(rep[k]["pass"] for k in CHECKS)
    quality = all(rep[k]["pass"] for k in CHECKS if k != "throughput")
    conf = (rep["throughput"].get("confirmation") or {}).get("matches_this_run", False)
    measurable = rep["throughput"].get("ledgers_sha256") is not None and not rep["throughput"].get("problem")
    rep["execution_permitted"] = bool(rep["pass"] or (quality and conf and measurable))
    rep["authorization"] = authorization(root, lock, score_dirs, mock, rep)
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    L = ["# iter-1 smoke (plan §4.1)" + ("  [MOCK]" if mock else ""), ""]
    for k in CHECKS:
        L.append(f"- {k}: {'PASS' if rep[k]['pass'] else 'FAIL'} -- " +
                 json.dumps({x: v for x, v in rep[k].items() if x != 'pass'}, ensure_ascii=False)[:700])
    if rep["pass"]:
        overall = "PASS"
    elif rep["execution_permitted"]:
        overall = ("FAIL (throughput above the estimate); continuing only because this run's measured value was "
                   f"confirmed via {C.THROUGHPUT_CONFIRM_ENV}")
    else:
        overall = "FAIL (stop at engineering repair" + ("; throughput needs a fresh per-run confirmation" if quality else "") + ")"
    L.append(f"\n**overall: {overall}**")
    (out / "smoke_report.md").write_text("\n".join(L) + "\n")
    return rep


CHECKS = ("build", "isolation", "note", "generation", "throughput", "guard", "trace", "notes_rules", "p_gate")


# ---------------------------------------------------------------- authorization of the later stages (audit round 2 B7)
def _sha_file(p: Path) -> str | None:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def authorization(root: Path, lock: dict, score_dirs: list[Path], mock: bool, rep: dict) -> dict:
    """What the permission is bound to: this run (run lock core), its mode, both P completion records and the
    measurement digest (the settled throughput ledgers)."""
    from rse import chain as CH
    from rse import readouts as R_
    _, _, dig = throughput_inputs(score_dirs)
    return {"mode": "mock" if mock else "real", "run_lock_core_sha": lock["core_sha"],
            "p_score_dirs": [CH.run_rel(root, Path(d)) for d in score_dirs],      # relative to the run dir
            "p_completion_sha256": [_sha_file(Path(d) / R_.COMPLETE) for d in score_dirs],
            "measurement_sha256": dig, "throughput_measured": rep["throughput"].get("measured_text"),
            "throughput_confirmed": bool((rep["throughput"].get("confirmation") or {}).get("matches_this_run")),
            "permitted": bool(rep["execution_permitted"])}


def authorize(run_dir: Path, mock: bool, report: Path | None = None) -> dict:
    """Stages 1-6: the smoke permission must be of THIS run and mode, its P completion records and measurement must be
    the current files, no throughput attempt may be open, and the permission must be granted. SystemExit otherwise."""
    from rse import readouts as R_
    from rse import runlock as RL
    run_dir = Path(run_dir)
    rp = Path(report) if report else run_dir / "smoke" / "report" / "smoke_report.json"
    if not rp.exists():
        raise SystemExit(f"rse.smoke: no smoke report {rp}: run 00_smoke.sh first")
    rep = json.loads(rp.read_text())
    a = rep.get("authorization") or {}
    lock = RL.load(run_dir)
    bad = []
    if a.get("mode") != ("mock" if mock else "real") or bool(lock["core"].get("mock")) != bool(mock):
        bad.append(f"the smoke report is of mode {a.get('mode')!r}, this stage runs "
                   f"{'mock' if mock else 'real'} (run lock mock={lock['core'].get('mock')})")
    if a.get("run_lock_core_sha") != lock["core_sha"]:
        bad.append("the smoke report belongs to another run (run lock)")
    from rse import chain as CH
    dirs = [CH.run_path(run_dir, x) for x in a.get("p_score_dirs") or []]
    if len(dirs) != 2:
        bad.append("the smoke report does not name both P score dirs")
    else:
        if [_sha_file(d / R_.COMPLETE) for d in dirs] != a.get("p_completion_sha256") or \
                None in (a.get("p_completion_sha256") or [None]):
            bad.append("a P completion record changed (or is missing) since the smoke report")
        lp = ledger_problems(dirs)
        if lp:
            bad += lp
        if throughput_inputs(dirs)[2] != a.get("measurement_sha256"):
            bad.append("the throughput ledgers changed since the smoke report (measurement digest)")
    if not a.get("permitted"):
        bad.append("the smoke report does not permit execution")
    if bad:
        raise SystemExit("rse.smoke: execution not authorized:\n  - " + "\n  - ".join(bad))
    return a
