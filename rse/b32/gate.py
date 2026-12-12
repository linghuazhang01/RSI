"""b32 gate (fixed 32k budget; spec section 9.4) and the descriptive 64k follow-up report (9.5).

Per candidate c in (T1, C1), on the frozen headroom set H at CAP = 32,768 (truncation = failure):
    readout_H = rse.i2.outcomes.compare(c, ref = zT + zC pooled, H, CAP, random = matched random, level 0.975)
    guard_V   = rse.i2.outcomes.compare(c, zV, V, CAP, level 0.95)          (solved-item guard, V = E minus H)
    pass       = lower(dC_H) > 0  AND  lower(dC_H(c) - dC_H(random)) > 0  AND  lower(dC_V) > -3 points
                 (the guard is vacuous when V is empty)
    reject     = upper(dC_H) < +5 points                    (checked only when pass fails)
    unresolved = otherwise
Bounds are one-sided by-item bootstrap bounds (one shared item resample per comparison, rse.i2.outcomes.compare);
0.975 = Bonferroni over the two candidates. A candidate that was never built is NOT evaluated
(rse.lcb.stage.not_built_verdict: construction_failed / not_built); a built candidate that the guard rejected at
scoring is judged as the zero edit (but a candidate usable on H and guard-rejected at the solved stage fails the
solved-item guard criterion); an unusable random is the reference. Run verdict = rse.lcb.stage.run_verdict.
Descriptive only (no gate role): dW, dT, the split of dC into T->C = -dT and W->C = -dW (net flows of item rates,
dC = -dT - dW exactly; the bounds are the negated dT / dW bounds), mean generated tokens of finished samples, lengths,
the matched random's own guard readout.

Follow-up (b32_05_followup.sh, descriptive): C / W / T at 65,536 for each passed candidate and zF on H, dC64
(level 0.95) and the label 'better' (lower(dC64) > 0), 'faster' (the 32k pass holds, lower(dC64) <= 0 and the 32k
dT point < 0), else 'neither'.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from rse.b32 import config as K

IDX_SEED_H, IDX_SEED_V, IDX_SEED_F = 2032, 2033, 2034


# ---------------------------------------------------------------- pure helpers (tested on synthetic Records)
def verdict_of(rd: dict, gd: dict | None, v_empty: bool) -> tuple:
    """(verdict, criteria) from the H readout and the V guard readout."""
    crit = {"dC_lo_gt_0": bool(rd["dC"]["lo"] > 0),
            "vs_random_lo_gt_0": bool(rd["vs_random_dC"]["lo"] > 0),
            "guard_lo_gt_minus3": True if v_empty else bool(gd["dC"]["lo"] > K.GUARD_MARGIN_POINTS),
            "dC_hi_lt_5": bool(rd["dC"]["hi"] < K.REJECT_UPPER_POINTS)}
    if crit["dC_lo_gt_0"] and crit["vs_random_lo_gt_0"] and crit["guard_lo_gt_minus3"]:
        return "pass", crit
    if crit["dC_hi_lt_5"]:
        return "reject", crit
    return "unresolved", crit


def flows(rd: dict) -> dict:
    """T->C = -dT and W->C = -dW (point; bounds negated and swapped). dC = -dT - dW exactly (per item C + W + T = 1)."""
    def neg(b):
        return {"point": round(-b["point"], 4), "lo": round(-b["hi"], 4), "hi": round(-b["lo"], 4)}
    return {"T_to_C": neg(rd["dT"]), "W_to_C": neg(rd["dW"]),
            "identity_residual": round(rd["dC"]["point"] + rd["dT"]["point"] + rd["dW"]["point"], 6),
            "note": "net flows of item rates (samples are unpaired): T_to_C = -dT, W_to_C = -dW, dC = -dT - dW"}


def mean_finished_tokens(rec, ids: list) -> float | None:
    """Mean n_tok of the finished (finish 'stop') samples of rec on ids; None without such a sample."""
    if rec is None:
        return None
    xs = [int(s.get("n_tok") or 0) for i in ids for _, s in rec.samples.get(i, []) if s.get("finish") == "stop"]
    return round(sum(xs) / len(xs), 1) if xs else None


def readout_H(cand, rand, ref, ids: list, sel, idx, cap: int = K.CAP) -> dict:
    """rse.i2.outcomes.compare at level 0.975 (an unusable candidate = None = the zero edit; an unusable random = the
    reference)."""
    from rse.i2 import outcomes as O
    rd = O.compare(cand, ref, ids, cap, random=rand if rand is not None else ref, selection=sel, idx=idx,
                   level=K.LEVEL)
    if rand is None:
        rd.update(random_dC=0.0, random_usable=False)
    return rd


def guard_V(cand, zero, ids: list, sel, idx, cap: int = K.CAP) -> dict:
    from rse.i2 import outcomes as O
    return O.compare(cand, zero, ids, cap, selection=sel, idx=idx, level=K.GUARD_LEVEL)


def judge(cand_H, rand_H, ref_H, H: list, sel_H, idx_H, cand_V=None, rand_V=None, zero_V=None, V: list | None = None,
          sel_V=None, idx_V=None) -> dict:
    """The per-candidate gate record from Records (the testable core of gate())."""
    from rse.i2 import stage1 as S1
    V = list(V or [])
    rd = readout_H(cand_H, rand_H, ref_H, H, sel_H, idx_H)
    gd = guard_V(cand_V, zero_V, V, sel_V, idx_V) if V else None
    rg = guard_V(rand_V, zero_V, V, sel_V, idx_V) if V else None
    v, crit = verdict_of(rd, gd, not V)
    # usable on H but rejected by the degeneracy guard at the solved stage: reading it as the zero edit on V would
    # give the guard a free pass (dC_V = 0) to an edit the guard calls degenerate; the guard criterion fails instead
    guard_unusable = bool(V) and cand_H is not None and cand_V is None
    if guard_unusable:
        crit["guard_lo_gt_minus3"] = False
        v = "reject" if crit["dC_hi_lt_5"] else "unresolved"
    return {"verdict": v, "evaluated": True, "criteria": crit, "readout_H": rd, "guard_V": gd,
            "guard_unusable_on_V": guard_unusable,
            "guard_vacuous": not V, "random_guard_V": rg, "flows": flows(rd),
            "dW": rd["dW"], "dT": rd["dT"],
            "mean_tokens_finished": {"cand": mean_finished_tokens(cand_H, H), "ref": mean_finished_tokens(ref_H, H),
                                     "random": mean_finished_tokens(rand_H, H)},
            "lengths": {"cand": S1.length_summary(cand_H, H), "ref": S1.length_summary(ref_H, H),
                        "random": S1.length_summary(rand_H, H)},
            "usable": cand_H is not None, "random_usable": rand_H is not None,
            "usable_V": cand_V is not None if V else None}


# ---------------------------------------------------------------- the gate
def _paths(run_dir: Path):
    from rse.b32 import common as CM
    return CM.Paths(Path(run_dir))


def _check_digests(stage: Path, rows: dict) -> None:
    spec = json.loads((Path(stage) / "stage.json").read_text())["spec"]
    for a in spec["adapters"]:
        if a["kind"] != "zero" and a["name"] in rows and a.get("art_digest") != rows[a["name"]].get("art_digest"):
            raise SystemExit(f"rse.b32 gate: {stage.name}/stage.json scored {a['name']} with digest "
                             f"{a.get('art_digest')}, build/candidates.json has {rows[a['name']].get('art_digest')}: "
                             "refused")


def _stage_blocks(stage: Path) -> dict:
    spec = json.loads((Path(stage) / "stage.json").read_text())["spec"]
    return {a["name"]: [int(b) for b in a["blocks"]] for a in spec["adapters"]}


def _write(P, out: dict) -> None:
    from rse.b32 import common as CM
    CM.dump(P.analysis / "gate.json", out)
    (P.analysis / "report.md").write_text(report_md(out))


def gate(run_dir: Path, dom, mock: bool, n_boot: int = K.N_BOOT) -> dict:
    from rse import runlock as RL
    from rse.b32 import build as BD
    from rse.b32 import common as CM
    from rse.b32 import evaluate as EV
    from rse.b32 import health as HL
    from rse.b32 import lock as LK
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    from rse.lcb import stage as ST
    if not mock and int(n_boot) < K.N_BOOT:
        raise SystemExit(f"rse.b32 gate: n_boot {n_boot} < {K.N_BOOT}: the bounds of a real run need at least "
                         f"{K.N_BOOT} by-item resamples")
    run_dir = Path(run_dir)
    LK.lock(run_dir, dom, mock)
    RL.verify(run_dir, b32_build=BD.build_lock_value(dom))
    P = _paths(run_dir)
    hf = HL.headroom(run_dir, dom)
    rows = BD.rows(run_dir)
    H, V = list(hf["H"]["ids"]), list(hf["V"]["ids"])
    cj = json.loads((P.build / "candidates.json").read_text())
    out = {"mock": bool(mock), "domain": dom.name, "dataset": dom.dataset, "cap": K.CAP, "generation": 1,
           "headroom": {"n_H": len(H), "n_V": len(V), "n_E": hf.get("n_E"), "H_sha256": hf["H"]["sha256"],
                        "V_sha256": hf["V"]["sha256"], "rule": hf.get("rule"), "record_sha256": hf["record_sha256"]},
           "build": {n: {k: r.get(k) for k in ("status", "art_digest", "usable_build", "not_built_reason", "error")}
                     for n, r in rows.items()},
           "material": cj.get("material"), "level": K.LEVEL, "family": K.FAMILY, "guard_level": K.GUARD_LEVEL,
           "guard_margin_points": K.GUARD_MARGIN_POINTS, "reject_upper_points": K.REJECT_UPPER_POINTS,
           "n_boot": int(n_boot), "written": time.strftime("%F %T")}
    if (P.eval / "no_candidate.json").exists() or BD.build_state(run_dir) == "no_usable_candidate":
        out.update(verdict="no_usable_candidate", passed=[], evaluated=[], not_evaluated=list(K.CANDIDATES),
                   candidates={c: {"verdict": ST.not_built_verdict(rows.get(c, {})), "evaluated": False,
                                   "build_status": rows.get(c, {}).get("status")} for c in K.CANDIDATES},
                   next="neither construction produced an edit: fix the construction within the caps (a construction "
                        "failure is not a negative result), or report it")
        _write(P, out)
        return out
    comp = SC2.verify_complete(P.eval)
    cnt = json.loads((P.eval / "counts.json").read_text())
    core = EV.counts_core(cnt)
    RL.verify(run_dir, **{EV.LOCK_COUNTS: core})
    if cnt.get("hard_record_sha256") != hf["record_sha256"]:
        raise SystemExit("rse.b32 gate: eval/counts.json was made for another frozen headroom set: refused")
    _check_digests(P.eval, rows)
    sel_info = EV.selection_of(hf)
    have = _stage_blocks(P.eval)
    if have != {n: b for n, b in EV.eval_layout(cnt, sel_info).items() if n in have}:
        raise SystemExit("rse.b32 gate: eval/stage.json blocks differ from the locked layout: refused")
    view = HL.view(run_dir, dom, dom.health_stage("E"))   # the selection samples: the E health stage
    sel_H = view.records(H)
    recs = {z: dom.records(P.eval, z) for z in K.ZEROS}
    ref = recs["zT"].merged(recs["zC"], "ref")
    usable = comp["usable"]
    idx_H = O.item_index(len(H), int(n_boot), seed=IDX_SEED_H)
    v_empty = not V
    usable_V, zero_V, sel_V, idx_V = {}, None, None, None
    if not v_empty:
        comp_V = SC2.verify_complete(P.solved)
        _check_digests(P.solved, rows)
        gb = EV.guard_blocks(cnt)
        bad = {n: b for n, b in _stage_blocks(P.solved).items() if b != gb}
        if bad:
            raise SystemExit(f"rse.b32 gate: solved/stage.json blocks {bad} are not the locked guard blocks {gb}")
        usable_V = comp_V["usable"]
        zero_V = dom.records(P.solved, K.GUARD_ZERO)
        sel_V = view.records(V)
        idx_V = O.item_index(len(V), int(n_boot), seed=IDX_SEED_V)
    per = {}
    for c in K.CANDIDATES:
        r = K.RANDOM_OF[c]
        row = rows.get(c, {})
        if row.get("status") != "ok":
            per[c] = {"verdict": ST.not_built_verdict(row), "evaluated": False, "usable": False,
                      "random_usable": False, "build_status": row.get("status"),
                      "not_built_reason": row.get("not_built_reason") or row.get("error"),
                      "note": "not built, so not evaluated: not a negative result for this construction"}
            continue
        cand = dom.records(P.eval, c) if usable.get(c) else None
        rand = dom.records(P.eval, r) if usable.get(r) else None
        cV = dom.records(P.solved, c) if (not v_empty and usable_V.get(c)) else None
        rV = dom.records(P.solved, r) if (not v_empty and usable_V.get(r)) else None
        rec = judge(cand, rand, ref, H, sel_H, idx_H, cV, rV, zero_V, V, sel_V, idx_V)
        rec["build_status"] = row.get("status")
        notes = []
        if cand is None:
            notes.append("built but unusable at the H evaluation (guard-rejected): judged as the zero edit")
        if not v_empty and cV is None:
            notes.append("unusable at the solved-item guard stage (guard-rejected): "
                         + ("the guard criterion fails (usable on H, degenerate on V)" if cand is not None
                            else "judged as the zero edit on V"))
        if v_empty:
            notes.append("V is empty: the solved-item guard is vacuous")
        rec["notes"] = notes
        per[c] = rec
    rv = ST.run_verdict(per)
    nb = "; ".join(f"{c} was not built ({per[c].get('build_status')}), so it was not evaluated: not a negative "
                   "result for that construction" for c in rv["not_evaluated"])
    nxt = {"pass": "candidate(s) " + ", ".join(rv["passed"]) + " pass at the fixed 32k budget: stop and report to the "
                   "user; the optional 64k follow-up (b32_05_followup.sh) tells 'faster' from 'better'",
           "reject": "both edits were evaluated and show no measurable gain at the 32k budget: report the negative "
                     "result or return to the method design",
           "reject_partial": ", ".join(rv["evaluated"]) + " was evaluated and shows no measurable gain; the other "
                             "construction failed (not a negative result)",
           "unresolved": "not precise enough: add samples or items only (decide with "
                         "<run>/calibration/calibration.md), then judge again"}[rv["verdict"]]
    out.update(verdict=rv["verdict"], passed=rv["passed"], evaluated=rv["evaluated"],
               not_evaluated=rv["not_evaluated"], candidates=per, counts=cnt, usable=usable, usable_V=usable_V,
               n_items=len(H), next=nxt + (f". {nb}" if nb else ""),
               eval_complete_sha256=CM.sha_file(P.eval / SC2.COMPLETE),
               solved_complete_sha256=None if v_empty else CM.sha_file(P.solved / SC2.COMPLETE),
               reference={"cwt": O.summary(ref, H, K.CAP) if H else None,
                          "mean_tokens_finished": mean_finished_tokens(ref, H)})
    try:
        out["grading"] = {"eval": dom.grading_summary(P.eval),
                          "solved": None if v_empty else dom.grading_summary(P.solved)}
    except (SystemExit, Exception) as e:  # noqa: BLE001 - descriptive only, never blocks the gate record
        out["grading"] = {"error": f"descriptive grading summary skipped: {str(e)[:300]}"}
    _write(P, out)
    return out


# ---------------------------------------------------------------- report
VERDICT_EN = {"pass": "pass: a gain at the fixed 32k budget, above its matched random, solved items kept",
              "reject": "reject: no measurable gain (upper bound of dC_H < +5 points)",
              "unresolved": "unresolved: not precise enough",
              "no_usable_candidate": "no usable candidate (not evaluated)",
              "reject_partial": "partial reject: the evaluated candidate shows no measurable gain; the other was not "
                                "built (not evaluated, not a negative result)",
              "construction_failed": "construction failed (not evaluated, not a negative result)",
              "not_built": "not built (not evaluated, not a negative result)"}


def _b(x: dict | None) -> str:
    if not x:
        return "-"
    return f"{x['point']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"


def _yn(x) -> str:
    return "yes" if x else "no"


def report_md(g: dict) -> str:
    L = []
    if g.get("mock"):
        L += ["> **MOCK RUN**: synthetic trajectories (fw01.gen mock), not a result.", ""]
    hd = g.get("headroom") or {}
    L += [f"# b32 gate ({g.get('domain')}, fixed {g.get('cap', K.CAP):,}-token budget, generation 1)", "",
          f"**Run verdict: {g['verdict']}** - {VERDICT_EN.get(g['verdict'], g['verdict'])}"
          + (f"; passed: {', '.join(g.get('passed') or [])}" if g.get("passed") else ""), "",
          f"Headroom set H: {hd.get('n_H')} of {hd.get('n_E')} E items (>= 1 non-C among the 4 selection samples, "
          f"record {str(hd.get('record_sha256'))[:12]}); solved set V: {hd.get('n_V')} items.", "",
          f"Rule per candidate: pass = lower(dC_H) > 0 AND lower(dC_H - dC_H(random)) > 0 (one-sided "
          f"{100 * float(g.get('level', K.LEVEL)):g}%, Bonferroni over 2) AND lower(dC_V) > "
          f"{g.get('guard_margin_points', K.GUARD_MARGIN_POINTS):g} points (one-sided "
          f"{100 * float(g.get('guard_level', K.GUARD_LEVEL)):g}%); reject = upper(dC_H) < "
          f"{g.get('reject_upper_points', K.REJECT_UPPER_POINTS):g} points; else unresolved. Truncation at the cap "
          "is a failure. Points = percentage points of the per-item C rate.", ""]
    if g.get("counts"):
        c = g["counts"]
        L += [f"Samples per H item: candidate {c.get('cand_samples')}, random {c.get('random_samples')}, pooled zero "
              f"reference {c.get('ref_samples')}; per V item: {c.get('guard_samples')} for every adapter "
              f"(source: {c.get('source')}); bootstrap resamples {g.get('n_boot')}.", ""]
    cands = g.get("candidates") or {}
    if cands:
        L += ["## Per candidate", "",
              "| candidate | verdict | dC_H | vs random | dC_V (guard) | dW_H | dT_H | T->C | W->C |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c, v in cands.items():
            if not v.get("evaluated"):
                L.append(f"| {c} | {v['verdict']} | - | - | - | - | - | - | - |")
                continue
            rd, fl = v["readout_H"], v["flows"]
            gd = "vacuous (V empty)" if v.get("guard_vacuous") else _b((v.get("guard_V") or {}).get("dC"))
            L.append(f"| {c} | {v['verdict']} | {_b(rd['dC'])} | {_b(rd.get('vs_random_dC'))} | {gd} | "
                     f"{_b(rd['dW'])} | {_b(rd['dT'])} | {_b(fl['T_to_C'])} | {_b(fl['W_to_C'])} |")
        L += ["", "Intervals: [lower, upper] one-sided bounds (H at the Bonferroni level, V at the guard level). "
              "dW, dT and the T->C / W->C split are descriptive only.", ""]
        L += ["## Criteria", "", "| candidate | dC_H lo > 0 | vs random lo > 0 | guard lo > -3 | dC_H hi < 5 |",
              "|---|---|---|---|---|"]
        for c, v in cands.items():
            if v.get("evaluated"):
                cr = v["criteria"]
                L.append(f"| {c} | {_yn(cr['dC_lo_gt_0'])} | {_yn(cr['vs_random_lo_gt_0'])} | "
                         f"{_yn(cr['guard_lo_gt_minus3'])} | {_yn(cr['dC_hi_lt_5'])} |")
        L.append("")
        L += ["## Rates and lengths (descriptive)", "",
              "| candidate | C_H cand / ref | W_H cand / ref | T_H cand / ref | mean finished tokens cand / ref / "
              "random "
              "| random's own guard dC_V |", "|---|---|---|---|---|---|"]
        for c, v in cands.items():
            if not v.get("evaluated"):
                continue
            rd, mt = v["readout_H"], v["mean_tokens_finished"]
            rg = "-" if v.get("guard_vacuous") else _b((v.get("random_guard_V") or {}).get("dC"))
            L.append(f"| {c} | {rd['C_cand']:.1f} / {rd['C_ref']:.1f} | {rd['W_cand']:.1f} / {rd['W_ref']:.1f} | "
                     f"{rd['T_cand']['point']:.1f} / {rd['T_ref']['point']:.1f} | {mt['cand']} / {mt['ref']} / "
                     f"{mt['random']} | {rg} |")
        L.append("")
        for c, v in cands.items():
            for n in v.get("notes") or []:
                L.append(f"- {c}: {n}")
            if not v.get("evaluated"):
                L.append(f"- {c}: {VERDICT_EN.get(v['verdict'], v['verdict'])}"
                         + (f" ({str(v.get('not_built_reason'))[:200]})" if v.get("not_built_reason") else ""))
        L.append("")
    L += ["## Next", "", str(g.get("next", "")), ""]
    return "\n".join(L)


# ---------------------------------------------------------------- follow-up report (descriptive)
def followup_label(dC64: dict, passed32: bool, dT32_point: float | None) -> str:
    if dC64["lo"] > 0:
        return "better"
    if passed32 and dT32_point is not None and dT32_point < 0:
        return "faster"
    return "neither"


def _cwt(rec, ids, cap):
    from rse.i2 import outcomes as O
    return None if rec is None else O.summary(rec, ids, cap)


def followup_report(run_dir: Path, dom, mock: bool) -> dict:
    from rse.b32 import common as CM
    from rse.b32 import evaluate as EV
    from rse.b32 import health as HL
    from rse.b32 import lock as LK
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    run_dir = Path(run_dir)
    LK.lock(run_dir, dom, mock)
    P = _paths(run_dir)
    hf = HL.headroom(run_dir, dom)
    g = EV.check_gate_current(run_dir)
    plan = json.loads((P.followup / "plan.json").read_text())
    if plan.get("hard_record_sha256") != hf["record_sha256"]:
        raise SystemExit("rse.b32 followup-report: followup/plan.json was made for another frozen headroom set")
    comp = SC2.verify_complete(P.followup)
    H = list(hf["H"]["ids"])
    sel = HL.view(run_dir, dom, dom.health_stage("E")).records(H)
    zF = dom.records(P.followup, K.FOLLOWUP_ZERO)
    idx = O.item_index(len(H), K.N_BOOT, seed=IDX_SEED_F)
    out = {"mock": bool(mock), "domain": dom.name, "cap": K.FOLLOWUP_CAP, "n_H": len(H), "plan": plan,
           "label_rule": "better = lower(dC64) > 0 (one-sided 95%); faster = passed at 32k, lower(dC64) <= 0 and "
                         "dT32 point < 0; else neither. Descriptive only, no gate role.",
           "zero": {"cwt_64k": _cwt(zF, H, K.FOLLOWUP_CAP), "cwt_32k_prefix": _cwt(zF, H, K.CAP),
                    "mean_tokens_finished": mean_finished_tokens(zF, H)}, "candidates": {},
           "written": time.strftime("%F %T")}
    for c in plan["candidates"]:
        cand = dom.records(P.followup, c) if comp["usable"].get(c) else None
        rd = O.compare(cand, zF, H, K.FOLLOWUP_CAP, selection=sel, idx=idx, level=K.GUARD_LEVEL)
        g32 = (g.get("candidates") or {}).get(c) or {}
        dT32 = ((g32.get("readout_H") or {}).get("dT") or {}).get("point")
        out["candidates"][c] = {
            "usable": cand is not None, "dC64": rd["dC"], "dW64": rd["dW"], "dT64": rd["dT"],
            "cwt_64k": _cwt(cand, H, K.FOLLOWUP_CAP), "cwt_32k_prefix": _cwt(cand, H, K.CAP),
            "mean_tokens_finished": mean_finished_tokens(cand, H), "passed_32k": g32.get("verdict") == "pass",
            "dT32_point": dT32, "label": followup_label(rd["dC"], g32.get("verdict") == "pass", dT32)}
    CM.dump(P.analysis / "followup.json", out)
    (P.analysis / "followup.md").write_text(followup_md(out))
    return out


def followup_md(f: dict) -> str:
    L = []
    if f.get("mock"):
        L += ["> **MOCK RUN**: synthetic trajectories (fw01.gen mock), not a result.", ""]
    L += [f"# b32 follow-up at {f['cap']:,} tokens ({f['domain']}; descriptive, no gate role)", "",
          f"H items: {f['n_H']}. {f['label_rule']}", "",
          "| model | C / W / T at 64k | C / W / T at the 32k prefix | dC64 [lo, hi] | mean finished tokens | label |",
          "|---|---|---|---|---|---|"]

    def cwt(x):
        return "-" if not x else f"{x['C']:.1f} / {x['W']:.1f} / {x['T']:.1f}"
    z = f["zero"]
    L.append(f"| zF (zero) | {cwt(z['cwt_64k'])} | {cwt(z['cwt_32k_prefix'])} | - | {z['mean_tokens_finished']} | - |")
    for c, v in f["candidates"].items():
        L.append(f"| {c} | {cwt(v['cwt_64k'])} | {cwt(v['cwt_32k_prefix'])} | {_b(v['dC64'])} | "
                 f"{v['mean_tokens_finished']} | {v['label']} |")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- CLI
def _cmd(a) -> int:
    from rse.b32 import common as CM
    dom = CM.domain_of(a)
    rd = Path(a.run_dir)
    cmd = a.b32_gate_cmd
    if cmd == "gate":
        r = gate(rd, dom, a.mock, a.n_boot)
        print(json.dumps({"verdict": r["verdict"], "passed": r.get("passed"),
                          "per_candidate": {c: v["verdict"] for c, v in (r.get("candidates") or {}).items()}}))
    elif cmd == "report":
        P = _paths(rd)
        p = P.analysis / "gate.json"
        if not p.exists():
            raise SystemExit(f"rse.b32 report: {p} missing (run gate first)")
        (P.analysis / "report.md").write_text(report_md(json.loads(p.read_text())))
        print(str(P.analysis / "report.md"))
    elif cmd == "followup-report":
        r = followup_report(rd, dom, a.mock)
        print(json.dumps({c: v["label"] for c, v in r["candidates"].items()}))
    elif cmd == "gate-state":
        from rse.b32 import evaluate as EV
        from rse.b32 import lock as LK
        LK.lock(rd, dom, a.mock)
        EV.check_gate_current(rd)
        print(",".join(EV.passed_candidates(rd)))
    return 0


COMMANDS = ("gate", "report", "followup-report", "gate-state")


def register(sub) -> None:
    from rse.b32 import common as CM
    for name in COMMANDS:
        p = sub.add_parser(name)
        CM.add_common(p, gpu=True)
        if name == "gate":
            p.add_argument("--n-boot", type=int, default=K.N_BOOT)
        p.set_defaults(func=_cmd, b32_gate_cmd=name)
