"""b32 health / selection stage, health gate and the frozen headroom set (one domain per run dir).

    prepare / guard   run lock and guard v3 calibration (rse.b32.lock)
    health            zero adapter 'zero' on S u E, 4 samples per item (seed blocks 0-1, n = 2 per block), fresh at
                      the cap 32,768, token ids kept (construction reads the S ids). Stages (Domain.health_stages):
                      math <run>/health (S u E); code <run>/health (E = L_E, LCB tests index) then <run>/health_s
                      (S = T_S, TACO tests index): one tests index per stage. Every later step needs ALL of them
                      complete; the gate's health stage spec is the hash over all of them
    health-report     analysis/health.json + health.md + health/gate.json: C / W / T overall, by role (code: also
                      role x difficulty, role x test type, T_S by platform / TACO difficulty / test type, and the
                      stdin vs functional mix of T_S next to L_E's with the stated limitation), the 16k prefix
                      (descriptive), length quantiles, items with >= 1 C, S mixed items, n_H / n_V, grading summary,
                      efficiency
    health-gate       exit 5 unless |H| >= 80 and no unresolved grading-fault unit (or a valid recorded override:
                      health-gate-override --accept H,faults --reason TEXT, valid only for this health stage spec and
                      these S / E hashes, naming every failed rule; stored in health/gate_override.json and the run
                      lock under b32_health_gate_override_<spec[:12]>)
    headroom-freeze   H = the E items with >= 1 non-C sample (W or T at 32k) among their 4 selection samples, V = E \\ H;
                      sealed in headroom/frozen.json (ids + hashes, the selection seeds, the selection stage
                      fingerprint, the records hash, and the fingerprints of EVERY health stage -- code: health_s, the
                      T_S construction material, too) and the run lock (b32_headroom), before any build or evaluation
                      server; headroom() refuses a health stage changed after the freeze.
                      Refused once eval/ or solved/ has a stage record.

Outcome at the cap (rse.i2.outcomes.outcome): C = finish 'stop', n_tok <= cap, graded correct; W = finished, graded
wrong; T = anything else. The E health samples ARE the selection samples of H and V; every comparison stage starts at
seed block 2.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from rse.b32 import common as CM
from rse.b32 import config as K

GATE_RULES = ("H", "faults")
REPORT_PREFIX = 16384


# ---------------------------------------------------------------- the stage view (rse.lcb.stage.Health)
def deps(dom):
    """rse.lcb.stage.Deps of a domain: cfg CAP_80K = the cap of the health / selection stage (32,768)."""
    from rse.lcb import stage as ST
    cfg = {"ROLES": ("S", "E"), "TEST_ROLE": None, "CAP_80K": K.CAP, "SEED": K.SEED, "BLOCK_N": K.BLOCK_N,
           "SELECTION_BLOCKS": list(K.SELECTION_BLOCKS), "COMPARISON_FIRST_BLOCK": K.COMPARISON_FIRST_BLOCK,
           "DATASET": dom.dataset}
    return ST.Deps(cfg, dom.ids, lambda r, items_dir=None: dom.items(r), None, dom.records, None, f"b32:{dom.name}")


def view(run_dir, dom, stage: str = "health", require_selection: bool = True):
    from rse.lcb import stage as ST
    return ST.Health(Path(run_dir) / stage, deps(dom), require_selection=require_selection)


# ---------------------------------------------------------------- scoring
def run_stage(run_dir, dom, stage: str, *, label: str, role: str, ids: list, adapters: list, blocks: dict,
              selection: dict | None, keep_tokens: bool, gpus: list, mock: bool, cap: int = K.CAP) -> dict:
    """One scoring stage <run>/<stage>: the run lock, the card prepare sized the concurrency for (real runs), the
    locked concurrency of this cap, then Domain.score."""
    from rse.b32 import lock as LK
    lk = LK.lock(run_dir, dom, mock)
    if not mock:
        from rse.lcb import config as L
        bad = L.card_mismatch(lk.get("b32_serving_plan"), L.gpu_total_gib(list(gpus)))
        if bad:
            raise SystemExit(f"rse.b32: {bad}")
    conc = (lk["core"].get("concurrency") or {}).get(str(int(cap)))
    if conc is None:
        raise SystemExit(f"rse.b32: the run lock has no concurrency for cap {cap} (locked caps "
                         f"{sorted((lk['core'].get('concurrency') or {}))})")
    return dom.score(Path(run_dir) / stage, run_dir=Path(run_dir), label=label, role=role, ids=list(ids),
                     adapters=list(adapters), blocks=dict(blocks), selection=selection, keep_tokens=keep_tokens,
                     gpus=list(gpus), mock=mock, cap=int(cap), concurrency=int(conc))


def health_ids(dom) -> list:
    return sorted(dom.ids("S")["ids"] + dom.ids("E")["ids"])


def role_ids(dom, role: str) -> list:
    """Sorted ids of 'S', 'E' or 'S+E'."""
    out = []
    for p in role.split("+"):
        out += dom.ids(p)["ids"]
    return sorted(out)


def stage_dirs(run_dir, dom) -> list:
    """[(stage dir, role)] of the domain's health stages."""
    return [(Path(run_dir) / st, r) for st, r in dom.health_stages()]


def health(run_dir, dom, gpus, mock) -> dict:
    """Every health stage in order (a complete one is verified and skipped by the scorer); stops at the first stage
    that ends with errors. Returns {"errors", "stages": {name: scorer meta}}."""
    out = {"errors": 0, "stages": {}}
    for st, r in dom.health_stages():
        m = run_stage(run_dir, dom, st, label="health", role=r, ids=role_ids(dom, r),
                      adapters=[{"name": K.HEALTH_ADAPTER, "kind": "zero",
                                 "samples": len(K.SELECTION_BLOCKS) * K.BLOCK_N}],
                      blocks={K.HEALTH_ADAPTER: list(K.SELECTION_BLOCKS)}, selection=None, keep_tokens=True,
                      gpus=list(gpus), mock=mock, cap=K.CAP)
        out["stages"][st] = m
        if (m or {}).get("errors"):
            out["errors"] = int(m["errors"])
            out["failed_stage"] = st
            break
    return out


def verify_health_complete(run_dir, dom) -> dict:
    """{stage name: verified completion record} of every health stage; SystemExit when any is missing / incomplete."""
    from rse.i2 import score as SC2
    return {p.name: SC2.verify_complete(p) for p, _ in stage_dirs(run_dir, dom)}


# ---------------------------------------------------------------- report helpers
def _pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def cwt(samples: list, cap: int = K.CAP) -> dict:
    from rse.i2.outcomes import outcome
    c = {"C": 0, "W": 0, "T": 0}
    for s in samples:
        c[outcome(s, cap)] += 1
    n = len(samples)
    return {"n": n, **c, **{f"{k}_pct": _pct(v, n) for k, v in c.items()}}


def percentiles(xs: list) -> dict:
    if not xs:
        return {}
    s = sorted(xs)

    def q(p):
        return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
    return {"n": len(s), "p10": q(.1), "p25": q(.25), "p50": q(.5), "p75": q(.75), "p90": q(.9), "p95": q(.95),
            "p99": q(.99), "max": s[-1], "mean": round(sum(s) / len(s), 1)}


def item_outcomes(rec, ids: list, cap: int = K.CAP) -> dict:
    from rse.i2.outcomes import outcome
    return {i: [outcome(s, cap) for _, s in sorted(rec.samples[i], key=lambda x: int(x[1]["j"]))] for i in ids}


def headroom_split(rec, e_ids: list, cap: int = K.CAP) -> tuple[list, list]:
    """(H, V): H = E items (sorted) with >= 1 non-C selection sample at cap, V = the rest."""
    po = item_outcomes(rec, sorted(e_ids), cap)
    h = [i for i in sorted(e_ids) if any(o != "C" for o in po[i])]
    hs = set(h)
    return h, [i for i in sorted(e_ids) if i not in hs]


def min_h(mock: bool) -> int:
    v = os.environ.get(K.MOCK_MIN_H_ENV)
    if v:
        if not mock:
            raise SystemExit(f"rse.b32: {K.MOCK_MIN_H_ENV} is a laptop-only switch (mock runs)")
        return int(v)
    return K.MIN_H


def gate_eval(n_h: int, faults_unresolved: int, mh: int) -> tuple[list, list]:
    failed, reasons = [], []
    if n_h < mh:
        failed.append("H")
        reasons.append(f"|H| = {n_h} < {mh}: too few E items with a non-C selection sample at 32k")
    if faults_unresolved:
        failed.append("faults")
        reasons.append(f"{faults_unresolved} unresolved grading-fault unit(s) in the health stage")
    return failed, reasons


def _efficiency(dom, stage: Path, samples: dict) -> dict:
    from rse import score as SC
    if dom.name == "code":
        from rse.lcb import health as LH
        return LH.efficiency(stage, samples)
    led = SC.ledger_state(stage)
    n = sum(len(v) for v in samples.values())
    return {"gpu_hours": led["gpu_hours"], "trajectories": n, "passes": led["passes"],
            "trajectories_per_gpu_hour": round(n / led["gpu_hours"], 1) if led["gpu_hours"] else None,
            "note": "mock: synthetic timings" if any(e.get("mock") for e in SC.ledger_entries(stage)
                                                     if e.get("type") == "close") else None}


def check_covers(hv, ids: list, dom=None, role: str | None = None) -> None:
    """The health stage scored exactly these ids (its stage.json item-list hash); with dom and role, also of that
    role and item source (Domain.check_stage_spec: code T_S = taco_verified, L_E = lcb_v6)."""
    if hv.spec.get("ids_sha256") != CM.sha(sorted(ids)) or int(hv.spec.get("n_items") or -1) != len(ids):
        raise SystemExit(f"rse.b32: {hv.dir} did not score exactly S u E of this domain ({len(ids)} items)")
    if dom is not None and role is not None:
        dom.check_stage_spec(hv.spec, role, hv.dir)


def stage_fingerprints(run_dir, dom) -> dict:
    """{health stage name: {stage_sha256, complete_sha256}} of every health stage (code: health and health_s)."""
    return {p.name: view(run_dir, dom, p.name).fingerprint() for p, _ in stage_dirs(run_dir, dom)}


def _stage_spec_sha(run_dir, dom) -> str:
    """The health stage spec of the gate: the stage's spec_sha256 (one stage), else the hash over every health
    stage's {name: spec_sha256} (code: health + health_s), so a rerun of ANY of them makes the gate stale."""
    specs = {}
    for p, _ in stage_dirs(run_dir, dom):
        st = p / "stage.json"
        if not st.exists():
            raise SystemExit(f"rse.b32: {st} missing (the health stage {p.name} has not run)")
        specs[p.name] = json.loads(st.read_text())["spec_sha256"]
    if len(specs) == 1:
        return next(iter(specs.values()))
    return CM.sha(specs)


def grading_all(run_dir, dom) -> dict:
    """Domain.grading_summary summed over the health stages (fault units, unresolved), per stage in by_stage."""
    by = {p.name: dom.grading_summary(p) for p, _ in stage_dirs(run_dir, dom)}
    if len(by) == 1:
        return next(iter(by.values()))
    pe = [g.get("parser_exceptions") for g in by.values()]
    return {"fault_units": sum(int(g.get("fault_units") or 0) for g in by.values()),
            "unresolved": sum(int(g.get("unresolved") or 0) for g in by.values()),
            "parser_exceptions": None if all(x is None for x in pe) else sum(int(x or 0) for x in pe),
            "timeout_reruns": {k: g.get("timeout_reruns") for k, g in by.items()}, "by_stage": by}


TESTTYPES = ("stdin", "functional")
TESTTYPE_LIMITATION = (
    "Stated limitation: the construction role {s} (TACO-Verified: AtCoder / Codeforces, plus the few CodeWars / "
    "LeetCode problems that survive the selection) is almost entirely stdin problems ({s_fn}% functional), while the "
    "evaluation role {e} (LiveCodeBench v6) is {e_fn}% functional (LeetCode, call-based). The candidates are built on "
    "a different problem-format mix than the one they are evaluated on; a gain or loss on the functional part of {e} "
    "is a transfer result, not an in-distribution one.")


def testtype_limitation(mix: dict, s_role: str, e_role: str) -> str:
    return TESTTYPE_LIMITATION.format(s=s_role, e=e_role, s_fn=mix[s_role]["functional_pct"],
                                      e_fn=mix[e_role]["functional_pct"])


def testtype_mix(meta: dict, ids: list) -> dict:
    """{n, stdin, functional, other, stdin_pct, functional_pct} of the ids' test types (unknown -> other)."""
    c = {"stdin": 0, "functional": 0, "other": 0}
    for i in ids:
        t = (meta.get(i) or {}).get("testtype")
        c[t if t in TESTTYPES else "other"] += 1
    n = len(ids)
    return {"n": n, **c, "stdin_pct": _pct(c["stdin"], n), "functional_pct": _pct(c["functional"], n)}


def code_breakdown(dom, meta: dict, role_of: dict, s_ids: list, e_ids: list, group) -> dict:
    """The code domain's extra report sections: by role x difficulty (difficulty scales differ: TACO labels for
    T_S, LCB easy / medium / hard for L_E), by role x test type, T_S by platform / TACO difficulty / test type, and
    the stdin vs functional mix of T_S next to L_E's with the stated limitation."""
    def m(i, k):
        return (meta.get(i) or {}).get(k) or "unknown"
    s_set = set(s_ids)

    def s_group(k):
        g = group(lambda i: m(i, k) if i in s_set else "\x00not S")
        g.pop("\x00not S", None)
        return g
    rs, re_ = dom.role_names["S"], dom.role_names["E"]
    mix = {rs: testtype_mix(meta, s_ids), re_: testtype_mix(meta, e_ids)}
    return {"by_role_difficulty": group(lambda i: f"{role_of[i]}|{m(i, 'difficulty')}"),
            "by_role_testtype": group(lambda i: f"{role_of[i]}|{m(i, 'testtype')}"),
            "S_by_platform": s_group("platform"), "S_by_difficulty": s_group("difficulty"),
            "S_by_testtype": s_group("testtype"),
            "testtype_mix": mix, "limitations": [testtype_limitation(mix, rs, re_)]}


def _sets_now(dom) -> dict:
    return {r: dom.ids(r)["sha256"] for r in ("S", "E")}


# ---------------------------------------------------------------- report + gate
def report(run_dir, dom, mock) -> dict:
    """analysis/health.json + health.md + health/gate.json from the complete health stage."""
    from rse.b32 import lock as LK
    LK.lock(run_dir, dom, mock)
    P = CM.Paths(run_dir)
    verify_health_complete(run_dir, dom)
    s_ids, e_ids = dom.ids("S")["ids"], dom.ids("E")["ids"]
    role_of = {**{i: "S" for i in s_ids}, **{i: "E" for i in e_ids}}
    ids = sorted(role_of)
    from rse.i2 import outcomes as O
    rec = None
    for p, r in stage_dirs(run_dir, dom):
        hv = view(run_dir, dom, p.name)
        rid = role_ids(dom, r)
        check_covers(hv, rid, dom, r)
        part = hv.records(rid)
        if rec is None:
            rec = O.Records(part.stage, part.model, seed=part.seed, block_n=part.block_n)
        rec.samples.update(part.samples)
    samples = {i: [s for _, s in rec.samples[i]] for i in ids}
    allss = [s for i in ids for s in samples[i]]
    po = item_outcomes(rec, ids)
    meta = dom.meta(ids, mock=mock) if dom.name == "code" else {}

    def group(keyf):
        g = {}
        for i in ids:
            g.setdefault(keyf(i), []).extend(samples[i])
        return {k: cwt(v) for k, v in sorted(g.items())}
    h, v = headroom_split(rec, e_ids)
    roles = {}
    for r, rid in (("S", s_ids), ("E", e_ids)):
        roles[r] = {"role": dom.role_names[r], "n_items": len(rid),
                    "items_any_C": sum(1 for i in rid if "C" in po[i]),
                    "items_all_C": sum(1 for i in rid if all(o == "C" for o in po[i])),
                    "items_any_W": sum(1 for i in rid if "W" in po[i])}
    roles["S"]["mixed"] = sum(1 for i in s_ids if "C" in po[i] and any(o != "C" for o in po[i]))
    roles["E"].update(n_H=len(h), n_V=len(v))
    spec = _stage_spec_sha(run_dir, dom)
    gs = grading_all(run_dir, dom)
    out = {"mock": bool(mock), "domain": dom.name, "dataset": dom.dataset,
           "stage": str(P.health), "stages": {p.name: {"role": "+".join(dom.role_names[x] for x in r.split("+")), "dir": str(p)}
                      for p, r in stage_dirs(run_dir, dom)},
           "stage_spec_sha256": spec, "cap": K.CAP,
           "samples_per_item": len(K.SELECTION_BLOCKS) * K.BLOCK_N, "n_items": len(ids), "trajectories": len(allss),
           "overall": cwt(allss), "by_role": group(lambda i: role_of[i]),
           "prefix": {str(REPORT_PREFIX): cwt(allss, REPORT_PREFIX)},
           "tokens_all": percentiles([int(s.get("n_tok") or 0) for s in allss]),
           "tokens_finished": percentiles([int(s.get("n_tok") or 0) for s in allss if s.get("finish") == "stop"]),
           "roles": roles, "grading": gs,
           "selection_note": f"the E health samples ARE the selection samples of H and V (seed blocks "
                             f"{K.SELECTION_BLOCKS}, cap {K.CAP}); comparison stages start at block "
                             f"{K.COMPARISON_FIRST_BLOCK}",
           "written": time.strftime("%F %T")}
    if dom.name == "code":
        out.update(code_breakdown(dom, meta, role_of, s_ids, e_ids, group))
    eff = {}
    for p, r in stage_dirs(run_dir, dom):
        try:
            eff[p.name] = _efficiency(dom, p, {i: samples[i] for i in role_ids(dom, r)})
        except Exception as e:  # noqa: BLE001 - descriptive only, never blocks the gate
            eff[p.name] = {"error": str(e)[:300]}
    out["efficiency"] = next(iter(eff.values())) if len(eff) == 1 else eff
    out["gate_record"] = write_gate(run_dir, dom, mock, n_e=len(e_ids), n_h=len(h), n_v=len(v), grading=gs,
                                    spec=spec)
    CM.dump(P.analysis / "health.json", out)
    (P.analysis / "health.md").write_text(report_md(out))
    return {k: out[k] for k in ("overall", "by_role", "roles", "grading", "gate_record")}


def write_gate(run_dir, dom, mock, *, n_e: int, n_h: int, n_v: int, grading: dict, spec: str) -> dict:
    P = CM.Paths(run_dir)
    mh = min_h(mock)
    failed, reasons = gate_eval(n_h, int(grading.get("unresolved") or 0), mh)
    sets = _sets_now(dom)
    ov = json.loads(P.gate_override.read_text()) if P.gate_override.exists() else None
    ok_ov = _override_ok(ov, failed, spec, sets) if failed else False
    g = {"pass": not failed, "effective_pass": (not failed) or ok_ov, "n_E": n_e, "n_H": n_h, "n_V": n_v,
         "min_H": mh, "faults_unresolved": int(grading.get("unresolved") or 0),
         "fault_units": int(grading.get("fault_units") or 0), "failed": failed, "reasons": reasons,
         "health_stage_spec_sha256": spec, "sets_sha256": sets, "override": ov if ok_ov else None,
         "override_ignored": bool(ov is not None and failed and not ok_ov) or None, "domain": dom.name,
         "written": time.strftime("%F %T")}
    CM.dump(P.gate, g)
    return g


def _override_ok(ov: dict | None, failed: list, spec: str, sets: dict) -> bool:
    """rse.lcb.health._override_ok with the S / E hashes in place of the LCB split."""
    return bool(ov) and ov.get("health_stage_spec_sha256") == spec and ov.get("sets_sha256") == sets \
        and set(failed) <= set(ov.get("accept") or [])


def override_key(spec: str) -> str:
    return f"b32_health_gate_override_{spec[:12]}"


def _override_lock_value(ov: dict) -> dict:
    return {k: ov[k] for k in ("accept", "failed", "values", "health_stage_spec_sha256", "sets_sha256", "reason")}


def _fresh_gate(run_dir, dom, mock) -> dict:
    P = CM.Paths(run_dir)
    if not P.gate.exists():
        raise SystemExit(f"rse.b32: the health gate has not been evaluated ({P.gate} missing): run health-report "
                         "(scripts/rse/b32_01_health.sh)")
    g = json.loads(P.gate.read_text())
    if g.get("health_stage_spec_sha256") != _stage_spec_sha(run_dir, dom) or g.get("sets_sha256") != _sets_now(dom):
        raise SystemExit(f"rse.b32: {P.gate} is stale (another health stage or S / E list): rerun health-report")
    if not mock and int(g.get("min_H") or 0) != K.MIN_H:
        raise SystemExit(f"rse.b32: {P.gate} was written with minimum |H| {g.get('min_H')}, not {K.MIN_H}")
    return g


def gate_state(run_dir, dom, mock) -> dict:
    """The current health gate: fresh for this health stage spec and these S / E hashes, and passing or carrying a
    valid recorded override -> the record; SystemExit with the reasons otherwise."""
    from rse import runlock as RL
    g = _fresh_gate(run_dir, dom, mock)
    if g.get("pass"):
        return g
    ov = g.get("override")
    if g.get("effective_pass") and ov and _override_ok(ov, g["failed"], g["health_stage_spec_sha256"],
                                                       g["sets_sha256"]):
        if RL.load(Path(run_dir)).get(override_key(g["health_stage_spec_sha256"])) == _override_lock_value(ov):
            return g
    raise SystemExit("rse.b32: the health gate FAILED (" + "; ".join(g.get("reasons") or ["?"]) + f"). "
                     f"{CM.Paths(run_dir).gate}. Nothing after the health stage may run. The only way on is the "
                     "explicit, recorded override: ${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py health-gate-override --domain "
                     f"{dom.name} --run-dir {run_dir} --accept {','.join(g.get('failed') or [])} --reason "
                     "'<the user decision>'")


def require_gate(run_dir, dom, mock) -> dict:
    """gate_state -> the provenance record later steps write into their records."""
    g = gate_state(run_dir, dom, mock)
    return {"status": "pass" if g["pass"] else "failed, accepted by the recorded override",
            "pass": bool(g["pass"]), "effective_pass": True, "n_E": g["n_E"], "n_H": g["n_H"], "n_V": g["n_V"], "min_H": g["min_H"], "failed": g["failed"],
            "faults_unresolved": g["faults_unresolved"], "health_stage_spec_sha256": g["health_stage_spec_sha256"],
            "sets_sha256": g["sets_sha256"], "override": g.get("override") if not g["pass"] else None}


def override(run_dir, dom, mock, accept: list, reason: str) -> dict:
    """The explicit override of a failed health gate (a user decision), recorded in health/gate_override.json and
    once in the run lock; valid only for this health stage spec and these S / E hashes, naming every failed rule."""
    from rse import runlock as RL
    from rse.b32 import lock as LK
    LK.lock(run_dir, dom, mock)
    P = CM.Paths(run_dir)
    if not P.gate.exists():
        raise SystemExit(f"rse.b32: {P.gate} missing: run health-report first")
    g = json.loads(P.gate.read_text())
    if g.get("health_stage_spec_sha256") != _stage_spec_sha(run_dir, dom) or g.get("sets_sha256") != _sets_now(dom):
        raise SystemExit(f"rse.b32: {P.gate} is stale: rerun health-report before overriding")
    acc = sorted({a.strip() for a in accept if a and a.strip()})
    bad = [a for a in acc if a not in GATE_RULES]
    if bad:
        raise SystemExit(f"rse.b32: unknown gate rule(s) {bad} (rules {GATE_RULES})")
    if not g["failed"]:
        raise SystemExit("rse.b32: the health gate passes: nothing to override")
    if not set(g["failed"]) <= set(acc):
        raise SystemExit(f"rse.b32: --accept must name every failed rule {g['failed']} (given {acc})")
    if not reason or not reason.strip():
        raise SystemExit("rse.b32: an override needs a reason (the user decision)")
    ov = {"accept": acc, "failed": g["failed"], "reason": reason.strip(),
          "values": {"n_H": g["n_H"], "min_H": g["min_H"], "faults_unresolved": g["faults_unresolved"]},
          "health_stage_spec_sha256": g["health_stage_spec_sha256"], "sets_sha256": g["sets_sha256"],
          "utc": time.strftime("%FT%TZ", time.gmtime())}
    RL.add(Path(run_dir), override_key(g["health_stage_spec_sha256"]), _override_lock_value(ov))
    CM.dump(P.gate_override, ov)
    g.update(effective_pass=True, override=ov, override_ignored=None)
    CM.dump(P.gate, g)
    return g


# ---------------------------------------------------------------- headroom set
HEADROOM_RULE = (">= 1 non-C (W or T) sample among the 4 selection samples at 32,768 tokens (health stage, zero "
                 "adapter, seed blocks 0-1); C = finish 'stop', n_tok <= 32,768, graded correct; V = E minus H")


def headroom_freeze(run_dir, dom, mock) -> dict:
    """Freeze H and V (module doc). Requires the health gate (or its override); refused once eval/ or solved/ has a
    stage record; an existing frozen record is verified and returned unchanged."""
    from rse import runlock as RL
    from rse.b32 import lock as LK
    from rse.i2 import outcomes as O
    from rse.lcb import stage as ST
    LK.lock(run_dir, dom, mock)
    P = CM.Paths(run_dir)
    started = [s for s in (P.eval, P.solved) if (s / "stage.json").exists()]
    if started:
        raise SystemExit(f"rse.b32 headroom-freeze: {started[0]} has started: H and V can no longer be (re)frozen")
    gate_state(run_dir, dom, mock)
    if P.headroom.exists():
        return headroom(run_dir, dom)
    verify_health_complete(run_dir, dom)
    est = dom.health_stage("E")                       # the selection stage: the E (L_E / E_b) health samples
    hv = view(run_dir, dom, est)
    est_role = dict(dom.health_stages())[est]
    check_covers(hv, role_ids(dom, est_role), dom, est_role)
    for p, r in stage_dirs(run_dir, dom):             # every health stage of the right role and item source
        if p.name != est:
            check_covers(view(run_dir, dom, p.name), role_ids(dom, r), dom, r)
    e = dom.ids("E")
    rec = hv.records(e["ids"])
    h, v = headroom_split(rec, e["ids"])
    if not h:
        raise SystemExit("rse.b32 headroom-freeze: no E item has a non-C selection sample")
    fp = hv.fingerprint()
    out = CM.sealed({
        "H": {"ids": h, "sha256": CM.sha_ids(h), "n": len(h)},
        "V": {"ids": v, "sha256": CM.sha_ids(v), "n": len(v)},
        "n_E": len(e["ids"]), "E_sha256": e["sha256"], "rule": HEADROOM_RULE,
        "selection": dict(hv.selection(), stage_dir=str(hv.dir.relative_to(P.run)), model=hv.zero,
                          samples_per_item=len(hv.blocks) * hv.block_n, cap=K.CAP,
                          sample_seeds=sorted({O.sample_seed(hv.seed, hv.block_n * b + k, hv.block_n)
                                               for b in hv.blocks for k in range(hv.block_n)}), **fp),
        "records_sha256": ST.records_sha(rec, e["ids"]),
        # every health stage (code: health_s = the T_S construction material too) is fixed here, before any build
        "health_stages": stage_fingerprints(run_dir, dom), "created": time.strftime("%F %T")})
    CM.dump(P.headroom, out)
    RL.add(Path(run_dir), "b32_headroom", headroom_lock_value(out))
    return out


def headroom_lock_value(rec: dict) -> dict:
    return {"H_sha256": rec["H"]["sha256"], "V_sha256": rec["V"]["sha256"], "n_H": rec["H"]["n"],
            "n_V": rec["V"]["n"], "record_sha256": rec["record_sha256"]}


def headroom(run_dir, dom) -> dict:
    """The verified frozen record: sealed, equal to the run lock's b32_headroom, the selection (health) stage
    unchanged since the freeze, the E list unchanged."""
    from rse import runlock as RL
    P = CM.Paths(run_dir)
    rec = CM.load_sealed(P.headroom, "the frozen headroom set (headroom-freeze, scripts/rse/b32_01_health.sh)")
    if CM.sha_ids(rec["H"]["ids"]) != rec["H"]["sha256"] or CM.sha_ids(rec["V"]["ids"]) != rec["V"]["sha256"]:
        raise SystemExit(f"rse.b32: {P.headroom}: H / V ids do not match their hashes")
    if RL.load(P.run).get("b32_headroom") != headroom_lock_value(rec):
        raise SystemExit(f"rse.b32: {P.headroom} is not the headroom set recorded in the run lock (b32_headroom)")
    sd = Path(rec["selection"]["stage_dir"])
    if sd.is_absolute() or ".." in sd.parts:
        raise SystemExit(f"rse.b32: {P.headroom} selection stage_dir {sd} must be relative to the run dir")
    if str(sd) != dom.health_stage("E"):
        raise SystemExit(f"rse.b32: {P.headroom} selection stage {sd} is not the E health stage "
                         f"{dom.health_stage('E')}")
    hv = view(P.run, dom, str(sd))
    fp = hv.fingerprint()
    if {k: rec["selection"][k] for k in fp} != fp:
        raise SystemExit("rse.b32: the selection (health) stage changed after H / V were frozen")
    want_st = rec.get("health_stages")
    if want_st is None or sorted(want_st) != sorted(p.name for p, _ in stage_dirs(P.run, dom)):
        raise SystemExit(f"rse.b32: {P.headroom} does not fix every health stage of this domain (health_stages)")
    for name, f in want_st.items():
        if view(P.run, dom, name).fingerprint() != f:
            raise SystemExit(f"rse.b32: the health stage {name} changed after H / V were frozen (it is fixed with "
                             "them; the construction material and the selection samples cannot be redrawn)")
    e = dom.ids("E")
    if e["sha256"] != rec["E_sha256"] or sorted(rec["H"]["ids"] + rec["V"]["ids"]) != sorted(e["ids"]):
        raise SystemExit("rse.b32: the E list changed after H / V were frozen")
    return rec


# ---------------------------------------------------------------- estimates
def _health_complete(run_dir, dom) -> bool:
    from rse.i2 import score as SC2
    return all((p / SC2.COMPLETE).exists() for p, _ in stage_dirs(run_dir, dom))


def estimate(run_dir, dom, ids: list, samples_per_item: int, *, cap: int = K.CAP, what: str) -> dict:
    """Expected GPU-hours of a scoring step: per item the mean n_tok of its health samples (at cap 65,536 a sample
    truncated at 32k counts 65,536: an upper bound), else the domain prior; rate = completion tokens per GPU-hour of
    the health stage's closed passes, else PRIOR_TOKENS_PER_REPLICA_S x 3600."""
    from rse import score as SC
    per_item, src_tok = {}, f"prior {K.PRIOR_MEAN_TOKENS[dom.name]} tokens per sample"
    rate, src_rate = None, f"prior {K.PRIOR_TOKENS_PER_REPLICA_S:g} tokens / s per replica"
    if _health_complete(run_dir, dom):
        from rse.i2.outcomes import outcome
        allsam = {}
        for p, _ in stage_dirs(run_dir, dom):
            allsam.update(dom.records(p, K.HEALTH_ADAPTER).samples)
        htok = 0.0
        for i, ss in allsam.items():
            ns = []
            for _, s in ss:
                n = float(s.get("n_tok") or 0)
                htok += n
                if int(cap) > K.CAP and outcome(s, K.CAP) == "T":
                    n = float(cap)
                ns.append(n)
            if ns:
                per_item[i] = sum(ns) / len(ns)
        src_tok = "health mean n_tok" + (f" (T at 32k counted at {cap})" if int(cap) > K.CAP else "")
        gh = sum(float(e.get("gpu_hours") or 0) for p, _ in stage_dirs(run_dir, dom) for e in SC.ledger_entries(p)
                 if e.get("type") == "close")
        if gh > 0 and htok > 0:
            rate = htok / gh
            src_rate = f"health stage: {htok:.0f} completion tokens in {gh:.3f} GPU-h"
    if rate is None:
        rate = K.PRIOR_TOKENS_PER_REPLICA_S * 3600.0
    prior = float(K.PRIOR_MEAN_TOKENS[dom.name])
    toks = sum(per_item.get(i, prior) for i in ids) * int(samples_per_item)
    n_prior = sum(1 for i in ids if i not in per_item)
    return {"what": what, "items": len(ids), "samples_per_item": int(samples_per_item),
            "trajectories": len(ids) * int(samples_per_item), "expected_tokens": round(toks),
            "gpu_hours": round(toks / rate, 2) if rate else None,
            "source": f"tokens: {src_tok}" + (f" ({n_prior} items on the prior)" if n_prior and per_item else "")
                      + f"; rate: {src_rate}", "cap": int(cap)}


def print_estimate(r: dict) -> None:
    print(f"[b32] estimated cost of {r['what']}: {r['gpu_hours'] if r['gpu_hours'] is not None else '?'} GPU-h "
          f"({json.dumps({k: v for k, v in r.items() if k not in ('what', 'gpu_hours')})})")


# ---------------------------------------------------------------- report md
def report_md(h: dict) -> str:
    def row(name, d):
        return f"| {name} | {d['n']} | {d['C_pct']} | {d['W_pct']} | {d['T_pct']} |"
    g = h.get("gate_record") or {}
    L_ = [f"# b32 health check ({h['domain']}, cap {h['cap']})" + (" -- MOCK RUN (synthetic numbers)" if h["mock"]
                                                                   else ""), "",
          f"zero adapter, {h['n_items']} items (S u E) x {h['samples_per_item']} samples; {h['trajectories']} "
          f"trajectories. {h['selection_note']}.", "",
          "| group | samples | C % | W % | T % |", "|---|---|---|---|---|", row("all", h["overall"])]
    for sec in ("by_role", "by_role_difficulty", "by_role_testtype"):
        for k, d in (h.get(sec) or {}).items():
            L_.append(row(f"{sec[3:]}: {k}", d))
    rs = (h.get("roles") or {}).get("S", {}).get("role", "S")
    for sec, lab in (("S_by_platform", "platform"), ("S_by_difficulty", "TACO difficulty"),
                     ("S_by_testtype", "test type")):
        for k, d in (h.get(sec) or {}).items():
            L_.append(row(f"{rs} {lab}: {k}", d))
    for c, d in h["prefix"].items():
        L_.append(row(f"prefix {c} (descriptive)", d))
    r = h["roles"]
    if h.get("testtype_mix"):
        L_ += ["", "Test-type mix (items): " + "; ".join(
            f"{r} {d['n']} items: stdin {d['stdin']} ({d['stdin_pct']}%), functional {d['functional']} "
            f"({d['functional_pct']}%)" + (f", unknown {d['other']}" if d["other"] else "")
            for r, d in h["testtype_mix"].items())]
    for lim in h.get("limitations") or []:
        L_ += ["", lim]
    L_ += ["", f"Tokens (all samples): {h['tokens_all']}", f"Tokens (finished): {h['tokens_finished']}", "",
           f"S ({r['S']['role']}): {r['S']['n_items']} items, {r['S']['items_any_C']} with >= 1 C, {r['S']['mixed']} "
           "mixed (>= 1 C and >= 1 non-C).",
           f"E ({r['E']['role']}): {r['E']['n_items']} items, {r['E']['items_any_C']} with >= 1 C; headroom set H "
           f"(>= 1 non-C of 4) {r['E']['n_H']}, solved set V {r['E']['n_V']}.", "",
           f"Grading: {json.dumps(h['grading'])}", "", f"Efficiency: {json.dumps(h.get('efficiency'))[:1500]}", "",
           f"HEALTH GATE: {'PASS' if g.get('pass') else ('OVERRIDDEN' if g.get('effective_pass') else 'FAIL')} "
           f"(|H| {g.get('n_H')} >= {g.get('min_H')}, unresolved grading faults {g.get('faults_unresolved')} = 0)"
           + (f" -- {'; '.join(g.get('reasons') or [])}" if g.get("reasons") else "") + " (health/gate.json)"]
    return "\n".join(L_) + "\n"


# ---------------------------------------------------------------- CLI
def _cmd_plan(a) -> int:
    dom = CM.domain_of(a)
    conc, src, plans = K.concurrency_for(dom.name)
    for cap, p in plans.items():
        print(f"[b32] {dom.name} cap {cap}: prompt {p['prompt_tokens']}, live context mean {p['live_mean']} SD "
              f"{p['live_sd']}; safe {p['safe']} -> locked {p['value']} requests / replica (R = {p['running_seqs']} "
              f"sequences, p99 demand {p['demand_p99']} = {100 * p['demand_share']:.1f}% of the measured pool "
              f"{p['pool_tokens']} tokens)" + (f"; in use: {conc[cap]} ({src})" if conc[cap] != p["value"] else ""))
    v = K.validation_80k()
    print(f"[b32] validation: the bound at 80k / 24 requests = {100 * v['bound_share']:.1f}% of the pool; measured KV "
          f"p95 {100 * v['measured_kv_p95']:.1f}% (max {100 * v['measured_kv_max']:.2f}%): conservative")
    return 0


def _cmd_check_items(a) -> int:
    dom = CM.domain_of(a)
    r = dom.check_items(a.mock)
    print(json.dumps({"domain": dom.name, "items": r if r is not None else "mock: no item files (none read)",
                      "S": {k: dom.ids("S")[k] for k in ("role", "n", "n_source")},
                      "E": {k: dom.ids("E")[k] for k in ("role", "n", "n_source")}}))
    return 0


def _cmd_prepare(a) -> int:
    from rse.b32 import lock as LK
    print(json.dumps(LK.prepare(Path(a.run_dir), CM.domain_of(a), a.mock, a.model_path), indent=1, default=str))
    return 0


def _cmd_guard(a) -> int:
    from rse.b32 import lock as LK
    r = LK.guard(Path(a.run_dir), CM.domain_of(a), CM.gpus(a.gpus), a.mock)
    print(json.dumps({k: r.get(k) for k in ("calibration", "stability_pass", "skipped", "stopped")}))
    return 0 if r.get("stability_pass") else 1


def _cmd_health(a) -> int:
    r = health(Path(a.run_dir), CM.domain_of(a), CM.gpus(a.gpus), a.mock)
    return 2 if r.get("errors") else 0


def _cmd_health_report(a) -> int:
    print(json.dumps(report(Path(a.run_dir), CM.domain_of(a), a.mock), indent=1, default=str))
    return 0


def _cmd_health_gate(a) -> int:
    from rse.b32 import lock as LK
    dom = CM.domain_of(a)
    LK.lock(Path(a.run_dir), dom, a.mock)
    try:
        g = gate_state(Path(a.run_dir), dom, a.mock)
    except SystemExit as e:
        print(f"[b32] HEALTH GATE NOT PASSED: {e}", file=sys.stderr)
        return 5
    how = "" if g["pass"] else f" (OVERRIDDEN: {(g.get('override') or {}).get('reason')})"
    print(f"[b32] health gate {'passes' if g['pass'] else 'failed'}{how}: |H| {g['n_H']} (min {g['min_H']}), |V| "
          f"{g['n_V']}, unresolved grading faults {g['faults_unresolved']}")
    return 0


def _cmd_health_gate_override(a) -> int:
    with CM.run_dir_lock(Path(a.run_dir)):
        g = override(Path(a.run_dir), CM.domain_of(a), a.mock, a.accept.split(","), a.reason)
    print(json.dumps({"effective_pass": g["effective_pass"], "failed": g["failed"], "override": g["override"]}))
    return 0


def _cmd_headroom_freeze(a) -> int:
    r = headroom_freeze(Path(a.run_dir), CM.domain_of(a), a.mock)
    print(json.dumps({"n_E": r["n_E"], "n_H": r["H"]["n"], "n_V": r["V"]["n"], "H_sha256": r["H"]["sha256"][:16],
                      "record_sha256": r["record_sha256"][:16]}))
    return 0


def _cmd_health_state(a) -> int:
    from rse.b32 import lock as LK
    dom = CM.domain_of(a)
    try:
        LK.lock(Path(a.run_dir), dom, a.mock)
        verify_health_complete(Path(a.run_dir), dom)
    except SystemExit as e:
        print(f"incomplete: {e}", file=sys.stderr)
        print("incomplete")
        return 1
    msg = "complete"
    if CM.Paths(a.run_dir).headroom.exists():
        hf = headroom(Path(a.run_dir), dom)
        msg += f" |H| {hf['H']['n']} |V| {hf['V']['n']}"
    print(msg)
    return 0


def _cmd_estimate_health(a) -> int:
    from rse.b32 import lock as LK
    dom = CM.domain_of(a)
    LK.lock(Path(a.run_dir), dom, a.mock)
    print_estimate(estimate(Path(a.run_dir), dom, health_ids(dom), len(K.SELECTION_BLOCKS) * K.BLOCK_N,
                            what="health"))
    return 0


COMMANDS = {"plan": (_cmd_plan, False), "check-items": (_cmd_check_items, False), "prepare": (_cmd_prepare, False),
            "guard": (_cmd_guard, True), "health": (_cmd_health, True), "health-report": (_cmd_health_report, False),
            "health-gate": (_cmd_health_gate, False), "health-gate-override": (_cmd_health_gate_override, False),
            "headroom-freeze": (_cmd_headroom_freeze, False), "health-state": (_cmd_health_state, False),
            "estimate-health": (_cmd_estimate_health, False)}


def register(sub) -> None:
    """This module's subcommands (rse/b32/cli.py); each sets func(args) -> exit code."""
    for name, (fn, gpu) in COMMANDS.items():
        p = sub.add_parser(name)
        CM.add_common(p, gpu=gpu)
        if name == "prepare":
            p.add_argument("--model-path")
        if name == "health-gate-override":
            p.add_argument("--accept", required=True, help="comma list of the failed rules accepted: H,faults")
            p.add_argument("--reason", required=True, help="the user decision, recorded")
        p.set_defaults(func=fn)
