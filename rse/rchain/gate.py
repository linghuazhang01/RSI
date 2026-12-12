"""Generation gate on the fresh fold G_g, acceptance rule and accept.json (spec sections 6 and 8).

Layout (seed blocks of n = 2; selection blocks 0-1 are never reused):
    H stage gate/H (items H_g): zT [2..5] + zC [6..9] (pooled reference, 16 samples per item); the candidate of rank
        slot i and its matched random on GATE_SLOTS[i] = {0: [2..5], 1: [6..9], 2: [2..5]} (8 samples each; common
        random numbers with the zero adapter of the same blocks). Served per replica: 3 + 3 + one zero + guard_tiny
        = 8 <= --max-loras 9.
    V stage gate/V (items V_g): every adapter + zV on [2, 3] (4 samples per item); skipped when V_g is empty.
Acceptance (deliberately lenient; strict claims come only from the final evaluation): among the gated candidates the
one with the largest dC_H point estimate (ties: smaller rel_total, then name) is accepted iff it is usable on H, its
dC_H point > 0, its one-sided 80% lower bound of dC_H > 0, and (V_g empty, or usable on V and its one-sided 90% lower
bound of dC_V > -3 points). dC_H = rse.i2.outcomes.compare(cand, zT + zC, H_g, 32k, random = its matched random,
selection = the fold health samples). A guard-rejected adapter is the zero edit (never accepted); usable on H but
rejected on V fails the V criterion (b32 rule). The matched randoms go through the same rule (random_would_accept,
best_random) and best_cand_minus_best_random_dC_H = dC_H(best candidate) - dC_H(best random) is recorded. best_random
(the gate-best random of the generation) is the generation's part of the selection-matched control R_sel of the final
evaluation (impl audit finding 4; rse.rchain.merge stores it).
Recipe baseline (switch baseline=on): BL_SD_t02 (rse.rchain.seeds.baseline_row, the frozen recipe on M_g) on H with
blocks GATE_SLOTS[1] and on V; its readout is recorded as 'baseline' (never a candidate, never accepted). Served per
replica then 9 = --max-loras.
Every record carries the generation's switches.
Switch gate_randoms (default off, 2026-12-12): off = the matched randoms are NOT served or scored at the gate (they are
still built and stored; records say 'randoms not scored at this gate'); dC_H of a candidate is then compare(cand,
zT + zC) with the reference as its own 'random' (the acceptance rule is unchanged: point > 0, one-sided 80% lower bound
> 0, V guard); the generation's part of R_sel is the filter's probe-selected random (filter.json
probe_selected_random), labelled K.SEL_RANDOM_PROBE. on = the layout above (R_sel part = gate-best random).
A/A NOISE DIAGNOSTIC (every gate, never used for selection): zT vs zC (the two disjoint 8-sample halves of the zero
reference on H) through the same by-item bootstrap at the acceptance level, both directions (gate.json 'aa_noise'). It
is a drift / noise diagnostic, NOT a false-accept rate (the event differs from the rule's: best of K candidates of 8
against a shared reference of 16, plus V); the false-accept rate is the null replay of cli.py calibrate.
gate_all (switch; auto = generation 1 only): every built guard-passing candidate is scored (extras after the top, on
alternating slots, no randoms); acceptance uses ONLY the pre-frozen probe top-K; the extras' readouts are kept apart in
gate.json 'gate_all' (analysis only: never in 'candidates', never in the continuing chain's cards / notes / history):
per-candidate dC_H with the acceptance criteria, probe-vs-gate Spearman rank agreement, top-K vs the rest, and
'outside_topk_acceptable_while_topk_none' (rse.rchain.decide reads it).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from rse.b32 import common as CM
from rse.rchain import config as K


def label_H(g: int) -> str:
    return f"rchain_g{int(g):02d}_H"


def label_V(g: int) -> str:
    return f"rchain_g{int(g):02d}_V"


# ---------------------------------------------------------------- layout
def randoms_on(sw: dict | None) -> bool:
    return (sw or {}).get("gate_randoms", K.SWITCHES["gate_randoms"][2]) == "on"


def layout(top: list, randoms: dict, baseline: bool = False, with_randoms: bool = True, extras: list = ()) -> dict:
    """{'H': {name: blocks}, 'V': {name: blocks}} of the gated candidates (rank order), their randoms, (gate_all) the
    extra analysis-only candidates (after the top, no randoms) and (baseline) the recipe baseline adapter. Candidate i
    of the joint list sits on blocks [2..5] (even i) or [6..9] (odd i) = GATE_SLOTS for i < 3."""
    if len(top) > K.TOP_GATE:
        raise SystemExit(f"rse.rchain gate: {len(top)} candidates > TOP_GATE {K.TOP_GATE}")
    if set(top) & set(extras):
        raise SystemExit("rse.rchain gate: an extra candidate is also in the top")
    if len(set(top)) != len(top):
        raise SystemExit(f"rse.rchain gate: duplicate candidates {top}")
    H = {z: list(b) for z, b in K.GATE_ZEROS.items()}
    V = {K.GATE_GUARD_ZERO: list(K.GATE_V_BLOCKS)}
    for i, c in enumerate(top):
        r = randoms.get(c)
        if not r and with_randoms:
            raise SystemExit(f"rse.rchain gate: candidate {c} has no matched random")
        for n in ((c, r) if with_randoms else (c,)):
            if n in H:
                raise SystemExit(f"rse.rchain gate: adapter name {n} used twice")
            H[n] = list(K.GATE_SLOTS[i % 2])
            V[n] = list(K.GATE_V_BLOCKS)
    for j, c in enumerate(extras):
        if c in H:
            raise SystemExit(f"rse.rchain gate: adapter name {c} used twice")
        H[c] = list(K.GATE_SLOTS[(len(top) + j) % 2])
        V[c] = list(K.GATE_V_BLOCKS)
    if baseline:
        H[K.BASELINE_NAME] = list(K.GATE_SLOTS[1])
        V[K.BASELINE_NAME] = list(K.GATE_V_BLOCKS)
    return {"H": H, "V": V}


def adapter_rows(top: list, randoms: dict, rows: dict, with_randoms: bool = True) -> list:
    """Scorer rows of the gated candidates and (with_randoms) their randoms (collect/candidates.json rows by name)."""
    out = []
    for c in top:
        for n in ((c, randoms[c]) if with_randoms else (c,)):
            r = rows.get(n)
            if r is None:
                raise SystemExit(f"rse.rchain gate: {n} is not a row of collect/candidates.json")
            out.append({"name": n, "kind": "candidate", "path": r.get("path"), "art_digest": r.get("art_digest"),
                        "edit": r.get("edit") or {}, "status": r.get("status", "ok"),
                        "paired_with": r.get("paired_with") if n != c else None,
                        "mock_skill": r.get("mock_skill")})
    return out


def extra_rows(extras, rows: dict) -> list:
    """Scorer rows of the analysis-only candidates (gate_all)."""
    out = []
    for n in extras:
        r = rows[n]
        out.append({"name": n, "kind": "candidate", "path": r.get("path"), "art_digest": r.get("art_digest"),
                    "edit": r.get("edit") or {}, "status": r.get("status", "ok"), "paired_with": None,
                    "mock_skill": r.get("mock_skill")})
    return out


def gate_all_extras(flt: dict, top: list) -> list:
    """Every built guard-passing candidate of the filter that is not in the top (filter rank order)."""
    return [x["name"] for x in flt.get("ranked") or [] if x.get("status") == "ok" and x.get("guard_reject") is False
            and x["name"] not in top and x.get("kind") in ("editor", "seed")]


def zero_rows(names) -> list:
    return [{"name": z, "kind": "zero"} for z in names]


def baseline_rows(rows: dict) -> list:
    b = rows.get(K.BASELINE_NAME)
    if b is None:
        return []
    return [{"name": b["name"], "kind": "candidate", "path": b.get("path"), "art_digest": b.get("art_digest"),
             "edit": b.get("edit") or {}, "status": b.get("status", "ok"), "paired_with": None,
             "mock_skill": b.get("mock_skill")}]


def check_layout(top: list, randoms: dict, rows: dict, with_randoms: bool = True, extras: list = (),
                 baseline: bool | None = None) -> dict:
    """The layout checked by rse.i2.score.check_seed_plan (selection = the health blocks) before any server."""
    from rse.i2 import score as SC2
    from rse.rchain import health as HL
    bl = (K.BASELINE_NAME in rows) if baseline is None else baseline
    lay = layout(top, randoms, bl, with_randoms, list(extras))
    sel = HL.selection_scheme()
    for part, zs in (("H", list(K.GATE_ZEROS)), ("V", [K.GATE_GUARD_ZERO])):
        ads = [dict(a, blocks=lay[part][a["name"]], samples=len(lay[part][a["name"]]) * K.BLOCK_N)
               for a in adapter_rows(top, randoms, rows, with_randoms) + extra_rows(extras, rows)
               + (baseline_rows(rows) if bl else []) + zero_rows(zs)]
        SC2.check_seed_plan(ads, sel)
        lim = K.FORK_MAX_LORAS if extras else 9
        if SC2.served_count(ads) > lim:
            raise SystemExit(f"rse.rchain gate: {SC2.served_count(ads)} served adapters per replica > {lim}")
    return lay


# ---------------------------------------------------------------- scoring
def _rows_by_name(gp) -> dict:
    """Every row by name: collect/candidates.json (editor candidates, randoms) + seeds/seeds.json (scripted seeds,
    randoms) + the recipe baseline of the gate (when built)."""
    from rse.rchain import seeds as SD
    out = {r["name"]: r for r in SD.all_rows(gp)}
    b = _read_json(Path(gp.gate) / "baseline" / "baseline.json")
    if b:
        out[b["name"]] = b
    return out


def _read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def ensure_baseline(gp, model_path: str, mock: bool) -> dict:
    """gate/baseline/baseline.json: the recipe baseline row on M_g (built once; rebuilt identically on resume)."""
    from rse.rchain import seeds as SD
    p = Path(gp.gate) / "baseline" / "baseline.json"
    have = _read_json(p)
    if have:
        return have
    store = None
    if not mock:
        from lora_code.primitives.weights import WeightStore
        store = WeightStore(Path(model_path), device=K.SEED_DEVICE)
    row = SD.baseline_row(p.parent, store, mock, gp.g)
    CM.dump(p, row)
    return row


def run(cp, gp, gpus, mock, n_boot: int = K.N_BOOT) -> dict:
    """Score H (and V) on M_g, then judge -> sealed gate/gate.json. A filter without candidates -> gate.json
    {skipped: true}. Returns {errors, record}."""
    from rse import runlock as RL
    from rse.rchain import health as HL
    from rse.rchain import lock as LK
    from rse.rchain import mock as MK
    from rse.rchain import roles as RR
    flt = CM.load_sealed(gp.filter, "the filter record (step filter)")
    lk = LK.verify_gen(gp, mock, rchain_filter={"record_sha256": flt["record_sha256"]})
    if gp.gate_record.exists():
        rec = CM.load_sealed(gp.gate_record, "the gate record")
        return {"errors": 0, "record": rec, "skipped_existing": True}
    top = list(flt.get("top") or [])
    if not top:
        rec = CM.sealed({"generation": gp.g, "skipped": True, "accepted": None,
                         "switches": LK.effective_switches(cp, gp),
                         "reason": "no eligible candidate after the filter (filter.json top is empty)",
                         "filter_sha256": flt["record_sha256"], "written": time.strftime("%F %T")})
        CM.dump(gp.gate_record, rec)
        gp.gate_report.write_text(report_md(rec))
        return {"errors": 0, "record": rec}
    randoms = {c: flt["randoms"][c] for c in top}
    sw = LK.effective_switches(cp, gp)
    bl = K.baseline_at_gate(sw, gp.g)
    if bl:
        ensure_baseline(gp, lk["core"]["model_path"], mock)
    rows = _rows_by_name(gp)
    if not bl:
        rows.pop(K.BASELINE_NAME, None)
    wr = randoms_on(sw)
    extras = gate_all_extras(flt, top) if K.gate_all(sw, gp.g) else []
    lay = check_layout(top, randoms, rows, wr, extras, bl)
    ads = adapter_rows(top, randoms, rows, wr) + extra_rows(extras, rows) + baseline_rows(rows)
    from rse.i2 import score as SC2
    served = SC2.served_count(ads + zero_rows(["zT"]))
    mlo = None if served <= 9 else served
    conc, conc_src = LK.concurrency(lk), "chain"
    if served > 9:
        from rse.rchain import fork as FK
        conc, conc_src = FK.fork_concurrency(conc, served, chain_root=cp.root)
    # the layout AND the request concurrency are frozen in the generation lock before any gate sample (item 12d)
    RL.add(gp.root, "rchain_gate_layout", {"top": top, "randoms": randoms, "layout": lay, "randoms_scored": wr,
                                           "extras": extras, "baseline": bl, "served": served,
                                           "concurrency": conc, "concurrency_source": conc_src})
    fr = HL.load_frozen(gp)
    H, V = list(fr["H"]["ids"]), list(fr["V"]["ids"])
    mp = lk["core"]["model_path"]
    dom = RR.RchainDomain(lk["core"]["domain"], f"fold:{gp.g}", model_path=mp, mock=mock)
    sel = HL.selection_scheme()
    names = {"candidates": top + extras, "randoms": [randoms[c] for c in top] if wr else []}
    meta = {}
    with SC2.server_pool():                   # item 12b: H -> V on one set of servers (own records and guards)
        with MK.mock_skill_env(label_H(gp.g), names, gp.g):
            meta["H"] = dom.score(gp.gate_H, run_dir=gp.root, label=label_H(gp.g), role="E", ids=H,
                                  adapters=ads + zero_rows(K.GATE_ZEROS), blocks=lay["H"], selection=sel,
                                  keep_tokens=False, gpus=list(gpus), mock=mock, cap=K.CAP, concurrency=conc,
                                  max_loras=mlo, priority=HL.fold_priority(gp, dom, H))
        if (meta["H"] or {}).get("errors"):
            return {"errors": int(meta["H"]["errors"]), "stage": "H"}
        if V:
            with MK.mock_skill_env(label_V(gp.g), names, gp.g):
                meta["V"] = dom.score(gp.gate_V, run_dir=gp.root, label=label_V(gp.g), role="E", ids=V,
                                      adapters=ads + zero_rows([K.GATE_GUARD_ZERO]), blocks=lay["V"], selection=sel,
                                      keep_tokens=False, gpus=list(gpus), mock=mock, cap=K.CAP, concurrency=conc,
                                      max_loras=mlo, priority=HL.fold_priority(gp, dom, V))
            if (meta["V"] or {}).get("errors"):
                return {"errors": int(meta["V"]["errors"]), "stage": "V"}
    rec = judge(gp, dom, top, randoms, rows, n_boot=n_boot, switches=sw, flt=flt, extras=extras)
    return {"errors": 0, "record": rec}


# ---------------------------------------------------------------- decision (pure core)
def _point(rd) -> float:
    return float(rd["dC"]["point"])


def criteria_of(rd: dict | None, gd: dict | None, usable_H: bool, usable_V: bool | None, v_empty: bool) -> dict:
    """Acceptance criteria of one adapter (rd = its H readout at level 0.80, gd = its V readout at level 0.90)."""
    c = {"usable_H": bool(usable_H),
         "point_gt_0": bool(usable_H and rd is not None and rd["dC"]["point"] > 0),
         "lo80_gt_0": bool(usable_H and rd is not None and rd["dC"]["lo"] > 0)}
    if v_empty:
        c["v_ok"] = True
        c["v_note"] = "V_g is empty: the solved-item criterion is vacuous"
    elif not usable_V:
        c["v_ok"] = False
        c["v_note"] = ("unusable on V (guard-rejected): the solved-item criterion fails" if usable_H
                       else "unusable: the zero edit")
    else:
        c["v_ok"] = bool(gd is not None and gd["dC"]["lo"] > K.ACCEPT_V_MARGIN)
    c["accept"] = bool(c["usable_H"] and c["point_gt_0"] and c["lo80_gt_0"] and c["v_ok"])
    return c


def _best(names: list, readouts: dict, rel: dict) -> str | None:
    if not names:
        return None
    return sorted(names, key=lambda n: (-_point(readouts[n]["readout_H"]), float(rel.get(n) or 0.0), n))[0]


def decide_records(cands: list, ref_H, zero_V, H: list, V: list, sel_H, sel_V, idx_H, idx_V) -> dict:
    """The testable decision core. cands: [{name, rel_total, random, cand_H, rand_H, cand_V, rand_V}] (Records or
    None = unusable). Returns {candidates, randoms, best_candidate, accepted, best_random, random_would_accept,
    best_cand_minus_best_random_dC_H}."""
    from rse.i2 import outcomes as O
    v_empty = not V

    def one(rec_H, rand_H, rec_V):
        rd = O.compare(rec_H, ref_H, H, K.CAP, random=rand_H if rand_H is not None else ref_H, selection=sel_H,
                       idx=idx_H, level=K.ACCEPT_H_LEVEL)
        gd = None
        if not v_empty and rec_V is not None:
            gd = O.compare(rec_V, zero_V, V, K.CAP, selection=sel_V, idx=idx_V, level=K.ACCEPT_V_LEVEL)
        crit = criteria_of(rd, gd, rec_H is not None, (rec_V is not None) if not v_empty else None, v_empty)
        return {"readout_H": rd, "guard_V": gd, "criteria": crit, "usable_H": rec_H is not None,
                "usable_V": (rec_V is not None) if not v_empty else None}
    per, rper, rel, rrel = {}, {}, {}, {}
    for c in cands:
        per[c["name"]] = dict(one(c.get("cand_H"), c.get("rand_H"), c.get("cand_V")), random=c.get("random"))
        rel[c["name"]] = c.get("rel_total")
        if c.get("random"):
            rper[c["random"]] = dict(one(c.get("rand_H"), None, c.get("rand_V")), paired_with=c["name"])
            rrel[c["random"]] = c.get("rel_total")
    best = _best(list(per), per, rel)
    best_r = _best(list(rper), rper, rrel)
    acc = best if best is not None and per[best]["criteria"]["accept"] else None
    rwa = bool(best_r is not None and rper[best_r]["criteria"]["accept"])
    diff = None
    if best is not None and best_r is not None:
        diff = round(_point(per[best]["readout_H"]) - _point(rper[best_r]["readout_H"]), 4)
    return {"candidates": per, "randoms": rper, "best_candidate": best, "accepted": acc, "best_random": best_r,
            "random_would_accept": rwa, "best_cand_minus_best_random_dC_H": diff}


def baseline_readout(stage_H, stage_V, dom, ref, zero_V, H, V, sel_H, sel_V, idx_H, idx_V, usable_H, usable_V,
                     level_H=K.ACCEPT_H_LEVEL) -> dict | None:
    """The recipe baseline's readout (never a candidate): dC_H vs the pooled reference, dC_V vs zV."""
    from rse.i2 import outcomes as O
    if K.BASELINE_NAME not in (usable_H or {}):
        return None
    bh = dom.records(stage_H, K.BASELINE_NAME) if usable_H.get(K.BASELINE_NAME) else None
    rd = O.compare(bh, ref, H, K.CAP, selection=sel_H, idx=idx_H, level=level_H)
    gd = None
    if V and (usable_V or {}).get(K.BASELINE_NAME):
        gd = O.compare(dom.records(stage_V, K.BASELINE_NAME), zero_V, V, K.CAP, selection=sel_V, idx=idx_V,
                       level=K.ACCEPT_V_LEVEL)
    return {"name": K.BASELINE_NAME, "recipe": K.BASELINE_RECIPE, "usable_H": bh is not None,
            "readout_H": rd, "guard_V": gd, "note": "recipe baseline (scripted): reported only, never accepted / merged"}


def aa_noise(ref_T, ref_C, H: list, sel_H, idx_H) -> dict:
    """A/A noise readout (module doc): zT vs zC and zC vs zT at the acceptance level; never used for selection."""
    from rse.i2 import outcomes as O
    out = {}
    for k, (a, b) in (("zT_vs_zC", (ref_T, ref_C)), ("zC_vs_zT", (ref_C, ref_T))):
        rd = O.compare(a, b, H, K.CAP, random=b, selection=sel_H, idx=idx_H, level=K.ACCEPT_H_LEVEL)
        out[k] = {"dC": rd["dC"], "would_accept_H": bool(rd["dC"]["point"] > 0 and rd["dC"]["lo"] > 0)}
    wa = any(v["would_accept_H"] for v in out.values())
    return dict(out, zero_vs_zero_would_accept=wa, level=K.ACCEPT_H_LEVEL, n_items=len(H),
                samples_per_item_each=len(K.GATE_ZEROS["zT"]) * K.BLOCK_N,
                note="noise diagnostic only (zero vs zero, 8 vs 8 samples per H item; NOT a false-accept rate: the "
                     "rule compares 8 candidate samples with a shared reference of 16, takes the best of K and checks "
                     "V; the false-accept rate comes from cli.py calibrate, the null replay): never used for selection")


def _spearman(a: list, b: list) -> float | None:
    import numpy as np
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4)


def gate_all_readout(scored: list, top: list, cands_rec: list, ref, zero_V, H, V, sel_H, sel_V, idx_H, idx_V,
                     probe_dc: dict) -> dict:
    """Analysis-only readout of every scored candidate (module doc, gate_all)."""
    d = decide_records(cands_rec, ref, zero_V, H, V, sel_H, sel_V, idx_H, idx_V)
    per = {n: {"dC_H": e["readout_H"]["dC"], "accept_rule": e["criteria"]["accept"], "in_topk": n in top,
               "probe_dC": probe_dc.get(n)} for n, e in d["candidates"].items()}
    both = [n for n in scored if per.get(n) and per[n]["probe_dC"] is not None]
    rho = _spearman([float(per[n]["probe_dC"]) for n in both], [float(per[n]["dC_H"]["point"]) for n in both])

    def mean(xs):
        return round(sum(xs) / len(xs), 3) if xs else None
    top_acc = [n for n in top if per.get(n, {}).get("accept_rule")]
    out_acc = [n for n in scored if n not in top and per.get(n, {}).get("accept_rule")]
    return {"scored": list(scored), "per_candidate": per, "probe_gate_spearman": rho, "n_rank_pairs": len(both),
            "topk_mean_dC_H": mean([per[n]["dC_H"]["point"] for n in top if n in per]),
            "rest_mean_dC_H": mean([per[n]["dC_H"]["point"] for n in scored if n not in top and n in per]),
            "topk_acceptable": top_acc, "outside_topk_acceptable": out_acc,
            "outside_topk_acceptable_while_topk_none": bool(out_acc and not top_acc),
            "best_by_gate": d["best_candidate"],
            "note": "analysis only: acceptance used the pre-frozen probe top-K; never read by the experience"}


def judge(gp, dom, top: list, randoms: dict, rows: dict, n_boot: int = K.N_BOOT, switches: dict | None = None,
          fork: dict | None = None, flt: dict | None = None, extras: list = ()) -> dict:
    """gate.json from the complete H (and V) stages. fork (rse.rchain.fork, a forked generation): {prefix, stage_H,
    stage_V, ...}: the continuing arm's top is judged from the joint fork gate stages (adapter names prefix + name;
    the fork checked the layout), the record keeps the arm's own names and carries 'fork'."""
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    from rse.rchain import health as HL
    if not dom.mock and int(n_boot) < K.N_BOOT:
        raise SystemExit(f"rse.rchain gate: n_boot {n_boot} < {K.N_BOOT} in a real run")
    fr = HL.load_frozen(gp, dom)
    H, V = list(fr["H"]["ids"]), list(fr["V"]["ids"])
    pre = (fork or {}).get("prefix", "")
    stH = Path(gp.root) / fork["stage_H"] if fork else gp.gate_H
    stV = Path(gp.root) / fork["stage_V"] if fork else gp.gate_V
    wr = randoms_on(switches) if not fork else bool(fork.get("randoms_scored"))
    lay = layout(top, randoms, K.BASELINE_NAME in rows, wr, list(extras)) if not fork else fork.get("layout")
    comp_H = SC2.verify_complete(stH)
    if not fork:
        _check_stage(stH, lay["H"], rows)
    usable_H = {k[len(pre):] if k.startswith(pre) else k: v for k, v in comp_H["usable"].items()}
    sel_H = HL.selection_records(gp, dom, H)
    zt, zc = dom.records(stH, "zT"), dom.records(stH, "zC")
    ref = zt.merged(zc, "ref")
    idx_H = O.item_index(len(H), int(n_boot), seed=K.IDX_SEED_H + gp.g)
    aa = aa_noise(zt, zc, H, sel_H, idx_H) if H else None
    usable_V, zero_V, sel_V, idx_V, comp_V = {}, None, None, None, None
    if V:
        comp_V = SC2.verify_complete(stV)
        if not fork:
            _check_stage(stV, lay["V"], rows)
        usable_V = {k[len(pre):] if k.startswith(pre) else k: v for k, v in comp_V["usable"].items()}
        zero_V = dom.records(stV, K.GATE_GUARD_ZERO)
        sel_V = HL.selection_records(gp, dom, V)
        idx_V = O.item_index(len(V), int(n_boot), seed=K.IDX_SEED_V + gp.g)

    def rec(stage, n, usable):
        if not usable.get(n):
            return None
        full = n if n == K.BASELINE_NAME else pre + n
        return dom.records(stage, full)
    cands = []
    for c in top:
        r = randoms.get(c) if wr else None
        cands.append({"name": c, "random": r, "rel_total": (rows[c].get("edit") or {}).get("rel_total"),
                      "cand_H": rec(stH, c, usable_H), "rand_H": rec(stH, r, usable_H) if r else None,
                      "cand_V": rec(stV, c, usable_V) if V else None,
                      "rand_V": rec(stV, r, usable_V) if (V and r) else None})
    d = decide_records(cands, ref, zero_V, H, V, sel_H, sel_V, idx_H, idx_V)
    ga = None
    if extras:
        allc = [{"name": c["name"], "random": None, "rel_total": c["rel_total"], "cand_H": c["cand_H"], "rand_H": None,
                 "cand_V": c["cand_V"], "rand_V": None} for c in cands]
        for c in extras:
            allc.append({"name": c, "random": None, "rel_total": (rows[c].get("edit") or {}).get("rel_total"),
                         "cand_H": rec(stH, c, usable_H), "rand_H": None,
                         "cand_V": rec(stV, c, usable_V) if V else None, "rand_V": None})
        pdc = {x["name"]: x.get("dC") for x in (flt or {}).get("ranked") or []}
        ga = gate_all_readout(list(top) + list(extras), list(top), allc, ref, zero_V, H, V, sel_H, sel_V, idx_H,
                              idx_V, pdc)
    from rse.rchain import seeds as SD
    for n, e in d["candidates"].items():
        e["kind"], e["origin"] = rows[n].get("kind"), SD.origin_of(rows[n])
    for n, e in d["randoms"].items():
        e["kind"], e["origin"] = "random", f"matched random of {SD.origin_of(rows[e['paired_with']])}"
    acc = d["accepted"]
    bl = baseline_readout(stH, stV, dom, ref, zero_V, H, V, sel_H, sel_V, idx_H, idx_V, usable_H, usable_V)
    if wr:
        brr = ({"name": d["best_random"], "art_digest": rows[d["best_random"]].get("art_digest"),
                "path": rows[d["best_random"]].get("path"), "paired_with": rows[d["best_random"]].get("paired_with"),
                "construction": K.SEL_RANDOM_GATE} if d["best_random"] else None)
    else:
        psr = ((flt or {}).get("probe_selected_random") or {}).get("best")
        brr = None if not psr else {"name": psr["name"], "art_digest": psr.get("art_digest"), "path": psr.get("path"),
                                    "paired_with": psr.get("paired_with"), "probe_dC": psr.get("dC"),
                                    "construction": K.SEL_RANDOM_PROBE}
    out = CM.sealed({
        "generation": gp.g, "skipped": False, "n_H": len(H), "n_V": len(V), "layout": lay,
        "switches": switches, "baseline": bl, "fork": fork, "aa_noise": aa, "gate_all": ga,
        "randoms_scored": wr, "randoms_note": None if wr else "randoms not scored at this gate",
        "fork_continue_arm": (fork or {}).get("arm"),
        "best_random_row": brr,
        "counts": dict(K.GATE_COUNTS), "n_boot": int(n_boot),
        "levels": {"H": K.ACCEPT_H_LEVEL, "V": K.ACCEPT_V_LEVEL, "V_margin_points": K.ACCEPT_V_MARGIN,
                   "rule": "best candidate by dC_H point (ties: smaller rel_total, then name); accept iff usable on "
                           "H, dC_H point > 0, one-sided 80% lower bound of dC_H > 0, and (V empty or usable on V "
                           "and one-sided 90% lower bound of dC_V > -3 points)"},
        "top": top, "randoms_of": randoms, "usable_H": usable_H, "usable_V": usable_V,
        "candidates": d["candidates"], "randoms": d["randoms"], "best_candidate": d["best_candidate"],
        "accepted": d["accepted"], "accepted_kind": rows[acc].get("kind") if acc else None,
        "accepted_origin": SD.origin_of(rows[acc]) if acc else None,
        "random_would_accept": d["random_would_accept"], "best_random": d["best_random"],
        "best_cand_minus_best_random_dC_H": d["best_cand_minus_best_random_dC_H"],
        "reference": {"cwt_H": O.summary(ref, H, K.CAP) if H else None},
        "H_complete_sha256": CM.sha_file(stH / SC2.COMPLETE),
        "V_complete_sha256": CM.sha_file(stV / SC2.COMPLETE) if V else None,
        "frozen_sha256": fr["record_sha256"], "written": time.strftime("%F %T")})
    CM.dump(gp.gate_record, out)
    gp.gate_report.write_text(report_md(out))
    return out


def _check_stage(stage: Path, blocks: dict, rows: dict) -> None:
    spec = json.loads((Path(stage) / "stage.json").read_text())["spec"]
    have = {a["name"]: [int(b) for b in a["blocks"]] for a in spec["adapters"]}
    if have != blocks:
        raise SystemExit(f"rse.rchain gate: {stage}/stage.json blocks {have} differ from the locked layout {blocks}")
    for a in spec["adapters"]:
        if a["kind"] != "zero" and a.get("art_digest") != (rows.get(a["name"]) or {}).get("art_digest"):
            raise SystemExit(f"rse.rchain gate: {stage.name} scored {a['name']} with another digest than "
                             "collect/candidates.json")


def decide(gp) -> dict:
    """accept.json from the sealed gate record."""
    g = CM.load_sealed(gp.gate_record, "the gate record (step gate)")
    name = g.get("accepted")
    out = {"generation": gp.g, "accepted": bool(name), "name": name, "kind": g.get("accepted_kind"),
           "origin": g.get("accepted_origin"), "gate_record_sha256": g["record_sha256"],
           "art_digest": None, "lora_file": None, "random_name": None, "random_file": None, "random_digest": None,
           "seed_like": False, "switches": g.get("switches"), "fork_arm": g.get("fork_continue_arm"),
           "sel_random_name": None, "sel_random_file": None, "sel_random_digest": None,
           "sel_random_construction": None, "randoms_scored": g.get("randoms_scored"),
           "aa_noise_would_accept": (g.get("aa_noise") or {}).get("zero_vs_zero_would_accept")}
    if g.get("skipped"):
        out["reason"] = g.get("reason")
    elif name:
        rows = _rows_by_name(gp)
        r = rows[name]
        rn = g["randoms_of"][name]
        rr = rows.get(rn) or {}
        rd = g["candidates"][name]["readout_H"]
        from rse.rchain import seeds as SD
        br = g.get("best_random_row") or {}
        out.update(art_digest=r.get("art_digest"), lora_file=r.get("path"), random_name=rn,
                   random_file=rr.get("path"), random_digest=rr.get("art_digest"),
                   seed_like=SD.seed_like(r, gp.g), sel_random_name=br.get("name"), sel_random_file=br.get("path"),
                   sel_random_digest=br.get("art_digest"), sel_random_construction=br.get("construction"),
                   reason=f"{name} ({g.get('accepted_origin')}): dC_H {rd['dC']['point']:+.2f} points (one-sided 80% "
                          f"lower bound "
                          f"{rd['dC']['lo']:+.2f}) > 0 and the solved-item criterion holds")
    else:
        b = g.get("best_candidate")
        out["reason"] = (f"best candidate {b} fails the rule: "
                         + json.dumps(g["candidates"][b]["criteria"]) if b else "no candidate was gated")
    CM.dump(gp.accept, out)
    return out


def report_md(g: dict) -> str:
    L_ = [f"# rchain generation {g.get('generation')} gate", ""]
    if g.get("skipped"):
        return "\n".join(L_ + [f"SKIPPED: {g.get('reason')}", ""])
    L_ += [f"|H_g| = {g['n_H']}, |V_g| = {g['n_V']}; counts {g['counts']}; levels {g['levels']['H']} (H) / "
           f"{g['levels']['V']} (V), V margin {g['levels']['V_margin_points']} points", "",
           "| adapter | kind | dC_H | lo80 | hi80 | vs random | dT_H | dC_V lo90 | accept rule |",
           "|---|---|---|---|---|---|---|---|---|"]

    def row(n, d, kind):
        rd, gd = d["readout_H"], d.get("guard_V")
        vr = rd.get("vs_random_dC") or {}
        return (f"| {n} | {kind} | {rd['dC']['point']:+.2f} | {rd['dC']['lo']:+.2f} | {rd['dC']['hi']:+.2f} | "
                f"{vr.get('point', 0):+.2f} | {rd['dT']['point']:+.2f} | "
                f"{(gd['dC']['lo'] if gd else float('nan')):+.2f} | {'yes' if d['criteria']['accept'] else 'no'} |")
    for n, d in g["candidates"].items():
        L_.append(row(n, d, d.get("origin") or "candidate"))
    for n, d in g["randoms"].items():
        L_.append(row(n, d, "random"))
    if g.get("baseline"):
        b = g["baseline"]
        rd = b["readout_H"]
        L_.append(f"| {b['name']} | recipe baseline (never accepted) | {rd['dC']['point']:+.2f} | {rd['dC']['lo']:+.2f} "
                  f"| {rd['dC']['hi']:+.2f} | - | {rd['dT']['point']:+.2f} | "
                  f"{(b['guard_V']['dC']['lo'] if b.get('guard_V') else float('nan')):+.2f} | - |")
    L_ += ["", f"Switches: {g.get('switches')}",
           f"Best candidate: {g['best_candidate']}; ACCEPTED: {g['accepted']}"
           + (f" ({g.get('accepted_origin')})" if g.get("accepted") else ""),
           (f"Best random: {g['best_random']}; a random would have been accepted: {g['random_would_accept']}"
            if g.get("randoms_scored", True) else "Matched randoms: randoms not scored at this gate (switch "
                                                  "gate_randoms=off)"),
           f"dC_H(best candidate) - dC_H(best random) = {g['best_cand_minus_best_random_dC_H']} points"
           if g.get("randoms_scored", True) else "",
           f"R_sel part of this generation: {(g.get('best_random_row') or {}).get('name')} "
           f"({(g.get('best_random_row') or {}).get('construction')})", ""]
    aa = g.get("aa_noise")
    if aa:
        L_ += [f"A/A noise diagnostic (not a false-accept rate; never used for selection): zT vs zC dC_H {aa['zT_vs_zC']['dC']['point']:+.2f} "
               f"[{aa['zT_vs_zC']['dC']['lo']:+.2f}, {aa['zT_vs_zC']['dC']['hi']:+.2f}], zC vs zT "
               f"{aa['zC_vs_zT']['dC']['point']:+.2f}; the H rule would pass zero vs zero: "
               f"{'yes' if aa['zero_vs_zero_would_accept'] else 'no'}", ""]
    return "\n".join(L_)
