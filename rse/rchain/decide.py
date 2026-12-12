"""`cli.py decide --g 1`: the literal post-generation-1 decision (review round 2, item 11), pre-registered before any
result: printed and written to gens/gNN/decision.json (sealed; the pack carries it).

FIX IMPLEMENTATION (rerun the affected stage) if any of
  - a gate stage's item count / item hash / seed blocks / adapter digests / H-V split / thresholds differ from the
    generation lock and the config (the scored stage.json vs rchain_gate_layout, frozen.json, rse.rchain.config);
  - an infrastructure error was recorded as a candidate zero-update (a candidate row whose error matches INFRA_RE);
  - the gate's zero-vs-zero difference (zT - zC, the A/A noise diagnostic) exceeds the calibrated 99% bound
    (cli.py calibrate: calibrate.json aa_noise_bound_99_points, else the null replay on this generation's diagnosis).
CHANGE METHOD (hold the fork) if any of
  - fewer than 4 of the 8 allocated sessions produced a built, guard-passing candidate;
  - fewer than 4 sessions actually received editor probe feedback (an ok editor probe result of their thread; probe on);
  - (all scored, gate_all) a candidate outside the probe top-K satisfies the full acceptance rule while none of the
    top-K does.
STOP if, after one pilot retry (--retry), a CHANGE METHOD condition still holds, or (RSE_RCHAIN_BUDGET_GPU_H set) the
measured cost of generation 1 scaled to the plan (fork + continued generations + final) exceeds the remaining budget.
Otherwise FORK AS PLANNED (an empty generation does not block it).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from rse.b32 import common as CM
from rse.rchain import config as K

INFRA_RE = re.compile(r"timed out|timeout|connection|server (died|error)|CUDA|out of memory|OOM|Killed|NCCL", re.I)
MIN_BUILT, MIN_PROBED = 4, 4
BUDGET_ENV = "RSE_RCHAIN_BUDGET_GPU_H"


def _j(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def integrity(cp, gp) -> list:
    """Problems of the scored gate stages against the lock / config (empty = ok)."""
    from rse import runlock as RL
    out = []
    g = _j(gp.gate_record) or {}
    if not g or g.get("skipped"):
        return out
    fr = _j(gp.frozen) or {}
    lk = RL.load(gp.root)
    lay = (lk.get("rchain_gate_layout") or {}).get("layout") or {}
    for part, ids_key in (("H", "H"), ("V", "V")):
        st = Path(gp.gate) / part / "stage.json"
        ids = (fr.get(ids_key) or {}).get("ids") or []
        if not ids:
            continue
        if not st.exists():
            out.append(f"gate/{part}/stage.json missing")
            continue
        spec = json.loads(st.read_text())["spec"]
        if int(spec.get("n_items", -1)) != len(ids) or spec.get("ids_sha256") != CM.sha(sorted(ids)):
            out.append(f"gate/{part}: item count / hash differ from frozen.json {ids_key}")
        have = {a["name"]: [int(b) for b in a["blocks"]] for a in spec["adapters"]}
        if lay.get(part) and have != lay[part]:
            out.append(f"gate/{part}: seed blocks differ from the locked layout")
        if int(spec.get("cap", -1)) != K.CAP:
            out.append(f"gate/{part}: cap {spec.get('cap')} != {K.CAP}")
    if (fr.get("H") or {}).get("n", 0) + (fr.get("V") or {}).get("n", 0) != fr.get("n_E", -1):
        out.append("frozen.json: H + V != the fold size")
    lv = g.get("levels") or {}
    if (lv.get("H"), lv.get("V"), lv.get("V_margin_points")) != (K.ACCEPT_H_LEVEL, K.ACCEPT_V_LEVEL,
                                                                 K.ACCEPT_V_MARGIN):
        out.append(f"gate.json thresholds {lv} differ from the config")
    from rse.rchain import seeds as SD
    rows = {r["name"]: r for r in SD.all_rows(gp)}
    for part in ("H", "V"):
        st = Path(gp.gate) / part / "stage.json"
        if st.exists():
            for a in json.loads(st.read_text())["spec"]["adapters"]:
                r = rows.get(a["name"])
                if a["kind"] != "zero" and r is not None and a.get("art_digest") != r.get("art_digest"):
                    out.append(f"gate/{part}: {a['name']} digest differs from its candidate row")
    return out


def infra_zero_updates(gp) -> list:
    from rse.rchain import seeds as SD
    return [r["name"] for r in SD.all_rows(gp) if r.get("kind") == "editor" and r.get("status") != "ok"
            and INFRA_RE.search(str(r.get("error") or ""))]


def aa_bound(cp, gp) -> float:
    c = _j(Path(cp.root) / "calibrate.json")
    if c and (c.get("null_replay") or {}).get("aa_noise_bound_99_points") is not None:
        return float(c["null_replay"]["aa_noise_bound_99_points"])
    from rse.rchain import calibrate as CB
    return float(CB.null_replay(n_sims=300, n_boot=200, diagnosis=_j(gp.diagnosis))["aa_noise_bound_99_points"])


def sessions_facts(gp) -> dict:
    from rse.rchain import cards as CA
    from rse.rchain import seeds as SD
    flt = _j(gp.filter) or {}
    fmap = {x["name"]: x for x in flt.get("ranked") or []}
    eds = [r for r in SD.all_rows(gp) if r.get("kind") == "editor"]
    built = [r["name"] for r in eds if r.get("status") == "ok" and (fmap.get(r["name"]) or {}).get("guard_reject")
             is False]
    probes = CA.load_probes(gp.probe)
    threads = {int(p["thread"]) for p in probes.values() if p.get("kind") == "editor" and p.get("ok")
               and p.get("thread") is not None}
    return {"allocated": len(eds), "built_guard_pass": len(built), "probed_sessions": len(threads),
            "built_names": built}


def decide(cp, g: int = 1, retry: bool = False, env: dict | None = None) -> dict:
    env = os.environ if env is None else env
    gp = cp.gen(int(g))
    if not Path(gp.gate_record).exists():
        raise SystemExit(f"rse.rchain decide: generation {g} has no gate record yet")
    from rse.rchain import lock as LK
    sw = LK.effective_switches(cp, gp)
    gate = _j(gp.gate_record) or {}
    fix, change, stop = [], [], []
    fix += integrity(cp, gp)
    inf = infra_zero_updates(gp)
    if inf:
        fix.append(f"infrastructure errors recorded as candidate zero-updates: {inf}")
    aa = gate.get("aa_noise")
    bound = None
    if aa:
        bound = aa_bound(cp, gp)
        if abs(float(aa["zT_vs_zC"]["dC"]["point"])) > bound:
            fix.append(f"zero-vs-zero difference {aa['zT_vs_zC']['dC']['point']:+.2f} points exceeds the calibrated "
                       f"99% bound {bound:.2f}")
    sf = sessions_facts(gp)
    if sf["built_guard_pass"] < MIN_BUILT:
        change.append(f"only {sf['built_guard_pass']} of {sf['allocated']} sessions produced a built guard-passing "
                      f"candidate (< {MIN_BUILT})")
    if sw.get("probe", "on") == "on" and sf["probed_sessions"] < MIN_PROBED:
        change.append(f"only {sf['probed_sessions']} sessions received editor probe feedback (< {MIN_PROBED})")
    ga = gate.get("gate_all") or {}
    if ga.get("outside_topk_acceptable_while_topk_none"):
        change.append(f"outside the probe top-K, {ga.get('outside_topk_acceptable')} satisfy the acceptance rule while "
                      "none of the top-K does")
    if retry and change:
        stop.append("a change-method condition still holds after the pilot retry")
    bud = env.get(BUDGET_ENV)
    plan = None
    if bud:
        plan = budget_check(cp, int(g), float(bud))
        if plan["remaining_gpu_h"] < plan["needed_gpu_h"]:
            stop.append(f"measured throughput: the plan needs ~{plan['needed_gpu_h']} GPU-h, {plan['remaining_gpu_h']} "
                        "remain")
    decision = ("STOP" if stop else "FIX IMPLEMENTATION" if fix else "CHANGE METHOD (hold the fork)" if change
                else "FORK AS PLANNED")
    rec = CM.sealed({"generation": int(g), "decision": decision, "fix_implementation": fix, "change_method": change,
                     "stop": stop, "sessions": sf, "aa_bound_99": bound, "retry": bool(retry), "budget": plan,
                     "accepted": gate.get("accepted"), "empty_generation_blocks": False,
                     "rules": __doc__.split("\n\n", 1)[1].strip(), "written": time.strftime("%FT%TZ", time.gmtime())})
    CM.dump(Path(gp.gen_root) / "decision.json", rec)
    return rec


def budget_check(cp, g: int, budget: float) -> dict:
    """Measured GPU-h so far (gpu_hours.tsv) and the plan's remaining need scaled by measured / estimated of g."""
    from rse.rchain import estimate as ES
    used = 0.0
    gh = Path(cp.root) / "gpu_hours.tsv"
    if gh.exists():
        for line in gh.read_text().splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) > 3 and not parts[0].endswith("_sessions") and "_sessions_" not in parts[0]:
                try:
                    used += float(parts[3])
                except ValueError:
                    pass
    dom = getattr(cp, "domain", None) or "math"
    est_g = ES.gen(dom)["gpu_hours"]
    ratio = (used / est_g) if used > 0 and est_g else 1.0
    need = ratio * (ES.fork(dom)["gpu_hours"] + (K.MAX_GENS - 2) * ES.gen(dom)["gpu_hours"]
                    + ES.final(dom)["gpu_hours"])
    return {"used_gpu_h": round(used, 1), "measured_over_estimated": round(ratio, 3),
            "needed_gpu_h": round(need, 1), "remaining_gpu_h": round(budget - used, 1), "budget_gpu_h": budget}


def _cmd(a) -> int:
    from rse.rchain import cli as CL
    r = decide(CL.chain_paths(a), a.g, a.retry)
    print(f"[rchain decide] generation {a.g}: {r['decision']}")
    for k in ("fix_implementation", "change_method", "stop"):
        for x in r[k]:
            print(f"  {k}: {x}")
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("decide", help="the literal post-generation decision (fix / change method / fork / stop)")
    CL.add_common(p)
    p.add_argument("--g", type=int, default=1)
    p.add_argument("--retry", action="store_true", help="this generation is the one pilot retry")
    p.set_defaults(func=_cmd)
