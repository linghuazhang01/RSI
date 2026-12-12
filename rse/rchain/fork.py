"""Fork of one rchain generation into K sibling arms that differ ONLY in their method switches (2026-12-12).

Given a finished generation g of a chain (its model M_{g+1} = model.json and its full practice history), the fork runs
generation g + 1 as K arms (default B, P, F):

    B  probe off + raw practice history        P  probe on + raw practice history        F  probe on + notes
    (rse.rchain.config.FORK_PRESETS; any arm may also be given as NAME:probe=..,experience=..,length_filter=..,
    seeds=..,prior=..)

Shared by every arm (run once, at the generation level): the parent model M_{g+1}, the generation lock, the guard
calibration, the health stage (the screen diagnosis of M_{g+1} and the selection samples of the gate fold G_{g+1}),
the frozen H / V and probe items. Per arm (gens/gNN/arms/<A>/, its own arm lock with its switches): experience,
sessions (one lora_code launch; the editor seeds are the generation's, identical across arms), seeds, probe service
and filter. The arms run ONE AFTER ANOTHER (each arm's probe service is stopped by its filter before the next arm's
sessions start; the zero cache of the probe items is computed once and copied to the next arms).

Joint gate (gens/gNN/fork_gate/H, V): every candidate of every arm that is built and passes the degeneracy guard, each
with its matched random, plus the shared zero reference (zT + zC on H_{g+1}, zV on V_{g+1}) and (switch baseline=on)
the recipe baseline, in ONE concurrent scoring stage per item set: adapter names '<arm>_<name>'; candidate i of the
joint list on blocks [2..5] (even i) or [6..9] (odd i), its random on the same blocks. The layout, with every arm's
sealed filter hash, is bound in the generation lock (rchain_fork_gate_layout) BEFORE any gate sample exists: no arm's
submission can change after that, and no arm ran after the gate (an arm step refuses once the layout is bound), so no
gate result is revealed to any arm before every submission is frozen. --max-loras = the served count (<= FORK_MAX_LORAS);
concurrency = the chain value when the served count <= 9, else max(4, floor(0.75 x value / 4) x 4)
($RSE_RCHAIN_FORK_CONCURRENCY overrides; UNMEASURED).

Readout (fork_readout.json sealed + fork_report.md), per arm: per-ALLOCATED-session mean gate dC_H (a session whose
candidate did not build, was over the caps, was withdrawn or was guard-rejected counts as a zero update, dC 0; the
zero-updates are reported separately by reason), harmful share (dC_H < -3 points, over allocated sessions), share
beating its matched random (point dC_H(cand) > dC_H(random), over allocated sessions), the best candidate, probes used
(distinct editor probes per session), the first-draft probe (the session's first editor probe) versus the
final-submission probe (the filter's probe of the submitted edit, 'script probe' when the editor did not probe it);
paired arm differences of the per-allocated-session mean dC_H with by-item bootstrap intervals (95%, FORK_IDX_SEED + g;
a zero-update session contributes the reference rate on every item). Scripted seeds (if on) are reported apart.

Continuation: exactly ONE designated arm (default F) continues the chain: the generation's plain paths resolve to that
arm (rse.rchain.paths), its top 3 are judged by the normal acceptance rule from the joint gate records (gate.json with
'fork'), and accept -> merge -> notes -> done run as for an unforked generation. The other arms are readouts only.

Driver integration (rse.rchain.driver, a generation with gens/gNN/fork.json): step 'experience' runs every arm through
its filter (arm-level resumable state, arms/<A>/state.json), steps 'sessions' / 'seeds' / 'filter' record the
continuing arm's records, step 'gate' runs the joint gate, the readout and the continuing arm's gate.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from rse.b32 import common as CM
from rse.rchain import config as K

ARM_STEPS = ("lock", "experience", "sessions", "seeds", "filter")
LOCK_LAYOUT = "rchain_fork_gate_layout"
LABEL_H, LABEL_V = "rchain_g{g:02d}_forkH", "rchain_g{g:02d}_forkV"


# ---------------------------------------------------------------- arm specs
def parse_arms(spec: str | None) -> list[dict]:
    """'B,P,F' (presets) or 'X:probe=off,experience=raw;Y:...' -> [{arm, switches}] (validated, distinct)."""
    from rse.rchain import paths as P
    spec = (spec or K.FORK_ARMS_DEFAULT).strip()
    out = []
    parts = [x.strip() for x in (spec.split(";") if ":" in spec else spec.split(",")) if x.strip()]
    for part in parts:
        if ":" in part:
            name, kv = part.split(":", 1)
            sw = {}
            for x in kv.split(","):
                if not x.strip():
                    continue
                k, _, v = x.partition("=")
                sw[k.strip()] = v.strip()
        else:
            name = part
            if name not in K.FORK_PRESETS:
                raise SystemExit(f"rse.rchain fork: arm {name!r} is not a preset {sorted(K.FORK_PRESETS)}: give it as "
                                 f"{name}:probe=on|off,experience=notes|raw")
            sw = dict(K.FORK_PRESETS[name])
        out.append({"arm": P.check_arm(name.strip()), "switches": K.check_switches(sw, K.ARM_SWITCHES)})
    names = [a["arm"] for a in out]
    if len(set(names)) != len(names) or len(out) < 2:
        raise SystemExit(f"rse.rchain fork: arms {names} must be >= 2 distinct labels")
    return out


def load(gp) -> dict | None:
    p = Path(gp.fork_record)
    if not p.exists():
        return None
    return CM.load_sealed(p, "the fork record")


def is_forked(gp) -> bool:
    return Path(gp.fork_record).exists()


def fork_gate_randoms(cp, env: dict | None = None) -> str:
    from rse.rchain import lock as LK
    env = os.environ if env is None else env
    v = env.get(K.FORK_GATE_RANDOMS_ENV) or LK.chain_switches(cp).get("gate_randoms", "off")
    if v not in ("on", "off"):
        raise SystemExit(f"rse.rchain fork: {K.FORK_GATE_RANDOMS_ENV}={v!r} must be on or off")
    return v


def create(cp, g: int, arms: list[dict], cont: str, mock: bool) -> dict:
    """gens/gNN/fork.json for generation g (the chain's next generation; the previous one done). An existing record
    must hold the same arms / continuing arm. A generation that already ran a per-arm step unforked is refused."""
    from rse import runlock as RL
    from rse.rchain import driver as D
    from rse.rchain import lock as LK
    LK.verify_chain(cp, mock)
    if cont not in [a["arm"] for a in arms]:
        raise SystemExit(f"rse.rchain fork: the continuing arm {cont!r} is not one of {[a['arm'] for a in arms]}")
    gp = cp.gen(g)
    gr = fork_gate_randoms(cp)
    arms = [dict(a, switches=dict(a["switches"], gate_randoms=gr)) for a in arms]
    body = {"generation": int(g), "parent_generation": int(g) - 1, "arms": arms, "continue": cont,
            "gate_randoms": gr,
            "chain_core_sha": RL.load(cp.root)["core_sha"],
            "rule": "arms differ only in their switches; shared model / diagnosis / fold / frozen H, V; one joint gate; "
                    "the continuing arm alone continues the chain"}
    old = load(gp)
    if old is not None:
        if {k: old.get(k) for k in body} != json.loads(json.dumps(body)):
            raise SystemExit(f"rse.rchain fork: {gp.fork_record} exists with other arms / continuing arm: refused")
        return old
    nxt = D.next_generation(cp)
    if nxt != int(g):
        raise SystemExit(f"rse.rchain fork: generation {g} is not the chain's next generation ({nxt})")
    if int(g) < 2:
        raise SystemExit("rse.rchain fork: generation 1 has no finished parent generation; fork at g >= 2")
    st = D.load_state(gp)
    late = [s for s in ("experience", "sessions", "seeds", "filter", "gate") if s in (st.get("steps") or {})]
    if late:
        raise SystemExit(f"rse.rchain fork: generation {g} already ran {late} unforked: refused")
    rec = CM.sealed(dict(body, created=time.strftime("%FT%TZ", time.gmtime())))
    Path(gp.gen_root).mkdir(parents=True, exist_ok=True)
    CM.dump(gp.fork_record, rec)
    return rec


def arm_gp(cp, gp, arm: str):
    return cp.gen(gp.g, arm=arm)


def prefix(arm: str) -> str:
    return f"{arm}_"


# ---------------------------------------------------------------- per-arm steps
def _layout_bound(gp) -> bool:
    from rse import runlock as RL
    return RL.load(gp.gen_root).get(LOCK_LAYOUT) is not None


def run_arm(cp, gp, arm: dict, gpus: list, mock: bool, steps: tuple = ARM_STEPS, probe_gate=None,
            stop: bool = True) -> dict:
    """One arm through its filter (resumable; arms/<A>/state.json). steps: the subset to run now (pre-warm: up to
    seeds, then the filter); probe_gate: see rse.rchain.sessions.run_phase; stop: stop the arm's probe service at the
    end (always on an error)."""
    from rse.rchain import driver as D
    from rse.rchain import lock as LK
    agp = arm_gp(cp, gp, arm["arm"])
    if D.is_done(agp, "filter"):
        D.verify_state(agp)
        return {"arm": arm["arm"], "skipped": "done"}
    if _layout_bound(gp):
        raise SystemExit(f"rse.rchain fork: the joint gate layout of generation {gp.g} is bound: arm {arm['arm']} "
                         "cannot run any more (its submission would follow the gate)")
    ses, prb = K.gpu_split(gpus)
    ran = []
    ok = False
    try:
        for step in ARM_STEPS:
            if step not in steps or D.is_done(agp, step):
                continue
            if step != "lock":
                D.verify_state(agp)
            t0 = time.time()
            if step == "lock":
                lk = LK.create_arm(cp, agp, arm["switches"], mock)
                rp = Path(agp.root) / "steps" / "lock_core.json"
                CM.dump(rp, {"core": lk["core"], "core_sha": lk["core_sha"]})
                files, info = [rp], {"switches": lk["core"]["switches"]}
            elif step == "experience":
                r = D.part("experience").build(cp, agp, mock=mock)
                from rse.rchain import experience as EX
                files = [Path(agp.experience) / "inputs.json", Path(r["text_file"]),
                         Path(agp.experience) / EX.PRIOR_FILE]
                info = r
            elif step == "sessions":
                D.require_gpus(mock, f"the session phase of arm {arm['arm']}")
                info = D.part("sessions").run_phase(cp, agp, session_gpus=ses, probe_gpus=prb, mock=mock,
                                                    probe_gate=probe_gate)
                files = [agp.candidates]
            elif step == "seeds":
                rec = D.part("seeds").build(cp, agp, mock=mock)
                files, info = [agp.seeds_record], {"mode": rec.get("mode"), "enabled": rec.get("enabled")}
            else:
                D.require_gpus(mock, f"the filter of arm {arm['arm']}")
                rec = D.part("filter").run(cp, agp, mock=mock, probe_gpus=prb)
                files, info = [agp.filter], {"top": rec.get("top")}
            D.mark(agp, step, files, dict(info or {}, seconds=round(time.time() - t0, 1)), mock=mock)
            ran.append(step)
            print(f"[rchain fork] generation {gp.g} arm {arm['arm']}: step {step} done", file=sys.stderr)
        ok = True
    finally:
        if stop or not ok:
            stop_services(cp, gp, [arm])
    return {"arm": arm["arm"], "ran": ran}


def stop_services(cp, gp, arms: list) -> list:
    from rse.rchain import sessions as SS
    out = []
    for a in arms:
        agp = arm_gp(cp, gp, a["arm"])
        if SS.service_alive(agp) or (Path(agp.probe) / "service.pid").exists():
            try:
                if SS._alive((SS._read(Path(agp.probe) / "service.pid") or {}).get("pid")):
                    SS.stop_service(agp)
                    out.append(a["arm"])
            except Exception:  # noqa: BLE001 - cleanup must not mask the real error
                pass
    return out


def run_arms_prewarm(cp, gp, arms: list, gpus: list, mock: bool) -> list:
    """The arms one after another; with parallel warm-up on (RSE_RCHAIN_PARALLEL_WARMUP, default) arm k+1's lock,
    experience and session side start while arm k's filter holds the probe GPUs; arm k+1's probe service starts when
    that filter is done and its proposals at the barrier (review round 2, item 12a). Nothing an editor sees changes:
    arm k+1's experience never reads arm k's records (shared parent history only)."""
    import threading
    from rse.rchain import sessions as SS
    if not SS.parallel_warmup() or len(arms) < 2:
        return [run_arm(cp, gp, a, gpus, mock) for a in arms]
    out = []
    prev = None                                   # (thread, done event, result box) of the previous arm's filter
    for a in arms:
        gate = prev[1] if prev is not None else None
        try:
            r1 = run_arm(cp, gp, a, gpus, mock, steps=("lock", "experience", "sessions", "seeds"), probe_gate=gate,
                         stop=False)
        finally:
            if prev is not None:
                prev[0].join()
        if prev is not None:
            if prev[2].get("error") is not None:
                stop_services(cp, gp, [a])
                raise prev[2]["error"]
            out.append(prev[2]["result"])
        ev, box = threading.Event(), {}

        def filt(a=a, r1=r1, ev=ev, box=box):
            try:
                r2 = run_arm(cp, gp, a, gpus, mock, steps=("filter",))
                box["result"] = {"arm": a["arm"], "ran": (r1.get("ran") or []) + (r2.get("ran") or []),
                                 **({"skipped": "done"} if r1.get("skipped") and r2.get("skipped") else {})}
            except BaseException as e:  # noqa: BLE001 - re-raised in the main thread
                box["error"] = e
            finally:
                ev.set()
        th = threading.Thread(target=filt, daemon=True)
        th.start()
        prev = (th, ev, box)
    prev[0].join()
    if prev[2].get("error") is not None:
        raise prev[2]["error"]
    out.append(prev[2]["result"])
    return out


def step_arms(cp, gp, mock, gpus):
    """Driver step 'experience' of a forked generation: every arm through its filter, one after another."""
    fk = load(gp)
    out = run_arms_prewarm(cp, gp, fk["arms"], list(gpus), mock)
    agp = arm_gp(cp, gp, fk["continue"])
    from rse.rchain import experience as EX
    files = [Path(agp.experience) / "inputs.json", Path(agp.experience) / EX.PRIOR_FILE]
    files += [Path(arm_gp(cp, gp, a["arm"]).filter) for a in fk["arms"]]
    return files, {"arms": out, "continue": fk["continue"]}


def step_promote(step: str):
    """Driver steps 'sessions' / 'seeds' / 'filter' of a forked generation: the continuing arm's record."""
    def fn(cp, gp, mock, gpus):
        fk = load(gp)
        agp = arm_gp(cp, gp, fk["continue"])
        from rse.rchain import driver as D
        if not D.is_done(agp, "filter"):
            D.die(4, f"generation {gp.g}: the arms of the fork have not all run (step experience)")
        f = {"sessions": agp.candidates, "seeds": agp.seeds_record, "filter": agp.filter}[step]
        return [f], {"fork_continue_arm": fk["continue"], "record": str(f)}
    return fn


# ---------------------------------------------------------------- joint gate
def _filters(cp, gp, fk) -> dict:
    from rse import runlock as RL
    out = {}
    for a in fk["arms"]:
        agp = arm_gp(cp, gp, a["arm"])
        if not Path(agp.filter).exists():
            raise SystemExit(f"rse.rchain fork: arm {a['arm']} has no sealed filter.json: run every arm first")
        rec = CM.load_sealed(agp.filter, f"the filter record of arm {a['arm']}")
        if (RL.load(agp.root).get("rchain_filter") or {}).get("record_sha256") != rec["record_sha256"]:
            raise SystemExit(f"rse.rchain fork: arm {a['arm']}'s filter.json is not the one bound in its arm lock")
        out[a["arm"]] = rec
    return out


def scored_rows(cp, gp, fk, filters: dict) -> dict:
    """{arm: [(candidate row, random row | None, filter row)]}: every candidate (editor / seed) that is built and passes
    the guard, in the arm's filter order (eligible by rank, then the rest by name)."""
    from rse.rchain import seeds as SD
    out = {}
    for a in fk["arms"]:
        agp = arm_gp(cp, gp, a["arm"])
        rows = {r["name"]: r for r in SD.all_rows(agp)}
        lst = []
        for fr in filters[a["arm"]]["ranked"]:
            if fr.get("status") != "ok" or fr.get("guard_reject") is not False:
                continue
            c = rows[fr["name"]]
            rn = fr.get("random")
            rr = rows.get(rn) if rn else None
            if rr is not None and (rr.get("status") != "ok" or fr.get("random_guard_reject") is True):
                rr = None
            lst.append((c, rr, fr))
        out[a["arm"]] = lst
    return out


def _row(r: dict, name: str, paired: str | None) -> dict:
    return {"name": name, "kind": "candidate", "path": r.get("path"), "art_digest": r.get("art_digest"),
            "edit": r.get("edit") or {}, "status": r.get("status", "ok"), "paired_with": paired,
            "mock_skill": r.get("mock_skill")}


def joint_layout(scored: dict, baseline_row: dict | None, with_randoms: bool = True) -> tuple[list, dict]:
    """(scorer rows, {'H': {name: blocks}, 'V': {name: blocks}}) of the joint gate."""
    rows, H, V = [], {z: list(b) for z, b in K.GATE_ZEROS.items()}, {K.GATE_GUARD_ZERO: list(K.GATE_V_BLOCKS)}
    i = 0
    for arm, lst in scored.items():
        for c, rr, _ in lst:
            blocks = list(K.GATE_SLOTS[i % 2])
            cn = prefix(arm) + c["name"]
            rows.append(_row(c, cn, None))
            H[cn], V[cn] = blocks, list(K.GATE_V_BLOCKS)
            if rr is not None and with_randoms:
                rn = prefix(arm) + rr["name"]
                rows.append(_row(rr, rn, cn))
                H[rn], V[rn] = blocks, list(K.GATE_V_BLOCKS)
            i += 1
    if baseline_row is not None:
        rows.append(_row(baseline_row, K.BASELINE_NAME, None))
        H[K.BASELINE_NAME], V[K.BASELINE_NAME] = list(K.GATE_SLOTS[1]), list(K.GATE_V_BLOCKS)
    return rows, {"H": H, "V": V}


def fork_concurrency(chain_value: int, served: int, env: dict | None = None, chain_root=None) -> tuple[int, str]:
    """Requests per replica of a > 9-LoRA stage: RSE_RCHAIN_FORK_CONCURRENCY=<n>, or =measured (the smoke's
    recommendation in <chain>/smoke.json; only then is it read), else the locked default."""
    env = os.environ if env is None else env
    v = env.get(K.FORK_CONCURRENCY_ENV)
    if v == "measured":
        if chain_root is None:
            raise SystemExit(f"rse.rchain fork: {K.FORK_CONCURRENCY_ENV}=measured needs the chain dir")
        p = Path(chain_root) / "smoke.json"
        rec = json.loads(p.read_text()) if p.exists() else {}
        m = (rec.get("measured") or {})
        c = m.get("recommended_fork_concurrency")
        if not c or (m.get("mock") and os.environ.get("RSE_MOCK") != "1"):
            raise SystemExit(f"rse.rchain fork: {K.FORK_CONCURRENCY_ENV}=measured but {p} has no (real) "
                             "recommended_fork_concurrency: run scripts/rse/rchain_smoke.sh")
        return int(c), f"measured (smoke {p})"
    if v not in (None, ""):
        if int(v) < 1:
            raise SystemExit(f"rse.rchain fork: {K.FORK_CONCURRENCY_ENV}={v} must be >= 1")
        return int(v), "env"
    if int(served) <= 9:
        return int(chain_value), "chain"
    return max(4, int(math.floor(0.75 * int(chain_value) / 4)) * 4), "chain x 0.75 (more LoRA slots; UNMEASURED)"


def step_gate(cp, gp, mock, gpus):
    """Driver step 'gate' of a forked generation (module doc)."""
    from rse import runlock as RL
    from rse.i2 import score as SC2
    from rse.rchain import driver as D
    from rse.rchain import gate as GT
    from rse.rchain import health as HL
    from rse.rchain import lock as LK
    from rse.rchain import mock as MK
    from rse.rchain import roles as RR
    D.require_gpus(mock, "the fork gate")
    fk = load(gp)
    lk = LK.verify_gen(gp, mock)
    filters = _filters(cp, gp, fk)
    if gp.gate_record.exists():
        rec = CM.load_sealed(gp.gate_record, "the gate record")
        return [gp.gate_record, gp.fork_readout], {"accepted": rec.get("accepted"), "existing": True}
    sw = LK.chain_switches(cp)
    scored = scored_rows(cp, gp, fk, filters)
    base = GT.ensure_baseline(gp, lk["core"]["model_path"], mock) if K.baseline_at_gate(sw, gp.g) else None
    wr = fk.get("gate_randoms", "on") == "on"
    rows, lay = joint_layout(scored, base, wr)
    sel = HL.selection_scheme()
    from rse.b32 import domain as BD
    for part, zs in (("H", list(K.GATE_ZEROS)), ("V", [K.GATE_GUARD_ZERO])):
        ads = BD._with_blocks(rows + GT.zero_rows(zs), lay[part])
        SC2.check_seed_plan([dict(a, samples=len(a["blocks"]) * K.BLOCK_N) for a in ads], sel)
    served = SC2.served_count(rows + GT.zero_rows(["zT"]))
    if served > K.FORK_MAX_LORAS:
        raise SystemExit(f"rse.rchain fork: {served} served adapters per replica > {K.FORK_MAX_LORAS}")
    conc, conc_src = fork_concurrency(LK.concurrency(lk), served, chain_root=cp.root)
    bind = {"arms": [a["arm"] for a in fk["arms"]], "continue": fk["continue"],
            "filters": {a: f["record_sha256"] for a, f in filters.items()}, "layout": lay, "served": served,
            "max_loras": max(served, 9), "concurrency": conc, "concurrency_source": conc_src, "randoms_scored": wr}
    RL.add(gp.root, LOCK_LAYOUT, bind)                  # every submission frozen BEFORE any gate sample
    fr = HL.load_frozen(gp)
    H, V = list(fr["H"]["ids"]), list(fr["V"]["ids"])
    dom = RR.RchainDomain(lk["core"]["domain"], f"fold:{gp.g}", model_path=lk["core"]["model_path"], mock=mock)
    cont = fk["continue"]
    ctop = [prefix(cont) + n for n in filters[cont].get("top") or []]
    names = {"candidates": ctop, "randoms": [r["name"] for r in rows if r.get("paired_with")]}
    st_dir = Path(gp.fork_gate)
    with SC2.server_pool():                   # item 12b: the joint gate's H -> V on one set of servers
        for part, label, ids in (("H", LABEL_H.format(g=gp.g), H), ("V", LABEL_V.format(g=gp.g), V)):
            if not ids:
                continue
            zs = list(K.GATE_ZEROS) if part == "H" else [K.GATE_GUARD_ZERO]
            with MK.mock_skill_env(label, names, gp.g):
                meta = dom.score(st_dir / part, run_dir=gp.root, label=label, role="E", ids=ids,
                                 adapters=rows + GT.zero_rows(zs), blocks=lay[part], selection=sel,
                                 keep_tokens=False, gpus=list(gpus), mock=mock, cap=K.CAP, concurrency=conc,
                                 max_loras=max(served, 9), priority=HL.fold_priority(gp, dom, ids))
            if (meta or {}).get("errors"):
                D.die(2, f"generation {gp.g}: fork gate stage {part} ended with errors or incomplete: rerun to "
                         "resume")
    ro = readout(cp, gp, dom, fk, filters, scored, D.n_boot(mock), with_randoms=wr)
    from rse.rchain import record as RCD
    RCD.update_generation(cp, gp.g, {"fork": {"arms": {a["arm"]: a["switches"] for a in fk["arms"]}, "continue": cont,
                                              "readout": str(Path(gp.fork_readout).relative_to(cp.root)),
                                              "readout_sha256": ro["record_sha256"], "randoms_scored": wr}})
    # the continuing arm: its top 3 judged by the normal acceptance rule from the joint records
    agp = arm_gp(cp, gp, cont)
    top = list(filters[cont].get("top") or [])
    if not top:
        rec = CM.sealed({"generation": gp.g, "skipped": True, "accepted": None, "switches": LK.effective_switches(
            cp, agp), "fork": {"arm": cont, "prefix": prefix(cont)},
            "reason": f"no eligible candidate of the continuing arm {cont} after its filter",
            "filter_sha256": filters[cont]["record_sha256"], "written": time.strftime("%F %T")})
        Path(gp.gate).mkdir(parents=True, exist_ok=True)
        CM.dump(gp.gate_record, rec)
        gp.gate_report.write_text(GT.report_md(rec))
    else:
        randoms = {c: filters[cont]["randoms"][c] for c in top}
        arows = GT._rows_by_name(agp)
        if base is not None:
            arows[base["name"]] = base
        fork_info = {"arm": cont, "prefix": prefix(cont), "stage_H": "fork_gate/H", "stage_V": "fork_gate/V",
                     "layout": {p: {n[len(prefix(cont)):]: b for n, b in lay[p].items()
                                    if n.startswith(prefix(cont))} for p in ("H", "V")},
                     "readout_sha256": ro["record_sha256"],
                     # everything judge() needs from the joint gate (review round 2, item 2: the gate-randoms
                     # setting was not passed, so a randoms-on fork judged its continuing arm as randoms-off)
                     "randoms_scored": wr, "gate_randoms": fk.get("gate_randoms", "on"),
                     "baseline_scored": base is not None}
        Path(gp.gate).mkdir(parents=True, exist_ok=True)
        rec = GT.judge(gp, dom, top, randoms, arows, n_boot=D.n_boot(mock),
                       switches=LK.effective_switches(cp, agp), fork=fork_info, flt=filters[cont])
    return [gp.gate_record, gp.fork_readout], {"accepted": rec.get("accepted"), "skipped": rec.get("skipped")}


# ---------------------------------------------------------------- readout
def _first_last_probes(agp, row: dict, frow: dict) -> dict:
    from rse.rchain import cards as CA
    probes = CA.load_probes(agp.probe)
    ed = sorted([r for r in probes.values() if r.get("ok") and r.get("kind") == "editor" and row.get("thread") is not None
                 and r.get("thread") is not None and int(r["thread"]) == int(row["thread"])],
                key=lambda r: (float(r.get("finished_ts") or 0.0), str(r.get("pid"))))
    distinct = len({r.get("art_digest") for r in ed})
    first = ed[0] if ed else None
    fin = probes.get(frow.get("probe_pid")) if frow.get("probe_pid") else None

    def pick(r):
        return None if not r else {"dC": r.get("dC"), "dLen": r.get("dLen"), "dT": r.get("dT"), "kind": r.get("kind"),
                                   "readout": "script probe" if r.get("kind") == "script" else "editor probe"}
    return {"probes_used": distinct, "first_draft": pick(first), "final_submission": pick(fin)}


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def readout(cp, gp, dom, fk, filters: dict, scored: dict, n_boot: int, with_randoms: bool = True) -> dict:
    """fork_readout.json (sealed) + fork_report.md (module doc)."""
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    from rse.rchain import health as HL
    from rse.rchain import seeds as SD
    fr = HL.load_frozen(gp)
    H, V = list(fr["H"]["ids"]), list(fr["V"]["ids"])
    stH, stV = Path(gp.fork_gate) / "H", Path(gp.fork_gate) / "V"
    usable = SC2.verify_complete(stH)["usable"]
    usable_V = SC2.verify_complete(stV)["usable"] if V else {}
    ref = dom.records(stH, "zT").merged(dom.records(stH, "zC"), "ref")
    rr = O.rates(ref.counts(H, K.CAP))[:, 0]
    zV = dom.records(stV, K.GATE_GUARD_ZERO) if V else None
    rv = O.rates(zV.counts(V, K.CAP))[:, 0] if V else np.zeros(0)
    sel = HL.selection_records(gp, dom, H)
    sel_V = HL.selection_records(gp, dom, V) if V else None
    idx = O.item_index(len(H), int(n_boot), seed=K.IDX_SEED_H + gp.g)
    idx_V = O.item_index(len(V), int(n_boot), seed=K.IDX_SEED_V + gp.g) if V else None
    arms, item_vec, sess_H, sess_all, seeds_by_arm, crit_by_arm = {}, {}, {}, {}, {}, {}
    for a in fk["arms"]:
        A = a["arm"]
        agp = arm_gp(cp, gp, A)
        rows = {r["name"]: r for r in SD.all_rows(agp)}
        fmap = {x["name"]: x for x in filters[A]["ranked"]}
        sc = {c["name"]: (c, r) for c, r, _ in scored[A]}
        sessions, vec, vec_all, zero_reasons = [], [], [], {}
        editors = sorted([r for r in rows.values() if r.get("kind") == "editor"],
                         key=lambda r: (r.get("thread") if r.get("thread") is not None else 999, r["name"]))
        seeds_by_arm[A] = [[r.get("thread"), r.get("seed")] for r in editors]
        for r in editors:
            frow = fmap.get(r["name"]) or {}
            pr = _first_last_probes(agp, r, frow)
            entry = {"name": r["name"], "thread": r.get("thread"), "status": r.get("status"), **pr,
                     "would_reject_length": frow.get("would_reject_length"), "seed_like": frow.get("seed_like")}
            cn = prefix(A) + r["name"]
            if r["name"] in sc and usable.get(cn):
                rec = dom.records(stH, cn)
                rn = sc[r["name"]][1]
                rand = dom.records(stH, prefix(A) + rn["name"]) if (with_randoms and rn is not None and usable.get(
                    prefix(A) + rn["name"])) else None
                rd = O.compare(rec, ref, H, K.CAP, random=rand, selection=sel, idx=idx, level=0.975)
                entry.update(scored=True, dC_H=rd["dC"], dT_H=rd["dT"],
                             random_dC_H=None if rand is None else rd.get("random_dC"),
                             beats_random=bool(rand is not None and rd["dC"]["point"] > float(rd.get("random_dC") or 0)))
                vH = O.rates(rec.counts(H, K.CAP))[:, 0] - rr
                vec.append(vH)
                if V and usable_V.get(cn):
                    vV = O.rates(dom.records(stV, cn).counts(V, K.CAP))[:, 0] - rv
                else:
                    vV = np.zeros(len(V))              # unusable on V: the zero edit on V (as the gate's guard)
                vec_all.append(np.concatenate([vH, vV]))
                entry["dC_all_point"] = round(100.0 * float(vec_all[-1].mean()), 3)
                entry["dC_H_point"] = rd["dC"]["point"]
            else:
                why = ("not built / over caps / withdrawn" if r.get("status") != "ok" else
                       "guard rejected" if frow.get("guard_reject") else
                       "unusable at gate scoring" if r["name"] in sc else "not scored")
                zero_reasons[why] = zero_reasons.get(why, 0) + 1
                entry.update(scored=False, zero_update=why, dC_H=None, beats_random=False, dC_all_point=0.0,
                             dC_H_point=0.0)
                vec.append(np.zeros(len(H)))
                vec_all.append(np.zeros(len(H) + len(V)))
            sessions.append(entry)
        n = len(sessions)
        pts = [(e["dC_H"] or {}).get("point", 0.0) if e["scored"] else 0.0 for e in sessions]
        sc_pts = [e["dC_H"]["point"] for e in sessions if e["scored"]]
        best = max((e for e in sessions if e["scored"]), key=lambda e: e["dC_H"]["point"], default=None)
        both = [e for e in sessions if e["first_draft"] and e["final_submission"]]
        seeds = [{"name": c["name"], "scored": usable.get(prefix(A) + c["name"], False)}
                 for c, _, _ in scored[A] if c.get("kind") == "seed"]
        arms[A] = {"switches": a["switches"], "n_allocated": n, "n_scored": len(sc_pts),
                   "zero_updates": zero_reasons, "n_zero_update": n - len(sc_pts),
                   "mean_dC_H_per_allocated": round(sum(pts) / n, 3) if n else None,
                   "mean_dC_H_scored": _mean(sc_pts),
                   "harmful_share": round(sum(1 for x in pts if x < K.FORK_HARMFUL_POINTS) / n, 3) if n else None,
                   "beats_random_share": (round(sum(1 for e in sessions if e["beats_random"]) / n, 3) if n else None)
                   if with_randoms else "not measured (randoms not scored at this gate)",
                   "best": None if best is None else {"name": best["name"], "dC_H": best["dC_H"]},
                   "probes_used_total": sum(e["probes_used"] for e in sessions),
                   "probes_used_mean": _mean([e["probes_used"] for e in sessions]),
                   "first_draft_mean": {"dC": _mean([e["first_draft"]["dC"] for e in both]),
                                        "dLen": _mean([e["first_draft"]["dLen"] for e in both]), "n": len(both)},
                   "final_submission_mean": {"dC": _mean([(e["final_submission"] or {}).get("dC") for e in sessions]),
                                             "dLen": _mean([(e["final_submission"] or {}).get("dLen")
                                                            for e in sessions]),
                                             "n": sum(1 for e in sessions if e["final_submission"])},
                   "final_submission_on_both_mean": {"dC": _mean([e["final_submission"]["dC"] for e in both]),
                                                     "dLen": _mean([e["final_submission"]["dLen"] for e in both])},
                   "filter_top": filters[A].get("top"), "scripted_seeds": seeds, "sessions": sessions,
                   "session_points": {"dC_all": [e["dC_all_point"] for e in sessions],
                                      "dC_H": [e["dC_H_point"] for e in sessions],
                                      "threads": [e["thread"] for e in sessions]},
                   "effective_sessions": len(sc_pts),
                   "mean_dC_all_per_allocated": round(float(np.mean([e["dC_all_point"] for e in sessions])), 3)
                   if n else None}
        item_vec[A] = np.mean(np.stack(vec), axis=0) if vec else np.zeros(len(H))
        sess_H[A] = np.stack(vec) if vec else np.zeros((0, len(H)))
        sess_all[A] = np.stack(vec_all) if vec_all else np.zeros((0, len(H) + len(V)))
        crit_by_arm[A] = module3_inputs(sessions, scored[A], dom, stH, stV, prefix(A), usable, usable_V, ref, zV, H,
                                        V, sel, sel_V, idx, idx_V, filters[A])
    pairs = {}
    names = [a["arm"] for a in fk["arms"]]
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            d = item_vec[names[x]] - item_vec[names[y]]
            bs = 100.0 * d[idx].mean(axis=-1)
            pairs[f"{names[x]}-{names[y]}"] = {"point": round(100.0 * float(d.mean()), 3),
                                               "lo": round(float(np.quantile(bs, 0.025)), 3),
                                               "hi": round(float(np.quantile(bs, 0.975)), 3),
                                               "metric": "per-allocated-session mean dC_H (points), by-item bootstrap "
                                                         "95%"}
    # two-level bootstrap (review round 2, item 5): sessions paired across arms by session index (thread = editor seed)
    # AND items, jointly; dC over all items (H + V) and dC_H
    pairing = session_pairing(seeds_by_arm)
    two = {}
    rng = np.random.default_rng(K.FORK_IDX_SEED + gp.g)
    for x in range(len(names)):
        for y in range(len(names)):
            if x == y:
                continue
            a_, b_ = names[x], names[y]
            two[f"{a_}-{b_}"] = {"dC_all": two_level(sess_all[a_], sess_all[b_], int(n_boot), rng),
                                 "dC_H": two_level(sess_H[a_], sess_H[b_], int(n_boot), rng),
                                 "preregistered": f"{a_}-{b_}" in K.FORK_PREREGISTERED}
    m3 = {A: module3(*crit_by_arm[A], n_H=len(H), n_V=len(V)) for A in names}
    zt, zc = dom.records(stH, "zT"), dom.records(stH, "zC")
    from rse.rchain import gate as GT
    out = CM.sealed({"generation": gp.g, "arms": arms, "paired_differences": pairs, "continue": fk["continue"],
                     "two_level": two, "session_pairing": pairing, "module3": m3, "n_V": len(V),
                     "preregistered_contrasts": list(K.FORK_PREREGISTERED),
                     "scope": "one fork: the conclusions hold for this parent model and this history",
                     "randoms_scored": with_randoms, "aa_noise": GT.aa_noise(zt, zc, H, sel, idx) if H else None,
                     "n_H": len(H), "n_boot": int(n_boot), "harmful_points": K.FORK_HARMFUL_POINTS,
                     "rule": ("per allocated session: gate dC_H vs the shared pooled zero reference (0 for a zero "
                              "update); harmful = dC_H < -3; beats random = point dC_H > its matched random's"),
                     "fork_sha256": fk["record_sha256"], "written": time.strftime("%FT%TZ", time.gmtime())})
    CM.dump(gp.fork_readout, out)
    Path(gp.fork_report).write_text(report_md(out))
    return out


def session_pairing(seeds_by_arm: dict) -> dict:
    """The arms' sessions are paired by index (thread); the editor seed of thread t must be the same in every arm."""
    ref = None
    ok = True
    for A, lst in seeds_by_arm.items():
        cur = [tuple(x) for x in lst]
        if ref is None:
            ref = cur
        elif cur != ref:
            ok = False
    return {"by": "session index = editor thread; editor seed per thread", "seeds_equal_across_arms": ok,
            "threads_seeds": {A: lst for A, lst in seeds_by_arm.items()}}


def two_level(a, b, n_boot: int, rng) -> dict:
    """Arm a minus arm b: sessions (paired by index) and items resampled jointly -> {point, lo, hi} (95%, points)."""
    if a.shape[0] == 0 or a.shape != b.shape:
        return {"point": None, "lo": None, "hi": None, "note": "unpaired or empty"}
    d = a - b
    S, N = d.shape
    bs = np.empty(int(n_boot))
    for k in range(int(n_boot)):
        s = rng.integers(0, S, S)
        i = rng.integers(0, N, N)
        bs[k] = d[s][:, i].mean()
    return {"point": round(100.0 * float(d.mean()), 3), "lo": round(100.0 * float(np.quantile(bs, 0.025)), 3),
            "hi": round(100.0 * float(np.quantile(bs, 0.975)), 3), "n_sessions": int(S), "n_items": int(N)}


def module3_inputs(sessions, scored_arm, dom, stH, stV, pre, usable, usable_V, ref, zV, H, V, sel, sel_V, idx, idx_V,
                   flt) -> tuple:
    """(per-session acceptance facts, probe top) for the module-3 analysis: every scored editor candidate through the
    acceptance rule (decide_records, no randoms)."""
    from rse.rchain import gate as GT
    cands = []
    for e in sessions:
        if not e.get("scored"):
            continue
        cn = pre + e["name"]
        cands.append({"name": e["name"], "random": None, "rel_total": None, "cand_H": dom.records(stH, cn),
                      "rand_H": None, "cand_V": dom.records(stV, cn) if (V and usable_V.get(cn)) else None,
                      "rand_V": None})
    per = GT.decide_records(cands, ref, zV, H, V, sel, sel_V, idx, idx_V)["candidates"] if cands else {}
    facts = [{"name": e["name"], "point": per[e["name"]]["readout_H"]["dC"]["point"] if e["name"] in per else None,
              "accept": bool(per.get(e["name"], {}).get("criteria", {}).get("accept"))} for e in sessions]
    top = [n for n in (flt.get("top") or []) if n in {e["name"] for e in sessions}]
    return facts, top


def _decision(facts: list, names: set):
    c = [f for f in facts if f["name"] in names and f["point"] is not None]
    if not c:
        return None
    b = sorted(c, key=lambda f: (-f["point"], f["name"]))[0]
    return b["name"] if b["accept"] else None


def module3(facts: list, top: list, n_H: int = 135, n_V: int = 165) -> dict:
    """Probe top-3 vs all C(n,3) random triples of the allocated sessions: retained acceptable edits, best gate dC
    kept, whether the acceptance decision matches scoring all, GPU-hours saved (UNMEASURED priors)."""
    import itertools
    from rse.rchain import estimate as ES
    names = [f["name"] for f in facts]
    full = _decision(facts, set(names))
    acc = {f["name"] for f in facts if f["accept"]}

    def one(tri):
        ts = set(tri)
        pts = [f["point"] for f in facts if f["name"] in ts and f["point"] is not None]
        return {"acceptable_retained": len(acc & ts), "best_dC_H_kept": max(pts) if pts else None,
                "decision": _decision(facts, ts), "matches_all": _decision(facts, ts) == full}
    trip = [one(t) for t in itertools.combinations(names, min(3, len(names)))]
    pt = one(top)

    def m(key):
        xs = [x[key] for x in trip if x[key] is not None]
        return round(float(np.mean(xs)), 3) if xs else None
    per_cand = (n_H * K.GATE_COUNTS["cand"] + n_V * K.GATE_COUNTS["guard"])
    saved = round(ES.traj_gpu_h("math", per_cand) * max(0, len(names) - 3), 2)
    return {"n_sessions": len(names), "n_triples": len(trip), "decision_all_scored": full,
            "n_acceptable_all": len(acc), "probe_top3": dict(pt, members=list(top)),
            "random_triples": {"mean_acceptable_retained": m("acceptable_retained"),
                               "mean_best_dC_H_kept": m("best_dC_H_kept"),
                               "share_matching_all": round(float(np.mean([x["matches_all"] for x in trip])), 3)
                               if trip else None},
            "gpu_hours_saved_by_scoring_3_not_all": saved, "unmeasured_cost": True}


def report_md(r: dict) -> str:
    def b(x):
        return "-" if not x or x.get("point") is None else f"{x['point']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"
    L = [f"# rchain fork readout, generation {r['generation']} (continuing arm {r['continue']})", "",
         f"|H| = {r['n_H']}; {r['rule']}", "",
         "| arm | switches | allocated | scored | zero updates | mean dC_H / allocated | mean dC_H / scored | harmful "
         "| beats random | best | probes used | first draft dC / dLen | final submission dC / dLen |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for A, x in r["arms"].items():
        best = x["best"]
        L.append(f"| {A} | {K.switches_text(x['switches'])} | {x['n_allocated']} | {x['n_scored']} | "
                 f"{x['zero_updates'] or 0} | {x['mean_dC_H_per_allocated']} | {x['mean_dC_H_scored']} | "
                 f"{x['harmful_share']} | {x['beats_random_share']} | "
                 f"{'-' if not best else best['name'] + ' ' + b(best['dC_H'])} | {x['probes_used_total']} | "
                 f"{x['first_draft_mean']['dC']} / {x['first_draft_mean']['dLen']} (n={x['first_draft_mean']['n']}) | "
                 f"{x['final_submission_mean']['dC']} / {x['final_submission_mean']['dLen']} |")
    L += ["", "Paired arm differences (per-allocated-session mean dC_H, by-item bootstrap 95%):", ""]
    for k, v in r["paired_differences"].items():
        L.append(f"- {k}: {b(v)}")
    L += ["", "Two-level bootstrap (sessions paired by thread / editor seed AND items; 95%); pre-registered: "
          f"{r.get('preregistered_contrasts')}; seeds equal across arms: "
          f"{(r.get('session_pairing') or {}).get('seeds_equal_across_arms')}", ""]
    for k, v in (r.get("two_level") or {}).items():
        L.append(f"- {k}{' (pre-registered)' if v['preregistered'] else ''}: dC_all {b(v['dC_all'])}; dC_H "
                 f"{b(v['dC_H'])}")
    L += ["", "Per-session points (dC_all / dC_H, by thread):", ""]
    for A, x in r["arms"].items():
        sp = x.get("session_points") or {}
        L.append(f"- {A}: dC_all {sp.get('dC_all')}; dC_H {sp.get('dC_H')}; effective {x.get('effective_sessions')}; "
                 f"zero updates {x.get('zero_updates')}")
    L += ["", "Module-3 (probe top-3 vs all random triples; acceptance on all scored):", ""]
    for A, m in (r.get("module3") or {}).items():
        L.append(f"- {A}: probe top-3 {m['probe_top3']['members']} retains {m['probe_top3']['acceptable_retained']} of "
                 f"{m['n_acceptable_all']} acceptable, best dC_H {m['probe_top3']['best_dC_H_kept']}, matches all: "
                 f"{m['probe_top3']['matches_all']}; random triples ({m['n_triples']}): mean retained "
                 f"{m['random_triples']['mean_acceptable_retained']}, mean best {m['random_triples']['mean_best_dC_H_kept']}"
                 f", share matching {m['random_triples']['share_matching_all']}; GPU-h saved "
                 f"{m['gpu_hours_saved_by_scoring_3_not_all']} (unmeasured)")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- CLI
def _cmd_fork(a) -> int:
    from rse.rchain import cli as CL
    from rse.rchain import driver as D
    cp = CL.chain_paths(a)
    arms = parse_arms(a.arms or os.environ.get(K.FORK_ARMS_ENV))
    cont = a.cont or os.environ.get(K.FORK_CONTINUE_ENV) or K.FORK_CONTINUE_DEFAULT
    g = int(a.g) + 1
    rec = create(cp, g, arms, cont, a.mock)
    print(f"[rchain fork] generation {g} forked from generation {a.g}: arms "
          f"{[(x['arm'], K.switches_text(x['switches'])) for x in rec['arms']]}, continuing arm {rec['continue']}",
          file=sys.stderr)
    r = D.run_generation(cp, g, gpus=CM.gpus(a.gpus), mock=a.mock, until=a.until)
    print(json.dumps(r))
    return 0


def _cmd_state(a) -> int:
    from rse.rchain import cli as CL
    from rse.rchain import driver as D
    cp = CL.chain_paths(a)
    gp = cp.gen(int(a.g) + 1)
    fk = load(gp)
    out = {"forked": fk is not None, "generation": gp.g}
    if fk:
        out["arms"] = {x["arm"]: [s for s in ARM_STEPS if D.is_done(arm_gp(cp, gp, x["arm"]), s)] for x in fk["arms"]}
        out["continue"] = fk["continue"]
        out["readout"] = Path(gp.fork_readout).exists()
    print(json.dumps(out, indent=1))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    from rse.rchain import driver as D
    p = sub.add_parser("fork", help="fork the generation after --g into K sibling arms (one joint gate; one arm "
                                    "continues the chain)")
    CL.add_common(p, gpu=True)
    p.add_argument("--g", type=int, required=True, help="the finished parent generation g (the fork is g + 1)")
    p.add_argument("--arms", default=None, help=f"default ${K.FORK_ARMS_ENV} or {K.FORK_ARMS_DEFAULT}")
    p.add_argument("--continue", dest="cont", default=None, help=f"default ${K.FORK_CONTINUE_ENV} or "
                                                                 f"{K.FORK_CONTINUE_DEFAULT}")
    p.add_argument("--until", choices=D.STEPS, default=None)
    p.set_defaults(func=_cmd_fork)
    p = sub.add_parser("fork-state", help="the arms' steps of the fork after --g")
    CL.add_common(p)
    p.add_argument("--g", type=int, required=True)
    p.set_defaults(func=_cmd_state)
