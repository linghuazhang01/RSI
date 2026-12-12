"""b32 evaluation stages (fixed 32k budget, code and math; generation 1). Spec sections 9.1-9.3, 9.5.

    eval      the frozen headroom set H at CAP = 32,768: T1, R-T1, C1, R-C1 and two zero adapters zT, zC (pooled into
              one 16-sample reference); the sample counts are recorded in the run lock before the first trajectory  GPU
    solved    the solved-item guard on V = E minus H: every built candidate, its matched random and one zero adapter zV,
              guard_samples per item (default 8 = blocks 2-5; RSE_B32_GUARD_SAMPLES=2 restores the frozen value)  GPU
    followup  OPTIONAL, passing candidates only: H at a 65,536 cap, 4 samples for each candidate and a zero adapter zF
              on fresh blocks [2 + ref_samples / 2, +1] (= [10, 11]) shared by candidate and zero (CRN); descriptive GPU
    estimate-eval / estimate-solved / estimate-followup   expected GPU-hours (rse.b32.health.estimate)            CPU

Seed layout of eval (rse.lcb.stage.eval_layout with the b32 seed scheme: seed 42, blocks of 2, selection blocks 0-1,
comparison blocks from 2): zT blocks 2-5, zC blocks 6-9 (16 reference samples per item), T1 and R-T1 on zT's first
cand_samples / 2 blocks, C1 and R-C1 on zC's (common random numbers within each candidate / random / zero triple).
Checked before any server starts (rse.lcb.stage.check_layout: no selection block, zero adapters disjoint, random =
its candidate, every zero-adapter (item, sample seed) distinct).

Run-dir layout: <run>/eval (H stage, counts.json, no_candidate.json), <run>/solved (V stage, empty.json when V is
empty), <run>/followup (64k stage, plan.json). The H / V lists come only from the frozen record headroom/frozen.json
(rse.b32.health.headroom), never recomputed here.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from rse.b32 import config as K

STAGE_EVAL, STAGE_SOLVED, STAGE_FOLLOWUP = "eval", "solved", "followup"
COUNT_KEYS = tuple(K.DEFAULT_COUNTS)                      # cand_samples, random_samples, ref_samples, guard_samples
ST_KEYS = ("cand_samples", "random_samples", "ref_samples")
LOCK_COUNTS = "b32_eval_counts"
MAX_LORAS = 9                                             # = rse.i2.config.MAX_LORAS (checked against it below)


# ---------------------------------------------------------------- counts (9.1)
def counts(env: dict | None = None) -> dict:
    """DEFAULT_COUNTS (8 / 8 / 16, guard 8), overridden by RSE_B32_COUNTS (JSON with any of the four keys) and
    RSE_B32_GUARD_SAMPLES. cand / random / ref follow rse.lcb.stage.counts' rules (positive even, random = candidate,
    ref splits over the two zero adapters, cand <= ref / 2); guard_samples is even and >= 2. The NI margin of rse.lcb
    is not part of b32 (truncation is a failure). Returns the counts plus 'source'."""
    from rse.lcb import stage as ST
    env = os.environ if env is None else env
    out = dict(K.DEFAULT_COUNTS)
    src = ["default 8 / 8 / 16, guard 8"]
    v = env.get(K.COUNTS_ENV)
    if v:
        try:
            d = json.loads(v)
        except json.JSONDecodeError as e:
            raise SystemExit(f"rse.b32: {K.COUNTS_ENV} is not valid JSON ({e})") from e
        if not isinstance(d, dict):
            raise SystemExit(f"rse.b32: {K.COUNTS_ENV} must be a JSON object")
        bad = sorted(set(d) - set(COUNT_KEYS))
        if bad:
            raise SystemExit(f"rse.b32: {K.COUNTS_ENV} has unknown key(s) {bad} (known {list(COUNT_KEYS)}; the NI "
                             "margin of rse.lcb is not part of the b32 gate)")
        out.update(d)
        src = [K.COUNTS_ENV]
    g = env.get(K.GUARD_SAMPLES_ENV)
    if g:
        if v and "guard_samples" in json.loads(v) and int(json.loads(v)["guard_samples"]) != int(g):
            raise SystemExit(f"rse.b32: {K.COUNTS_ENV} guard_samples and {K.GUARD_SAMPLES_ENV} disagree")
        out["guard_samples"] = g
        src.append(K.GUARD_SAMPLES_ENV)
    try:
        out = {k: int(x) for k, x in out.items()}
    except (TypeError, ValueError) as e:
        raise SystemExit(f"rse.b32: sample counts must be integers ({e})") from e
    base = ST.counts({ST.COUNTS_ENV: json.dumps({k: out[k] for k in ST_KEYS})})   # the lcb rules, unchanged
    gs = out["guard_samples"]
    if gs < 2 or gs % 2:
        raise SystemExit(f"rse.b32: guard_samples={gs} must be an even number >= 2 (blocks of 2)")
    res = {k: int(base[k]) for k in ST_KEYS}
    res["guard_samples"] = gs
    res["source"] = " + ".join(src)
    return res


def counts_core(cnt: dict) -> dict:
    return {k: int(cnt[k]) for k in COUNT_KEYS}


def run_counts(run_dir: Path, env: dict | None = None) -> dict:
    """The sample counts of this run dir: the run lock's b32_eval_counts once they are locked (the evaluation's
    values, whatever the current shell sets), else counts(env) (what the evaluation would lock). Used by the
    estimates and the calibration."""
    from rse import runlock as RL
    if RL.path(Path(run_dir)).exists():
        lc = RL.load(Path(run_dir)).get(LOCK_COUNTS)
        if lc:
            return dict(counts_core(lc), source=f"run lock ({LOCK_COUNTS})")
    return counts(env)


# ---------------------------------------------------------------- layouts (pure; checked before any server)
def selection_of(hf: dict) -> dict:
    s = hf["selection"]
    return {"seed": int(s["seed"]), "blocks": [int(b) for b in s["blocks"]], "block_n": int(s["block_n"])}


def eval_layout(cnt: dict, sel: dict) -> dict:
    """{name: blocks} of the H stage: zT [2..5], zC [6..9], T1 / R-T1 = zT[:cand/2], C1 / R-C1 = zC[:cand/2] at the
    default counts; rse.lcb.stage.check_layout refuses a selection block or a duplicated zero-adapter seed."""
    from rse.lcb import stage as ST
    if tuple(ST.ZEROS) != tuple(K.ZEROS) or tuple(ST.CANDIDATES) != tuple(K.CANDIDATES) \
            or dict(ST.RANDOM_OF) != dict(K.RANDOM_OF):
        raise SystemExit("rse.b32: the adapter names of rse.lcb.stage and rse.b32.config differ")
    lay = ST.eval_layout(cnt, K.COMPARISON_FIRST_BLOCK, K.BLOCK_N)
    return ST.check_layout(lay, sel, K.SEED, K.BLOCK_N)


def guard_blocks(cnt: dict) -> list:
    """Blocks of the solved-item guard: 2 .. 2 + guard_samples / 2 - 1 (one shared block range: CRN between every
    candidate, its random and zV)."""
    gs = int(cnt["guard_samples"])
    return list(range(K.COMPARISON_FIRST_BLOCK, K.COMPARISON_FIRST_BLOCK + gs // K.BLOCK_N))


def followup_blocks(cnt: dict) -> list:
    """Fresh blocks of the 64k follow-up: the first block after zC's (2 + ref_samples / 2 = 10 by default), as many as
    FOLLOWUP_SAMPLES / 2; shared by the candidate(s) and zF."""
    b0 = K.COMPARISON_FIRST_BLOCK + int(cnt["ref_samples"]) // K.BLOCK_N
    return list(range(b0, b0 + K.FOLLOWUP_SAMPLES // K.BLOCK_N))


def _check_plan(lay: dict, zeros: tuple, sel: dict | None, randoms: dict) -> dict:
    """rse.i2.score.check_seed_plan on a {name: blocks} layout (zero adapters = `zeros`, randoms paired with their
    candidate)."""
    from rse.i2 import score as SC2
    ads = [{"name": n, "kind": "zero" if n in zeros else "candidate", "samples": len(b) * K.BLOCK_N, "blocks": list(b),
            "paired_with": randoms.get(n)} for n, b in lay.items()]
    SC2.check_seed_plan(ads, sel)
    return {n: list(b) for n, b in lay.items()}


def guard_layout(cnt: dict, names: list, sel: dict | None) -> dict:
    """{name: blocks} of the solved stage: every name in `names` and zV on guard_blocks(cnt)."""
    bl = guard_blocks(cnt)
    lay = {n: list(bl) for n in names}
    lay[K.GUARD_ZERO] = list(bl)
    inv = {r: c for c, r in K.RANDOM_OF.items()}
    return _check_plan(lay, (K.GUARD_ZERO,), sel, {n: inv[n] for n in names if n in inv})


def followup_layout(cnt: dict, names: list, sel: dict | None) -> dict:
    bl = followup_blocks(cnt)
    lay = {n: list(bl) for n in names}
    lay[K.FOLLOWUP_ZERO] = list(bl)
    return _check_plan(lay, (K.FOLLOWUP_ZERO,), sel, {})


def adapter_row(rows: dict, name: str, blocks: list) -> dict:
    """A candidate / random row for the scorer (status carried: a non-'ok' row is exported but never scored)."""
    r = rows[name]
    return {"name": name, "kind": "candidate", "samples": len(blocks) * K.BLOCK_N, "path": r.get("path"),
            "art_digest": r.get("art_digest"), "edit": r.get("edit"), "status": r.get("status"),
            "paired_with": r.get("paired_with"), "mock_skill": r.get("mock_skill", 0.0)}


def zero_row(name: str, blocks: list) -> dict:
    return {"name": name, "kind": "zero", "samples": len(blocks) * K.BLOCK_N}


def built_names(rows: dict) -> list:
    """The candidates that were built ('ok') and their matched randoms (status carried), in T1, R-T1, C1, R-C1
    order: the adapters of the solved stage."""
    out = []
    for c in K.CANDIDATES:
        if rows.get(c, {}).get("status") == "ok":
            out.append(c)
            if K.RANDOM_OF[c] in rows:
                out.append(K.RANDOM_OF[c])
    return out


def _served(ads: list) -> int:
    return sum(1 for a in ads if a["kind"] != "zero") + 1 + 1          # + one zero adapter + guard_tiny


# ---------------------------------------------------------------- shared preconditions
def _paths(run_dir: Path):
    from rse.b32 import common as CM
    return CM.Paths(Path(run_dir))


def preconditions(run_dir: Path, dom, mock: bool) -> dict:
    """lock + b32_build in the run lock, item files, health gate (or its recorded override), the frozen headroom
    record, and the built adapters unchanged. Returns {lock, headroom, rows, P}."""
    from rse import runlock as RL
    from rse.b32 import build as BD
    from rse.b32 import health as HL
    from rse.b32 import lock as LK
    from rse.i2 import build as B
    run_dir = Path(run_dir)
    lk = LK.lock(run_dir, dom, mock)
    P = _paths(run_dir)
    cj_p = P.build / "candidates.json"
    if not cj_p.exists():
        raise SystemExit(f"rse.b32: {cj_p} missing: run b32_02_build.sh first")
    RL.verify(run_dir, b32_build=BD.build_lock_value(dom))
    dom.check_items(mock)
    HL.require_gate(run_dir, dom, mock)
    hf = HL.headroom(run_dir, dom)
    B.verify_built(P.build, json.loads(cj_p.read_text()), mock)
    rows = BD.rows(run_dir)
    return {"lock": lk if "core_sha" in lk else RL.load(run_dir), "headroom": hf, "rows": rows, "P": P}


def lock_counts(run_dir: Path, cnt: dict) -> dict:
    """b32_eval_counts in the run lock (once, before the first evaluation trajectory; a change is refused)."""
    from rse import runlock as RL
    return RL.add(Path(run_dir), LOCK_COUNTS, counts_core(cnt))


def _record_once(p: Path, want: dict, what: str, skip=("created", "source")) -> dict:
    """Write `want` to p, or verify an existing record equals it (ignoring `skip`)."""
    from rse.b32 import common as CM
    want = json.loads(json.dumps(want, default=str))
    if p.exists():
        old = json.loads(p.read_text())
        a = {k: v for k, v in old.items() if k not in skip}
        b = {k: v for k, v in want.items() if k not in skip}
        if a != b:
            diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            raise SystemExit(f"rse.b32: {p} records another {what} (differs in {diff}); a started stage keeps it")
        return old
    rec = dict(want, created=time.strftime("%F %T"))
    CM.dump(p, rec)
    return rec


# ---------------------------------------------------------------- eval (9.2)
def evaluate(run_dir: Path, dom, gpus: list, mock: bool) -> dict:
    from rse.b32 import build as BD
    from rse.b32 import common as CM
    from rse.b32 import health as HL
    from rse.i2 import config as K2
    run_dir = Path(run_dir)
    pre = preconditions(run_dir, dom, mock)
    P, hf, rows = pre["P"], pre["headroom"], pre["rows"]
    if BD.build_state(run_dir) == "no_usable_candidate":
        rec = {"terminal": "no_usable_candidate", "statuses": {c: rows.get(c, {}).get("status") for c in K.CANDIDATES},
               "note": "neither T1 nor C1 was built: nothing to evaluate (no server started)"}
        CM.dump(P.eval / "no_candidate.json", rec)
        print(json.dumps(rec))
        return dict(rec, errors=0)
    if (P.eval / "no_candidate.json").exists():
        raise SystemExit(f"rse.b32 eval: {P.eval / 'no_candidate.json'} exists but candidates are built now: the "
                         "construction changed after the no-op evaluation; use a new run dir")
    cnt = counts()
    lock_counts(run_dir, cnt)
    sel = selection_of(hf)
    lay = eval_layout(cnt, sel)
    names = [n for c in K.CANDIDATES for n in (c, K.RANDOM_OF[c])]
    ads = [adapter_row(rows, n, lay[n]) for n in names if n in rows]
    ads += [zero_row(z, lay[z]) for z in K.ZEROS]
    if MAX_LORAS != K2.MAX_LORAS or _served(ads) > K2.MAX_LORAS:
        raise SystemExit(f"rse.b32 eval: {_served(ads)} served adapters per replica > MAX_LORAS {K2.MAX_LORAS}")
    want = dict(counts_core(cnt), source=cnt["source"], layout=lay, guard_blocks=guard_blocks(cnt),
                level=K.LEVEL, family=K.FAMILY, guard_level=K.GUARD_LEVEL, cap=K.CAP,
                hard_record_sha256=hf["record_sha256"], H_sha256=hf["H"]["sha256"], n_H=len(hf["H"]["ids"]),
                run_lock_core_sha=pre["lock"].get("core_sha"))
    _record_once(P.eval / "counts.json", want, "counts / layout")
    blocks = {a["name"]: lay[a["name"]] for a in ads}
    return HL.run_stage(run_dir, dom, STAGE_EVAL, label="eval", role="E", ids=list(hf["H"]["ids"]), adapters=ads,
                        blocks=blocks, selection=sel, keep_tokens=False, gpus=list(gpus), mock=mock)


# ---------------------------------------------------------------- solved (9.3)
def solved(run_dir: Path, dom, gpus: list, mock: bool) -> dict:
    from rse.b32 import build as BD
    from rse.b32 import common as CM
    from rse.b32 import health as HL
    from rse.i2 import score as SC2
    run_dir = Path(run_dir)
    pre = preconditions(run_dir, dom, mock)
    P, hf, rows = pre["P"], pre["headroom"], pre["rows"]
    if BD.build_state(run_dir) == "no_usable_candidate":
        raise SystemExit("rse.b32 solved: no usable candidate: there is nothing to guard")
    SC2.verify_complete(P.eval)                                   # the H stage first (one decision per order)
    cnt = counts()
    lock_counts(run_dir, cnt)
    ev = json.loads((P.eval / "counts.json").read_text())
    if counts_core(ev) != counts_core(cnt) or ev.get("hard_record_sha256") != hf["record_sha256"]:
        raise SystemExit("rse.b32 solved: eval/counts.json was made with other counts or another frozen headroom set")
    V = list(hf["V"]["ids"])
    sel = selection_of(hf)
    if not V:
        rec = {"terminal": "empty_V", "note": "every E item is in H: the solved-item guard is vacuous",
               "hard_record_sha256": hf["record_sha256"]}
        CM.dump(P.solved / "empty.json", rec)
        print(json.dumps(rec))
        return dict(rec, errors=0)
    names = built_names(rows)
    lay = guard_layout(cnt, names, sel)
    ads = [adapter_row(rows, n, lay[n]) for n in names] + [zero_row(K.GUARD_ZERO, lay[K.GUARD_ZERO])]
    _record_once(P.solved / "plan.json", {"guard_samples": int(cnt["guard_samples"]), "layout": lay,
                                          "hard_record_sha256": hf["record_sha256"], "V_sha256": hf["V"]["sha256"],
                                          "n_V": len(V), "level": K.GUARD_LEVEL,
                                          "margin_points": K.GUARD_MARGIN_POINTS}, "guard plan")
    return HL.run_stage(run_dir, dom, STAGE_SOLVED, label="solved", role="E", ids=V, adapters=ads,
                        blocks={a["name"]: lay[a["name"]] for a in ads}, selection=sel, keep_tokens=False,
                        gpus=list(gpus), mock=mock)


# ---------------------------------------------------------------- followup (9.5)
def passed_candidates(run_dir: Path) -> list:
    """The candidates that passed the 32k gate (analysis/gate.json, written by rse.b32.gate)."""
    p = _paths(run_dir).analysis / "gate.json"
    if not p.exists():
        raise SystemExit(f"rse.b32: {p} missing: run b32_04_gate.sh first")
    return list(json.loads(p.read_text()).get("passed") or [])


def check_gate_current(run_dir: Path) -> dict:
    """analysis/gate.json must be the gate of the current (complete) evaluation stage."""
    from rse.b32 import common as CM
    from rse.i2 import score as SC2
    P = _paths(run_dir)
    g = json.loads((P.analysis / "gate.json").read_text())
    if g.get("verdict") == "no_usable_candidate":
        return g
    SC2.verify_complete(P.eval)
    if g.get("eval_complete_sha256") != CM.sha_file(P.eval / SC2.COMPLETE):
        raise SystemExit("rse.b32: analysis/gate.json is not the gate of the current evaluation stage: rerun the gate")
    return g


def followup(run_dir: Path, dom, gpus: list, mock: bool, candidates: list | None = None) -> dict:
    from rse.b32 import health as HL
    run_dir = Path(run_dir)
    pre = preconditions(run_dir, dom, mock)
    P, hf, rows = pre["P"], pre["headroom"], pre["rows"]
    check_gate_current(run_dir)
    passed = passed_candidates(run_dir)
    cands = list(passed) if candidates is None else list(candidates)
    bad = [c for c in cands if c not in passed]
    if bad:
        raise SystemExit(f"rse.b32 followup: {bad} did not pass the 32k gate (passed: {passed or 'none'}); the 64k "
                         "follow-up is for passing candidates only")
    if not cands:
        msg = {"skipped": True, "note": "no candidate passed the 32k gate: no follow-up", "errors": 0}
        print(json.dumps(msg))
        return msg
    cands = [c for c in K.CANDIDATES if c in cands]
    ev = json.loads((P.eval / "counts.json").read_text())
    sel = selection_of(hf)
    lay = followup_layout(ev, cands, sel)
    ev_lay = ev.get("layout") or {}
    used = {b for bl in ev_lay.values() for b in bl}
    if used & set(lay[K.FOLLOWUP_ZERO]):
        raise SystemExit(f"rse.b32 followup: blocks {lay[K.FOLLOWUP_ZERO]} overlap the evaluation's blocks")
    ads = [adapter_row(rows, c, lay[c]) for c in cands] + [zero_row(K.FOLLOWUP_ZERO, lay[K.FOLLOWUP_ZERO])]
    _record_once(P.followup / "plan.json", {"candidates": cands, "layout": lay, "cap": K.FOLLOWUP_CAP,
                                            "samples": K.FOLLOWUP_SAMPLES, "hard_record_sha256": hf["record_sha256"],
                                            "H_sha256": hf["H"]["sha256"], "n_H": len(hf["H"]["ids"]),
                                            "label": "descriptive follow-up: 'faster' versus 'better'; no gate role"},
                 "follow-up plan")
    return HL.run_stage(run_dir, dom, STAGE_FOLLOWUP, label="followup", role="E", ids=list(hf["H"]["ids"]),
                        adapters=ads, blocks={a["name"]: lay[a["name"]] for a in ads}, selection=sel,
                        keep_tokens=False, gpus=list(gpus), mock=mock, cap=K.FOLLOWUP_CAP)


# ---------------------------------------------------------------- estimates (printed before any server)
def _n_built(run_dir: Path) -> int:
    P = _paths(run_dir)
    if not (P.build / "candidates.json").exists():
        return 4
    from rse.b32 import build as BD
    rows = BD.rows(run_dir)
    return sum(1 for n in ("T1", "R-T1", "C1", "R-C1") if rows.get(n, {}).get("status") == "ok")


def estimate(run_dir: Path, dom, what: str) -> dict:
    from rse.b32 import health as HL
    run_dir = Path(run_dir)
    hf = HL.headroom(run_dir, dom)
    cnt = run_counts(run_dir)
    n = _n_built(run_dir)
    if what == "eval":
        r = HL.estimate(run_dir, dom, list(hf["H"]["ids"]), n * int(cnt["cand_samples"]) + int(cnt["ref_samples"]),
                        what="eval")
    elif what == "solved":
        r = HL.estimate(run_dir, dom, list(hf["V"]["ids"]), (n + 1) * int(cnt["guard_samples"]), what="solved")
    elif what == "followup":
        try:
            k = len(passed_candidates(run_dir))
        except SystemExit:
            k = 1
        r = HL.estimate(run_dir, dom, list(hf["H"]["ids"]), (max(k, 1) + 1) * K.FOLLOWUP_SAMPLES,
                        cap=K.FOLLOWUP_CAP, what="followup")
    else:
        raise SystemExit(f"rse.b32: unknown estimate {what!r}")
    return r


def estimate_line(what: str, r: dict) -> str:
    g = r.get("gpu_hours")
    return (f"[b32] estimated cost of {what}: {g if g is not None else '?'} GPU-h "
            f"({json.dumps({k: v for k, v in r.items() if k not in ('what', 'gpu_hours')}, default=str)})")


# ---------------------------------------------------------------- CLI
def _cmd(a) -> int:
    from rse.b32 import common as CM
    dom = CM.domain_of(a)
    rd = Path(a.run_dir)
    cmd = a.b32_eval_cmd
    if cmd.startswith("estimate-"):
        from rse.b32 import lock as LK
        LK.lock(rd, dom, a.mock)
        what = cmd.split("-", 1)[1]
        print(estimate_line(what, estimate(rd, dom, what)), flush=True)
        return 0
    # no run-dir lock here: the scripts (b32_common.sh) hold <run>/.i2_lock while they call these commands
    if cmd == "eval":
        m = evaluate(rd, dom, CM.gpus(a.gpus), a.mock)
    elif cmd == "solved":
        m = solved(rd, dom, CM.gpus(a.gpus), a.mock)
    else:
        cands = [x.strip() for x in a.candidates.split(",") if x.strip()] if a.candidates else None
        m = followup(rd, dom, CM.gpus(a.gpus), a.mock, cands)
    return 2 if (m or {}).get("errors") else 0


COMMANDS = ("eval", "solved", "followup", "estimate-eval", "estimate-solved", "estimate-followup")


def register(sub) -> None:
    from rse.b32 import common as CM
    for name in COMMANDS:
        p = sub.add_parser(name)
        CM.add_common(p, gpu=True)
        if name == "followup":
            p.add_argument("--candidates", default=None,
                           help="comma-separated candidates (default: the passed list of analysis/gate.json)")
        p.set_defaults(func=_cmd, b32_eval_cmd=name)
