"""rchain switches inside Paper B's session launch (lora_code/run.py), the rse.hooks interface for rse.stage 'rchain'
(lora_code/rse_bridge.py dispatches here). One launch = the K editor sessions of one generation g of the chain.

    rse:
      stage: rchain
      generation: g
      chain_dir: R                       # the chain root (rse.rchain.paths.ChainPaths)
      mock: true | false                 # the launch mode (checked against the chain / generation locks)
      arms: [attr] | [raw-native]        # the chain lock's arm (locked at prepare)
      history_dir: {<arm>: DIR}          # what search_history / read_record read (gens/gNN/experience/<arm>/)
      experience: {<arm>: FILE}          # the experience section of the system prompt (gens/gNN/experience/<arm>.txt)
      probe_dir: gens/gNN/probe          # the probe service of this generation (rse.rchain.probe)
      fork_arm: A | null                 # a fork arm of the generation (rse.rchain.fork): its paths / arm lock
      switches: {probe, experience, length_filter, seeds, prior, baseline}   # the effective switches (checked)
      binding: {run_lock, chain_core_sha, gen_core_sha, experience_sha256, guard_calibration}

What it changes against a plain RP sessions-only launch:
- the RP scoring paragraph, its budget sentence and the "best candidate is kept" tail are replaced by rchain's truthful
  wording (closed-loop probe, filter to the top 3 by probe dC, gate on 300 fresh held-out problems with matched random
  controls, lenient acceptance, an accepted edit is merged into the weights and the merged model writes the next
  generation);
- the construction-note section (rse.note, unchanged) and the generation's experience text are appended;
- api.probe(lora) is registered on every exploration ToolAPI (never on the final program api) when the probe switch is
  on; probe off (open loop): no api.probe, the prompt says that every submitted edit is probed once by the script;
- the prompt's sentences on the length filter and the scripted seeds follow the switches;
- the access guard: the screen role is allowed; every gate fold, the final role, the other roles of the item
  manifests and the sealed sets (by hash) are refused; ids are scanned in tool arguments / results (UUIDs for math,
  taco/<platform>/<n> and lcb/<id> for code);
- per-thread editor seeds base + EDITOR_SEED_OFFSET['rchain'] + 1000 g + thread (independent of every other launch
  and generation); candidate names CA_tNN / CR_tNN, matched randoms CAR_tNN / CRR_tNN (rse.config).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from rse import config as C
from rse.guard import AccessGuard

_LOCK = threading.Lock()
STAGE = "rchain"
ARMS = ("attr", "raw-native")
TACO_ID = re.compile(r"taco/[A-Za-z0-9_\-]+/\d+")
LCB_ID = re.compile(r"lcb/[A-Za-z0-9_\-]+")
AIME_ID = re.compile(r"aime2[45]/\d+")          # the AIME reporting benchmark (rse.rchain.bench.AIME_ID)


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _sha_ids(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def _h(i) -> str:
    return hashlib.sha256(str(i).encode()).hexdigest()


def enabled(cfg: dict) -> bool:
    return bool((cfg or {}).get("rse")) and (cfg.get("rse") or {}).get("stage") == STAGE


def rcfg(cfg: dict) -> dict:
    return dict((cfg or {}).get("rse") or {})


def stage(cfg: dict) -> str:
    s = rcfg(cfg).get("stage")
    if s != STAGE:
        raise ValueError(f"rse.rchain.hooks: rse.stage must be {STAGE!r}, got {s!r}")
    return s


def generation(cfg: dict) -> int:
    g = rcfg(cfg).get("generation")
    try:
        g = int(g)
    except (TypeError, ValueError):
        raise ValueError(f"rse.generation must be an integer >= 1, got {g!r}") from None
    if g < 1:
        raise ValueError(f"rse.generation must be >= 1, got {g}")
    return g


def arms(cfg: dict) -> list[str]:
    a = list(rcfg(cfg).get("arms") or [])
    if len(a) != 1 or a[0] not in ARMS:
        raise ValueError(f"rse.arms must be exactly one of {list(ARMS)} for an rchain launch, got {a}")
    return a


def _path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else C.REPO / p


def chain_paths(cfg: dict):
    from rse.rchain import paths as P
    d = rcfg(cfg).get("chain_dir")
    if not d:
        raise ValueError("rse.chain_dir missing")
    root = _path(d)
    dom = None
    try:
        from rse import runlock as RL
        dom = RL.load(root)["core"].get("domain")
    except SystemExit:
        pass
    return P.ChainPaths(root, dom)


def is_mock(cfg: dict) -> bool:
    return bool(rcfg(cfg).get("mock"))


def fork_arm(cfg: dict) -> str | None:
    return rcfg(cfg).get("fork_arm") or None


def gen_paths(cfg: dict):
    return chain_paths(cfg).gen(generation(cfg), arm=fork_arm(cfg))


def switches(cfg: dict) -> dict:
    """The launch's switches (rse.switches; defaults when absent: an older launch config)."""
    from rse.rchain import config as RC
    sw = {k: d for k, (_, _, d) in RC.SWITCHES.items()}
    for k, v in (rcfg(cfg).get("switches") or {}).items():
        # --set values go through YAML: on / off arrive as booleans
        sw[k] = ("on" if v else "off") if isinstance(v, bool) else str(v)
    return sw


def probe_on(cfg: dict) -> bool:
    return switches(cfg).get("probe", "on") != "off"


# ---------------------------------------------------------------- config checks
def config_checks(cfg: dict) -> list[str]:
    if not (cfg or {}).get("rse"):
        return []
    out = []
    try:
        stage(cfg)
        g = generation(cfg)
        ar = arms(cfg)
    except ValueError as e:
        return [str(e)]
    fw = cfg.get("fw01") or {}
    if not fw.get("sessions_only"):
        out.append("rchain needs fw01.sessions_only: true (candidates are filtered and gated after the session)")
    if str(fw.get("interface") or "") != "rp":
        out.append("rchain needs fw01.interface: rp")
    from rse.rchain import config as RC
    dec = cfg.get("decoding") or {}
    for k in ("screen", "gate"):
        mt = (dec.get(k) or {}).get("max_tokens")
        if int(mt or 0) != RC.CAP:
            out.append(f"rchain needs decoding.{k}.max_tokens {RC.CAP} (the fixed budget; got {mt})")
    try:
        cp = chain_paths(cfg)
    except (ValueError, SystemExit) as e:
        return out + [f"rse.chain_dir: {e}"]
    try:
        gp = cp.gen(g, arm=fork_arm(cfg))
    except SystemExit as e:
        return out + [f"rse.fork_arm: {e}"]
    mock = is_mock(cfg)
    from rse.rchain import config as RC
    from rse.rchain import lock as LK
    try:
        ch = LK.verify_chain(cp, mock)
        gl = LK.verify_gen(gp, mock)
        eff = LK.effective_switches(cp, gp)
    except SystemExit as e:
        return out + [f"rchain locks: {e}"]
    core = ch["core"]
    want_arm = RC.EXPERIENCE_ARMS[eff["experience"]]
    if want_arm not in ar:
        out.append(f"rse.arms {ar} is not the generation's experience arm {want_arm!r} (switch experience="
                   f"{eff['experience']})")
    if switches(cfg) != eff:
        out.append(f"rse.switches {rcfg(cfg).get('switches')} are not the generation's switches {eff}")
    b = rcfg(cfg).get("binding") or {}
    for k in C.BINDING_KEYS[STAGE] + ("chain_core_sha", "gen_core_sha", "experience_sha256"):
        if not b.get(k):
            out.append(f"rse.binding.{k} missing (rse.rchain.sessions passes the locks, calibration and experience "
                       "digests this launch depends on)")
    want = {"chain_core_sha": ch["core_sha"], "gen_core_sha": gl["core_sha"], "run_lock": gl["core_sha"],
            "guard_calibration": gl.get("guard_calibration")}
    for k, v in want.items():
        if b.get(k) and b.get(k) != v:
            out.append(f"rse.binding.{k} {b.get(k)!r} is not the current value {v!r}")
    out += data_view_checks(cfg, cp, core)
    out += experience_checks(cfg, gp, ar[0], b)
    pd = rcfg(cfg).get("probe_dir")
    if not pd or _path(pd).resolve() != Path(gp.probe).resolve():
        out.append(f"rse.probe_dir {pd} is not this generation's probe dir {gp.probe}")
    elif eff.get("probe", "on") != "off" and not (Path(gp.probe) / "ready").exists() and \
            not (Path(gp.probe) / "service.pid").exists() and not _deferred_start():
        # parallel warm-up (item 12a): the service may still be starting (or start later: a fork pre-warm); the
        # proposals wait for it at the barrier (before_proposals)
        out.append(f"the probe service of generation {g} was not started ({gp.probe}/service.pid missing): "
                   "rse.rchain.sessions starts it with the launch")
    return out


def data_view_checks(cfg: dict, cp, core: dict) -> list[str]:
    """The launch reads its screen items ONLY through the chain's verified view (RSI_DATA_VIEW = R/view) whose id hash
    is the chain lock's screen hash, and fw01.screen_ids_file is R/roles/screen.json with that hash."""
    from rse.items import VIEW_ENV
    want = ((core.get("roles") or {}).get("screen") or {}).get("sha256")
    out = []
    view = os.environ.get(VIEW_ENV)
    if not view:
        return [f"rchain launches read the screen through the chain's verified view only: {VIEW_ENV} is not set "
                "(rse.rchain.sessions sets it to <chain>/view)"]
    try:
        from rse.rchain import views as V
        man = V.verify(Path(view))
        if man.get("ids_sha256") != want:
            out.append(f"{VIEW_ENV}={view}: its ids are not the chain's screen role")
        if Path(view).resolve() != Path(cp.view).resolve():
            out.append(f"{VIEW_ENV}={view} is not the chain's view {cp.view}")
    except (SystemExit, ImportError) as e:
        out.append(f"{VIEW_ENV}={view}: {e}")
    sf = (cfg.get("fw01") or {}).get("screen_ids_file")
    try:
        if not sf or _path(sf).resolve() != Path(cp.screen_ids).resolve() or \
                _sha_ids(json.loads(_path(sf).read_text())) != want:
            out.append(f"fw01.screen_ids_file {sf} is not the chain's screen role ({cp.screen_ids})")
    except (OSError, ValueError) as e:
        out.append(f"fw01.screen_ids_file {sf}: {e}")
    return out


def experience_checks(cfg: dict, gp, arm: str, binding: dict) -> list[str]:
    from rse.rchain import experience as EX
    out = []
    exp = (rcfg(cfg).get("experience") or {}).get(arm)
    hd = (rcfg(cfg).get("history_dir") or {}).get(arm)
    if not exp or not _path(exp).exists():
        return [f"rse.experience.{arm} missing or not found ({exp})"]
    if not hd or not _path(hd).is_dir():
        return [f"rse.history_dir.{arm} missing or not found ({hd})"]
    try:
        rec = json.loads((Path(gp.experience) / "inputs.json").read_text())
    except (OSError, ValueError) as e:
        return [f"{gp.experience}/inputs.json unreadable ({e})"]
    dig = EX.inputs_digest(_path(exp), _path(hd))
    if rec.get("inputs_sha256") != dig:
        out.append("the experience text / history dir changed after rse.rchain.experience.build wrote inputs.json")
    if binding.get("experience_sha256") and binding["experience_sha256"] != dig:
        out.append("rse.binding.experience_sha256 is not the digest of the experience inputs")
    if _path(exp).resolve().parent != Path(gp.experience).resolve():
        out.append(f"rse.experience.{arm} is not inside this generation's experience dir {gp.experience}")
    return out


# ---------------------------------------------------------------- access guard
class RchainGuard(AccessGuard):
    """AccessGuard with the code id patterns (taco/<platform>/<n>, lcb/<id>) in the text scan besides UUIDs."""

    def __init__(self, forbidden: dict, prefix: str = "dapo/", patterns: tuple = ()):
        super().__init__(forbidden, prefix=prefix)
        self.patterns = tuple(patterns)

    def scan(self, text) -> list[str]:
        roles = set(super().scan(text))
        if not self.patterns:
            return sorted(roles)
        if not isinstance(text, str):
            try:
                text = json.dumps(text, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                text = str(text)
        for pat in self.patterns:
            for m in set(pat.findall(text)):
                r = self.role_of(m)
                if r:
                    roles.add(r)
        return sorted(roles)


def forbidden_roles(domain: str, screen_ids: list, mock: bool = False) -> dict:
    """{role: set of sha256(id)} the editor of a chain of `domain` must never reach (screen ids removed)."""
    from rse.rchain import roles as RR
    screen_h = {_h(i) for i in screen_ids}
    out: dict = {}
    if domain == "math":
        man = json.loads(C.MANIFEST.read_text())
        for r, hs in man["forbidden_id_sha256"].items():          # E_a (its defective items), E_b (final), P, sealed
            out[r] = set(hs) - screen_h
        out["S_v1"] = {_h(i) for i in man["roles"]["S"]} - screen_h
        i2 = json.loads((C.DATA / "sets_i2.json").read_text())
        out["Hc_pool"] = {_h(i) for i in i2["ids"]} - screen_h
    else:
        lcb = json.loads((C.DATA / "sets_lcb.json").read_text())
        out["L_E"] = set(lcb["forbidden_id_sha256"]["L_E"])
        out["L_T"] = set(lcb["forbidden_id_sha256"]["L_T"])       # sealed (hashes only)
        out["L_S"] = {_h(i) for i in lcb["roles"]["L_S"]}
    n = RR.n_folds(domain, mock)
    for k in range(1, n + 1):
        f = RR.fold(domain, k)
        out[f"fold:G_{k}"] = {_h(i) for i in f["ids"]} - screen_h
    fin = RR.final(domain)
    out.setdefault("final", set())
    out["final"] |= {_h(i) for i in fin["ids"]} - screen_h
    if domain == "math":                     # the AIME reporting benchmark (rse.rchain.bench): never for the editor
        from rse.rchain import bench as BE
        out["bench_aime"] = {_h(i) for i in BE.all_ids(mock)}
    return out


def guard_for(cfg: dict):
    from rse.rchain import roles as RR
    cp = chain_paths(cfg)
    core = json.loads(Path(cp.lock).read_text())["core"]
    dom = core["domain"]
    screen = json.loads(Path(cp.screen_ids).read_text())
    if _sha_ids(screen) != RR.screen(dom)["sha256"]:
        raise RuntimeError(f"{cp.screen_ids} is not the {dom} screen role")
    from rse.rchain import bench as BE
    pats = (TACO_ID, LCB_ID) if dom == "code" else (BE.AIME_ID,)
    return RchainGuard(forbidden_roles(dom, screen, is_mock(cfg)), patterns=pats)


def guard_selfcheck(ws, tools_by_arm: dict, guard, gd: Path, cfg: dict) -> dict:
    """Every id tool and chat tool must refuse 2 ids of G_1, 2 of the final role and 2 synthetic sealed-style ids;
    the first screen id must pass (positive control); every sealed hash of the item manifest is a forbidden hash of
    the live guard; and the isolation canary next to the held-out role files is unreadable from the editor sandbox."""
    from rse.guard import selfcheck, synthetic_probes
    from rse.rchain import roles as RR
    cp = chain_paths(cfg)
    dom = json.loads(Path(cp.lock).read_text())["core"]["domain"]
    screen = sorted(json.loads(Path(cp.screen_ids).read_text()))
    probes = {"fold:G_1": sorted(RR.fold(dom, 1)["ids"])[:2], "final": sorted(RR.final(dom)["ids"])[:2],
              "synthetic": synthetic_probes(guard, 2)}
    rep = selfcheck(ws, tools_by_arm, guard, probes, screen[0])
    rep["sealed_hash_membership"] = sealed_membership(guard, dom)
    rep["pass"] = bool(rep["pass"] and rep["sealed_hash_membership"]["ok"])
    rep["ts"] = time.strftime("%F %T")
    (Path(gd) / "rse_guard_check.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    if not rep["pass"]:
        bad = [r for r in rep["rows"] if not r["refused"]][:5]
        raise RuntimeError(f"rchain access guard self-check failed ({gd}/rse_guard_check.json): {bad} "
                           f"control={rep['positive_control']} sealed={rep['sealed_hash_membership']}")
    from rse import isolation as ISO
    from rse import items as IT
    cpath = IT.canary_path()
    if not cpath.exists():
        if not is_mock(cfg):
            raise RuntimeError(f"rchain isolation probe: no canary at {cpath} (python -I rse/cli.py export-items "
                               "writes it)")
        rep["isolation"] = {"pass": None, "skipped": f"mock launch without a canary at {cpath}"}
        return rep
    iso = ISO.editor_probe(dict(tools_by_arm), Path(gd), cpath)
    if not iso["pass"]:
        raise RuntimeError(f"rchain isolation probe failed ({gd}/rse_isolation_check.json): "
                           f"{ {a: v.get('leaks') or v.get('error') for a, v in iso['arms'].items()} }")
    rep["isolation"] = {"pass": True, "file": str(Path(gd) / "rse_isolation_check.json")}
    return rep


def sealed_membership(guard, domain: str) -> dict:
    if domain == "math":
        from rse.guard import sealed_membership as SM
        return SM(guard, json.loads(C.MANIFEST.read_text()))
    lcb = json.loads((C.DATA / "sets_lcb.json").read_text())
    hs = list(lcb["forbidden_id_sha256"]["L_T"])
    missing = sum(1 for h in hs if guard.by_hash.get(h) != "L_T")
    return {"ok": bool(hs) and missing == 0, "n_hashes": len(hs), "missing_from_guard": missing, "role": "L_T"}


# ---------------------------------------------------------------- threads / allocation
def assign_arms(cfg: dict, threads: int, n_rep: int) -> dict[int, str]:
    a = arms(cfg)[0]
    return {th: a for th in range(int(threads))}


def editor_seed(cfg: dict, base: int, th: int) -> int:
    return int(base) + C.EDITOR_SEED_OFFSET[STAGE] + 1000 * generation(cfg) + int(th)


def allocation(cfg: dict, assign: dict, base_seed: int) -> dict:
    """The fixed allocation of the launch (written before any session runs; rse.collect verifies it): thread ->
    candidate name (CA_tNN / CR_tNN), arm, editor seed, matched-random partner (CAR_tNN / CRR_tNN). Hashed."""
    threads, pairs = {}, {}
    for th, arm in sorted(assign.items()):
        name = C.cand_name(STAGE, arm, th)
        rnd = C.random_name(name)
        threads[str(th)] = {"name": name, "arm": arm, "seed": editor_seed(cfg, base_seed, th), "random_partner": rnd}
        if rnd:
            if rnd in pairs.values():
                raise RuntimeError(f"rchain allocation: random partner {rnd} assigned twice")
            pairs[name] = rnd
    names = [t["name"] for t in threads.values()]
    if len(set(names)) != len(names):
        raise RuntimeError("rchain allocation: duplicate candidate names")
    body = {"stage": STAGE, "arms": arms(cfg), "iteration": "rchain", "generation": generation(cfg),
            "threads": threads, "pairs": pairs, "binding": dict(rcfg(cfg).get("binding") or {})}
    body["sha256"] = _sha(body)
    return body


def write_allocation(gd: Path, cfg: dict, assign: dict, base_seed: int) -> dict:
    """gen_00/rse_allocation.json, once per launch; a resumed launch must reproduce it exactly."""
    rec = allocation(cfg, assign, base_seed)
    p = Path(gd) / "rse_allocation.json"
    with _LOCK:
        if p.exists():
            old = json.loads(p.read_text())
            if old.get("sha256") != rec["sha256"]:
                raise RuntimeError(f"{p}: this launch's allocation differs from the recorded one (generation / arm / "
                                   "threads / seeds / binding changed on resume)")
            return old
        Path(gd).mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(dict(rec, created=time.strftime("%F %T")), indent=1))
        os.replace(tmp, p)
    return rec


# ---------------------------------------------------------------- prompts
RCHAIN_WHO_TAIL = ("after the session your candidates are probed, the best three are gated on fresh held-out problems "
                   "and an accepted edit is merged into YOUR weights: the merged model is the editor of the next "
                   "generation")
RCHAIN_BUDGET_OLD = "there is no api.evaluate and no score of any candidate during your session."
RCHAIN_BUDGET_NEW = ("there is no api.evaluate; the only readout of an edit during your session is api.probe(lora) "
                     "inside run_python (at most {k} distinct edits per session; see Scoring below).")
RCHAIN_SCORING = (
    "Scoring and acceptance (rchain, generation {g}): the objective is accuracy within the fixed budget of {cap:,} "
    "output tokens (thinking on); an answer counts only if the model finishes naturally within the budget and its "
    "final answer is right, so a truncated answer is a failure. {probe_sentence}After the session each usable "
    "candidate (it builds, is not empty, stays within rank {rank} per module and ||dW||/||W|| <= {tau} per module, and "
    "passes a degeneracy check on simple prompts) is ranked by its probe dC ({rank_probe}){length_sentence}"
    "{seeds_sentence} The best {top} go to a gate on {fold} fresh "
    "held-out problems you never see{random_clause}: on the problems the "
    "current model does not always solve, {nc} sampled answers per problem against {nr} of the current model with the "
    "same seeds; on the problems it already solves, a check that the edit loses at most {vm:g} points. The best gated "
    "candidate is accepted when its gain on the unsolved problems is positive and its one-sided {hl:.0%} lower bound is "
    "above 0, and its one-sided {vl:.0%} lower bound on the solved problems is above -{vm:g} points; the accepted edit "
    "is merged into the weights and the merged model writes the next generation (no acceptance: the next generation "
    "starts from the same model). A candidate that fails to build, exceeds the limits or degenerates counts as no "
    "change.{gate_all_sentence}")
RANDOM_CLAUSE_ON = ", each next to a random edit of the same modules and size"
GATE_ALL_SENTENCE = (" In this generation every other usable candidate is also scored on the gate problems for "
                     "analysis only; only the best {top} by probe can be accepted.")


PROBE_ON_SENTENCE = (
    "During the session api.probe(lora) (in run_python) serves a LoRA on the current model and answers a fixed set of "
    "{pn} of your screen problems ({ps} samples each, the same seeds as the current model's cached answers) and returns "
    "only aggregate changes in points (with their standard errors) and the change of the mean generated length: use "
    "it to "
    "check the direction of an edit before you submit it. ")
PROBE_OFF_SENTENCE = ("There is no readout of any edit during this session (no probe tool): write and submit your edit "
                      "without one. ")
RANK_PROBE_ON = ("the probe of exactly the submitted edit; a candidate that was never probed is probed once after the "
                 "session")
RANK_PROBE_OFF = "every submitted edit is probed once by the script after the session"
LENGTH_ON = "; a candidate whose probe mean generated length grows by more than {lmax:,} tokens is filtered out."
LENGTH_OFF = "."
SEEDS_ON = (" Scripted seed edits (built by a script, reported separately from yours) may be ranked next to your "
            "candidates, but at least one of the {top} gated candidates is always written by a session.")


def scoring_text(cfg: dict) -> str:
    from rse.rchain import config as RC
    from rse.rchain import seeds as SD
    sw = switches(cfg)
    pon = sw.get("probe", "on") != "off"
    return RCHAIN_SCORING.format(g=generation(cfg), cap=RC.CAP, rank=RC.RANK_CAP,
                                 probe_sentence=(PROBE_ON_SENTENCE.format(pn=RC.PROBE_N, ps=RC.PROBE_SAMPLES) if pon
                                                 else PROBE_OFF_SENTENCE),
                                 rank_probe=RANK_PROBE_ON if pon else RANK_PROBE_OFF,
                                 length_sentence=(LENGTH_ON.format(lmax=RC.LENGTH_INCREASE_MAX_TOKENS)
                                                  if sw.get("length_filter") == "on" else LENGTH_OFF),
                                 seeds_sentence=(SEEDS_ON.format(top=RC.TOP_GATE)
                                                 if SD.enabled(sw.get("seeds", "off"), generation(cfg)) else ""),
                                 random_clause=RANDOM_CLAUSE_ON if sw.get("gate_randoms") == "on" else "",
                                 gate_all_sentence=(GATE_ALL_SENTENCE.format(top=RC.TOP_GATE)
                                                    if RC.gate_all(sw, generation(cfg)) else ""),
                                 tau=RC.TAU, top=RC.TOP_GATE, fold=RC.FOLD_N, nc=RC.GATE_COUNTS["cand"],
                                 nr=RC.GATE_COUNTS["ref"], vm=abs(RC.ACCEPT_V_MARGIN), hl=RC.ACCEPT_H_LEVEL,
                                 vl=RC.ACCEPT_V_LEVEL)


def rewrite_system(text: str, cfg: dict) -> str:
    from rsicore.config import stage_decoding

    from lora_code.fw01_hooks import RP_SCORING, RP_WHO, must_replace
    from rse.rchain import config as RC
    gd = stage_decoding(cfg, "gate") or {}
    old_scoring = RP_SCORING.format(n=int(gd.get("n") or 1), max_tokens=int(gd.get("max_tokens") or 16384))
    text = must_replace(text, old_scoring, scoring_text(cfg))
    if probe_on(cfg):
        text = must_replace(text, RCHAIN_BUDGET_OLD, RCHAIN_BUDGET_NEW.format(k=RC.PROBE_MAX_PER_SESSION))
    tail = RP_WHO.split("; ", 1)[1]
    return must_replace(text, tail, RCHAIN_WHO_TAIL)


def _deferred_start() -> bool:
    """A fork arm pre-warmed while the previous arm's filter holds the probe GPUs (rse.rchain.fork sets it)."""
    return os.environ.get("RSE_RCHAIN_PROBE_DEFERRED") == "1"


def before_proposals(cfg: dict) -> dict:
    """The barrier of the session phase: the editor side is warm (replicas + tool copies); wait until the probe
    service is ready too (probe on), then record sessions/barrier.json. Proposals start after this returns."""
    import time
    gp = gen_paths(cfg)
    t0 = time.strftime("%FT%TZ", time.gmtime())
    rec = {"editor_side_ready": t0, "probe": probe_on(cfg)}
    if probe_on(cfg):
        from rse.rchain import sessions as SE
        rec.update(SE.wait_ready(gp, is_mock(cfg)))
    rec["proposals_start"] = time.strftime("%FT%TZ", time.gmtime())
    p = Path(gp.sessions) / "barrier.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))
    return rec


def experience_text(cfg: dict, arm: str) -> str:
    return _path(rcfg(cfg)["experience"][arm]).read_text()


def system_for(sysmsg: str, cfg: dict, arm: str) -> str:
    from rse.note import PROMPT_SECTION
    parts = [rewrite_system(sysmsg, cfg), PROMPT_SECTION.format(target=C.NOTE_TOKENS_TARGET, max_tokens=C.NOTE_TOKENS_MAX)]
    exp = experience_text(cfg, arm)
    if exp.strip():
        parts.append(exp)
    return "\n\n".join(parts)


# ---------------------------------------------------------------- tools
def probe_dir(cfg: dict) -> Path:
    return _path(rcfg(cfg)["probe_dir"])


def register_probe(api, ws, cfg: dict, tag, ctx) -> int | None:
    """api.probe on one exploration ToolAPI (the session's thread from its cid / tag)."""
    from rse.rchain import probe as PR
    th = PR.thread_of((ctx or {}).get("cid")) if ctx else None
    if th is None:
        th = PR.thread_of(tag)
    if th is None:
        return None
    if not probe_on(cfg):
        return None
    doc = PR.probe_doc(switches(cfg).get("length_filter") == "on")
    api.register("probe", PR.make_tool(ws, probe_dir(cfg), th, bool(getattr(ws, "mock", False)),
                                       length_filter=switches(cfg).get("length_filter") == "on"), doc=doc)
    return th


def chat_tools_for(ws, cfg: dict, arm: str, guard, default_tools):
    """The arm's chat tools: run_python on the exploration api (+ api.probe), read_record and search_history over the
    arm's history directory (shown as generation 0). Always behind the guard."""
    from rse.guard import GuardedChatTools
    _MOCK_STATE["probe_on"] = probe_on(cfg)          # the mock editor (mock_policy has no cfg) probes only when on
    if default_tools is None:
        return None
    from rsicore.chat_tools import ChatTools, chat_tools_kwargs
    from rsicore.editor import editor_settings

    from lora_code.tools import explore_doc, explore_persistent, search_history
    from rse.rchain import probe as PR
    s = editor_settings(cfg)
    gpu, secs = bool(s["explore"].get("gpu_tools")), float(s["explore"].get("gpu_seconds") or 0)
    persistent = explore_persistent(cfg)
    hist = search_history({0: _path(rcfg(cfg)["history_dir"][arm])})

    def factory(tag, ctx):
        made = ws.explore_api(tag, gpu_tools=gpu, gpu_seconds=secs, persistent=persistent)
        register_probe(made[0], ws, cfg, tag, ctx)
        return made

    def on_begin(ctx):
        ws.begin_attempt((ctx or {}).get("cid"))
    doc = explore_doc(ws, gpu, secs)
    if probe_on(cfg):
        doc += "\n" + PR.probe_doc(switches(cfg).get("length_filter") == "on").replace("probe(lora)", "api.probe(lora)", 1)
    ct = ChatTools(factory, run_python_doc=doc, history=hist, read_record=True, on_begin=on_begin,
                   **chat_tools_kwargs(cfg))
    return GuardedChatTools(ct, guard)


# ---------------------------------------------------------------- mock editor
PROBE_MOCK_CODE = """try:
    base = api.load_edit('mock_final')['lora']
except Exception:
    mods = [m['module'] for m in api.modules(leaf='down_proj')][:3]
    s = api.svd(mods[1], k=4)
    base = api.scale_singular(api.new_lora()['lora'], mods[1], s['handle'], [0], [0.95])['lora']
lo = base if {last} else api.scale(base, {scale})['lora']
print('probe', api.probe(lo))
"""


_MOCK_STATE = {"probe_on": True}


def mock_probes(th: int) -> int:
    """Mock only: thread th probes th % 4 times (thread 0 never: its candidate gets the script probe); never when the
    launch's probe switch is off."""
    if not _MOCK_STATE.get("probe_on", True):
        return 0
    return int(th) % 4


def mock_policy(policy, th: int, arm: str):
    """rse.hooks.mock_policy (construction note, load_edit flow, consistency flag) plus th % 4 probe calls before the
    final program; the last probe is of the unscaled saved edit (threads that submit load_edit('mock_final') thereby
    probe their exact submission, the others are probed by the script)."""
    from rse import hooks as RH
    inner = RH.mock_policy(policy, th, arm)
    if inner is None:
        return None
    n = mock_probes(th)
    state = {"probes": 0}

    def wrapped(messages):
        out = inner(messages)
        if isinstance(out, str) and "def main" in out and state["probes"] < n:
            k = state["probes"]
            state["probes"] += 1
            last = k == n - 1
            code = PROBE_MOCK_CODE.format(last=bool(last), scale=round(0.9 - 0.1 * k, 3))
            return {"content": "", "tool_calls": [{"name": "run_python", "arguments": {"code": code}}]}
        return out
    for k in ("diagnosis", "thread", "editor", "inner"):
        if hasattr(inner, k):
            setattr(wrapped, k, getattr(inner, k))
    return wrapped


# ---------------------------------------------------------------- build / session record / baseline
def after_build(gd: Path, cid: str, th: int, arm: str, program: str, art, err):
    from rse import hooks as RH
    return RH.after_build(gd, cid, th, arm, program, art, err)


def write_session(gd: Path, cfg: dict, assign: dict, seeds: dict, replicas: dict) -> None:
    rec = {"stage": STAGE, "arms": arms(cfg), "iteration": "rchain", "generation": generation(cfg),
           "chain_dir": str(rcfg(cfg).get("chain_dir")), "probe_dir": str(rcfg(cfg).get("probe_dir")),
           "fork_arm": fork_arm(cfg), "switches": switches(cfg),
           "gdn_prefill_backend": os.environ.get(C.GDN_BACKEND_ENV),
           "s_answer_cap": ((cfg.get("decoding") or {}).get("screen") or {}).get("max_tokens"),
           "threads": {str(t): {"arm": a, "seed": seeds.get(t), "replica": replicas.get(t)}
                       for t, a in sorted(assign.items())},
           "experience_sha256": {a: hashlib.sha256(experience_text(cfg, a).encode()).hexdigest() for a in arms(cfg)}}
    with _LOCK:
        (Path(gd) / "rse_session.json").write_text(json.dumps(rec, indent=1))


def adopt_baseline(run) -> bool:
    """rchain never adopts an earlier launch's screen answers (each generation's model is new)."""
    return False
