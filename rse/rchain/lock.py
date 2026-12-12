"""rchain locks (spec section 4) and prepare (step 00).

Chain lock R/run_lock.json (rse.runlock; core never changes): iteration 'rchain', domain, model, model_path (M_0
resolved; mock 'mock:<model>'), model_fingerprint, mock, backend, tokenizer_sha256, rchain_config, cap, concurrency
{"32768": c} + concurrency_source, roles {screen, folds, n_folds, final}, fold_manifest_sha256, history_mode, arm,
view_sha256, sessions_config_sha256, k_sessions, max_gens, seeds (RSE_RCHAIN_SEEDS: off | gen1 | all), switches (the
method switches of rse.rchain.config.SWITCHES: probe, experience, length_filter, seeds, prior, baseline). Added once:
rchain_serving_plan.

Generation lock gens/gNN/run_lock.json core: iteration 'rchain_gen', domain, generation, chain_core_sha, model_path
(M_g), model_fingerprint (M_g), parent_generation, mock, backend, tokenizer_sha256, cap, concurrency, sets {S, E},
switches (the chain's). Added once each: guard_calibration and runtime (rse.degen / the scorers), rchain_frozen,
rchain_seeds, rchain_filter, rchain_gate_layout, lcb_serving_plan (code: the chain's plan, so rse.lcb.score's card
check runs on rchain stages; impl audit finding 11).

Arm lock gens/gNN/arms/<A>/run_lock.json (rse.rchain.fork): the generation core with arm A, its effective switches and
the generation lock's core sha; guard_calibration / rchain_frozen / lcb_serving_plan copied from the generation lock. rse.i2.score.run's RL.verify(mock, backend, guard_calibration) works on it unchanged.

prepare (CPU): sets verified, fold manifest re-derived (math) or verified (code), fold items verified (real), item
files checked, roles written, the session data view built (rse.rchain.views, Part C), the chain lock created, the
serving plan recorded, chain.json initialised. --dry-run: every check, nothing written.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from rse import config as C
from rse.b32 import common as CM
from rse.rchain import config as K


def _tokenizer_sha(mock: bool):
    from rse.b32 import lock as BL
    return BL.tokenizer_sha(mock)


def m0_path(mock: bool) -> str:
    if mock:
        return f"mock:{C.MODEL}"
    from rsicore.config import resolve_model
    return str(Path(resolve_model(str(C.MODEL))).resolve())


def fingerprint(model_path: str, mock: bool) -> str:
    from fw01 import gen as G
    if mock:
        return G.model_fingerprint(model_path, True)
    return G.model_fingerprint(Path(model_path), False)


def sessions_config_sha(mock: bool) -> str | None:
    p = K.SESSIONS_CONFIG
    if not p.exists():
        if mock:
            return None
        raise SystemExit(f"rse.rchain: {p} missing (the rchain session config)")
    return CM.sha_file(p)


def roles_core(domain: str, mock: bool) -> dict:
    from rse.rchain import roles as RR
    s = RR.screen(domain)
    n = RR.n_folds(domain, mock)
    folds = []
    for k in range(1, n + 1):
        f = RR.fold(domain, k)
        folds.append({"name": f"G_{k}", "role": f["role"], "n": f["n"], "sha256": f["sha256"]})
    fi = RR.final(domain)
    return {"screen": {"role": s["role"], "n": s["n"], "sha256": s["sha256"]}, "folds": folds, "n_folds": n,
            "final": {"role": fi["role"], "n": fi["n"], "sha256": fi["sha256"]}}


class _Dom:
    def __init__(self, name):
        self.name = name


def serving(domain: str, mock: bool, total_gib=None) -> tuple[dict, str, dict]:
    """({"32768": c}, source, serving plan record) from rse.b32.config.concurrency_for and b32's card check."""
    from rse.b32 import config as BK
    from rse.b32 import lock as BL
    conc, src, _ = BK.concurrency_for(domain)
    plan = BL.serving_plan(_Dom(domain), total_gib, mock)
    return {str(K.CAP): int(conc[str(K.CAP)])}, src, plan


def chain_core(cp, domain: str, mock: bool, *, view_sha: str | None, total_gib=None) -> tuple[dict, dict]:
    from rse.rchain import mock as MK
    from rse.rchain import roles as RR
    mp = m0_path(mock)
    hm, arm = K.history_mode()
    conc, src, plan = serving(domain, mock, total_gib)
    core = {"iteration": K.ITERATION, "domain": domain, "model": C.MODEL, "model_path": mp,
            "model_fingerprint": fingerprint(mp, mock), "mock": bool(mock), "backend": C.gdn_backend(),
            "tokenizer_sha256": _tokenizer_sha(mock), "rchain_config": K.config_digest(domain), "cap": K.CAP,
            "concurrency": conc, "concurrency_source": src, "roles": roles_core(domain, mock),
            "fold_manifest_sha256": RR.fold_manifest_sha(domain), "history_mode": hm, "arm": arm,
            "view_sha256": view_sha, "sessions_config_sha256": sessions_config_sha(mock),
            "k_sessions": K.K_SESSIONS, "max_gens": MK.max_gens(mock), "seeds": K.seeds_mode(),
            "switches": K.switches()}
    return core, plan


def chain_switches(cp) -> dict:
    """The chain lock's switches (a chain locked before the switches existed: its seeds / history mode, the rest at
    their defaults)."""
    from rse import runlock as RL
    core = RL.load(cp.root)["core"]
    sw = {k: d for k, (_, _, d) in K.SWITCHES.items()}
    if core.get("seeds"):
        sw["seeds"] = core["seeds"]
    if core.get("history_mode"):
        sw["experience"] = "notes" if core["history_mode"] == "attr" else "raw"
    sw.update(core.get("switches") or {})
    return sw


def effective_switches(cp, gp) -> dict:
    """The switches of one generation (or fork arm): the chain's, overridden by the arm lock's 'switches'."""
    from rse import runlock as RL
    sw = chain_switches(cp)
    if getattr(gp, "arm", None) and Path(gp.lock).exists():
        sw.update(RL.load(gp.root)["core"].get("switches") or {})
    return sw


def create_chain(cp, domain: str, mock: bool, *, view_sha: str | None = None, total_gib=None) -> dict:
    from rse import runlock as RL
    core, plan = chain_core(cp, domain, mock, view_sha=view_sha, total_gib=total_gib)
    lk = RL.create(cp.root, core)
    if "rchain_serving_plan" not in RL.load(cp.root):
        RL.add(cp.root, "rchain_serving_plan", plan)
    return RL.load(cp.root)


def verify_chain(cp, mock: bool, domain: str | None = None) -> dict:
    """The chain lock of every rchain step: iteration, domain, mock mode, config digest, backend."""
    from rse import runlock as RL
    if not cp.lock.exists():
        raise SystemExit(f"rse.rchain: {cp.lock} missing: run scripts/rse/rchain_00_prepare.sh first")
    lk = RL.load(cp.root)
    core = lk["core"]
    if core.get("iteration") != K.ITERATION:
        raise SystemExit(f"rse.rchain: {cp.root} is not an rchain chain dir (iteration {core.get('iteration')!r})")
    dom = domain or cp.domain or core.get("domain")
    if core.get("domain") != dom:
        raise SystemExit(f"rse.rchain: {cp.root} is a chain of domain {core.get('domain')!r}, not {dom!r}")
    if bool(core.get("mock")) != bool(mock):
        raise SystemExit(f"rse.rchain: {cp.root} has core mock {core.get('mock')!r}, this step mock {bool(mock)!r}")
    want = {"rchain_config": K.config_digest(dom), "backend": C.gdn_backend()}
    return RL.verify(cp.root, **want)


def gen_core(cp, g: int, model_path: str, mock: bool) -> dict:
    from rse.rchain import roles as RR
    ch = verify_chain(cp, mock)
    core = ch["core"]
    dom = core["domain"]
    s = RR.screen(dom)
    e = RR.fold(dom, g)
    return {"iteration": K.GEN_ITERATION, "domain": dom, "generation": int(g), "chain_core_sha": ch["core_sha"],
            "model_path": str(model_path), "model_fingerprint": fingerprint(str(model_path), mock),
            "parent_generation": None if int(g) == 1 else int(g) - 1, "mock": bool(mock), "backend": C.gdn_backend(),
            "tokenizer_sha256": core.get("tokenizer_sha256"), "cap": K.CAP, "concurrency": core["concurrency"],
            "sets": {"S": {"role": s["role"], "n": s["n"], "sha256": s["sha256"]},
                     "E": {"role": e["role"], "n": e["n"], "sha256": e["sha256"]}},
            "switches": chain_switches(cp)}


def bind_lcb_plan(cp, run_root) -> None:
    """Code: the chain's serving plan as 'lcb_serving_plan' of a gen / final / arm run dir (rse.lcb.score's card check
    reads that key; impl audit finding 11)."""
    from rse import runlock as RL
    ch = RL.load(cp.root)
    if ch["core"].get("domain") != "code" or not ch.get("rchain_serving_plan"):
        return
    if RL.load(Path(run_root)).get("lcb_serving_plan") is None:
        RL.add(Path(run_root), "lcb_serving_plan", ch["rchain_serving_plan"])


def create_gen(cp, g: int, model_path: str, mock: bool) -> dict:
    from rse import runlock as RL
    gp = cp.gen(g)
    gp.root.mkdir(parents=True, exist_ok=True)
    RL.create(gp.root, gen_core(cp, g, model_path, mock))
    bind_lcb_plan(cp, gp.root)
    return RL.load(gp.root)


ARM_COPIED = ("guard_calibration", "rchain_frozen", "lcb_serving_plan")


def create_arm(cp, gp_arm, switches: dict, mock: bool) -> dict:
    """The arm lock of a fork arm (module doc). The generation lock must hold its guard calibration and frozen record."""
    from rse import runlock as RL
    gen_root = gp_arm.gen_root
    gl = RL.load(gen_root)
    for k in ("guard_calibration", "rchain_frozen"):
        if not gl.get(k):
            raise SystemExit(f"rse.rchain: the generation lock {gen_root} has no {k}: run the shared steps first")
    core = dict(gl["core"], arm=gp_arm.arm, switches=dict(chain_switches(cp), **K.check_switches(
        switches, K.ARM_SWITCHES)), gen_core_sha=gl["core_sha"])
    Path(gp_arm.root).mkdir(parents=True, exist_ok=True)
    RL.create(gp_arm.root, core)
    have = RL.load(gp_arm.root)
    for k in ARM_COPIED:
        if gl.get(k) is not None and have.get(k) is None:
            RL.add(gp_arm.root, k, gl[k])
    return RL.load(gp_arm.root)


def verify_gen(gp, mock: bool, **added) -> dict:
    from rse import runlock as RL
    lk = RL.load(gp.root)
    core = lk["core"]
    if core.get("iteration") != K.GEN_ITERATION or int(core.get("generation") or -1) != gp.g:
        raise SystemExit(f"rse.rchain: {gp.root} is not the run dir of generation {gp.g}")
    if bool(core.get("mock")) != bool(mock):
        raise SystemExit(f"rse.rchain: {gp.root} has core mock {core.get('mock')!r}, this step mock {bool(mock)!r}")
    chain_root = gp.chain_root
    from rse import runlock as RL2
    ch = RL2.load(chain_root)
    if core.get("chain_core_sha") != ch["core_sha"]:
        raise SystemExit(f"rse.rchain: {gp.root} belongs to another chain (chain_core_sha differs)")
    if getattr(gp, "arm", None):
        if core.get("arm") != gp.arm or core.get("gen_core_sha") != RL2.load(gp.gen_root)["core_sha"]:
            raise SystemExit(f"rse.rchain: {gp.root} is not the arm lock of arm {gp.arm} of this generation")
    return RL.verify(gp.root, backend=C.gdn_backend(), **added)


def concurrency(lk: dict) -> int:
    c = (lk["core"].get("concurrency") or {}).get(str(K.CAP))
    if c is None:
        raise SystemExit("rse.rchain: the lock has no concurrency for cap 32768")
    return int(c)


# ---------------------------------------------------------------- prepare
def _verify_sets(domain: str, mock: bool) -> dict:
    out = {}
    if domain == "math":
        from rse import sets as SE
        v = SE.verify_files()
        if not v["ok"]:
            raise SystemExit(f"rse.rchain prepare: rse/data/sets_v1.json role files do not verify: {v['problems']}")
        from rse.rchain import folds as F
        out["folds"] = {"manifest_sha256": F.manifest_sha(), "rederived": True,
                        "n_folds": F.verify_rederive()["n_folds"]}
    else:
        from rse.lcb import sets as LSE
        v = LSE.verify(rederive=not mock)
        if not v["ok"]:
            raise SystemExit(f"rse.rchain prepare: the LCB split does not verify: {v['problems']}")
        if not mock:
            from rse.taco import sets as TS
            tv = TS.verify(rederive=True)
            if not tv["ok"]:
                raise SystemExit(f"rse.rchain prepare: the T_S selection does not verify: {tv['problems'][:5]}")
            try:
                from rse.rchain import taco_folds as TF        # Part C
            except ImportError as e:
                raise SystemExit(f"rse.rchain prepare: rse.rchain.taco_folds is not importable ({e})") from None
            ver = getattr(TF, "verify", None)
            if ver is not None:
                out["folds"] = ver()
        from rse.rchain import roles as RR
        m = RR.code_folds_manifest()
        out.setdefault("folds", {"n_folds": m["n_folds"], "mock": bool(m.get("mock"))})
    return out


def _verify_fold_items(domain: str, mock: bool) -> dict | None:
    if domain == "math":
        from rse import items as IT
        from rse.rchain import folds as F
        if mock and not (IT.items_dir() / K.MATH_FOLD_ITEMS_MANIFEST).exists():
            return None
        return F.verify_items()
    if mock:
        return None
    from rse.rchain import taco_folds as TF
    fn = getattr(TF, "verify_items", None)
    return fn() if fn is not None else None


def write_roles(cp, domain: str, mock: bool) -> dict:
    from rse.rchain import roles as RR
    rc = roles_core(domain, mock)
    s = RR.screen(domain)
    if cp.screen_ids.exists():
        if json.loads(cp.screen_ids.read_text()) != s["ids"]:
            raise SystemExit(f"rse.rchain: {cp.screen_ids} holds another screen list")
    else:
        CM.dump(cp.screen_ids, s["ids"])
    CM.dump(cp.roles_record, rc)
    return rc


def _code_sandbox_check(mock: bool, screen_ids: list | None = None) -> dict | None:
    """Docker + image + a tests line for every T_S id where evallib's 'apps' sandbox looks (rse.rchain.views.
    code_sandbox_preflight; impl audit finding 2: prepare never called it before)."""
    if mock:
        return None
    if screen_ids is not None:
        from rse.rchain import views as VW
        return VW.code_sandbox_preflight(list(screen_ids), False)
    try:
        from evallib.graders import code as EC
    except ImportError as e:
        raise SystemExit(f"rse.rchain prepare: evallib's code grader is not importable ({e}): code sessions need "
                         "evallib's Docker sandbox for the in-launch screen") from None
    ok = getattr(EC, "docker_available", lambda: False)()
    if not ok:
        raise SystemExit("rse.rchain prepare: evallib's code sandbox (Docker) is not available on this node: code "
                         "sessions refused (the math chain has no such dependency)")
    return {"docker_available": True}


def prepare(cp, domain: str, mock: bool, dry_run: bool = False) -> dict:
    from rse.b32 import domain as BD
    from rse.rchain import mock as MK
    from rse.rchain import record as RC
    MK.refuse_outside_mock()
    out = {"domain": domain, "mock": bool(mock), "dry_run": bool(dry_run)}
    out["sets"] = _verify_sets(domain, mock)
    out["fold_items"] = _verify_fold_items(domain, mock)
    out["items"] = BD.get(domain).check_items(mock)
    if domain == "code":
        from rse.rchain import roles as RR
        out["code_sandbox"] = _code_sandbox_check(mock, RR.screen(domain)["ids"])
    total = None
    if not mock:
        from rse import note as N
        mp = m0_path(False)
        tok = N.tokenizer_fingerprint(Path(mp))
        if os.environ.get(C.TOKENIZER_SHA_ENV) != tok:
            raise SystemExit("rse.rchain prepare: RSE_TOKENIZER_SHA is not the checkpoint's tokenizer "
                             "(rchain_common.sh sets it)")
        from rse.cli import _location_problems
        from rse import items as IT
        paths = {"heldout_items": IT.heldout_dir(), "chain_dir": str(cp.root)}
        bad, _ = _location_problems(paths, mock)
        if bad:
            raise SystemExit("rse.rchain prepare: held-out material is readable by the sandbox:\n  - "
                             + "\n  - ".join(bad))
        from rse.lcb import config as L
        total = L.gpu_total_gib([int(x) for x in (os.environ.get("RSE_GPUS") or "").split(",") if x.strip()])
    conc, src, plan = serving(domain, mock, total)
    out["concurrency"] = conc
    out["concurrency_source"] = src
    sp = K.session_plan(total)
    out["session_plan"] = sp
    out["switches"] = K.switches()
    print(f"[rchain] {K.plan_text(sp)}", file=sys.stderr)
    print(f"[rchain] switches: {K.switches_text(out['switches'])}", file=sys.stderr)
    if sp["problems"] and not mock:
        raise SystemExit("rse.rchain prepare: the session memory plan is refused: " + "; ".join(sp["problems"]))
    rc = roles_core(domain, mock)
    out["roles"] = {"screen": rc["screen"]["n"], "n_folds": rc["n_folds"], "final": rc["final"]["n"]}
    if dry_run:
        print(f"[rchain] dry run: every prepare check passed ({domain}); no lock, roles or view written",
              file=sys.stderr)
        return out
    cp.root.mkdir(parents=True, exist_ok=True)
    write_roles(cp, domain, mock)
    from rse.rchain import roles as RR
    from rse.rchain import views as VW                       # Part C
    s = RR.screen(domain)
    if (cp.view / "manifest.json").exists():
        vm = VW.verify(cp.view)
    else:
        vm = VW.build(cp.root, domain, s, mock)
    if vm.get("ids_sha256") not in (None, s["sha256"]):
        raise SystemExit(f"rse.rchain prepare: the session view holds another id list than the screen role")
    lk = create_chain(cp, domain, mock, view_sha=vm.get("sha256"), total_gib=total)
    RC.init(cp, domain, lk["core_sha"])
    out.update(chain_lock=str(cp.lock), core_sha=lk["core_sha"], view_sha256=vm.get("sha256"),
               max_gens=lk["core"]["max_gens"], history_mode=lk["core"]["history_mode"],
               seeds=lk["core"].get("seeds"), chain_switches=lk["core"].get("switches"))
    print(f"[rchain] {domain}: chain lock {lk['core_sha']}, concurrency {conc} ({src}), screen {rc['screen']['n']}, "
          f"{rc['n_folds']} folds, final {rc['final']['n']}", file=sys.stderr)
    return out


# ---------------------------------------------------------------- CLI
def _cmd_prepare(a) -> int:
    from rse.rchain import cli as CL
    cp = CL.chain_paths(a)
    print(json.dumps(prepare(cp, a.domain, a.mock, dry_run=a.dry_run), indent=1, default=str))
    return 0


def _cmd_folds(a) -> int:
    from rse.rchain import folds as F
    if a.domain != "math":
        raise SystemExit("rse.rchain folds: the code folds are built by rse/rchain/cli.py taco-folds (Part C)")
    if a.write:
        d = F.write()
    elif a.check:
        d = F.verify_rederive()
    else:
        d = F.derive()
    print(json.dumps({"n_candidates": d["n_candidates"], "n_folds": d["n_folds"], "fold_n": d["fold_n"],
                      "sha256": {k: v[:16] for k, v in d["sha256"].items()}, "written": bool(a.write)}))
    return 0


def _cmd_export_fold_items(a) -> int:
    from rse.rchain import folds as F
    if a.domain != "math":
        raise SystemExit("rse.rchain export-fold-items: code fold items are exported by taco-folds export-items")
    rec = F.verify_items() if a.verify else F.export_items()
    print(json.dumps({k: rec[k] for k in ("file", "sha256", "n")}))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("prepare", help="chain lock, roles, session view (CPU)")
    CL.add_common(p)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=_cmd_prepare)
    p = sub.add_parser("folds", help="math gate folds manifest (laptop: --write)")
    CL.add_common(p, chain=False)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    p.set_defaults(func=_cmd_folds)
    p = sub.add_parser("export-fold-items", help="math fold items (CPU, streams the pool once)")
    CL.add_common(p, chain=False)
    p.add_argument("--verify", action="store_true")
    p.set_defaults(func=_cmd_export_fold_items)
