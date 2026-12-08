"""iter-0 / iter-1 switches inside Paper B's session launch (lora_code/run.py), active only with an `rse:` config block.

    rse:
      stage: smoke_history | history | smoke_main | main
      arms: [none] | [raw-native, attr]     # thread -> arm: balanced per replica, seeded (assign_arms)
      manifest: rse/data/sets_v1.json       # forbidden ids (access guard)
      history_dir: {raw-native: DIR, attr: DIR}   # what search_history / read_record read (rse.history)
      experience: {raw-native: FILE, attr: FILE}  # the arm's experience section of the system prompt
      adopt_baseline_from: RUN_DIR          # reuse M_0's S answers of an earlier launch (S answered once)

What it changes (the two editor arms differ ONLY in the experience section and in which directory the history tools
read; prompt, tools, rounds, token limits, decoding and the construction-note requirement are identical):
- the RP interface's scoring paragraph and its "best candidate is kept" sentence are replaced by iter-0's truthful
  wording (no acceptance in iter-0; strict readout at 64k, 2 samples, zero-adapter reference);
- every arm gets the construction-note section; the note is checked at submission (repair turn) and at build (a
  program without a valid note is a failed candidate); the note is frozen in gen_00/rse_notes.jsonl;
- the access guard wraps the workspace tools and the chat tools; a self-check runs before the first proposal;
- per-thread editor seeds rc.seed + EDITOR_SEED_OFFSET[stage] + thread (independent of other launches).
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
from pathlib import Path

from rse import config as C

_LOCK = threading.Lock()


def enabled(cfg: dict) -> bool:
    return bool((cfg or {}).get("rse"))


def rcfg(cfg: dict) -> dict:
    return dict((cfg or {}).get("rse") or {})


def stage(cfg: dict) -> str:
    s = rcfg(cfg).get("stage")
    if s not in C.EDITOR_SEED_OFFSET:
        raise ValueError(f"rse.stage must be one of {sorted(C.EDITOR_SEED_OFFSET)}, got {s!r}")
    return s


def arms(cfg: dict) -> list[str]:
    a = list(rcfg(cfg).get("arms") or ["none"])
    for x in a:
        if x not in ("none",) + C.MAIN_ARMS:
            raise ValueError(f"rse.arms: unknown arm {x!r}")
    return a


def _path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else C.REPO / p


def config_checks(cfg: dict) -> list[str]:
    if not enabled(cfg):
        return []
    out = []
    try:
        st, ar = stage(cfg), arms(cfg)
    except ValueError as e:
        return [str(e)]
    fw = (cfg.get("fw01") or {})
    if not fw.get("sessions_only"):
        out.append("rse needs fw01.sessions_only: true (candidates are scored offline)")
    if str(fw.get("interface") or "") != "rp":
        out.append("rse needs fw01.interface: rp")
    if st.endswith("main") and sorted(ar) != sorted(C.MAIN_ARMS):
        out.append(f"rse.stage {st} needs arms {list(C.MAIN_ARMS)}")
    if st.endswith("history") and ar != ["none"]:
        out.append(f"rse.stage {st} needs arms [none]")
    for a in ar:
        if a == "none":
            continue
        for key in ("history_dir", "experience"):
            v = (rcfg(cfg).get(key) or {}).get(a)
            if not v or not _path(v).exists():
                out.append(f"rse.{key}.{a} missing or not found ({v})")
    dec = cfg.get("decoding") or {}
    for k in ("screen", "gate"):                    # iter-1 C4: the editor's S diagnostics at 64k, as the readout
        mt = (dec.get(k) or {}).get("max_tokens")
        if int(mt or 0) != C.S_ANSWER_CAP:
            out.append(f"rse (iter-1 C4) needs decoding.{k}.max_tokens {C.S_ANSWER_CAP} (got {mt})")
    m = rcfg(cfg).get("manifest") or str(C.MANIFEST)
    if not _path(m).exists():
        out.append(f"rse.manifest {m} not found")
    out += data_view_checks(cfg)
    b = rcfg(cfg).get("binding") or {}
    for k in C.BINDING_KEYS.get(st, ()):         # iter-1: the launch is bound to the run lock / calibration / inputs
        if not b.get(k):
            out.append(f"rse.binding.{k} missing (scripts/rse pass the run lock, guard calibration, reference and "
                       "experience digests this launch depends on)")
    if st.endswith("main") and not out:
        out += launch_input_checks(cfg)
    return out


def launch_input_checks(cfg: dict) -> list[str]:
    """Audit round 2 B6, at the session entry of a main launch: the text files and history directories this launch
    will actually read are the published inputs of a publication whose whole chain (run lock -> calibration -> score
    completion -> gate -> reference -> publication) verifies now, and the launch binding names exactly that chain."""
    from rse import chain as CH
    from rse import publish as PB
    from rse import runlock as RL
    exp = rcfg(cfg).get("experience") or {}
    hd = rcfg(cfg).get("history_dir") or {}
    cards = {_path(v).resolve().parent.parent for v in exp.values()}
    if len(cards) != 1:
        return [f"rse.experience files come from several publications: {sorted(map(str, cards))}"]
    card_dir = cards.pop()
    try:
        rec = json.loads((card_dir / PB.RECORD).read_text())
    except OSError as e:
        return [f"no publication record at {card_dir} ({e})"]
    run_dir = RL.find_out(card_dir)
    if run_dir is None:
        return [f"no run lock above {card_dir}"]
    r = CH.verify(run_dir, CH.run_path(run_dir, rec.get("score_dir")), rec.get("eval_set") or "", card_dir,
                  binding=dict(rcfg(cfg).get("binding") or {}),
                  arm_inputs={a: (_path(exp[a]), _path(hd.get(a) or "")) for a in exp})
    return [f"launch inputs: {x}" for x in r["problems"]]


def data_view_checks(cfg: dict) -> list[str]:
    """Audit round 2 B2: an rse launch reads S (baseline answers, training examples, screen) ONLY through the verified
    S view of rse/items.py (RSI_DATA_VIEW, set by scripts/rse for the launch): the view's files are exactly the export's
    (hash check, no pool read), its S role id hash is this manifest's, and the screen ids file is the S role."""
    from rse import items as IT
    from rse import sets as SE
    view = os.environ.get(IT.VIEW_ENV)
    if not view:
        return [f"rse launches read S through the verified S view only: {IT.VIEW_ENV} is not set (scripts/rse set it "
                "to <items>/s_view; the shared pool, which holds the sealed problems, is never read by a session)"]
    try:
        man = IT.verify_view(Path(view))
        m = _path(rcfg(cfg).get("manifest") or C.MANIFEST)
        d = SE.load(m)
        if (man.get("roles") or {}).get("S", {}).get("ids_sha256") != d["sha256"]["S"]:
            return [f"{IT.VIEW_ENV}={view}: its S rows are not the S role of {m.name}"]
        sf = (cfg.get("fw01") or {}).get("screen_ids_file")
        if not sf or SE.sha(json.loads(_path(sf).read_text())) != d["sha256"]["S"]:
            return [f"fw01.screen_ids_file {sf} is not the S role of {m.name}"]
    except SystemExit as e:
        return [str(e)]
    return []


# ---------------------------------------------------------------- threads
def assign_arms(cfg: dict, threads: int, n_rep: int) -> dict[int, str]:
    """Balanced and interleaved: every replica's threads alternate arms (so each GPU serves both arms in the same
    time block), totals exactly threads / len(arms) per arm, the order within a replica shuffled with a fixed seed."""
    ar = arms(cfg)
    if len(ar) == 1:
        return {th: ar[0] for th in range(threads)}
    if threads % len(ar):
        raise ValueError(f"rse: {threads} threads cannot be split evenly over arms {ar}")
    n_rep = max(1, int(n_rep))
    by_rep = {}
    for th in range(threads):
        by_rep.setdefault(th % n_rep, []).append(th)
    out, k = {}, 0
    rng = random.Random(f"{C.SET_SEED}:arms:{stage(cfg)}")
    for r in sorted(by_rep):
        labels = [ar[(k + i) % len(ar)] for i in range(len(by_rep[r]))]
        k += len(by_rep[r])
        rng.shuffle(labels)
        for th, lab in zip(by_rep[r], labels):
            out[th] = lab
    # exact totals (a replica with an odd thread count can tip the balance): repair deterministically
    want = threads // len(ar)
    for a in ar:
        while sum(1 for v in out.values() if v == a) > want:
            other = min(ar, key=lambda x: sum(1 for v in out.values() if v == x))
            th = max(t for t, v in out.items() if v == a)
            out[th] = other
    return out


def editor_seed(cfg: dict, base: int, th: int) -> int:
    return int(base) + C.EDITOR_SEED_OFFSET[stage(cfg)] + int(th)


def allocation(cfg: dict, assign: dict, base_seed: int) -> dict:
    """The fixed allocation of a launch (iter-1 decision: written before any session runs): thread -> candidate name,
    arm, editor seed and the 1:1 matched-random partner name (history and attr candidates). Hashed."""
    import hashlib
    st = stage(cfg)
    threads, pairs = {}, {}
    for th, arm in sorted(assign.items()):
        name = C.cand_name(st, arm, th)
        rnd = C.random_name(name)
        threads[str(th)] = {"name": name, "arm": arm, "seed": editor_seed(cfg, base_seed, th), "random_partner": rnd}
        if rnd:
            if rnd in pairs.values():
                raise RuntimeError(f"rse allocation: random partner {rnd} assigned twice")
            pairs[name] = rnd
    names = [t["name"] for t in threads.values()]
    if len(set(names)) != len(names):
        raise RuntimeError("rse allocation: duplicate candidate names")
    body = {"stage": st, "arms": arms(cfg), "iteration": "iter-1", "threads": threads, "pairs": pairs,
            "binding": dict(rcfg(cfg).get("binding") or {})}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def write_allocation(gd: Path, cfg: dict, assign: dict, base_seed: int) -> dict:
    """gen_00/rse_allocation.json, once per launch; a resumed launch must reproduce it exactly."""
    rec = allocation(cfg, assign, base_seed)
    p = Path(gd) / "rse_allocation.json"
    with _LOCK:
        if p.exists():
            old = json.loads(p.read_text())
            if old.get("sha256") != rec["sha256"]:
                raise RuntimeError(f"{p}: this launch's allocation differs from the recorded one (stage / arms / "
                                   "threads / seeds / binding changed on resume)")
            return old
        Path(gd).mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(dict(rec, created=time.strftime("%F %T")), indent=1))
        os.replace(tmp, p)
    return rec


# ---------------------------------------------------------------- prompts
RSE_WHO_TAIL = ("after the session your candidate is scored offline; in this experiment no candidate is kept, "
                "merged or promoted")
RSE_SCORING = (
    "Scoring: you cannot score a candidate during the session and no session ever sees its own candidate's score. "
    "After the session each usable candidate (it builds, is not empty, stays within rank {rank} per module and "
    "||dW||/||W|| <= {tau} per module, and passes a degeneracy check on simple prompts) is scored once on held-out "
    "problems you never see: {n} sampled answers per problem, thinking on, at most {cap} output tokens, against the "
    "current model served through zero adapters with the same seeds. An answer counts only if "
    "the model finishes naturally within the limit and its final answer is right; the gain of a candidate is its "
    "accuracy minus the reference's. Shorter outputs therefore help only insofar as more answers finish AND are "
    "right. A candidate that fails to build, exceeds the limits or degenerates counts as no change.")


def rewrite_system(text: str, cfg: dict) -> str:
    from rsicore.config import stage_decoding

    from lora_code.fw01_hooks import RP_SCORING, RP_WHO, must_replace
    gd = stage_decoding(cfg, "gate") or {}
    old_scoring = RP_SCORING.format(n=int(gd.get("n") or 1), max_tokens=int(gd.get("max_tokens") or 16384))
    text = must_replace(text, old_scoring, RSE_SCORING.format(rank=C.RANK_CAP, tau=C.TAU, n=C.SAMPLES["E_b"],
                                                              cap=C.CAP_WIDE))
    tail = RP_WHO.split("; ", 1)[1]
    return must_replace(text, tail, RSE_WHO_TAIL)


def experience_text(cfg: dict, arm: str) -> str:
    if arm == "none":
        return ""
    return _path(rcfg(cfg)["experience"][arm]).read_text()


def system_for(sysmsg: str, cfg: dict, arm: str) -> str:
    from rse.note import PROMPT_SECTION
    parts = [rewrite_system(sysmsg, cfg), PROMPT_SECTION.format(target=C.NOTE_TOKENS_TARGET, max_tokens=C.NOTE_TOKENS_MAX)]
    exp = experience_text(cfg, arm)
    if exp:
        parts.append(exp)
    return "\n\n".join(parts)


# ---------------------------------------------------------------- tools
def guard_for(cfg: dict):
    from rse.guard import AccessGuard
    return AccessGuard.from_manifest(_path(rcfg(cfg).get("manifest") or C.MANIFEST))


def chat_tools_for(ws, cfg: dict, arm: str, guard, default_tools):
    """The arm's chat tools: 'none' = the default tools; the main arms = run_python + read_record + search_history
    over the arm's history directory (shown as generation 0). Always behind the guard."""
    from rse.guard import GuardedChatTools
    if arm == "none" or default_tools is None:
        return GuardedChatTools(default_tools, guard) if default_tools is not None else None
    from rsicore.chat_tools import ChatTools, chat_tools_kwargs

    from lora_code.tools import explore_doc, explore_persistent, search_history
    from rsicore.editor import editor_settings
    s = editor_settings(cfg)
    gpu, secs = bool(s["explore"].get("gpu_tools")), float(s["explore"].get("gpu_seconds") or 0)
    persistent = explore_persistent(cfg)
    hist = search_history({0: _path(rcfg(cfg)["history_dir"][arm])})

    def factory(tag, ctx):
        return ws.explore_api(tag, gpu_tools=gpu, gpu_seconds=secs, persistent=persistent)

    def on_begin(ctx):
        ws.begin_attempt((ctx or {}).get("cid"))
    ct = ChatTools(factory, run_python_doc=explore_doc(ws, gpu, secs), history=hist, read_record=True,
                   on_begin=on_begin, **chat_tools_kwargs(cfg))
    return GuardedChatTools(ct, guard)


def guard_selfcheck(ws, tools_by_arm: dict, guard, gd: Path, cfg: dict) -> dict:
    """iter-1: the sealed id list is never read. Sealed refusal is checked by (a) hash membership: every per-id
    hash of the manifest's sealed set is a forbidden hash of the live guard, and (b) synthetic forbidden ids
    (random uuids added to the live guard as role 'synthetic') that every tool must refuse."""
    from rse import sets as SE
    from rse.guard import selfcheck, synthetic_probes
    man = _path(rcfg(cfg).get("manifest") or C.MANIFEST)
    d = SE.load(man)
    probes = {r: sorted(d["roles"][r])[:2] for r in ("E_a", "E_b", "P")}
    probes["synthetic"] = synthetic_probes(guard, 2)
    allowed = None
    try:
        allowed = ws.train.ids()[0]
    except Exception:  # noqa: BLE001
        pass
    rep = selfcheck(ws, tools_by_arm, guard, probes, allowed)
    from rse.guard import sealed_membership
    rep["sealed_hash_membership"] = sealed_membership(guard, d)
    rep["pass"] = bool(rep["pass"] and rep["sealed_hash_membership"]["ok"])
    rep["ts"] = time.strftime("%F %T")
    (Path(gd) / "rse_guard_check.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    if not rep["pass"]:
        bad = [r for r in rep["rows"] if not r["refused"]][:5]
        raise RuntimeError(f"rse access guard self-check failed ({gd}/rse_guard_check.json): {bad} "
                           f"control={rep['positive_control']}")
    # audit round 2 B3: from inside the real editor sandbox (each arm's run_python), the canary next to the held-out
    # role files must not be readable or listable and no network connection may open; a failure stops the launch
    from rse import isolation as ISO
    from rse import items as IT
    cp = IT.canary_path()
    if not cp.exists():
        raise RuntimeError(f"rse isolation probe: no canary at {cp} (python -I rse/cli.py export-items writes it)")
    iso = ISO.editor_probe(dict(tools_by_arm), Path(gd), cp)
    if not iso["pass"]:
        raise RuntimeError(f"rse isolation probe failed ({gd}/rse_isolation_check.json): "
                           f"{ {a: v.get('leaks') or v.get('error') for a, v in iso['arms'].items()} }")
    rep["isolation"] = {"pass": True, "file": str(Path(gd) / "rse_isolation_check.json")}
    return rep


# ---------------------------------------------------------------- mock editor
MOCK_SAVE_CODE = """mods = [m['module'] for m in api.modules(leaf='down_proj')][:3]
ids = api.train_ids()[:4]
a1 = api.acts(mods[0], ids=ids[:2], k=2)['handle']
a2 = api.acts(mods[0], ids=ids[2:4], k=2)['handle']
d = api.direction(a1 + '.out_mean', a2 + '.out_mean')['vector']
lo = api.new_lora()['lora']
lo = api.from_direction(lo, mods[0], d, a1 + '.in_mean', 0.05)['lora']
s = api.svd(mods[1], k=4)
lo2 = api.scale_singular(lo, mods[1], s['handle'], [0], [0.95])['lora']
api.save_edit(lo2, 'mock_part')
lo3 = api.load_edit('mock_part')['lora']
lo3 = api.scale(lo3, 0.9)['lora']
print('saved', api.save_edit(lo3, 'mock_final'))
"""
MOCK_LOAD_PROGRAM = "def main(api):\n    return {'lora': api.load_edit('mock_final')['lora']}\n"


def mock_uses_load_edit(th: int) -> bool:
    return th % 3 == 1


def mock_policy(policy, th: int, arm: str):
    """Mock only: the mock program gets a construction note. Thread 0 first submits without one (exercises the
    submission repair); threads with th % 4 == 3 claim a layer they do not edit (exercises the consistency flag);
    iter-1: threads with th % 3 == 1 build their edit while exploring (MOCK_SAVE_CODE: acts -> direction ->
    from_direction, svd -> scale_singular, save_edit / load_edit / save_edit) and submit a one-line load_edit program
    (exercises the construction trace, rse.trace)."""
    if policy is None:
        return None
    state = {"n": 0, "explored": False}

    def note_for(prog: str) -> str:
        from rse.note import API_CALL
        used = sorted(set(API_CALL.findall(prog)))[:4]
        bad = " Edited layer 999." if th % 4 == 3 else ""
        note = {"诊断": f"Session {th} ({arm}): read the summary of my own answers on the training items and the "
                        f"diagnostics table; most lost points are wrong finished answers, some are truncation.",
                "假设": "A small low-rank change of late MLP outputs can remove a direction tied to wrong answers "
                        "without making outputs much longer.",
                "构造": f"Built the change with {', '.join(used) or 'the construction tools'} at a small scale.{bad}",
                "自检": "Checked that the program returns a non-empty LoRA within the rank and norm limits.",
                "预期": f"gain: +{0.5 + 0.1 * (th % 5):.1f} points; length: {'shorter' if th % 2 else 'same'}"}
        return "CONSTRUCTION_NOTE = " + json.dumps(note, ensure_ascii=False) + "\n\n"

    def wrapped(messages):
        out = policy(messages)
        if not isinstance(out, str) or "def main" not in out:
            return out
        last_user = next((str(m.get("content") or "") for m in reversed(messages or []) if m.get("role") == "user"), "")
        if mock_uses_load_edit(th) and not state["explored"]:
            state["explored"] = True                        # build + save while exploring, then submit load_edit
            return {"content": "", "tool_calls": [{"name": "run_python", "arguments": {"code": MOCK_SAVE_CODE}}]}
        state["n"] += 1
        if th == 0 and "submission was not accepted" not in last_user and state["n"] == 1:
            return out                                      # first submission without a note
        body = out.split("```python\n", 1)[-1].split("```", 1)[0] if "```python" in out else out
        if mock_uses_load_edit(th):
            body = MOCK_LOAD_PROGRAM
        return "```python\n" + note_for(body) + body.rstrip() + "\n```"
    for k in ("diagnosis", "thread", "editor", "inner"):
        if hasattr(policy, k):
            setattr(wrapped, k, getattr(policy, k))
    return wrapped


# ---------------------------------------------------------------- build / session record
def after_build(gd: Path, cid: str, th: int, arm: str, program: str, art, err):
    """Construction-note gate at build time + freeze. A program without a valid note becomes a failed candidate."""
    from rse import note as N
    nt, perr = N.extract(program)
    probs = [perr] if perr else N.validate(nt)
    rec = {"cid": cid, "thread": th, "arm": arm, "ts": time.strftime("%F %T"), "valid": not probs,
           "problems": probs, "note": nt if not perr else None,
           "sha256": N.freeze(nt) if nt is not None and not perr else None}
    with _LOCK:
        with open(Path(gd) / "rse_notes.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if probs and err is None:
        return None, "construction note missing or invalid (rse): " + "; ".join(probs)
    return art, err


def write_session(gd: Path, cfg: dict, assign: dict, seeds: dict, replicas: dict) -> None:
    import os
    rec = {"stage": stage(cfg), "arms": arms(cfg), "iteration": "iter-1",
           "gdn_prefill_backend": os.environ.get(C.GDN_BACKEND_ENV),
           "s_answer_cap": ((cfg.get("decoding") or {}).get("screen") or {}).get("max_tokens"),
           "threads": {str(t): {"arm": a, "seed": seeds.get(t),
                                                                        "replica": replicas.get(t)}
                                                               for t, a in sorted(assign.items())},
           "experience_sha256": {a: __import__("hashlib").sha256(experience_text(cfg, a).encode()).hexdigest()
                                 for a in arms(cfg) if a != "none"}}
    with _LOCK:
        (Path(gd) / "rse_session.json").write_text(json.dumps(rec, indent=1))


# ---------------------------------------------------------------- baseline adoption
def adopt_baseline(run) -> bool:
    """rse.adopt_baseline_from: copy M_0's S answers (baseline/) of an earlier launch on the same S, model and
    decoding, so S is answered once and every editor arm reads the same diagnostic material. Returns True if done."""
    import shutil

    import yaml
    src = rcfg(run.cfg).get("adopt_baseline_from")
    if not src or run.st.done("baseline/gate"):
        return False
    src = _path(src)
    lock = yaml.safe_load((src / "run_config.yaml").read_text())
    mine = yaml.safe_load((run.rc.run_dir / "run_config.yaml").read_text()) if (run.rc.run_dir / "run_config.yaml").exists() else {}
    a, b = lock.get("paper_cfg") or {}, run.cfg
    checks = {"model_path": (str(lock.get("model_path")), str(getattr(run.rc, "model_path", mine.get("model_path")))),
              "screen_ids_file": ((a.get("fw01") or {}).get("screen_ids_file"), (b.get("fw01") or {}).get("screen_ids_file")),
              "decoding": (json.dumps(a.get("decoding"), sort_keys=True), json.dumps(b.get("decoding"), sort_keys=True)),
              "seed": (lock.get("seed"), getattr(run.rc, "seed", None)), "mock": (bool(lock.get("mock")), bool(run.rc.mock))}
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        raise RuntimeError(f"rse.adopt_baseline_from {src}: differs from this launch {bad}")
    if not (src / "baseline" / "gate_scores.json").exists():
        raise RuntimeError(f"rse.adopt_baseline_from {src}: no baseline/gate_scores.json")
    dst = run.rc.run_dir / "baseline"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src / "baseline", dst)
    res = json.loads((dst / "gate_scores.json").read_text())
    run.st.mark("baseline/gate", {**{ds: {"score": v["score"]} for ds, v in res.items()}, "adopted_from": str(src)})
    return True
