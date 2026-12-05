"""FW-01 offline scoring of editor candidates (E2; E3(c)'s two candidates; the B_max confirmation).

    python -I fw01/score.py collect --runs RUN_DIR [RUN_DIR ...] --out SCORE_DIR [--phase e0_cost|e2|e3c]
    python -I fw01/score.py run     --out SCORE_DIR --gpus 0,1,2,3,4,5,6 [--model qwen3.8-27b] [--mock]
    (collect locks the identity -- phase, groups, screen ids + item-text hashes, base model path + fingerprint, mode,
    adapter digests -- in candidates.json; run / confirm verify it; --model is only a check, audit-01 #11)
    python -I fw01/score.py run     --out SCORE_DIR --guard-only ...       # degeneracy guard only (E3(c) V)
    python -I fw01/score.py confirm --out SCORE_DIR --gpus 0,...,6        # the frozen confirm_list.json (analyze e2)
    python -I fw01/score.py cost    --out SCORE_DIR --gpu-hours OUT/gpu_hours.tsv   # stop rule: extrapolate 6 groups

Design (02 E2 评分; 03 §3.3a): every candidate the sessions wrote (E_0, the script, random_like) first goes through the
degeneracy guard (fw01.degeneracy; rejected = unusable, Y = 0, not scored). Every usable candidate is scored once on
P_sel ∪ P_eval (250 + 250 items) × 4 samples (seed block 0), thinking on, one 64k generation per sample with the 16k /
32k readings cut from the same trajectory (fw01.gen) and the BF-64k pass for samples still thinking at 64,512 tokens.
The parent M_0 is scored on the same items with 16 samples (seed blocks 0..3; block 0 is aligned with the candidates).
No editor session ever sees any of these scores (the runs are sessions-only and finished before scoring starts).

Serving: 7 vLLM replicas of M_0 (one per GPU, TP 1), LoRA enabled (rank <= 64). Many adapters (E2): every candidate
adapter is loaded on ONE replica (round robin) and its requests go only there; few adapters (at most MAX_LORAS_ALL,
e.g. the confirmation or E3(c)): every adapter is loaded on every replica and its requests spread like the parent's.
Every exported adapter and every guard verdict carries the raw LoRA's digest; a resume re-exports / re-guards when
the digest differs (impl-00 round 1, codex #12). Server
flags follow the project's B300 profile for the main replicas (lora_code/configs/base.yaml hardware.b300).
Outputs (SCORE_DIR): candidates.json, adapters/<name>/ (PEFT), degeneracy.jsonl, gen/<name>/ (fw01.gen records),
servers/ (logs), score_meta.json. Rerunning resumes (finished items, guards and exports are skipped).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import arms as AR  # noqa: E402
from fw01 import degeneracy as DG  # noqa: E402
from fw01 import gen as G  # noqa: E402
from fw01 import splits as S  # noqa: E402

from fw01.profile import BMAX, K16, K32, K64, SERVER_ARGS  # noqa: E402  (fw01/profile.py: model + cap ladder)
BASE_NAME = "m0"
PARENT_BLOCKS = [0, 1, 2, 3]
MAX_LORAS_ALL = 8          # at most this many adapters: load them on every replica (no affinity)
CAND_BLOCKS = [0]
SEED = 42


# ---------------------------------------------------------------- collect
def _read_jsonl(p: Path) -> list:
    """JSON lines; a truncated LAST line (a writer killed mid-line, audit-01 #27) is skipped, any other bad line
    raises."""
    if not p.exists():
        return []
    lines = [x for x in p.read_text().splitlines() if x.strip()]
    out = []
    for n, x in enumerate(lines):
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            if n == len(lines) - 1:
                print(f"[fw01.score] {p}: skipping a truncated last line", file=sys.stderr)
                continue
            raise
    return out


# ---------------------------------------------------------------- run identity (audit-01 #11)

PHASES = ("e0_cost", "e2", "e3c")


def infer_phase(fw: dict) -> str:
    """Which FW-01 session config a run used (fw01/configs/*.yaml): E3(c) swaps the editor, the E0 cost run builds
    one rechecked script point, everything else is an E2 screen group."""
    arms = fw.get("arms") or {}
    if fw.get("editor_adapter"):
        return "e3c"
    if arms.get("rerun_check") or arms.get("script_tags"):
        return "e0_cost"
    return "e2"


def screen_identity(ids_file: str | None, mock: bool) -> dict:
    """The screen a run's editors read: the ids file, the sha256 of its sorted ids and of the item texts, computed
    with the SAME function the session launch records them with (lora_code.fw01_hooks.screen_binding: ids_sha256 over
    the sorted ids, items_sha256 over [id, prompt, reference] of data/processed/simple_math_pool), so the two can be
    compared; plus the hash of the chat messages as the model saw them (fw01.gen.items_hash, items_sha256_messages).
    Mock without the processed data: the text hashes are recorded as unavailable."""
    if not ids_file:
        raise SystemExit("fw01.screen_ids_file not set in the run config: the screen is not identified")
    path = Path(ids_file)
    if not path.is_absolute():
        path = REPO / path
    ids = sorted(json.loads(path.read_text()))
    out = {"file": str(ids_file), "n": len(ids), "ids_sha256": S.sha(ids), "items_sha256": None}
    try:
        from lora_code import fw01_hooks as FW
        from lora_code.common import load_records
        bind = getattr(FW, "screen_binding", None)
        if bind is not None:
            b = bind({"fw01": {"screen_ids_file": str(path)}}, load_records("simple_math_pool", ids))
            if b.get("ids_sha256") != out["ids_sha256"]:
                raise SystemExit(f"screen {ids_file}: ids hash formula differs from fw01_hooks.screen_binding")
            out["items_sha256"] = b.get("items_sha256")
        out["items_sha256_messages"] = G.items_hash(ids, G.load_items("simple_math_pool", ids))
    except (OSError, ImportError, KeyError, ValueError) as e:
        if not mock:
            raise SystemExit(f"screen {ids_file}: item texts not readable ({e}); cannot lock the screen") from None
        out["items_sha256"] = out["items_sha256_messages"] = None
        out["note"] = f"mock: item texts not hashed ({type(e).__name__}: {str(e)[:120]})"
    except SystemExit as e:
        if not mock or "formula" in str(e):
            raise
        out["items_sha256"] = out["items_sha256_messages"] = None
        out["note"] = f"mock: item texts not hashed ({str(e)[:120]})"
    return out


SCREEN_HASH_KEYS = ("screen_sha256", "screen_ids_sha256", "screen_hash", "screen_items_sha256", "screen_items_hash")


def _find_screen_hashes(obj, found: dict, where: str):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in SCREEN_HASH_KEYS and isinstance(v, str):
                found[f"{where}:{k}"] = v
            else:
                _find_screen_hashes(v, found, where)
    elif isinstance(obj, list):
        for v in obj:
            _find_screen_hashes(v, found, where)


def session_screen_hashes(rd: Path, fw: dict) -> dict:
    """Screen hashes the session launch itself recorded: gen_XX/fw01_session.json "screen" {ids_sha256,
    items_sha256} (lora_code.run, audit-01 #11), and any SCREEN_HASH_KEYS entry in the run config's fw01 block,
    gen_00/*.json or state.json. {where: (kind, value)}, kind = ids | items | any."""
    found: dict = {}
    for p in sorted(rd.glob("gen_*/fw01_session.json")):
        try:
            scr = (json.loads(p.read_text()) or {}).get("screen") or {}
        except (OSError, json.JSONDecodeError):
            continue
        for k, kind in (("ids_sha256", "ids"), ("items_sha256", "items")):
            if isinstance(scr.get(k), str):
                found[f"{p.parent.name}/fw01_session.json:screen.{k}"] = (kind, scr[k])
    other: dict = {}
    _find_screen_hashes(fw, other, "run_config.fw01")
    for p in sorted((rd / "gen_00").glob("*.json")) + [rd / "state.json"]:
        if p.exists() and p.name != "fw01_session.json":
            try:
                _find_screen_hashes(json.loads(p.read_text()), other, p.name)
            except (OSError, json.JSONDecodeError):
                continue
    found.update({k: ("any", v) for k, v in other.items()})
    return found


def _hash_matches(rec: tuple, ours: dict) -> bool | None:
    """True / False, or None when the recorded hash is of a kind we could not compute (mock without data)."""
    kind, v = rec
    v = v.strip().lower()
    if kind == "ids":
        return v == ours.get("ids_sha256")
    if kind == "items":
        return None if ours.get("items_sha256") is None else v == ours["items_sha256"]
    return any(h and (h.startswith(v) or v.startswith(h)) for h in (ours.get("ids_sha256"), ours.get("items_sha256"),
                                                                     ours.get("items_sha256_messages")))


def collect(run_dirs: list[Path], out: Path, phase: str | None = None) -> list[dict]:
    """One row per candidate of the sessions-only runs: E_0 (gen_00/candidates.jsonl) and the baselines
    (gen_00/fw01_arms.jsonl). A row is buildable when it has a non-empty saved LoRA. The identity of what is scored
    is locked in candidates.json (audit-01 #11): phase, group, screen ids and item-text hash per group, base model
    (path + content fingerprint), mode, and each candidate's adapter digest as the session recorded it; fw01/score.py
    run / confirm verify it before generating anything."""
    import yaml
    rows, models, expected, phases, modes, screens = [], set(), {}, set(), set(), {}
    for rd in run_dirs:
        lock = yaml.safe_load((rd / "run_config.yaml").read_text())
        cfg = lock.get("paper_cfg") or {}
        if lock.get("mock"):              # what the launch actually ran with (lora_code/run.py merges mock_overrides)
            from lora_code.common import deep_merge
            cfg = deep_merge(dict(cfg), cfg.get("mock_overrides") or {})
        fw = cfg.get("fw01") or {}
        if not fw.get("sessions_only"):
            raise SystemExit(f"{rd}: not a fw01 sessions-only run")
        group = int((fw.get("arms") or {}).get("group") or fw.get("group") or 0)
        models.add(str(lock.get("model_path")))
        ph = infer_phase(fw)
        if phase and ph != phase:
            raise SystemExit(f"{rd}: a {ph} run, collected as --phase {phase}")
        phases.add(ph)
        modes.add(bool(lock.get("mock")))
        sid = screen_identity(fw.get("screen_ids_file"), bool(lock.get("mock")))
        rec = session_screen_hashes(rd, fw)
        verdict = {k: _hash_matches(v, sid) for k, v in rec.items()}
        bad = {k: rec[k][1] for k, ok in verdict.items() if ok is False}
        if bad:
            raise SystemExit(f"{rd}: the session recorded screen hash(es) {bad}, the ids file "
                             f"{fw.get('screen_ids_file')} hashes to {sid}; the screen changed after the sessions")
        if not lock.get("mock"):     # real runs: the launch must have bound the screen with its item texts
            for sp in sorted(rd.glob("gen_*/fw01_session.json")):
                scr = (json.loads(sp.read_text()) or {}).get("screen") or {}
                if scr.get("items_missing") or not scr.get("items_sha256"):
                    raise SystemExit(f"{sp}: the session launch did not hash every screen item text "
                                     f"(items_missing={scr.get('items_missing')}); not a valid real run")
            if not any(v[0] == "items" for v in rec.values()):
                raise SystemExit(f"{rd}: no session-recorded screen item hash (gen_*/fw01_session.json screen)")
        # verified when present; its absence is recorded (sessions launched before the record existed)
        sid["session_recorded"] = {k: v for k, v in verdict.items()} or "none recorded by the session launch"
        if str(group) in screens and screens[str(group)]["ids_sha256"] != sid["ids_sha256"]:
            raise SystemExit(f"group {group}: two runs with different screens")
        screens[str(group)] = sid
        ss = cfg.get("search") or {}
        arms = fw.get("arms") or {}
        exp = {"E0": int(ss.get("threads", 8)) * int(ss.get("steps", 1))}
        if arms:
            tags = arms.get("script_tags")
            exp["script"] = (len(tags) if tags else 4) if arms.get("script", True) else 0
            exp["random"] = int(arms.get("random_like", 4) or 0)
            exp["zero"] = int(bool(arms.get("zero_like")))
            if arms.get("shorten"):
                exp["shorten"] = len(arms.get("shorten") or [])
        expected[str(group)] = exp
        gd = rd / "gen_00"
        st = json.loads((rd / "state.json").read_text()) if (rd / "state.json").exists() else {}
        unfinished = [s for s, need in (("/search", True), ("/fw01_arms", bool(fw.get("arms"))))
                      if need and not any(k.endswith(s) for k in st)]
        if unfinished:
            raise SystemExit(f"{rd}: steps {unfinished} not finished (state.json); rerun the session launch first")
        for r in sorted(_read_jsonl(gd / "candidates.jsonl"), key=lambda r: (r.get("thread", 0), r.get("step", 0))):
            art = r.get("artifact") or {}
            rows.append({"name": f"g{group}_{r['cid']}", "group": group, "arm": "E0", "cid": r["cid"],
                         "order": int(r.get("thread", 0)) * 100 + int(r.get("step", 0)), "run_dir": str(rd),
                         "path": art.get("path"), "modules": int(art.get("modules") or 0),
                         "error": r.get("error"), "cost": r.get("cost") or {}, "art_digest": art.get("digest")})
        for k, r in enumerate(_read_jsonl(gd / "fw01_arms.jsonl")):
            art = r.get("artifact") or {}
            if r.get("arm") == "script" and r.get("grid_hash") != AR.grid_hash():
                # the script arm's implementation changed (audit-01 #29: acts masks padding): old builds are not
                # mixed with new ones
                raise SystemExit(f"{rd}: script candidate {r['cid']} built with grid/implementation hash "
                                 f"{r.get('grid_hash')}, current {AR.grid_hash()}; rebuild the arms in a new run")
            rows.append({"name": f"g{group}_{r['cid']}", "group": group, "arm": r["arm"], "cid": r["cid"],
                         "order": k, "run_dir": str(rd), "path": art.get("path"), "modules": int(art.get("modules") or 0),
                         "error": r.get("error"), "paired_with": r.get("paired_with"), "tuple": r.get("tuple"),
                         "art_digest": art.get("digest"), "grid_hash": r.get("grid_hash")})
    if len(phases) > 1 or len(modes) > 1:
        raise SystemExit(f"runs of different phases {sorted(phases)} / modes {sorted(modes)} in one score dir")
    seen = set()
    for r in rows:
        if r["name"] in seen:
            raise SystemExit(f"duplicate candidate {r['name']} (two runs with the same fw01.arms.group?)")
        seen.add(r["name"])
        r["buildable"] = bool(r["path"]) and r["modules"] > 0 and not r["error"]
    if len(models) > 1:
        raise SystemExit(f"runs use different models: {models}")
    mock = modes.pop() if modes else False
    model_path = models.pop() if models else None
    ident = {"phase": phases.pop() if phases else phase, "mock": mock, "base_model": model_path,
             "base_fingerprint": G.model_fingerprint(model_path, mock) if model_path else None,
             "screens": screens, "groups": sorted(int(g) for g in screens), "arms_grid_hash": AR.grid_hash(),
             "guard_hash": DG.guard_hash()}
    out.mkdir(parents=True, exist_ok=True)
    old, old_ident = {}, None
    if (out / "candidates.json").exists():     # keep what scoring already learned (adapter, replica, usable, digest)
        oj = json.loads((out / "candidates.json").read_text())
        old = {r["name"]: r for r in oj["candidates"]}
        old_ident = oj.get("identity")
    if old_ident:
        diff = {k: (old_ident.get(k), ident.get(k)) for k in ("phase", "mock", "base_model", "base_fingerprint")
                if old_ident.get(k) != ident.get(k)}
        diff.update({f"screen g{g}": (s, ident["screens"].get(g)) for g, s in (old_ident.get("screens") or {}).items()
                     if g in ident["screens"] and s.get("ids_sha256") != ident["screens"][g].get("ids_sha256")})
        if diff:
            raise SystemExit(f"{out}/candidates.json was collected with another identity {diff}; use a new score dir")
    for r in rows:
        o = old.get(r["name"])
        if o and o.get("path") == r["path"] and o.get("art_digest") == r.get("art_digest"):
            for k in ("adapter", "replica", "usable", "digest"):
                if k in o:
                    r[k] = o[k]
    (out / "candidates.json").write_text(json.dumps({"model_path": model_path, "identity": ident,
                                                     "runs": [str(r) for r in run_dirs], "expected": expected,
                                                     "candidates": rows}, indent=1))
    by = {}
    for r in rows:
        by.setdefault((r["group"], r["arm"]), [0, 0])
        by[(r["group"], r["arm"])][0] += 1
        by[(r["group"], r["arm"])][1] += int(r["buildable"])
    print(json.dumps({f"g{g}_{a}": f"{b}/{n} buildable" for (g, a), (n, b) in sorted(by.items())}, indent=1))
    return rows


# ---------------------------------------------------------------- export (raw LoRA -> PEFT dir for vLLM)
def export(rows: list[dict], out: Path, model_path: Path, mock: bool) -> None:
    if mock:
        for r in rows:
            r["adapter"] = str(out / "adapters" / r["name"]) if r["buildable"] else None
            r["digest"] = f"mock:{r['name']}" if r["buildable"] else None
        return
    from lora_code.primitives.lora import LoRA, save_peft
    from lora_code.primitives.weights import WeightStore
    store = WeightStore(model_path)
    for r in rows:
        r["adapter"] = None
        if not r["buildable"]:
            continue
        d = out / "adapters" / r["name"]
        lo = LoRA.load_raw(Path(r["path"]))
        dig = lo.digest()
        # the adapter scored is the one the session wrote (audit-01 #11): its digest as recorded in the session's
        # candidates.jsonl / fw01_arms.jsonl
        if r.get("art_digest") is None:
            raise SystemExit(f"{r['name']}: the session recorded no adapter digest (collect with the current code)")
        if dig != r["art_digest"]:
            raise SystemExit(f"{r['name']}: {r['path']} has digest {dig}, the session recorded {r['art_digest']} "
                             "(file replaced after the session?)")
        stamp = d / "fw01_digest.txt"
        if not (d / "adapter_model.safetensors").exists() or not stamp.exists() or stamp.read_text().strip() != dig:
            # tau: re-check the relative norm in the served dtype (audit-02 #2; lora.norm_cap_tau of base.yaml)
            save_peft(lo, d, store, base_model=str(model_path), dtype="bfloat16", tau=LORA_TAU)
            stamp.write_text(dig)
        r["adapter"], r["digest"] = str(d), dig


LORA_TAU = 0.1      # lora.norm_cap_tau (lora_code/configs/base.yaml) of every scored candidate


# ---------------------------------------------------------------- servers
def start_servers(model_path: Path, gpus: list[int], out: Path, max_loras: int, max_rank: int = 64,
                  mock: bool = False, extra: list[str] | None = None):
    from rsicore.servers import VLLMServer, install_exit_handlers, start_all
    install_exit_handlers()
    srvs = [VLLMServer(model_path, BASE_NAME, [g], enable_lora=True, max_loras=max_loras, max_lora_rank=max_rank,
                       extra_args=list(extra or SERVER_ARGS), mock=mock, seed=SEED, log_dir=out / "servers",
                       ready_timeout_s=3600) for g in gpus]
    start_all(srvs)
    return srvs


def item_ids(role_names) -> list[str]:
    ids = []
    for r in role_names:
        ids += S.role(r)
    return ids


# ---------------------------------------------------------------- run
async def _guards(srvs, rows, out: Path, mock: bool) -> dict:
    """Degeneracy guard of every buildable candidate (on its own replica) and of the parent (replica 0)."""
    import httpx

    from fw01 import degeneracy as DG
    path = out / "degeneracy.jsonl"
    dig = {r["name"]: r.get("digest") for r in rows}
    # a verdict counts only for the adapter it was made on (same digest, same guard definition)
    done = {r["name"]: r for r in _read_jsonl(path)
            if r.get("digest") == dig.get(r["name"]) and r.get("guard") == DG.guard_hash()}   # codex r2
    if mock:
        for r in rows:
            if r["buildable"] and r["name"] not in done:
                done[r["name"]] = {"name": r["name"], "digest": r.get("digest"), "guard": DG.guard_hash(),
                                   **DG.verdict([None] * 20, [None] * 20)}
        path.write_text("".join(json.dumps(v) + "\n" for v in done.values()))
        return done
    eps = [G.Endpoint(s.endpoint, 16) for s in srvs]
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=None), trust_env=False) as client:
        par_path = out / "degeneracy_parent.json"
        cached = json.loads(par_path.read_text()) if par_path.exists() else None
        if cached is not None and cached.get("guard") == DG.guard_hash():     # same guard definition only (agy)
            parent = cached["reasons"]
        else:
            parent = await DG.answers(client, eps[0], BASE_NAME)
            par_path.write_text(json.dumps({"reasons": parent, "guard": DG.guard_hash()}))
        todo = [r for r in rows if r["buildable"] and r["name"] not in done]

        async def one(r):
            ep = eps[r["replica"]] if r.get("replica") is not None else eps[0]
            v = DG.verdict(await DG.answers(client, ep, r["name"]), parent)
            v.update(name=r["name"], digest=r.get("digest"), guard=DG.guard_hash())
            with open(path, "a") as f:
                f.write(json.dumps(v) + "\n")
            done[r["name"]] = v
        await asyncio.gather(*(one(r) for r in todo))
    return done


def assign_replicas(rows: list[dict], n: int) -> bool:
    """Round robin over the replicas; returns True ("everywhere") when the adapters are few enough to be loaded on
    every replica, in which case replica = None (no affinity) and only the guard uses replica 0."""
    n_ad = sum(1 for r in rows if r["buildable"])
    everywhere = n_ad <= MAX_LORAS_ALL
    k = 0
    for r in rows:
        r["replica"] = None
        if r["buildable"] and not everywhere:
            r["replica"] = k % n
            k += 1
    return everywhere


def verify_identity(cj: dict, model: str | None, mock: bool, phase: str | None = None) -> Path:
    """The locked identity of a score dir (audit-01 #11) against this launch. Returns the base model path to serve:
    ALWAYS the locked one; --model is only a check (a different model is an error, never an override). Also checked:
    the mode, the phase (when the caller needs one), the base model's content fingerprint and every group's screen
    (ids file re-hashed; item texts re-hashed on real runs)."""
    from rsicore.config import resolve_model
    ident = cj.get("identity")
    if not ident:
        raise SystemExit("candidates.json has no locked identity (collected by older code): rerun fw01/score.py collect")
    locked = Path(ident["base_model"] or cj.get("model_path"))
    if model:
        mine = Path(resolve_model(model))
        if mine.resolve() != locked.resolve():
            raise SystemExit(f"--model {model} resolves to {mine}, the sessions used {locked}; --model only checks, it "
                             "never replaces the locked base model")
    if bool(ident.get("mock")) != bool(mock):
        raise SystemExit(f"score dir collected from {'mock' if ident.get('mock') else 'real'} runs, this launch is "
                         f"{'mock' if mock else 'real'}")
    if phase and ident.get("phase") != phase:
        raise SystemExit(f"score dir of phase {ident.get('phase')}, this step needs {phase}")
    fp = G.model_fingerprint(locked, mock)
    if ident.get("base_fingerprint") and fp != ident["base_fingerprint"]:
        raise SystemExit(f"{locked}: content fingerprint {fp}, locked {ident['base_fingerprint']} (weights changed)")
    for g, s in (ident.get("screens") or {}).items():
        now = screen_identity(s["file"], mock)
        if now["ids_sha256"] != s["ids_sha256"] or (s.get("items_sha256") and now.get("items_sha256")
                                                     and now["items_sha256"] != s["items_sha256"]):
            raise SystemExit(f"group {g}: screen {s['file']} changed since collect ({now} vs {s})")
    return locked


def run(out: Path, gpus: list[int], model: str | None, mock: bool, concurrency: int, timeout: float,
        roles=("P_sel", "P_eval"), cap: int = K64, orig_caps=(K16, K32, K64), bf=(K64,),
        only: list[str] | None = None, parent: bool = True, parent_blocks=None, tag: str = "gen",
        ids: list[str] | None = None, guard_only: bool = False, phase: str | None = None) -> dict:
    from rsicore.servers import stop_servers
    cj = json.loads((out / "candidates.json").read_text())
    rows = [r for r in cj["candidates"] if only is None or r["name"] in only]
    if only is not None and set(only) - {r["name"] for r in rows}:
        raise SystemExit(f"--only names not in candidates.json: {sorted(set(only) - {r['name'] for r in rows})}")
    model_path = verify_identity(cj, model, mock, phase)
    everywhere = assign_replicas(rows, len(gpus))
    export(rows, out, model_path, mock)
    n_ad = sum(1 for r in rows if r["buildable"])
    # adapters per replica; no fixed ceiling (agy MINOR-4: with 5 GPUs, 97 adapters are 20 per replica)
    max_loras = max(1, n_ad if everywhere else -(-n_ad // len(gpus)))
    t0 = time.time()
    srvs = [] if mock else start_servers(model_path, gpus, out, max_loras, extra=SERVER_ARGS)
    specs, errs = [], []
    try:
        for r in rows:
            if r["buildable"] and not mock:
                for k in (range(len(srvs)) if everywhere else [r["replica"]]):
                    srvs[k].load_lora(r["name"], Path(r["adapter"]))
        guards = asyncio.run(_guards(srvs, rows, out, mock))
        for r in rows:
            g = guards.get(r["name"]) or {}
            r["usable"] = bool(r["buildable"] and g and not g.get("reject"))
        if not guard_only:
            ids = list(ids) if ids is not None else item_ids(roles)
            if parent:
                specs.append({"model": BASE_NAME, "label": "parent", "dataset": "simple_math_pool", "ids": ids,
                              "out": str(out / tag / "parent"), "cap": cap, "blocks": parent_blocks or PARENT_BLOCKS,
                              "seed": SEED, "orig_caps": list(orig_caps), "bf": list(bf), "identity": f"m0:{G.model_fingerprint(model_path, mock)}"})
            for r in rows:
                if r["usable"]:
                    specs.append({"model": r["name"], "tok_model": BASE_NAME, "label": r["name"],
                                  "dataset": "simple_math_pool", "ids": ids, "out": str(out / tag / r["name"]),
                                  "cap": cap, "blocks": CAND_BLOCKS, "seed": SEED, "orig_caps": list(orig_caps),
                                  "bf": list(bf), "identity": r.get("digest"),
                                  "endpoints": None if r["replica"] is None else [r["replica"]]})
            rt = G.runtime_identity(srvs, mock)       # audit-02 #16: serving runtime in every job lock
            specs = [dict(s, runtime=rt) for s in specs]
            jobs = G.build_jobs(specs, mock=mock)
            eps = [G.Endpoint(s.endpoint, concurrency) for s in srvs]
            errs = asyncio.run(G.run_jobs(jobs, eps, timeout, mock=mock))
    finally:
        if srvs:
            stop_servers(srvs)
    meta = {"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1),
            "gpus": gpus, "gpu_hours": round((time.time() - t0) * len(gpus) / 3600, 2), "model_path": str(model_path),
            "roles": list(roles), "cap": cap, "n_jobs": len(specs), "errors": len(errs), "code": G.code_hash(),
            "code_manifest": G.code_manifest(), "identity": cj.get("identity"),
            "runtime": G.runtime_identity(srvs, mock) if srvs or mock else None,
            "server_args": SERVER_ARGS, "max_loras": max_loras, "adapters_everywhere": everywhere, "mock": mock,
            "guard_only": guard_only, "usable": {r["name"]: r.get("usable") for r in rows},
            "digests": {r["name"]: r.get("digest") for r in rows}}
    (out / f"{tag if not guard_only else 'guard'}_meta.json").write_text(json.dumps(meta, indent=1))
    cj_rows = {r["name"]: r for r in cj["candidates"]}
    for r in rows:
        cj_rows[r["name"]].update({k: r.get(k) for k in ("adapter", "replica", "usable", "digest")})
    (out / "candidates.json").write_text(json.dumps(cj, indent=1))
    print(json.dumps({k: meta[k] for k in ("seconds", "gpu_hours", "n_jobs", "errors")}))
    return meta


# ---------------------------------------------------------------- confirmation (B_max on the P_dev subset)
def pdev_subset(n: int = 500) -> list[str]:
    """The pre-drawn 500-item P_dev subset of the confirmation re-scoring (fixed seed; written before E2 runs)."""
    import random
    ids = sorted(S.role("P_dev"))
    return sorted(random.Random("fw01:confirm:pdev500").sample(ids, n))


def frozen_confirm_list(out: Path) -> list[str]:
    """The confirmation list frozen by the first complete fw01/analyze.py e2 (SCORE_DIR/confirm_list.json)."""
    p = out / "confirm_list.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: run fw01/analyze.py e2 on the complete pool first (it freezes the list)")
    return [c["cid"] for c in json.loads(p.read_text())["confirm_list"]]


def confirm(out: Path, cids: list[str] | None, gpus: list[int], model: str | None, mock: bool, concurrency: int,
            timeout: float) -> dict:
    """Up to 3 E_0 candidates and the parent at B_max × 4 on the P_dev subset, seed block 0 (aligned), with BF-64k.
    The parent is re-generated in the same launch (same server flags). The candidates are the frozen list; naming
    others is refused (the Holm family is the frozen list, impl-00 round 1 codex #2)."""
    frozen = frozen_confirm_list(out)
    cids = list(cids) if cids else frozen
    if set(cids) - set(frozen):
        raise SystemExit(f"{sorted(set(cids) - set(frozen))} not in the frozen confirm_list.json {frozen}")
    if not cids:
        print("[fw01.score] the frozen confirm list is empty: nothing to confirm")
        return {"errors": 0}
    if len(cids) > 3:
        raise SystemExit("at most 3 candidates are confirmed (02 E2)")
    ids = pdev_subset()
    (out / "confirm_ids.json").write_text(json.dumps(ids))
    return run(out, gpus, model, mock, concurrency, timeout, roles=("P_dev[confirm500]",), cap=BMAX,
               orig_caps=(K16, K32, K64, BMAX), bf=(K64,), only=cids, parent=True, parent_blocks=[0],
               tag="confirm", ids=ids, phase="e2")


# ---------------------------------------------------------------- stop rule: cost extrapolation (02 §8)
PLAN_GPU_H = {"e2_sessions": 30.0, "e2_score": 275.0}
STOP_FACTOR = 1.2
PARENT_EQUIV = 4           # the parent's 16 samples per item = 4 candidates' worth of generation


def cost(out: Path, tsv: Path, mock: bool = False) -> dict:
    """Extrapolate the measured E2 cost of the finished groups to all 6 and compare with the plan × 1.2 (02 §8 stop
    rule). Reads no score. Sessions: mean GPU-h per group × 6. Scoring (impl-00 round 1, agy CRITICAL-1): one unit
    price per scored candidate-equivalent, where the parent (16 samples = PARENT_EQUIV candidates of 4 samples, scored
    once for all groups) and group 1's single zero_like diagnostic are one-off terms, not multiplied by 6; the main
    arms are extrapolated with the usable rate observed so far (unusable candidates are never scored). Only rows of the
    current mode are used (mock rows are not GPU time); repeated rows of one label (a resumed run) are summed."""
    cj = json.loads((out / "candidates.json").read_text())
    rows = [x.split("\t") for x in tsv.read_text().splitlines()[1:] if x.strip()]
    is_mock = [len(r) > 6 and r[6].strip() == "1" for r in rows]
    mock_rows = sum(is_mock)
    rows = [r for r, m in zip(rows, is_mock) if m == bool(mock)]
    sess: dict = {}
    for r in rows:
        if r[0].startswith("e2_sessions_g"):
            sess[r[0]] = sess.get(r[0], 0.0) + float(r[3])
    score_h = sum(float(r[3]) for r in rows if r[0] == "e2_score")
    groups = sorted({r["group"] for r in cj["candidates"]})
    main = [r for r in cj["candidates"] if r["arm"] not in ("zero", "shorten")]
    usable_main = sum(1 for r in main if r.get("usable"))
    usable_zero = sum(1 for r in cj["candidates"] if r["arm"] == "zero" and r.get("usable"))
    parent_done = (out / "gen" / "parent" / "records.jsonl").exists()
    parent_eq = PARENT_EQUIV if parent_done else 0
    units = parent_eq + usable_zero + usable_main
    unit = score_h / units if units else None
    est_sess = (sum(sess.values()) / len(sess)) * 6 if sess else None
    est_score = (unit * (parent_eq + usable_zero + usable_main / max(len(groups), 1) * 6)) if unit is not None else None
    rep = {"groups_done": groups, "mode": "mock" if mock else "gpu", "mock_rows_in_tsv": mock_rows,
           "sessions_gpu_h": sess, "score_gpu_h": score_h, "usable_main": usable_main, "usable_zero": usable_zero,
           "parent_candidate_equivalents": parent_eq, "unit_gpu_h_per_candidate": unit,
           "est_sessions_6": est_sess, "est_score_6": est_score,
           "plan": PLAN_GPU_H, "limit": {k: v * STOP_FACTOR for k, v in PLAN_GPU_H.items()}}
    over = [k for k, v in (("e2_sessions", est_sess), ("e2_score", est_score))
            if v is not None and v > PLAN_GPU_H[k] * STOP_FACTOR]
    rep["over_1p2x"] = over
    # random 24 -> 12 keeps W_4 (exactly 4 per group): 4 in groups 1-3, none in 4-6; E0 − random is then read over
    # groups 1-3 only (impl-00 round 2, codex MAJOR-5 / claude N7: not 2 per group, which would compare W_2 with W_4)
    rep["advice"] = ("tell the author first, then cut in order: random 24 -> 12 = 4 in groups 1-3, 0 in groups 4-6 "
                     "(FW01_RANDOM_LIKE=4 bash scripts/fw01/e2_sessions.sh 3; FW01_RANDOM_LIKE=0 bash "
                     "scripts/fw01/e2_sessions.sh 4 5 6; E0 − random then reads groups 1-3), then the E1 thinking-off "
                     "and adapter-bridge columns if E1 has not run yet" if over else "within 1.2 × plan: run groups 3-6")
    (out / "cost_extrapolation.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("collect")
    a1.add_argument("--runs", nargs="+", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--phase", choices=PHASES, help="expected phase (checked against the run configs)")
    a2 = sub.add_parser("cost")
    a2.add_argument("--out", required=True)
    a2.add_argument("--gpu-hours", required=True)
    a2.add_argument("--mock", action="store_true", help="use the mock rows of the tsv (laptop test)")
    for name in ("run", "confirm"):
        a = sub.add_parser(name)
        a.add_argument("--out", required=True)
        a.add_argument("--gpus", default="0,1,2,3,4,5,6")
        a.add_argument("--model", help="base model (name or path): only CHECKED against the runs' locked model_path "
                                       "(a mismatch is an error, audit-01 #11)")
        a.add_argument("--concurrency", type=int, default=32, help="requests in flight per replica (each n = 4)")
        a.add_argument("--timeout", type=float, default=6 * 3600)
        a.add_argument("--mock", action="store_true")
        if name == "confirm":
            a.add_argument("--cids", help="subset of the frozen confirm_list.json (default: all of it)")
        else:
            a.add_argument("--only", help="comma-separated candidate names (default: all)")
            a.add_argument("--no-parent", action="store_true")
            a.add_argument("--guard-only", action="store_true", help="degeneracy guard only, no scoring")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        collect([Path(x).resolve() for x in a.runs], Path(a.out), a.phase)
        return 0
    if a.cmd == "cost":
        rep = cost(Path(a.out), Path(a.gpu_hours), mock=a.mock)
        return 3 if rep["over_1p2x"] else 0
    gpus = [int(x) for x in a.gpus.split(",") if x != ""]
    if a.cmd == "run":
        meta = run(Path(a.out), gpus, a.model, a.mock, a.concurrency, a.timeout,
                   only=a.only.split(",") if a.only else None, parent=not a.no_parent, guard_only=a.guard_only)
    else:
        meta = confirm(Path(a.out), a.cids.split(",") if a.cids else None, gpus, a.model, a.mock, a.concurrency,
                       a.timeout)
    return 2 if meta.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
