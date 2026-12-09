"""Degeneracy guard v3 at scoring time (research-plan/iter-1 plan §3.1, C1; smoke check 6, plan §4.1).

The rule lives in fw01/degeneracy.py (calibrate_v3 / verdict_v3; the v2 rule there stays for FW-01). This module runs
it on the servers:

  calibrate()   the parent (base model, no adapter) answers the 20 prompts V3_PARENT_RUNS = 8 times (greedy, 16,384
                tokens; the runs go round robin over the replicas, so replica-to-replica nondeterminism is part of the
                calibration); stable set = prompts fine in all 8 runs; < 12 stable prompts stops with an error. Written
                once to <OUT>/guard/calibration_v3.json; every later scoring stage loads it and verifies its hash.
  check()       each buildable adapter answers the stable prompts once on its own replica; rejected iff bad on >= 3.
                Cached in <score>/degeneracy_v3.jsonl per (name, replica, DEPLOYED adapter content digest,
                calibration hash): a re-exported adapter or another replica is checked again.
  stability()   smoke check 6: 7 zero adapters and 3 tiny random directions (||dW||/||W|| ~ 0.001) must all pass and a
                deliberately broken adapter (rank-8 random on every mlp.down_proj, ||dW||/||W|| = 2) must be rejected.

Mock mode (laptop): the parent is flaky on three prompts in a run-dependent pattern (stable set = 17 prompts), a near-zero
candidate is bad on at most 2 stable prompts (never rejected), names matching RSE_MOCK_GUARD_REJECT (regex) or
containing 'broken' are bad on every stable prompt (rejected).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from pathlib import Path

from fw01 import degeneracy as DG

BASE_NAME = "m0"
CALIB_NAME = "calibration_v3.json"
MOCK_FLAKY = {2: lambda k: k % 2 == 0, 8: lambda k: k % 3 == 0, 11: lambda k: k == 5}


def _h(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- mock answers
def mock_parent_run(k: int) -> list:
    return [("cap" if (i in MOCK_FLAKY and MOCK_FLAKY[i](k)) else None) for i in range(len(DG.PROMPTS))]


def mock_candidate(name: str, stable: list[int]) -> list:
    pat = os.environ.get("RSE_MOCK_GUARD_REJECT")
    if "broken" in name or (pat and re.search(pat, name)):
        return ["empty"] * len(stable)
    n_bad = _h("mockguard", name) % 3                        # 0, 1 or 2 flaky answers: never rejected
    bad = {stable[(_h("mockguard-p", name, j) % len(stable))] for j in range(n_bad)}
    return [("cap" if i in bad else None) for i in stable]


# ---------------------------------------------------------------- calibration
def load_calibration(path: Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"rse.degen: no guard calibration at {p} (run the guard-calibrate step of the smoke stage)")
    cal = json.loads(p.read_text())
    try:
        DG.verify_calibration(cal)
    except DG.CalibrationError as e:
        raise SystemExit(f"rse.degen: {p}: {e}") from None
    return cal


async def _parent_runs(srvs, mock: bool) -> list:
    if mock:
        return [mock_parent_run(k) for k in range(DG.V3_PARENT_RUNS)]
    import httpx

    from fw01 import gen as G
    eps = [G.Endpoint(s.endpoint, 20) for s in srvs]
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=None), trust_env=False) as client:
        return list(await asyncio.gather(*(DG.answers(client, eps[k % len(eps)], BASE_NAME, decoding=DG.DECODING_V3)
                                           for k in range(DG.V3_PARENT_RUNS))))


def calibrate(out_file: Path, srvs, mock: bool) -> dict:
    """The calibration (computed once; an existing file is verified and reused)."""
    out_file = Path(out_file)
    if out_file.exists():
        return load_calibration(out_file)
    runs = asyncio.run(_parent_runs(srvs, mock))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        cal = DG.calibrate_v3(runs)
    except DG.CalibrationError as e:
        (out_file.parent / "calibration_v3.FAILED.json").write_text(json.dumps({"parent_runs": runs, "error": str(e)},
                                                                               indent=1))
        raise SystemExit(f"rse.degen: guard calibration failed: {e}") from None
    cal["mock"] = bool(mock)
    tmp = out_file.with_name(out_file.name + ".tmp")          # atomic: a file that exists is a whole calibration
    tmp.write_text(json.dumps(cal, indent=1))
    os.replace(tmp, out_file)
    return cal


# ---------------------------------------------------------------- candidate verdicts
async def _answers(client, ep, name, cal):
    return await DG.answers(client, ep, name, decoding=DG.DECODING_V3, prompts=DG.stable_prompts(cal))


def guard_key(r: dict) -> str:
    return f"{r['name']}@{r.get('replica')}"


def deployed_digest(adapter_dir, mock: bool, row: dict | None) -> str | None:
    """Content digest of the adapter as deployed (the exported PEFT dir); None when there is none."""
    if not adapter_dir or not Path(adapter_dir).exists():
        return None
    h = hashlib.sha256()
    for f in sorted(x for x in Path(adapter_dir).rglob("*") if x.is_file() and x.name != "rse_digest.txt"):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


async def check(srvs, rows: list[dict], out: Path, cal: dict, mock: bool) -> dict:
    """{name@replica: verdict} for every row with buildable True (rows: name, buildable, replica, digest = deployed
    content digest)."""
    path = Path(out) / "degeneracy_v3.jsonl"
    ctl_path = Path(out) / "guard_controls.jsonl"
    controls = {guard_key(r) for r in rows if r.get("control")}
    want = {guard_key(r): r.get("digest") for r in rows}
    done = {}
    if path.exists():
        for x in path.read_text().splitlines():
            if x.strip():
                v = json.loads(x)
                k = v.get("key") or f"{v.get('name')}@{v.get('replica')}"
                if k in controls or v.get("control"):
                    continue                  # controls are never reused: their verdict is from THIS server process
                if k in want and want[k] is not None and v.get("digest") == want[k] and v.get("calibration") == cal["hash"]:
                    done[k] = v
    todo = [r for r in rows if r["buildable"] and guard_key(r) not in done]
    # controls run interleaved with the candidates in the same batch (not queued after them): deterministic mix
    todo.sort(key=lambda r: _h("guard-order", r["name"], r.get("replica")))
    proc = f"{os.getpid()}@{time.time():.0f}"
    if mock:
        for r in todo:
            v = DG.verdict_v3(mock_candidate(r["name"], cal["stable"]), cal)
            v.update(name=r["name"], replica=r.get("replica"), key=guard_key(r), digest=r.get("digest"),
                     control=bool(r.get("control")), process=proc)
            done[guard_key(r)] = v
    elif todo:
        import httpx

        from fw01 import gen as G
        eps = [G.Endpoint(s.endpoint, 16) for s in srvs]
        async with httpx.AsyncClient(limits=httpx.Limits(max_connections=None), trust_env=False) as client:
            async def one(r):
                ep = eps[r["replica"]] if r.get("replica") is not None else eps[0]
                v = DG.verdict_v3(await _answers(client, ep, r["name"], cal), cal)
                v.update(name=r["name"], replica=r.get("replica"), key=guard_key(r), digest=r.get("digest"),
                         control=bool(r.get("control")), process=proc)
                with open(ctl_path if r.get("control") else path, "a") as f:
                    f.write(json.dumps(v) + "\n")
                done[guard_key(r)] = v
            await asyncio.gather(*(one(r) for r in todo))
    if mock:
        path.write_text("".join(json.dumps(v) + "\n" for v in done.values() if not v.get("control")))
        with open(ctl_path, "a") as f:
            f.write("".join(json.dumps(v) + "\n" for v in done.values() if v.get("control")))
    return done


# ---------------------------------------------------------------- smoke check 6
def tiny_and_broken(store, seeds=(1, 2, 3), rel_tiny: float = 1e-3, rel_broken: float = 2.0):
    """3 tiny random LoRAs (rank 1 on 8 mlp.down_proj modules spread over depth, ||dW||/||W|| = rel_tiny each) and one
    broken LoRA (rank 8 random on every mlp.down_proj, ||dW||/||W|| = rel_broken)."""
    import torch

    from lora_code.primitives.lora import LoRA
    downs = [m for m in store.modules() if m.endswith("mlp.down_proj")]
    pick = [downs[int(round(k * (len(downs) - 1) / 7))] for k in range(8)] if len(downs) >= 8 else downs

    def rnd(mods, rank, rel, seed):
        g = torch.Generator().manual_seed(seed)
        lo = LoRA(meta={"rse": "guard_stability", "seed": seed, "rel": rel})
        for m in mods:
            out_f, in_f = store.shape(m)
            A = torch.randn((rank, in_f), generator=g)
            B = torch.randn((out_f, rank), generator=g)
            tmp = LoRA({m: (A, B)})
            B = B * (rel * float(store.norm(m)) / max(float(tmp.fro_norm(m)), 1e-30))
            lo.add(m, A, B)
        return lo
    tiny = [rnd(pick, 1, rel_tiny, 9000 + s) for s in seeds]
    return tiny, rnd(downs, 8, rel_broken, 9999)


def stability_names(n_zero: int = 7) -> dict:
    """name -> kind of the adapters of check 6."""
    out = {f"zero_r{k}": "zero" for k in range(n_zero)}
    out.update({f"tiny_{k}": "tiny" for k in range(3)})
    out["guard_broken"] = "broken"
    return out


def stability_report(verdicts: dict, names: dict) -> dict:
    rows = []
    ok = True
    for n, kind in names.items():
        v = verdicts.get(n) or {}
        want_reject = kind == "broken"
        good = bool(v) and bool(v.get("reject")) == want_reject
        ok &= good
        rows.append({"name": n, "kind": kind, "n_bad": v.get("n_bad"), "reject": v.get("reject"),
                     "expected_reject": want_reject, "ok": good})
    return {"pass": bool(ok), "rows": rows}


def stability(out_dir: Path, srvs, cal: dict, mock: bool, replica_of: dict | None = None) -> dict:
    """Run check 6 on adapters already loaded under stability_names() (real) or mock; writes guard_stability.json."""
    names = stability_names()
    ad = Path(out_dir) / "adapters"
    rows = [{"name": n, "buildable": True, "replica": (replica_of or {}).get(n), "control": True,
             "digest": deployed_digest(ad / ("zero" if n.startswith("zero_r") else n), mock, None) or f"mock:{n}"}
            for n in names]
    v = asyncio.run(check(srvs, rows, Path(out_dir), cal, mock))
    rep = stability_report({r["name"]: v.get(guard_key(r)) for r in rows}, names)
    rep.update(calibration=cal["hash"], stable=cal["stable"], parent_bad_per_run=cal.get("parent_bad_per_run"),
               mock=bool(mock))
    tmp = Path(out_dir) / (STABILITY + ".tmp")
    tmp.write_text(json.dumps(rep, indent=1))
    os.replace(tmp, Path(out_dir) / STABILITY)
    return rep


# ---------------------------------------------------------------- completion states (audit round 2 B5)
STABILITY = "guard_stability.json"


def state(guard_dir: Path, run_dir: Path) -> dict:
    """Three separately verifiable completion states of the guard step:
      calibration   missing | complete | invalid      (calibration_v3.json re-derives its stable set)
      lock_binding  missing | complete | mismatch     (run lock guard_calibration == the calibration's hash)
      stability     missing | passed | failed | stale (guard_stability.json of THIS calibration)
    complete = calibration complete, lock bound, stability passed."""
    from rse import runlock as RL
    g = Path(guard_dir)
    st = {"calibration": "missing", "lock_binding": "missing", "stability": "missing", "hash": None}
    cp = g / CALIB_NAME
    if cp.exists():
        try:
            st["hash"] = load_calibration(cp)["hash"]
            st["calibration"] = "complete"
        except SystemExit:
            st["calibration"] = "invalid"
    locked = RL.load(run_dir).get("guard_calibration")
    if locked is not None:
        st["lock_binding"] = "complete" if locked == st["hash"] else "mismatch"
    sp = g / STABILITY
    if sp.exists():
        rep = json.loads(sp.read_text())
        st["stability"] = ("stale" if rep.get("calibration") != st["hash"] or st["hash"] is None
                           else ("passed" if rep.get("pass") else "failed"))
    st["complete"] = (st["calibration"] == "complete" and st["lock_binding"] == "complete"
                      and st["stability"] == "passed")
    return st


def require_state(guard_dir: Path, run_dir: Path) -> dict:
    st = state(guard_dir, run_dir)
    if not st["complete"]:
        raise SystemExit(f"rse.degen: the guard step is not complete ({ {k: st[k] for k in ('calibration', 'lock_binding', 'stability')} }); "
                         "run 00_smoke.sh (it completes the missing step; a failed stability check stops the run)")
    return st


def run_calibration(out_dir: Path, model_path: str | None, gpus: list[int], mock: bool, run_dir: Path | None = None) -> dict:
    """guard-calibrate, resumable step by step (audit round 2 B5): whichever of calibration / run-lock binding /
    stability is missing is done now; a FAILED stability check stands and stops immediately (exit 1, nothing else is
    run; move the guard dir aside to start over); an invalid calibration, a lock bound to another calibration or a
    stability report of another calibration is refused. Servers start only when calibration or stability is missing."""
    from rse import config as C
    from rse import runlock as RL
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if run_dir is None:
        raise SystemExit("rse.degen: guard-calibrate needs the run dir (run lock)")
    st = state(out_dir, run_dir)
    if st["stability"] == "failed":
        return {"calibration": st["hash"], "stable": None, "stability_pass": False, "state": st,
                "stopped": "the stability check of this calibration failed earlier: stop (nothing was rerun)"}
    bad = [k for k, v in (("calibration", "invalid"), ("lock_binding", "mismatch"), ("stability", "stale"))
           if st[k] == v]
    if bad:
        raise SystemExit(f"rse.degen: guard step state {st}: {bad} -- refusing (investigate; a new RSE_OUT starts over)")
    if st["complete"]:
        cal = load_calibration(out_dir / CALIB_NAME)
        return {"calibration": cal["hash"], "stable": cal["stable"], "stability_pass": True, "state": st,
                "skipped": "complete"}
    srvs, rep_of = [], {}
    rt = None
    need_servers = st["calibration"] == "missing" or st["stability"] == "missing"
    try:
        if need_servers and not mock:
            C.gdn_backend()
            from fw01.score import start_servers
            from lora_code.primitives.lora import save_peft
            from lora_code.primitives.weights import WeightStore
            from rsicore.config import resolve_model

            from rse.score import MAX_LORAS, zero_lora
            mp = Path(resolve_model(str(model_path)))
            store = WeightStore(mp)
            ad = out_dir / "adapters"
            zl, _ = zero_lora(mp)
            save_peft(zl, ad / "zero", store, base_model=str(mp), dtype="bfloat16")
            tiny, broken = tiny_and_broken(store)
            for k, lo in enumerate(tiny):
                save_peft(lo, ad / f"tiny_{k}", store, base_model=str(mp), dtype="bfloat16")
            save_peft(broken, ad / "guard_broken", store, base_model=str(mp), dtype="bfloat16")
            # the same fixed --max-loras as every scoring launch (rse.score.MAX_LORAS; >= the 2 adapters per replica
            # loaded here; not part of the runtime identity): the later scoring starts can reuse the compile cache
            srvs = start_servers(mp, gpus, out_dir, max_loras=MAX_LORAS, extra=C.profile().server_args())
            n = len(srvs)
            for k in range(7):
                rep_of[f"zero_r{k}"] = k % n
                srvs[k % n].load_lora(f"zero_r{k}", ad / "zero")
            for k in range(3):
                rep_of[f"tiny_{k}"] = k % n
                srvs[k % n].load_lora(f"tiny_{k}", ad / f"tiny_{k}")
            rep_of["guard_broken"] = 3 % n
            srvs[3 % n].load_lora("guard_broken", ad / "guard_broken")
            from fw01 import gen as G
            rt = G.runtime_identity(srvs, False)
        elif need_servers:
            from rse.reference import mock_runtime
            rt = mock_runtime()
            for n in ("zero", "tiny_0", "tiny_1", "tiny_2", "guard_broken"):
                (out_dir / "adapters" / n).mkdir(parents=True, exist_ok=True)
                (out_dir / "adapters" / n / "adapter.json").write_text(json.dumps({"rse": n}))
        if rt is not None:
            RL.add(run_dir, "runtime", RL.runtime_key(rt, mock))
        cal = calibrate(out_dir / CALIB_NAME, srvs, mock)              # loads an existing (complete) calibration
        RL.add(run_dir, "guard_calibration", cal["hash"])              # the lock binding (once; another value refused)
        if state(out_dir, run_dir)["stability"] == "missing":
            rep = stability(out_dir, srvs, cal, mock, rep_of)
        else:
            rep = json.loads((out_dir / STABILITY).read_text())
    finally:
        if srvs:
            from rsicore.servers import stop_servers
            stop_servers(srvs)
    return {"calibration": cal["hash"], "stable": cal["stable"], "stability_pass": bool(rep["pass"]),
            "state": state(out_dir, run_dir)}
