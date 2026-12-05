"""FW-01 E0 smoke (02 E0 item 4; about 10 GPU-hours on 7 × B300).

    python -I fw01/smoke.py determinism --out OUT/e0_smoke --gpus 0,...,6 [--model qwen3.8-27b]
    python -I fw01/smoke.py calibrate   --out OUT/e0_smoke --gpus 0,...,6
    python -I fw01/analyze.py smoke     --dir OUT/e0_smoke                  # verdicts (A-1)

(o) determinism: batch size 1 (--max-num-seqs 1, one request in flight per replica), --enforce-eager, no prefix
    caching; the first 16 items of the smoke role, seed 42, n 4, generated once at 16k and once at B_max, each item
    pinned to the same replica in both runs. Pass = every 16k completion is a token-exact prefix of the B_max one
    (the pipeline itself, agy).
(i) recompute calibration: M_0 on the 200 smoke items × 4, normal serving flags: 16k twice (32 and 8 requests in
    flight per replica, i.e. different batching), B_max once. Pass = the 90% CI of the paired "16k read off B_max"
    minus "native 16k" difference in accuracy and in truncation rate lies inside ±1.0 point (16k vs 16k is the
    reference band); hard checks: token boundaries, EOS / length consistency, and the answer-region decoding that
    fw01.gen uses for the cut readings agrees with the server's own reasoning / content split at the job's cap
    (orig[cap] == orig_server, the rsicore 16k scorer's input). Token agreement is descriptive only.
    Extra checks (impl-00 round 1): 'dup' = 32 items × 2 seed blocks at 4k: no two samples of an item may share
    their first 512 tokens (seed blocks must not overlap); 'think_off' = 32 items × 4 at 8k with the model card's
    non-thinking decoding: no sample may emit </think>. The 64k / B_max price ratio is read off the B_max run's token
    counts (E0 rule "120k 单价 > 64k × 1.3").
(ii) the cost of one editing opportunity (2 sessions × 30 rounds + 2 candidates at 64k on P_sel ∪ P_eval) is measured
    with the session launcher and fw01/score.py (scripts/fw01/e0_smoke.sh); this module also records the unit price
    per sample at 16k and at B_max.
(iii) client timeouts: fw01.gen uses its own 4-8 h timeout; Paper B's ChatClient default (3600 s) only serves the
    16k screen answers and editor turns.
(iv) audit-02: `sandbox` = rsicore.sandbox.self_check() at the editors' two RLIMIT_AS values (8 / 16 GiB) with the
    base model dir (a real run fails on any reported failure); `adapters` = every LoRA module combination incl. a
    partial packed group (e.g. in_proj_qkv alone) and the E0 cost run's own adapters load in vLLM and generate (real
    runs only; mock: "not checked"). The calibration runs use split_check: the answer TEXT decoded from the ids is
    compared with the server's split on every sample, in all three stop states. Unit prices count the generation
    pass only (BF and failed blocks excluded).

    python -I fw01/smoke.py sandbox  --out OUT/e0_smoke [--mock]
    python -I fw01/smoke.py adapters --out OUT/e0_smoke --gpus 0 --cost-run RUNS/B_math_s42_fw01_e0_cost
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

from fw01 import gen as G  # noqa: E402
from fw01 import splits as S  # noqa: E402

from fw01.profile import BMAX, K16, K32, K64  # noqa: E402
NAME = "m0"
from fw01.profile import server_args as _sargs  # noqa: E402
BASE_ARGS = _sargs()[:6]
DET_ARGS = BASE_ARGS + ["--max-num-seqs", "1", "--enforce-eager", "--no-enable-prefix-caching"]
CAL_ARGS = BASE_ARGS + ["--max-num-seqs", "128"]
THINK_OFF_CARD = {"thinking": False, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}   # = e1.THINK_OFF


def _servers(model_path, gpus, out, args, mock):
    if mock:
        return []
    from rsicore.servers import VLLMServer, install_exit_handlers, start_all
    install_exit_handlers()
    srvs = [VLLMServer(model_path, NAME, [g], enable_lora=True, max_loras=1, max_lora_rank=64, extra_args=args,
                       seed=42, log_dir=out / "servers", ready_timeout_s=3600) for g in gpus]
    return start_all(srvs)


def _timed(jobs, eps, timeout, mock) -> tuple[float, list]:
    t0 = time.time()
    errs = asyncio.run(G.run_jobs(jobs, eps, timeout, mock=mock))
    return time.time() - t0, errs


def unit_cost(job_dir: Path, n_gpus: int, block_n: int = G.BLOCK_N) -> dict:
    """GPU-seconds per generated sample of one fw01.gen job from its meta.json: the GENERATION pass only (BF pass
    excluded) over the samples that pass actually produced (failed blocks excluded) (round-2 C-m4). A pass with
    failed requests still spent time on them: flagged, not silently averaged in."""
    m = json.loads((Path(job_dir) / "meta.json").read_text()) if (Path(job_dir) / "meta.json").exists() else {}
    n = int(m.get("blocks_generated") or 0) * block_n
    sec = m.get("gen_seconds")
    return {"gpu_seconds_per_sample": (float(sec) * n_gpus / n) if (sec is not None and n) else None,
            "gen_seconds": sec, "bf_seconds": m.get("bf_seconds"), "samples_generated": n,
            "blocks_failed": m.get("blocks_failed"), "contaminated_by_errors": bool(m.get("blocks_failed"))}


def determinism(a) -> int:
    from rsicore.config import resolve_model
    from rsicore.servers import stop_servers
    out = Path(a.out) / "determinism"
    gpus = [int(x) for x in a.gpus.split(",")]
    ids = sorted(S.role("smoke"))[:16]
    model_path = resolve_model(a.model)
    srvs = _servers(model_path, gpus, out, DET_ARGS, a.mock)
    res = {"ids": ids, "args": DET_ARGS}
    n_err = 0
    try:
        eps = [G.Endpoint(s.endpoint, 1) for s in srvs]
        rt = G.runtime_identity(srvs, a.mock)          # audit-02 #16
        res["runtime"] = rt
        for cap in (K16, BMAX):
            specs = []
            for k in range(len(gpus)):
                part = ids[k::len(gpus)]
                if part:
                    specs.append({"model": NAME, "label": f"det_{cap}_r{k}", "dataset": "simple_math_pool",
                                  "ids": part, "out": str(out / f"cap{cap}" / f"r{k}"), "cap": cap, "blocks": [0],
                                  "seed": 42, "orig_caps": [K16], "bf": [], "endpoints": [k], "runtime": rt,
                                  "identity": f"m0:{G.model_fingerprint(model_path, a.mock)}"})
            sec, errs = _timed(G.build_jobs(specs, mock=a.mock), eps, a.timeout, a.mock)
            n_err += len(errs)
            res[f"cap{cap}"] = {"seconds": sec, "errors": len(errs)}
    finally:
        if srvs:
            stop_servers(srvs)
    (out / "determinism_meta.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 2 if n_err else 0


def calibrate(a) -> int:
    from rsicore.config import resolve_model
    from rsicore.servers import stop_servers
    out = Path(a.out) / "calibrate"
    gpus = [int(x) for x in a.gpus.split(",")]
    ids = sorted(S.role("smoke"))
    model_path = resolve_model(a.model)
    srvs = _servers(model_path, gpus, out, CAL_ARGS, a.mock)
    res = {"n_items": len(ids), "args": CAL_ARGS}
    try:
        n_err = 0
        rt = G.runtime_identity(srvs, a.mock)          # audit-02 #16
        res["runtime"] = rt
        # dup also runs the BF pass at its 4k cap (trigger 3,072): /tokenize + /v1/completions with integer token
        # ids is exercised before E1 needs it (impl-00 round 1, agy MINOR-2)
        runs = [("n16_c32", K16, 32, ids, [0], None, []), ("n16_c8", K16, 8, ids, [0], None, []),
                ("bmax", BMAX, 32, ids, [0], None, []),
                ("dup", 4096, 32, ids[:32], [0, 1], None, [4096]),
                ("think_off", 8192, 32, ids[:32], [0], THINK_OFF_CARD, [])]
        for label, cap, conc, rids, blocks, dec, bf in runs:
            eps = [G.Endpoint(s.endpoint, conc) for s in srvs]
            # split_check (audit-02 #17): every native completion's answer region decoded from its token ids is
            # compared with the server's own split, in all three stop states
            spec = {"model": NAME, "label": label, "dataset": "simple_math_pool", "ids": rids, "out": str(out / label),
                    "cap": cap, "blocks": blocks, "seed": 42, "orig_caps": [K16, K32, K64], "bf": bf,
                    "identity": f"m0:{G.model_fingerprint(model_path, a.mock)}", "runtime": rt, "split_check": True}
            if dec:
                spec["decoding"] = dec
            sec, errs = _timed(G.build_jobs([spec], mock=a.mock), eps, a.timeout, a.mock)
            n_err += len(errs)
            uc = unit_cost(out / label, len(gpus))
            res[label] = {"seconds": sec, "errors": len(errs), "concurrency": conc, "cap": cap, "blocks": blocks,
                          "gpu_seconds_per_sample": uc["gpu_seconds_per_sample"], "unit_cost": uc,
                          "gpu_seconds_per_sample_wall_incl_bf": sec * len(gpus) / (len(rids) * 4 * len(blocks))}
    finally:
        if srvs:
            stop_servers(srvs)
    (out / "calibrate_meta.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 2 if n_err else 0


def self_check_failures(d) -> list[str]:
    """Failed entries of rsicore.sandbox.self_check()'s dict: an explicit ok / passed False, any entry that is False,
    a sub-dict with ok / passed False or an error, a non-empty 'errors' list."""
    if not isinstance(d, dict):
        return ["self_check did not return a dict"]
    bad = []
    verdict = [k for k in ("ok", "passed") if k in d]
    for k in verdict:
        if d[k] is not True:
            bad.append(k)
    if not verdict:     # no overall verdict: every boolean entry must be true (names like *_writable need one)
        bad += [k for k, v in d.items() if v is False]
    for k, v in d.items():
        if isinstance(v, dict) and (v.get("ok") is False or v.get("passed") is False or v.get("error")):
            bad.append(k)
    if d.get("errors"):
        bad += [f"errors: {e}" for e in (d["errors"] if isinstance(d["errors"], list) else [d["errors"]])]
    return sorted(set(str(x) for x in bad))


def sandbox(a) -> int:
    """Sandbox isolation self-check (audit-02 #11 / #12): rsicore.sandbox.self_check() (network namespace, RLIMIT_AS
    with torch importable under it, base model directory read-only, ...) when that function exists. Recorded in
    OUT/e0_smoke/sandbox/self_check.json; a real run fails on any reported failure or when the check is missing."""
    out = Path(a.out) / "sandbox"
    out.mkdir(parents=True, exist_ok=True)
    try:
        from rsicore import sandbox as SB
        fn = getattr(SB, "self_check", None)
    except ImportError as e:            # pragma: no cover - rsicore is part of the repo
        fn, SB = None, e
    res = {"mock": bool(a.mock), "available": fn is not None}
    if fn is None:
        res.update(result=None, failures=["rsicore.sandbox.self_check not available"])
    else:
        import inspect
        kw = {}
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        if "base_model_dir" in params:         # the base model directory must not be writable from a program
            try:
                from rsicore.config import resolve_model
                kw["base_model_dir"] = resolve_model(a.model)
            except Exception as e:  # noqa: BLE001
                if not a.mock:
                    res.update(result=None, failures=[f"base model {a.model} not resolvable: {e}"], passed=False)
                    (out / "self_check.json").write_text(json.dumps(res, indent=1, default=str))
                    print(json.dumps(res, default=str))
                    return 2
        # both limits the editors run under (base.yaml: editor.explore.mem_gb 8 for run_python, sandbox.mem_gb 16 for
        # the final program): torch must import under each
        mems = [float(x) for x in str(a.mem_gb).split(",") if x] if "mem_gb" in params else [None]
        res["kwargs"] = {k: str(v) for k, v in kw.items()}
        res["result"], res["failures"] = {}, []
        for mg in mems:
            key = "default" if mg is None else f"mem_gb={mg:g}"
            try:
                r = fn(**(dict(kw, mem_gb=mg) if mg is not None else kw))
                res["result"][key] = r
                res["failures"] += [f"{key}: {x}" for x in self_check_failures(r)]
            except Exception as e:  # noqa: BLE001
                res["result"][key] = None
                res["failures"].append(f"{key}: self_check raised {type(e).__name__}: {e}")
    # a mock (laptop) run only records the outcome; a real run needs a clean report
    res["passed"] = (not res["failures"]) if not a.mock else None
    (out / "self_check.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str))
    return 0 if (a.mock or res["passed"]) else 2


def probe_combos(store) -> dict:
    """{name: [module short names]}: every LoRA module combination the editors can write on this architecture, incl.
    partial packed groups (vLLM packs q/k/v, gate/up, in_proj_qkv/in_proj_z, in_proj_b/in_proj_a; an adapter with
    only some members, e.g. in_proj_qkv alone, failed to load in some vLLM versions; audit-02 #21): each leaf alone,
    each full packed group, the script arm's set, and all leaves together; on one full-attention and one Gated
    DeltaNet layer."""
    from lora_code.primitives.naming import LEAVES, VLLM_PACKED, make_short, parse_short
    layers = {}
    for m in store.modules():
        layer, block, leaf = parse_short(m)
        layers.setdefault(block, set()).add(layer)
    la = min(layers.get("self_attn") or layers.get("mlp") or {0})
    lg = min(layers.get("linear_attn") or {la})
    at = {"self_attn": la, "linear_attn": lg, "mlp": la}
    combos = {f"leaf_{leaf}": [make_short(at[b], leaf)] for leaf, (b, _) in LEAVES.items() if b in layers}
    for pk, members in VLLM_PACKED.items():
        if all(LEAVES[x][0] in layers for x in members):
            combos[f"packed_{pk}"] = [make_short(at[LEAVES[x][0]], x) for x in members]
    combos["script_arm"] = [make_short(la, "down_proj"), make_short(la, "o_proj"), make_short(lg, "down_proj"),
                            make_short(lg, "out_proj")]
    combos["all_leaves"] = sorted({make_short(at[b], leaf) for leaf, (b, _) in LEAVES.items() if b in layers}
                                  | {make_short(lg, "down_proj")})
    return {k: [m for m in v if store.has(m)] for k, v in combos.items()}


def adapters(a) -> int:
    """E0 smoke check (audit-02 #21, real runs only): every module combination of probe_combos() -- and every
    adapter the E0 cost run's editors actually wrote (--cost-run) -- is exported as a PEFT adapter, loaded into a
    vLLM replica of M_0 (the E2 scoring flags: LoRA rank <= 64) and must generate. Mock: recorded as not checked."""
    out = Path(a.out) / "adapters"
    out.mkdir(parents=True, exist_ok=True)
    if a.mock:
        res = {"checked": False, "mock": True, "note": "not checked (mock: no vLLM)", "passed": None}
        (out / "adapter_probe.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        return 0
    import httpx
    import torch

    from lora_code.primitives.lora import LoRA, save_peft
    from lora_code.primitives.weights import WeightStore
    from rsicore.config import resolve_model
    from rsicore.servers import VLLMServer, install_exit_handlers, stop_servers
    model_path = resolve_model(a.model)
    store = WeightStore(model_path)
    g = torch.Generator().manual_seed(0)
    todo = {}
    for name, mods in probe_combos(store).items():
        lo = LoRA()
        for m in mods:
            o, i = store.shape(m)
            lo.factors[m] = (torch.randn(8, i, generator=g) * 0.01, torch.randn(o, 8, generator=g) * 1e-4)
        d = out / "peft" / name
        save_peft(lo, d, store, base_model=str(model_path), dtype="bfloat16")
        todo[name] = {"path": d, "modules": mods}
    if a.cost_run:          # the editors' own adapters (E0 cost run): the combinations actually used
        for p in sorted(Path(a.cost_run).glob("gen_*/candidates.jsonl")) + \
                sorted(Path(a.cost_run).glob("gen_*/fw01_arms.jsonl")):
            for line in p.read_text().splitlines():
                r = json.loads(line) if line.strip() else {}
                art = r.get("artifact") or {}
                if art.get("path") and int(art.get("modules") or 0) > 0:
                    lo = LoRA.load_raw(Path(art["path"]))
                    d = out / "peft" / f"cand_{r['cid']}"
                    save_peft(lo, d, store, base_model=str(model_path), dtype="bfloat16")
                    todo[f"cand_{r['cid']}"] = {"path": d, "modules": lo.modules()}
    install_exit_handlers()
    srv = VLLMServer(model_path, NAME, [int(a.gpus.split(",")[0])], enable_lora=True, max_loras=1, max_lora_rank=64,
                     extra_args=BASE_ARGS + ["--max-num-seqs", "8"], seed=42, log_dir=out / "servers",
                     ready_timeout_s=3600)
    results = {}
    try:
        srv.start()
        for name, t in todo.items():
            r = {"modules": len(t["modules"]),
                 "leaves": sorted({m.rsplit(".", 1)[-1] for m in t["modules"]})}
            try:
                srv.load_lora(name, t["path"])
                resp = httpx.post(srv.endpoint + "/chat/completions", timeout=600, trust_env=False,
                                  json={"model": name, "messages": [{"role": "user", "content": "What is 2 + 3?"}],
                                        "max_tokens": 16, "temperature": 0.0, "return_token_ids": True,
                                        "chat_template_kwargs": {"enable_thinking": False}})
                ch = (resp.json().get("choices") or [{}])[0] if resp.status_code == 200 else {}
                r.update(loaded=True, status=resp.status_code, generated=len(ch.get("token_ids") or []),
                         ok=resp.status_code == 200 and bool(ch.get("token_ids")))
                if resp.status_code != 200:
                    r["error"] = resp.text[:400]
            except Exception as e:  # noqa: BLE001
                r.update(ok=False, error=f"{type(e).__name__}: {str(e)[:400]}")
            finally:
                try:
                    srv.unload_lora(name)
                except Exception as e:  # noqa: BLE001
                    r["unload_error"] = str(e)[:200]
            results[name] = r
    finally:
        stop_servers([srv])
    res = {"checked": True, "mock": False, "runtime": G.runtime_identity([srv]), "results": results,
           "failed": sorted(k for k, v in results.items() if not v.get("ok")),
           "passed": bool(results) and all(v.get("ok") for v in results.values())}
    (out / "adapter_probe.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("checked", "failed", "passed")}))
    return 0 if res["passed"] else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("determinism", "calibrate", "sandbox", "adapters"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--gpus", default="0,1,2,3,4,5,6")
        s.add_argument("--model", default="qwen3.8-27b")
        s.add_argument("--timeout", type=float, default=8 * 3600)
        s.add_argument("--mock", action="store_true")
        if name == "adapters":
            s.add_argument("--cost-run", help="E0 cost run dir: its editors' adapters are load-tested too")
        if name == "sandbox":
            s.add_argument("--mem-gb", default="8,16", help="program RLIMIT_AS values to test, GiB (editor.explore "
                                                             "8, sandbox 16)")
    a = ap.parse_args(argv)
    return {"determinism": determinism, "calibrate": calibrate, "sandbox": sandbox, "adapters": adapters}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
