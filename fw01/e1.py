"""FW-01 E1: endpoint reproduction and the budget ladder (02 E1). One launch per model (7 replicas, one per GPU).

    python -I fw01/e1.py run --key m0    --model qwen3.8-27b       --out OUT/e1 --gpus 0,...,6 \
                             [--bridge-adapters C1.safetensors C2.safetensors C3.safetensors]
    python -I fw01/e1.py run --key m_end --model /path/to/merged_M_end --out OUT/e1 --gpus 0,...,6
    python -I fw01/e1.py run --key m1    --model /path/to/merged_M_1   --out OUT/e1 --gpus 0,...,6
    python -I fw01/e1.py merge --base qwen3.8-27b --adapters C1.safetensors [C2 ...] --out /path/to/merged \
                               [--device cuda] [--pilot-models DIR1 - DIR3 | --expect-digests FILE] [--accept-mismatch]
    python -I fw01/e1.py sum-adapter --adapters C1 C2 C3 --rank 64 --out OUT/e3c/m_end_r64.safetensors   # E3(c)
    python -I fw01/e1.py verify-sum-adapter --adapters C1 C2 C3 --rank 64 --out OUT/e3c/m_end_r64.safetensors

audit-02 #15: merge records its device (default cuda, as the pilot's merge.gpu) and compares the rebuilt tensors'
digests with the pilot's when given (exit 5 on a mismatch unless --accept-mismatch; E1 run refuses an unaccepted
mismatching rebuild); sum-adapter works module by module (thin SVD, never the dense update), reports the truncation
error of EVERY input module (dropped ones included) and the bf16 error, records the input digests, and reuses an
existing output only when it was built from exactly these inputs.

What each launch generates (P_dev = fw01 role P_dev 1,500 + simple_math_test 500, 02 §2 主面板):
  main ladder   P_dev, thinking on, B_max (122,880) × 4, seed 42 (m0 also seed 542 = A/A: seeds 542..545 share no
                sample seed with 42..45, fw01.gen block seeds); 16k / 32k / 64k cut from the same trajectory (orig +
                strict columns), BF-64k on P_dev; BF-16k on the test 500 (RP bridge)
  thinking off  m0 and m_end only: (a) the model card's non-thinking sampling, (b) the thinking sampling with thinking
                switched off (single factor); P_dev × 4, seed 42, cap 32k
  adapter sum   m0 only, when --bridge-adapters is given: M_0 + C_1 + C_2 + C_3 served as one concatenated LoRA,
                test 500, B_max × 4, seed 42 (merged weights vs adapter sum, 02 E1)
Every model is served with the same flags (LoRA enabled, max rank 256) so the endpoints share one decoding path.
--bmax-subset N (E0 decision rule "120k 单价 > 64k × 1.3"): only N items of the whole 2,000-item panel (P_dev ∪ test,
                drawn with a fixed seed) at B_max, the rest at 64k; the B_max readings and δ_B use that subset only.
Outputs: OUT/<key>/<job>/ (fw01.gen records), OUT/<key>/e1_meta.json, OUT/<key>/servers/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import gen as G  # noqa: E402
from fw01 import splits as S  # noqa: E402

BMAX, K64, K32, K16 = 122880, 65536, 32768, 16384
SERVER_ARGS = ["--rsi-gpu-memory-gib", "220", "--gpu-memory-utilization", "0.81", "--max-model-len", "131072",
               "--max-num-seqs", "128"]
NAME = "e1model"
# thinking-off decodings. (a) is Qwen3's published non-thinking recommendation; CHECK it against the served model's
# card (README in the model dir) before the run and record what was used (run_report). (b) = the thinking sampling.
THINK_OFF = {"off_card": {"thinking": False, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0},
             "off_same": {"thinking": False, "temperature": 0.6, "top_p": 0.95, "top_k": 20}}
SEEDS = {"m0": [42, 542]}          # A/A seed 542, not 43 (43 would reuse sample seeds 43..45, impl-00 round 1)
AA_SEED = 542
BMAX_SUBSET_SEED = "fw01:e1:bmax_subset:panel2000"
THINK_OFF_KEYS = ("m0", "m_end")


def concat_adapters(paths: list[Path], out: Path, model_path: Path) -> Path:
    """M_0 + C_1 + ... as ONE LoRA (ranks concatenated per module; each C_i's scale is folded into its B), PEFT dir."""
    from lora_code.primitives.lora import LoRA, save_peft
    from lora_code.primitives.weights import WeightStore
    tot = LoRA(meta={"fw01": "adapter_sum", "parts": [str(p) for p in paths]})
    for p in paths:
        lo = LoRA.load_raw(Path(p))
        for m in lo.modules():
            A, B = lo.factors[m]
            tot.add(m, A, B)
    if tot.max_rank() > 256:
        raise SystemExit(f"adapter sum rank {tot.max_rank()} > 256 (vLLM max_lora_rank)")
    save_peft(tot, out, WeightStore(model_path), base_model=str(model_path), dtype="bfloat16")
    return out


def check_context(model_path: Path, cap: int) -> None:
    from rsicore.servers import model_max_positions
    mp = model_max_positions(model_path)
    if mp is not None and mp < cap + 4096:
        raise SystemExit(f"{model_path}: max_position_embeddings {mp} < B_max {cap} + prompt room; pass --bmax "
                         f"(and record the change in run_report) or serve with a longer context")


def bmax_split(n_subset: int) -> dict:
    """{dataset: (ids at B_max, ids at 64k)} over the whole panel (P_dev 1,500 + test 500). n_subset = 0: all at B_max.
    The subset is drawn from the 2,000 panel ids together (impl-00 round 1, codex #14 / claude M10), so P_dev and test
    keep their shares and the B_max readings are a random sample of the panel."""
    pdev, test = S.role("P_dev"), S.panel_test_ids()
    parts = {"simple_math_pool": sorted(pdev), "simple_math_test": sorted(test)}
    if not n_subset:
        return {ds: (ids, []) for ds, ids in parts.items()}
    allids = [(ds, i) for ds, ids in parts.items() for i in ids]
    pick = set(random.Random(BMAX_SUBSET_SEED).sample(allids, int(n_subset)))
    return {ds: (sorted(i for i in ids if (ds, i) in pick), sorted(i for i in ids if (ds, i) not in pick))
            for ds, ids in parts.items()}


PART = {"simple_math_pool": "pdev", "simple_math_test": "test"}
BF_CAPS = {"simple_math_pool": [K64], "simple_math_test": [K16, K64]}


def jobs_for(key: str, out: Path, bmax: int, bmax_subset: int, bridge: bool, identity: str | None = None,
             bridge_identity: str | None = None) -> list[dict]:
    pdev, test = S.role("P_dev"), S.panel_test_ids()
    specs = []
    split = bmax_split(bmax_subset)
    caps = [K16, K32, K64, bmax]
    for seed in SEEDS.get(key, [42]):
        for ds, (hi_ids, lo_ids) in split.items():
            part = PART[ds]
            if hi_ids:
                specs.append({"model": NAME, "label": f"{part}_s{seed}", "dataset": ds, "ids": hi_ids,
                              "out": str(out / f"{part}_s{seed}"), "cap": bmax, "blocks": [0], "seed": seed,
                              "orig_caps": caps, "bf": BF_CAPS[ds]})
            if lo_ids:
                specs.append({"model": NAME, "label": f"{part}64_s{seed}", "dataset": ds, "ids": lo_ids,
                              "out": str(out / f"{part}64_s{seed}"), "cap": K64, "blocks": [0], "seed": seed,
                              "orig_caps": [K16, K32, K64], "bf": BF_CAPS[ds]})
    if key in THINK_OFF_KEYS:
        for name, dec in THINK_OFF.items():
            for ds, ids in (("simple_math_pool", pdev), ("simple_math_test", test)):
                specs.append({"model": NAME, "label": f"{name}_{ds}", "dataset": ds, "ids": ids,
                              "out": str(out / f"{name}_{PART[ds]}"), "cap": K32,
                              "blocks": [0], "seed": 42, "decoding": dec, "orig_caps": [K16, K32], "bf": []})
    if bridge:
        specs.append({"model": "adapter_sum", "tok_model": NAME, "label": "adapter_sum_test",
                      "dataset": "simple_math_test", "ids": test, "out": str(out / "adapter_sum_test"), "cap": bmax,
                      "blocks": [0], "seed": 42, "orig_caps": caps, "bf": [K16, K64]})
    for s in specs:
        # the job lock ties a records directory to the weights it was generated with: role + content fingerprint of
        # the checkpoint (and of the bridge adapters) (impl-00 round 2, codex / claude N3)
        s["identity"] = (bridge_identity if s["model"] == "adapter_sum" else identity) or key
    return specs


def run(a) -> int:
    from rsicore.config import resolve_model
    from rsicore.servers import VLLMServer, install_exit_handlers, start_all, stop_servers
    model_path = resolve_model(a.model)
    out = Path(a.out) / a.key
    out.mkdir(parents=True, exist_ok=True)
    gpus = [int(x) for x in a.gpus.split(",") if x != ""]
    if not a.mock:
        check_context(model_path, a.bmax)
    merge_rep = rebuilt_check(model_path)
    bridge = bool(a.bridge_adapters)
    if bridge and a.key != "m0":
        raise SystemExit("--bridge-adapters belongs to the m0 launch (M_0 + C_1 + C_2 + C_3)")
    ident = f"{a.key}:{G.model_fingerprint(model_path, a.mock)}"
    bident = (ident + ":" + ",".join(G.model_fingerprint(Path(x), a.mock) for x in a.bridge_adapters)) if bridge else None
    specs = jobs_for(a.key, out, a.bmax, a.bmax_subset, bridge, identity=ident, bridge_identity=bident)
    if a.only:
        keep = set(a.only.split(","))
        specs = [s for s in specs if s["label"] in keep]
    t0 = time.time()
    srvs = []
    try:
        if not a.mock:
            install_exit_handlers()
            srvs = [VLLMServer(model_path, NAME, [g], enable_lora=True, max_loras=1, max_lora_rank=256,
                               extra_args=SERVER_ARGS, seed=42, log_dir=out / "servers", ready_timeout_s=3600)
                    for g in gpus]
            start_all(srvs)
            if bridge:
                ad = concat_adapters([Path(x) for x in a.bridge_adapters], out / "adapter_sum", model_path)
                for s in srvs:
                    s.load_lora("adapter_sum", ad)
        rt = G.runtime_identity(srvs, a.mock)       # audit-02 #16: the serving runtime is part of the job lock
        specs = [dict(s, runtime=rt) for s in specs]
        jobs = G.build_jobs(specs, mock=a.mock)
        eps = [G.Endpoint(s.endpoint, a.concurrency) for s in srvs]
        errs = asyncio.run(G.run_jobs(jobs, eps, a.timeout, mock=a.mock))
    finally:
        if srvs:
            stop_servers(srvs)
    meta = {"key": a.key, "model_path": str(model_path), "identity": ident, "bmax": a.bmax, "bmax_subset": a.bmax_subset,
            "jobs": [s["label"] for s in specs], "seconds": round(time.time() - t0, 1),
            "gpu_hours": round((time.time() - t0) * len(gpus) / 3600, 2), "gpus": gpus, "errors": len(errs),
            "server_args": SERVER_ARGS, "think_off": THINK_OFF if a.key in THINK_OFF_KEYS else None,
            "bridge_adapters": a.bridge_adapters, "merge_report": merge_rep,
            "code": G.code_hash(), "code_manifest": G.code_manifest(),
            "mock": a.mock, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    prev = out / "e1_meta.json"
    hist = json.loads(prev.read_text()).get("history", []) if prev.exists() else []
    meta["history"] = hist + [{k: meta[k] for k in ("jobs", "seconds", "gpu_hours", "errors", "finished")}]
    prev.write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("key", "seconds", "gpu_hours", "errors")}))
    return 2 if errs else 0


def rebuilt_check(model_path: Path) -> dict | None:
    """A checkpoint rebuilt by `e1.py merge` carries fw01_merge_report.json: E1 refuses one whose tensor digests
    differ from the pilot's unless it was explicitly accepted as a stand-in (audit-02 #15); the verdict (incl.
    "pilot digests not given") goes into e1_meta.json."""
    p = Path(model_path) / "fw01_merge_report.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    out = {k: r.get(k) for k in ("pilot_check", "device", "pilot_mismatch_steps", "accepted_as_stand_in")}
    if r.get("pilot_mismatch_steps") and not r.get("accepted_as_stand_in"):
        raise SystemExit(f"{model_path}: rebuilt weights differ from the pilot's tensor digests "
                         f"(steps {r['pilot_mismatch_steps']}); rebuild with the pilot's merge device or rerun "
                         "`e1.py merge ... --accept-mismatch` to use them as a recorded stand-in")
    return out


def tensor_digests(model_dir: Path, keys: list[str]) -> dict:
    """sha256 (first 16 hex) of each named tensor's bytes in a safetensors checkpoint."""
    import hashlib
    import json as _json

    from safetensors import safe_open
    idx = Path(model_dir) / "model.safetensors.index.json"
    where = _json.loads(idx.read_text())["weight_map"] if idx.exists() else {k: "model.safetensors" for k in keys}
    out = {}
    by_file = {}
    for k in keys:
        by_file.setdefault(where[k], []).append(k)
    for f, ks in by_file.items():
        with safe_open(str(Path(model_dir) / f), framework="pt") as h:
            for k in ks:
                t = h.get_tensor(k)
                out[k] = hashlib.sha256(t.contiguous().view(-1).view(__import__("torch").uint8).numpy().tobytes()
                                        ).hexdigest()[:16]
    return out


def merge(a) -> int:
    """Rebuild a merged checkpoint along the chain's own path (02 E1: when the merged weights cannot be retrieved,
    re-merge along the original path and check the hash). The pilot chain merged one accepted LoRA per generation
    into the previous merged checkpoint (lora_code/run.py L836-837), each step rounded to the stored dtype, so this
    merges SEQUENTIALLY: base + C_1 -> step 1, step 1 + C_2 -> step 2, ... (impl-00 round 1, codex #3). Merging all
    adapters at once would round only once and give different bf16 weights. Every step writes its report and the
    per-tensor digests of the edited tensors; compare them with the pilot's records."""
    import torch

    from lora_code.primitives.lora import LoRA, merge_into_model
    from rsicore.config import resolve_model
    src = resolve_model(a.base)
    final = Path(a.out)
    # the pilot merged on its training GPU (lora_code/run.py: merge.gpu defaults to true, device = train_device()):
    # fp32 accumulation on CUDA and on CPU can round differently in bf16, so the device is a choice and is recorded
    # (audit-02 #15, agy P-M12 / Codex M19)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    expect = _expected_digests(a, len(a.adapters))
    steps, mismatch = [], []
    cur = src
    for k, p in enumerate(a.adapters, 1):
        lo = LoRA.load_raw(Path(p))
        dst = final if k == len(a.adapters) else final.parent / f"{final.name}_step{k}"
        rep = merge_into_model(lo, cur, dst, device=dev)
        keys = sorted(rep.get("modules", {}))
        dig = tensor_digests(dst, keys) if keys else {}
        want = expect.get(k) or {}
        cmp = {key: {"ours": dig.get(key), "pilot": v} for key, v in want.items() if dig.get(key) != v}
        steps.append({"step": k, "adapter": str(p), "lora_digest": lo.digest(), "src": str(cur), "out": str(dst),
                      "device": dev, "torch": torch.__version__,
                      "max_realised_rel_err": rep.get("max_realised_rel_err"), "tensor_digests": dig,
                      "pilot_digests_compared": len(want), "pilot_digest_mismatch": cmp,
                      "pilot_digest_source": (expect.get("source") or {}).get(k)})
        if want and cmp:
            mismatch.append(k)
        (dst / "fw01_merge_step.json").write_text(json.dumps(dict(steps[-1], report=rep), indent=1, default=str))
        cur = dst
    verdict = ("matches the pilot's tensor digests" if expect.get("any") and not mismatch else
               f"DIFFERS from the pilot's tensor digests at step(s) {mismatch}" if mismatch else
               "no pilot digests given: identity with the pilot's merged weights NOT verified")
    (final / "fw01_merge_report.json").write_text(json.dumps({"base": str(src), "sequential": True, "device": dev,
                                                              "steps": steps, "pilot_check": verdict,
                                                              "pilot_mismatch_steps": mismatch,
                                                              "accepted_as_stand_in": bool(mismatch and
                                                                                           a.accept_mismatch)},
                                                             indent=1, default=str))
    print(f"merged {len(steps)} LoRA(s) sequentially on {dev} into {final}; {verdict}; report fw01_merge_report.json "
          f"(intermediate steps kept next to it)")
    if mismatch and not a.accept_mismatch:      # never proceed silently with weights that are not the pilot's
        print("[fw01.e1] the rebuilt weights are not bit-identical to the pilot's; E1 must not use them as M_end / "
              "M_1 without a recorded decision (rerun with --accept-mismatch to mark them as a stand-in)",
              file=sys.stderr)
        return 5
    return 0


def _expected_digests(a, n: int) -> dict:
    """{step: {tensor key: digest}} the pilot's merged checkpoints give, when known: --pilot-models DIR ... (one per
    step, '-' for none; digests of the same tensors are read from them) and/or --expect-digests FILE (JSON
    {"1": {key: digest}, ...}, e.g. from an earlier fw01_merge_report)."""
    out = {"source": {}}
    if getattr(a, "expect_digests", None):
        d = json.loads(Path(a.expect_digests).read_text())
        if "steps" in d:                                   # an fw01_merge_report.json
            d = {str(s["step"]): s.get("tensor_digests") or {} for s in d["steps"]}
        for k, v in d.items():
            out[int(k)] = dict(v)
            out["source"][int(k)] = str(a.expect_digests)
    pm = list(getattr(a, "pilot_models", None) or [])
    if pm and len(pm) != n:
        raise SystemExit(f"--pilot-models: {len(pm)} entries for {n} adapters (use '-' for a step without one)")
    for k, d in enumerate(pm, 1):
        if d == "-":
            continue
        out.setdefault("_dirs", {})[k] = Path(d)
    if out.get("_dirs"):
        from lora_code.primitives.lora import LoRA
        from lora_code.primitives.weights import WeightStore
        for k, d in out.pop("_dirs").items():
            lo = LoRA.load_raw(Path(a.adapters[k - 1]))
            st = WeightStore(d)
            keys = sorted({st.key(m) for m in lo.modules()})
            out[k] = dict(out.get(k) or {}, **tensor_digests(d, keys))
            out["source"][k] = str(d)
    out["any"] = any(isinstance(k, int) and v for k, v in out.items())
    return out


def sum_adapter(a) -> int:
    """E3(c) editor adapter: C_1 + C_2 + C_3 re-factored to rank <= --rank (the Paper B main replicas serve rank <= 64,
    lora.rank_cap), saved raw for fw01.editor_adapter. Records the relative Frobenius error of the truncation per
    module; a large error means the served editor is an engineering stand-in for M_end (run_report)."""
    from lora_code.primitives.lora import LoRA
    out = Path(a.out)
    parts = [LoRA.load_raw(Path(p)) for p in a.adapters]
    inputs = [{"path": str(p), "digest": lo.digest()} for p, lo in zip(a.adapters, parts)]
    rp = report_path(out)
    if out.exists() or rp.exists():
        # an existing stand-in is reused only when it is exactly what these inputs give (audit-02 #15: e3c.sh used to
        # reuse it on file existence alone); anything else is refused, never silently replaced
        ok, why = check_sum_adapter(out, inputs, a.rank)
        if ok:
            print(json.dumps({"out": str(out), "reused": True, "digest": json.loads(rp.read_text())["digest"]}))
            return 0
        raise SystemExit(f"{out}: existing editor adapter does not match these inputs ({why}); move it away or use "
                         "another --out (a session launch may already have used it)")
    tot, err, rep_mod = sum_and_truncate(parts, a.rank)
    tot.meta.update({"fw01": "editor_adapter_sum", "parts": list(a.adapters), "rank": a.rank,
                     "input_digests": [x["digest"] for x in inputs]})
    tot.save_raw(out)
    worst = max(err.values()) if err else 0.0
    rep = {"out": str(out), "rank": tot.max_rank(), "rank_cap": a.rank, "modules_in": len(err),
           "modules_out": len(tot.modules()), "dropped_modules": sorted(m for m in err if m not in tot.factors),
           "max_rel_error": worst, "stand_in": worst > 0.05, "inputs": inputs, "digest": tot.digest(),
           "file_sha256": _file_sha(out),
           "max_bf16_rel_error": max((v["bf16_rel_error"] for v in rep_mod.values()), default=0.0),
           "error_note": "rel_error = ||ΔW_sum − ΔW_kept||_F / ||ΔW_sum||_F per module over ALL input modules "
                         "(rank truncation + tolerance drop, from the thin SVD); bf16_rel_error = the same for the "
                         "kept factors rounded to bfloat16 (the served dtype)"}
    rp.write_text(json.dumps(dict(rep, rel_error=err, modules=rep_mod), indent=1))
    print(json.dumps({k: rep[k] for k in ("out", "rank", "modules_in", "modules_out", "max_rel_error", "stand_in",
                                          "max_bf16_rel_error", "digest")}))
    return 0


SUM_TOL = 1e-6        # LoRA.recompress's default tolerance: directions below tol × the top singular value are dropped


def report_path(out: Path) -> Path:
    return Path(out).with_suffix(".report.json")


def _file_sha(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def thin_svd(A, B):
    """Exact thin SVD of ΔW = B A (A [r, in], B [out, r]) through two reduced QRs and an economy SVD of the small
    core: U [out, k], S [k], V [in, k], k = min(out, in, r). Never forms ΔW (audit-02 #15) and stays valid when the
    concatenated rank exceeds one side's dimension (R2-6: a full SVD of the non-square core gives U / V with more
    columns than S)."""
    import torch
    Qb, Rb = torch.linalg.qr(B.double(), mode="reduced")
    Qa, Ra = torch.linalg.qr(A.double().T, mode="reduced")
    u, s, vh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    return Qb @ u, s, Qa @ vh.T


def lowrank_diff_norm(A1, B1, A2, B2) -> float:
    """||B1 A1 − B2 A2||_F without forming either product: ||[B1, −B2] [A1; A2]||_F² = tr((Bc^T Bc)(Ac Ac^T))."""
    import torch
    Bc = torch.cat([B1.double(), -B2.double()], 1)
    Ac = torch.cat([A1.double(), A2.double()], 0)
    return float(torch.trace((Bc.T @ Bc) @ (Ac @ Ac.T)).clamp_min(0).sqrt())


def sum_and_truncate(parts: list, rank: int, tol: float = SUM_TOL):
    """Σ parts re-factored module by module to rank <= `rank` (same rule as LoRA.recompress(cap=rank, tol=tol)), with
    the relative Frobenius error of the truncation computed from the singular values for EVERY input module, also the
    ones the tolerance drops entirely (Codex M19), one module in memory at a time (agy P-M12). Returns (LoRA, {module:
    rel_error}, {module: details})."""
    import torch

    from lora_code.primitives.lora import LoRA
    mods = sorted({m for lo in parts for m in lo.modules()})
    tot, err, det = LoRA(), {}, {}
    for m in mods:
        As = [lo.factors[m][0].float() for lo in parts if m in lo.factors]
        Bs = [lo.factors[m][1].float() for lo in parts if m in lo.factors]
        A, B = torch.cat(As, 0), torch.cat(Bs, 1)
        U, S, V = thin_svd(A, B)
        total = float(torch.sqrt((S ** 2).sum()))
        keep = torch.zeros_like(S, dtype=torch.bool)
        keep[:min(int(rank), S.numel())] = True
        if S.numel() and float(S[0]) > 0:
            keep &= S > tol * S[0]
        else:
            keep[:] = False
        dropped = float(torch.sqrt((S[~keep] ** 2).sum()))
        err[m] = dropped / total if total > 0 else 0.0
        d = {"rank_in": int(A.shape[0]), "rank_out": int(keep.sum()), "norm": total,
             "rel_error": err[m], "bf16_rel_error": 0.0}
        if bool(keep.any()):
            r = torch.sqrt(S[keep])
            Ak, Bk = (V[:, keep] * r).T.contiguous().float(), (U[:, keep] * r).contiguous().float()
            tot.factors[m] = (Ak, Bk)
            d["bf16_rel_error"] = (lowrank_diff_norm(Ak, Bk, Ak.bfloat16().float(), Bk.bfloat16().float()) / total
                                   if total > 0 else 0.0)
        det[m] = d
    return tot, err, det


def check_sum_adapter(out: Path, inputs: list[dict], rank: int) -> tuple[bool, str]:
    """An existing editor adapter matches: its report names exactly these input digests (in order) and this rank
    cap, and the file on disk is the one the report describes (sha256)."""
    rp = report_path(out)
    if not Path(out).exists() or not rp.exists():
        return False, "adapter or its report missing"
    rep = json.loads(rp.read_text())
    if [x.get("digest") for x in rep.get("inputs") or []] != [x["digest"] for x in inputs]:
        return False, f"input digests {[x.get('digest') for x in rep.get('inputs') or []]} vs {[x['digest'] for x in inputs]}"
    if int(rep.get("rank_cap", -1)) != int(rank):
        return False, f"rank cap {rep.get('rank_cap')} vs {rank}"
    if rep.get("file_sha256") != _file_sha(Path(out)):
        return False, "file sha256 differs from its report (file replaced after it was built)"
    return True, "ok"


def verify_sum_adapter(a) -> int:
    """e3c.sh: exit 0 when --out exists and was built from exactly --adapters at --rank, 1 when absent, 2 when it
    exists but does not match (never reuse it then)."""
    from lora_code.primitives.lora import LoRA
    out = Path(a.out)
    if not out.exists() and not report_path(out).exists():
        print(json.dumps({"out": str(out), "exists": False}))
        return 1
    inputs = [{"path": str(p), "digest": LoRA.load_raw(Path(p)).digest()} for p in a.adapters]
    ok, why = check_sum_adapter(out, inputs, a.rank)
    print(json.dumps({"out": str(out), "exists": True, "matches": ok, "why": why}))
    return 0 if ok else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--key", required=True, choices=["m0", "m_end", "m1"])
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--gpus", default="0,1,2,3,4,5,6")
    r.add_argument("--bmax", type=int, default=BMAX)
    r.add_argument("--bmax-subset", type=int, default=0)
    r.add_argument("--bridge-adapters", nargs="*")
    r.add_argument("--only", help="comma-separated job labels")
    r.add_argument("--concurrency", type=int, default=32)
    r.add_argument("--timeout", type=float, default=8 * 3600)
    r.add_argument("--mock", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("--base", required=True)
    m.add_argument("--adapters", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--device", help="merge device (default cuda when available, as the pilot's merge.gpu; recorded)")
    m.add_argument("--pilot-models", nargs="+", help="the pilot's merged checkpoint per step ('-' = none): their "
                                                     "tensor digests are compared with ours")
    m.add_argument("--expect-digests", help="JSON {step: {tensor key: digest}} or an fw01_merge_report.json")
    m.add_argument("--accept-mismatch", action="store_true",
                   help="exit 0 although the digests differ (the weights are then a recorded stand-in)")
    for name in ("sum-adapter", "verify-sum-adapter"):
        s = sub.add_parser(name)
        s.add_argument("--adapters", nargs="+", required=True)
        s.add_argument("--rank", type=int, default=64)
        s.add_argument("--out", required=True, help="raw LoRA .safetensors for fw01.editor_adapter")
    a = ap.parse_args(argv)
    return {"run": run, "merge": merge, "sum-adapter": sum_adapter, "verify-sum-adapter": verify_sum_adapter}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
