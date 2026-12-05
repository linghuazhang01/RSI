"""FW-01 E1: endpoint reproduction and the budget ladder (02 E1). One launch per model (7 replicas, one per GPU).

    python -I fw01/e1.py run --key m0    --model qwen3.8-27b       --out OUT/e1 --gpus 0,...,6 \
                             [--bridge-adapters C1.safetensors C2.safetensors C3.safetensors]
    python -I fw01/e1.py run --key m_end --model /path/to/merged_M_end --out OUT/e1 --gpus 0,...,6
    python -I fw01/e1.py run --key m1    --model /path/to/merged_M_1   --out OUT/e1 --gpus 0,...,6
    python -I fw01/e1.py merge --base qwen3.8-27b --adapters C1.safetensors [C2 ...] --out /path/to/merged
    python -I fw01/e1.py sum-adapter --adapters C1 C2 C3 --rank 64 --out OUT/e3c/m_end_r64.safetensors   # E3(c)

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
            "bridge_adapters": a.bridge_adapters, "code": G.code_hash(), "mock": a.mock,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    prev = out / "e1_meta.json"
    hist = json.loads(prev.read_text()).get("history", []) if prev.exists() else []
    meta["history"] = hist + [{k: meta[k] for k in ("jobs", "seconds", "gpu_hours", "errors", "finished")}]
    prev.write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("key", "seconds", "gpu_hours", "errors")}))
    return 2 if errs else 0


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
    from lora_code.primitives.lora import LoRA, merge_into_model
    from rsicore.config import resolve_model
    src = resolve_model(a.base)
    final = Path(a.out)
    steps = []
    cur = src
    for k, p in enumerate(a.adapters, 1):
        lo = LoRA.load_raw(Path(p))
        dst = final if k == len(a.adapters) else final.parent / f"{final.name}_step{k}"
        rep = merge_into_model(lo, cur, dst)
        keys = sorted(rep.get("modules", {}))
        steps.append({"step": k, "adapter": str(p), "lora_digest": lo.digest(), "src": str(cur), "out": str(dst),
                      "max_realised_rel_err": rep.get("max_realised_rel_err"),
                      "tensor_digests": tensor_digests(dst, keys) if keys else {}})
        (dst / "fw01_merge_step.json").write_text(json.dumps(dict(steps[-1], report=rep), indent=1, default=str))
        cur = dst
    (final / "fw01_merge_report.json").write_text(json.dumps({"base": str(src), "sequential": True, "steps": steps},
                                                             indent=1, default=str))
    print(f"merged {len(steps)} LoRA(s) sequentially into {final}; report fw01_merge_report.json "
          f"(intermediate steps kept next to it)")
    return 0


def sum_adapter(a) -> int:
    """E3(c) editor adapter: C_1 + C_2 + C_3 re-factored to rank <= --rank (the Paper B main replicas serve rank <= 64,
    lora.rank_cap), saved raw for fw01.editor_adapter. Records the relative Frobenius error of the truncation per
    module; a large error means the served editor is an engineering stand-in for M_end (run_report)."""
    import torch

    from lora_code.primitives.lora import LoRA
    tot = LoRA(meta={"fw01": "editor_adapter_sum", "parts": list(a.adapters), "rank": a.rank})
    for p in a.adapters:
        lo = LoRA.load_raw(Path(p))
        for m in lo.modules():
            A, B = lo.factors[m]
            tot.add(m, A, B)
    full = {m: tot.delta(m).float() for m in tot.modules()}
    tot.recompress(cap=a.rank)
    err = {m: float(torch.linalg.norm(full[m] - tot.delta(m).float()) / max(float(torch.linalg.norm(full[m])), 1e-30))
           for m in tot.modules()}
    tot.meta["rel_error"] = err
    tot.save_raw(Path(a.out))
    worst = max(err.values()) if err else 0.0
    rep = {"out": a.out, "rank": tot.max_rank(), "modules": len(err), "max_rel_error": worst,
           "stand_in": worst > 0.05}
    Path(a.out).with_suffix(".report.json").write_text(json.dumps(dict(rep, rel_error=err), indent=1))
    print(json.dumps(rep))
    return 0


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
    s = sub.add_parser("sum-adapter")
    s.add_argument("--adapters", nargs="+", required=True)
    s.add_argument("--rank", type=int, default=64)
    s.add_argument("--out", required=True, help="raw LoRA .safetensors for fw01.editor_adapter")
    a = ap.parse_args(argv)
    return {"run": run, "merge": merge, "sum-adapter": sum_adapter}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
