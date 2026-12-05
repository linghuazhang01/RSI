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

BMAX, K16 = 122880, 16384
NAME = "m0"
BASE_ARGS = ["--rsi-gpu-memory-gib", "220", "--gpu-memory-utilization", "0.81", "--max-model-len", "131072"]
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
        for cap in (K16, BMAX):
            specs = []
            for k in range(len(gpus)):
                part = ids[k::len(gpus)]
                if part:
                    specs.append({"model": NAME, "label": f"det_{cap}_r{k}", "dataset": "simple_math_pool",
                                  "ids": part, "out": str(out / f"cap{cap}" / f"r{k}"), "cap": cap, "blocks": [0],
                                  "seed": 42, "orig_caps": [K16], "bf": [], "endpoints": [k], "identity": f"m0:{G.model_fingerprint(model_path, a.mock)}"})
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
        # dup also runs the BF pass at its 4k cap (trigger 3,072): /tokenize + /v1/completions with integer token
        # ids is exercised before E1 needs it (impl-00 round 1, agy MINOR-2)
        runs = [("n16_c32", K16, 32, ids, [0], None, []), ("n16_c8", K16, 8, ids, [0], None, []),
                ("bmax", BMAX, 32, ids, [0], None, []),
                ("dup", 4096, 32, ids[:32], [0, 1], None, [4096]),
                ("think_off", 8192, 32, ids[:32], [0], THINK_OFF_CARD, [])]
        for label, cap, conc, rids, blocks, dec, bf in runs:
            eps = [G.Endpoint(s.endpoint, conc) for s in srvs]
            spec = {"model": NAME, "label": label, "dataset": "simple_math_pool", "ids": rids, "out": str(out / label),
                    "cap": cap, "blocks": blocks, "seed": 42, "orig_caps": [K16, 32768, 65536], "bf": bf,
                    "identity": f"m0:{G.model_fingerprint(model_path, a.mock)}"}
            if dec:
                spec["decoding"] = dec
            sec, errs = _timed(G.build_jobs([spec], mock=a.mock), eps, a.timeout, a.mock)
            n_err += len(errs)
            res[label] = {"seconds": sec, "errors": len(errs), "concurrency": conc, "cap": cap, "blocks": blocks,
                          "gpu_seconds_per_sample": sec * len(gpus) / (len(rids) * 4 * len(blocks))}
    finally:
        if srvs:
            stop_servers(srvs)
    (out / "calibrate_meta.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 2 if n_err else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("determinism", "calibrate"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--gpus", default="0,1,2,3,4,5,6")
        s.add_argument("--model", default="qwen3.8-27b")
        s.add_argument("--timeout", type=float, default=8 * 3600)
        s.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    return determinism(a) if a.cmd == "determinism" else calibrate(a)


if __name__ == "__main__":
    sys.exit(main())
