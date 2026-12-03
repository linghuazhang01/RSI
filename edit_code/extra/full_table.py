"""The full measured table for the blind fixed-code allocators (2026-12-03): the Hessian-weighted output error of
every module group quantized ALONE with GPTQ at every (bits, group size) of the grid, from the run's layer cache and
calibration Hessians (no forward pass) -- the same quantity as the editor's hessian_table (g128 only) and group_error
(any setting), so the allocators get exactly the measurements the editor's programs could compute.

    python -I edit_code/extra/full_table.py --run-dir experiment_records/<run> --gpus 0,1,2,3,4,5,6,7
    -> <run>/extra/tables/hessian_full.json   rows {key, layer, group, quantizer, bits, group_size, herr_per_token,
                                                    herr_rel, params}

Default grid: gptq x bits {2,3,4,8} x group sizes {32,64,128} (--bits / --group-sizes). Groups are spread round-robin
over the GPUs, one layer cache per GPU (like generation 0's hessian table). Every value is memoised in
prep/diagnostics/herr_cache.json (shared with the run), so a rerun or an interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import make_problem, open_run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--bits", default="2,3,4,8")
    ap.add_argument("--group-sizes", default="32,64,128")
    ap.add_argument("--quantizer", default="gptq")
    a = ap.parse_args(argv)

    from edit_code.common import write_json
    from rsicore.servers import install_exit_handlers
    install_exit_handlers()
    rc, cfg = open_run(a.run_dir, a.gpus)
    prob = make_problem(rc, cfg, "full_table", log=print)
    bits = [int(b) for b in a.bits.split(",")]
    gss = [int(g) for g in a.group_sizes.split(",")]
    gp = prob.spec.group_params()
    groups = list(prob.spec.groups().items())
    settings = [{"bits": b, "group_size": g, "quantizer": a.quantizer} for b in bits for g in gss]
    t0 = time.time()

    def rows_for(items, cache=None, lock=None):
        out = []
        for n, (key, mods) in enumerate(items):
            layer, grp = key.split(".", 1)
            for s in settings:
                err, ref, tok = prob._group_herr(mods, s, cache=cache, lock=lock)
                out.append({"key": key, "layer": int(layer), "group": grp, "quantizer": s["quantizer"],
                            "bits": s["bits"], "group_size": s["group_size"], "herr_per_token": round(err / tok, 10),
                            "herr_rel": round(err / ref, 10) if ref > 0 else 0.0, "params": gp[key]})
            if n % 10 == 9:
                prob._herr_flush()
                print(f"[full_table] {n + 1}/{len(items)} groups of this worker ({time.time() - t0:.0f}s)", flush=True)
        return out

    gpus = [int(g) for g in a.gpus.split(",")]
    if rc.mock or len(gpus) <= 1:
        rows = rows_for(groups)
    else:
        shares = [groups[i::len(gpus)] for i in range(len(gpus))]
        caches = [prob._open_cache(device=f"cuda:{g}") for g in gpus]
        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            parts = list(ex.map(lambda i: rows_for(shares[i], caches[i], threading.Lock()), range(len(gpus))))
        order = {k: i for i, (k, _) in enumerate(groups)}
        rows = sorted((r for p in parts for r in p), key=lambda r: (order[r["key"]], r["bits"], r["group_size"]))
    prob._herr_flush()
    out = Path(rc.run_dir) / "extra" / "tables" / "hessian_full.json"
    write_json(out, rows)
    print(f"[full_table] {len(rows)} rows ({len(groups)} groups x {len(settings)} settings) in {time.time() - t0:.0f}s "
          f"-> {out}")


if __name__ == "__main__":
    main()
