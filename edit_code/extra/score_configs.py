"""Score config files on a finished run's KL set: KL(M_0 || config) on the run's fixed reference traces (or another
trace set, --kl-dir), exactly like the run's candidates (same layer cache, same export, same vLLM servers and
token_kl), and optionally export their checkpoints for accuracy evaluation.

    python -I edit_code/extra/score_configs.py --run-dir experiment_records/<run> --gpus 0,1,2,3,4,5,6,7 \
        --name e1_tools --configs experiment_records/<run>/extra/configs/packed
    # AWQ-lite: fake-quant BF16 checkpoint, no budget check
    python -I edit_code/extra/score_configs.py ... --name e1_awq --format dequant --no-budget-check \
        --configs experiment_records/<run>/extra/configs/dequant
    # a report set (heldout_traces.py): report_sets/heldout_math, ood_code, ood_instruction_following
    python -I edit_code/extra/score_configs.py ... --name e3_heldout --kl-dir experiment_records/<run>/report_sets/heldout_math \
        --configs <dir> ...
    # export checkpoints only (for AIME), no scoring
    python -I edit_code/extra/score_configs.py ... --name export --no-score --export-dir /data/selfquant_ckpt \
        --configs a.json b.json

Every GPU of --gpus serves one candidate at a time (packed checkpoints are TP 1). Results:
<run>/extra/<name>/scores.json (one row per config: kl, size, bits, per-trace file) and evals.jsonl (cache by config
hash: rerunning the same command skips what is done).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import DEQUANT_OVERRIDES, config_files, make_problem, open_run, read_config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpus", required=True, help="e.g. 0,1,2,3,4,5,6,7")
    ap.add_argument("--name", required=True, help="output dir <run>/extra/<name>")
    ap.add_argument("--configs", nargs="+", required=True, help="JSON files or directories of JSON files")
    ap.add_argument("--kl-dir", default=None, help="another KL set (traces.json + ref.jsonl); default the run's")
    ap.add_argument("--format", choices=["packed", "dequant"], default="packed",
                    help="packed = the run's real low-bit checkpoints; dequant = fake-quant BF16 (AWQ-lite)")
    ap.add_argument("--no-budget-check", action="store_true")
    ap.add_argument("--no-score", action="store_true", help="only export (with --export-dir)")
    ap.add_argument("--export-dir", default=None, help="write each config's checkpoint to <dir>/<config name>")
    ap.add_argument("--gptq-damp", type=float, default=None,
                    help="(Q_0* tuning) quantize with this GPTQ damping instead of the run's, in a separate layer cache "
                         "<run>/extra/prep_damp<d>/ (built on first use: every module is re-quantized)")
    a = ap.parse_args(argv)

    from rsicore.servers import install_exit_handlers
    install_exit_handlers()
    ov = dict(DEQUANT_OVERRIDES) if a.format == "dequant" else {}
    if a.gptq_damp is not None:
        ov["cache"] = {"gptq_damp": float(a.gptq_damp)}
    rc, cfg = open_run(a.run_dir, a.gpus, overrides=ov or None)
    logf = Path(rc.run_dir) / "extra" / a.name / "log.txt"
    logf.parent.mkdir(parents=True, exist_ok=True)

    def log(*x):
        msg = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(msg, flush=True)
        with open(logf, "a") as f:
            f.write(msg + "\n")

    from edit_code.extra._ctx import alt_prep
    prep = alt_prep(rc.run_dir, a.gptq_damp) if a.gptq_damp is not None else None
    if prep is not None:
        log(f"[score] GPTQ damping {a.gptq_damp} (run: {cfg['cache'].get('gptq_damp')}): layer cache {prep}/cache")
    prob = make_problem(rc, cfg, a.name, kl_dir=a.kl_dir, log=log, prep_dir=prep)
    files = config_files(a.configs)
    arts = {}
    stems = [p.stem for p in files]
    for p in files:
        cid = p.stem if stems.count(p.stem) == 1 and not p.stem.startswith("best") else f"{p.parent.name}_{p.stem}"
        try:
            arts[cid] = (p, prob.build(read_config(p), cid, check_budget=not a.no_budget_check))
        except Exception as e:  # noqa: BLE001 - report and go on
            log(f"[score] {cid}: invalid: {e}")
    log(f"[score] {len(arts)} configs on {prob.n_slots} GPU slot(s); budget {prob.budget_gib:.4f} GiB; "
        f"KL set {prob.kl_set_dir}")

    rows = []
    if not a.no_score:
        def one(cid):
            p, art = arts[cid]
            r = prob.evaluate(art, cid, origin="extra")
            log(f"[score] {cid}: KL {r['kl']}  ({art['bytes_gib']} GiB, {art['linear_avg_bits']} bits)"
                + (" cached" if r.get("cached") else ""))
            return {"cid": cid, "file": str(p), "kl": r["kl"], "bytes_gib": art["bytes_gib"],
                    "linear_avg_bits": art["linear_avg_bits"], "config_hash": art["config_hash"],
                    "token_mean_kl": (r.get("feedback") or {}).get("token_mean_kl"),
                    "records": (r.get("feedback") or {}).get("records")}
        with ThreadPoolExecutor(max_workers=max(1, prob.n_slots)) as ex:
            rows = list(ex.map(one, list(arts)))
        from edit_code.common import write_json
        write_json(prob.out_dir / "scores.json", {"kl_set": str(prob.kl_set_dir), "format": a.format,
                                                  "budget_gib": prob.budget_gib, "rows": rows})
        log("[score] cid                       KL         GiB     bits")
        for r in sorted(rows, key=lambda r: (r["kl"] is None, r["kl"] or 0)):
            log(f"[score] {r['cid']:25s} {r['kl']!s:10s} {r['bytes_gib']:7.3f} {r['linear_avg_bits']:6.3f}")

    if a.export_dir:
        from edit_code.quant.export import server_args
        ed = Path(a.export_dir).resolve()
        for cid, (_p, art) in arts.items():
            dst = ed / cid
            prob.materialize(art, dst=dst, slot=0)
            log(f"[export] {cid} -> {dst}  vLLM args: {' '.join(server_args(dst)) or '(none)'}")


if __name__ == "__main__":
    main()
