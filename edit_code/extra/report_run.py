"""Report KL for a FINISHED run (2026-12-03): Q_0 and every generation's incumbent scored on the report sets
(run_dir/report_sets/<name>/, written by heldout_traces.py), into run_dir/report_kl/ in the same format as a run with
report.kl_sets writes during the loop (edit_code/report_kl.py). Rerunning skips what is already scored.

    python -I edit_code/extra/report_run.py --run-dir experiment_records/<run> --gpus 0,1,2,3,4,5,6,7
    python -I edit_code/extra/report_run.py ... --sets heldout_math ood_code       # default: every set in report_sets/

Each config is served once on every GPU and reads every set. An incumbent kept by a generation reuses the scores of
the generation that accepted it. -> report_kl/{q0,gen_XX}.json, report_kl/summary.json, and a table on stdout.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import make_problem, open_run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--sets", nargs="*", default=None, help="report set names (default: every dir in report_sets/)")
    a = ap.parse_args(argv)

    from edit_code import report_kl as RK
    from edit_code.common import read_json
    from rsicore.servers import install_exit_handlers
    install_exit_handlers()
    rc, cfg = open_run(a.run_dir, a.gpus)
    run = Path(rc.run_dir)
    names = a.sets if a.sets else sorted(p.name for p in (run / RK.SETS_DIR).glob("*") if p.is_dir())
    sets = [(n, run / RK.SETS_DIR / n) for n in names]
    if not sets:
        raise SystemExit(f"no report sets under {run / RK.SETS_DIR} (write them with heldout_traces.py)")
    RK.check_sets(sets)
    prob = make_problem(rc, cfg, "report", log=print)
    top_k = int(prob.kl_cfg.get("top_k", 20))

    def done(key, h):
        r = RK.read_record(run, key)
        return r is not None and r.get("config_hash") == h and all(n in (r.get("sets") or {}) for n in names)

    todo = []
    q0 = read_json(run / "baseline" / "q0" / "record.json") or {}
    if q0.get("config"):
        todo.append(("q0", 0, "q0", q0))
    for d in sorted(run.glob("gen_[0-9][0-9]")):
        inc = read_json(d / "incumbent.json") or {}
        if inc.get("config") and not inc.get("original"):
            todo.append((d.name, int(d.name[4:]), inc["cid"], inc))
    for key, g, cid, rec in todo:
        prev_key = f"gen_{int(rec.get('gen', g)):02d}"
        if key != "q0" and prev_key != key:
            prev = RK.read_record(run, prev_key)
            if prev is not None and prev.get("config_hash") == rec.get("config_hash"):
                RK.write_record(run, key, dict(prev, gen=g, same_as=prev_key))
                continue
        art = prob.build(rec["config"], cid)
        if done(key, art["config_hash"]):
            continue
        if not rc.mock and rec.get("model_dir") and prob.has_checkpoint(rec["model_dir"]):
            prob.exported[art["config_hash"]] = Path(rec["model_dir"])   # the run's exported model: no re-export
        res = RK.score_sets(prob, art, f"{rc.run_id}-report-{key}", sets, run / RK.OUT_DIR / key, top_k)
        RK.write_record(run, key, {"cid": cid, "gen": g, "incumbent_gen": rec.get("gen"),
                                   "config_hash": art["config_hash"], "selection_kl": rec.get("kl"), "sets": res})
        print(f"[report] {key} {cid}: " + ", ".join(f"{s} {v['kl']}" for s, v in res.items()), flush=True)
    summ = read_json(run / RK.OUT_DIR / "summary.json") or {}
    q0r = summ.get("q0") or {}
    print("\n| row | cid | selection KL | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for key, r in summ.items():
        cells = []
        for n in names:
            v, ref = r.get(n), q0r.get(n)
            cells.append("" if v is None else (f"{v:.6f}" + ("" if key == "q0" or not ref else
                                                             f" ({100 * (v - ref) / ref:+.1f}% vs Q_0)")))
        print(f"| {key} | {r.get('cid')} | {r.get('selection_kl')} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
