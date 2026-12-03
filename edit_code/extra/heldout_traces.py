"""A report KL set for a run: --n items, ONE fresh thinking-mode answer of M_0 each (same decoding as the run's
traces, another sampling seed), and M_0's top-k logprobs on them. Nothing is ever selected on it.

  --pool omitted (in-domain held-out): new items of the run's own pool that are neither in the run's KL set nor
      among its calibration texts -> <run>/report_sets/heldout_<domain>/
  --pool simple_code_pool / simple_instruction_following_pool (out-of-domain, 2026-12-03): items of another
      domain's pool (never used by Paper A) -> <run>/report_sets/ood_<domain of the pool>/

    python -I edit_code/extra/heldout_traces.py --run-dir experiment_records/<run> --gpus 0,1,2,3,4,5,6,7
    python -I edit_code/extra/heldout_traces.py --run-dir ... --gpus ... --pool simple_code_pool
    python -I edit_code/extra/heldout_traces.py --run-dir ... --gpus ... --pool simple_instruction_following_pool
    -> {answers.jsonl, traces.json, ref.jsonl}

With report.kl_sets in the run config, every generation's incumbent is scored on these sets (edit_code/report_kl.py);
score other configs on one with score_configs.py --kl-dir <run>/report_sets/<name>.

Uses M_0 on every GPU (one replica each), like generation 0. Resumable (cached answers are kept).
The run's candidates were selected on the run's own 256 traces; KL on this set measures the selected configs on
traces nothing was selected on.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import open_run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--pool", default=None, help="another domain's pool, e.g. simple_code_pool (default: the run's own "
                    "pool, items disjoint from the KL set and the calibration texts)")
    ap.add_argument("--out", default=None, help="sub-directory of the run dir (default report_sets/heldout_<domain> "
                    "or report_sets/ood_<pool domain>)")
    ap.add_argument("--tag", default="kl_heldout", help="seeds the item draw")
    ap.add_argument("--seed-offset", type=int, default=7919, help="M_0's sampling seed = run seed + this")
    a = ap.parse_args(argv)

    from edit_code.common import kl_eval_cfg, load_processed, read_json, record_text, write_json
    from edit_code.problem import add_self_generated
    from edit_code.run import Runner, start_lazy
    from rsicore import draws as D
    from rsicore.kl import reference_logprobs
    from rsicore.servers import install_exit_handlers
    install_exit_handlers()
    rc, cfg = open_run(a.run_dir, a.gpus)
    runner = Runner(rc, cfg)
    own = D.train_dataset(rc)
    pool = a.pool or own
    pdom = pool[len("simple_"):-len("_pool")] if pool.startswith("simple_") and pool.endswith("_pool") else pool
    out = Path(rc.run_dir) / (a.out or (f"report_sets/heldout_{rc.domain}" if pool == own else f"report_sets/ood_{pdom}"))
    out.mkdir(parents=True, exist_ok=True)
    kc = kl_eval_cfg(cfg)
    items = []
    if pool == own:
        orig = read_json(Path(rc.run_dir) / "baseline" / "kl_gate" / "traces.json") or {}
        used = {it["id"] for it in orig.get("items") or []}
        for ds in runner.datasets:
            cand = sorted(set(D.ids(rc, 0, ds, "train")) - set(D.ids(rc, 0, ds, "kl")) - used)
            pick = sorted(random.Random(f"{rc.seed}:{a.tag}:{rc.domain}").sample(cand, min(a.n, len(cand))))
            recs = load_processed(ds, pick)
            items += [{"ds": ds, "id": i, "prompt": record_text(recs[i], max_chars=10 ** 9)} for i in pick if i in recs]
        print(f"[heldout] {len(items)} items of {pool} (disjoint from the {len(used)} KL-set items and the calibration "
              "texts)")
    else:
        cand = sorted(D.build_eval_set(pool))
        pick = sorted(random.Random(f"{rc.seed}:{a.tag}:{pdom}").sample(cand, min(a.n, len(cand))))
        recs = load_processed(pool, pick)
        items = [{"ds": pool, "id": i, "prompt": record_text(recs[i], max_chars=10 ** 9)} for i in pick if i in recs]
        print(f"[heldout] {len(items)} out-of-domain items of {pool}")
    if not items:
        raise SystemExit(f"[heldout] no items drawn from {pool}")
    m0 = runner.m0_server()
    reps = runner.m0_replicas_for(m0)
    try:
        eps = [s.endpoint for s in start_lazy(reps)]
        texts = add_self_generated([(it["ds"], it["prompt"]) for it in items], eps, m0.name, cfg,
                                   out / "answers.jsonl", max_tokens=int(kc["max_tokens"]),
                                   sampling={"temperature": kc.get("temperature"), "top_p": kc.get("top_p"),
                                             "top_k": kc.get("sample_top_k"), "seed": rc.seed + a.seed_offset})
        for it, (_d, t) in zip(items, texts):
            it["text"] = t
        write_json(out / "traces.json", {"items": items, "kl_eval": kc, "seed": rc.seed + a.seed_offset,
                                         "heldout_of": str(rc.run_dir), "tag": a.tag, "pool": pool})
        reference_logprobs(eps, m0.name, items, out / "ref.jsonl", top_k=int(kc["top_k"]))
    finally:
        for s in reps:
            s.close()
    print(f"[heldout] wrote {out}/traces.json and ref.jsonl")
    print(f"[heldout] score configs on it: score_configs.py --kl-dir {out}; per generation: report.kl_sets: "
          f"[{out.name}]")


if __name__ == "__main__":
    main()
