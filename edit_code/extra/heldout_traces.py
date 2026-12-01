"""A held-out KL set for a finished run: --n new items of the training pool that are neither in the run's KL set nor
among its calibration texts, ONE fresh thinking-mode answer of M_0 each (same decoding as the run's traces, another
sampling seed), and M_0's top-k logprobs on them. Score configs on it with score_configs.py --kl-dir.

    python -I edit_code/extra/heldout_traces.py --run-dir experiment_records/<run> --gpus 0,1,2,3,4,5,6,7
    -> <run>/heldout_kl/{answers.jsonl, traces.json, ref.jsonl}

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
    ap.add_argument("--out", default="heldout_kl", help="sub-directory of the run dir")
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
    out = Path(rc.run_dir) / a.out
    out.mkdir(parents=True, exist_ok=True)
    kc = kl_eval_cfg(cfg)
    orig = read_json(Path(rc.run_dir) / "baseline" / "kl_gate" / "traces.json") or {}
    used = {it["id"] for it in orig.get("items") or []}
    items = []
    for ds in runner.datasets:
        cand = sorted(set(D.ids(rc, 0, ds, "train")) - set(D.ids(rc, 0, ds, "kl")) - used)
        pick = sorted(random.Random(f"{rc.seed}:{a.tag}:{rc.domain}").sample(cand, min(a.n, len(cand))))
        recs = load_processed(ds, pick)
        items += [{"ds": ds, "id": i, "prompt": record_text(recs[i], max_chars=10 ** 9)} for i in pick if i in recs]
    print(f"[heldout] {len(items)} items (disjoint from the {len(used)} KL-set items and the calibration texts)")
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
                                         "heldout_of": str(rc.run_dir), "tag": a.tag})
        reference_logprobs(eps, m0.name, items, out / "ref.jsonl", top_k=int(kc["top_k"]))
    finally:
        for s in reps:
            s.close()
    print(f"[heldout] wrote {out}/traces.json and ref.jsonl")


if __name__ == "__main__":
    main()
