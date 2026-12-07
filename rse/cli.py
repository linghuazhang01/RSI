#!/usr/bin/env python
"""iter-0 command line (scripts/rse/*.sh call it; every subcommand has --mock for the laptop).

    python -I rse/cli.py sets [--write] [--check]
    python -I rse/cli.py collect  --runs RUN [RUN ...] --out SCORE_DIR --eval-set E_a|E_b|P [--mock]
    python -I rse/cli.py score    --out SCORE_DIR --gpus 0,...,6 [--label-topics] [--mock]
    python -I rse/cli.py cards    --score SCORE_DIR --out CARD_DIR [--notes-gpu 0] [--mock]   # cards, ledger, notes,
                                                                                            # history / ledger dirs
    python -I rse/cli.py analyze  --eb EB_SCORE --ea EA_SCORE --hist EA_SCORE --notes CARD_DIR --out DIR
    python -I rse/cli.py smoke    --runs RUN ... --scores SCORE ... --history-out DIR --out DIR [--mock]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "eval")]

from rse import config as C  # noqa: E402


def _gpus(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def cmd_cards(a) -> int:
    from rse import cards as CA
    from rse import history as H
    from rse import notes as NO
    out = Path(a.out)
    st = CA.build_cards(Path(a.score), out, a.n_boot)
    srv = None
    try:
        if a.mock:
            def writer(msgs, attempt):
                return NO.mock_writer((out / "cards.md").read_text(), st["ledger"], attempt,
                                      inject_violation=a.mock_inject_violation)
            writer.wants_attempt = True
        else:
            cj = json.loads((Path(a.score) / "candidates.json").read_text())
            from rsicore.config import resolve_model
            from rsicore.servers import VLLMServer, install_exit_handlers, start_all
            install_exit_handlers()
            srv = VLLMServer(Path(resolve_model(cj["model_path"])), "m0", [int(a.notes_gpu)], enable_lora=False,
                             extra_args=C.profile().server_args(), seed=C.SEED, log_dir=out / "servers",
                             ready_timeout_s=3600)
            start_all([srv])
            writer = NO.http_writer(srv.endpoint, "m0")
        meta = NO.write_notes(out, writer, a.mock)
    finally:
        if srv is not None:
            srv.stop()
    paths = H.build(Path(a.score), out, out / "experience")
    print(json.dumps({"cards": len(st["cards"]), "notes": meta, "experience": paths}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sets")
    p.add_argument("--write", action="store_true")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("collect")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-set", required=True, choices=["E_a", "E_b", "P"])
    p.add_argument("--mock", action="store_true")
    p = sub.add_parser("score")
    p.add_argument("--out", required=True)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6")
    p.add_argument("--label-topics", action="store_true")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--mock", action="store_true")
    p = sub.add_parser("cards")
    p.add_argument("--score", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--notes-gpu", default="0")
    p.add_argument("--n-boot", type=int, default=C.N_BOOT)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--mock-inject-violation", action="store_true")
    p = sub.add_parser("analyze")
    p.add_argument("--eb", required=True)
    p.add_argument("--ea", required=True)
    p.add_argument("--hist", required=True)
    p.add_argument("--notes")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=C.N_BOOT)
    p = sub.add_parser("smoke")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--history-out")
    p.add_argument("--out", required=True)
    p.add_argument("--model-path")
    p.add_argument("--mock", action="store_true")
    p = sub.add_parser("describe")
    a = ap.parse_args(argv)
    if a.cmd == "sets":
        from rse import sets as SE
        return SE.main((["--write"] if a.write else []) + (["--check"] if a.check else []))
    if a.cmd == "describe":
        print(json.dumps(C.describe()))
        return 0
    if a.cmd == "collect":
        from rse import collect as CO
        CO.collect([Path(x) for x in a.runs], Path(a.out), a.eval_set, a.mock)
        return 0
    if a.cmd == "score":
        from rse import score as SC
        m = SC.run(Path(a.out), _gpus(a.gpus), a.mock, a.concurrency, label_topics_flag=a.label_topics)
        return 2 if m["errors"] else 0
    if a.cmd == "cards":
        return cmd_cards(a)
    if a.cmd == "analyze":
        from rse import analyze as AN
        r = AN.analyze(Path(a.eb), Path(a.ea), Path(a.hist), Path(a.notes) if a.notes else None, Path(a.out), a.n_boot)
        print(json.dumps({"D1": r["D1"], "D2": r["D2"], "branch": r["rule"][1]}, ensure_ascii=False))
        return 0
    if a.cmd == "smoke":
        from rse import smoke as SM
        r = SM.run([Path(x) for x in a.runs], [Path(x) for x in a.scores],
                   Path(a.history_out) if a.history_out else None, Path(a.out), a.mock, a.model_path)
        print(json.dumps({k: r[k]["pass"] for k in ("build", "isolation", "note", "generation", "throughput")}))
        return 0 if r["pass"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
