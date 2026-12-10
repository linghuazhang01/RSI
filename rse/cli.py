#!/usr/bin/env python
"""iter-1 command line (scripts/rse/*.sh call it; every subcommand has --mock for the laptop).

    python -I rse/cli.py sets [--write] [--check] [--verify]
    python -I rse/cli.py export-items [--items-dir D]               # per-role item files + S view: ONCE, CPU only
    python -I rse/cli.py resolve-model --model KEY [--tokenizer DIR] # checkpoint tokenizer dir + fingerprint
    python -I rse/cli.py preflight --run-dir OUT --refdir ITER0_CANDIDATE_EVAL [--model-path M] [--mock]
                                  # before any GPU work: reference dirs fully checked, run lock created
    python -I rse/cli.py binding  --run-dir OUT [--guard-calib F] [--reference SCORE_DIR] [--experience CARD_DIR]
                                  # the --set rse.binding.* lines of a session launch
    python -I rse/cli.py collect  --runs RUN [RUN ...] --out SCORE_DIR --eval-set E_a|E_b|P [--mock]
    python -I rse/cli.py guard-calibrate --score SCORE_DIR --out GUARD_DIR --gpus 0,...,6 [--mock]
    python -I rse/cli.py score    --out SCORE_DIR --gpus 0,...,6 --guard-calib GUARD_DIR/calibration_v3.json
                                  (--reference ITER0_SCORE_DIR | --fresh-reference) [--label-topics] [--mock]
    python -I rse/cli.py stage-gate --score SCORE_DIR --role E_a|P  # A/A + drift before cards (exit 1 on failure)
    python -I rse/cli.py make-mock-reference --out DIR --eval-set E_a|E_b|P      # laptop only: synthetic iter-0 data
    python -I rse/cli.py cards    --score SCORE_DIR --out CARD_DIR [--notes-gpu 0] [--mock]   # staged + atomic
    python -I rse/cli.py verify-experience --cards CARD_DIR         # completion record + E_b blind audit
    python -I rse/cli.py analyze  --eb EB_SCORE --ea EA_SCORE --hist EA_SCORE --notes CARD_DIR --out DIR
    python -I rse/cli.py smoke    --runs RUN ... --scores SCORE ... --history-out DIR --guard GUARD_DIR --cards CARD_DIR
                                  --out DIR [--mock]
    python -I rse/cli.py trace    --root CANDIDATE_GENERATION_DIR [--out FILE]          # offline trace report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "eval")]

from rse import config as C  # noqa: E402


def _gpus(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def cmd_cards(a) -> int:
    from rse import notes as NO
    from rse import publish as PB
    out = Path(a.out)

    def writer_factory(staging: Path, st: dict):
        if a.mock:
            def writer(msgs, attempt):
                return NO.mock_writer((staging / "cards.md").read_text(), st["ledger"], attempt,
                                      inject_violation=a.mock_inject_violation)
            writer.wants_attempt = True
            return writer, None
        cj = json.loads((Path(a.score) / "candidates.json").read_text())
        from rsicore.config import resolve_model
        from rsicore.servers import VLLMServer, install_exit_handlers, start_all
        install_exit_handlers()
        srv = VLLMServer(Path(resolve_model(cj["model_path"])), "m0", [int(a.notes_gpu)], enable_lora=False,
                         extra_args=C.profile().server_args(), seed=C.SEED, log_dir=out.parent / (out.name + "_servers"),
                         ready_timeout_s=3600)
        start_all([srv])
        return NO.http_writer(srv.endpoint, "m0", request_log=staging / "notes_http.json"), srv.stop
    r = PB.publish(Path(a.score), out, writer_factory, a.mock, a.n_boot)
    print(json.dumps(r, ensure_ascii=False, default=str))
    return 0


def cmd_resolve_model(a) -> int:
    """scripts/rse/common.sh (real runs): the checkpoint dir of --model through the CLI's own model resolution
    (rsicore.config.resolve_model, eval/ on the path) and its tokenizer fingerprint. --tokenizer DIR (RSE_TOKENIZER
    given by the user) must have the same tokenizer files' fingerprint, else refused. Prints: tokenizer dir, fingerprint."""
    from rsicore.config import resolve_model

    from rse import note as N
    ck = Path(resolve_model(str(a.model)))
    if not ck.is_dir():
        raise SystemExit(f"rse resolve-model: the checkpoint of {a.model} is not a directory: {ck} (MODELS_DIR?)")
    fp = N.tokenizer_fingerprint(ck)
    tok = Path(a.tokenizer).resolve() if a.tokenizer else ck.resolve()
    if tok != ck.resolve() and N.tokenizer_fingerprint(tok) != fp:
        raise SystemExit(f"rse resolve-model: RSE_TOKENIZER={tok} is not the tokenizer of the checkpoint {ck} "
                         f"(fingerprint {N.tokenizer_fingerprint(tok)} != {fp}): another model's tokenizer is refused")
    print(str(tok))
    print(fp)
    return 0


def _location_problems(paths: dict, mock: bool) -> tuple[list[str], dict]:
    """Held-out material must lie under a root the editor / replay sandbox denies (repo root or $HOME; audit round 2
    B3a). Real runs: every given path; mock: the held-out item files only (laptop score dirs live in a temp dir)."""
    from rsicore.config import ROOT
    roots = {"repo": Path(ROOT).resolve(), "home": Path.home().resolve()}
    rep, bad = {}, []
    for k, v in paths.items():
        q = Path(v).resolve()
        under = [n for n, r in roots.items() if q == r or r in q.parents]
        rep[k] = {"path": str(q), "denied_roots": under}
        if not under and (not mock or k == "heldout_items"):
            bad.append(f"{k} {q} is not under the repo or $HOME: the editor / replay sandbox could read it "
                       "(scripts/rse/README.md: where held-out material must live)")
    return bad, rep


def cmd_preflight(a) -> int:
    """Before any GPU work: role item files and the S view (hash check only: the pool is never read here), held-out
    locations, the three reference dirs (full check, this interpreter = the grader), the tokenizer binding, then the
    run lock core."""
    import os

    from fw01 import gen as G
    from rse import items as IT
    from rse import note as N
    from rse import reference as REF
    from rse import runlock as RL
    from rse import sets as SE
    mock = bool(a.mock)
    vf = SE.verify_files()
    if not vf["ok"]:
        raise SystemExit(f"rse preflight: role files do not match the manifest: {vf['problems']}")
    items = IT.verify()                       # never exports: the export is an explicit CPU step (export-items)
    bad, loc = _location_problems({"heldout_items": IT.heldout_dir(), "run_dir": a.run_dir, "reference_dirs": a.refdir,
                                   "sets_manifest": C.MANIFEST}, mock)
    if bad:
        raise SystemExit("rse preflight: held-out material is readable by the sandbox:\n  - " + "\n  - ".join(bad))
    refs = REF.preflight(Path(a.refdir), mock, a.model_path, skip=tuple(a.fresh_roles or ()))
    tok_sha = None
    if mock:
        fp = f"mock:{C.MODEL}"
    else:
        from rsicore.config import resolve_model
        ck = Path(resolve_model(str(a.model_path)))
        fp = G.model_fingerprint(ck, False)
        tok_sha = N.tokenizer_fingerprint(ck)
        if os.environ.get(C.TOKENIZER_SHA_ENV) != tok_sha or not os.environ.get(C.TOKENIZER_ENV):
            raise SystemExit(f"rse preflight: {C.TOKENIZER_ENV} / {C.TOKENIZER_SHA_ENV} are not the checkpoint's "
                             f"tokenizer ({os.environ.get(C.TOKENIZER_SHA_ENV)} != {tok_sha}); scripts/rse/common.sh "
                             "sets them through `rse/cli.py resolve-model`")
    core = {"model": C.MODEL, "model_fingerprint": fp, "mock": mock, "backend": C.gdn_backend(),
            "grader": G.grader_version(), "items_manifest_sha256": hashlib.sha256(json.dumps(items, sort_keys=True)
                                                                                 .encode()).hexdigest(),
            "tokenizer_sha256": tok_sha, "references": refs, "sets_sha256": SE.load()["sha256"]}
    lk = RL.create(Path(a.run_dir), core)
    print(json.dumps({"run_lock": str(RL.path(Path(a.run_dir))), "core_sha": lk["core_sha"], "locations": loc}))
    return 0


def cmd_binding(a) -> int:
    """--set lines binding a session launch to the run lock, the guard calibration, the reference of the stage its
    experience comes from, and the published experience."""
    from rse import degen as DEG
    from rse import publish as PB
    from rse import runlock as RL
    import os
    lk = RL.verify(Path(a.run_dir), tokenizer_sha256=os.environ.get(C.TOKENIZER_SHA_ENV) or None)
    out = [f"rse.binding.run_lock={json.dumps(lk['core_sha'])}"]
    if a.guard_calib:
        cal = DEG.load_calibration(Path(a.guard_calib))
        RL.verify(Path(a.run_dir), guard_calibration=cal["hash"])
        out.append(f"rse.binding.guard_calibration={json.dumps(cal['hash'])}")
    if a.reference:
        man = json.loads((Path(a.reference) / "reference" / "reference_manifest.json").read_text())
        out.append(f"rse.binding.reference={json.dumps(man['sha256'])}")
    if a.experience:
        out.append(f"rse.binding.experience={json.dumps(PB.verify(Path(a.experience)))}")
    print("\n".join(out))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sets")
    p.add_argument("--write", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p = sub.add_parser("export-items")
    p.add_argument("--items-dir")
    p = sub.add_parser("resolve-model")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer")
    p = sub.add_parser("preflight")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--refdir", required=True)
    p.add_argument("--model-path")
    p.add_argument("--fresh-roles", nargs="*", default=[], choices=["P", "E_a", "E_b"],
                   help="roles whose reference is generated fresh (versioned): their iter-0 source is not checked")
    p.add_argument("--mock", action="store_true")
    p = sub.add_parser("binding")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--guard-calib")
    p.add_argument("--reference")
    p.add_argument("--experience")
    p = sub.add_parser("authorize")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--mock", action="store_true")
    p = sub.add_parser("guard-state")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--guard", required=True)
    p = sub.add_parser("verify-chain")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--score", required=True)
    p.add_argument("--role", required=True, choices=["E_a", "P"])
    p.add_argument("--cards")
    p.add_argument("--launch", help="a session run dir whose allocation binding must name this chain")
    p.add_argument("--eb")
    p = sub.add_parser("ref-version")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--role", required=True, choices=["E_a", "E_b", "P"])
    p.add_argument("--version", default="")
    p.add_argument("--scoring", action="store_true", help="this stage scores the role (a new version may start)")
    p = sub.add_parser("stage-gate")
    p.add_argument("--score", required=True)
    p.add_argument("--role", required=True, choices=["E_a", "P"])
    p.add_argument("--n-boot", type=int, default=C.N_BOOT)
    p = sub.add_parser("verify-experience")
    p.add_argument("--cards", required=True)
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
    p.add_argument("--guard-calib", required=True)
    p.add_argument("--reference")
    p.add_argument("--fresh-reference", action="store_true")
    p.add_argument("--reference-version")
    p.add_argument("--mock", action="store_true")
    p = sub.add_parser("guard-calibrate")
    p.add_argument("--score", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6")
    p.add_argument("--mock", action="store_true")
    p = sub.add_parser("make-mock-reference")
    p.add_argument("--out", required=True)
    p.add_argument("--eval-set", required=True, choices=["E_a", "E_b", "P"])
    p = sub.add_parser("trace")
    p.add_argument("--root", required=True)
    p.add_argument("--out")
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
    p.add_argument("--smoke", action="store_true", help="smoke readout (scaled validity, separate output dir, no "
                                                        "method decision)")
    p = sub.add_parser("smoke")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--history-out")
    p.add_argument("--guard")
    p.add_argument("--cards")
    p.add_argument("--out", required=True)
    p.add_argument("--model-path")
    p.add_argument("--mock", action="store_true")
    p = sub.add_parser("describe")
    a = ap.parse_args(argv)
    C.gdn_backend()                 # RSI_GDN_PREFILL_BACKEND defaults to triton for every server an rse stage starts
    if a.cmd == "sets":
        from rse import sets as SE
        return SE.main((["--write"] if a.write else []) + (["--check"] if a.check else [])
                       + (["--verify"] if a.verify else []))
    if a.cmd == "export-items":
        from rse import items as IT
        print(json.dumps(IT.export(Path(a.items_dir) if a.items_dir else None)))
        return 0
    if a.cmd == "resolve-model":
        return cmd_resolve_model(a)
    if a.cmd == "preflight":
        return cmd_preflight(a)
    if a.cmd == "binding":
        return cmd_binding(a)
    if a.cmd == "authorize":
        from rse import smoke as SM
        print(json.dumps(SM.authorize(Path(a.run_dir), bool(a.mock))))
        return 0
    if a.cmd == "guard-state":
        from rse import degen as DEG
        st = DEG.state(Path(a.guard), Path(a.run_dir))
        print(json.dumps(st))
        return 0 if st["complete"] else 1
    if a.cmd == "verify-chain":
        from rse import chain as CH
        binding = None
        if a.launch:
            from rse import collect as CO
            binding = CO.allocation(Path(a.launch)).get("binding") or {}
        r = CH.verify(Path(a.run_dir), Path(a.score), a.role, Path(a.cards) if a.cards else None, binding=binding,
                      eb_dir=Path(a.eb) if a.eb else None)
        print(json.dumps(r, default=str))
        return 0 if r["ok"] else 1
    if a.cmd == "ref-version":
        from rse import runlock as RL
        want = a.version or RL.IMPORTED_REFERENCE
        cur = RL.reference_version(Path(a.run_dir), a.role)
        if cur is not None and cur != want and not (a.scoring and want not in
                                                    ((RL.load(Path(a.run_dir)).get("reference_versions") or {})
                                                     .get(a.role) or [])):
            raise SystemExit(f"rse: {a.role} reference version {want!r} requested, the run's current version is "
                             f"{cur!r} (set RSE_REF_VERSION_{a.role}={'' if cur == RL.IMPORTED_REFERENCE else cur} "
                             "consistently; a superseded version is never used)")
        print(want)
        return 0
    if a.cmd == "stage-gate":
        from rse import gates as GA
        r = GA.run(Path(a.score), a.role, a.n_boot)
        print(json.dumps({"pass": r["pass"], "verdict": r["verdict"], "checks": r["checks"]}, ensure_ascii=False,
                         default=float))
        return 0 if r["pass"] else 1
    if a.cmd == "verify-experience":
        from rse import publish as PB
        print(PB.verify(Path(a.cards)))
        return 0
    if a.cmd == "describe":
        print(json.dumps(C.describe()))
        return 0
    if a.cmd == "collect":
        from rse import collect as CO
        CO.collect([Path(x) for x in a.runs], Path(a.out), a.eval_set, a.mock)
        return 0
    if a.cmd == "score":
        from rse import score as SC
        m = SC.run(Path(a.out), _gpus(a.gpus), a.mock, a.concurrency, label_topics_flag=a.label_topics,
                   guard_calib=Path(a.guard_calib), reference=Path(a.reference) if a.reference else None,
                   fresh_reference=a.fresh_reference, reference_version=a.reference_version)
        return 2 if m["errors"] else 0
    if a.cmd == "guard-calibrate":
        from rse import degen as DEG
        from rse import runlock as RL
        cj = json.loads((Path(a.score) / "candidates.json").read_text())
        rd = RL.find_out(Path(a.out))
        if rd is None:
            raise SystemExit("rse guard-calibrate: no run_lock.json above the guard dir (run the preflight first)")
        r = DEG.run_calibration(Path(a.out), cj.get("model_path"), _gpus(a.gpus), a.mock, run_dir=rd)
        print(json.dumps(r))
        return 0 if r["stability_pass"] else 1
    if a.cmd == "make-mock-reference":
        from rse import reference as REF
        print(REF.make_mock_reference(Path(a.out), a.eval_set))
        return 0
    if a.cmd == "trace":
        from rse import trace as T
        res = T.run_dir(Path(a.root))
        need = [r for r in res if r["needs_trace"]]
        summ = {"sessions": len(res), "load_edit_programs": len(need), "recovered": sum(r["recovered"] for r in need),
                "slice_artifact_true": sum((r["check"]["slice_artifact"] is True) for r in need),
                "slice_artifact_false": sum((r["check"]["slice_artifact"] is False) for r in need),
                "flags": {f: sum(1 for r in need if r["check"]["flag"] == f) for f in
                          sorted({str(r["check"]["flag"]) for r in need})}}
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
        print(json.dumps(summ))
        return 0
    if a.cmd == "cards":
        return cmd_cards(a)
    if a.cmd == "analyze":
        from rse import analyze as AN
        r = AN.analyze(Path(a.eb), Path(a.ea), Path(a.hist), Path(a.notes) if a.notes else None, Path(a.out), a.n_boot,
                       smoke=a.smoke)
        if a.smoke:                       # never a method decision; written to <out>/smoke_readout only
            print(json.dumps({"smoke_readout": str(Path(a.out) / "smoke_readout"), "method_decision": None}))
            return 0
        if r["gate0"]["pass"]:
            print(json.dumps({"gate0": "pass", "D1": r["D1"], "D2": r["D2"], "branch": r["rule"][1]}, ensure_ascii=False))
        else:
            print(json.dumps({"gate0": "FAIL", "verdict": r["verdict"],
                              "failed": [c["name"] for c in r["gate0"]["checks"] if not c["pass"]]}, ensure_ascii=False))
        return 0
    if a.cmd == "smoke":
        from rse import smoke as SM
        r = SM.run([Path(x) for x in a.runs], [Path(x) for x in a.scores],
                   Path(a.history_out) if a.history_out else None, Path(a.out), a.mock, a.model_path,
                   guard_dir=Path(a.guard) if a.guard else None, card_dir=Path(a.cards) if a.cards else None)
        print(json.dumps({**{k: r[k]["pass"] for k in SM.CHECKS}, "all_checks_pass": r["pass"],
                          "execution_permitted": r["execution_permitted"]}))
        return 0 if r["execution_permitted"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
