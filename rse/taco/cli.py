#!/usr/bin/env python
"""TACO-Verified construction set T_S command line (scripts/rse/taco_00_prepare.sh calls it). Exit codes: 0 ok,
1 mismatch / verification failure, 3 the selection needs more reference checks.

    python -I rse/taco/cli.py lcb-keys-check                       # LiveCodeBench keys: counts only
    python -I rse/taco/cli.py candidates [--out F]                 # funnel + the refcheck plan
    python -I rse/taco/cli.py refcheck [--backend docker|local|fake] [--procs N] [--max-rounds 3] [--mock]
    python -I rse/taco/cli.py select [--write | --verify | --check] [--mock]
    python -I rse/taco/cli.py export-items [--items-dir D] [--verify | --sync]
    python -I rse/taco/cli.py prepare [--backend B] [--procs N] [--max-rounds 3] [--mock]
                                      # candidates + refcheck rounds + select --write + export-items --sync
                                      # (an existing manifest: select --verify + export-items --sync)
    python -I rse/taco/cli.py verify [--items-dir D]               # select --verify + export-items --verify
    python -I rse/taco/cli.py stats                                # counts of the manifest (or a dry build)
The fake grader backend is for mock runs only (--mock or RSE_MOCK=1); a manifest made from a fake refcheck is refused
outside mock runs. Nothing printed here names a LiveCodeBench problem.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if sys.path and os.path.abspath(sys.path[0] or ".") == str(Path(__file__).resolve().parent):
    sys.path.pop(0)                          # rse/taco/ itself must not shadow top-level modules
sys.path[:0] = [str(_ROOT), str(_ROOT / "eval")]

from rse.taco import config as T  # noqa: E402


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, sort_keys=True, default=str))


def _mock(a) -> bool:
    return bool(getattr(a, "mock", False)) or os.environ.get("RSE_MOCK") == "1"


def _summary(d: dict) -> dict:
    sel = d["sel"]
    return {"complete": sel["complete"], "n_selected": len(sel["ids"]), "need_refcheck": len(sel["need_refcheck"]),
            "by_stratum": sel["by_stratum"], "shortfall": sel["shortfall"], "funnel": d["funnel"],
            "counts": d["counts"], "lcb_rows_hashed": d["lcb"]["n"]}


def cmd_lcb_keys_check(a) -> int:
    from rse.taco import sets as SE
    lk = SE.lcb_keys()
    _print({"rows": lk["n"], "pid_keys": len(lk["pid"]), "title_keys": len(lk["title"]), "stmt_keys": len(lk["stmt"]),
            "head_keys": len(lk["head"]), "distinct_shingles": len(lk["shingle_index"]),
            "matches_sets_lcb": True})
    return 0


def cmd_candidates(a) -> int:
    from rse.taco import sets as SE
    cls = SE.classify(SE.iter_normalised(), SE.lcb_keys())
    plan = SE.plan_refcheck(cls["cands"], SE.load_refcheck())
    out = {"funnel": cls["funnel"], "refcheck_plan_n": len(plan)}
    if a.out:
        SE._write(Path(a.out), json.dumps(dict(out, refcheck_plan=plan), indent=1) + "\n")
    _print(out)
    return 0


def _grader(a):
    from rse.taco import items as IT
    b = a.backend or os.environ.get("RSE_LCB_SANDBOX") or ("fake" if _mock(a) else "docker")
    if b == "fake" and not _mock(a):
        raise SystemExit("rse.taco.cli: the fake grader is for mock runs only (--mock / RSE_MOCK=1)")
    kw = {"procs": a.procs} if a.procs else {}
    return IT.make_grader(_mock(a), None, backend=b, index=IT.load_tests_index(), **kw)


def _refcheck_rounds(a) -> dict:
    from rse.taco import sets as SE
    lk = SE.lcb_keys()
    cls = SE.classify(SE.iter_normalised(), lk)
    g = None
    rounds = []
    for _ in range(max(1, int(a.max_rounds))):
        plan = SE.plan_refcheck(cls["cands"], SE.load_refcheck())
        if not plan:
            break
        g = g or _grader(a)
        rec = SE.run_refcheck(plan, g, batch=int(a.batch))
        rounds.append({"planned": len(plan), "faults": rec.get("_faults", 0)})
    sel = SE.select_from(cls["cands"], SE.load_refcheck())
    return {"rounds": rounds, "complete": sel["complete"], "n_selected": len(sel["ids"]),
            "need_refcheck": len(sel["need_refcheck"]), "lk": lk}


def cmd_refcheck(a) -> int:
    r = _refcheck_rounds(a)
    r.pop("lk")
    _print(r)
    return 0 if r["complete"] else 3


def cmd_select(a) -> int:
    from rse.taco import sets as SE
    if a.verify:
        r = SE.verify()
        _print(r)
        return 0 if r["ok"] else 1
    d = SE.build()
    s = _summary(d)
    if not d["sel"]["complete"]:
        _print(s)
        return 3
    if a.write:
        m = SE.write(d=d, allow_fake=_mock(a))
        s["written"] = str(T.MANIFEST)
        s["sha256"] = m["sha256"][T.ROLE]
    elif a.check:
        mp = Path(T.MANIFEST)
        if mp.exists():
            old = SE.manifest(mp)
            s["matches_manifest"] = old["sha256"][T.ROLE] == SE.sha(d["sel"]["ids"])
            _print(s)
            return 0 if s["matches_manifest"] else 1
        s["matches_manifest"] = None
    _print(s)
    return 0


def cmd_export_items(a) -> int:
    from rse.taco import items as IT
    d = Path(a.items_dir) if a.items_dir else None
    if a.verify:
        man = IT.verify(d)
        _print({"verified": True, "roles": man["roles"]})
    elif a.sync:
        r = IT.sync(d)
        _print({"action": r["action"], "roles": r["manifest"]["roles"]})
    else:
        man = IT.export(d)
        _print({"exported": True, "roles": man["roles"]})
    return 0


def cmd_prepare(a) -> int:
    from rse.taco import items as IT
    from rse.taco import sets as SE
    if Path(T.MANIFEST).exists():
        r = SE.verify()
        _print({"select_verify": r})
        if not r["ok"]:
            return 1
    else:
        rr = _refcheck_rounds(a)
        lk = rr.pop("lk")
        _print({"refcheck": rr})
        if not rr["complete"]:
            return 3
        d = SE.build(lk=lk)
        m = SE.write(d=d, allow_fake=_mock(a))
        _print({"written": str(T.MANIFEST), "sha256": m["sha256"][T.ROLE], **SE.stats(m)})
    r = IT.sync(Path(a.items_dir) if a.items_dir else None)
    _print({"items": r["action"], "roles": r["manifest"]["roles"]})
    return 0


def cmd_verify(a) -> int:
    from rse.taco import items as IT
    from rse.taco import sets as SE
    r = SE.verify()
    out = {"select": r}
    if r["ok"]:
        try:
            IT.verify(Path(a.items_dir) if a.items_dir else None)
            out["items"] = "verified"
        except SystemExit as e:
            out["items"] = str(e)
            r["ok"] = False
    _print(out)
    return 0 if r["ok"] else 1


def cmd_stats(a) -> int:
    from rse.taco import sets as SE
    if Path(T.MANIFEST).exists():
        _print(SE.stats(SE.manifest()))
    else:
        _print(dict(_summary(SE.build()), note="no manifest yet: dry build"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lcb-keys-check").set_defaults(func=cmd_lcb_keys_check)
    p = sub.add_parser("candidates")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_candidates)

    def grading(p):
        p.add_argument("--backend", choices=("docker", "local", "fake"), default=None)
        p.add_argument("--procs", type=int, default=None)
        p.add_argument("--max-rounds", type=int, default=3)
        p.add_argument("--batch", type=int, default=64)
        p.add_argument("--mock", action="store_true")
    p = sub.add_parser("refcheck")
    grading(p)
    p.set_defaults(func=cmd_refcheck)
    p = sub.add_parser("select")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    g.add_argument("--check", action="store_true")
    p.add_argument("--mock", action="store_true")
    p.set_defaults(func=cmd_select)
    p = sub.add_parser("export-items")
    p.add_argument("--items-dir", default=None)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--verify", action="store_true")
    g.add_argument("--sync", action="store_true")
    p.set_defaults(func=cmd_export_items)
    p = sub.add_parser("prepare")
    grading(p)
    p.add_argument("--items-dir", default=None)
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("verify")
    p.add_argument("--items-dir", default=None)
    p.set_defaults(func=cmd_verify)
    sub.add_parser("stats").set_defaults(func=cmd_stats)
    a = ap.parse_args(argv)
    return int(a.func(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
