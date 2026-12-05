"""FW-01 question sets (K0): P_dev, P_sel, P_eval, P_final, six E2 screens and a smoke set, all from
simple_math_pool (DAPO-Math-17K deduplicated, 14,738 items).

    python -I -m fw01.splits --write          # fw01/data/splits_v1.json + hashes (idempotent; refuses to change it)
    python -I -m fw01.splits --check          # recompute and compare with the file

Design default (02 §2): carve the sets from RP's idle confirm[125:] ∪ confirm_retry[375:]. RP's splits.py lived in the
paperb-arr worktree, which is not on this machine (2026-12-05), so the documented fallback applies: draw from the pool
with FW-01's own seed and exclude everything the pilot or Paper B could have touched. When RP's splits are rebuilt
they must exclude fw01/data/splits_v1.json (all roles), and vice versa (run_report "偏离设计").

Excluded before drawing:
- simple_math_eval and simple_math_test (Paper B's eval / test 500 each; the test 500 joins the P_dev panel
  separately as dataset simple_math_test, 02 §2 "主面板");
- the pilot's possible training sets: rsicore.draws' screen of seed 42 for rounds 0..6 (Paper B's fixed training set
  is round 1; earlier per-generation screens used later rounds), whichever the pilot used (E0 checks the actual ids
  from the server records and marks P_dev "历史暴露未核实" if they cannot be read).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "fw01" / "data" / "splits_v1.json"
SEED = "fw01:splits:v1"
SIZES = (("P_dev", 1500), ("P_sel", 250), ("P_eval", 250), ("P_final", 1000),
         ("screen_1", 500), ("screen_2", 500), ("screen_3", 500), ("screen_4", 500), ("screen_5", 500),
         ("screen_6", 500), ("smoke", 200))
PILOT_SEED, PILOT_ROUNDS = 42, range(0, 7)


def _ids(name: str) -> list[str]:
    return json.loads((REPO / "data" / "splits" / name / "pool.json").read_text())


def pilot_screens(pool: list[str], excl: set) -> dict:
    """rsicore.draws.simple_draw's screen for seed 42, math, rounds 0..6 (500 items each)."""
    cand = sorted(set(pool) - excl)
    return {r: sorted(random.Random(f"{PILOT_SEED}:simple:math:{r}").sample(cand, 500)) for r in PILOT_ROUNDS}


def sha(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def build() -> dict:
    pool = json.loads((REPO / "simple_data" / "math" / "pool_ids.json").read_text())
    ev, te = set(_ids("simple_math_eval")), set(_ids("simple_math_test"))
    base_excl = ev | te
    pil = pilot_screens(pool, base_excl)
    excl = base_excl | {i for v in pil.values() for i in v}
    cand = sorted(set(pool) - excl)
    rng = random.Random(SEED)
    order = list(cand)
    rng.shuffle(order)
    roles, k = {}, 0
    for name, n in SIZES:
        roles[name] = sorted(order[k:k + n])
        k += n
    if k > len(order):
        raise SystemExit(f"not enough items: need {k}, have {len(order)}")
    assert_disjoint(roles)
    for name, ids in roles.items():
        assert not set(ids) & excl, name
    return {"version": "v1", "seed": SEED, "pool": "simple_math_pool", "pool_n": len(pool),
            "excluded": {"simple_math_eval": len(ev), "simple_math_test": len(te),
                         "pilot_screens_seed42_rounds_0_6": len({i for v in pil.values() for i in v}),
                         "total": len(excl)},
            "candidates": len(cand), "roles": roles, "sha256": {r: sha(v) for r, v in roles.items()},
            "panel_test": {"dataset": "simple_math_test", "n": len(te), "sha256": sha(te),
                           "note": "Paper B's test 500 (scores seen by the authors, never read by an editor): part "
                                   "of the P_dev panel (02 §2)"},
            "rp_note": "RP's splits (paperb-arr/splits.py) are not on this machine; rebuilt RP splits must exclude "
                       "every role here."}


def assert_disjoint(roles: dict):
    names = list(roles)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ov = set(roles[names[a]]) & set(roles[names[b]])
            if ov:
                raise AssertionError(f"{names[a]} and {names[b]} overlap ({len(ov)} ids)")


def load() -> dict:
    d = json.loads(OUT.read_text())
    for r, ids in d["roles"].items():
        if sha(ids) != d["sha256"][r]:
            raise RuntimeError(f"{OUT}: role {r} does not match its sha256 (file edited?)")
    return d


def role(name: str) -> list[str]:
    return list(load()["roles"][name])


def panel_test_ids() -> list[str]:
    """Paper B's test 500 (dataset simple_math_test), the second part of the P_dev panel; checked against its hash."""
    ids = sorted(_ids("simple_math_test"))
    want = load()["panel_test"]["sha256"]
    if sha(ids) != want:
        raise RuntimeError("simple_math_test ids changed since splits_v1.json was written")
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--export", metavar="DIR", help="write one <role>.json id list per role into DIR")
    a = ap.parse_args(argv)
    d = build()
    if a.write:
        if OUT.exists():
            old = json.loads(OUT.read_text())
            if old["sha256"] != d["sha256"]:
                raise SystemExit(f"{OUT} exists with different sets: refusing to overwrite (delete it deliberately)")
            print(f"{OUT} unchanged")
        else:
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(d, indent=1))
            print(f"wrote {OUT}")
    if a.check:
        old = load()
        print("check:", "OK" if old["sha256"] == d["sha256"] else "MISMATCH")
        if old["sha256"] != d["sha256"]:
            return 1
    if a.export:
        out = Path(a.export)
        out.mkdir(parents=True, exist_ok=True)
        for r, ids in load()["roles"].items():
            (out / f"{r}.json").write_text(json.dumps(ids))
        print(f"exported {len(d['roles'])} roles to {out}")
    print(json.dumps({"candidates": d["candidates"], "excluded": d["excluded"],
                      "sizes": {r: len(v) for r, v in d["roles"].items()},
                      "P_final_sha256": d["sha256"]["P_final"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
