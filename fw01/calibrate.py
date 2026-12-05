"""FW-01 iter-00 E2: calibration of the decision rule v2 before the first `analyze e2` (0 GPU, CPU only).

audit-01 #1 (user, 2026-12-05; run_report 偏离设计 #19): the nested-bootstrap upper bound of W_8^64 falls below the truth
in 8-44% of simulated data sets when the truth is just above δ_D, so Z is decided on the WIDEST of three upper bounds
(pool.conservative_upper) and only if this simulation shows that the whole rule's false-Z rate is <= 5%. The three-arm
Holm family is "confirmed" only if its null rejection rate is <= 5% here.

The simulation runs synthetic per-item difference matrices through the SAME code as the real analysis
(pool.Pool.from_matrices -> bootstrap -> per_group -> conservative_upper; three_arm_family). It reads only the design
of the collected pool from SCORE/candidates.json (groups, arms per group, usable flags if present), never a score.

Data-generating processes (points). Candidate k has a true effect mu_k drawn from a "kind".
  normal noise (se in --se-grid): per item i of a block d_ik = mu_k + u_i + e_ik, u_i ~ N(0, su) shared by every
    candidate (the common parent), e_ik ~ N(0, se);
  parent-Bernoulli ("bern", when SCORE/gen/parent exists): the parent's own per-item strict-64k accuracy p_i (its 16
    samples; no candidate is read) sets the item difficulties; a data set draws the parent's 16 samples per item once
    (shared) and each candidate's 4 samples from q_ik = clip(p_i + mu_k / 100, 0, 1). This is the realistic noise
    scale: a normal se larger than the real one makes the bounds wider and the rule look safer than it is, so the
    grid also includes a small se.
theta = the population W_8 (2-fold cross-fit, select strictly positive, read the other block; the readout's
expectation is the candidate's true gain over the items), by Monte Carlo; each kind is shifted so theta = --theta
(default δ_D + 0.05, just above the Z threshold, where false Z is most likely).
  Z check  : kinds normal / twopoint / rare at theta, se in --se-grid; event = lower bound <= 0 and widest upper < δ_D.
  Holm check: every arm's candidates have mu = 0 (all three-arm differences are exactly null); event = any rejection.
Limitations (reported in the file): item effects are homogeneous across items, script points are drawn like E0
candidates (the real script grid is fixed), the random arm is not paired to E0 modules / norms, no confirmation step.

    python -I fw01/calibrate.py --score OUT/e2_score --out OUT/results/calibration.json [--reps 400] [--workers 32]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fw01 import pool as PL  # noqa: E402

DELTA_D = 0.5
KINDS_Z = ("normal", "twopoint", "rare")
KEYS = list(PL.RULES) + list(PL.SAME_VIEW) + ["readout", "readout_bf"]


def design_from_candidates(score: Path) -> dict:
    """groups, per group the arms' candidate counts and usable flags (None -> usable), from candidates.json only."""
    cj = json.loads((Path(score) / "candidates.json").read_text())
    des: dict = {}
    for r in cj["candidates"]:
        if r["arm"] not in PL.ARMS:
            continue
        des.setdefault(int(r["group"]), {}).setdefault(r["arm"], []).append(r.get("usable") is not False)
    return {"groups": {str(g): {a: v for a, v in arms.items()} for g, arms in sorted(des.items())}}


def _effects(kind: str, shift: float, rng, n: int) -> np.ndarray:
    if kind == "normal":
        return rng.normal(-0.5 + shift, 1.5, n)
    if kind == "twopoint":
        return np.where(rng.random(n) < 0.25, 2.0, -2.0) + shift
    if kind == "rare":
        return np.where(rng.random(n) < 1 / 16, 6.0, -0.3) + shift
    if kind == "null":
        return np.zeros(n)
    raise ValueError(kind)


class Bern:
    """Item difficulties of the parent-Bernoulli process: p = {"sel": array, "eval": array} (0..1)."""
    GRID = np.linspace(-60.0, 60.0, 2401)

    def __init__(self, p: dict):
        self.p = {b: np.clip(np.asarray(v, dtype=float), 0.0, 1.0) for b, v in p.items()}
        allp = np.concatenate(list(self.p.values()))
        G = self.GRID[:, None] / 100.0
        self.gain = ((np.clip(allp + G, 0, 1) - allp).mean(axis=1)) * 100.0          # true gain of mu (points)
        self.gain_b, self.var_c, self.var_p = {}, {}, {}
        for b, pb in self.p.items():
            q = np.clip(pb + G, 0, 1)
            n = pb.size
            self.gain_b[b] = (q - pb).mean(axis=1) * 100.0
            self.var_c[b] = (q * (1 - q) / 4).sum(axis=1) / n ** 2 * 1e4               # var of the block mean, pts²
            self.var_p[b] = float((pb * (1 - pb) / 16).sum() / n ** 2 * 1e4)

    def at(self, table, mu):
        return np.interp(mu, self.GRID, table)


def population_W8(kind: str, shift: float, n_sel: int, n_eval: int, su: float, se: float, m: int = 100000,
                  seed: int = 7, bern: "Bern | None" = None) -> float:
    """theta: E[W_8] over the population, Monte Carlo over m groups of 8 (block means: true block gain + shared parent
    noise + own noise; the readout's expectation is the candidate's true gain)."""
    rng = np.random.default_rng(seed)
    mu = _effects(kind, shift, rng, 8 * m).reshape(m, 8)
    blocks = {}
    if bern is None:
        truth = mu
        for b, n in (("sel", n_sel), ("eval", n_eval)):
            blocks[b] = mu + rng.normal(0, su / math.sqrt(n), (m, 1)) + rng.normal(0, se / math.sqrt(n), (m, 8))
    else:
        truth = bern.at(bern.gain, mu)
        for b in ("sel", "eval"):
            blocks[b] = (bern.at(bern.gain_b[b], mu) + rng.normal(0, math.sqrt(bern.var_p[b]), (m, 1))
                         + rng.normal(0, 1, (m, 8)) * np.sqrt(bern.at(bern.var_c[b], mu)))
    w = 0.0
    for s, e in (("sel", "eval"), ("eval", "sel")):
        S = blocks[s]
        pos = S > 0
        k = np.argmax(np.where(pos, S, -np.inf), axis=1)
        val = truth[np.arange(m), k]
        w = w + 0.5 * np.where(pos.any(axis=1), val, 0.0)
    return float(w.mean())


def shift_for_theta(kind: str, theta: float, n_sel: int, n_eval: int, su: float, se: float,
                    bern: "Bern | None" = None) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if population_W8(kind, mid, n_sel, n_eval, su, se, bern=bern) < theta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def synthetic_pool(design: dict, kind: str, shift: float, n_sel: int, n_eval: int, su: float, se: float,
                   n_boot: int, rng, holm_arms: bool, bern: "Bern | None" = None) -> PL.Pool:
    cands, rows = [], []
    for g, arms in design["groups"].items():
        for arm in PL.ARMS:
            if arm != "E0" and not holm_arms:
                continue
            for k, usable in enumerate(arms.get(arm, [])):
                cands.append({"group": int(g), "arm": arm, "cid": f"g{g}_{arm}_{k}", "order": k, "usable": usable})
    mu = _effects(kind, shift, rng, len(cands))
    if bern is not None:
        n_sel, n_eval = bern.p["sel"].size, bern.p["eval"].size
    sel_ids = [f"s{i}" for i in range(n_sel)]
    eval_ids = [f"e{i}" for i in range(n_eval)]
    D = {}
    for b, n in (("sel", n_sel), ("eval", n_eval)):
        if bern is None:
            u = rng.normal(0, su, n)
            M = mu[:, None] + u[None, :] + rng.normal(0, se, (len(cands), n))
        else:
            pb = bern.p[b]
            par = rng.binomial(16, pb) / 16.0
            q = np.clip(pb[None, :] + mu[:, None] / 100.0, 0, 1)
            M = (rng.binomial(4, q) / 4.0 - par[None, :]) * 100.0
        for k, c in enumerate(cands):
            if not c["usable"]:
                M[k] = np.nan
        for key in KEYS:
            D[(key, b)] = M
    return PL.Pool.from_matrices(cands, D, sel_ids, eval_ids, n_boot=n_boot, seed=int(rng.integers(1 << 31)))


def one_rep(args: tuple) -> dict:
    design, kind, shift, n_sel, n_eval, su, se, n_boot, seed, holm_arms, bern_p = args
    rng = np.random.default_rng(seed)
    bern = Bern(bern_p) if bern_p is not None else None
    pool = synthetic_pool(design, kind, shift, n_sel, n_eval, su, se, n_boot, rng, holm_arms, bern)
    boot = pool.bootstrap()
    if holm_arms:
        fam = PL.three_arm_family(boot)["family"]
        return {"holm_any_reject": any(v["reject"] for v in fam.values())}
    W64 = boot["W8_E0_strict64"]
    pg = [r["W8_strict64"] for r in pool.per_group()]
    up = PL.conservative_upper(W64, pg, n_boot)
    return {"lo1": W64["lo1"], "nested_hi1": up["nested_hi1"], "max_hi1": up["max_hi1"],
            "false_Z": bool(W64["lo1"] <= 0 and up["max_hi1"] < DELTA_D),
            "false_Z_nested_only": bool(W64["lo1"] <= 0 and up["nested_hi1"] < DELTA_D)}


def _wilson_ub(x: int, n: int, z: float = 1.645) -> float:
    if n == 0:
        return 1.0
    p = x / n
    return float((p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def calibrate(score: Path, out: Path, reps: int, n_boot: int, workers: int, theta: float, su: float,
              se_grid: list[float], seed: int = 2026) -> dict:
    design = design_from_candidates(score)
    groups = design["groups"]
    n_sel, n_eval = 250, 250
    try:
        from fw01 import splits as S
        n_sel, n_eval = len(S.role("P_sel")), len(S.role("P_eval"))
    except Exception:  # noqa: BLE001 - the laptop mock may lack the role files
        pass
    rep = {"rule_version": PL.RULE_VERSION, "n_boot": n_boot, "reps": reps, "theta": theta, "delta_D": DELTA_D,
           "su": su, "se_grid": se_grid, "n_sel": n_sel, "n_eval": n_eval, "design": design,
           "n_groups": len(groups),
           "random_groups": sorted(int(g) for g, a in groups.items() if a.get("random")),
           "max_err": PL.CALIB_MAX_ERR, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "limitations": ["item effects homogeneous across items", "script points drawn like E0 candidates (the "
                           "real grid is fixed)", "random arm not paired to E0 modules / norms",
                           "no confirmation step (ignoring it can only raise the false-Z rate)"]}
    # parent-Bernoulli noise from the parent's own per-item accuracy (no candidate read)
    bern_p, noises = None, [("normal", se) for se in se_grid]
    pdir = Path(score) / "gen" / "parent"
    if pdir.exists():
        from fw01 import analyze as AN
        from fw01 import ladder as LD
        from fw01 import splits as S
        par = AN.load(pdir)
        bern_p = {b: LD.matrix(par, S.role(r), LD.K64, "strict") for b, r in (("sel", "P_sel"), ("eval", "P_eval"))}
        noises.append(("bern", None))
        rep["bern_parent_accuracy"] = {b: float(np.mean(v)) for b, v in bern_p.items()}
    else:
        rep["bern_parent_accuracy"] = None
        rep["limitations"].append("no parent records: normal noise only (the realistic noise scale is not checked)")
    rng = np.random.default_rng(seed)
    jobs, cells = [], []
    for kind in KINDS_Z:
        for noise, se in noises:
            bp = bern_p if noise == "bern" else None
            bern = Bern(bp) if bp is not None else None
            sh = shift_for_theta(kind, theta, n_sel, n_eval, su, se or 0.0, bern)
            cells.append({"check": "Z", "kind": kind, "noise": noise, "se": se, "shift": sh,
                          "theta_check": population_W8(kind, sh, n_sel, n_eval, su, se or 0.0, seed=99, bern=bern)})
            jobs += [(len(cells) - 1, (design, kind, sh, n_sel, n_eval, su, se or 0.0, n_boot,
                                       int(rng.integers(1 << 31)), False, bp)) for _ in range(reps)]
    for noise, se in noises:
        bp = bern_p if noise == "bern" else None
        cells.append({"check": "holm", "kind": "null", "noise": noise, "se": se})
        jobs += [(len(cells) - 1, (design, "null", 0.0, n_sel, n_eval, su, se or 0.0, n_boot,
                                   int(rng.integers(1 << 31)), True, bp)) for _ in range(reps)]
    res = [[] for _ in cells]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for (ci, _), r in zip(jobs, ex.map(one_rep, [a for _, a in jobs], chunksize=4)):
                res[ci].append(r)
    else:
        for ci, a in jobs:
            res[ci].append(one_rep(a))
    for c, rs in zip(cells, res):
        n = len(rs)
        if c["check"] == "Z":
            x = sum(r["false_Z"] for r in rs)
            c.update(n=n, false_Z=x / n if n else None, false_Z_wilson_ub95=_wilson_ub(x, n),
                     false_Z_nested_only=sum(r["false_Z_nested_only"] for r in rs) / n if n else None)
        else:
            x = sum(r["holm_any_reject"] for r in rs)
            c.update(n=n, fwer=x / n if n else None, fwer_wilson_ub95=_wilson_ub(x, n))
    zr = [c["false_Z"] for c in cells if c["check"] == "Z"]
    hr = [c["fwer"] for c in cells if c["check"] == "holm"]
    rep.update(cells=cells, Z_max_rate=max(zr) if zr else None, holm_max_fwer=max(hr) if hr else None,
               Z_ok=bool(zr) and max(zr) <= PL.CALIB_MAX_ERR, holm_ok=bool(hr) and max(hr) <= PL.CALIB_MAX_ERR,
               finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    return rep


def check_calibration(cal: dict | None, pool: PL.Pool, n_boot: int) -> tuple[dict | None, str | None]:
    """(cal, None) when the calibration file matches this analysis (rule version, n_boot, the pool's groups, arms per
    group and usable flags); else (None, reason): Z is then not allowed and the three-arm family is exploratory."""
    if not cal:
        return None, "no calibration file (run fw01/calibrate.py before the first analyze e2)"
    if cal.get("rule_version") != PL.RULE_VERSION:
        return None, f"calibration rule version {cal.get('rule_version')!r} != {PL.RULE_VERSION!r}"
    if int(cal.get("n_boot", -1)) != int(n_boot):
        return None, f"calibration n_boot {cal.get('n_boot')} != analysis n_boot {n_boot}"
    des: dict = {}
    for c in pool.cands:
        if c["arm"] in PL.ARMS:
            des.setdefault(str(c["group"]), {}).setdefault(c["arm"], []).append(bool(c.get("usable")))
    cal_g = (cal.get("design") or {}).get("groups") or {}
    shape = {g: {a: len(v) for a, v in arms.items()} for g, arms in des.items()}
    cal_shape = {g: {a: len(v) for a, v in arms.items()} for g, arms in cal_g.items()}
    if shape != cal_shape:
        return None, f"calibration design {cal_shape} != pool design {shape}"
    return cal, None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", required=True, help="the E2 score dir (reads candidates.json only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=400, help="simulated data sets per cell (MC SE at 5%%: about 0.011)")
    ap.add_argument("--n-boot", type=int, default=2000, help="must equal analyze e2 --n-boot")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--theta", type=float, default=DELTA_D + 0.05)
    ap.add_argument("--su", type=float, default=10.0, help="SD (points) of the per-item parent noise shared by all")
    ap.add_argument("--se-grid", default="10,20,30", help="SDs (points) of the per-item candidate noise (normal)")
    a = ap.parse_args(argv)
    rep = calibrate(Path(a.score), Path(a.out), a.reps, a.n_boot, a.workers, a.theta, a.su,
                    [float(x) for x in a.se_grid.split(",")])
    print(json.dumps({k: rep[k] for k in ("Z_ok", "Z_max_rate", "holm_ok", "holm_max_fwer", "n_groups",
                                          "random_groups")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
