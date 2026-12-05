"""FW-01 iter-00 E2: calibration of the decision rule v2 before the first formal `analyze e2` (0 GPU, CPU only).

audit-01 #1 (user, 2026-12-05; run_report 偏离设计 #19): the nested-bootstrap upper bound of W_8^64 falls below the truth
in 8-44% of simulated data sets when the truth is just above δ_D, so Z is decided on the WIDEST of three upper bounds
(pool.conservative_upper) and only if this simulation shows that the rule's false-Z rate is <= 5% at the pre-registered
check point θ = δ_D + 0.05. The three-arm Holm family is "confirmed" only if its family-wise error rate is <= 5% here.
audit-02 (moderator decisions after round 2; Codex R2-1..R2-3, agy V2-C1, V2-M1, V2-M2, V2-m2) rebuilt it:

Truth (R2-1 / V2-M2). A data set's truth is the readout the Pool estimates: per group and cross-fit fold, the TRUE
expected gain on the opposite block of the candidate that the real Pool selection (pool.Pool._W: strictly positive,
ties to the earlier session, unusable rows never selected) picks on the noisy selection block, 0 when nothing passes;
averaged over the two folds and the groups. θ(shift) = its expectation, solved by Monte Carlo with common random
numbers and bisection on the ACTUAL design (groups, arms, per-group usable masks from candidates.json). An independent
Monte Carlo (other seeds) checks the achieved θ and reports its standard error.

Data-generating processes (cells). Candidate k has a session effect mu_k from a "kind" (normal N(-0.5 + s, 1.5);
twopoint +2 w.p. 0.25 else -2, + s; rare +6 w.p. 1/16 else -0.3, + s; null 0).
  normal (se, su): per item i of a block d_ik = mu_k + u_i + e_ik; u_i ~ N(0, su) is the parent's per-item noise
    shared by every candidate of the data set, e_ik ~ N(0, se) the candidate's own; truth = mu_k.
  hetero (sg, se, su): as normal plus a fixed candidate×item interaction g_ik ~ N(0, sg); truth on block b =
    mu_k + mean_{i in b} g_ik (the selection block's g is not the readout block's g).
  bern (rho): the parent's own per-item strict-64k accuracy p_i (its 16 samples; no candidate is read) is the true
    item probability; the parent's 16 samples and each candidate's 4 samples are Bernoulli draws, candidate q_ik =
    clip(p_i + mu_k / 100, 0, 1); truth on block b = 100 · mean_{i in b}(q_ik - p_i). Candidates share the parent's
    seed block 0 (samples j 0..3): latent-uniform coupling, the candidate's sample j uses the parent's uniform of
    sample j with probability rho, else its own (marginals unchanged; rho in {0, 0.5, 0.8}).
Checks.
  Z (pass / fail): kinds normal / twopoint / rare at θ = δ_D + 0.05 in every cell; event = the real decide_branch gives
    Z (lower bound <= 0 and widest upper bound < δ_D; no confirmation step, which can only raise the rate).
  boundary (reported only): the same at θ = δ_D on a subset of cells.
  holm (pass / fail): composite nulls (V2-C1), CONDITIONAL on a fixed script grid (moderator, 2026-12-05: the script
    arm is a fixed, disclosed baseline and the analysis holds its points fixed, 偏离 #15, so the estimand is "E0 vs
    this grid"). Per cell the script points' true effects are drawn once from the kind (3 grid draws per kind, each
    its own cell) and held fixed over the cell's data sets; E0 and random sessions are drawn from the kind with the
    shift that makes the TRUE E0 − script W_4 difference (the analysis' readout on true gains) 0 for that grid, so
    E0 − random is null by construction; plus the all-zero null; event = any raw Holm rejection.
  Pass criteria (user-approved, run_report 偏离 #19): Z_ok = max over Z cells of the point false-Z rate <= 0.05;
  holm_ok = max over holm cells of the point FWER <= 0.05. Every cell's one-sided 95% Wilson upper bound is reported
  (not a criterion). A cell whose θ cannot be reached fails closed.
Speed (V2-m2): only the statistics the decision needs are bootstrapped (Pool.bootstrap(only=...): the same random
stream and the same helpers as the full analysis); rule and readout share one matrix.
Binding (R2-2): the file records the rule version, n_boot, reps, θ, δ_D, n_sel, n_eval, the full design, the digest of
the parent records used for bern, the scorer identity, the mock flag, the simulation spec (and its digest) and the
digest of this code and pool.py; check_calibration compares all of them with the analysis and recomputes Z_ok /
holm_ok from the cells. A non-mock calibration needs reps >= MIN_REPS (1000).

    python -I fw01/calibrate.py run   --score OUT/e2_score --out OUT/results/calibration.json [--reps 1000] [--workers 32]
    python -I fw01/calibrate.py check --score OUT/e2_score --cal OUT/results/calibration.json --n-boot 2000  # 0 = usable
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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
THETA = DELTA_D + 0.05          # the pre-registered check point (run_report 偏离 #19; user 2026-12-05)
MIN_REPS = 1000                 # data sets per cell of a non-mock calibration (audit-02 decision 3)
SPEC_VERSION = "fw01-e2-calibration v3 (audit-02, 2026-12-05)"
KINDS_Z = ("normal", "twopoint", "rare")
N_PARENT, N_CAND, SHARED = 16, 4, PL.ALIGNED_BLOCK
SEL_KEY = "strict64"            # the selection rule of W_8^64; the readout is the same strict-64k column
CODE_FILES = (Path(__file__).resolve(), Path(PL.__file__).resolve())


def default_spec() -> dict:
    """The pre-registered simulation (audit-02 decision 3). check_calibration requires exactly this spec."""
    nrm = [[0.0, 10.0], [10.0, 10.0], [30.0, 10.0]]
    return {"version": SPEC_VERSION, "theta": THETA, "theta_boundary": DELTA_D, "delta_D": DELTA_D,
            "max_err": PL.CALIB_MAX_ERR,
            "criterion": "Z_ok: max over Z cells of the point false-Z rate <= max_err; holm_ok: max over holm cells of "
                         "the point FWER <= max_err; one-sided 95% Wilson upper bounds reported per cell",
            "effects": {"normal": "N(-0.5 + shift, 1.5)", "twopoint": "+2 w.p. 0.25 else -2, + shift",
                        "rare": "+6 w.p. 1/16 else -0.3, + shift", "null": "0"},
            "Z": {"kinds": list(KINDS_Z),
                  "normal": {"se": [0.0, 3.0, 5.0, 10.0, 20.0, 30.0], "su": [5.0, 10.0, 20.0]},
                  "hetero": {"sg": [5.0, 15.0], "se": 5.0, "su": 10.0},
                  "bern": {"rho": [0.0, 0.5, 0.8]}},
            "boundary": {"kinds": list(KINDS_Z), "normal": nrm, "bern": {"rho": [0.0, 0.8]}},
            # conditional null (moderator, 2026-12-05): per cell the script grid's true effects are drawn ONCE and
            # held fixed over the cell's data sets; the E0 / random shift makes the TRUE E0 − script W_4 difference 0
            # for that grid; `grids` fixed grid draws per kind (the all-zero null has one grid of zeros)
            "holm": {"kinds": ["normal", "twopoint", "rare", "null"], "grids": 3, "normal": nrm,
                     "bern": {"rho": [0.0, 0.8]}},
            "truth": {"m_normal": 10000, "m_bern": 2000, "m_holm": 4000, "chunk": 50, "steps": 22,
                      "bracket": [-10.0, 10.0]},
            "samples": {"parent": N_PARENT, "cand": N_CAND, "shared_block0": SHARED},
            "seed": 2026}


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def code_digest() -> str:
    h = hashlib.sha256()
    for p in CODE_FILES:
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- design and binding context
def design_from_candidates(score: Path) -> dict:
    """groups -> arm -> usable flags in session order (the order Pool.idx uses), from candidates.json only. usable is
    read as the analysis reads it (bool(row["usable"]): not yet guarded = not usable; analyze refuses that state)."""
    cj = json.loads((Path(score) / "candidates.json").read_text())
    des: dict = {}
    for r in sorted(cj["candidates"], key=lambda r: (int(r["group"]), r["arm"], int(r.get("order", 0)))):
        if r["arm"] in PL.ARMS:
            des.setdefault(str(int(r["group"])), {}).setdefault(r["arm"], []).append(bool(r.get("usable")))
    return {"groups": {g: des[g] for g in sorted(des, key=int)}}


def design_from_pool(pool: PL.Pool) -> dict:
    des: dict = {}
    for g in pool.groups:
        for arm in PL.ARMS:
            ks = pool.idx(g, arm)
            if ks:
                des.setdefault(str(int(g)), {})[arm] = [bool(pool.cands[k].get("usable")) for k in ks]
    return {"groups": des}


def _parent_info(score: Path | None) -> dict:
    """Digest of the parent records (the bern item probabilities), the scorer identity and the mock flag (job lock)."""
    out = {"parent_digest": None, "scorer": None, "mock": None}
    if score is None:
        return out
    pdir = Path(score) / "gen" / "parent"
    if not (pdir / "records.jsonl").exists():
        return out
    out["parent_digest"] = hashlib.sha256((pdir / "records.jsonl").read_bytes()).hexdigest()[:16]
    lk = pdir / "job_lock.json"
    if lk.exists():
        lock = json.loads(lk.read_text())
        out["scorer"], out["mock"] = lock.get("grader"), bool(lock.get("mock"))
    return out


def context(score: Path | None, pool: PL.Pool | None = None, n_sel: int | None = None,
            n_eval: int | None = None) -> dict:
    """What a calibration must match: design, block sizes, parent digest, scorer, mock flag."""
    if pool is not None:
        design, n_sel, n_eval = design_from_pool(pool), len(pool.sel_ids), len(pool.eval_ids)
    else:
        design = design_from_candidates(score)
        if n_sel is None or n_eval is None:
            from fw01 import splits as S
            n_sel, n_eval = len(S.role("P_sel")), len(S.role("P_eval"))
    return {"design": design, "n_sel": int(n_sel), "n_eval": int(n_eval), **_parent_info(score)}


# ---------------------------------------------------------------- data-generating processes
def _effects(kind: str, shift: float, z: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Session effects from common random numbers (z ~ N(0, 1), u ~ U(0, 1), same shape): only shift moves them."""
    if kind == "normal":
        return -0.5 + shift + 1.5 * z
    if kind == "twopoint":
        return np.where(u < 0.25, 2.0, -2.0) + shift
    if kind == "rare":
        return np.where(u < 1 / 16, 6.0, -0.3) + shift
    if kind == "null":
        return np.zeros_like(z)
    raise ValueError(kind)


def _cands(design: dict, arms) -> list[dict]:
    out = []
    for g, by_arm in design["groups"].items():
        for arm in PL.ARMS:
            if arm not in arms:
                continue
            for k, usable in enumerate(by_arm.get(arm, [])):
                out.append({"group": int(g), "arm": arm, "cid": f"g{g}_{arm}_{k}", "order": k, "usable": bool(usable)})
    return out


def _skeleton(cands: list, n_sel: int, n_eval: int) -> PL.Pool:
    return PL.Pool.from_matrices(cands, {}, [f"s{i}" for i in range(n_sel)], [f"e{i}" for i in range(n_eval)],
                                 n_boot=0, seed=0)


class DGP:
    """One cell's process on one design. draw(kind, shift, rng, reps, K, items) -> (S, T): per block b, S[b] = the
    observed per-item paired differences (reps, K, n_b) (items=True) or their block means (reps, K); T[b] = the true
    expected gains on block b (reps, K). Points (×100)."""

    def __init__(self, cell: dict, n_sel: int, n_eval: int, bern_p: dict | None):
        self.cell, self.noise = cell, cell["noise"]
        if self.noise == "bern":
            if bern_p is None:
                raise ValueError("bern cell without parent item probabilities")
            self.p = {b: np.clip(np.asarray(bern_p[b], dtype=float), 0.0, 1.0) for b in ("sel", "eval")}
            self.n = {b: int(self.p[b].size) for b in ("sel", "eval")}
        else:
            self.n = {"sel": int(n_sel), "eval": int(n_eval)}

    def draw(self, kind: str, shift: float, rng, reps: int, K: int, items: bool, fixed: np.ndarray | None = None):
        """fixed: length-K array, NaN = drawn from the kind with `shift`, a number = that candidate's fixed true effect
        (the conditional Holm null's script grid)."""
        z, u = rng.standard_normal((reps, K)), rng.random((reps, K))
        mu = _effects(kind, shift, z, u)
        if fixed is not None:
            fx = np.asarray(fixed, dtype=float)
            mu = np.where(np.isnan(fx)[None, :], mu, fx[None, :])
        S, T = {}, {}
        c = self.cell
        if self.noise in ("normal", "hetero"):
            se, su, sg = float(c.get("se", 0.0)), float(c.get("su", 0.0)), float(c.get("sg", 0.0))
            for b in ("sel", "eval"):
                n = self.n[b]
                if items:
                    g = sg * rng.standard_normal((reps, K, n))
                    S[b] = (mu[:, :, None] + g + su * rng.standard_normal((reps, 1, n))
                            + se * rng.standard_normal((reps, K, n)))
                    T[b] = mu + g.mean(axis=2)
                else:          # block means: the same distribution without the item axis
                    gb = sg / math.sqrt(n) * rng.standard_normal((reps, K))
                    S[b] = (mu + gb + su / math.sqrt(n) * rng.standard_normal((reps, 1))
                            + se / math.sqrt(n) * rng.standard_normal((reps, K)))
                    T[b] = mu + gb
            return S, T
        rho = float(c.get("rho", 0.0))
        for b in ("sel", "eval"):
            p, n = self.p[b], self.n[b]
            V = rng.random((reps, n, N_PARENT))
            par = (V < p[None, :, None]).mean(axis=2)                                        # (reps, n)
            q = np.clip(p[None, None, :] + mu[:, :, None] / 100.0, 0.0, 1.0)                 # (reps, K, n)
            L = rng.random((reps, K, n, N_CAND))
            if rho > 0:                                   # block-0 seed coupling with the parent's samples j 0..3
                share = rng.random((reps, K, n, N_CAND)) < rho
                L = np.where(share, V[:, None, :, :SHARED], L)
            X = ((L < q[..., None]).mean(axis=3) - par[:, None, :]) * 100.0
            S[b] = X if items else X.mean(axis=2)
            T[b] = (q - p[None, None, :]).mean(axis=2) * 100.0
        return S, T


def truth_w8(sk: PL.Pool, Ssel: np.ndarray, Seval: np.ndarray, Tsel: np.ndarray, Teval: np.ndarray,
             unusable: np.ndarray) -> np.ndarray:
    """Per replicate r: the real Pool selection (Pool._stat_W8) on the observed block means S, read on the TRUE gains
    T of the other block (readout "truth"); unusable rows are NaN (never selected)."""
    out = np.empty(Ssel.shape[0])
    for r in range(Ssel.shape[0]):
        s, e = np.array(Ssel[r], dtype=float), np.array(Seval[r], dtype=float)
        s[unusable], e[unusable] = np.nan, np.nan
        means = {(SEL_KEY, "sel"): s, (SEL_KEY, "eval"): e, ("truth", "sel"): Tsel[r], ("truth", "eval"): Teval[r]}
        out[r] = sk._stat_W8(means, SEL_KEY, None, readout="truth")
    return out


class Unreachable(Exception):
    pass


def theta_mc(cell: dict, shift: float, design: dict, n_sel: int, n_eval: int, bern_p: dict | None, m: int,
             seed: tuple, chunk: int | None = None) -> np.ndarray:
    """θ_r for m replicates (E0 sessions only: W_8 reads E0), common random numbers given `seed`."""
    cands = _cands(design, ("E0",))
    dgp = DGP(cell, n_sel, n_eval, bern_p)
    sk = _skeleton(cands, dgp.n["sel"], dgp.n["eval"])
    unusable = np.array([not c["usable"] for c in cands], dtype=bool)
    chunk = chunk or m
    out = []
    for i, start in enumerate(range(0, m, chunk)):
        rng = np.random.default_rng(list(seed) + [i])
        S, T = dgp.draw(cell["kind"], shift, rng, min(chunk, m - start), len(cands), items=False)
        out.append(truth_w8(sk, S["sel"], S["eval"], T["sel"], T["eval"], unusable))
    return np.concatenate(out)


def grid_effects(design: dict, kind: str, grid: int | None, seed: int) -> list[float]:
    """The fixed true effects of the script points (design order, all groups) for one grid draw of a kind: drawn
    once from the kind's distribution at shift 0 (the all-zero null: zeros)."""
    n = len(_cands(design, ("script",)))
    if kind == "null" or grid is None:
        return [0.0] * n
    rng = np.random.default_rng([seed, 7, KINDS_Z.index(kind) if kind in KINDS_Z else 9, int(grid)])
    return [float(x) for x in _effects(kind, 0.0, rng.standard_normal(n), rng.random(n))]


def _fixed_vector(cands: list, grid: list | None) -> np.ndarray | None:
    """Length-K vector for DGP.draw: the script rows take the grid's effects in order, the other rows NaN."""
    if grid is None:
        return None
    fx = np.full(len(cands), np.nan)
    ks = [k for k, c in enumerate(cands) if c["arm"] == "script"]
    if len(ks) != len(grid):
        raise ValueError(f"grid has {len(grid)} script effects, design {len(ks)}")
    fx[ks] = grid
    return fx


def truth_diff_w4(sk: PL.Pool, Ssel: np.ndarray, Seval: np.ndarray, Tsel: np.ndarray, Teval: np.ndarray,
                  unusable: np.ndarray) -> np.ndarray:
    """Per replicate: the TRUE E0 − script W_4 difference with the analysis' own readout (Pool.stats(only=
    E0_minus_script_W4): the real selection on the observed block means, read on the true gains of the other
    block), over the groups where both arms ran."""
    out = np.empty(Ssel.shape[0])
    for r in range(Ssel.shape[0]):
        s, e = np.array(Ssel[r], dtype=float), np.array(Seval[r], dtype=float)
        s[unusable], e[unusable] = np.nan, np.nan
        means = {(SEL_KEY, "sel"): s, (SEL_KEY, "eval"): e, ("readout", "sel"): Tsel[r], ("readout", "eval"): Teval[r]}
        out[r] = sk.stats(means, only=("E0_minus_script_W4",))["E0_minus_script_W4"]
    return out


def theta_holm_mc(cell: dict, shift: float, design: dict, n_sel: int, n_eval: int, bern_p: dict | None, m: int,
                  seed: tuple, chunk: int | None = None) -> np.ndarray:
    """True E0 − script difference per replicate (E0 drawn with `shift`, script = the cell's fixed grid), common
    random numbers given `seed`."""
    cands = _cands(design, ("E0", "script"))
    dgp = DGP(cell, n_sel, n_eval, bern_p)
    sk = _skeleton(cands, dgp.n["sel"], dgp.n["eval"])
    unusable = np.array([not c["usable"] for c in cands], dtype=bool)
    fx = _fixed_vector(cands, cell["grid_effects"])
    chunk = chunk or m
    out = []
    for i, start in enumerate(range(0, m, chunk)):
        rng = np.random.default_rng(list(seed) + [i])
        S, T = dgp.draw(cell["kind"], shift, rng, min(chunk, m - start), len(cands), items=False, fixed=fx)
        out.append(truth_diff_w4(sk, S["sel"], S["eval"], T["sel"], T["eval"], unusable))
    return np.concatenate(out)


def _m_chunk(cell: dict, spec: dict) -> tuple[int, int]:
    tr = spec["truth"]
    if cell["noise"] == "bern":
        return tr["m_bern"], tr["chunk"]
    m = tr["m_holm"] if cell["check"] == "holm" else tr["m_normal"]
    return m, m


def _truth_fn(cell: dict):
    return theta_holm_mc if cell["check"] == "holm" else theta_mc


def solve_shift(cell: dict, target: float, design: dict, n_sel: int, n_eval: int, bern_p: dict | None,
                spec: dict, seed: tuple) -> float:
    """shift with E[truth](shift) = target (θ = W_8 truth; holm cells: the true E0 − script difference = 0):
    bisection on the common-random-number Monte Carlo mean."""
    tr = spec["truth"]
    m, chunk = _m_chunk(cell, spec)
    fn = _truth_fn(cell)

    def f(s):
        return float(fn(cell, s, design, n_sel, n_eval, bern_p, m, seed, chunk).mean())
    lo, hi = tr["bracket"]
    flo, fhi = f(lo), f(hi)
    if not flo < target < fhi:
        raise Unreachable(f"θ = {target} not bracketed: θ({lo}) = {flo:.3f}, θ({hi}) = {fhi:.3f}")
    for _ in range(int(tr["steps"])):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- cells
def make_cells(spec: dict, have_bern: bool) -> list[dict]:
    cells = []
    z = spec["Z"]
    for kind in z["kinds"]:
        for se in z["normal"]["se"]:
            for su in z["normal"]["su"]:
                cells.append({"check": "Z", "kind": kind, "noise": "normal", "se": se, "su": su})
        h = z["hetero"]
        for sg in h["sg"]:
            cells.append({"check": "Z", "kind": kind, "noise": "hetero", "se": h["se"], "su": h["su"], "sg": sg})
        if have_bern:
            for rho in z["bern"]["rho"]:
                cells.append({"check": "Z", "kind": kind, "noise": "bern", "rho": rho})
    for check in ("boundary", "holm"):
        part = spec[check]
        for kind in part["kinds"]:
            grids = [None] if check == "boundary" or kind == "null" else list(range(int(part["grids"])))
            for grid in grids:
                extra = {} if check == "boundary" else {"grid": grid}
                for se, su in part["normal"]:
                    cells.append({"check": check, "kind": kind, "noise": "normal", "se": se, "su": su, **extra})
                if have_bern:
                    for rho in part["bern"]["rho"]:
                        cells.append({"check": check, "kind": kind, "noise": "bern", "rho": rho, **extra})
    for c in cells:
        c["theta"] = {"Z": spec["theta"], "boundary": spec["theta_boundary"], "holm": 0.0}[c["check"]]
    return cells


def _needs_solve(c: dict) -> bool:
    return c["check"] != "holm" or c["kind"] != "null"


def _solve_job(args: tuple) -> dict:
    ci, cell, design, n_sel, n_eval, bern_p, spec = args
    t0 = time.time()
    try:
        sh = solve_shift(cell, cell["theta"], design, n_sel, n_eval, bern_p, spec, (spec["seed"], ci, 1))
    except Unreachable as e:
        return {"ci": ci, "unreachable": str(e), "solve_s": round(time.time() - t0, 1)}
    m, chunk = _m_chunk(cell, spec)
    chk = _truth_fn(cell)(cell, sh, design, n_sel, n_eval, bern_p, m, (spec["seed"], ci, 2), chunk)   # other seeds
    return {"ci": ci, "shift": sh, "theta_check": float(chk.mean()),
            "theta_check_se": float(chk.std(ddof=1) / math.sqrt(chk.size)), "solve_s": round(time.time() - t0, 1)}


def one_rep(args: tuple) -> dict:
    """One simulated data set through the real analysis code: Pool.from_matrices -> bootstrap(only) -> group_W8 ->
    conservative_upper -> decide_branch (Z / boundary), or -> three_arm_family (holm)."""
    ci, r, cell, shift, design, n_sel, n_eval, bern_p, n_boot, seed = args
    rng = np.random.default_rng([seed, ci, 3, r])
    holm_check = cell["check"] == "holm"
    cands = _cands(design, PL.ARMS if holm_check else ("E0",))
    dgp = DGP(cell, n_sel, n_eval, bern_p)
    fx = _fixed_vector(cands, cell["grid_effects"]) if holm_check else None
    S, T = dgp.draw(cell["kind"], shift, rng, 1, len(cands), items=True, fixed=fx)
    unusable = np.array([not c["usable"] for c in cands], dtype=bool)
    D = {}
    for b in ("sel", "eval"):
        M = S[b][0]
        M[unusable] = np.nan
        D[(SEL_KEY, b)] = D[("readout", b)] = M      # rule and readout: one matrix (V2-m2)
    pool = PL.Pool.from_matrices(cands, D, [f"s{i}" for i in range(dgp.n["sel"])],
                                 [f"e{i}" for i in range(dgp.n["eval"])], n_boot=n_boot,
                                 seed=int(rng.integers(1 << 31)))
    if holm_check:
        boot = pool.bootstrap(only=("E0_minus_script_W4", "E0_minus_random_W4"))
        fam = PL.three_arm_family(boot, calib={"holm_ok": True})["family"]
        means = pool._means()
        truth = {(SEL_KEY, b): means[(SEL_KEY, b)] for b in ("sel", "eval")}
        truth.update({("readout", b): T[b][0] for b in ("sel", "eval")})
        return {"event": any(v["raw_reject"] for v in fam.values()),
                "raw": {k: bool(v["raw_reject"]) for k, v in fam.items()},
                "p05": {k: bool(boot[k]["p_two"] <= 0.05) for k in fam},
                "truth_diff": float(pool.stats(truth, only=("E0_minus_script_W4",))["E0_minus_script_W4"])}
    boot = pool.bootstrap(only=("W8_E0_strict64",))
    W64 = boot["W8_E0_strict64"]
    up = PL.conservative_upper(W64, pool.group_W8(SEL_KEY), n_boot)
    # no truncation in the simulation: the winners' BF-64k lower bound is the strict one
    d = PL.decide_branch(W64, DELTA_D, W64["lo1"], [], upper=up, calib={"Z_ok": True})
    means = pool._means()
    theta_r = float(truth_w8(pool, means[(SEL_KEY, "sel")][None], means[(SEL_KEY, "eval")][None], T["sel"],
                             T["eval"], unusable)[0])
    return {"event": d["branch"] == "Z", "event_nested_only": bool(W64["lo1"] <= 0 and up["nested_hi1"] < DELTA_D),
            "theta_r": theta_r}


def _wilson_ub(x: int, n: int, z: float = 1.645) -> float:
    if n == 0:
        return 1.0
    p = x / n
    return float(min(1.0, (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)))


def summarize(cells: list, max_err: float) -> dict:
    """Z_ok / holm_ok from the cells (check_calibration recomputes them the same way). A cell that is unreachable or
    has no rate fails its check."""
    out = {}
    for check, ok_key, max_key, rate in (("Z", "Z_ok", "Z_max_rate", "false_Z"),
                                         ("holm", "holm_ok", "holm_max_fwer", "fwer")):
        cs = [c for c in cells if c["check"] == check]
        bad = [c for c in cs if c.get("unreachable") or c.get(rate) is None]
        rates = [c[rate] for c in cs if c.get(rate) is not None]
        mx = max(rates) if rates else None
        out[ok_key] = bool(cs) and not bad and mx is not None and mx <= max_err
        out[max_key] = mx
        out[f"{check}_failed_cells"] = len(bad)
    return out


def _run_map(fn, jobs: list, workers: int, chunksize: int = 1):
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, jobs, chunksize=chunksize))
    return [fn(j) for j in jobs]


def calibrate(score: Path, out: Path, reps: int, n_boot: int, workers: int, spec: dict | None = None,
              n_sel: int | None = None, n_eval: int | None = None) -> dict:
    spec = copy.deepcopy(spec or default_spec())
    t0 = time.time()
    ctx = context(score, None, n_sel, n_eval)
    design = ctx["design"]
    bern_p = None
    pdir = Path(score) / "gen" / "parent"
    if (pdir / "records.jsonl").exists():
        from fw01 import analyze as AN
        from fw01 import ladder as LD
        from fw01 import splits as S
        par = AN.load(pdir)
        bern_p = {b: LD.matrix(par, S.role(r), LD.K64, "strict") for b, r in (("sel", "P_sel"), ("eval", "P_eval"))}
        if (len(bern_p["sel"]), len(bern_p["eval"])) != (ctx["n_sel"], ctx["n_eval"]):
            raise SystemExit("parent records do not match P_sel / P_eval")
    rep = {"rule_version": PL.RULE_VERSION, "n_boot": int(n_boot), "reps": int(reps), "theta": spec["theta"],
           "delta_D": spec["delta_D"], **ctx, "spec": spec, "spec_digest": _digest(spec), "code": code_digest(),
           "min_reps_non_mock": MIN_REPS, "max_err": spec["max_err"], "n_groups": len(design["groups"]),
           "random_groups": sorted(int(g) for g, a in design["groups"].items() if a.get("random")),
           "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "workers": workers,
           "bern_parent_accuracy": ({b: float(np.mean(v)) for b, v in bern_p.items()} if bern_p else None),
           "limitations": [
               "no screen-level effect shared by the candidates of one group (between-screen variation enters only "
               "through the rule's group bounds, not through the DGP)",
               "random arm not paired to E0 modules / norms (drawn from the same effect distribution)",
               "holm: conditional null on a fixed script grid (moderator 2026-12-05): each cell's script effects are "
               "drawn once (3 grid draws per kind, per group, not shared across groups as in the real rotation) and "
               "held fixed over the cell's data sets; E0 and random share the shift that makes the true E0 − script "
               "W_4 difference 0; E0 − random is null by construction (same distribution)",
               "no confirmation step (ignoring it can only raise the false-Z rate)",
               "bern: the parent's observed 16-sample proportions are the true item probabilities (0 / 1 endpoints "
               "compress variance); no candidate×item interaction in bern cells (only in the hetero cells)",
               "no truncation: the BF-64k readout equals the strict one, so Z_bf_fail never occurs here"]}
    if bern_p is None:
        rep["limitations"].append("no parent records: normal / hetero noise only (the realistic noise scale and the "
                                  "block-0 seed coupling are not checked)")
    cells = make_cells(spec, bern_p is not None)
    for c in cells:
        if c["check"] == "holm":
            c["grid_effects"] = grid_effects(design, c["kind"], c.get("grid"), spec["seed"])
    # 1) θ(shift) for the Z and boundary cells, and the E0 / random shift that makes the true E0 − script difference
    #    0 for each holm cell's fixed grid (common random numbers + bisection), in parallel over cells
    solve = [(ci, c, design, ctx["n_sel"], ctx["n_eval"], bern_p if c["noise"] == "bern" else None, spec)
             for ci, c in enumerate(cells) if _needs_solve(c)]
    t1 = time.time()
    for res in _run_map(_solve_job, solve, workers):
        cells[res.pop("ci")].update(res)
    t_solve = time.time() - t1
    # 2) the simulated data sets
    jobs = [(ci, r, c, c.get("shift", 0.0), design, ctx["n_sel"], ctx["n_eval"],
             bern_p if c["noise"] == "bern" else None, n_boot, spec["seed"])
            for ci, c in enumerate(cells) if not c.get("unreachable") for r in range(reps)]
    t2 = time.time()
    res = _run_map(one_rep, jobs, workers, chunksize=4)
    t_sim = time.time() - t2
    per = [[] for _ in cells]
    for job, r in zip(jobs, res):
        per[job[0]].append(r)
    for c, rs in zip(cells, per):
        n = len(rs)
        x = sum(int(r["event"]) for r in rs)
        c["n"] = n
        if c["check"] == "holm":
            c.update(fwer=x / n if n else None, fwer_wilson_ub95=_wilson_ub(x, n))
            if n:
                td = np.array([r["truth_diff"] for r in rs], dtype=float)
                c.update(raw_reject_rate={k: sum(int(r["raw"][k]) for r in rs) / n for k in rs[0]["raw"]},
                         p_le_05_rate={k: sum(int(r["p05"][k]) for r in rs) / n for k in rs[0]["p05"]},
                         truth_diff_realized=float(td.mean()),
                         truth_diff_realized_se=float(td.std(ddof=1) / math.sqrt(n)) if n > 1 else None)
            continue
        th = np.array([r["theta_r"] for r in rs], dtype=float)
        c.update(false_Z=x / n if n else None, false_Z_wilson_ub95=_wilson_ub(x, n),
                 false_Z_nested_only=(sum(int(r["event_nested_only"]) for r in rs) / n) if n else None,
                 theta_realized=float(th.mean()) if th.size else None,
                 theta_realized_se=float(th.std(ddof=1) / math.sqrt(th.size)) if th.size > 1 else None,
                 frac_theta_r_ge_delta=float((th >= DELTA_D).mean()) if th.size else None)
        if c["check"] == "boundary":
            c["role"] = "reported only (θ = δ_D); false_Z here = the rate of Z at the boundary"
    summ = summarize(cells, spec["max_err"])
    bd = [c["false_Z"] for c in cells if c["check"] == "boundary" and c.get("false_Z") is not None]
    rep.update(cells=cells, **summ, boundary_max_rate=max(bd) if bd else None,
               timing={"solve_s": round(t_solve, 1), "simulate_s": round(t_sim, 1),
                       "total_s": round(time.time() - t0, 1), "data_sets": len(jobs)},
               finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=float))
    return rep


# ---------------------------------------------------------------- binding check
def expected_binding(ctx: dict, n_boot: int, spec: dict | None = None) -> dict:
    spec = spec or default_spec()
    return {"rule_version": PL.RULE_VERSION, "n_boot": int(n_boot), "theta": spec["theta"], "delta_D": spec["delta_D"],
            "n_sel": ctx["n_sel"], "n_eval": ctx["n_eval"], "design": ctx["design"],
            "parent_digest": ctx.get("parent_digest"), "scorer": ctx.get("scorer"), "mock": ctx.get("mock"),
            "spec": spec, "spec_digest": _digest(spec), "code": code_digest()}


def file_digest(path: Path) -> str | None:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


def _norm(v):
    return json.loads(json.dumps(v, default=float, sort_keys=True))


def check_calibration(cal: dict | None, ctx, n_boot: int, spec: dict | None = None,
                      min_reps: int = MIN_REPS) -> tuple[dict | None, str | None]:
    """(cal, None) when the calibration file was made for exactly this analysis: every binding key equal (rule
    version, n_boot, θ, δ_D, n_sel, n_eval, design with usable masks, parent digest, scorer, mock flag, spec, code),
    reps >= min_reps unless mock, every cell complete, and Z_ok / holm_ok as recomputed from the cells. Otherwise
    (None, reasons): Z is then not allowed and the three-arm family is exploratory. ctx = context(score, pool); a Pool
    alone is accepted (parent digest, scorer and mock are then taken as absent)."""
    if not cal:
        return None, "no calibration file (run fw01/calibrate.py run before the first analyze e2)"
    if isinstance(ctx, PL.Pool):
        ctx = {"design": design_from_pool(ctx), "n_sel": len(ctx.sel_ids), "n_eval": len(ctx.eval_ids),
               "parent_digest": None, "scorer": None, "mock": None}
    want = expected_binding(ctx, n_boot, spec)
    bad = [f"{k}: calibration {_short(cal.get(k))} != analysis {_short(v)}" for k, v in want.items()
           if _norm(cal.get(k)) != _norm(v)]
    reps = int(cal.get("reps") or 0)
    if not want["mock"] and reps < min_reps:
        bad.append(f"reps {reps} < {min_reps} (non-mock)")
    cells = cal.get("cells") or []
    if not cells or [c for c in cells if c.get("n") != reps and not c.get("unreachable")]:
        bad.append("missing or incomplete cells")
    summ = summarize(cells, (spec or default_spec())["max_err"])
    for k in ("Z_ok", "holm_ok"):
        if bool(cal.get(k)) != summ[k]:
            bad.append(f"{k} in the file ({cal.get(k)}) != recomputed from the cells ({summ[k]})")
    if bad:
        return None, "; ".join(bad)
    return dict(cal, **summ), None


def _short(v) -> str:
    s = json.dumps(v, default=str, sort_keys=True)
    return s if len(s) <= 120 else s[:60] + "… sha " + _digest(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--score", required=True, help="the E2 score dir (reads candidates.json and the parent's records)")
    r.add_argument("--out", required=True)
    r.add_argument("--reps", type=int, default=MIN_REPS, help="data sets per cell (non-mock: >= 1000)")
    r.add_argument("--n-boot", type=int, default=2000, help="must equal analyze e2 --n-boot")
    r.add_argument("--workers", type=int, default=32)
    c = sub.add_parser("check", help="exit 0 if the calibration file is usable for this score dir, 1 otherwise")
    c.add_argument("--score", required=True)
    c.add_argument("--cal", required=True)
    c.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        p = Path(a.cal)
        cal = json.loads(p.read_text()) if p.exists() else None
        ok, why = check_calibration(cal, context(Path(a.score)), a.n_boot)
        print(json.dumps({"usable": ok is not None, "why_not": why,
                          **({k: ok[k] for k in ("Z_ok", "holm_ok")} if ok else {})}, indent=1))
        return 0 if ok is not None else 1
    rep = calibrate(Path(a.score), Path(a.out), a.reps, a.n_boot, a.workers)
    print(json.dumps({k: rep[k] for k in ("Z_ok", "Z_max_rate", "holm_ok", "holm_max_fwer", "boundary_max_rate",
                                          "n_groups", "random_groups", "timing")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
