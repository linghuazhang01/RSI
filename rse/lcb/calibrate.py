"""Offline calibration of gate G1 for the LiveCodeBench design (research-plan/iter-2/plan-v3-livecodebench.md,
revision v3.1, single 80k cap). 0 GPU-hours.

    python3 -I -m rse.lcb.calibrate --health <health stage dir | json> --out DIR
    python3 -I -m rse.lcb.calibrate --params pW=0.25,pT=0.03,n_items=282 --out DIR
    python3 -I -m rse.lcb.calibrate --params "pW=0.15|0.25|0.35,pT=0.01|0.03|0.05|0.08" --couplings 0,1 --out DIR

Design simulated (v3.1 with the single cap CAP_80K = 81,920 tokens): two candidates (T1, C1), no screening. The hard
set = the L_E items with >= 1 W among their 4 selection samples (health stage: zero adapter, seed blocks 0-1, 80k).
Every comparison sample is drawn at the same 80k cap; T_ref in L = dC - T_ref is the reference's truncation rate at
80k; the 16k / 32k / 64k prefix readouts are descriptive only (reported for --health, never used by the gate).

Sample layout = rse.lcb.stage.eval_layout (layout 'n_c/n_r/n_z', default 8/8/16 = stage.DEFAULT_COUNTS):
  * two zero adapters on disjoint seed blocks: zT on the first n_z/2 samples (blocks 2-5 at 16), zC on the next n_z/2
    (blocks 6-9 at 16);
  * T1 and its matched random R-T1 on the first n_c samples of zT's blocks; C1 and R-C1 on the first n_c of zC's;
  * the reference of EACH candidate is the pooled zT + zC (stage.gate: recs['zT'].merged(recs['zC'])), i.e. every
    candidate is compared with all n_z zero samples, n_c of which share (item, sample seed) with the candidate (and
    with its matched random); the other n_z/2 do not. Both candidates are compared with the same pooled reference.
  Shared seeds are modelled by a coupling: each (item, seed) carries one uniform U; a zero sample's outcome is the
  inverse CDF of the base probabilities (order C, W, T) at U; a candidate or random sample on the same seed reuses U
  with probability rho (the 'coupling'), else draws a fresh uniform. rho = 0: independent samples (the conservative
  power figure; long 80k trajectories of an edited model diverge from the base's after a few tokens); rho = 1: the
  common-random-number extreme (an edit that changes no sampled token). The by-item statistics stay valid under
  either: the bootstrap resamples items, the within-item correlation is inside each item's difference.
G1 per candidate, one-sided bounds at level 97.5% (Bonferroni over the two candidates):
    pass        lower(L) > 0 AND lower(C_cand - C_rand) > 0 AND upper(dT) <= margin (default 3 points)
    reject      upper(dC) < 5 points
    unresolved  otherwise; pass is checked first. The run passes if any candidate passes; it rejects if both reject.
with L = dC - T_ref (points; rse.i2.outcomes.compare). Bounds use the normal approximation of the by-item bootstrap
(mean -/+ z * sd / sqrt(n), sd with ddof 0); bootstrap_check() compares it with the real percentile bootstrap of
rse.i2.outcomes.compare (level 0.975) on simulated Records with the same layout and coupling.

Model (also written into the JSON 'assumptions' list and the markdown):
 1. Item outcome probabilities at 80k, theta_i = (pC, pW, pT).
    --health: empirical-Bayes Dirichlet. Prior mean = pooled C / W / T rates of the L_E health samples at 80k,
      precision by maximum Dirichlet-multinomial likelihood (rse.i2.step0.fit_dirichlet); in every replicate theta_i is
      a fresh draw from the item's posterior Dirichlet(alpha + n_i). The hard set is fixed (the observed items with
      >= 1 W); conditioning the posterior on the same 4 samples is the exact Bayesian conditional given the
      selection data. Item counts other than the observed hard count resample hard items with replacement.
    --params: pW, pT = the base's W and T shares at 80k over ALL L_E items (the health-gate quantities). Per item and
      replicate pT_i ~ Beta(mean pT, precision s) and the finished share q_i = pC / (pC + pW) ~ Beta(mean, precision s)
      independently (default 'nested'; s = 'precision', default 1.0: U-shaped per-problem pass rates); nested=0 uses
      one Dirichlet(s * (pC, pW, pT)). The 4 selection samples are drawn from theta_i and the hard set is the items
      with >= 1 W (hard items carry the selection-conditioned theta, so the hard set's T_ref differs from pT: every row
      records it). The hard-set size is fixed at each item count of the grid; 'natural' = the mean hard count among
      n_items (default 282 = |L_E|) items.
 2. Scenarios (effects act on the 80k probabilities of the hard items; the other candidate is null unless stated):
    both_null; gain+g = a uniform fraction of every hard item's W mass moves to C so that the mean dC on the hard set
    is g points (fraction capped at 1: 'realised' records the reachable gain); shorter_all / shorter_half = T -> C of
    all / half the eventually-correct truncated mass (q_i * pT_i; no W change); mix = shorter 0.6 plus as much
    finished-wrong mass made truncated; harmful = 5 points of C mass moved to W; boundary_both = BOTH candidates carry
    a W -> C gain exactly equal to the reference's 80k truncation (true L = 0, the null boundary, better than random):
    the size check of the Bonferroni level (expected family-wise pass ~ 2 x 2.5%). Matched randoms are null edits.
 3. Family-wise false pass = max over the non-gain scenarios (both_null, shorter_all, shorter_half, mix, harmful) of
    P(run passes); the boundary size is reported separately. Power = P(the effect candidate passes) with the other
    null; min_gain = smallest gain-grid value with power >= 0.80 (and the linear interpolation).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

if __name__ == "__main__":       # python3 -I rse/lcb/calibrate.py (or -m from a cwd that puts the repo on sys.path)
    _here = str(Path(__file__).resolve().parent)
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:] = [p for p in sys.path if p not in (_here, "")]
    sys.path[:0] = [str(_repo), str(_repo / "eval")]

import numpy as np  # noqa: E402

from rse.i2 import outcomes as O  # noqa: E402

CAP_80K = 81920
PREFIX_CAPS = (16384, 32768, 65536)          # descriptive prefixes of the 80k trajectories (never used by G1)
SEL_SAMPLES = 4                              # selection samples per item (health stage, blocks 0-1)
N_LE = 282                                   # |L_E| (ERRATA problems excluded)
N_ZEROS = 2                                  # zT, zC (rse.lcb.stage.ZEROS)
Z = {"97.5": 1.959963984540054, "95": 1.6448536269514722}
PRIMARY = "97.5"
DEFAULT_LAYOUT = (8, 8, 16)                  # = rse.lcb.stage.DEFAULT_COUNTS cand / random / ref samples
LAYOUTS = ((8, 8, 16), (12, 12, 24), (16, 16, 32))
ITEM_COUNTS = (60, 90, 120, 150)
COUPLINGS = (0.0,)                           # rho; the prior grid adds 1.0 (common-random-number extreme)
GAIN_GRID = (2.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 24.0, 28.0, 32.0)
SCENARIO_GAINS = (5.0, 8.0, 12.0, 16.0)
MARGIN = 3.0
REJECT_UPPER = 5.0
POWER = 0.80
DEFAULT_PRECISION = 1.0
FALSE_PASS = ("both_null", "shorter_all", "shorter_half", "mix", "harmful")
OTHER_SCEN = {"shorter_all": ("shorter", 1.0), "shorter_half": ("shorter", 0.5), "mix": ("mix", 0.6),
              "harmful": ("harmful", 5.0)}
VERDICTS = ("pass", "reject", "unresolved")

try:                                     # the contract constants when the data layer is present
    from rse.lcb import config as LC     # noqa: E402
except ImportError:                      # pragma: no cover - the data layer may be absent
    LC = None
if LC is not None:                       # present: its constants or a loud failure (no silent fallback, audit B2)
    CAP_80K = int(LC.CAP_80K)
    PREFIX_CAPS = tuple(int(c) for c in LC.PREFIX_CAPS)


def check_layout(layout) -> tuple:
    """The stage's sample-count rules (rse.lcb.stage.counts): even counts, random = candidate, the reference splits
    evenly over the two zero adapters in blocks of 2, and a candidate fits inside its zero adapter's blocks."""
    nc, nr, nz = (int(x) for x in layout)
    bad = []
    if min(nc, nr, nz) <= 0 or nc % 2 or nr % 2 or nz % 2:
        bad.append("counts must be positive even numbers")
    if nr != nc:
        bad.append("the matched random must have the candidate's sample count")
    if nz % (2 * N_ZEROS):
        bad.append("n_zero must split evenly over the two zero adapters in blocks of 2")
    if nc > nz // N_ZEROS:
        bad.append("n_cand must be <= n_zero / 2 (a candidate shares its zero adapter's blocks)")
    if bad:
        raise SystemExit(f"rse.lcb.calibrate: layout {nc}/{nr}/{nz} refused: " + "; ".join(bad))
    return nc, nr, nz


# ---------------------------------------------------------------- fitting
def fit_dirichlet(counts: np.ndarray) -> dict:
    """Empirical-Bayes Dirichlet prior (rse.i2.step0.fit_dirichlet: mean = pooled rates, precision by maximum
    Dirichlet-multinomial likelihood)."""
    from rse.i2.step0 import fit_dirichlet as fd
    c = np.asarray(counts, dtype=float)
    nz = c.sum(0) > 0
    if nz.all():
        return fd(c)
    # an outcome never observed (e.g. no truncation at all): fit on the observed outcomes, alpha 0 for the others
    # (lgamma(0) would raise; the posterior Dirichlet then never draws that outcome)
    f = fd(c[:, nz])
    mean, alpha = [0.0] * len(nz), [0.0] * len(nz)
    for k, (mk, ak) in zip(np.flatnonzero(nz), zip(f["mean"], f["alpha"])):
        mean[k], alpha[k] = float(mk), float(ak)
    return dict(f, mean=mean, alpha=alpha, unobserved=[int(k) for k in np.flatnonzero(~nz)])


def _trunc(s: dict, cap: int) -> bool:
    return not (s.get("finish") == "stop" and int(s.get("n_tok") or 0) <= int(cap))


def _score_records(stage_dir: Path, adapter: str):
    try:
        from rse.lcb import score as LS
        return LS.records(stage_dir, adapter)
    except (ImportError, AttributeError):
        from rse.i2 import score as SC2
        return SC2.records(stage_dir, adapter)


def _role_ids(role: str):
    try:
        from rse.lcb import sets as LSets
        return list(LSets.load(role)["ids"])
    except (Exception, SystemExit):
        return None


def load_health(src, ids=None, role: str = "L_E") -> dict:
    """Health samples -> fit input. src: a completed health stage dir (stage.json, one zero adapter), a JSON file
    ({id: [sample]} or {"items": {id: [sample]}}; sample = {finish, n_tok, correct}), an O.Records, or such a dict.
    ids: the L_E items (default rse.lcb.sets.load(role) when available, else every item, noted)."""
    note = []
    if isinstance(src, O.Records):
        samples = {i: [s for _, s in lst] for i, lst in src.samples.items()}
    elif isinstance(src, dict):
        samples = src.get("items", src)
    else:
        p = Path(src)
        if p.is_dir():
            spec = json.loads((p / "stage.json").read_text())["spec"]
            zs = [a["name"] for a in spec["adapters"] if a.get("kind") == "zero"]
            if len(zs) != 1:
                raise SystemExit(f"rse.lcb.calibrate: {p} is not a one-zero-adapter health stage ({zs})")
            rec = _score_records(p, zs[0])
            samples = {i: [s for _, s in lst] for i, lst in rec.samples.items()}
            if int(spec.get("cap", CAP_80K)) != CAP_80K:
                note.append(f"stage cap {spec.get('cap')} != {CAP_80K}")
        else:
            d = json.loads(p.read_text())
            samples = d.get("items", d)
    if ids is None:
        rids = _role_ids(role)
        if rids is not None:
            ids = [i for i in rids if i in samples]
            if not ids:
                note.append(f"no {role} id of rse.lcb.sets has health samples (mock ids?): every item is used")
                ids = None
        else:
            note.append(f"rse.lcb.sets unavailable: every item of the health input is treated as {role}")
    ids = sorted(samples) if ids is None else list(ids)
    miss = [i for i in ids if i not in samples]
    if miss:
        raise SystemExit(f"rse.lcb.calibrate: {len(miss)} item(s) without health samples (e.g. {miss[0]})")
    counts = np.zeros((len(ids), 3))
    for n, i in enumerate(ids):
        for s in samples[i]:
            counts[n, O.OUTCOMES.index(O.outcome(s, CAP_80K))] += 1
    spi = counts.sum(1)
    if not np.all(spi == SEL_SAMPLES):
        note.append(f"samples per item {sorted(set(spi.astype(int).tolist()))} (design: {SEL_SAMPLES})")
    hard = counts[:, 1] >= 1

    def prefix(mask):
        ss = [s for n, i in enumerate(ids) if mask[n] for s in samples[i]]
        return {f"T{c // 1024}k": (sum(_trunc(s, c) for s in ss) / len(ss) if ss else None)
                for c in PREFIX_CAPS + (CAP_80K,)}
    pre_all, pre_hard = prefix(np.ones(len(ids), bool)), prefix(hard)
    return {"kind": "health", "ids": ids, "counts": counts, "hard": hard, "prefix_all": pre_all,
            "prefix_hard": pre_hard, "notes": note}


KNOWN_PARAMS = {"pW", "pT", "n_items", "precision", "nested"}


def parse_params(text: str) -> dict:
    """'pW=0.25,pT=0.03,n_items=282' (a value may list alternatives separated by '|': a grid). pW, pT = W and T shares
    at the single 80k cap over all L_E items."""
    out = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        k, _, v = part.partition("=")
        if not _:
            raise SystemExit(f"rse.lcb.calibrate: bad parameter {part!r} (want key=value)")
        out[k.strip()] = [float(x) for x in v.split("|")]
    if {"tau", "S32"} & set(out):
        raise SystemExit("rse.lcb.calibrate: tau / S32 belonged to the old 64k -> 120k design; with the single 80k cap "
                         "pT is the 80k truncation share (give pT=0.01|0.03|...)")
    bad = set(out) - KNOWN_PARAMS
    if bad:
        raise SystemExit(f"rse.lcb.calibrate: unknown parameter(s) {sorted(bad)}; known {sorted(KNOWN_PARAMS)}")
    if "pW" not in out or "pT" not in out:
        raise SystemExit("rse.lcb.calibrate: --params needs pW and pT")
    return out


def param_sets(p: dict) -> list:
    """The grid of parameter sets."""
    sets = [{}]
    for k in ("pW", "pT", "n_items", "precision", "nested"):
        if k in p:
            vals = p[k] if isinstance(p[k], list) else [p[k]]
            sets = [dict(s, **{k: v}) for s in sets for v in vals]
    for s in sets:
        s.setdefault("n_items", float(N_LE))
        s.setdefault("precision", DEFAULT_PRECISION)
        s.setdefault("nested", 1.0)
        if s["pW"] + s["pT"] >= 1 or min(s["pW"], s["pT"]) < 0:
            raise SystemExit(f"rse.lcb.calibrate: bad parameters {s}")
        s["n_items"] = int(s["n_items"])
    return sets


# ---------------------------------------------------------------- populations
def _dirichlet(rng, a: np.ndarray) -> np.ndarray:
    g = rng.gamma(np.maximum(a, 1e-12))
    g = np.maximum(g, 1e-300)
    return g / g.sum(axis=-1, keepdims=True)


def population_params(rng, ps: dict, reps: int, n_max: int) -> dict:
    """theta [reps, n_max, 3] at 80k of hard items (selection-conditioned), the natural hard count of n_items L_E
    items."""
    a = ps["precision"] * np.array([1 - ps["pW"] - ps["pT"], ps["pW"], ps["pT"]])
    nested = bool(ps.get("nested", 1.0))
    s_, q0 = ps["precision"], (1 - ps["pW"] - ps["pT"]) / max(1 - ps["pT"], 1e-12)

    def items(m):
        if not nested:
            return _dirichlet(rng, np.broadcast_to(a, (m, 3)))
        pt = rng.beta(max(s_ * ps["pT"], 1e-6), max(s_ * (1 - ps["pT"]), 1e-6), size=m)
        q = rng.beta(max(s_ * q0, 1e-6), max(s_ * (1 - q0), 1e-6), size=m)
        return np.stack([(1 - pt) * q, (1 - pt) * (1 - q), pt], axis=1)
    th = items(2000)
    p_hard = float((1 - (1 - th[:, 1]) ** SEL_SAMPLES).mean())
    n_items = int(ps.get("n_items", N_LE))
    pool = max(n_items, int(math.ceil(n_max / max(p_hard, 1e-3) * 1.3)) + 50)
    out = np.empty((reps, n_max, 3))
    nat = np.empty(reps)
    for r in range(reps):
        while True:
            t = items(pool)
            w = rng.binomial(SEL_SAMPLES, t[:, 1])
            hard = w >= 1
            if hard.sum() >= n_max and pool >= n_items:
                break
            pool *= 2
        nat[r] = hard[:n_items].sum()
        out[r] = t[hard][:n_max]
    return {"theta": out, "natural": nat, "p_hard": p_hard}


def population_health(rng, fit: dict, reps: int, n: int | None) -> np.ndarray:
    """theta [reps, n, 3] of hard items from their posteriors; n None = the observed hard items, each once; else
    n hard items resampled with replacement."""
    A = np.asarray(fit["alpha"])[None, :] + fit["counts"][fit["hard"]]
    if n is None:
        return _dirichlet(rng, np.broadcast_to(A, (reps,) + A.shape))
    idx = rng.integers(0, len(A), size=(reps, n))
    return _dirichlet(rng, A[idx])


# ---------------------------------------------------------------- effects (all at 80k)
def effect(th: np.ndarray, kind: str, size) -> tuple:
    """(candidate 80k probabilities, realised mean dC points per replicate) for base probabilities th [R, n, 3]."""
    c = th.copy()
    if kind == "null":
        return c, np.zeros(len(c))
    pC, pW, pT = th[..., 0], th[..., 1], th[..., 2]
    q = pC / np.maximum(pC + pW, 1e-12)
    if kind == "gain":                       # size: points (scalar or per replicate)
        g = np.broadcast_to(np.asarray(size, float), (len(c),)) / 100.0
        f = np.minimum(1.0, g / np.maximum(pW.mean(1), 1e-12))[:, None]
        mv = f * pW
        c[..., 0] += mv
        c[..., 1] -= mv
    elif kind == "shorter":                  # T -> C of the eventually-correct truncated mass
        mv = size * q * pT
        c[..., 0] += mv
        c[..., 2] -= mv
    elif kind == "mix":                      # shorter plus as much finished-wrong mass made truncated
        a = size * q * pT
        b = np.minimum(a, pW)
        c[..., 0] += a
        c[..., 1] -= b
        c[..., 2] += b - a
    elif kind == "harmful":
        f = np.minimum(1.0, size / 100.0 / np.maximum(pC.mean(1), 1e-12))[:, None]
        mv = f * pC
        c[..., 0] -= mv
        c[..., 1] += mv
    else:
        raise ValueError(kind)
    c = np.clip(c, 0.0, 1.0)
    return c, (c[..., 0] - th[..., 0]).mean(1) * 100


def icdf_counts(th: np.ndarray, U: np.ndarray) -> np.ndarray:
    """C / W / T counts [R, n, 3] of the samples whose uniforms are U [R, n, m] (inverse CDF, order C, W, T)."""
    c1 = th[..., 0:1]
    c2 = c1 + th[..., 1:2]
    nc = (U < c1).sum(-1)
    nw = ((U >= c1) & (U < c2)).sum(-1)
    return np.stack([nc, nw, U.shape[-1] - nc - nw], axis=-1).astype(float)


def coupled(rng, U_half: np.ndarray, m: int, rho: float) -> np.ndarray:
    """Uniforms of m samples on the first m seeds of a zero adapter: each reuses that seed's uniform with
    probability rho, else a fresh one."""
    base = U_half[..., :m]
    if rho <= 0:
        return rng.random(base.shape)
    if rho >= 1:
        return base
    keep = rng.random(base.shape) < rho
    return np.where(keep, base, rng.random(base.shape))


class Layout:
    """The stage's comparison samples of one replicate batch: zero halves zT / zC (their uniforms), the pooled
    reference counts, and draws of a candidate or random on its zero adapter's first n_c seeds."""

    def __init__(self, rng, th: np.ndarray, layout: tuple, rho: float):
        self.rng, self.th, self.rho = rng, th, float(rho)
        self.nc, self.nr, self.nz = check_layout(layout)
        h = self.nz // N_ZEROS
        R, n = th.shape[:2]
        self.U = {"zT": rng.random((R, n, h)), "zC": rng.random((R, n, h))}
        self.ref = icdf_counts(th, self.U["zT"]) + icdf_counts(th, self.U["zC"])    # pooled zT + zC (stage.gate)

    def draw(self, th_c: np.ndarray, zero: str, m: int | None = None) -> np.ndarray:
        m = self.nc if m is None else m
        return icdf_counts(th_c, coupled(self.rng, self.U[zero], m, self.rho))


# ---------------------------------------------------------------- the gate (normal approximation)
def gate_stats(ref: np.ndarray, cand: np.ndarray, rnd: np.ndarray) -> dict:
    """Per replicate mean and se (sd ddof 0 / sqrt(n)) of the per-item G1 quantities from counts [R, n, 3]."""
    rr = ref / ref.sum(-1, keepdims=True)
    rc = cand / cand.sum(-1, keepdims=True)
    rn = rnd / rnd.sum(-1, keepdims=True)
    P = 100.0
    dC = (rc[..., 0] - rr[..., 0]) * P
    per = {"L": dC - rr[..., 2] * P, "vr": (rc[..., 0] - rn[..., 0]) * P, "dT": (rc[..., 2] - rr[..., 2]) * P,
           "dC": dC}
    n = ref.shape[-2]
    return {k: (v.mean(-1), v.std(-1) / math.sqrt(n)) for k, v in per.items()}


def gate_verdict(st: dict, z: float, margin: float = MARGIN, reject_upper: float = REJECT_UPPER) -> np.ndarray:
    """0 pass / 1 reject / 2 unresolved per replicate (pass checked first)."""
    L_lo = st["L"][0] - z * st["L"][1]
    vr_lo = st["vr"][0] - z * st["vr"][1]
    dT_hi = st["dT"][0] + z * st["dT"][1]
    dC_hi = st["dC"][0] + z * st["dC"][1]
    ok = (L_lo > 0) & (vr_lo > 0) & (dT_hi <= margin)
    return np.where(ok, 0, np.where(dC_hi < reject_upper, 1, 2))


def run_verdict(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    return np.where((v1 == 0) | (v2 == 0), 0, np.where((v1 == 1) & (v2 == 1), 1, 2))


def _rates(v: np.ndarray) -> dict:
    return {name: float((v == k).mean()) for k, name in enumerate(VERDICTS)}


def _min_gain(gains, power, target=POWER):
    for n, (g, p) in enumerate(zip(gains, power)):
        if p >= target:
            if n == 0:
                return g, g
            g0, p0 = gains[n - 1], power[n - 1]
            return g, round(g0 + (target - p0) * (g - g0) / max(p - p0, 1e-12), 2)
    return None, None


# ---------------------------------------------------------------- one cell
def simulate_cell(rng, th: np.ndarray, layout: tuple, gains=GAIN_GRID, margin: float = MARGIN,
                  levels=tuple(Z), rho: float = 0.0) -> dict:
    """Every scenario and the gain grid for one (population slice, layout, coupling); th [R, n, 3] hard items at 80k.
    The effect candidate is T1 (on zT's seeds), the other candidate C1 (on zC's seeds); both against the pooled
    reference."""
    lay = Layout(rng, th, layout, rho)
    rnd = [lay.draw(th, "zT"), lay.draw(th, "zC")]          # R-T1, R-C1: null edits on their candidate's seeds
    null = [lay.draw(th, "zT"), lay.draw(th, "zC")]
    out = {"T_ref_real": float(th[..., 2].mean()), "W_points": float(th[..., 1].mean() * 100),
           "C_points": float(th[..., 0].mean() * 100), "coupling": float(rho), "scenarios": {}, "power": {}}

    def verdicts(cands):
        sts = [gate_stats(lay.ref, c, r) for c, r in zip(cands, rnd)]
        return {lv: [gate_verdict(st, Z[lv], margin) for st in sts] for lv in levels}

    def record(name, cands, realised=None):
        vv = verdicts(cands)
        row = {}
        for lv, (v1, v2) in vv.items():
            row[lv] = {"effect": _rates(v1), "other": _rates(v2), "run": _rates(run_verdict(v1, v2))}
        if realised is not None:
            row["realised_dC"] = float(np.mean(realised))
        out["scenarios"][name] = row
        return vv

    record("both_null", null)
    for name, (kind, size) in OTHER_SCEN.items():
        c, real = effect(th, kind, size)
        record(name, [lay.draw(c, "zT"), null[1]], real)
    bt = th[..., 2].mean(1) * 100                       # true T_ref per replicate: the L = 0 boundary
    c, real = effect(th, "gain", bt)
    record("boundary_both", [lay.draw(c, "zT"), lay.draw(c, "zC")], real)
    pw = {lv: [] for lv in levels}
    realised = []
    for g in gains:
        c, real = effect(th, "gain", g)
        cands = [lay.draw(c, "zT"), null[1]]
        vv = record(f"gain+{g:g}", cands, real) if g in SCENARIO_GAINS else verdicts(cands)
        realised.append(round(float(np.mean(real)), 3))
        for lv in levels:
            pw[lv].append(float((vv[lv][0] == 0).mean()))
    for lv in levels:
        mg, mi = _min_gain(list(gains), pw[lv])
        reach = [g for g, r in zip(gains, realised) if r >= g - 0.25]
        out["power"][lv] = {"gains": list(gains), "power": [round(x, 4) for x in pw[lv]], "min_gain_grid": mg,
                            "min_gain_interp": mi, "max_reachable_grid_gain": max(reach) if reach else None}
    out["gain_realised"] = realised
    out["fw_false_pass"] = {lv: max(out["scenarios"][s][lv]["run"]["pass"] for s in FALSE_PASS) for lv in levels}
    out["boundary_fw_pass"] = {lv: out["scenarios"]["boundary_both"][lv]["run"]["pass"] for lv in levels}
    return out


# ---------------------------------------------------------------- calibrate
def calibrate(source, *, layouts=LAYOUTS, item_counts=ITEM_COUNTS, couplings=COUPLINGS, gains=GAIN_GRID,
              reps: int = 2000, seed: int = 20261210, margin: float = MARGIN, include_natural: bool = True,
              log=None) -> dict:
    """source: health input (anything load_health accepts, or its result) or parameters (a dict with pW / pT, values
    scalar or lists; or a list of parameter sets). Returns the calibration dict (write_outputs renders it)."""
    gains = tuple(sorted(set(float(g) for g in gains) | set(SCENARIO_GAINS)))
    couplings = tuple(float(r) for r in couplings)
    if any(not 0.0 <= r <= 1.0 for r in couplings):
        raise SystemExit(f"rse.lcb.calibrate: couplings {couplings} must lie in [0, 1]")
    layouts = [check_layout(x) for x in layouts]
    t0 = time.time()
    if isinstance(source, dict) and source.get("kind") == "health":
        fit_in = source
    elif isinstance(source, (dict, list)) and (isinstance(source, list) or "pW" in source):
        fit_in = None
    else:
        fit_in = load_health(source)
    res = {"design": {"layouts": [list(x) for x in layouts], "layout_order": "n_cand/n_random/n_zero",
                      "layout_rule": "rse.lcb.stage.eval_layout: zT, zC = n_zero/2 samples each on disjoint blocks; "
                                     "T1, R-T1 on zT's first n_cand seeds, C1, R-C1 on zC's; reference of each "
                                     "candidate = pooled zT + zC (n_zero samples, n_cand sharing the candidate's seeds)",
                      "item_counts": list(item_counts), "couplings": list(couplings), "gains": list(gains),
                      "margin_points": margin, "reject_upper_points": REJECT_UPPER, "levels": {k: v for k, v in Z.items()},
                      "primary_level": PRIMARY, "power_target": POWER, "cap": CAP_80K,
                      "prefix_caps_descriptive": list(PREFIX_CAPS), "selection_samples": SEL_SAMPLES,
                      "false_pass_scenarios": list(FALSE_PASS)},
           "reps": reps, "seed": seed, "assumptions": ASSUMPTIONS, "psets": []}
    if fit_in is not None:
        prior = fit_dirichlet(fit_in["counts"])
        fit = {"alpha": prior["alpha"], "counts": fit_in["counts"], "hard": fit_in["hard"]}
        n_hard = int(fit_in["hard"].sum())
        if n_hard == 0:
            raise SystemExit("rse.lcb.calibrate: the health input has no hard item (no W sample)")
        rates = (fit_in["counts"].sum(0) / fit_in["counts"].sum()).tolist()
        psets = [{"label": "health", "source": "health", "n_items": len(fit_in["ids"]), "pC": rates[0],
                  "pW": rates[1], "pT": rates[2], "fit": "empirical-Bayes Dirichlet posterior",
                  "prior": {k: prior[k] for k in ("mean", "precision", "alpha")}, "n_hard_observed": n_hard,
                  "prefix_all": fit_in["prefix_all"], "prefix_hard": fit_in["prefix_hard"],
                  "notes": fit_in["notes"]}]
        res["source"] = "health"
    else:
        plist = source if isinstance(source, list) else param_sets(source)
        psets = []
        for ps in plist:
            ps = dict(ps)
            ps.setdefault("n_items", N_LE)
            ps.setdefault("precision", DEFAULT_PRECISION)
            ps.setdefault("nested", 1.0)
            ps["n_items"] = int(ps["n_items"])
            psets.append({"label": f"pW={ps['pW']:g},pT80={ps['pT']:g}" + (f",s={ps['precision']:g}"
                                                                           if ps["precision"] != DEFAULT_PRECISION else "")
                          + ("" if ps["nested"] else ",dirichlet"),
                          "source": "params", "params": ps,
                          "fit": (f"nested Beta: pT_i ~ Beta, q_i = pC/(pC+pW) ~ Beta independent, precision "
                                  f"{ps['precision']:g}" if ps["nested"] else
                                  f"Dirichlet prior, precision {ps['precision']:g}")})
        res["source"] = "params"
    for pi, ps in enumerate(psets):
        rng = np.random.default_rng([seed, pi, 0])
        cells_n = []
        if ps["source"] == "health":
            n_nat = ps["n_hard_observed"]
            if include_natural:
                cells_n.append(("natural", n_nat, population_health(rng, fit, reps, None)))
            big = population_health(rng, fit, reps, max(item_counts)) if item_counts else None
            for n in item_counts:
                cells_n.append((str(n), n, big[:, :n]))
            ps["hard_natural"] = {"mean": float(n_nat)}
        else:
            n_max = max(item_counts) if item_counts else 1
            pop = population_params(rng, ps["params"], reps, n_max)
            nat = pop["natural"]
            n_nat = int(round(float(nat.mean())))
            ps["hard_natural"] = {"mean": float(nat.mean()), "p5": float(np.percentile(nat, 5)),
                                  "p95": float(np.percentile(nat, 95)), "p_hard": pop["p_hard"]}
            if include_natural and n_nat > n_max:
                pop = population_params(rng, ps["params"], reps, n_nat)
            th = pop["theta"]
            if include_natural:
                cells_n.append(("natural", n_nat, th[:, :n_nat]))
            for n in item_counts:
                cells_n.append((str(n), n, th[:, :n]))
        ps["cells"] = []
        for ni, (nlab, n, th_n) in enumerate(cells_n):
            for ri, rho in enumerate(couplings):
                for li, lay in enumerate(layouts):
                    crng = np.random.default_rng([seed, pi, 1, ni, ri, li])
                    cell = simulate_cell(crng, th_n, tuple(lay), gains, margin, rho=rho)
                    cell.update(items=nlab, n=int(n), layout="/".join(map(str, lay)),
                                trajectories_per_candidate=int(n) * (lay[0] + lay[1]),
                                trajectories_total=int(n) * (2 * lay[0] + 2 * lay[1] + lay[2]))
                    ps["cells"].append(cell)
        if log:
            log(f"rse.lcb.calibrate: {ps['label']} done ({len(ps['cells'])} cells, {time.time() - t0:.0f}s)")
        res["psets"].append(ps)
    res["summary"] = summarize(res)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def summarize(res: dict) -> dict:
    cells = [c for ps in res["psets"] for c in ps["cells"]]
    out = {}
    for lv in Z:
        out[lv] = {"max_fw_false_pass": max(c["fw_false_pass"][lv] for c in cells),
                   "max_both_null_run_pass": max(c["scenarios"]["both_null"][lv]["run"]["pass"] for c in cells),
                   "max_shorter_effect_pass": max(c["scenarios"][s][lv]["effect"]["pass"] for c in cells
                                                  for s in ("shorter_all", "shorter_half")),
                   "boundary_fw_pass": {"min": min(c["boundary_fw_pass"][lv] for c in cells),
                                        "max": max(c["boundary_fw_pass"][lv] for c in cells),
                                        "mean": float(np.mean([c["boundary_fw_pass"][lv] for c in cells]))}}
    se = math.sqrt(0.05 * 0.95 / max(res["reps"], 1))
    out["mc_se_at_5pct"] = round(se, 4)
    if res["source"] == "params":
        out["headline"] = headline(res)
    return out


def headline(res: dict, layout: str | None = None, rho: float | None = None, lv: str = PRIMARY) -> dict:
    """{pT: {items: {"pW=x": min_gain_interp}}} for one layout (default the stage default) and coupling (default the
    smallest, i.e. the conservative one)."""
    layout = layout or "/".join(map(str, DEFAULT_LAYOUT))
    rho = min(res["design"]["couplings"]) if rho is None else rho
    out = {"layout": layout, "coupling": rho, "level": lv, "table": {}}
    for ps in res["psets"]:
        p = ps["params"]
        for c in ps["cells"]:
            if c["layout"] != layout or c["coupling"] != rho:
                continue
            t = out["table"].setdefault(f"{p['pT']:g}", {}).setdefault(c["items"], {})
            t[f"pW={p['pW']:g}"] = {"min_gain": c["power"][lv]["min_gain_interp"],
                                    "T_ref_hard_points": round(100 * c["T_ref_real"], 2),
                                    "fw_false_pass": c["fw_false_pass"][lv], "n": c["n"]}
    return out


# ---------------------------------------------------------------- bootstrap check
def _records(counts: np.ndarray, ids: list, stage: str, model: str) -> O.Records:
    r = O.Records(stage, model)
    for i, (c, w, t) in zip(ids, counts.astype(int)):
        ss = ([{"finish": "stop", "n_tok": 1000, "correct": 1}] * c + [{"finish": "stop", "n_tok": 1000, "correct": 0}] * w
              + [{"finish": "length", "n_tok": CAP_80K, "correct": None}] * t)
        r.add(i, [dict(s, j=j) for j, s in enumerate(ss)], model)
    return r


def bootstrap_check(source=None, *, n_rep: int = 200, layout=DEFAULT_LAYOUT, n_items: int | None = None,
                    n_boot: int = 2000, seed: int = 7, margin: float = MARGIN, gain: float | None = None,
                    rho: float = 0.0) -> dict:
    """The normal-approximation fast path against rse.i2.outcomes.compare (the real by-item percentile bootstrap at
    level 0.975) on n_rep simulated replicates with the stage layout and coupling, the candidate alternating between
    a null edit and a gain edit near the G1 boundary (default gain = T_ref + 4 points). Agreement of every G1
    condition and of the verdict."""
    rng = np.random.default_rng(seed)
    if source is None:
        source = {"pW": 0.25, "pT": 0.03, "n_items": N_LE}
    if isinstance(source, dict) and "pW" in source:
        ps = dict(source)
        ps.setdefault("precision", DEFAULT_PRECISION)
        ps.setdefault("n_items", N_LE)
        probe = population_params(rng, ps, 50, 10)
        n = n_items or int(round(float(probe["natural"].mean())))
        th = population_params(rng, ps, n_rep, n)["theta"]
    else:
        fit_in = source if isinstance(source, dict) and source.get("kind") == "health" else load_health(source)
        prior = fit_dirichlet(fit_in["counts"])
        fit = {"alpha": prior["alpha"], "counts": fit_in["counts"], "hard": fit_in["hard"]}
        th = population_health(rng, fit, n_rep, n_items)
        n = th.shape[1]
    names = ("L_lo", "vr_lo", "ni_hi", "dC_hi")
    agree = dict.fromkeys(names + ("verdict",), 0)
    diffs = {x: [] for x in names}
    ids = [f"x{i:04d}" for i in range(n)]
    z = Z["97.5"]
    vcount = {"normal": dict.fromkeys(VERDICTS, 0), "bootstrap": dict.fromkeys(VERDICTS, 0)}
    for r in range(n_rep):
        sl = th[r:r + 1]
        if r % 2:
            g = gain if gain is not None else float(sl[..., 2].mean() * 100 + 4.0)
            cth, _ = effect(sl, "gain", g)
        else:
            cth = sl
        lay = Layout(rng, sl, layout, rho)
        ref, cand, rnd = lay.ref[0], lay.draw(cth, "zT")[0], lay.draw(sl, "zT")[0]
        st = gate_stats(ref[None], cand[None], rnd[None])
        g_ = {"L_lo": float(st["L"][0][0] - z * st["L"][1][0]), "vr_lo": float(st["vr"][0][0] - z * st["vr"][1][0]),
              "ni_hi": float(st["dT"][0][0] + z * st["dT"][1][0]), "dC_hi": float(st["dC"][0][0] + z * st["dC"][1][0])}
        vn = VERDICTS[int(gate_verdict(st, z, margin)[0])]
        stage = "calib"
        out = O.compare(_records(cand, ids, stage, "cand"), _records(ref, ids, stage, "ref"), ids, CAP_80K,
                        random=_records(rnd, ids, stage, "rand"), n_boot=n_boot, seed=int(rng.integers(1 << 30)),
                        ni_margin=margin, level=0.975)
        b = {"L_lo": out["L"]["lo"], "vr_lo": out["vs_random_dC"]["lo"], "ni_hi": out["dT"]["hi"],
             "dC_hi": out["dC"]["hi"]}
        if out["L"]["lo"] > 0 and out["vs_random_dC"]["lo"] > 0 and out["ni"]["pass"]:
            vb = "pass"
        elif out["dC"]["hi"] < REJECT_UPPER:
            vb = "reject"
        else:
            vb = "unresolved"
        for x, thr in (("L_lo", 0.0), ("vr_lo", 0.0), ("ni_hi", margin), ("dC_hi", REJECT_UPPER)):
            diffs[x].append(b[x] - g_[x])
            agree[x] += (b[x] > thr) == (g_[x] > thr)
        agree["verdict"] += vn == vb
        vcount["normal"][vn] += 1
        vcount["bootstrap"][vb] += 1
    return {"replicates": n_rep, "items": n, "layout": "/".join(map(str, layout)), "coupling": rho, "n_boot": n_boot,
            "level": 0.975, "alternating": "null / gain (T_ref + 4 points)" if gain is None else f"null / gain {gain:g}",
            "agreement": {x: v / n_rep for x, v in agree.items()},
            "abs_diff_points": {x: {"mean": round(float(np.mean(np.abs(v))), 4), "max": round(float(np.max(np.abs(v))), 4),
                                    "mean_signed": round(float(np.mean(v)), 4)} for x, v in diffs.items()},
            "verdict_counts": vcount}


# ---------------------------------------------------------------- outputs
ASSUMPTIONS = [
    "One cap: every sample (selection and comparison) is drawn at 80k = 81,920 tokens; T = finish != stop or "
    "n_tok > 80k; T_ref is the pooled zero reference's 80k truncation; 16k / 32k / 64k prefix readouts are "
    "descriptive only.",
    "Per-item 80k outcome probabilities: --health = empirical-Bayes Dirichlet (prior mean = pooled L_E rates, precision "
    "by maximum Dirichlet-multinomial likelihood), per replicate a fresh posterior draw Dirichlet(alpha + n_i); "
    "--params = nested Beta model (default): per item pT_i ~ Beta(mean pT, precision s) and the finished share "
    "q_i = pC/(pC+pW) ~ Beta(mean, precision s) independently, s = 1.0 (U-shaped per-problem pass rates); pW, pT are "
    "shares over ALL L_E items (the health-gate quantities), the hard set's own T_ref is reported per row.",
    "The hard set is selected on 4 selection samples (blocks 0-1) disjoint from every comparison sample; item counts "
    "60 / 90 / 120 / 150 are HARD-SET sizes; 'natural' = the expected hard count of 282 L_E items (params) or the "
    "observed hard count (health).",
    "Layout = rse.lcb.stage.eval_layout: zT and zC each n_zero/2 samples on disjoint seeds; T1 / R-T1 on zT's first "
    "n_cand seeds, C1 / R-C1 on zC's; each candidate's reference = pooled zT + zC (n_zero samples, n_cand of them on "
    "the candidate's seeds); both candidates share the reference.",
    "Shared seeds: per (item, seed) one uniform; a candidate / random sample on a zero adapter's seed reuses it with "
    "probability rho (inverse CDF, order C, W, T), else a fresh draw. rho = 0 = independent (conservative power); "
    "rho = 1 = common random numbers (optimistic). Otherwise samples are independent given the item's probabilities "
    "(no batch / server effects).",
    "Gain = a uniform fraction of every hard item's W mass turned C (no item-level heterogeneity of the effect, "
    "no unfixable / defective items); 'gain +g' means mean dC = g points on the hard set, capped by the available W.",
    "Matched random edits are exactly null; the two candidates share the zero reference (their tests are positively "
    "correlated, so Bonferroni is conservative).",
    "Bounds: normal approximation of the by-item bootstrap (sd ddof 0); validated against rse.i2.outcomes.compare "
    "(percentile bootstrap, level 0.975) in 'bootstrap_check'.",
]


def _pc(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _g(x) -> str:
    return "—" if x is None else f"{x:g}"


def _headline_md(res: dict) -> list:
    L = []
    for rho in res["design"]["couplings"]:
        h = headline(res, rho=rho)
        if not h["table"]:
            continue
        pws = sorted({k for t in h["table"].values() for row in t.values() for k in row})
        items = list(dict.fromkeys(i for t in h["table"].values() for i in t))
        L += [f"### Layout {h['layout']}, coupling rho = {rho:g}" + (" (conservative)" if rho == 0 else ""), "",
              "Smallest true W->C gain (points of mean dC on the hard set) detected with >= 80% power at 97.5%; "
              "cells list " + " / ".join(pws) + "; '—' = not reached on the gain grid. T_ref = the hard set's 80k "
              "truncation (points, per pW).", "",
              "| pT80 (all L_E) | " + " | ".join(f"n={i}" if i != "natural" else "natural" for i in items)
              + " | T_ref hard | fw max |", "|" + "---|" * (len(items) + 3)]
        for pt, t in h["table"].items():
            cells = [" / ".join(_g(t[i][p]["min_gain"]) if p in t.get(i, {}) else "?" for p in pws) for i in items]
            tref = " / ".join(f"{t[items[0]][p]['T_ref_hard_points']:.1f}" for p in pws if p in t[items[0]])
            fw = max(t[i][p]["fw_false_pass"] for i in items for p in t.get(i, {}))
            L.append(f"| {pt} | " + " | ".join(cells) + f" | {tref} | {_pc(fw)} |")
        L.append("")
    return L


def to_markdown(res: dict) -> str:
    d = res["design"]
    lv = PRIMARY
    L = ["# LCB gate G1 calibration (rse.lcb.calibrate, single 80k cap)", "",
         f"Source: {res['source']}; replicates {res['reps']} per cell; seed {res['seed']}; cap {d['cap']}; margin "
         f"{d['margin_points']:g} points; reject if upper(dC) < {d['reject_upper_points']:g}; primary level one-sided "
         f"{lv}% (Bonferroni, 2 candidates); layouts n_cand/n_random/n_zero; item counts = hard-set sizes; couplings "
         f"{d['couplings']}; MC s.e. at 5% = {100 * res['summary']['mc_se_at_5pct']:.2f} points.", "",
         f"Layout rule: {d['layout_rule']}.", ""]
    sm = res["summary"]
    L += ["## Headline: smallest detectable true gain on the hard set (80% power) and family-wise false pass", "",
          f"Family-wise false pass at 97.5% (max over every cell and the non-gain scenarios): "
          f"{_pc(sm['97.5']['max_fw_false_pass'])}; at the L = 0 boundary (both candidates exactly at the null): "
          f"min / mean / max {_pc(sm['97.5']['boundary_fw_pass']['min'])} / "
          f"{_pc(sm['97.5']['boundary_fw_pass']['mean'])} / {_pc(sm['97.5']['boundary_fw_pass']['max'])}.", ""]
    if res["source"] == "params":
        L += _headline_md(res)
    L += ["## All cells: min gain grid value (interpolated)", "",
          "'fw' = family-wise false pass (max over non-gain scenarios) of the row, 'bnd' = family-wise pass at the "
          "L = 0 boundary (size check, ~5% expected).", ""]
    for ps in res["psets"]:
        hn = ps.get("hard_natural", {})
        lays = list(dict.fromkeys(c["layout"] for c in ps["cells"]))
        items = list(dict.fromkeys(c["items"] for c in ps["cells"]))
        rhos = list(dict.fromkeys(c["coupling"] for c in ps["cells"]))
        L.append(f"### {ps['label']}  (natural hard count {hn.get('mean', 0):.0f}"
                 + (f", p5-p95 {hn['p5']:.0f}-{hn['p95']:.0f}" if "p5" in hn else "") + ")")
        L.append("")
        c0 = next(c for c in ps["cells"] if c["items"] == items[0])
        L.append(f"Hard set ({items[0]}): T_ref {100 * c0['T_ref_real']:.2f} points, W {c0['W_points']:.1f} points "
                 "(the largest reachable W->C gain).")
        L.append("")
        L += ["| rho | layout | " + " | ".join(f"n={i}" if i != "natural" else "natural" for i in items)
              + " | fw | bnd |", "|" + "---|" * (len(items) + 4)]
        for rho in rhos:
            for lay in lays:
                cs = {c["items"]: c for c in ps["cells"] if c["coupling"] == rho and c["layout"] == lay}
                cells = [f"{_g(cs[i]['power'][lv]['min_gain_grid'])} ({_g(cs[i]['power'][lv]['min_gain_interp'])})"
                         for i in items]
                fw = max(c["fw_false_pass"][lv] for c in cs.values())
                bnd = max(c["boundary_fw_pass"][lv] for c in cs.values())
                L.append(f"| {rho:g} | {lay} | " + " | ".join(cells) + f" | {_pc(fw)} | {_pc(bnd)} |")
        L.append("")
    ps = res["psets"][len(res["psets"]) // 2]
    rho0 = min(d["couplings"])
    L += [f"## Scenarios ({ps['label']}, natural item count, rho {rho0:g}, level {lv}%)", "",
          "Effect candidate: pass / reject / unresolved; run = pass rate of the two-candidate run.", "",
          "| layout | scenario | realised dC | effect pass | effect reject | effect unres. | other pass | run pass |",
          "|---|---|---|---|---|---|---|---|"]
    for c in ps["cells"]:
        if c["items"] != "natural" or c["coupling"] != rho0:
            continue
        for s, row in c["scenarios"].items():
            r = row[lv]
            L.append(f"| {c['layout']} | {s} | {row.get('realised_dC', 0):.2f} | {_pc(r['effect']['pass'])} | "
                     f"{_pc(r['effect']['reject'])} | {_pc(r['effect']['unresolved'])} | {_pc(r['other']['pass'])} | "
                     f"{_pc(r['run']['pass'])} |")
    L.append("")
    L += ["## Bonferroni 97.5% vs 95% (all cells)", "",
          "| level | max family-wise false pass | max both-null run pass | max shorter-only pass | boundary family-wise "
          "pass (min / mean / max) |", "|---|---|---|---|---|"]
    for k in Z:
        b = sm[k]["boundary_fw_pass"]
        L.append(f"| {k}% | {_pc(sm[k]['max_fw_false_pass'])} | {_pc(sm[k]['max_both_null_run_pass'])} | "
                 f"{_pc(sm[k]['max_shorter_effect_pass'])} | {_pc(b['min'])} / {_pc(b['mean'])} / {_pc(b['max'])} |")
    L.append("")
    bc = res.get("bootstrap_check")
    if bc:
        L += ["## Normal approximation vs rse.i2.outcomes.compare (bootstrap)", "",
              f"{bc['replicates']} replicates, {bc['items']} items, layout {bc['layout']}, coupling {bc['coupling']:g}, "
              f"{bc['n_boot']} resamples, level 97.5%, candidate {bc['alternating']}.", "",
              "| quantity | sign agreement | mean abs diff (points) | max abs diff |", "|---|---|---|---|"]
        for x in ("L_lo", "vr_lo", "ni_hi", "dC_hi"):
            L.append(f"| {x} | {_pc(bc['agreement'][x])} | {bc['abs_diff_points'][x]['mean']:.3f} | "
                     f"{bc['abs_diff_points'][x]['max']:.3f} |")
        L.append(f"| verdict | {_pc(bc['agreement']['verdict'])} | | |")
        L.append("")
    for ps in res["psets"]:
        if ps["source"] == "health":
            L += ["## Health fit", "", f"- items {ps['n_items']}, hard {ps['n_hard_observed']}; pooled C/W/T at 80k "
                  f"{_pc(ps['pC'])} / {_pc(ps['pW'])} / {_pc(ps['pT'])}; prior precision {ps['prior']['precision']:.3g}",
                  f"- truncation at the prefixes and the cap (descriptive): all items {ps['prefix_all']}; hard items "
                  f"{ps['prefix_hard']}",
                  f"- notes: {ps['notes']}", ""]
    L += ["## Modelling assumptions", ""] + [f"- {a}" for a in res["assumptions"]] + [""]
    return "\n".join(L)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def write_outputs(res: dict, out: Path, compact: bool = False) -> dict:
    """calibration.json (compact = drop the per-gain power curves of the scenario rows to keep the file small) and
    calibration.md."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    js = _jsonable(res)
    if compact:
        for ps in js["psets"]:
            for c in ps["cells"]:
                c["scenarios"] = {k: v for k, v in c["scenarios"].items() if not k.startswith("gain+")}
                c["power"] = {k: v for k, v in c["power"].items() if k == PRIMARY}
    (out / "calibration.json").write_text(json.dumps(js, separators=(",", ":")) if compact else json.dumps(js, indent=1))
    (out / "calibration.md").write_text(to_markdown(res))
    return {"json": str(out / "calibration.json"), "md": str(out / "calibration.md")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -I -m rse.lcb.calibrate", description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--health", help="completed health stage dir or a JSON of {id: [sample]}")
    g.add_argument("--params", help="pW=0.25,pT=0.03,n_items=282[,precision=1,nested=1] ('|' = grid; shares at 80k)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--layouts", default=",".join("/".join(map(str, x)) for x in LAYOUTS))
    ap.add_argument("--items", default=",".join(map(str, ITEM_COUNTS)), help="hard-set sizes")
    ap.add_argument("--couplings", default=",".join(f"{r:g}" for r in COUPLINGS),
                    help="shared-seed coupling rho values in [0, 1] (0 = independent)")
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--role", default="L_E")
    ap.add_argument("--ids-file", help="JSON list of the L_E ids (rse.lcb.stage calibrate passes its data layer's); "
                                       "default rse.lcb.sets.load(role)")
    ap.add_argument("--boot-reps", type=int, default=200, help="bootstrap check replicates (0 = skip)")
    ap.add_argument("--compact", action="store_true", help="smaller calibration.json")
    a = ap.parse_args(argv)
    layouts = [tuple(int(v) for v in x.split("/")) for x in a.layouts.split(",") if x]
    items = [int(x) for x in a.items.split(",") if x]
    couplings = [float(x) for x in a.couplings.split(",") if x]
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    ids = json.loads(Path(a.ids_file).read_text()) if a.ids_file else None    # every one must have health samples
    src = load_health(a.health, ids=ids, role=a.role) if a.health else parse_params(a.params)
    res = calibrate(src, layouts=layouts, item_counts=items, couplings=couplings, reps=a.reps, seed=a.seed,
                    margin=a.margin, log=log)
    if a.boot_reps > 0:
        if a.health:
            bsrc = src
        else:
            mid = param_sets(src)
            bsrc = mid[len(mid) // 2]
        res["bootstrap_check"] = bootstrap_check(bsrc, n_rep=a.boot_reps, layout=layouts[0], margin=a.margin,
                                                 rho=min(couplings))
    paths = write_outputs(res, Path(a.out), compact=a.compact)
    print(json.dumps({"out": paths, "summary": {k: v for k, v in res["summary"].items() if k != "headline"},
                      "seconds": res["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
