"""0-GPU calibration of the b32 gate (fixed 32k budget; spec section 9.6), in the style of rse/lcb/calibrate.py.

    ${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/calibrate.py --prior math|code [--reps 2000] [--rho 0,1] [--sizes 80,120,160,200] --out DIR
    ${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/calibrate.py --health <run>/health [--ids-file E_ids.json] --out DIR
    ${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py calibrate --domain D --run-dir R [--prior math|code]   (<run>/health when complete,
                                                                                   else the domain prior)

Design simulated (generation 1): the headroom set H = the E items with >= 1 non-C sample among 4 selection samples
(health stage, blocks 0-1, CAP = 32,768; C = finished within the cap and correct, W = finished wrong, T = truncated);
V = the other E items (all 4 selection samples C). Sample layout of rse.b32.evaluate: on H, zT and zC with ref/2 samples
each pooled into one reference, T1 / R-T1 on zT's first cand seeds, C1 / R-C1 on zC's (default 8 / 8 / 16); on V,
every candidate, its random and zV with guard_samples on the same seeds. Shared seeds are modelled as in
rse.lcb.calibrate (one uniform per (item, seed); a candidate sample on a zero adapter's seed reuses it with probability
rho, else a fresh draw; rho = 0 = independent, the conservative figure).

Gate per candidate (normal approximation of the by-item bootstrap, sd ddof 0):
    pass   = lower_97.5(dC_H) > 0 AND lower_97.5(dC_H(cand) - dC_H(random)) > 0 AND lower_95(dC_V) > -3 points
    reject = upper_97.5(dC_H) < +5 points; else unresolved. Run pass = either candidate passes.

Item model: per item theta = (pC, pW, pT) at 32k, nested Beta (rse.lcb.calibrate 'nested'): pT_i ~ Beta(mean pT,
precision s) and q_i = pC / (pC + pW) ~ Beta(mean, s) independently. Priors:
    math  (C, W, T) = (0.729, 0.040, 0.231), n_E = 285 (DAPO E_b minus exclusions); s fitted so that
          P(all 14 samples C) = 272 / 600 (the existing math samples read at a 32k prefix: 328 of 600 items are not
          all-correct over 14 samples)
    code  (0.765, 0.034, 0.201), n_E = 282, from the 80k LiveCodeBench health (OPTIMISTIC for T at 32k: the 32k
          truncation share is higher); s in {0.5, 1, 2} (1 = U-shaped per-problem pass rates)
    --health: empirical-Bayes Dirichlet on the E items' health samples at 32k (rse.lcb.calibrate.fit_dirichlet); H / V
          items carry their posterior Dirichlet(alpha + n_i) (the exact conditional given the selection samples);
          other sizes resample observed H / V items with replacement.
|H| in {80, 120, 160, 200} (plus 'natural' = the expected |H| of n_E items); |V| = round(|H| (1 - p_H) / p_H).

Scenarios (effects on the 32k probabilities; matched randoms null unless stated; the other candidate null):
    null                     both candidates and randoms null, V null
    gain_T(g)                T -> C: a uniform fraction of every H item's T mass so that mean dC_H = g points
    gain_W(g)                W -> C likewise (capped by the available W mass: 'realised' records the reachable gain)
    random_equivalent(g)     T1 AND R-T1 both carry gain_T(g), g in {5, 10, 15} (must not pass: false pass)
    guard harm h             C -> T on V by h points (mean dC_V = -h), h in {3, 5, 8}, combined with gain_T(15) on H
Outputs per |H|: the smallest detectable dC_H at 80% power (gain_T, gain_W; Bonferroni 97.5%; guard at the default
guard_samples), the run false pass under null and random_equivalent, the guard false-fail at guard_samples 2 / 4 / 8
(null V) and its catch rate for each harm, and the pass rate of a gain_T(15) candidate with that harm.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

if __name__ == "__main__":       # ${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/calibrate.py: the repo, not this dir, on sys.path
    _here = str(Path(__file__).resolve().parent)
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:] = [p for p in sys.path if p not in (_here, "")]
    sys.path[:0] = [str(_repo), str(_repo / "eval")]

import numpy as np  # noqa: E402

from rse.b32 import config as K  # noqa: E402
from rse.i2 import outcomes as O  # noqa: E402
from rse.lcb import calibrate as LC  # noqa: E402

SEL_SAMPLES = 4
H_SIZES = (80, 120, 160, 200)
GUARD_SAMPLES = (2, 4, 8)
GAIN_GRID = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0)
RANDOM_EQ = (5.0, 10.0, 15.0)
HARMS = (3.0, 5.0, 8.0)
COMBINED_GAIN = 15.0
POWER = 0.80
Z_H = LC.Z["97.5"]
Z_V = LC.Z["95"]
VERDICTS = ("pass", "reject", "unresolved")
SEED = 20261212
PRIORS = {
    "math": {"C": 0.729, "W": 0.040, "T": 0.231, "n_E": 285,
             "fit": {"samples": 14, "all_C_items": 272, "items": 600},
             "source": "existing DAPO math samples read at a 32k prefix (14 samples per item, 600 items): C 72.9%, "
                       "W 4.0%, T 23.1%; 272 of 600 items all-correct"},
    "code": {"C": 0.765, "W": 0.034, "T": 0.201, "n_E": 282, "precisions": (1.0, 0.5, 2.0),
             "source": "LiveCodeBench health at the 81,920 cap (C 76.5%, W 3.4%, T 20.1%): OPTIMISTIC for T at 32k"},
}


# ---------------------------------------------------------------- the nested Beta prior
def beta_moment(mean: float, s: float, k: int) -> float:
    """E[X^k] for X ~ Beta(s * mean, s * (1 - mean))."""
    a, b = s * mean, s * (1.0 - mean)
    out = 1.0
    for r in range(int(k)):
        out *= (a + r) / (a + b + r)
    return out


def p_all_c(pC: float, pT: float, s: float, k: int) -> float:
    """P(all k samples of an item are C) under the nested Beta model: E[(1 - pT_i)^k] E[q_i^k]."""
    return beta_moment(1.0 - pT, s, k) * beta_moment(pC / (1.0 - pT), s, k)


def fit_precision(pC: float, pT: float, k: int, target: float) -> float:
    """The precision s with p_all_c(pC, pT, s, k) = target (decreasing in s: pC at s -> 0, pC^k at s -> inf)."""
    lo, hi = math.log(1e-4), math.log(1e5)
    f = lambda ls: p_all_c(pC, pT, math.exp(ls), k) - target  # noqa: E731
    if not f(hi) < 0 < f(lo):
        raise SystemExit(f"rse.b32.calibrate: P(all {k} C) = {target:.4f} is not reachable with mean C {pC} "
                         f"(range {p_all_c(pC, pT, 1e5, k):.4f} .. {p_all_c(pC, pT, 1e-4, k):.4f})")
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return math.exp((lo + hi) / 2)


def prior_psets(name: str) -> list:
    """Parameter sets of a named prior (math: one, with the fitted precision; code: s in {1, 0.5, 2})."""
    if name not in PRIORS:
        raise SystemExit(f"rse.b32.calibrate: unknown prior {name!r} (math | code)")
    p = PRIORS[name]
    base = {"prior": name, "pC": p["C"], "pW": p["W"], "pT": p["T"], "n_E": int(p["n_E"]), "note": p["source"]}
    if "fit" in p:
        f = p["fit"]
        target = f["all_C_items"] / f["items"]
        s = fit_precision(p["C"], p["T"], f["samples"], target)
        return [dict(base, precision=s, label=f"{name} (s fitted = {s:.3g})",
                     fit={"target_p_all_C": target, "samples": f["samples"],
                          "achieved": p_all_c(p["C"], p["T"], s, f["samples"])})]
    return [dict(base, precision=float(s), label=f"{name} (s = {s:g})") for s in p["precisions"]]


def _items(rng, ps: dict, shape) -> np.ndarray:
    s, pT = ps["precision"], ps["pT"]
    q0 = ps["pC"] / (1.0 - pT)
    pt = rng.beta(max(s * pT, 1e-6), max(s * (1 - pT), 1e-6), size=shape)
    q = rng.beta(max(s * q0, 1e-6), max(s * (1 - q0), 1e-6), size=shape)
    return np.stack([(1 - pt) * q, (1 - pt) * (1 - q), pt], axis=-1)


def _first(mask: np.ndarray, n: int) -> np.ndarray:
    """Indices [R, n] of the first n True entries of each row of mask [R, M]."""
    order = np.argsort(~mask, axis=1, kind="stable")
    return order[:, :n]


def population_prior(rng, ps: dict, reps: int, n_H: int, n_V: int) -> dict:
    """theta of n_H headroom items and n_V solved items per replicate, selected on 4 selection samples."""
    p_H = 1.0 - p_all_c(ps["pC"], ps["pT"], ps["precision"], SEL_SAMPLES)
    M = int(math.ceil(1.3 * (n_H / max(p_H, 1e-3) + n_V / max(1 - p_H, 1e-3)))) + 50
    for _ in range(12):
        th = _items(rng, ps, (reps, M))
        allc = rng.binomial(SEL_SAMPLES, th[..., 0]) == SEL_SAMPLES
        if (np.sum(~allc, axis=1).min() >= n_H) and (np.sum(allc, axis=1).min() >= n_V):
            break
        M *= 2
    else:
        raise SystemExit("rse.b32.calibrate: could not draw enough headroom / solved items")
    iH, iV = _first(~allc, n_H), _first(allc, n_V)
    take = lambda idx: np.take_along_axis(th, idx[..., None], axis=1)  # noqa: E731
    return {"H": take(iH), "V": take(iV), "p_H": p_H}


# ---------------------------------------------------------------- health input
def load_health(src, ids=None) -> dict:
    """Outcome counts at CAP of the E items' health samples. src: a completed health stage dir (one zero adapter),
    an O.Records, or {id: [sample]} (sample = {finish, n_tok, correct}). ids: the E items (default every item)."""
    notes = []
    if isinstance(src, O.Records):
        samples = {i: [s for _, s in lst] for i, lst in src.samples.items()}
    elif isinstance(src, dict):
        samples = src.get("items", src)
    else:
        p = Path(src)
        spec = json.loads((p / "stage.json").read_text())["spec"]
        zs = [a["name"] for a in spec["adapters"] if a.get("kind") == "zero"]
        if len(zs) != 1:
            raise SystemExit(f"rse.b32.calibrate: {p} is not a one-zero-adapter health stage ({zs})")
        if int(spec.get("cap", K.CAP)) != K.CAP:
            raise SystemExit(f"rse.b32.calibrate: {p} has cap {spec.get('cap')}, not {K.CAP}")
        from rse.i2 import score as SC2
        rec = SC2.records(p, zs[0])
        samples = {i: [s for _, s in lst] for i, lst in rec.samples.items()}
    if ids is None:
        ids = sorted(samples)
        notes.append("no E id list given: every item of the health input is treated as E")
    ids = list(ids)
    miss = [i for i in ids if i not in samples]
    if miss:
        raise SystemExit(f"rse.b32.calibrate: {len(miss)} E item(s) without health samples (e.g. {miss[0]})")
    counts = np.zeros((len(ids), 3))
    for n, i in enumerate(ids):
        for s in samples[i]:
            counts[n, O.OUTCOMES.index(O.outcome(s, K.CAP))] += 1
    spi = sorted(set(counts.sum(1).astype(int).tolist()))
    if spi != [SEL_SAMPLES]:
        notes.append(f"samples per item {spi} (design: {SEL_SAMPLES})")
    return {"kind": "health", "ids": ids, "counts": counts, "H": counts[:, 0] < counts.sum(1), "notes": notes}


def population_health(rng, fit: dict, reps: int, n_H: int | None, n_V: int | None) -> dict:
    """Posterior draws of H / V items; None = the observed items, each once."""
    A = np.asarray(fit["alpha"])[None, :] + fit["counts"]
    AH, AV = A[fit["H"]], A[~fit["H"]]

    def draw(Ax, n):
        if len(Ax) == 0 or n == 0:
            return np.zeros((reps, 0, 3))
        if n is None:
            return LC._dirichlet(rng, np.broadcast_to(Ax, (reps,) + Ax.shape))
        return LC._dirichlet(rng, Ax[rng.integers(0, len(Ax), size=(reps, n))])
    return {"H": draw(AH, n_H), "V": draw(AV, n_V)}


# ---------------------------------------------------------------- effects
def effect(th: np.ndarray, kind: str, size) -> tuple:
    """(candidate probabilities, realised mean dC points per replicate). kind: null | gain_T | gain_W (size = mean dC
    points, a uniform fraction of every item's T / W mass moved to C, capped at all of it) | harm (size = points of
    C mass moved to T)."""
    c = th.copy()
    if kind == "null" or th.shape[1] == 0:
        return c, np.zeros(len(c))
    g = np.broadcast_to(np.asarray(size, float), (len(c),)) / 100.0
    if kind in ("gain_T", "gain_W"):
        k = 2 if kind == "gain_T" else 1
        f = np.minimum(1.0, g / np.maximum(th[..., k].mean(1), 1e-12))[:, None]
        mv = f * th[..., k]
        c[..., 0] += mv
        c[..., k] -= mv
    elif kind == "harm":
        f = np.minimum(1.0, g / np.maximum(th[..., 0].mean(1), 1e-12))[:, None]
        mv = f * th[..., 0]
        c[..., 0] -= mv
        c[..., 2] += mv
    else:
        raise ValueError(kind)
    c = np.clip(c, 0.0, 1.0)
    return c, (c[..., 0] - th[..., 0]).mean(1) * 100


def _rate(counts: np.ndarray, k: int) -> np.ndarray:
    return counts[..., k] / counts.sum(-1)


def _ms(x: np.ndarray) -> tuple:
    return x.mean(-1), x.std(-1) / math.sqrt(x.shape[-1])


def h_stats(ref: np.ndarray, cand: np.ndarray, rnd: np.ndarray) -> dict:
    P = 100.0
    dC = (_rate(cand, 0) - _rate(ref, 0)) * P
    vr = (_rate(cand, 0) - _rate(rnd, 0)) * P
    return {"dC": _ms(dC), "vr": _ms(vr)}


def h_verdict(st: dict, guard_ok: np.ndarray) -> np.ndarray:
    """0 pass / 1 reject / 2 unresolved per replicate (pass first)."""
    dC_lo = st["dC"][0] - Z_H * st["dC"][1]
    dC_hi = st["dC"][0] + Z_H * st["dC"][1]
    vr_lo = st["vr"][0] - Z_H * st["vr"][1]
    ok = (dC_lo > 0) & (vr_lo > 0) & guard_ok
    return np.where(ok, 0, np.where(dC_hi < K.REJECT_UPPER_POINTS, 1, 2))


def _rates(v: np.ndarray) -> dict:
    return {name: float((v == k).mean()) for k, name in enumerate(VERDICTS)}


class Guard:
    """The solved-item guard at g samples per V item: zV's uniforms, its counts, and the guard decision of a candidate
    drawn on the same seeds (coupling rho)."""

    def __init__(self, rng, thV: np.ndarray, g: int, rho: float):
        self.rng, self.thV, self.g, self.rho = rng, thV, int(g), float(rho)
        R, n = thV.shape[:2]
        self.empty = n == 0
        if not self.empty:
            self.U = rng.random((R, n, self.g))
            self.zero = LC.icdf_counts(thV, self.U)

    def ok(self, th_c: np.ndarray) -> np.ndarray:
        """True per replicate when lower_95(dC_V) > GUARD_MARGIN_POINTS."""
        if self.empty:
            return np.ones(len(self.thV), bool)
        cand = LC.icdf_counts(th_c, LC.coupled(self.rng, self.U, self.g, self.rho))
        d = (_rate(cand, 0) - _rate(self.zero, 0)) * 100.0
        m, se = _ms(d)
        return (m - Z_V * se) > K.GUARD_MARGIN_POINTS


def _min_gain(gains, power):
    return LC._min_gain(list(gains), list(power), POWER)


# ---------------------------------------------------------------- one cell
def simulate_cell(rng, thH: np.ndarray, thV: np.ndarray, layout=(8, 8, 16), guard_samples=GUARD_SAMPLES,
                  default_guard: int | None = None, rho: float = 0.0, gains=GAIN_GRID) -> dict:
    default_guard = int(default_guard or K.DEFAULT_COUNTS["guard_samples"])
    gs = sorted(set(int(g) for g in guard_samples) | {default_guard})
    lay = LC.Layout(rng, thH, tuple(layout), rho)
    rnd = [lay.draw(thH, "zT"), lay.draw(thH, "zC")]
    null = [lay.draw(thH, "zT"), lay.draw(thH, "zC")]
    guards = {g: Guard(rng, thV, g, rho) for g in gs}
    G = guards[default_guard]
    g_null = [G.ok(thV), G.ok(thV)]
    out = {"n_H": int(thH.shape[1]), "n_V": int(thV.shape[1]), "coupling": float(rho),
           "C_H": float(thH[..., 0].mean() * 100), "W_H": float(thH[..., 1].mean() * 100),
           "T_H": float(thH[..., 2].mean() * 100),
           "C_V": float(thV[..., 0].mean() * 100) if thV.shape[1] else None, "default_guard_samples": default_guard,
           "scenarios": {}, "power": {}}

    def verdicts(cands, gok, rnds=None):
        rnds = rnds or rnd
        return [h_verdict(h_stats(lay.ref, c, r), ok) for c, r, ok in zip(cands, rnds, gok)]

    def record(name, v, realised=None):
        row = {"effect": _rates(v[0]), "other": _rates(v[1]),
               "run": _rates(np.where((v[0] == 0) | (v[1] == 0), 0, np.where((v[0] == 1) & (v[1] == 1), 1, 2)))}
        if realised is not None:
            row["realised_dC"] = round(float(np.mean(realised)), 3)
        out["scenarios"][name] = row
        return row

    record("null", verdicts(null, g_null))
    for kind in ("gain_T", "gain_W"):
        pw, real = [], []
        for g in gains:
            c, r = effect(thH, kind, g)
            v = verdicts([lay.draw(c, "zT"), null[1]], g_null)
            pw.append(float((v[0] == 0).mean()))
            real.append(round(float(np.mean(r)), 3))
            if g in (5.0, 10.0, 15.0):
                record(f"{kind}+{g:g}", v, r)
        mg, mi = _min_gain(gains, pw)
        reach = [g for g, r in zip(gains, real) if r >= g - 0.25]
        out["power"][kind] = {"gains": list(gains), "power": [round(x, 4) for x in pw], "realised": real,
                              "min_gain_grid": mg, "min_gain_interp": mi,
                              "max_reachable_grid_gain": max(reach) if reach else None}
    for g in RANDOM_EQ:
        c, r = effect(thH, "gain_T", g)
        v = verdicts([lay.draw(c, "zT"), null[1]], g_null, rnds=[lay.draw(c, "zT"), rnd[1]])
        record(f"random_equivalent+{g:g}", v, r)
    out["false_pass"] = {"null_run": out["scenarios"]["null"]["run"]["pass"],
                         "random_equivalent_run": {f"{g:g}": out["scenarios"][f"random_equivalent+{g:g}"]["run"]["pass"]
                                                   for g in RANDOM_EQ}}
    gd = {"false_fail": {}, "catch": {}, "combined_pass": {}, "vacuous": bool(thV.shape[1] == 0)}
    for g in gs:
        gd["false_fail"][str(g)] = None if G.empty else float(1.0 - guards[g].ok(thV).mean())
    cH, _ = effect(thH, "gain_T", COMBINED_GAIN)
    draw_c = lay.draw(cH, "zT")
    for h in HARMS:
        cV, real = effect(thV, "harm", h)
        gd["catch"][f"{h:g}"] = {str(g): (None if G.empty else float(1.0 - guards[g].ok(cV).mean())) for g in gs}
        v = verdicts([draw_c, null[1]], [G.ok(cV), g_null[1]])
        gd["combined_pass"][f"{h:g}"] = float((v[0] == 0).mean())
    gd["combined_gain_T"] = COMBINED_GAIN
    gd["combined_pass_no_harm"] = float((verdicts([draw_c, null[1]], g_null)[0] == 0).mean())
    out["guard"] = gd
    return out


# ---------------------------------------------------------------- calibrate
def _n_V(n_H: int, p_H: float) -> int:
    return int(round(n_H * (1 - p_H) / max(p_H, 1e-9)))


def calibrate(prior_or_health, *, h_sizes=H_SIZES, reps: int = 2000, rhos=(0.0,), guard_samples=GUARD_SAMPLES,
              seed: int = SEED, gains=GAIN_GRID, layout=None, include_natural: bool = True, log=None,
              counts: dict | None = None) -> dict:
    """prior_or_health: 'math' | 'code' | a load_health() result | a health stage dir. counts: the run's sample counts
    (cand / random / ref / guard_samples; the CLI passes the run lock's b32_eval_counts once locked), default
    K.DEFAULT_COUNTS. Returns the result dict."""
    t0 = time.time()
    cnt = dict(counts or K.DEFAULT_COUNTS)
    layout = tuple(layout or (cnt["cand_samples"], cnt["random_samples"], cnt["ref_samples"]))
    LC.check_layout(layout)
    rhos = tuple(float(r) for r in rhos)
    if any(not 0.0 <= r <= 1.0 for r in rhos):
        raise SystemExit(f"rse.b32.calibrate: couplings {rhos} must lie in [0, 1]")
    gains = tuple(sorted(set(float(g) for g in gains) | {5.0, 10.0, 15.0}))
    if isinstance(prior_or_health, str) and prior_or_health in PRIORS:
        psets = prior_psets(prior_or_health)
        source = f"prior:{prior_or_health}"
    else:
        hin = prior_or_health if isinstance(prior_or_health, dict) and prior_or_health.get("kind") == "health" \
            else load_health(prior_or_health)
        fit = LC.fit_dirichlet(hin["counts"])
        n_E = len(hin["ids"])
        nH = int(hin["H"].sum())
        tot = hin["counts"].sum(0) / hin["counts"].sum()
        psets = [{"label": "health", "health": True, "n_E": n_E, "pC": float(tot[0]), "pW": float(tot[1]),
                  "pT": float(tot[2]), "n_H_observed": nH, "p_H": nH / max(n_E, 1),
                  "prior": {k: fit[k] for k in ("mean", "precision", "alpha")},
                  "fit_in": {"alpha": fit["alpha"], "counts": hin["counts"], "H": hin["H"]}, "notes": hin["notes"]}]
        source = "health"
    res = {"design": {"cap": K.CAP, "layout": "/".join(map(str, layout)), "layout_order": "cand/random/ref",
                      "h_sizes": list(h_sizes), "couplings": list(rhos), "guard_samples": sorted(set(guard_samples)),
                      "default_guard_samples": int(cnt["guard_samples"]), "gains": list(gains),
                      "random_equivalent_gains": list(RANDOM_EQ), "harms": list(HARMS),
                      "combined_gain_T": COMBINED_GAIN, "level_H": K.LEVEL, "level_V": K.GUARD_LEVEL,
                      "guard_margin_points": K.GUARD_MARGIN_POINTS, "reject_upper_points": K.REJECT_UPPER_POINTS,
                      "power_target": POWER, "selection_samples": SEL_SAMPLES},
           "source": source, "reps": int(reps), "seed": int(seed), "assumptions": ASSUMPTIONS, "psets": []}
    for pi, ps in enumerate(psets):
        rng = np.random.default_rng([seed, pi, 0])
        if ps.get("health"):
            p_H = ps["p_H"]
        else:
            p_H = 1.0 - p_all_c(ps["pC"], ps["pT"], ps["precision"], SEL_SAMPLES)
            ps["p_H"] = p_H
        nat = int(round(ps["n_E"] * p_H))
        ps["natural_H"], ps["natural_V"] = nat, ps["n_E"] - nat
        sizes = [("natural", None)] if include_natural else []
        sizes += [(str(n), int(n)) for n in h_sizes]
        cells = []
        for si, (lab, n) in enumerate(sizes):
            if ps.get("health"):
                if n is None:
                    pop = population_health(rng, ps["fit_in"], reps, None, None)
                else:
                    pop = population_health(rng, ps["fit_in"], reps, n, _n_V(n, p_H))
            else:
                nH = nat if n is None else n
                pop = population_prior(rng, ps, reps, nH, _n_V(nH, p_H) if n is not None else ps["n_E"] - nat)
            for ri, rho in enumerate(rhos):
                crng = np.random.default_rng([seed, pi, 1, si, ri])
                cell = simulate_cell(crng, pop["H"], pop["V"], layout, guard_samples,
                                     default_guard=int(cnt["guard_samples"]), rho=rho, gains=gains)
                cell["items"] = lab
                cells.append(cell)
        ps["cells"] = cells
        ps.pop("fit_in", None)
        if log:
            log(f"rse.b32.calibrate: {ps['label']} done ({len(cells)} cells, {time.time() - t0:.0f}s)")
        res["psets"].append(ps)
    res["summary"] = summarize(res)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def summarize(res: dict) -> dict:
    cells = [c for ps in res["psets"] for c in ps["cells"]]
    se = math.sqrt(0.025 * 0.975 / max(res["reps"], 1))
    gff = {}
    for g in res["design"]["guard_samples"]:
        xs = [c["guard"]["false_fail"].get(str(g)) for c in cells]
        xs = [x for x in xs if x is not None]
        gff[str(g)] = max(xs) if xs else None
    return {"max_null_run_false_pass": max(c["false_pass"]["null_run"] for c in cells),
            "max_random_equivalent_run_pass": max(max(c["false_pass"]["random_equivalent_run"].values())
                                                  for c in cells),
            "max_guard_false_fail": gff, "mc_se_at_2.5pct": round(se, 4),
            "min_detectable": {ps["label"]: {c["items"]: {"gain_T": c["power"]["gain_T"]["min_gain_interp"],
                                                          "gain_W": c["power"]["gain_W"]["min_gain_interp"],
                                                          "n_H": c["n_H"], "n_V": c["n_V"]}
                                             for c in ps["cells"] if c["coupling"] == min(res["design"]["couplings"])}
                               for ps in res["psets"]}}


# ---------------------------------------------------------------- outputs
ASSUMPTIONS = [
    "One cap: every selection and comparison sample is drawn at 32,768 generated tokens; truncation (finish != stop or "
    "n_tok > cap) is a failure (T), so a T -> C conversion is a gain.",
    "Per-item 32k outcome probabilities: nested Beta (pT_i ~ Beta(mean pT, s), q_i = pC/(pC+pW) ~ Beta(mean, s) "
    "independent) for the priors; empirical-Bayes Dirichlet posterior for --health. The code prior is the 80k health "
    "mix and is optimistic for T at 32k.",
    "H = >= 1 non-C among 4 selection samples (blocks 0-1), disjoint from every comparison sample; V = all 4 C. "
    "Sizes are |H|; |V| = round(|H| (1 - p_H) / p_H); 'natural' = the expected |H| of n_E items.",
    "Layout: zT, zC with ref/2 samples each pooled into one reference; T1 / R-T1 on zT's first cand seeds, C1 / R-C1 "
    "on zC's; on V every adapter and zV share guard_samples seeds. Coupling rho as in rse.lcb.calibrate (0 = "
    "independent, conservative).",
    "Effects are uniform fractions of every item's T (or W) mass moved to C on H (no item heterogeneity of the "
    "effect); harm moves C mass to T on V. Matched randoms are exactly null unless stated; the two candidates share "
    "the reference (positively correlated tests: Bonferroni is conservative).",
    "Bounds: normal approximation of the by-item bootstrap (sd ddof 0); rse.lcb.calibrate.bootstrap_check validates "
    "this approximation against rse.i2.outcomes.compare for the same statistics.",
]


def _pc(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _g(x) -> str:
    return "-" if x is None else f"{x:g}"


def to_markdown(res: dict) -> str:
    d, sm = res["design"], res["summary"]
    L = ["> **MOCK RUN**: fitted on synthetic health samples, not a calibration of the real run.", ""] \
        if res.get("mock") else []
    L += ["# b32 gate calibration (rse.b32.calibrate, fixed 32k budget)", "",
         f"Source: {res['source']}; replicates {res['reps']} per cell; seed {res['seed']}; layout {d['layout']} "
         f"(cand/random/ref); guard samples {d['guard_samples']} (default {d['default_guard_samples']}); couplings "
         f"{d['couplings']}; MC s.e. at 2.5% = {100 * sm['mc_se_at_2.5pct']:.2f} points.", "",
         f"Gate: pass = lower_{100 * d['level_H']:g}(dC_H) > 0 AND lower(dC_H - dC_H random) > 0 AND "
         f"lower_{100 * d['level_V']:g}(dC_V) > {d['guard_margin_points']:g}; reject = upper(dC_H) < "
         f"{d['reject_upper_points']:g}.", "",
         "## Headline", "",
         f"- Run false pass under null (max over cells): {_pc(sm['max_null_run_false_pass'])} (Bonferroni family "
         "size ~ 2 x 2.5% at most).",
         f"- Run pass when the candidate equals its random (random_equivalent, max over g and cells): "
         f"{_pc(sm['max_random_equivalent_run_pass'])}.",
         "- Guard false-fail on null V (max over cells): " + ", ".join(
             f"{g} samples {_pc(x)}" for g, x in sm["max_guard_false_fail"].items()) + ".", ""]
    for ps in res["psets"]:
        rho0 = min(d["couplings"])
        cs = [c for c in ps["cells"] if c["coupling"] == rho0]
        L += [f"## {ps['label']}", "",
              f"pC / pW / pT = {ps['pC']:.3f} / {ps['pW']:.3f} / {ps['pT']:.3f}; n_E {ps['n_E']}; p_H "
              f"{ps['p_H']:.3f} (natural |H| {ps['natural_H']}, |V| {ps['natural_V']})"
              + (f"; precision {ps['precision']:.3g}" if "precision" in ps else "")
              + (f"; fit {ps['fit']}" if ps.get("fit") else "") + (f"; {ps['note']}" if ps.get("note") else ""), "",
              f"### Smallest detectable dC_H at 80% power (points; rho {rho0:g}; interpolated, grid value in brackets)",
              "", "| |H| | |V| | T on H | W on H | gain T->C | gain W->C (max reachable) | null run pass | "
              "random-eq run pass (5/10/15) |", "|---|---|---|---|---|---|---|---|"]
        for c in cs:
            pT, pW = c["power"]["gain_T"], c["power"]["gain_W"]
            re = " / ".join(_pc(x) for x in c["false_pass"]["random_equivalent_run"].values())
            L.append(f"| {c['items']} ({c['n_H']}) | {c['n_V']} | {c['T_H']:.1f} | {c['W_H']:.1f} | "
                     f"{_g(pT['min_gain_interp'])} ({_g(pT['min_gain_grid'])}) | {_g(pW['min_gain_interp'])} "
                     f"({_g(pW['min_gain_grid'])}; {_g(pW['max_reachable_grid_gain'])}) | "
                     f"{_pc(c['false_pass']['null_run'])} | {re} |")
        gs = d["guard_samples"]
        L += ["", f"### Solved-item guard (rho {rho0:g})", "",
              "False-fail = P(lower_95(dC_V) <= -3) with no harm; catch = the same with C -> T harm h on V; "
              f"combined = pass rate of a gain_T({COMBINED_GAIN:g}) candidate with that harm (default guard samples).",
              "", "| |H| | |V| | false-fail " + " / ".join(map(str, gs)) + " | " + " | ".join(
                  f"catch h={h:g} ({' / '.join(map(str, gs))})" for h in HARMS) + " | combined pass h=0 / "
              + " / ".join(f"{h:g}" for h in HARMS) + " |", "|---|---|---|" + "---|" * (len(HARMS) + 1)]
        for c in cs:
            gd = c["guard"]
            ff = " / ".join(_pc(gd["false_fail"].get(str(g))) for g in gs)
            catch = " | ".join(" / ".join(_pc(gd["catch"][f"{h:g}"].get(str(g))) for g in gs) for h in HARMS)
            comb = " / ".join([_pc(gd["combined_pass_no_harm"])] + [_pc(gd["combined_pass"][f"{h:g}"]) for h in HARMS])
            L.append(f"| {c['items']} ({c['n_H']}) | {c['n_V']} | {ff} | {catch} | {comb} |")
        L.append("")
        for c in cs:
            if c["items"] == "natural":
                L += [f"### Scenario verdict rates (natural |H| = {c['n_H']}, rho {rho0:g})", "",
                      "| scenario | realised dC | effect pass | effect reject | effect unresolved | run pass |",
                      "|---|---|---|---|---|---|"]
                for s, row in c["scenarios"].items():
                    L.append(f"| {s} | {row.get('realised_dC', 0):.2f} | {_pc(row['effect']['pass'])} | "
                             f"{_pc(row['effect']['reject'])} | {_pc(row['effect']['unresolved'])} | "
                             f"{_pc(row['run']['pass'])} |")
                L.append("")
        if ps.get("health"):
            L += [f"Health fit: observed |H| {ps['n_H_observed']} of {ps['n_E']}; prior precision "
                  f"{ps['prior']['precision']:.3g}; notes {ps['notes']}", ""]
    L += ["## Modelling assumptions", ""] + [f"- {a}" for a in res["assumptions"]] + [""]
    return "\n".join(L)


def write_outputs(res: dict, out: Path) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(LC._jsonable(res), indent=1))
    (out / "calibration.md").write_text(to_markdown(res))
    return {"json": str(out / "calibration.json"), "md": str(out / "calibration.md")}


def _floats(s: str) -> list:
    return [float(x) for x in str(s).split(",") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/calibrate.py", description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prior", choices=tuple(PRIORS))
    g.add_argument("--health", help="a completed b32 health stage dir (one zero adapter, cap 32,768)")
    ap.add_argument("--ids-file", help="JSON list of the E ids (with --health; default every item)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--rho", default="0", help="shared-seed couplings in [0, 1], comma-separated")
    ap.add_argument("--sizes", default=",".join(map(str, H_SIZES)), help="|H| values")
    ap.add_argument("--guard-samples", default=",".join(map(str, GUARD_SAMPLES)))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    if a.health:
        ids = json.loads(Path(a.ids_file).read_text()) if a.ids_file else None
        src = load_health(a.health, ids=ids)
    else:
        src = a.prior
    res = calibrate(src, h_sizes=[int(x) for x in _floats(a.sizes)], reps=a.reps, rhos=_floats(a.rho),
                    guard_samples=[int(x) for x in _floats(a.guard_samples)], seed=a.seed, log=log)
    paths = write_outputs(res, Path(a.out))
    print(json.dumps({"out": paths, "summary": {k: v for k, v in res["summary"].items() if k != "min_detectable"},
                      "seconds": res["seconds"]}, indent=1, default=str))
    return 0


# ---------------------------------------------------------------- CLI subcommand (rse/b32/cli.py calibrate)
def _cmd(a) -> int:
    from rse.b32 import common as CM
    from rse.b32 import lock as LK
    from rse.i2 import score as SC2
    dom = CM.domain_of(a)
    rd = Path(a.run_dir)
    LK.lock(rd, dom, a.mock)
    P = CM.Paths(rd)
    if a.prior:
        src, what = a.prior, f"prior {a.prior} (--prior)"
    elif (P.health / SC2.COMPLETE).exists():
        SC2.verify_complete(P.health)
        src, what = load_health(P.health, ids=list(dom.ids("E")["ids"])), f"health stage {P.health}"
    else:
        src, what = dom.name, f"prior {dom.name} (no complete health stage)"
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    from rse.b32 import evaluate as EV
    cnt = EV.run_counts(rd)                       # the locked b32_eval_counts once the evaluation locked them
    res = calibrate(src, reps=a.reps, rhos=_floats(a.rho), log=log, counts=cnt)
    res["mock"] = bool(a.mock)
    res["counts"] = cnt
    paths = write_outputs(res, P.calib)
    print(json.dumps({"source": what, "out": paths,
                      "summary": {k: v for k, v in res["summary"].items() if k != "min_detectable"}},
                     indent=1, default=str))
    return 0


def register(sub) -> None:
    from rse.b32 import common as CM
    p = sub.add_parser("calibrate")
    CM.add_common(p, gpu=True)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--prior", choices=tuple(PRIORS), default=None,
                   help="use this prior instead of the run's health stage")
    p.add_argument("--rho", default="0")
    p.set_defaults(func=_cmd)


if __name__ == "__main__":
    raise SystemExit(main())
