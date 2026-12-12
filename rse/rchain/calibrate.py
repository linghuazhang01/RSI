"""CPU calibration of the rchain decision rules (review round 2, items 1 and 9): the NULL REPLAY of the per-generation
acceptance procedure and the POWER of the final's all-items primary comparison. No GPU, no item content.

Item probabilities: from a health record (gens/gNN/diagnosis.json: per screen item C of 4 samples; item i of the
simulated fold gets p_i ~ Beta(C + 0.5, 4 - C + 0.5) of a resampled row) or, before any health record exists, the
locked prior PRIOR_MIX (55% of items p ~ Beta(30, 1), 45% p ~ Beta(1.2, 1.2); mean ~0.76).

Null replay (exactly the gate's event, under no effect): a fold of FOLD_N items; 4 selection samples per item ->
H = items with >= 1 non-C, V = the rest (the frozen split); the shared zero reference zT + zC (8 + 8 samples per H
item) and K candidates of 8 samples per H item and 4 per V item, every candidate drawn from the SAME p_i as the zero
model (a null edit has other weights than the zero adapter, so its samples are independent draws even on the shared
seeds); dC_H = mean over H of (c_i / 8 - r_i / 16); the best of K by point; accepted iff point > 0, the one-sided 80%
by-item bootstrap lower bound > 0 and the V guard (one-sided 90% lower bound of dC_V against zV (4 samples) > -3
points). Reported: the per-generation false-accept rate for K = 3 and 8, the chain-level probability of at least one
false accept in MAX_GENS generations (1 - (1 - r)^5, generations independent), and the 99% bound of the zT - zC point
difference (the A/A noise diagnostic's calibrated bound; rse.rchain.decide uses it).

Power: the minimum detectable effect (two-sided 5% / one-sided 2.5%, power 80%) of dC_all over the final's n items
(8 samples per model per item, independent models): MDE = (z_0.975 + z_0.80) * sqrt(sum_i 2 p_i (1 - p_i) / 8) / n,
in points; item-level effect heterogeneity is ignored (a lower bound of the real MDE). Also the H-only version.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from rse.rchain import config as K

PRIOR_MIX = ((0.55, 30.0, 1.0), (0.45, 1.2, 1.2))
Z975, Z80 = 1.959964, 0.841621


def item_probs(n: int, rng, diagnosis: dict | None = None) -> np.ndarray:
    if diagnosis and diagnosis.get("rows"):
        rows = diagnosis["rows"]
        spi = int(diagnosis.get("samples_per_item") or 4)
        pick = rng.integers(0, len(rows), n)
        c = np.array([int(rows[k]["C"]) for k in pick], dtype=float)
        return rng.beta(c + 0.5, spi - c + 0.5)
    w = np.array([m[0] for m in PRIOR_MIX])
    comp = rng.choice(len(PRIOR_MIX), size=n, p=w / w.sum())
    a = np.array([PRIOR_MIX[k][1] for k in comp])
    b = np.array([PRIOR_MIX[k][2] for k in comp])
    return rng.beta(a, b)


def _lower(d: np.ndarray, idx: np.ndarray, q: float) -> np.ndarray:
    """d: [K, n] per-item differences -> the q-quantile of the bootstrap means per row (points)."""
    return 100.0 * np.quantile(d[:, idx].mean(axis=2), q, axis=1)


def null_replay(n_sims: int = 400, ks=(3, 8), n_fold: int = K.FOLD_N, n_boot: int = 400, seed: int = 7032,
                diagnosis: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    kmax = max(ks)
    acc = {k: 0 for k in ks}
    aa = []
    n_h = []
    for _ in range(int(n_sims)):
        p = item_probs(n_fold, rng, diagnosis)
        sel = rng.binomial(4, p)
        H = np.where(sel < 4)[0]
        V = np.where(sel == 4)[0]
        n_h.append(len(H))
        if len(H) == 0:
            continue
        pH, pV = p[H], p[V]
        zt = rng.binomial(8, pH)
        zc = rng.binomial(8, pH)
        ref = (zt + zc) / 16.0
        aa.append(100.0 * float((zt / 8.0 - zc / 8.0).mean()))
        cand = rng.binomial(8, pH, size=(kmax, len(H))) / 8.0
        dH = cand - ref
        idxH = rng.integers(0, len(H), size=(int(n_boot), len(H)))
        pt = 100.0 * dH.mean(axis=1)
        lo = _lower(dH, idxH, 1 - K.ACCEPT_H_LEVEL)
        if len(V):
            zv = rng.binomial(4, pV) / 4.0
            cv = rng.binomial(4, pV, size=(kmax, len(V))) / 4.0
            idxV = rng.integers(0, len(V), size=(int(n_boot), len(V)))
            loV = _lower(cv - zv, idxV, 1 - K.ACCEPT_V_LEVEL)
            vok = loV > K.ACCEPT_V_MARGIN
        else:
            vok = np.ones(kmax, dtype=bool)
        for k in ks:
            b = int(np.argmax(pt[:k]))
            if pt[b] > 0 and lo[b] > 0 and vok[b]:
                acc[k] += 1
    r = {str(k): round(acc[k] / max(1, int(n_sims)), 4) for k in ks}
    se = {str(k): round(math.sqrt(max(r[str(k)] * (1 - r[str(k)]), 1e-12) / int(n_sims)), 4) for k in ks}
    chain = {str(k): round(1 - (1 - r[str(k)]) ** K.MAX_GENS, 4) for k in ks}
    a = np.abs(np.array(aa)) if aa else np.zeros(1)
    return {"per_generation_false_accept": r, "mc_se": se, "chain_at_least_one_false_accept": chain,
            "max_gens": K.MAX_GENS, "n_sims": int(n_sims), "n_boot": int(n_boot), "mean_n_H": float(np.mean(n_h)),
            "aa_noise_bound_99_points": round(float(np.quantile(a, 0.99)), 3),
            "aa_note": "99% bound of |zT - zC| (8 vs 8 samples per H item, points) under no drift",
            "source": "health record" if diagnosis else "locked prior PRIOR_MIX"}


def power(n_items: int = K.FOLD_N, samples: int = 8, diagnosis: dict | None = None, seed: int = 7033,
          h_share: float | None = None) -> dict:
    rng = np.random.default_rng(seed)
    p = item_probs(int(n_items), rng, diagnosis)
    var = 2.0 * p * (1 - p) / samples
    mde_all = 100.0 * (Z975 + Z80) * math.sqrt(var.sum()) / n_items
    sel = rng.binomial(4, p)
    H = sel < 4
    mde_H = 100.0 * (Z975 + Z80) * math.sqrt(var[H].sum()) / max(1, H.sum())
    return {"n_items": int(n_items), "samples_per_model_per_item": samples,
            "mde_dC_all_points": round(mde_all, 2), "mde_dC_H_points": round(mde_H, 2),
            "n_H_expected": int(H.sum()), "equivalent_dC_H_for_mde_all": round(mde_all * n_items / max(1, H.sum()), 2),
            "note": "one-sided 2.5% test, 80% power, independent models, item-level effect heterogeneity ignored "
                    "(the real MDE is larger); a gain confined to H is diluted by n_H / n on all items",
            "source": "health record" if diagnosis else "locked prior PRIOR_MIX"}


def run(cp, g: int | None = None, n_sims: int = 400, n_boot: int = 400) -> dict:
    diag = None
    src = None
    if g is not None:
        p = Path(cp.gen(int(g)).diagnosis)
        if not p.exists():
            raise SystemExit(f"rse.rchain calibrate: {p} missing")
        diag = json.loads(p.read_text())
        src = str(p)
    out = {"null_replay": null_replay(n_sims=n_sims, n_boot=n_boot, diagnosis=diag),
           "power_final": power(diagnosis=diag), "diagnosis": src,
           "written": time.strftime("%FT%TZ", time.gmtime())}
    if cp is not None:
        Path(cp.root).mkdir(parents=True, exist_ok=True)
        (Path(cp.root) / "calibrate.json").write_text(json.dumps(out, indent=1))
    return out


def _cmd(a) -> int:
    from rse.rchain import cli as CL
    cp = CL.chain_paths(a) if (a.chain_dir or a.g is not None) else None
    r = run(cp, a.g, a.n_sims, a.n_boot)
    print(json.dumps(r, indent=1))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("calibrate", help="CPU null replay of the gate rule + power of the final (no GPU)")
    CL.add_common(p)
    p.add_argument("--g", type=int, default=None, help="take item probabilities from gens/gNN/diagnosis.json")
    p.add_argument("--n-sims", type=int, default=400)
    p.add_argument("--n-boot", type=int, default=400)
    p.set_defaults(func=_cmd)
