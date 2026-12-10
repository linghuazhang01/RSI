"""Step 0 of iter-2 stage 1 (research-plan/iter-2/plan.md §3.1): three offline tools, 0 GPU-hours.

    python -I rse/i2/cli.py step0-calibrate --iter1 X/artifacts/qwen35-9b --out DIR [--reps 2000]
    python -I rse/i2/cli.py step0-audit     --iter0 ITER0/candidate_eval --out DIR      (reads heldout/E_a, E_b)
    python -I rse/i2/cli.py step0-probe     --iter1 X/artifacts/qwen35-9b --out DIR

1. Gate calibration by simulation (calibrate()). Model (stated in the report with its limits):
   - Per item i of E_a + E_b, the base's outcome probabilities at 64k theta_i = (pC, pW, pT) are drawn, in every
     simulation replicate, from the posterior Dirichlet(alpha + n_i): n_i = the C / W / T counts of the 14 iter-0
     zero-adapter samples (7 replicas x 2), alpha = an empirical-Bayes Dirichlet prior (mean = pooled rates, precision
     by maximum likelihood of the Dirichlet-multinomial over the 600 items). Fresh samples are categorical draws from
     theta (samples independent given theta: the 7 old replicas used one seed but diverged, 17 / 300 identical).
   - 120k: no 120k data exists. Of an item's 64k-truncated mass a fraction k stays truncated at 120k, the rest finishes
     correct with the item's finished share q_i = pC / (pC + pW) (x q_scale, a sensitivity) or wrong. k is set per
     replicate so that the base's mean truncation on the confirmation hard set equals the parameter tau.
   - Edits that are NOT capability gains keep every trajectory's eventual answer: 'shorter' rescues a fraction f of the
     eventually-correct long trajectories (T -> C at 64k; at 120k only those the base still truncates move); 'mix' (the
     reviewer's case) does that AND makes as much finished-wrong mass long (W -> T at 64k; at 120k those finish wrong
     again unless still truncated). 'gain' moves a fraction g of the finished-wrong mass of VALID hard items to correct,
     g set so that the mean dC over ALL items of the set (defective items included, they count as 0) is +delta points
     (g is capped at 1); items found defective (gold / problem / format, the step-0 audit) cannot be fixed by any edit.
   - Screening: H_dev = the frozen E_a + E_b hard items minus exclusions, 64k, 3 candidates (one carries the
     scenario's effect, the others null) + 3 null matched randoms x 4 samples, reference 16; the loose rule of plan
     §3.2 (exact B ties broken at random: the implementation breaks them by rel_total, unrelated to the effect);
     confirmation on H_conf = 1,200 (or 2,400) items drawn from the item pool, selected on 2 base samples (>= 1 W),
     rule-detectable defects removed AS DETECTED FROM THOSE 2 SAMPLES (R2 always; R3 only when neither sample is C; R1
     only when a W sample carries the gold in another format, per-item probability from the audit), optionally all
     defects ('reviewed'), at 120k with reference R / finalist F / random M samples; gate G1 of plan §3.3 with the
     normal approximation of the by-item bootstrap (checked against the bootstrap itself in the report).
     H_conf selection, hconf_selection='replica' (default): an H_conf item is a random (item, replica k) pair, selected
     on replica k's 2 ACTUAL samples, and its theta is drawn from the posterior of the OTHER 12 samples (the plan's
     replica rotation; reproduces the empirical H_conf-rule truncation). 'fresh' (revision 1): theta from the posterior
     of all 14, selection on 2 fresh draws; it under-states the truncation of the selected items (the one-precision
     Dirichlet prior forces a negative W-T correlation that the data do not have).
   - tau: k is set per replicate so that the base's mean 120k truncation on the drawn H_conf equals tau; k is capped
     at 1, so when tau exceeds that draw's 64k truncation the realised T_ref is below tau: every row records the
     realised mean ('tau_real').
   - Power is reported three ways: the screening selection probability (the effect candidate is the finalist), the
     CONDITIONAL confirmation power (G1 pass given that it is), and the end-to-end pass rate (their product).
   Limits: theta of the confirmation pool comes from the 600 used items (H_conf will be new items of the same pool);
   the 120k behaviour is a parameter, not data; the effect models are idealised (uniform per-item fractions);
   between-replica (batch) effects are ignored beyond what the 14 samples contain; H_dev's theta is the posterior of the
   same 14 samples that selected it (no held-out samples exist), so its W share is slightly optimistic.
2. Grading audit list (audit()): hard items (>= 1 W among the 14 samples) whose finished samples are all wrong.
3. Probe simulation (probe()): choosing among existing candidates by a 53-item x 1-sample readout.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rse.i2 import config as K
from rse.i2 import outcomes as O

Z = 1.6448536269514722                      # one-sided 95% normal quantile


# ---------------------------------------------------------------- iter-1 data
def zero_records(root: Path, stage: str) -> list:
    sub = {"E_b": "main/score", "E_a": "hist/score"}[stage]
    return [O.Records.from_job_dirs(f"iter0:{stage}", f"zero_r{k}", [Path(root) / sub / "reference" / "gen" / f"zero_r{k}"])
            for k in range(7)]


def pooled(recs: list, model: str = "ref") -> O.Records:
    p = recs[0]
    for r in recs[1:]:
        p = p.merged(r, model)
    return p


def candidate_records(root: Path, stage: str) -> dict:
    sub = {"E_b": "main/score", "E_a": "hist/score"}[stage]
    cj = json.loads((Path(root) / sub / "candidates.json").read_text())
    out = {}
    for r in cj["rows"]:
        if r.get("usable"):
            out[r["name"]] = O.Records.from_job_dirs(f"iter1:{stage}", r["name"], [Path(root) / sub / "gen" / r["name"]])
    return out


# ---------------------------------------------------------------- Dirichlet prior
def fit_dirichlet(counts: np.ndarray, grid=None) -> dict:
    """Empirical-Bayes prior: mean m = pooled rates, precision s by maximum Dirichlet-multinomial likelihood."""
    m = counts.sum(0) / counts.sum()
    grid = grid if grid is not None else np.exp(np.linspace(math.log(0.05), math.log(200), 300))
    N = counts.sum(1)
    best = None
    for s in grid:
        a = s * m
        ll = sum(math.lgamma(s) - math.lgamma(n + s) + sum(math.lgamma(c + ak) - math.lgamma(ak) for c, ak in zip(row, a))
                 for row, n in zip(counts, N))
        if best is None or ll > best[1]:
            best = (float(s), ll)
    return {"mean": m.tolist(), "precision": best[0], "alpha": (best[0] * m).tolist(), "loglik": best[1]}


# ---------------------------------------------------------------- simulation helpers
def draw_outcomes(rng, theta: np.ndarray, n: int) -> np.ndarray:
    """[items, n] categorical draws (0 = C, 1 = W, 2 = T) from theta [items, 3]."""
    u = rng.random((theta.shape[0], n))
    c = np.cumsum(theta, axis=1)
    return (u[..., None] > c[:, None, :2]).sum(-1)


def rates_of(o: np.ndarray) -> np.ndarray:
    return np.stack([(o == k).mean(1) for k in range(3)], axis=1)


def to120(theta: np.ndarray, k: float, q: np.ndarray) -> np.ndarray:
    pC, pW, pT = theta.T
    rel = (1 - k) * pT
    return np.stack([pC + rel * q, pW + rel * (1 - q), k * pT], axis=1)


def apply_effect(theta64: np.ndarray, valid: np.ndarray, q: np.ndarray, k: float | None, kind: str, size: float):
    """Candidate theta at 64k (k None) or at 120k (k given) under the scenario (module doc)."""
    pC, pW, pT = theta64.T.copy()
    base = theta64 if k is None else to120(theta64, k, q)
    c = base.copy()
    if kind == "null":
        return c
    if kind == "shorter":
        a = size * q * pT                                   # eventually-correct long mass rescued
        mv = a if k is None else a * k
        c[:, 0] += mv
        c[:, 2] -= mv
        return c
    if kind == "mix":
        a = size * q * pT
        b = np.minimum(a, pW)
        if k is None:
            c[:, 0] += a
            c[:, 2] += b - a
            c[:, 1] -= b
        else:
            c[:, 0] += a * k
            c[:, 1] -= b * k
            c[:, 2] += b * k - a * k
        return c
    if kind == "gain":
        wv = pW * valid
        g = min(1.0, (size / 100.0) / max(float(wv.mean()), 1e-9))
        c[:, 0] += g * wv
        c[:, 1] -= g * wv
        return c
    raise ValueError(kind)


def _dirichlet(rng, a: np.ndarray) -> np.ndarray:
    g = rng.gamma(a)
    return g / g.sum(axis=1, keepdims=True)


def bound(x: np.ndarray, side: str, z: float = Z) -> float:
    """Normal-approximation one-sided bound of the mean (z = the one-sided quantile; default 95%)."""
    m = float(x.mean())
    se = float(x.std()) / math.sqrt(len(x))
    return m - z * se if side == "lo" else m + z * se


def screen_rule(ref: np.ndarray, cands: list, rands: list, trunc_max: float = K.SCREEN_TRUNC_MAX_POINTS,
                rng=None) -> dict:
    """Plan §3.2 loose rule on rate arrays [items, 3]: eligible = B > 0, B > B(matched random), dT <= +2 points;
    finalist = highest B. Exact ties: at random when rng is given (the simulation: the implementation's tie-break by
    rel_total is unrelated to which candidate carries the effect), else the first in order. Returns
    {B, dT, eligible, finalist}."""
    out = {"B": [], "dT": [], "B_rand": [], "eligible": []}
    for c, r in zip(cands, rands):
        d = (c - ref).mean(0) * 100
        dr = (r - ref).mean(0) * 100
        B, Br = min(d[0], -d[1]), min(dr[0], -dr[1])
        out["B"].append(B)
        out["B_rand"].append(Br)
        out["dT"].append(d[2])
        out["eligible"].append(bool(B > 0 and B > Br and d[2] <= trunc_max))
    el = [i for i, e in enumerate(out["eligible"]) if e]
    if not el:
        out["finalist"] = None
    else:
        top = max(out["B"][i] for i in el)
        tied = [i for i in el if abs(out["B"][i] - top) <= 1e-9]
        out["finalist"] = int(tied[int(rng.integers(len(tied)))]) if (rng is not None and len(tied) > 1) else tied[0]
    return out


def gate(ref: np.ndarray, fin: np.ndarray, rnd: np.ndarray, margin: float) -> dict:
    """G1 (plan §3.3) on per-item rate arrays at 120k; normal approximation of the one-sided 95% bounds
    (gate_bounds + verdict)."""
    b = gate_bounds(ref, fin, rnd)
    return {"verdict": verdict(b, margin), **b}


# ---------------------------------------------------------------- calibration
SCENARIOS = {"null": ("null", 0.0), "shorter": ("shorter", 0.5), "shorter_all": ("shorter", 1.0),
             "mix": ("mix", 0.6), "gain+4": ("gain", 4.0), "gain+8": ("gain", 8.0), "gain+12": ("gain", 12.0),
             "gain+16": ("gain", 16.0), "gain+20": ("gain", 20.0)}
FALSE_PASS_SCENARIOS = ("null", "shorter", "shorter_all", "mix")
CONFIGS = {   # name: (H_conf draw size, ref, finalist, random). 2,400 draws exceed the 2,224 unused items (and leave
    # none for stage 2's H_test): those rows show what more items would buy, they are not runnable as such
    "plan_16/8/8": (1200, 16, 8, 8), "24/12/12": (1200, 24, 12, 12), "32/16/16": (1200, 32, 16, 16),
    "48/24/24": (1200, 48, 24, 24), "2xitems_16/8/8": (2400, 16, 8, 8), "2xitems_32/16/16": (2400, 32, 16, 16)}
MARGINS = (1.0, 2.0, 3.0, 4.0, 5.0)
TAUS = (0.02, 0.03, 0.05, 0.07, 0.09, 0.12)   # 0.15 dropped: above the H_conf 64k truncation in many draws (k cap)
PLANNED_CONF_TRAJECTORIES = 3360          # plan §3.5: ~105 items x (16 + 8 + 8)
THRESHOLD_TAUS = (0.03, 0.05, 0.07, 0.09)
THRESHOLD_CONFIGS = ("plan_16/8/8", "2xitems_16/8/8")
GAIN_GRID = tuple(float(g) for g in range(2, 41))
HCONF_SELECTION = "replica"


def _extrapolate(ss: list, n: int) -> dict:
    """Truncation fractions of samples ss at 32k / 48k / 64k (prefixes of the same trajectories) and the 120k
    projections with a constant hazard in log-length (keys S* are truncation fractions, kept from revision 1)."""
    def trunc(cap):
        return sum(1 for s in ss if not (s["finish"] == "stop" and int(s["n_tok"]) <= cap)) / max(len(ss), 1)
    s32, s48, s64 = trunc(32768), trunc(49152), trunc(65536)
    e1 = s64 * (s64 / s32) ** (math.log(K.CAP_120K / 65536) / math.log(2)) if s32 > 0 else 0.0
    e2 = s64 * (s64 / s48) ** (math.log(K.CAP_120K / 65536) / math.log(65536 / 49152)) if s48 > 0 else 0.0
    return {"items": n, "samples": len(ss), "S32": round(s32, 4), "S48": round(s48, 4), "S64": round(s64, 4),
            "S120_from_32_64": round(e1, 4), "S120_from_48_64": round(e2, 4)}


def tau_extrapolation(root: Path) -> dict:
    """A data-informed (optimistic) guess of the base's 120k truncation rate, per population (plan §2.3: the three
    populations are reported separately, never converted):
      <st>_all        every item, its 14 samples;
      <st>_hdev_rule  H_dev's rule: >= 1 W among the 14 samples, truncation measured on the SAME 14 (revision 1's
                      'hard' row);
      <st>_hconf_rule H_conf's rule: each replica's 2 samples select (>= 1 W), truncation is measured on that item's
                      other 12 samples; pooled over the 7 replicas ('items' = selected item-replica pairs);
      all_hconf_rule  the same over E_a + E_b.
    Extrapolated to 122,880 with a constant hazard in log-length. Optimistic: never-finishing (looping) trajectories
    have zero hazard, so the true rate is higher."""
    out = {}
    all_ss, all_pairs = [], 0
    for st in ("E_a", "E_b"):
        recs = zero_records(root, st)
        p = pooled(recs)
        ids = sorted(p.samples)
        c = p.counts(ids, K.CAP_64K)
        for name, ii in (("all", ids), ("hdev_rule", [i for n, i in enumerate(ids) if c[n, 1] >= 1])):
            out[f"{st}_{name}"] = _extrapolate([s for i in ii for _, s in p.samples[i]], len(ii))
        ss, pairs = [], 0
        for k, r in enumerate(recs):
            ck = r.counts(ids, K.CAP_64K)
            for n, i in enumerate(ids):
                if ck[n, 1] >= 1:
                    pairs += 1
                    ss += [s for kk, r2 in enumerate(recs) if kk != k for _, s in r2.samples[i]]
        out[f"{st}_hconf_rule"] = _extrapolate(ss, pairs)
        all_ss += ss
        all_pairs += pairs
    out["all_hconf_rule"] = _extrapolate(all_ss, all_pairs)
    return out


def rule_spec_from_audit(rows: list) -> dict:
    """{id: {'rules': [...], 'p_w': share of the item's finished (all wrong) samples whose boxed answer normalises to
    the gold}} for the audit rows that a rule caught (step0 audit_rows): the input of calibrate(rule_ids=...)."""
    from rse.i2 import exclusions as X
    out = {}
    for r in rows:
        if not r.get("rules"):
            continue
        g = X.norm_answer(str(r["gold"]))
        hit = sum(n for a, n in r["answers"] if a != "<no boxed answer>" and g and X.norm_answer(a) == g)
        out[r["id"]] = {"rules": list(r["rules"]), "p_w": hit / r["n_finished"] if r["n_finished"] else 0.0}
    return out


def pool_data(root: Path, reviewed: dict | None = None, rule_ids=()) -> dict:
    """The 600 E_a + E_b items: counts of the 14 samples (and per replica), the H_dev index set (>= 1 W, minus
    exclusions), defect flags (reviewed exclusions) and the rule-detectable subset. rule_ids: a list of ids (detected
    whenever selected, revision 1) or rule_spec_from_audit()'s dict (detected from the 2 selection samples)."""
    from rse.i2 import exclusions as X
    ids, cnt, rep, hard = [], [], [], []
    for st in ("E_a", "E_b"):
        recs = zero_records(root, st)
        p = pooled(recs)
        ii = sorted(p.samples)
        c = p.counts(ii, K.CAP_64K)
        ids += ii
        cnt.append(c)
        rep.append(np.stack([r.counts(ii, K.CAP_64K) for r in recs], axis=1))
        hard += [i for n, i in enumerate(ii) if c[n, 1] >= 1]
    cnt = np.concatenate(cnt)
    rev = reviewed if reviewed is not None else X.load_reviewed()
    bad = {it["id"] for it in rev["items"] if it["judgement"] in X.EXCLUDE_JUDGEMENTS}
    spec = dict(rule_ids) if isinstance(rule_ids, dict) else {i: {"rules": ["always"], "p_w": 1.0} for i in rule_ids}
    pos = {i: n for n, i in enumerate(ids)}
    hdev = [pos[i] for i in hard if i not in bad and i not in spec]

    def has(rule):
        return np.array([any(x.startswith(rule) for x in spec.get(i, {}).get("rules", ())) for i in ids])
    return {"ids": ids, "counts": cnt, "rep": np.concatenate(rep), "hdev": np.array(hdev), "n_hard": len(hard),
            "broken": np.array([i in bad for i in ids]), "rule": np.array([i in spec for i in ids]),
            "r_always": has("always") | has("R2"), "r1": has("R1"), "r3": has("R3"),
            "p_w": np.array([float(spec.get(i, {}).get("p_w", 0.0)) for i in ids])}


def detected(rng, pd: dict, idx: np.ndarray, selc: np.ndarray) -> np.ndarray:
    """Which drawn items the rules catch from their 2 selection samples (selc = [n, 3] C / W / T counts): R2 always
    (gold only), R3 only if no selection sample is C, R1 only if a W sample carries the gold in another format
    (each W sample does with the item's audited share p_w)."""
    d = pd["r_always"][idx].copy()
    d |= pd["r3"][idx] & (selc[:, 0] == 0)
    p1 = 1.0 - (1.0 - pd["p_w"][idx]) ** selc[:, 1]
    d |= pd["r1"][idx] & (rng.random(len(idx)) < p1)
    return d


def hconf_draw(rng, pd: dict, alpha: np.ndarray, n: int, mode: str = HCONF_SELECTION) -> dict:
    """n candidate H_conf items drawn with replacement from the pool (module doc: 'replica' or 'fresh')."""
    idx = rng.integers(0, len(pd["ids"]), size=n)
    kk = None
    if mode == "replica":
        kk = rng.integers(0, pd["rep"].shape[1], size=n)
        selc = pd["rep"][idx, kk]
        th = _dirichlet(rng, alpha[None, :] + pd["counts"][idx] - selc)
    elif mode == "fresh":
        th = _dirichlet(rng, alpha[None, :] + pd["counts"][idx])
        o = draw_outcomes(rng, th, K.HCONF_BASE_SAMPLES)
        selc = np.stack([(o == k).sum(1) for k in range(3)], axis=1).astype(float)
    else:
        raise ValueError(mode)
    return {"idx": idx, "replica": kk, "selection_counts": selc, "theta": th, "hard": selc[:, 1] >= 1,
            "detected": detected(rng, pd, idx, selc), "valid": ~pd["broken"][idx]}


def gate_bounds(ref: np.ndarray, fin: np.ndarray, rnd: np.ndarray, z: float = Z) -> dict:
    """G1 bounds (normal approximation) on per-item rate arrays; z = the one-sided quantile (default 95%; 1.96 for
    97.5%)."""
    P = 100.0
    dC = (fin[:, 0] - ref[:, 0]) * P
    Li = dC - ref[:, 2] * P
    dT = (fin[:, 2] - ref[:, 2]) * P
    vr = (fin[:, 0] - rnd[:, 0]) * P
    return {"L_lo": bound(Li, "lo", z), "vr_lo": bound(vr, "lo", z), "ni_hi": bound(dT, "hi", z),
            "dC_hi": bound(dC, "hi", z),
            "L": float(Li.mean()), "dC": float(dC.mean())}


def verdict(b: dict, margin: float) -> str:
    """G1 (plan §3.3) precedence: pass, then reject, else unresolved."""
    if b["L_lo"] > 0 and b["vr_lo"] > 0 and b["ni_hi"] <= margin:
        return "pass"
    if b["dC_hi"] < K.REJECT_UPPER_POINTS:
        return "reject"
    return "unresolved"


def _rates_u(th: np.ndarray, u: np.ndarray, n: int) -> np.ndarray:
    cc = np.cumsum(th, axis=1)
    return rates_of((u[:, :n, None] > cc[:, None, :2]).sum(-1))


def calibrate(root: Path, reps: int = 2000, seed: int = 20261210, configs=CONFIGS, margins=MARGINS, taus=TAUS,
              scenarios=SCENARIOS, q_scale: float = 1.0, reviewed_hconf: bool = False, reviewed: dict | None = None,
              rule_ids=(), log=None, hconf_selection: str = HCONF_SELECTION) -> dict:
    pd = pool_data(root, reviewed, rule_ids)
    prior = fit_dirichlet(pd["counts"])
    alpha = np.array(prior["alpha"])
    post = alpha[None, :] + pd["counts"]
    rng = np.random.default_rng(seed)
    nmax_draw = max(c[0] for c in configs.values())
    smax = {k: max(c[i] for c in configs.values()) for i, k in ((1, "ref"), (2, "fin"), (3, "rnd"))}
    keys = [(s, t, c, m) for s in scenarios for t in taus for c in configs for m in margins]
    fields = ("pass", "reject", "unresolved", "no_finalist", "finalist_effect", "pass_effect")
    tally = {k: dict.fromkeys(fields, 0) for k in keys}
    screen_t = {s: {"no_finalist": 0, "effect_chosen": 0} for s in scenarios}
    hconf_n = {c: [] for c in configs}
    comp = {c: {"T64": [], "broken_share": [], "W_valid_points": []} for c in configs}
    kvals = {t: [] for t in taus}
    tau_real = {(t, c): [] for t in taus for c in configs}
    hdev = pd["hdev"]
    c0name = next(iter(configs))
    for rep in range(reps):
        theta = _dirichlet(rng, post)
        q = np.clip(theta[:, 0] / np.maximum(theta[:, 0] + theta[:, 1], 1e-9) * q_scale, 0, 1)
        # screening draws (base parts shared by every scenario)
        th_d = theta[hdev]
        valid_d = np.ones(len(hdev))
        ref_d = rates_of(draw_outcomes(rng, th_d, K.SCREEN_ZERO_ADAPTERS * K.SCREEN_ZERO_SAMPLES))
        rnd_d = [rates_of(draw_outcomes(rng, th_d, K.SCREEN_SAMPLES)) for _ in range(3)]
        nul_d = [rates_of(draw_outcomes(rng, th_d, K.SCREEN_SAMPLES)) for _ in range(2)]
        # H_conf draw (nested: the first n of nmax_draw)
        hc = hconf_draw(rng, pd, alpha, nmax_draw, hconf_selection)
        th_c = hc["theta"]
        hardm = hc["hard"] & ~hc["detected"]
        if reviewed_hconf:
            hardm &= hc["valid"]
        u_ref = rng.random((nmax_draw, smax["ref"]))
        u_fin = rng.random((nmax_draw, smax["fin"]))
        u_rnd = rng.random((nmax_draw, smax["rnd"]))
        q_c = np.clip(th_c[:, 0] / np.maximum(th_c[:, 0] + th_c[:, 1], 1e-9) * q_scale, 0, 1)
        valid_c = hc["valid"].astype(float)
        sel_of = {}
        for cname, (ndraw, R, F, M) in configs.items():
            m_ = hardm.copy()
            m_[ndraw:] = False
            si = np.where(m_)[0]
            sel_of[cname] = si
            hconf_n[cname].append(len(si))
            comp[cname]["T64"].append(float(th_c[si, 2].mean()))
            comp[cname]["broken_share"].append(float(1 - valid_c[si].mean()))
            comp[cname]["W_valid_points"].append(float((th_c[si, 1] * valid_c[si]).mean() * 100))
        base = {}                                   # (tau, config) -> (k, base120, ref_r, rnd_r): shared by scenarios
        for cname, (ndraw, R, F, M) in configs.items():
            si = sel_of[cname]
            for tau in taus:
                thc = th_c[si]
                k = min(1.0, tau / max(float(thc[:, 2].mean()), 1e-9))
                if cname == c0name:
                    kvals[tau].append(k)
                b120 = to120(thc, k, q_c[si])
                tau_real[(tau, cname)].append(float(b120[:, 2].mean()))
                base[(tau, cname)] = (k, b120, _rates_u(b120, u_ref[si], R), _rates_u(b120, u_rnd[si], M))
        for sname, (kind, size) in scenarios.items():
            eff_d = apply_effect(th_d, valid_d, q[hdev], None, kind, size)
            cd = rates_of(draw_outcomes(rng, eff_d, K.SCREEN_SAMPLES))
            fz = screen_rule(ref_d, [cd] + nul_d, rnd_d, rng=rng)["finalist"]
            screen_t[sname]["no_finalist"] += fz is None
            screen_t[sname]["effect_chosen"] += fz == 0
            for cname, (ndraw, R, F, M) in configs.items():
                si = sel_of[cname]
                for tau in taus:
                    t_all = [tally[(sname, tau, cname, mg)] for mg in margins]
                    if fz is None:
                        for t in t_all:
                            t["no_finalist"] += 1
                        continue
                    k, b120, ref_r, rnd_r = base[(tau, cname)]
                    cand = apply_effect(th_c[si], valid_c[si], q_c[si], k, kind, size) if fz == 0 else b120
                    gb = gate_bounds(ref_r, _rates_u(cand, u_fin[si], F), rnd_r)
                    for mg, t in zip(margins, t_all):
                        v = verdict(gb, mg)
                        t[v] += 1
                        t["finalist_effect"] += fz == 0
                        t["pass_effect"] += (fz == 0 and v == "pass")
        if log and (rep + 1) % max(1, reps // 10) == 0:
            log(f"step0 calibrate: {rep + 1}/{reps}")
    res = []
    for (s, t, c, m), v in tally.items():
        row = {"scenario": s, "tau": t, "config": c, "margin": m, **{k: v[k] / reps for k in fields},
               "trajectories": float(np.mean(hconf_n[c])) * sum(configs[c][1:]),
               "tau_real": float(np.mean(tau_real[(t, c)]))}
        row["screen_select"] = row["finalist_effect"]
        row["conditional_power"] = (v["pass_effect"] / v["finalist_effect"]) if v["finalist_effect"] else None
        res.append(row)
    return {"prior": prior, "n_items": len(pd["ids"]), "n_hard_dev": int(pd["n_hard"]), "n_hdev": int(len(hdev)),
            "n_broken": int(pd["broken"].sum()), "n_rule": int(pd["rule"].sum()), "reps": reps, "seed": seed,
            "q_scale": q_scale, "reviewed_hconf": reviewed_hconf, "hconf_selection": hconf_selection,
            "hconf_size": {c: {"mean": float(np.mean(v)), "p5": float(np.percentile(v, 5)),
                               "p95": float(np.percentile(v, 95))} for c, v in hconf_n.items()},
            "hconf_base_T64": float(np.mean(comp[c0name]["T64"])),
            "hconf_composition": {c: {k: float(np.mean(x)) for k, x in v.items()} for c, v in comp.items()},
            "gain_realised": {s: {c: float(np.mean(np.minimum(sz, comp[c]["W_valid_points"]))) for c in configs}
                              for s, (kd, sz) in scenarios.items() if kd == "gain"},
            "k": {str(t): float(np.mean(v)) for t, v in kvals.items()},
            "screening": {s: {k: v[k] / reps for k in v} for s, v in screen_t.items()},
            "configs": {c: list(v) for c, v in configs.items()}, "rows": res}


def recommend(cal: dict, power_at: str = "gain+8", min_power: float = 0.80, max_false: float = 0.05,
              taus=None, criterion: str = "conditional") -> dict:
    """Smallest-trajectory (config, margin) whose power at `power_at` is >= min_power with pass <= max_false in every
    non-gain scenario, separately per tau. criterion 'conditional': the G1 pass rate given that screening chose the
    effect candidate (the confirmation stage's own power); 'end_to_end': the unconditional pass rate (capped by the
    screening selection probability). Every entry carries all three numbers."""
    rows = cal["rows"]
    taus = taus or sorted({r["tau"] for r in rows})
    out = {}
    for t in taus:
        ok = []
        for c in cal["configs"]:
            for m in sorted({r["margin"] for r in rows}):
                sel = {r["scenario"]: r for r in rows if r["tau"] == t and r["config"] == c and r["margin"] == m}
                fp = max(sel[s]["pass"] for s in FALSE_PASS_SCENARIOS if s in sel)
                r = sel[power_at]
                cond = r.get("conditional_power")
                cond = cond if cond is not None else 0.0
                pw = cond if criterion == "conditional" else r["pass"]
                ok.append({"config": c, "margin": m, "power": pw, "conditional_power": cond, "end_to_end": r["pass"],
                           "screen_select": r.get("screen_select", r["finalist_effect"]), "false_pass": fp,
                           "tau_real": r.get("tau_real"), "trajectories": r["trajectories"],
                           "meets": pw >= min_power and fp <= max_false})
        good = sorted([x for x in ok if x["meets"]], key=lambda x: (x["trajectories"], x["margin"]))
        best_power = max(ok, key=lambda x: (x["power"] if x["false_pass"] <= max_false else -1))
        out[str(t)] = {"criterion": criterion, "best": good[0] if good else None,
                       "best_power_within_false_limit": best_power, "all": ok}
    return out


def gain_threshold(root: Path, reps: int = 1000, seed: int = 20261212, taus=THRESHOLD_TAUS,
                   configs=THRESHOLD_CONFIGS, margin: float = 3.0, gains=GAIN_GRID, min_power: float = 0.80,
                   reviewed: dict | None = None, rule_ids=(), hconf_selection: str = HCONF_SELECTION,
                   q_scale: float = 1.0, reviewed_hconf: bool = False) -> dict:
    """Conditional confirmation power (the effect candidate IS the finalist) of a 'gain' edit as a function of its
    size delta (mean dC over all H_conf items, points), per tau and configuration, with common random numbers across
    gains; the smallest grid gain with power >= min_power and its linear interpolation. Also what a gain means
    elsewhere: g = the fraction of the valid finished-wrong mass fixed; 'pool_equiv_uniform' = the same fraction g
    fixed on every valid item of the 600-item pool (points on the full set); 'pool_equiv_hconf_only' = only the
    H_conf items gain (delta x H_conf share of the 1,200 drawn). delta cannot exceed the draw's valid W mass (g <= 1):
    'realised_delta' is the mean realised gain per grid point (the power already includes the capped draws); a
    threshold above the 5th percentile of that maximum is flagged 'near_cap'. reviewed_hconf: every defective item is removed
    from H_conf (a complete pre-confirmation review), not only the rule-detected ones."""
    pd = pool_data(root, reviewed, rule_ids)
    alpha = np.array(fit_dirichlet(pd["counts"])["alpha"])
    rng = np.random.default_rng(seed)
    cf = {c: CONFIGS[c] for c in configs}
    nmax = max(v[0] for v in cf.values())
    smax = [max(v[i] for v in cf.values()) for i in (1, 2, 3)]
    passes = {(t, c): np.zeros(len(gains)) for t in taus for c in cf}
    garr = np.array(gains, dtype=float)
    wv, share, pool_w, broken = {c: [] for c in cf}, {c: [] for c in cf}, [], {c: [] for c in cf}
    for _ in range(reps):
        hc = hconf_draw(rng, pd, alpha, nmax, hconf_selection)
        th_c = hc["theta"]
        hardm = hc["hard"] & ~hc["detected"]
        if reviewed_hconf:
            hardm &= hc["valid"]
        valid_c = hc["valid"].astype(float)
        q_c = np.clip(th_c[:, 0] / np.maximum(th_c[:, 0] + th_c[:, 1], 1e-9) * q_scale, 0, 1)
        u = [rng.random((nmax, s)) for s in smax]
        theta_pool = _dirichlet(rng, alpha[None, :] + pd["counts"])
        pool_w.append(float((theta_pool[:, 1] * (~pd["broken"])).mean() * 100))
        for c, (ndraw, R, F, M) in cf.items():
            m_ = hardm.copy()
            m_[ndraw:] = False
            si = np.where(m_)[0]
            thc = th_c[si]
            wv[c].append(float((thc[:, 1] * valid_c[si]).mean() * 100))
            share[c].append(len(si) / ndraw)
            broken[c].append(float(1 - valid_c[si].mean()))
            for t in taus:
                k = min(1.0, t / max(float(thc[:, 2].mean()), 1e-9))
                b120 = to120(thc, k, q_c[si])
                ref_r, rnd_r = _rates_u(b120, u[0][si], R), _rates_u(b120, u[2][si], M)
                for gi, g in enumerate(gains):
                    cand = apply_effect(thc, valid_c[si], q_c[si], k, "gain", g)
                    passes[(t, c)][gi] += verdict(gate_bounds(ref_r, _rates_u(cand, u[1][si], F), rnd_r), margin) == "pass"
    out = {"reps": reps, "seed": seed, "margin": margin, "min_power": min_power, "gains": list(gains),
           "hconf_selection": hconf_selection, "reviewed_hconf": reviewed_hconf,
           "pool_W_valid_points": float(np.mean(pool_w)), "rows": []}
    for c in cf:
        w = np.array(wv[c])
        out[c] = {"hconf_W_valid_points": float(w.mean()), "hconf_share": float(np.mean(share[c])),
                  "hconf_broken_share": float(np.mean(broken[c])),
                  "realised_delta": [round(float(np.minimum(g, w).mean()), 3) for g in garr],
                  "max_delta_p5": float(np.percentile(w, 5))}
    for (t, c), p in passes.items():
        pw = p / reps
        hit = np.where(pw >= min_power)[0]
        g_min = gains[hit[0]] if len(hit) else None
        g_int = None
        if len(hit):
            i = hit[0]
            g_int = gains[i] if i == 0 else float(gains[i - 1] + (min_power - pw[i - 1]) / max(pw[i] - pw[i - 1], 1e-9)
                                                   * (gains[i] - gains[i - 1]))
        rd = out[c]["realised_delta"]
        near_cap = bool(g_int is not None and g_int > out[c]["max_delta_p5"])   # some draws cannot give that much
        r_int = float(np.interp(g_int, garr, rd)) if g_int is not None else None
        frac = (g_int / out[c]["hconf_W_valid_points"]) if g_int is not None else None
        out["rows"].append({"tau": t, "config": c, "power": [round(float(x), 4) for x in pw], "realised_delta": rd,
                            "min_gain_grid": g_min, "min_gain_interp": g_int, "realised_at_threshold": r_int,
                            "near_cap": near_cap, "g_fraction_of_valid_W": frac,
                            "pool_equiv_uniform": frac * out["pool_W_valid_points"] if frac is not None else None,
                            "pool_equiv_hconf_only": g_int * out[c]["hconf_share"] if g_int is not None else None})
    return out


def hconf_t64_check(root: Path, reps: int = 400, seed: int = 5, rule_ids=(), te: dict | None = None) -> dict:
    """The base's mean 64k truncation on H_conf-rule items: empirical (tau_extrapolation's all_hconf_rule: 2 samples
    of one replica select, the other 12 measure) against the simulation's H_conf draw in each mode, with and without
    the rule removal (calibrate() uses 'replica' with removal)."""
    pd = pool_data(root, None, rule_ids)
    alpha = np.array(fit_dirichlet(pd["counts"])["alpha"])
    rng = np.random.default_rng(seed)
    out = {"empirical_hconf_rule": (te or tau_extrapolation(root))["all_hconf_rule"]["S64"]}
    for mode in ("replica", "fresh"):
        a, b, share = [], [], []
        for _ in range(reps):
            hc = hconf_draw(rng, pd, alpha, K.HCONF_N, mode)
            th = hc["theta"]
            a.append(float(th[hc["hard"], 2].mean()))
            b.append(float(th[hc["hard"] & ~hc["detected"], 2].mean()))
            share.append(float(hc["hard"].mean()))
        out[mode] = {"T64_no_rule_removal": float(np.mean(a)), "T64_after_rule_removal": float(np.mean(b)),
                     "selected_share": float(np.mean(share))}
    return out


def bootstrap_check(seed: int = 7, n: int = 200, n_items: int = 90, n_boot: int = 2000, root: Path | None = None,
                    tau: float = 0.07, margin: float = 3.0) -> dict:
    """The normal approximation of the G1 bounds against the percentile bootstrap (one shared by-item resample, as
    rse.i2.outcomes.compare) on every G1 condition (L lower, vs-random lower, NI upper, dC upper) and the verdict.
    root None: synthetic Dirichlet(3, 1.5, 1) items, 16 / 8 / 8 at 64k (revision 1). root given: H_conf-like items
    (hconf_draw, plan configuration 16 / 8 / 8 at 120k with base truncation tau), the finalist alternating between a
    null edit and a gain+8 edit (both near a G1 boundary)."""
    rng = np.random.default_rng(seed)
    if root is not None:
        pd = pool_data(root)
        alpha = np.array(fit_dirichlet(pd["counts"])["alpha"])
    names = ("L_lo", "vr_lo", "ni_hi", "dC_hi")
    agree = dict.fromkeys(names + ("verdict",), 0)
    diffs = {k: [] for k in names}
    sizes = []
    P = 100.0
    for rep in range(n):
        if root is None:
            th = rng.dirichlet([3, 1.5, 1], size=n_items)
            ref, fin, rnd = (rates_of(draw_outcomes(rng, th, s)) for s in (16, 8, 8))
        else:
            hc = hconf_draw(rng, pd, alpha, K.HCONF_N)
            si = np.where(hc["hard"] & ~hc["detected"])[0]
            th = hc["theta"][si]
            q = th[:, 0] / np.maximum(th[:, 0] + th[:, 1], 1e-9)
            k = min(1.0, tau / max(float(th[:, 2].mean()), 1e-9))
            b120 = to120(th, k, q)
            fth = apply_effect(th, hc["valid"][si].astype(float), q, k, "gain", 8.0) if rep % 2 else b120
            ref, fin, rnd = rates_of(draw_outcomes(rng, b120, 16)), rates_of(draw_outcomes(rng, fth, 8)), \
                rates_of(draw_outcomes(rng, b120, 8))
        sizes.append(len(ref))
        g = gate_bounds(ref, fin, rnd)
        idx = O.item_index(len(ref), n_boot, int(rng.integers(1 << 30)))
        dC = (fin[:, 0] - ref[:, 0]) * P
        per = {"L_lo": dC - ref[:, 2] * P, "vr_lo": (fin[:, 0] - rnd[:, 0]) * P, "ni_hi": (fin[:, 2] - ref[:, 2]) * P,
               "dC_hi": dC}
        b = {k: float(np.quantile(per[k][idx].mean(1), 0.05 if k.endswith("lo") else 0.95)) for k in names}
        b["L"], b["dC"] = g["L"], g["dC"]
        for k, thr in (("L_lo", 0.0), ("vr_lo", 0.0), ("ni_hi", margin), ("dC_hi", K.REJECT_UPPER_POINTS)):
            diffs[k].append(b[k] - g[k])
            agree[k] += (b[k] > thr) == (g[k] > thr)
        agree["verdict"] += verdict(b, margin) == verdict(g, margin)
    return {"replicates": n, "population": "synthetic" if root is None else f"H_conf-like, tau {tau:g}, 16/8/8",
            "mean_items": float(np.mean(sizes)), "L_lo_sign_agreement": agree["L_lo"] / n,
            "agreement": {k: v / n for k, v in agree.items()},
            "mean_abs_diff_points": float(np.mean(np.abs(diffs["L_lo"]))),
            "max_abs_diff_points": float(np.max(np.abs(diffs["L_lo"]))),
            "abs_diff_points": {k: {"mean": float(np.mean(np.abs(v))), "max": float(np.max(np.abs(v)))}
                                for k, v in diffs.items()}}


def calibration_suite(root: Path, reps: int = 2000, rule_ids=(), quick: bool = False, log=None) -> dict:
    """Every step-0 calibration result (written to calibration.json, rendered by calibration_md):
    main (replica selection, rule detection from 2 samples), q_half (sensitivity), fresh (revision-1 selection, plan
    configuration, for the composition check), reviewed (every defect removed from H_conf), gain thresholds (rules
    only and reviewed), recommendations (conditional and end-to-end), tau extrapolation, the T64 check and the
    bootstrap checks."""
    t0 = __import__("time").time()
    sub = {k: CONFIGS[k] for k in ("plan_16/8/8", "2xitems_16/8/8")}
    r2 = max(200, reps // 2)
    res = {"main": calibrate(root, reps=reps, rule_ids=rule_ids, log=log)}
    if not quick:
        res["q_half"] = calibrate(root, reps=reps, rule_ids=rule_ids, q_scale=0.5, seed=20261211,
                                  configs={k: CONFIGS[k] for k in ("plan_16/8/8", "32/16/16", "48/24/24")})
        res["fresh"] = calibrate(root, reps=r2, rule_ids=rule_ids, seed=20261213, hconf_selection="fresh",
                                 configs={"plan_16/8/8": CONFIGS["plan_16/8/8"]}, margins=(3.0,))
        res["reviewed"] = calibrate(root, reps=r2, rule_ids=rule_ids, seed=20261214, reviewed_hconf=True, configs=sub,
                                    margins=(3.0,))
    res["recommendation"] = {k: recommend(res[k]) for k in ("main", "q_half") if k in res}
    res["recommendation_end_to_end"] = recommend(res["main"], criterion="end_to_end")
    for g in ("gain+12", "gain+16", "gain+20"):
        res[f"recommendation_{g.replace('+', '')}"] = recommend(res["main"], power_at=g)
    res["gain_threshold"] = gain_threshold(root, reps=r2, rule_ids=rule_ids)
    if not quick:
        res["gain_threshold_reviewed"] = gain_threshold(root, reps=r2, rule_ids=rule_ids, seed=20261215,
                                                        reviewed_hconf=True)
        for key, rv in (("gain_threshold_m5", False), ("gain_threshold_reviewed_m5", True)):
            res[key] = gain_threshold(root, reps=r2 // 2, rule_ids=rule_ids, seed=20261216, reviewed_hconf=rv,
                                      margin=5.0)
    res["tau_extrapolation"] = tau_extrapolation(root)
    res["hconf_t64_check"] = hconf_t64_check(root, rule_ids=rule_ids, te=res["tau_extrapolation"],
                                             reps=100 if quick else 400)
    res["bootstrap_check"] = bootstrap_check(n=50 if quick else 200)
    res["bootstrap_check_hconf"] = bootstrap_check(n=50 if quick else 200, root=root, seed=8)
    res["seconds"] = round(__import__("time").time() - t0, 1)
    return res


# ---------------------------------------------------------------- calibration report (revision 2)
def _pc(x) -> str:
    return "—" if x is None else f"{100 * float(x):.1f}%"


def _crow(m: dict, s: str, t: float, c: str, mg: float) -> dict:
    return next(r for r in m["rows"] if r["scenario"] == s and r["tau"] == t and r["config"] == c and r["margin"] == mg)


def _fp(m: dict, t: float, c: str, mg: float) -> float:
    return max(r["pass"] for r in m["rows"] if r["tau"] == t and r["config"] == c and r["margin"] == mg
               and r["scenario"] in FALSE_PASS_SCENARIOS)


def _thr(gt: dict, t: float, c: str) -> dict:
    return next(r for r in gt["rows"] if r["tau"] == t and r["config"] == c)


def calibration_md(res: dict) -> str:
    """calibration.md of revision 2 (Chinese, like the other iter-2 reports); every number is read from res."""
    m = res["main"]
    taus = sorted({r["tau"] for r in m["rows"]})
    te = res.get("tau_extrapolation") or {}
    chk = res.get("hconf_t64_check") or {}
    comp = m["hconf_composition"]["plan_16/8/8"]
    L = ["# 第 0 步-1：关口 G1 的离线校准（模拟，修订 2）", "",
         f"每格模拟 {m['reps']} 次，种子 {m['seed']}；用时 {res.get('seconds')} 秒。原始结果：`calibration.json`。"
         "生成：`rse.i2.step0.calibration_suite` + `calibration_md`。", "",
         "## 0. 修订 2 改了什么（对应两份实现审核）", "",
         "- H_dev 按复核后的剔除清单重建（`grading_audit.md`、`rejudge.md`）："
         f"{m['n_hard_dev']} 道难题剔除 {m['n_broken']} 道问题题后为 **{m['n_hdev']} 题**。",
         "- τ 的数据推测改为在 H_conf 的选题规则下计算（一个副本的 2 个样本选题、其余 12 个样本量截断），H_dev 规则的数字只作 H_dev 的描述（§2）。",
         "- 功效分三项报告：筛选选中带效应候选的概率、**给定选中后**确认阶段的条件功效、两者相乘的整体通过率（§5）。",
         "- H_conf 的模拟改为副本轮换：每个模拟题是一个（题，副本）对，用该副本的 2 个真实样本选题，θ 取自其余 12 个样本的后验；"
         "修订 1 的“全部 14 个样本的后验 + 新抽 2 个样本选题”低估了入选题的截断率（§3）。",
         "- 规则剔除只用 2 个选题样本判断（R2 总能发现；R3 只在 2 个样本都没答对时；R1 只在答错样本带有另一种格式的标准答案时）。",
         "- 筛选的并列（B 完全相等）随机打破（实现按 rel_total 打破，与效应无关）；gain 情形的 δ 是对 H_conf **全部题**（含问题题）的平均；"
         "τ 取 2%–12%（去掉 15%：k 封顶 1 时实际 T_ref 低于 τ），每行记录实际的 T_ref（`tau_real`）。",
         "- 新增 gain+16、gain+20 情形，以及每个 τ 下达到 80% 条件功效的最小提升（§6）；bootstrap 对照改为在类 H_conf 题上检查 G1 的全部条件（§7）。",
         "", "## 1. 模型与局限", "",
         "- 题：E_a + E_b 的 600 题。每题基座在 64k 下的结果概率 θ = (C, W, T) 在每次模拟中从后验 Dirichlet(α + n) 抽取；"
         f"α 为经验贝叶斯先验：均值 C/W/T = {', '.join(f'{x:.3f}' for x in m['prior']['mean'])}，精度 {m['prior']['precision']:.2f}。",
         f"- H_dev：**{m['n_hdev']} 题**，4 个样本 / adapter，参照 16，64k；θ 取自选出它的同一组 14 个样本的后验（没有留出样本），W 比例略偏乐观。",
         f"- H_conf：每次有放回地抽 1,200 个（题，副本）对，该副本 2 个样本中 ≥ 1 次 W 入选；规则能从这 2 个样本发现的问题题剔除，"
         f"其余问题题留在集合里、任何编辑都修不好。入选约 {m['hconf_size']['plan_16/8/8']['mean']:.0f} 题"
         f"（5%–95%：{m['hconf_size']['plan_16/8/8']['p5']:.0f}–{m['hconf_size']['plan_16/8/8']['p95']:.0f}）。",
         "- 120k：没有数据，作为参数 τ（H_conf 上基座 120k 截断率）；64k 截断部分中比例 k 在 120k 仍截断，其余按答完样本的正确比例 q 变 C 或 W（敏感性 q × 0.5）。",
         "- 情形：null；shorter（f = 0.5）/ shorter_all（f = 1.0）只把最终会答对的长轨迹变短；mix（审稿反例）同时把同样多的答完答错变长；"
         "gain+δ 把有效题上答完答错的一部分（比例 g，封顶 1）变成答对，使 H_conf **全部题**上的平均 ΔC = +δ 点。3 个候选中只有 1 个带效应。",
         "- G1 用按题 bootstrap 的正态近似（单侧 95%），对照见 §7。",
         "- 局限：H_conf 的题来自已用 600 题的后验（新题同源不同题）；120k 行为是参数；效应模型理想化；批次效应只在 14 个样本已含的范围内；"
         "Hc_pool 的问题题比例假定与 E_a / E_b 相同。", ""]
    if te:
        L += ["## 2. 120k 截断率的数据推测（偏乐观：不结束的循环轨迹风险为 0）", "",
              "| 人群 | 题（或题-副本对） | 32k 截断 | 48k 截断 | 64k 截断 | 120k 推测（32–64k） | 120k 推测（48–64k） |",
              "|---|---|---|---|---|---|---|"]
        lab = {"all": "全部题（14 样本）", "hdev_rule": "H_dev 规则（14 样本选、同 14 样本量）",
               "hconf_rule": "**H_conf 规则**（2 样本选、其余 12 样本量）"}
        for k, v in te.items():
            st, kind = next((k[:-len(x) - 1], x) for x in ("hconf_rule", "hdev_rule", "all") if k.endswith("_" + x))
            L.append(f"| {st} {lab.get(kind, kind)} | {v['items']} | {_pc(v['S32'])} | {_pc(v['S48'])} | {_pc(v['S64'])} | "
                     f"{_pc(v['S120_from_32_64'])} | {_pc(v['S120_from_48_64'])} |")
        hv = [te[f"{s}_hconf_rule"][x] for s in ("E_a", "E_b") for x in ("S120_from_32_64", "S120_from_48_64")]
        a = te["all_hconf_rule"]
        L += ["", f"H_conf 规则下的推测：合并 **{_pc(a['S120_from_32_64'])} / {_pc(a['S120_from_48_64'])}**"
                  f"（按题集 {_pc(min(hv))}–{_pc(max(hv))}），即 τ ≈ 7%，且是偏乐观的下限。修订 1 的“8%–12%”是 H_dev 人群"
                  "（同 14 个样本选题和量截断）的数字，不适用于 H_conf。", ""]
    L += ["## 3. H_conf 的组成（方案配置，1,200 抽题）", "",
          f"- 入选题中问题题（任何编辑都修不好）占 **{_pc(comp['broken_share'])}**；有效题的答完答错质量 = "
          f"{comp['W_valid_points']:.1f} 点（对全部入选题平均）。",
          f"- 基座 64k 截断率：模拟 {_pc(m['hconf_base_T64'])}，实测 H_conf 规则 {_pc(chk.get('empirical_hconf_rule'))}。"]
    if chk:
        rp, fr = chk["replica"], chk["fresh"]
        L += [f"  - 分解：副本轮换不剔规则题 {_pc(rp['T64_no_rule_removal'])}、剔除后 {_pc(rp['T64_after_rule_removal'])}；"
              f"修订 1 的新抽方式 {_pc(fr['T64_no_rule_removal'])} / {_pc(fr['T64_after_rule_removal'])}。",
              f"  - 剩余差距（约 {100 * (chk['empirical_hconf_rule'] - rp['T64_no_rule_removal']):.1f} 点）来自先验向合并均值的收缩"
              "（12 个样本、先验精度约 1）；规则剔除再降一点。差距只影响 k（120k 仍截断的比例）与 shorter / mix 的质量，"
              "不影响给定 τ 下 gain 的功效（T_ref = τ 按构造成立）。"]
    L += ["", "## 4. 筛选阶段（H_dev，64k）", "", "| 情形 | 无入围者 | 选中带效应的候选 |", "|---|---|---|"]
    for s, v in m["screening"].items():
        L.append(f"| {s} | {_pc(v['no_finalist'])} | {_pc(v['effect_chosen'])} |")
    sc8 = m["screening"].get("gain+8", {})
    L += ["", f"gain+8 时筛选选中带效应候选的概率为 {_pc(sc8.get('effect_chosen'))}：这是整体通过率的上限（方案 §3.2 的“截断点估计升幅 ≤ 2 点”"
              "一条挡掉一部分真提升；规则本轮不改）。", ""]
    L += ["## 5. 确认阶段与 G1", "", "### 5.1 方案配置（参照 16 / 入围者 8 / 随机 8），界值 3", "",
          "| 情形 | τ | 实际 T_ref | 筛选选中 | 条件功效（给定选中） | 整体通过 | 否定 | 未分辨 | 无入围者 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in m["screening"]:
        for t in taus:
            r = _crow(m, s, t, "plan_16/8/8", 3.0)
            L.append(f"| {s} | {_pc(t)} | {_pc(r['tau_real'])} | {_pc(r['screen_select'])} | {_pc(r['conditional_power'])} | "
                     f"{_pc(r['pass'])} | {_pc(r['reject'])} | {_pc(r['unresolved'])} | {_pc(r['no_finalist'])} |")
    fpmax = max(r["pass"] for r in m["rows"] if r["scenario"] in FALSE_PASS_SCENARIOS)
    gr_ = m.get("gain_realised") or {}
    if gr_:
        L += ["", "gain 情形实际达到的 δ（g 封顶 1：δ 不能超过 H_conf 有效答完答错质量）：" + "；".join(
            f"{s} → {v['plan_16/8/8']:.1f} 点" for s, v in gr_.items()) + "。gain+16 / gain+20 在多数抽题中已是“修好全部有效答完答错”。"]
    L += ["", f"假通过（null / shorter / shorter_all / mix，所有 τ、配置、界值中最大）：{_pc(fpmax)}。", "",
          "### 5.2 各配置：gain+8 的条件功效 / 整体通过 / 最大假通过（界值 3）", "",
          "| 配置 | 轨迹 | " + " | ".join(f"τ={_pc(t)}" for t in taus) + " |", "|---|---|" + "---|" * len(taus)]
    for c in m["configs"]:
        cells = []
        for t in taus:
            r = _crow(m, "gain+8", t, c, 3.0)
            cells.append(f"{_pc(r['conditional_power'])} / {_pc(r['pass'])} / {_pc(_fp(m, t, c, 3.0))}")
        L.append(f"| {c} | {_crow(m, 'gain+8', taus[0], c, 3.0)['trajectories']:.0f} | " + " | ".join(cells) + " |")
    L += ["", "### 5.3 推荐（每个 τ：功效 ≥ 80% 且假通过 ≤ 5% 的最少轨迹配置）", "",
          "条件功效标准（确认阶段自身的功效）与整体通过标准分列；整体通过受 §4 的筛选上限约束。", "",
          "| 效应 | τ | 条件功效标准：配置 / 界值 / 条件功效 / 轨迹 | 整体通过标准：配置 / 界值 / 整体通过 |", "|---|---|---|---|"]
    recs = [("gain+8", res["recommendation"]["main"], res.get("recommendation_end_to_end"))] + \
        [(g, res.get(f"recommendation_{g.replace('+', '')}"), None) for g in ("gain+12", "gain+16", "gain+20")]
    for g, rc, re2 in recs:
        if not rc:
            continue
        for t in taus:
            b = rc[str(t)]["best"]
            bp = rc[str(t)]["best_power_within_false_limit"]
            c1 = (f"{b['config']} / {b['margin']:g} / {_pc(b['conditional_power'])} / {b['trajectories']:.0f}" if b else
                  f"无（最高 {_pc(bp['conditional_power'])}：{bp['config']}）")
            c2 = "—"
            if re2:
                b2 = re2[str(t)]["best"]
                c2 = (f"{b2['config']} / {b2['margin']:g} / {_pc(b2['end_to_end'])}" if b2 else
                      f"无（最高 {_pc(re2[str(t)]['best_power_within_false_limit']['end_to_end'])}）")
            L.append(f"| {g} | {_pc(t)} | {c1} | {c2} |")
    if "q_half" in res:
        L += ["", "### 5.4 敏感性：长轨迹答对比例减半（q × 0.5），gain+8 条件功效 / 最大假通过（界值 3）", "",
              "| 配置 | " + " | ".join(f"τ={_pc(t)}" for t in taus) + " |", "|---|" + "---|" * len(taus)]
        qh = res["q_half"]
        for c in qh["configs"]:
            L.append(f"| {c} | " + " | ".join(f"{_pc(_crow(qh, 'gain+8', t, c, 3.0)['conditional_power'])} / "
                                             f"{_pc(_fp(qh, t, c, 3.0))}" for t in taus) + " |")
    if "reviewed" in res:
        rv = res["reviewed"]
        L += ["", "### 5.5 若确认前对 H_conf 做完整复核（剔除全部问题题，`RSE_I2_HCONF_REVIEW`），界值 3", "",
              f"入选题约 {rv['hconf_size']['plan_16/8/8']['mean']:.0f}（2 倍题时 {rv['hconf_size']['2xitems_16/8/8']['mean']:.0f}）。", "",
              "| 情形 | 配置 | " + " | ".join(f"τ={_pc(t)}" for t in taus) + " |", "|---|---|" + "---|" * len(taus)]
        for s in ("gain+4", "gain+8", "gain+12"):
            for c in rv["configs"]:
                L.append(f"| {s} | {c} | " + " | ".join(f"条件 {_pc(_crow(rv, s, t, c, 3.0)['conditional_power'])}"
                                                       for t in taus) + " |")
        L.append("| 最大假通过 | — | " + " | ".join(_pc(max(_fp(rv, t, c, 3.0) for c in rv["configs"])) for t in taus) + " |")
    if "fresh" in res:
        fr = res["fresh"]
        L += ["", "### 5.6 对照：修订 1 的 H_conf 抽法（新抽 2 个样本选题），方案配置，界值 3", "",
              f"H_conf 64k 截断 {_pc(fr['hconf_base_T64'])}、问题题占 {_pc(fr['hconf_composition']['plan_16/8/8']['broken_share'])}。gain+8 条件功效："
              + "；".join(f"τ={_pc(t)} {_pc(_crow(fr, 'gain+8', t, 'plan_16/8/8', 3.0)['conditional_power'])}" for t in taus) + "。"]
    gt = res.get("gain_threshold")
    if gt:
        L += ["", "## 6. 达到 80% 条件功效的最小提升（入围者即带效应的候选）", "",
              "功效曲线在大 δ 处变平：δ 不能超过 H_conf 的有效答完答错质量（g ≤ 1）；截断非劣（dT 的单侧上界 ≤ 界值）与 δ 无关，"
              "题少、截断集中在少数题时它单独就会失败。所以平台低于 80% 时，任何 δ 都达不到（表中“达不到”）。", "",
              f"每格 {gt['reps']} 次，提升网格 {gt['gains'][0]:g}–{gt['gains'][-1]:g} 点（步长 1，线性插值）。δ 是 H_conf 全部题上的平均 ΔC；"
              "g = 被修好的有效答完答错质量的比例；“全集等价（均匀）”= 同一比例 g 作用于 600 题全集所有有效题时全集上的 ΔC；"
              "“全集等价（只 H_conf）”= 只有 H_conf 的题提升时，抽题全集上的 ΔC。", ""]
        for name, g2 in (("只靠规则剔除（方案），界值 3", gt), ("完整复核 H_conf，界值 3", res.get("gain_threshold_reviewed")),
                         ("只靠规则剔除，界值 5", res.get("gain_threshold_m5")),
                         ("完整复核 H_conf，界值 5", res.get("gain_threshold_reviewed_m5"))):
            if not g2:
                continue
            L += [f"**{name}**：全集有效答完答错质量 {g2['pool_W_valid_points']:.2f} 点；"
                  + "；".join(f"{c}：H_conf 有效 W 质量 {g2[c]['hconf_W_valid_points']:.1f} 点（= δ 的上限，5% 分位 "
                              f"{g2[c]['max_delta_p5']:.1f}）、问题题占 {_pc(g2[c]['hconf_broken_share'])}、"
                              f"入选比例 {_pc(g2[c]['hconf_share'])}" for c in THRESHOLD_CONFIGS if c in g2) + "。", "",
                  "| τ | 配置 | 最小 δ（网格） | 最小 δ（插值） | 实际平均 δ | g | 全集等价（均匀） | 全集等价（只 H_conf） |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in sorted(g2["rows"], key=lambda r: (r["tau"], r["config"])):
                f = (lambda x, d=1: "达不到" if x is None else f"{x:.{d}f}")
                L.append(f"| {_pc(r['tau'])} | {r['config']} | {f(r['min_gain_grid'], 0)} | {f(r['min_gain_interp'])}"
                         f"{'（接近上限）' if r.get('near_cap') else ''} | {f(r.get('realised_at_threshold'))} | "
                         f"{_pc(r['g_fraction_of_valid_W'])} | {f(r['pool_equiv_uniform'], 2)} | {f(r['pool_equiv_hconf_only'], 2)} |")
            L.append("")
    for key, title in (("bootstrap_check", "合成题（修订 1 的设置）"), ("bootstrap_check_hconf", "类 H_conf 题")):
        bc = res.get(key)
        if bc:
            if key == "bootstrap_check":
                L += ["## 7. 正态近似与 bootstrap 的对照", ""]
            ag = bc.get("agreement", {})
            L.append(f"- {title}（{bc.get('population', '')}，约 {bc.get('mean_items', 0):.0f} 题，{bc['replicates']} 次）：一致率 "
                     + "，".join(f"{k} {_pc(v)}" for k, v in ag.items()) + "；L 下界平均绝对差 "
                     f"{bc['mean_abs_diff_points']:.2f} 点，最大 {bc['max_abs_diff_points']:.2f} 点。")
    L += ["", "## 8. 结论", ""] + calibration_conclusion_v2(res)
    return "\n".join(L) + "\n"


def calibration_conclusion_v2(res: dict) -> list:
    m = res["main"]
    taus = sorted({r["tau"] for r in m["rows"]})
    fpmax = max(r["pass"] for r in m["rows"] if r["scenario"] in FALSE_PASS_SCENARIOS)
    sel8 = m["screening"]["gain+8"]["effect_chosen"]
    comp = m["hconf_composition"]["plan_16/8/8"]
    te = res.get("tau_extrapolation") or {}
    a = te.get("all_hconf_rule", {})
    cp = {t: _crow(m, "gain+8", t, "plan_16/8/8", 3.0)["conditional_power"] for t in taus}
    L = [f"1. **假通过**：四种非提升情形下 G1 的通过率最高 {_pc(fpmax)}（要求 ≤ 5%）。",
         f"2. **筛选上限**：gain+8 时筛选选中带效应候选 {_pc(sel8)}；整体通过率不会超过这个数。方案 §3.1 的“通过率 ≥ 80%”若指整体，"
         "在不改筛选规则（§3.2）的前提下只能靠更大的效应达到；按条件功效定确认阶段的样本量、还是放宽筛选规则或增加筛选样本，由用户决定。",
         "3. **条件功效（方案配置 16 / 8 / 8，界值 3，gain+8）**：" + "；".join(f"τ = {_pc(t)}：{_pc(cp[t])}" for t in taus) + "。"
         " L 的期望约为 δ − τ（问题题不贡献 ΔC），τ 接近 δ 时功效崩塌，加样本只缩小方差。",
         f"4. **问题题**：H_conf 中约 {_pc(comp['broken_share'])} 的题是规则发现不了的问题题（标准答案错、题目缺信息或格式不符），"
         "它们占了大部分答完答错质量，任何编辑都修不好；这直接压低可检出的 δ。完整复核 H_conf（§5.5、§6）能去掉它们。"]
    gt = res.get("gain_threshold")
    if gt:
        tau0 = min({r["tau"] for r in gt["rows"]}, key=lambda t: abs(t - (a.get("S120_from_32_64") or 0.07)))
        rp, r2 = _thr(gt, tau0, "plan_16/8/8"), _thr(gt, tau0, "2xitems_16/8/8")
        gr = res.get("gain_threshold_reviewed")

        def say(r):
            if r["min_gain_interp"] is None:
                return "**达不到**（修好全部有效答完答错也不够）"
            return (f"δ ≈ **{r['min_gain_interp']:.1f} 点**（修好有效答完答错质量的 {_pc(r['g_fraction_of_valid_W'])}"
                    + ("，接近“全部修好”的上限" if r.get("near_cap") else "") + "；"
                    f"同一比例作用于全集约 {r['pool_equiv_uniform']:.2f} 点，若只有 H_conf 的题提升则全集约 {r['pool_equiv_hconf_only']:.2f} 点）")
        txt = (f"**结论（直白）**：H_conf 规则下 τ 的数据推测约 {_pc(a.get('S120_from_32_64'))}–{_pc(a.get('S120_from_48_64'))}，"
               f"取 τ = {_pc(tau0)}；H_conf 中问题题约占 {_pc(comp['broken_share'])}。在这一前提下，方案配置（约 "
               f"{m['hconf_size']['plan_16/8/8']['mean']:.0f} 题，参照 16 / 入围者 8 / 随机 8，界值 3）以 80% 条件功效能检出的"
               f" H_conf 真实提升为 {say(rp)}；2 倍题时为 {say(r2)}。")
        if gr:
            g1 = _thr(gr, tau0, "plan_16/8/8")
            txt += f" 若确认前完整复核 H_conf、剔除全部问题题，方案配置下为 {say(g1)}。"
        txt += " 端到端还要再乘筛选选中概率（gain+8 约 " + _pc(sel8) + "）。"
        plain = txt
        g5, gr5 = res.get("gain_threshold_m5"), res.get("gain_threshold_reviewed_m5")
        if g5 and gr5:
            L.append(f"5. **截断非劣界值**：界值 3 时，题少（完整复核后约 {res['reviewed']['hconf_size']['plan_16/8/8']['mean']:.0f} 题）"
                     "的 H_conf 上 dT 上界单独就会失败，功效平台低于 80%；界值 5 时（四种非提升情形的假通过仍约 0，§5.1 / §5.2）τ = "
                     f"{_pc(tau0)} 的最小可检出 δ：只靠规则 {say(_thr(g5, tau0, 'plan_16/8/8'))}；完整复核 "
                     f"{say(_thr(gr5, tau0, 'plan_16/8/8'))}；完整复核 + 2 倍题 {say(_thr(gr5, tau0, '2xitems_16/8/8'))}。"
                     "界值是方案 §2.4 交给校准的参数，但它是 G1 的一部分：是否从 3 改为 5 由用户决定，本轮不改。")
    L.append("6. **推荐**：在 τ ≈ 7% 下，加每题样本几乎不改变 gain+8 的功效（L 的期望约 δ − τ）；有效的杠杆是题数（2 倍题）、"
             "确认前完整复核 H_conf、截断非劣界值和目标效应的大小，都需要用户决定。因此 `step0_recommendation.json` 维持方案的 "
             "16 / 8 / 8 与界值 3（approved = false）；若用户只批准样本数，也不建议超过方案配置。")
    if gt:
        L += ["", plain]
    return L


# ---------------------------------------------------------------- probe simulation (plan §3.1 item 3)
def probe(root: Path, reps: int = 2000, n_probe: int = 53, seed: int = 11, harm_points: float = -5.0,
          trunc_reject_points: float = 10.0) -> dict:
    """Per stage pool (E_b: 31 scored candidates, E_a: 10): each replicate draws n_probe hard items (>= 1 W among the 14
    reference samples; with replacement, E_b has only 49) and uses ONE sample (j = 0) of each candidate on them as the
    probe readout (vs the pooled
    reference rate on those items); validation = every candidate's j = 1 samples on all 300 items plus both samples on
    the items outside the probe (never a probe sample). Compares choosing the best probe score with a random choice and
    with 'random among candidates whose probe truncation rise <= trunc_reject_points'; reports Spearman correlation and
    how well the probe flags severe harm (validation dC <= harm_points)."""
    rng = np.random.default_rng(seed)
    out = {}
    for st in ("E_b", "E_a"):
        ref = pooled(zero_records(root, st))
        ids = sorted(ref.samples)
        rr = O.rates(ref.counts(ids, K.CAP_64K))
        hard = np.array([n for n, i in enumerate(ids) if ref.counts([i], K.CAP_64K)[0, 1] >= 1])
        cands = candidate_records(root, st)
        names = sorted(cands)
        o0, o1 = [], []
        for nm in names:
            r = cands[nm]
            a0 = np.array([[O.outcome(s, K.CAP_64K) for k, s in r.samples[i] if k[3] == 0][0] for i in ids])
            a1 = np.array([[O.outcome(s, K.CAP_64K) for k, s in r.samples[i] if k[3] == 1][0] for i in ids])
            o0.append(a0)
            o1.append(a1)
        o0, o1 = np.array(o0), np.array(o1)               # [cands, items] of 'C' / 'W' / 'T'
        C0, T0 = (o0 == "C").astype(float), (o0 == "T").astype(float)
        C1 = (o1 == "C").astype(float)
        n_c = len(names)
        rows = {"probe_best": [], "random": [], "trunc_reject": [], "spearman": [], "harm_auc": [],
                "harm_detect": [], "oracle": [], "spearman_without_harmful": [], "probe_best_among_harmless": [],
                "random_among_harmless": []}
        full = ((C0 + C1) / 2 - rr[:, 0]).mean(1) * 100     # descriptive: all samples
        for _ in range(reps):
            pi = rng.choice(hard, size=n_probe, replace=True)     # a fresh 53-item hard set (bootstrap of the hard items)
            rest = np.setdiff1d(np.arange(len(ids)), pi)
            pdC = (C0[:, pi] - rr[pi, 0]).mean(1) * 100
            pdT = (T0[:, pi] - rr[pi, 2]).mean(1) * 100
            # validation: j=1 on probe items + both samples on the rest
            vC = np.concatenate([C1[:, pi], (C0[:, rest] + C1[:, rest]) / 2], axis=1)
            vref = np.concatenate([rr[pi, 0], rr[rest, 0]])
            w = np.concatenate([np.full(len(pi), 1.0), np.full(len(rest), 1.0)])
            val = ((vC - vref) * w).sum(1) / w.sum() * 100
            best = int(np.argmax(pdC + 1e-9 * rng.random(n_c)))
            rows["probe_best"].append(val[best])
            rows["random"].append(val.mean())
            okt = np.where(pdT <= trunc_reject_points)[0]
            rows["trunc_reject"].append(val[okt].mean() if len(okt) else val.mean())
            rows["oracle"].append(val.max())
            rows["spearman"].append(_spearman(pdC, val))
            harm = val <= harm_points
            if (~harm).sum() >= 3:
                rows["spearman_without_harmful"].append(_spearman(pdC[~harm], val[~harm]))
                nh = np.where(~harm)[0]
                rows["probe_best_among_harmless"].append(val[nh[int(np.argmax(pdC[nh]))]])
                rows["random_among_harmless"].append(val[nh].mean())
            if harm.any() and (~harm).any():
                rows["harm_auc"].append(_auc(-pdC[harm], -pdC[~harm]))
                rows["harm_detect"].append(float(np.mean(pdC[harm] < np.quantile(pdC, 0.5))))
        out[st] = {"n_candidates": n_c, "n_probe_items": int(n_probe), "n_hard": int(len(hard)),
                   "validation_dC_all_samples": {nm: round(float(v), 2) for nm, v in zip(names, full)},
                   "n_harmful": int((full <= harm_points).sum()),
                   **{k: {"mean": float(np.mean(v)), "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}
                      for k, v in rows.items() if v}}
        out[st]["p_probe_best_beats_random"] = float(np.mean(np.array(rows["probe_best"]) > np.array(rows["random"])))
        out[st]["p_probe_best_beats_trunc_reject"] = float(np.mean(np.array(rows["probe_best"])
                                                                   > np.array(rows["trunc_reject"])))
        if rows["probe_best_among_harmless"]:
            out[st]["p_probe_best_beats_random_among_harmless"] = float(np.mean(
                np.array(rows["probe_best_among_harmless"]) > np.array(rows["random_among_harmless"])))
    out["settings"] = {"reps": reps, "n_probe": n_probe, "harm_points": harm_points,
                       "trunc_reject_points": trunc_reject_points, "seed": seed}
    return out


def _rank(x):
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    return r


def _spearman(a, b) -> float:
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _auc(pos, neg) -> float:
    """P(score of a harmful candidate > score of a harmless one), ties 1/2 (here score = -probe dC)."""
    tot = 0.0
    for p in pos:
        tot += float((p > neg).sum() + 0.5 * (p == neg).sum())
    return tot / (len(pos) * len(neg))


# ---------------------------------------------------------------- grading audit (plan §3.1 item 2)
def audit_rows(iter0_eval: Path, items: dict) -> list:
    """Hard items (>= 1 W in the 14 iter-0 zero-adapter samples) whose finished samples are all wrong: id, gold, the
    distinct final boxed answers with counts, finished / truncated counts. Answer texts from the iter-0 records."""
    from rse.i2 import exclusions as X
    out = []
    for role, sub in (("E_a", "ea_hist"), ("E_b", "eb_main")):
        samp = {}
        for k in range(7):
            for line in (Path(iter0_eval) / sub / "gen" / f"zero_r{k}" / "records.jsonl").read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    samp.setdefault(r["id"], []).extend(r["samples"])
        for i in sorted(samp):
            ss = samp[i]
            fin = [s for s in ss if s["finish"] == "stop"]
            if any(s["correct"] == 0 for s in fin) and not any(s["correct"] == 1 for s in fin):
                ans = {}
                for s in fin:
                    b = X.last_boxed(s.get("answer_text"))
                    b = b if b is not None else "<no boxed answer>"
                    ans[b] = ans.get(b, 0) + 1
                out.append({"role": role, "id": i, "gold": items[i]["reference"], "n_finished": len(fin),
                            "n_truncated": len(ss) - len(fin),
                            "answers": sorted(ans.items(), key=lambda x: -x[1]),
                            "rules": [h["rule"] for h in X.rule_hits(items[i], ss)]})
    return out


JUDGE_ZH = {"genuinely_hard": "真难题（标准答案对、基座错）", "format_or_grader": "答案格式或判分问题",
            "problem_or_gold": "题目或标准答案问题", "unresolved": "未解决（剔除）", "unclear": "不确定"}
SECOND_ZH = {"gold_wrong": "标准答案错", "problem_ill_posed_or_missing_info": "题目不良或缺信息",
             "equivalent_answers_grader_or_format": "等价答案 / 判分格式", "gold_right_base_wrong": "标准答案对、基座错",
             "cannot_determine": "无法判断"}


def _md_cell(x: str) -> str:
    return str(x).replace("|", "\\|")


def audit_md(rows: list, rev: dict) -> str:
    """grading_audit.md of revision 2: the first audit, the blind second opinion and the resolved judgement per item."""
    from collections import Counter
    from rse.i2 import exclusions as X
    j = {it["id"]: it for it in rev["items"]}
    exc = [r for r in rows if j[r["id"]]["judgement"] in X.EXCLUDE_JUDGEMENTS]
    by_role = Counter(r["role"] for r in exc)
    n_hard = 105
    rule_n = sum(1 for r in exc if r["rules"])
    L = ["# 第 0 步-2：难题判分抽查清单（E_a / E_b，修订 2）", "",
         f"范围：E_a、E_b 中按 14 个旧参照样本（iter-0 零 adapter 7 份 × 2）选出的难题（≥ 1 次答完答错，共 {n_hard} 题）里，"
         "答完的样本一次也没答对的题。判断只依据题面、标准答案与基座的答案，不看任何候选的结果。", "",
         f"复核文件：`rse/i2/data/exclusions_v1.json`（修订 {rev.get('revision', 1)}，items 哈希 `{rev['items_sha256'][:16]}`）。"
         "第一次审核之后做了一次盲审第二意见；两者不一致的题逐题重新求解或计算后裁定（`rejudge.md`）。", "",
         "剔除规则：最终判断为问题题（标准答案错、题目不良或缺信息：题目或标准答案问题；判分 / 格式 / 约定不符：答案格式或判分问题）"
         "或未解决的题剔除；只有“标准答案对、基座错”的题保留。", "",
         f"共 {len(rows)} 题（E_a {sum(r['role'] == 'E_a' for r in rows)}、E_b {sum(r['role'] == 'E_b' for r in rows)}）。最终判断："
         + "，".join(f"{JUDGE_ZH.get(k, k)} {v}" for k, v in sorted(Counter(j[r['id']]['judgement'] for r in rows).items())) + "。",
         f"剔除 **{len(exc)} 题**（E_a {by_role.get('E_a', 0)}、E_b {by_role.get('E_b', 0)}）；H_dev 由 {n_hard} 题变为 **{n_hard - len(exc)} 题**。"
         f"第一次审核与第二意见一致 {sum(1 for r in rows if j[r['id']].get('agreement'))} 题、不一致 "
         f"{sum(1 for r in rows if j[r['id']].get('agreement') is False)} 题。", "",
         "规则（对新筛的题同样执行，只读题面、标准答案与基座的选题样本）：R1 判分不认格式，R2 标准答案经过浮点，R3 题目引用图但没有图且选题样本从未答对。"
         f"剔除的 {len(exc)} 题中只有 {rule_n} 题能被规则发现。", "",
         "| 题集 | 题 id | 标准答案 | 基座的答案（次数） | 答完 / 截断 | 规则 | 第一次 | 第二意见 | 最终 | 理由 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        it = j[r["id"]]
        ans = "; ".join(f"`{a}` ×{n}" for a, n in r["answers"][:5]) + (" …" if len(r["answers"]) > 5 else "")
        sec = f"{SECOND_ZH.get(it.get('second_verdict'), it.get('second_verdict', '—'))}（{it.get('second_confidence', '—')}）"
        fin = JUDGE_ZH.get(it["judgement"], it["judgement"]) + ("" if it.get("agreement", True) else " **（裁定）**")
        L.append(f"| {r['role']} | `{r['id']}` | `{r['gold']}` | {ans} | {r['n_finished']} / {r['n_truncated']} | "
                 f"{', '.join(r['rules']) or '—'} | {JUDGE_ZH.get(it.get('first_judgement'), it.get('first_judgement', '—'))} | "
                 f"{sec} | {fin} | {_md_cell(it['reason'])} |")
    L += ["", "说明：", "- 只审了“从未答对”的难题；至少答对过一次的难题里也可能有问题，本清单不覆盖。",
          "- 新筛的 H_conf 题：规则自动执行；规则之外的问题只能靠在确认运行之前、仅依据基座选题样本的复核来剔除（`RSE_I2_HCONF_REVIEW`）。"
          f"本次 {len(exc)} 道问题题中只有 {rule_n} 题能被规则发现，校准（`calibration.md` §3）据此估计 H_conf 中问题题的比例。"]
    return "\n".join(L) + "\n"
