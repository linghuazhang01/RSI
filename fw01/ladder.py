"""FW-01 budget ladder (K2, K8 readout): readings at several output caps from ONE high-cap generation.

Design: experiment_method/recursive-self-weight-editing__FW-01-editor-competence/03_method.md §3.1, §3.6;
02_experiment_plan.md E1, E3(a), A-3.

Input is the FW sample record written by fw01.gen (one per item and sample, same seed index j for every model):

    {"j": 0, "n_tok": 23817, "finish": "stop" | "length", "think_end": 20112 | None,
     "correct": 1 | 0 | None,           # grade of the full text (None when the sample hit the cap)
     "orig": {"16384": 0 | 1, ...},     # the original 16k scorer at a cap the sample did not finish within:
                                         # the text cut at the cap, graded when the answer had started (</think>
                                         # closed at or before the cap); absent = thinking was still open -> 0
     "bf": {"65536": 1 | 0, ...}}       # BF at a cap: forced answer after injecting </think> at cap − 1,024 tokens
                                         # (only for samples whose thinking was still open there)

Three scoring columns (02 §2 "计分口径"):
    orig   (i)   the original 16k scorer: a sample cut inside thinking scores 0, one cut after </think> is graded
    strict (ii)/(iii)  a sample that did not stop naturally within the cap scores 0
    bf             BF-64k: strict at H, except samples whose thinking was still open at bf_trigger tokens get the
                   forced-answer grade (03 §3.6; RP L348 BF / strict intersection)

Everything here is pure Python + numpy (no tokenizer, no server); fw01.gen materialises `orig` and `bf`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fw01.profile import K16, K32, K64  # noqa: E402  (27B: 16k / 32k / 64k; small models: fw01/profile.py)
BF_ROOM = 1024                      # answer room of a forced answer: trigger = cap − 1,024
BF_TRIGGER_64K = K64 - BF_ROOM      # 64,512 = "第 63k token 仍未闭合 </think>" (03 v3.1 header)


def bf_trigger(cap: int) -> int:
    """BF-64k injects at 63k (64,512) and leaves 1,024 tokens to answer; BF-16k (RP bridge) at 15,360."""
    return int(cap) - BF_ROOM


# ---------------------------------------------------------------- per-sample readings
def finished(s: dict, cap: int) -> bool:
    """Stopped naturally within `cap` completion tokens."""
    return s.get("finish") == "stop" and int(s["n_tok"]) <= int(cap)


def strict(s: dict, cap: int) -> float:
    """Column (ii)/(iii): correct only if the sample stopped naturally within the cap."""
    return float(s.get("correct") or 0) if finished(s, cap) else 0.0


def orig(s: dict, cap: int) -> float:
    """Column (i), the original 16k scorer (eval/rsicore/evaluate.py truncation rule): a sample that finished within
    the cap is graded as is; one cut after its thinking closed is graded on the cut text (fw01.gen stores that grade
    in s["orig"][str(cap)]); one cut inside thinking scores 0."""
    if finished(s, cap):
        return float(s.get("correct") or 0)
    te = s.get("think_end")
    if te is not None and int(te) <= int(cap):
        # fw01.gen stores a grade for every cap in the job's orig_caps whose cut falls after </think>; a missing key
        # means this cap was never materialised (wrong cap, older records), not a zero (audit-02 #16 / M17)
        o = s.get("orig") or {}
        if str(int(cap)) not in o:
            raise KeyError(f"sample j={s.get('j')}: orig reading at cap {cap} not materialised (thinking closed at "
                           f"{te}; caps stored: {sorted(o)})")
        return float(o[str(int(cap))] or 0)
    return 0.0


def bf_triggered(s: dict, cap: int = K64) -> bool:
    """BF at `cap` fires when the sample was still generating at cap − 1,024 tokens with its thinking open there
    (never closed, or closed later). A sample that ended earlier without closing its thinking is not 'still open at
    the trigger' and keeps its strict reading (02 E1: "第 63k token 处仍未闭合 </think> 的样本")."""
    te = s.get("think_end")
    trig = bf_trigger(cap)
    return int(s.get("n_tok") or 0) > trig and (te is None or int(te) > trig)


def bf(s: dict, cap: int = K64) -> float:
    """BF column: the forced-answer grade when triggered, else strict at the cap. A triggered sample without a stored
    BF grade raises (fw01.gen must have run the BF pass for this cap)."""
    if bf_triggered(s, cap):
        v = (s.get("bf") or {}).get(str(int(cap)))
        if v is None:
            raise KeyError(f"sample j={s.get('j')}: BF at {cap} triggered but not materialised (run the BF pass)")
        return float(v)
    return strict(s, cap)


def state(s: dict, cap: int) -> str:
    """Completion state at a cap: 'correct' | 'wrong' (stopped, graded wrong) | 'trunc' (did not stop within it)."""
    if not finished(s, cap):
        return "trunc"
    return "correct" if s.get("correct") else "wrong"


def orig_legacy(s: dict, cap: int) -> float:
    """Column (i) graded by the pre-2026-12-05 grader (fw01.gen s["legacy"]): only for the A-1 comparison with a
    record that grader produced. Samples without legacy grades (older records) fall back to column (i)."""
    lg = s.get("legacy")
    if not isinstance(lg, dict):
        return orig(s, cap)
    return orig(dict(s, correct=lg.get("correct", s.get("correct")), orig=lg.get("orig") or {}), cap)


SCORERS = {"orig": orig, "strict": strict, "orig_legacy": orig_legacy}


def item_score(samples: list[dict], cap: int, col: str = "strict", **kw) -> float:
    if col == "bf":
        return float(np.mean([bf(s, cap, **kw) for s in samples]))
    return float(np.mean([SCORERS[col](s, cap) for s in samples]))


def item_trunc(samples: list[dict], cap: int) -> float:
    return float(np.mean([0.0 if finished(s, cap) else 1.0 for s in samples]))


# ---------------------------------------------------------------- one model on a panel
def matrix(recs: dict, ids: list, cap: int, col: str = "strict", **kw) -> np.ndarray:
    """Per-item scores (mean over samples) in the order of `ids`. recs = {item_id: [sample, ...]}."""
    return np.array([item_score(recs[i], cap, col, **kw) for i in ids], dtype=float)


def trunc_vec(recs: dict, ids: list, cap: int) -> np.ndarray:
    return np.array([item_trunc(recs[i], cap) for i in ids], dtype=float)


def summary(recs: dict, caps=(K16, K32, K64), ids=None, bf_cap: int = K64) -> dict:
    """Accuracy per cap and column, truncation rate per cap, BF accuracy and trigger rate at bf_cap (one model;
    bf = None when the BF pass for bf_cap was not run)."""
    ids = sorted(recs) if ids is None else list(ids)
    out = {"n_items": len(ids), "n_samples": int(sum(len(recs[i]) for i in ids)), "caps": {}}
    for c in caps:
        out["caps"][str(c)] = {"orig": float(matrix(recs, ids, c, "orig").mean()),
                               "strict": float(matrix(recs, ids, c, "strict").mean()),
                               "trunc": float(trunc_vec(recs, ids, c).mean()),
                               # 03 L70 (impl-00 round 1, agy MAJOR-7): pass@4 (strict, unbiased estimator over the
                               # item's samples) and mean generated tokens under the cap
                               "pass4": float(np.mean([pass_at_k(recs[i], c, 4) for i in ids])),
                               "avg_tokens": float(np.mean([min(int(s["n_tok"]), int(c)) for i in ids
                                                            for s in recs[i]]))}
    try:
        out["bf"] = float(matrix(recs, ids, bf_cap, "bf").mean())
    except KeyError:
        out["bf"] = None
    out["bf_cap"] = bf_cap
    out["bf_trigger_rate"] = float(np.mean([bf_triggered(s, bf_cap) for i in ids for s in recs[i]]))
    return out


def pass_at_k(samples: list[dict], cap: int, k: int = 4) -> float:
    """Unbiased pass@k (strict at cap) from n >= k samples: 1 − C(n − c, k) / C(n, k)."""
    n = len(samples)
    if n < k:            # C-m4: an item with fewer samples than k has no unbiased pass@k; never a silent value
        raise ValueError(f"pass@{k} needs at least {k} samples, got {n}")
    c = sum(1 for s in samples if strict(s, cap) > 0)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


# ---------------------------------------------------------------- statistics
def boot_mean(d: np.ndarray, n_boot: int = 2000, seed: int = 42) -> np.ndarray:
    """Bootstrap distribution of the mean of per-item values d (items resampled with replacement)."""
    d = np.asarray(d, dtype=float)
    if d.size == 0:
        return np.full(n_boot, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    return d[idx].mean(axis=1)


def ci(d: np.ndarray, level: float = 0.95, n_boot: int = 2000, seed: int = 42) -> dict:
    """Mean, two-sided percentile CI at `level`, one-sided lower / upper bounds at `level`, normal SE."""
    d = np.asarray(d, dtype=float)
    b = boot_mean(d, n_boot, seed)
    a = (1 - level) / 2
    se = float(d.std(ddof=1) / math.sqrt(d.size)) if d.size > 1 else float("nan")
    return {"mean": float(d.mean()) if d.size else float("nan"), "n": int(d.size), "se": se,
            "lo": float(np.quantile(b, a)), "hi": float(np.quantile(b, 1 - a)),
            "lo1": float(np.quantile(b, 1 - level)), "hi1": float(np.quantile(b, level)), "level": level}


def sign_flip(d: np.ndarray, n_perm: int = 10000, seed: int = 42) -> dict:
    """Paired sign-flip permutation test of mean(d) = 0 over items (02 §6 E1: bootstrap + sign-flip). Two-sided p with
    the (k + 1) / (n + 1) floor."""
    d = np.asarray(d, dtype=float)
    if d.size == 0:
        return {"p_two": None, "n_perm": 0}
    rng = np.random.default_rng(seed)
    obs = abs(float(d.mean()))
    k, left = 0, int(n_perm)
    while left > 0:                       # chunks: 10,000 × 2,000 items would be 160 MB at once
        m = min(left, 1000)
        s = rng.choice((-1.0, 1.0), size=(m, d.size))
        k += int((np.abs((s * d).mean(axis=1)) >= obs - 1e-15).sum())
        left -= m
    return {"p_two": (k + 1) / (n_perm + 1), "n_perm": n_perm}


def contains_zero(c: dict) -> bool:
    return c["lo"] <= 0.0 <= c["hi"]


# ---------------------------------------------------------------- one candidate vs its parent
@dataclass
class Pair:
    """Candidate vs parent on the same items and seed indices (same decoding seed, 02 §2)."""
    cand: dict
    parent: dict
    ids: list = field(default_factory=list)
    tight: int = K16              # the "tight" cap (16k; the cross-seed test uses the candidate's 32k reading here)
    H: int = K64                  # the highest cap of the trajectories
    cand_tight: int | None = None  # cap at which the CANDIDATE is read in the tight column (default = tight)
    bf_cap: int = K64             # BF column cap (BF-64k also when H = B_max; 02 E1)

    def __post_init__(self):
        if not self.ids:
            self.ids = sorted(set(self.cand) & set(self.parent))
        if self.cand_tight is None:
            self.cand_tight = self.tight

    # per-item vectors
    def d(self, cap: int, col: str = "strict") -> np.ndarray:
        ccap = self.cand_tight if cap == self.tight else cap
        return matrix(self.cand, self.ids, ccap, col) - matrix(self.parent, self.ids, cap, col)

    def recovery(self, who: str) -> np.ndarray:
        """L_X per item: X's own strict accuracy recovered from its tight cap to H (same trajectory)."""
        if who == "cand":
            return matrix(self.cand, self.ids, self.H) - matrix(self.cand, self.ids, self.cand_tight)
        return matrix(self.parent, self.ids, self.H) - matrix(self.parent, self.ids, self.tight)

    def improvement_vec(self) -> np.ndarray:
        """e_i = Δ_H,i − T_parent,i(H): the per-item quantity of the 'improvement' rule (03 §3.6): the candidate's
        strict gain at H after charging every parent sample still truncated at H as a possible parent win."""
        return self.d(self.H, "strict") - trunc_vec(self.parent, self.ids, self.H)

    def bounds_H(self) -> tuple[float, float]:
        """Interval bound [a, a + p] of Δ_H over the unresolved (truncated-at-H) samples of both models."""
        a_c = matrix(self.cand, self.ids, self.H).mean()
        a_p = matrix(self.parent, self.ids, self.H).mean()
        p_c = trunc_vec(self.cand, self.ids, self.H).mean()
        p_p = trunc_vec(self.parent, self.ids, self.H).mean()
        return float(a_c - (a_p + p_p)), float((a_c + p_c) - a_p)

    def cells(self, cap: int | None = None) -> dict:
        """Sample-level pairing by seed index j. 'gains': parent truncated at the tight cap and candidate correct
        there, split by the parent at H into recovered_correct / finished_wrong / still_trunc; 'losses': the reverse
        direction (candidate truncated at its tight cap, parent correct there) split by the candidate at H."""
        cap = self.tight if cap is None else cap
        out = {"gains": {"recovered_correct": 0, "finished_wrong": 0, "still_trunc": 0},
               "losses": {"recovered_correct": 0, "finished_wrong": 0, "still_trunc": 0}, "pairs": 0}
        ccap = self.cand_tight if cap == self.tight else cap
        name = {"correct": "recovered_correct", "wrong": "finished_wrong", "trunc": "still_trunc"}
        for i in self.ids:
            pj = {s["j"]: s for s in self.parent[i]}
            for sc in self.cand[i]:
                sp = pj.get(sc["j"])
                if sp is None:
                    continue
                out["pairs"] += 1
                if state(sp, cap) == "trunc" and state(sc, ccap) == "correct":
                    out["gains"][name[state(sp, self.H)]] += 1
                if state(sc, ccap) == "trunc" and state(sp, cap) == "correct":
                    out["losses"][name[state(sc, self.H)]] += 1
        return out

    def state_table(self, cap: int) -> dict:
        """Cross-tab of (parent state, candidate state) at one cap, sample-level pairing by j."""
        ccap = self.cand_tight if cap == self.tight else cap
        tab = {}
        for i in self.ids:
            pj = {s["j"]: s for s in self.parent[i]}
            for sc in self.cand[i]:
                sp = pj.get(sc["j"])
                if sp is not None:
                    k = f"{state(sp, cap)}->{state(sc, ccap)}"
                    tab[k] = tab.get(k, 0) + 1
        return tab

    def report(self, caps=None, level: float = 0.95, n_boot: int = 2000, seed: int = 42) -> dict:
        """Everything E1 / E3(a) report for one pair. The identity Δ_tight − Δ_H = L_parent − L_cand holds exactly
        per item (strict column); `identity_residual` checks it."""
        caps = sorted(set(caps or (self.tight, K32, self.H)))
        rep = {"n_items": len(self.ids), "tight": self.tight, "cand_tight": self.cand_tight, "H": self.H,
               "delta": {}, "trunc": {}}
        for c in caps:
            rep["delta"][str(c)] = {col: ci(self.d(c, col), level, n_boot, seed) for col in ("orig", "strict")}
            ccap = self.cand_tight if c == self.tight else c
            rep["trunc"][str(c)] = {"cand": float(trunc_vec(self.cand, self.ids, ccap).mean()),
                                    "parent": float(trunc_vec(self.parent, self.ids, c).mean())}
        dT, dH = self.d(self.tight), self.d(self.H)
        Lp, Lc = self.recovery("parent"), self.recovery("cand")
        rep["L_parent"], rep["L_cand"] = ci(Lp, level, n_boot, seed), ci(Lc, level, n_boot, seed)
        rep["shrink"] = ci(dT - dH, level, n_boot, seed)                      # Δ_tight − Δ_H
        rep["identity_residual"] = float(np.max(np.abs((dT - dH) - (Lp - Lc)))) if len(self.ids) else 0.0
        rep["bf"] = ci(matrix(self.cand, self.ids, self.bf_cap, "bf") - matrix(self.parent, self.ids, self.bf_cap, "bf"),
                       level, n_boot, seed)
        rep["bf_cap"] = self.bf_cap
        rep["improvement"] = ci(self.improvement_vec(), level, n_boot, seed)
        rep["sign_flip"] = {"delta_H_strict": sign_flip(dH, n_boot, seed),
                            "improvement": sign_flip(self.improvement_vec(), n_boot, seed)}
        rep["bounds_H"] = self.bounds_H()
        rep["cells"] = self.cells()
        rep["state_table"] = {str(c): self.state_table(c) for c in caps}
        rep["verdict"] = improvement_verdict(rep)
        return rep


def improvement_verdict(rep: dict) -> dict:
    """'Improvement' needs BOTH (02 E1 L94, F1 L170; author's hard constraint RP L21 / PP:187): the 95% lower bound of
    mean(Δ_H,i − T_parent,i(H)) > 0, and the BF-64k difference agrees (95% lower bound > 0). The design writes
    "95% 下界" here and "单侧 95%" where it means one-sided (H0, branch R), so these are the lower ends of the
    two-sided 95% intervals (impl-00 round 1, codex #10 / claude M5). A shorter answer or less truncation alone is
    never evidence of improvement."""
    imp, bfc = rep["improvement"], rep["bf"]
    a, b = imp["lo"] > 0, bfc["lo"] > 0
    return {"improved": bool(a and b), "residual_rule": bool(a), "bf_agrees": bool(b), "bound": "two-sided 95% lower",
            "note": "improvement" if (a and b) else ("strict passes, BF does not: not an improvement (reported apart)"
                                                     if a else "no improvement shown")}


# ---------------------------------------------------------------- equivalence reading (two columns, fw-review #57-#65)
def two_column(c90: dict, c95: dict, delta: float) -> str:
    """02 L20: direction column = does the 95% CI contain 0; size column = is the 90% CI entirely inside ±δ
    (practically equivalent / small) or the 95% CI entirely outside ±δ (beyond practical size); otherwise the size is
    unresolved (impl-00 round 1: 'significant' and 'beyond δ' are kept apart)."""
    if c95["lo"] > 0 or c95["hi"] < 0:
        sign = "positive" if c95["lo"] > 0 else "negative"
        if (sign == "positive" and c95["lo"] > delta) or (sign == "negative" and c95["hi"] < -delta):
            return f"{sign}, beyond ±{delta:.2g}"
        if -delta < c90["lo"] and c90["hi"] < delta:
            return f"{sign}, within ±{delta:.2g} (practically small)"
        return f"{sign}, size unresolved (CI crosses ±{delta:.2g})"
    if -delta < c90["lo"] and c90["hi"] < delta:
        return f"equivalent within ±{delta:.2g}"
    return "unresolved"


# ---------------------------------------------------------------- calibration (A-3)
def cross_seed_test(m42: dict, m43: dict, H: int = K64, level: float = 0.95, aa_level: float = 0.99,
                    n_boot: int = 2000, seed: int = 42, bf_cap: int = K64) -> dict:
    """Known-answer test (02 E3, A-3): pseudo-candidate = the independent A/A seed (fw01.e1 AA_SEED = 542; the design
    wrote 43, which would share sample seeds 43..45 with seed 42's block, impl-00 round 1) read at 32k in the tight
    column and at H in the wide one, parent = seed 42 (a pure-release 'edit'). Pass = Δ_H 95% CI contains 0,
    (shrink − Δ_tight) 95% CI contains 0, BF difference 95% CI contains 0. A/A (same caps): Δ_16k, Δ_H and
    L_42 − L_AA 99% CIs contain 0. Argument m43 = the A/A seed's records."""
    pseudo = Pair(cand=m43, parent=m42, tight=K16, cand_tight=K32, H=H, bf_cap=bf_cap)   # C-m4: bf_cap through
    dT, dH = pseudo.d(K16), pseudo.d(H)
    # shrink from the recovery path L_parent − L_cand (agy MINOR-5: dT − dH made the check an identity that never
    # exercised recovery()); per item it must equal dT − dH, which is reported as a code check
    shrink = pseudo.recovery("parent") - pseudo.recovery("cand")
    out = {"pseudo": {"delta_tight": ci(dT, level, n_boot, seed), "delta_H": ci(dH, level, n_boot, seed),
                      "shrink_minus_delta_tight": ci(shrink - dT, level, n_boot, seed),
                      "bf": ci(matrix(m43, pseudo.ids, bf_cap, "bf") - matrix(m42, pseudo.ids, bf_cap, "bf"), level,
                               n_boot, seed),
                      "cells": pseudo.cells()}}
    aa = Pair(cand=m43, parent=m42, tight=K16, H=H, bf_cap=bf_cap)
    out["aa"] = {"delta_16k": ci(aa.d(K16), aa_level, n_boot, seed), "delta_H": ci(aa.d(H), aa_level, n_boot, seed),
                 "L42_minus_L43": ci(aa.recovery("parent") - aa.recovery("cand"), aa_level, n_boot, seed),
                 "cells": aa.cells()}
    out["identity_max_abs"] = float(np.max(np.abs(shrink - (dT - dH)))) if len(dT) else 0.0
    p = out["pseudo"]
    out["pass"] = {"shrink_identity": out["identity_max_abs"] < 1e-9,
                   "pseudo_delta_H": contains_zero(p["delta_H"]),
                   "pseudo_shrink_vs_delta_tight": contains_zero(p["shrink_minus_delta_tight"]),
                   "pseudo_bf": contains_zero(p["bf"]),
                   "aa_delta_16k": contains_zero(out["aa"]["delta_16k"]),
                   "aa_delta_H": contains_zero(out["aa"]["delta_H"]),
                   "aa_L": contains_zero(out["aa"]["L42_minus_L43"])}
    out["passed"] = all(out["pass"].values())
    return out


def same_trajectory_check(recs: dict, lo: int = K16, hi: int = K32) -> dict:
    """K2 unit check (not a calibration): the same trajectory read at `hi` vs `lo` recovers every lo-truncated sample
    that finished by hi, and a sample that finished before `lo` never changes state between caps."""
    flips_early, recovered, should = 0, 0, 0
    for samples in recs.values():
        for s in samples:
            if finished(s, lo):
                flips_early += int(state(s, lo) != state(s, hi))
            elif finished(s, hi):
                should += 1
                recovered += int(state(s, hi) != "trunc")
    return {"early_flips": flips_early, "recovered": recovered, "recoverable": should,
            "recovery_rate": (recovered / should) if should else None}


# ---------------------------------------------------------------- residual budget calibration (δ_B)
def delta_B_check(recs: dict, ids: list, lo: int = K64, hi: int | None = None, delta_B: float = 0.5,
                  level: float = 0.95, n_boot: int = 2000, seed: int = 42) -> dict:
    """δ_B (03 §3.1): the strict-accuracy increment from `lo` (64k) to `hi` (B_max) on the same trajectories, in
    accuracy POINTS (×100). 64k counts as non-binding when the one-sided upper bound of the increment < δ_B."""
    hi = hi or max(int(s["n_tok"]) for i in ids for s in recs[i])
    inc = (matrix(recs, ids, hi) - matrix(recs, ids, lo)) * 100.0
    c = ci(inc, level, n_boot, seed)
    return {"lo": lo, "hi": hi, "increment_points": c, "non_binding": bool(c["hi1"] < delta_B), "delta_B": delta_B}
