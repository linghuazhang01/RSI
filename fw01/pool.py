"""FW-01 E2: the generation-1 candidate pool (K3).

Design: 02_experiment_plan.md E2 (readings W_K, Y, raw gain; cross-fitting; nested bootstrap conditional on the six
screens; branches R > R' > Z > U; three-arm Holm family; Q3 feasibility), E3(b) (Q2 mechanism readings, split-half
reliability, length evidence); 03_method.md §3.3a.

Inputs (written by fw01.score):
    parent = {item_id: [sample, ...]}                 # M_0, 16 samples per item (4 seed blocks of 4), ladder records
    cands  = [{"group": 1..6, "arm": "E0" | "script" | "random", "cid": str, "order": int, "usable": bool,
               "items": {item_id: [sample, ...]}}, ...]   # 4 samples (seed block 0) on P_sel ∪ P_eval
    sel_ids, eval_ids                                 # P_sel, P_eval (250 each, disjoint)

All gains are in accuracy POINTS (×100) so they compare directly with δ_D = 0.5.
Rules (who selects): orig16 = the original 16k scorer, parent read on its 4 aligned samples (seed block 0) as the
original gate did; strict16 = 16k, cap counts as wrong; strict64 = 64k, cap counts as wrong (parent: all 16 samples).
Readout (what the winner is worth): the strict 64k gain on the other block, parent on all 16 samples.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from fw01 import ladder as LD

RULES = {"orig16": (LD.K16, "orig", "aligned"), "strict16": (LD.K16, "strict", "all"),
         "strict64": (LD.K64, "strict", "all")}
# same-view companions of the three rules (impl-00 round 1, codex #7 / claude M4): the main rules read the parent on
# different views (orig16 on the 4 aligned samples as the original gate did, the strict rules on all 16), so
# H2_scoring mixes the scoring change with a parent-noise change. These hold the view fixed; secondary readings only.
SAME_VIEW = {"orig16_all": (LD.K16, "orig", "all"), "strict16_al": (LD.K16, "strict", "aligned"),
             "strict64_al": (LD.K64, "strict", "aligned")}
READOUT = (LD.K64, "strict", "all")
READOUT_BF = (LD.K64, "bf", "all")      # BF-64k readout of the same winners (R needs it: BF / strict intersection)
ARMS = ("E0", "script", "random")
DIAG_ARMS = ("zero", "shorten")   # shorten = lite S1 positive control, read only by fw01/lite.py      # zero_like adapter through the LoRA path (A/A diagnostic, group 1): never in W / Y / Holm
ALIGNED_BLOCK = 4          # samples per seed block; parent block 0 = j 0..3 = the candidates' samples
# E2 decision rule version (audit-01, 2026-12-05; run_report 偏离设计 #19-#20). The calibration file
# (fw01/calibrate.py) and the frozen confirm list carry it; analyze e2 refuses a mismatch.
RULE_VERSION = "fw01-e2-rule-v2 (audit-01 2026-12-05): Z on the widest of three upper bounds + calibration; R' = confirmed"
CALIB_MAX_ERR = 0.05       # the calibrated rule's error rate must not exceed the nominal 5% (user, 2026-12-05)
T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812}


def _parent_view(parent: dict, which: str) -> dict:
    if which == "aligned":
        return {i: [s for s in ss if int(s["j"]) < ALIGNED_BLOCK] for i, ss in parent.items()}
    return parent


@dataclass
class Pool:
    parent: dict
    cands: list
    sel_ids: list
    eval_ids: list
    n_boot: int = 2000
    seed: int = 42

    def __post_init__(self):
        self.groups = sorted({c["group"] for c in self.cands})
        # W_4 is defined on exactly 4 candidates per arm (02 E2); a budget cut that leaves 2 random candidates would
        # make W4_random a W_2 compared against E0's W_4 (impl-00 round 2, codex MAJOR-5 / claude N7). An arm is
        # either run with 4 candidates in a group or not run there (0); E0 needs at least 4 sessions for W_4.
        for g in self.groups:
            for arm in ("script", "random"):
                n = sum(1 for c in self.cands if c["group"] == g and c["arm"] == arm)
                if n not in (0, 4):
                    raise ValueError(f"group {g}, arm {arm}: {n} candidates; W_4 needs exactly 4 "
                                     f"(or 0 = arm not run in this group)")
            n0 = sum(1 for c in self.cands if c["group"] == g and c["arm"] == "E0")
            if n0 < 4:
                raise ValueError(f"group {g}: {n0} E0 sessions; W_4 needs at least 4")
        self.blocks = {"sel": list(self.sel_ids), "eval": list(self.eval_ids)}
        assert not set(self.sel_ids) & set(self.eval_ids), "P_sel and P_eval must be disjoint"
        # D[(rule|readout, block)] = matrix [n_cands, n_items] of per-item paired differences (points); NaN rows for
        # unusable candidates (never selectable, Y = 0)
        self.D = {}
        specs = dict(RULES, **SAME_VIEW, readout=READOUT, readout_bf=READOUT_BF)
        for name, (cap, col, pv) in specs.items():
            par = _parent_view(self.parent, pv)
            for b, ids in self.blocks.items():
                pvec = LD.matrix(par, ids, cap, col)
                rows = []
                for c in self.cands:
                    if not c.get("usable"):
                        rows.append(np.full(len(ids), np.nan))
                    else:
                        rows.append((LD.matrix(c["items"], ids, cap, col) - pvec) * 100.0)
                self.D[(name, b)] = np.array(rows, dtype=float)

    @classmethod
    def from_matrices(cls, cands: list, D: dict, sel_ids: list, eval_ids: list, n_boot: int = 2000,
                      seed: int = 42) -> "Pool":
        """A Pool on given per-item difference matrices D[(rule|readout, block)] (fw01/calibrate.py: synthetic data
        through the same selection, bootstrap and decision code as the real analysis). No records, no parent."""
        self = object.__new__(cls)
        self.parent, self.cands, self.n_boot, self.seed = {}, list(cands), int(n_boot), int(seed)
        self.sel_ids, self.eval_ids = list(sel_ids), list(eval_ids)
        self.groups = sorted({c["group"] for c in self.cands})
        self.blocks = {"sel": self.sel_ids, "eval": self.eval_ids}
        self.D = D
        return self

    # ------------------------------------------------------------ indices
    def idx(self, group: int, arm: str) -> list[int]:
        rows = [(c.get("order", 0), k) for k, c in enumerate(self.cands) if c["group"] == group and c["arm"] == arm]
        return [k for _, k in sorted(rows)]

    # ------------------------------------------------------------ core: winners and W
    @staticmethod
    def _winner(sel_gain: np.ndarray, members: list[int]) -> int | None:
        """argmax of the selection gain among usable members with a STRICTLY positive gain (ties: earlier member)."""
        best, bk = 0.0, None
        for k in members:
            g = sel_gain[k]
            if not np.isnan(g) and g > best:
                best, bk = g, k
        return bk

    def _fold_W(self, means: dict, rule: str, members: list[int], s: str, e: str,
                readout: str = "readout") -> tuple[float, int | None]:
        w = self._winner(means[(rule, s)], members)
        return (0.0 if w is None else float(means[(readout, e)][w])), w

    def _W(self, means: dict, rule: str, members: list[int], readout: str = "readout") -> float:
        """2-fold cross-fitted K-choose-1 policy gain (select on one block, read on the other, then swap)."""
        a, _ = self._fold_W(means, rule, members, "sel", "eval", readout)
        b, _ = self._fold_W(means, rule, members, "eval", "sel", readout)
        return 0.5 * (a + b)

    def _W_fold(self, means: dict, rule: str, members: list[int], s: str, e: str) -> float:
        return self._fold_W(means, rule, members, s, e)[0]

    def _W_K(self, means: dict, rule: str, members: list[int], K: int) -> float:
        """W_K: members exactly K -> W; more than K (E0's 8 at K = 4) -> mean over all C(n, K) subsets."""
        if len(members) <= K:
            return self._W(means, rule, members)
        subs = list(itertools.combinations(members, K))
        return self._W_subsets(means, rule, subs)

    @staticmethod
    def _W_subsets(means: dict, rule: str, subs, readout: str = "readout") -> float:
        """mean over subsets of _W(means, rule, subset), vectorized (audit-02 V2-m2: the calibration speed). Same
        winner rule as _winner: the strictly positive maximum, ties to the earlier member, NaN (unusable) never
        selected; no winner -> 0; the same floats in the same order as the per-subset loop (a test checks equality)."""
        if len(subs) == 0:
            return float("nan")
        S = np.asarray(subs, dtype=np.intp)
        rows = np.arange(S.shape[0])
        folds = []
        for s, e in (("sel", "eval"), ("eval", "sel")):
            G = means[(rule, s)][S]
            G = np.where(np.isnan(G), -np.inf, G)
            w = np.argmax(G, axis=1)
            ok = G[rows, w] > 0
            val = np.where(ok, means[(readout, e)][S[rows, w]], 0.0)
            folds.append(val.astype(float))
        return float(np.mean(0.5 * (folds[0] + folds[1])))

    def _Y(self, means: dict, members: list[int], cf: bool = False) -> float:
        """Mean split-gate gain per editing opportunity: Y = 1[Δ_sel,64k > 0]·Δ_eval,64k; unusable = 0.
        Main reading (02 E2 L106, 03 SP3): the fixed split, P_sel selects and P_eval reads. cf = True: the 2-fold
        cross-fitted Y_cf, a pre-registered sensitivity (02 L108; impl-00 round 1, codex #8)."""
        folds = (("sel", "eval"), ("eval", "sel")) if cf else (("sel", "eval"),)
        ys = []
        for k in members:
            yk = []
            for s, e in folds:
                g = means[("strict64", s)][k]
                yk.append(0.0 if (np.isnan(g) or g <= 0) else float(means[("readout", e)][k]))
            ys.append(np.mean(yk))
        return float(np.mean(ys)) if ys else float("nan")

    def _means(self, item_idx: dict | None = None, rows: np.ndarray | None = None) -> dict:
        """Per-candidate mean differences per (rule, block); item_idx = bootstrap item indices per block. A matrix
        shared by several keys (fw01/calibrate.py passes one matrix as rule and readout) is averaged once."""
        out, done = {}, {}
        for key, M in self.D.items():
            memo = (id(M), key[1])
            if memo in done:
                out[key] = done[memo]
                continue
            X = M if rows is None else M[rows]
            if item_idx is not None:
                X = X[:, item_idx[key[1]]]
            with np.errstate(invalid="ignore"):
                out[key] = done[memo] = X.mean(axis=1)
        return out

    # statistics that can be computed alone (stats(only=...); audit-02 V2-m2: the calibration needs only these, through
    # the same helpers as the full stats)
    ONLY = ("W8_E0_strict64", "E0_minus_script_W4", "E0_minus_random_W4")

    def _stat_W8(self, means: dict, rule: str, member_map: dict | None, readout: str = "readout") -> float:
        """W_8 of E0 under `rule`, mean over the groups (readout "truth" = the true gains, fw01/calibrate.py)."""
        return float(np.mean([self._W(means, rule, self._members(g, "E0", member_map), readout) for g in self.groups]))

    def _w4_side(self, means: dict, arm: str, member_map: dict | None):
        """f(g, side) = W_4^64 of `side` in group g for the difference E0 − arm (E0 − random uses the "4r" subsets)."""
        return (lambda g, a: self._W4(means, "strict64", g, a, member_map,
                                      "4r" if (a == "E0" and arm == "random") else 4))

    def stats(self, means: dict, member_map: dict | None = None, only: tuple | None = None) -> dict:
        """Group means of W_8 (E0, three rules), W_4 (three arms, strict64 and the other rules), Y per arm.
        only = a subset of Pool.ONLY: just those statistics, computed by the same helpers (calibration speed)."""
        if only is not None:
            bad = set(only) - set(self.ONLY)
            if bad:
                raise ValueError(f"stats(only=...) supports {self.ONLY}, not {sorted(bad)}")
            out = {}
            for k in only:
                if k == "W8_E0_strict64":
                    out[k] = self._stat_W8(means, "strict64", member_map)
                else:
                    arm = k.split("_")[2]
                    out[k] = self._diff(member_map, arm, self._w4_side(means, arm, member_map))
            return out
        out = {}
        for rule in RULES:
            out[f"W8_E0_{rule}"] = self._stat_W8(means, rule, member_map)
            for arm in ARMS:
                out[f"W4_{arm}_{rule}"] = float(np.mean([self._W4(means, rule, g, arm, member_map)
                                                         for g in self.groups if self._members(g, arm, member_map)]
                                                        or [np.nan]))
        # the W_8^64 policy read out in the BF-64k column (the winners' BF / strict intersection, 02 E2 branch R)
        out["W8_E0_strict64_bf"] = float(np.mean([self._W(means, "strict64", self._members(g, "E0", member_map),
                                                          "readout_bf") for g in self.groups]))
        for arm in ARMS:
            for cf, nm in ((False, "Y"), (True, "Ycf")):
                out[f"{nm}_{arm}"] = float(np.mean([self._Y(means, self._members(g, arm, member_map), cf)
                                                    for g in self.groups if self._members(g, arm, member_map)]
                                                   or [np.nan]))
        out["H2_main"] = out["W8_E0_strict64"] - out["W8_E0_orig16"]
        out["H2_scoring"] = out["W8_E0_strict16"] - out["W8_E0_orig16"]
        out["H2_cap"] = out["W8_E0_strict64"] - out["W8_E0_strict16"]
        # same-view decomposition (secondary): every rule on the aligned 4 samples, then every rule on all 16
        for rule in SAME_VIEW:
            out[f"W8_E0_{rule}"] = float(np.mean([self._W(means, rule, self._members(g, "E0", member_map))
                                                  for g in self.groups]))
        out["H2_main_aligned"] = out["W8_E0_strict64_al"] - out["W8_E0_orig16"]      # claude N8
        out["H2_scoring_aligned"] = out["W8_E0_strict16_al"] - out["W8_E0_orig16"]
        out["H2_cap_aligned"] = out["W8_E0_strict64_al"] - out["W8_E0_strict16_al"]
        out["H2_scoring_all16"] = out["W8_E0_strict16"] - out["W8_E0_orig16_all"]
        out["H2_cap_all16"] = out["W8_E0_strict64"] - out["W8_E0_strict16"]
        out["H2_main_all16"] = out["W8_E0_strict64"] - out["W8_E0_orig16_all"]
        # per-fold W_8^64 (the two directions of the cross-fit, reported apart)
        for s, e in (("sel", "eval"), ("eval", "sel")):
            out[f"W8_E0_strict64_fold_{s}"] = float(np.mean([self._W_fold(means, "strict64",
                                                                          self._members(g, "E0", member_map), s, e)
                                                             for g in self.groups]))
        # the three-arm differences: per group, over the groups where both arms ran (impl-00 round 2: a budget cut
        # that drops an arm in some groups must not compare E0 over 6 groups with the arm over fewer)
        for arm in ("script", "random"):
            f = self._w4_side(means, arm, member_map)
            out[f"E0_minus_{arm}_W4"] = self._diff(member_map, arm, f)
            # the two sides apart (group means over the same common groups), for the small-sample sensitivity
            gs = [g for g in self.groups if self._members(g, arm, member_map) and self._members(g, "E0", member_map)]
            out[f"_part_E0_vs_{arm}_W4"] = float(np.mean([f(g, "E0") for g in gs])) if gs else float("nan")
            out[f"_part_{arm}_W4"] = float(np.mean([f(g, arm) for g in gs])) if gs else float("nan")
            for cf, nm in ((False, "Y"), (True, "Ycf")):
                out[f"E0_minus_{arm}_{nm}"] = self._diff(member_map, arm, lambda g, a: self._Y(
                    means, self._members(g, a, member_map), cf))
        return out

    def _diff(self, member_map: dict | None, arm: str, f) -> float:
        gs = [g for g in self.groups if self._members(g, arm, member_map) and self._members(g, "E0", member_map)]
        return float(np.mean([f(g, "E0") - f(g, arm) for g in gs])) if gs else float("nan")

    def common_groups(self, arm: str) -> list[int]:
        return [g for g in self.groups if self.idx(g, arm) and self.idx(g, "E0")]

    def _members(self, g: int, arm: str, member_map: dict | None) -> list[int]:
        return member_map[(g, arm)] if member_map is not None else self.idx(g, arm)

    def _W4(self, means: dict, rule: str, g: int, arm: str, member_map: dict | None, key=4) -> float:
        """W_4 of one arm in one group. A bootstrap replicate gives E0's 4-tuples explicitly: key 4 = the subsets of
        its 8-from-8 draw with 4 distinct sessions (W4_E0 and E0 − script), key "4r" = the same subsets carrying
        random's 4-from-4 index pattern (E0 − random); see _resample_members."""
        mm = member_map or {}
        subs = mm.get((g, arm, key), mm.get((g, arm, 4)))
        if subs is not None:
            return self._W_subsets(means, rule, subs)
        mem = self._members(g, arm, member_map)
        if arm != "E0" and len(mem) != 4:
            raise ValueError(f"W_4 of {arm} in group {g} needs exactly 4 members, got {len(mem)}")
        return self._W_K(means, rule, mem, 4)

    @staticmethod
    def _resample_members(base: dict, rng, need_w4: bool = True) -> dict:
        """Session resampling of one bootstrap replicate (impl-00 round 2: codex CRITICAL-2, claude N1, agy R2-M1;
        the scheme was chosen by a coverage simulation of five candidates, run_report 偏离设计 #17):
        - script: the 4 locked grid points of a group are fixed, not sampled sessions -> kept as they are;
        - E0: ONE 8-from-8 draw m8 per group, shared by W_8, Y and W_4, so W_4 keeps the full session variance
          (round 1's per-subset 4-from-4 on the original 8 collapsed it). W_4(E0) and E0 − script average over the
          4-position subsets of m8 whose 4 sessions are distinct (key (g, "E0", 4); the same shape as script's 4
          distinct points, so the difference is not shifted by duplicate shrinkage on one side only);
        - random: 4 from 4 with an index pattern idx4 drawn once per group; E0 − random applies the same idx4 to each
          shuffled distinct subset of m8 (key (g, "E0", "4r")), so both sides carry the same duplicate shrinkage."""
        mm = {}
        for g in sorted({g for g, _ in base}):
            idx4 = rng.integers(0, 4, 4)
            for arm in ("script", "random"):
                mem = list(base.get((g, arm), []))
                if arm == "script" or not mem:
                    mm[(g, arm)] = mem
                    continue
                if len(mem) != 4:
                    raise ValueError(f"random in group {g}: {len(mem)} candidates, W_4 needs exactly 4")
                mm[(g, arm)] = [mem[i] for i in idx4]
            for arm in [a for (gg, a) in base if gg == g and a not in ("script", "random")]:
                mem = list(base[(g, arm)])
                if not mem:
                    mm[(g, arm)] = []
                    continue
                n = len(mem)
                i8 = rng.integers(0, n, n)
                m8 = [mem[i] for i in i8]
                mm[(g, arm)] = m8
                if arm != "E0":
                    continue
                if not need_w4 and not mm.get((g, "random")):
                    continue        # W_8 only and no random draw below: nothing here consumes rng (V2-m2 speed)
                # the 4-position subsets of m8 with 4 distinct sessions (all of them if none), as index arrays (rows =
                # subsets; vectorized, V2-m2; the same subsets, order and random stream as the former list version)
                pos = _positions(n)
                vals = i8[pos]
                if pos.shape[1] == 4:
                    sv = np.sort(vals, axis=1)
                    keep = np.all(sv[:, 1:] != sv[:, :-1], axis=1)
                else:
                    keep = np.zeros(len(pos), dtype=bool)
                dist = pos[keep] if keep.any() else pos
                m8a = np.asarray(m8, dtype=np.intp)
                mm[(g, arm, 4)] = m8a[dist]
                if mm.get((g, "random")):
                    perm = np.argsort(rng.random((len(dist), 4)), axis=1)
                    mm[(g, arm, "4r")] = m8a[np.take_along_axis(dist, perm, axis=1)[:, idx4]]
        return mm

    # ------------------------------------------------------------ nested bootstrap (conditional on the 6 screens)
    def bootstrap(self, only: tuple | None = None) -> dict:
        """Within each group resample sessions per arm (_resample_members: E0 and random with replacement, the locked
        script points fixed) and resample P_sel / P_eval items (one draw per replicate, shared by every candidate and
        the parent); every replicate re-selects winners. only = stats(only=...) keys (the calibration): the same
        random stream and the same per-key numbers as the full bootstrap, without the other statistics."""
        rng = np.random.default_rng(self.seed)
        n_s, n_e = len(self.sel_ids), len(self.eval_ids)
        point = self.stats(self._means(), only=only)
        draws = {k: [] for k in point}
        base = {(g, a): self.idx(g, a) for g in self.groups for a in ARMS}
        need_w4 = only is None or any(k != "W8_E0_strict64" for k in only)
        for _ in range(self.n_boot):
            item_idx = {"sel": rng.integers(0, n_s, n_s), "eval": rng.integers(0, n_e, n_e)}
            mm = self._resample_members(base, rng, need_w4)
            # resampled sessions are copies of the same candidate: break ties by position, not identity
            st = self._stats_resampled(self._means(item_idx), mm, only)
            for k, v in st.items():
                draws[k].append(v)
        out = {}
        for k, v in point.items():
            b = np.array(draws[k], dtype=float)
            b = b[~np.isnan(b)]
            n = int(b.size)
            out[k] = {"est": v, "lo": _q(b, .025), "hi": _q(b, .975), "lo90": _q(b, .05), "hi90": _q(b, .95),
                      "lo1": _q(b, .05), "hi1": _q(b, .95), "n_boot": n,
                      # percentile-bootstrap p-values with the (k + 1) / (n + 1) floor (a bootstrap p is never 0;
                      # its Monte-Carlo resolution is 1 / (n + 1)): one-sided "> 0" / "< 0", two-sided = 2 min(...)
                      "p_gt0": float(((b <= 0).sum() + 1) / (n + 1)) if n else float("nan"),
                      "p_lt0": float(((b >= 0).sum() + 1) / (n + 1)) if n else float("nan"),
                      "p_resolution": (1.0 / (n + 1)) if n else None}
            out[k]["p_two"] = min(1.0, 2 * min(out[k]["p_gt0"], out[k]["p_lt0"]))
        if only is None:
            out.update(self._small_sample_sensitivity(point, draws))
        return out

    def _small_sample_sensitivity(self, point: dict, draws: dict) -> dict:
        """Reported only, NOT in the Holm family and never used by a branch (impl-00 round 2, fixed before the one
        look): the session-resampled sides of E0 − script / E0 − random spread by sqrt(n / (n − 1)) about their
        bootstrap means (E0 n = its sessions per group, random n = 4; script fixed). A coverage simulation of the
        design's percentile interval gave 0.77-0.91 for a nominal 0.95 (run_report 偏离设计 #17); this variant gave
        0.79-0.94. The post-method stage reads both."""
        n0 = min((len(self.idx(g, "E0")) for g in self.groups), default=8)
        f0 = math.sqrt(n0 / (n0 - 1)) if n0 > 1 else 1.0
        out = {}
        for arm, fa in (("script", 1.0), ("random", math.sqrt(4 / 3))):
            e = np.array(draws.get(f"_part_E0_vs_{arm}_W4", []), dtype=float)
            a = np.array(draws.get(f"_part_{arm}_W4", []), dtype=float)
            ok = ~(np.isnan(e) | np.isnan(a))
            e, a = e[ok], a[ok]
            if not e.size:
                continue
            x = (e.mean() + f0 * (e - e.mean())) - (a.mean() + fa * (a - a.mean()))
            n = int(x.size)
            r = {"est": point.get(f"E0_minus_{arm}_W4"), "lo": _q(x, .025), "hi": _q(x, .975), "lo90": _q(x, .05),
                 "hi90": _q(x, .95), "n_boot": n, "factors": {"E0": f0, arm: fa},
                 "p_gt0": float(((x <= 0).sum() + 1) / (n + 1)), "p_lt0": float(((x >= 0).sum() + 1) / (n + 1)),
                 "role": "sensitivity only (not in the Holm family, no branch reads it)"}
            r["p_two"] = min(1.0, 2 * min(r["p_gt0"], r["p_lt0"]))
            out[f"E0_minus_{arm}_W4_small_sample"] = r
        return out

    def _stats_resampled(self, means: dict, member_map: dict, only: tuple | None = None) -> dict:
        return self.stats(means, member_map, only=only)

    def group_W8(self, rule: str = "strict64", means: dict | None = None) -> list[float]:
        """Per-group W_8 of E0 (point estimate), the values per_group() reports and conservative_upper reads."""
        means = self._means() if means is None else means
        return [self._W(means, rule, self.idx(g, "E0")) for g in self.groups]

    # ------------------------------------------------------------ per-group diagnostics
    def per_group(self) -> list[dict]:
        """Winners per rule and fold, and the replay classification: same winner / switched / one side accepts /
        both reject (02 E3(b))."""
        means = self._means()
        rows = []
        for g in self.groups:
            mem = self.idx(g, "E0")
            row = {"group": g, "n_E0": len(mem), "usable_E0": sum(1 for k in mem if self.cands[k].get("usable"))}
            for s, e in (("sel", "eval"), ("eval", "sel")):
                ws = {}
                for rule in RULES:
                    w, k = self._fold_W(means, rule, mem, s, e)
                    ws[rule] = {"winner": self.cands[k]["cid"] if k is not None else None, "readout": w}
                row[f"fold_{s}"] = ws
                row[f"fold_{s}"]["replay"] = _classify(ws["orig16"]["winner"], ws["strict64"]["winner"])
            for rule in RULES:
                row[f"W8_{rule}"] = self._W(means, rule, mem)
            rows.append(row)
        return rows

    def length_evidence(self, cand_by_cid: dict | None = None) -> list[dict]:
        """Per group and fold, the three rules' winners vs the parent: 16k truncation rate, parent recovery at 64k on
        the readout block, strict 64k gain (02 E3(b) 长度证据; novelty round 2 #6)."""
        cand_by_cid = cand_by_cid or {c["cid"]: c for c in self.cands}
        means = self._means()
        out = []
        for g in self.groups:
            mem = self.idx(g, "E0")
            for s, e in (("sel", "eval"), ("eval", "sel")):
                ids = self.blocks[e]
                for rule in RULES:
                    w, k = self._fold_W(means, rule, mem, s, e)
                    if k is None:
                        out.append({"group": g, "fold": s, "rule": rule, "winner": None})
                        continue
                    c = self.cands[k]
                    pair = LD.Pair(cand=c["items"], parent=self.parent, ids=ids)
                    out.append({"group": g, "fold": s, "rule": rule, "winner": c["cid"],
                                "trunc16_cand": float(LD.trunc_vec(c["items"], ids, LD.K16).mean()),
                                "trunc16_parent": float(LD.trunc_vec(self.parent, ids, LD.K16).mean()),
                                "L_parent": float(pair.recovery("parent").mean() * 100),
                                "L_cand": float(pair.recovery("cand").mean() * 100),
                                "gain64_strict": w, "cells": pair.cells()})
        return out

    def reliability(self) -> dict:
        """Split-half reliability per rule: across usable candidates, cov / corr of Δ_sel and Δ_eval (same rule)."""
        means = self._means()
        out = {}
        keep = np.array([c["arm"] not in DIAG_ARMS for c in self.cands], dtype=bool)
        for rule in RULES:
            a, b = means[(rule, "sel")], means[(rule, "eval")]
            m = ~(np.isnan(a) | np.isnan(b)) & keep
            if m.sum() > 2:
                out[rule] = {"n": int(m.sum()), "cov": float(np.cov(a[m], b[m])[0, 1]),
                             "corr": float(np.corrcoef(a[m], b[m])[0, 1])}
            # −5pp trimmed (02 L139): candidates whose Δ_sel under this rule is below −5 points (crashes) left out
            mt = m & (np.nan_to_num(a, nan=-1e9) >= -5.0)
            if mt.sum() > 2:
                out[rule + "_trim5"] = {"n": int(mt.sum()), "cov": float(np.cov(a[mt], b[mt])[0, 1]),
                                        "corr": float(np.corrcoef(a[mt], b[mt])[0, 1])}
        return out

    def false_promotion(self, arm: str = "E0") -> dict:
        """P(Δ_eval,64k ≤ 0 | Δ_sel > 0) per rule, both folds pooled (agy)."""
        means = self._means()
        out = {}
        mem = [k for g in self.groups for k in self.idx(g, arm)]
        for rule in RULES:
            num = den = 0
            for s, e in (("sel", "eval"), ("eval", "sel")):
                for k in mem:
                    gs = means[(rule, s)][k]
                    if not np.isnan(gs) and gs > 0:
                        den += 1
                        num += int(means[("readout", e)][k] <= 0)
            out[rule] = {"passed": den, "false": num, "rate": (num / den) if den else None}
        return out

    def usability(self) -> dict:
        """V (usable rate), over-selection rate (usable with Δ_sel,64k > 0), post-pass gain; raw proposal gains on P_sel
        (all three columns; −5pp-trimmed version as a sensitivity)."""
        means = self._means()
        out = {}
        for arm in ARMS:
            mem = [k for g in self.groups for k in self.idx(g, arm)]
            if not mem:
                continue
            us = [k for k in mem if self.cands[k].get("usable")]
            passed = [k for k in us if means[("strict64", "sel")][k] > 0]
            passed_e = [k for k in us if means[("strict64", "eval")][k] > 0]
            raw = {r: [float(means[(r, "sel")][k]) for k in us] for r in RULES}
            out[arm] = {"n": len(mem), "usable": len(us), "V": len(us) / len(mem),
                        "over_selection": (len(passed) / len(us)) if us else None,
                        "over_selection_ub95": _wilson_ub(len(passed), len(us)) if us else None,
                        # the other cross-fit direction (P_eval selects); reported per fold (impl-00 round 1)
                        "over_selection_fold_eval": (len(passed_e) / len(us)) if us else None,
                        "over_selection_fold_eval_ub95": _wilson_ub(len(passed_e), len(us)) if us else None,
                        "post_pass_gain": float(np.mean([means[("readout", "eval")][k] for k in passed])) if passed else None,
                        "raw_gain_sel": {r: _desc(v) for r, v in raw.items()},
                        "raw_gain_sel_trim5": {r: _desc([x for x in v if x >= -5.0]) for r, v in raw.items()}}
        return out

    def confirm_list(self, max_n: int = 3) -> list[dict]:
        """E0 candidates whose Δ_eval (strict 64k) 95% lower bound > 0, at most `max_n`, sorted by the lower bound:
        they get the B_max × 4 re-scoring on the P_dev subset (02 E2 确认复评)."""
        out = []
        for g in self.groups:
            for k in self.idx(g, "E0"):
                c = self.cands[k]
                if not c.get("usable"):
                    continue
                d = self.D[("readout", "eval")][k] / 100.0
                cc = LD.ci(d, 0.95, self.n_boot, self.seed)
                if cc["lo"] > 0:
                    out.append({"cid": c["cid"], "group": g, "lo": cc["lo"] * 100, "mean": cc["mean"] * 100})
        return sorted(out, key=lambda x: -x["lo"])[:max_n]

    def zero_check(self) -> list[dict]:
        """zero_like adapters (arm 'zero'): the LoRA serving path with an all-zero update must read as the parent.
        Paired strict-64k difference on P_sel ∪ P_eval (points) with its 95% CI; a CI excluding 0 means the LoRA path
        itself shifts scores (diagnostic only; impl-00 round 1)."""
        out = []
        ids = list(self.sel_ids) + list(self.eval_ids)
        par = _parent_view(self.parent, "aligned")
        for c in self.cands:
            if c["arm"] not in DIAG_ARMS:
                continue
            if not c.get("usable"):
                out.append({"cid": c["cid"], "usable": False})
                continue
            d = LD.matrix(c["items"], ids, LD.K64, "strict") - LD.matrix(par, ids, LD.K64, "strict")
            cc = LD.ci(d, 0.95, self.n_boot, self.seed)
            out.append({"cid": c["cid"], "usable": True, "parent_view": "aligned (same seeds)",
                        "mean_points": cc["mean"] * 100, "lo": cc["lo"] * 100, "hi": cc["hi"] * 100,
                        "contains_zero": bool(cc["lo"] <= 0 <= cc["hi"])})
        return out

    def q3_feasibility(self, delta_D: float = 0.5) -> dict:
        """Variance components of per-session Y (E0) across the six groups (one-way random effects), and the number
        of paired opportunities n per cell that makes the 90% CI half-width of D ≤ δ_D, using Var(D) ≈ σ²_w / n
        (D = ½[(a − b) + (c − d)], four cells of n independent opportunities). Advice only, no threshold (02 E2)."""
        means = self._means()
        ys = {g: [] for g in self.groups}
        for g in self.groups:
            for k in self.idx(g, "E0"):
                # the main Y's fixed direction (P_sel selects, P_eval reads; impl-00 round 2, claude N8 / codex)
                gs = means[("strict64", "sel")][k]
                ys[g].append(0.0 if (np.isnan(gs) or gs <= 0) else float(means[("readout", "eval")][k]))
        allv = [v for g in self.groups for v in ys[g]]
        k = len(self.groups)
        n_bar = np.mean([len(ys[g]) for g in self.groups]) if self.groups else 0
        msw = np.mean([np.var(ys[g], ddof=1) for g in self.groups if len(ys[g]) > 1]) if allv else float("nan")
        msb = n_bar * np.var([np.mean(ys[g]) for g in self.groups], ddof=1) if k > 1 else float("nan")
        s2b = max((msb - msw) / n_bar, 0.0) if n_bar else float("nan")
        sw = math.sqrt(msw) if msw == msw else float("nan")
        need = math.ceil((1.645 * sw / delta_D) ** 2) if sw == sw and sw > 0 else None
        # D_{W4} is F3's main test (02 L172): its unit is an opportunity's W_4 (C(8,4)-subset mean), so its spread
        # across the six screens is the relevant SD (impl-00 round 1, claude MINOR1)
        w4 = [self._W_K(means, "strict64", self.idx(g, "E0"), 4) for g in self.groups if self.idx(g, "E0")]
        sw4 = float(np.std(w4, ddof=1)) if len(w4) > 1 else float("nan")
        need4 = math.ceil((1.645 * sw4 / delta_D) ** 2) if sw4 == sw4 and sw4 > 0 else None
        return {"sigma2_within": float(msw), "sigma2_between": float(s2b), "sd_within": sw,
                "opportunities_per_cell_for_90ci_halfwidth": need, "delta_D": delta_D,
                "W4_per_screen": w4, "sd_W4_across_screens": sw4,
                "opportunities_per_cell_for_90ci_halfwidth_W4": need4,
                "Y_direction": "fixed P_sel -> P_eval (the main Y)",
                "note": "approximation. Y: per-session spread. W4: the spread of ONE arm's W_4 across 6 screens (5 df); "
                        "it is a first estimate only and does not guarantee the half-width of the four-cell paired "
                        "D_W4 (whose cells are correlated through shared screens). The post-method design recomputes "
                        "it with the measured SD"}


_POS: dict = {}


def _positions(n: int) -> np.ndarray:
    """itertools.combinations(range(n), 4) as an array (n <= 4: the one row range(n)), cached."""
    if n not in _POS:
        _POS[n] = np.array(list(itertools.combinations(range(n), 4)) if n > 4 else [tuple(range(n))], dtype=np.intp)
    return _POS[n]


def _classify(w_orig, w_64) -> str:
    if w_orig is None and w_64 is None:
        return "both_reject"
    if w_orig is None or w_64 is None:
        return "one_side_accepts"
    return "same_winner" if w_orig == w_64 else "switched"


def _q(b: np.ndarray, p: float) -> float:
    return float(np.quantile(b, p)) if b.size else float("nan")


def _desc(v: list) -> dict:
    if not v:
        return {"n": 0}
    a = np.asarray(v, dtype=float)
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else None,
            "frac_positive": float((a > 0).mean())}


def _wilson_ub(x: int, n: int, z: float = 1.645) -> float:
    """One-sided 95% upper bound of a proportion (Wilson)."""
    if n == 0:
        return 1.0
    p = x / n
    c = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    return float(min(1.0, c))


# ---------------------------------------------------------------- Holm (three-arm family, 2 tests)
def holm(pvals: dict, alpha: float = 0.05) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, stop = len(items), {}, False
    for r, (k, p) in enumerate(items):
        thr = alpha / (m - r)
        rej = (not stop) and p <= thr
        stop = stop or not rej
        out[k] = {"p": p, "threshold": thr, "reject": rej}
    return out


def three_arm_family(boot: dict, alpha: float = 0.05, calib: dict | None = None) -> dict:
    """The pre-registered three-arm family (02 E2): W_4^64(E_0) − W_4^64(script) and − W_4^64(random), Holm over the 2
    two-sided bootstrap p-values; Y's two differences are secondary readings (reported, not in the family).
    status (audit-01 #1, user 2026-12-05): a Holm rejection is "confirmed" only when the calibration simulation found
    the family's null rejection rate <= CALIB_MAX_ERR for this design (calib["holm_ok"]); otherwise every difference
    is "exploratory" (point estimate and interval reported, no confirmed difference).
    audit-02 R2-4: a row never carries a bare "reject"; raw_reject = the Holm step-down result on the bootstrap p-values,
    status = the conclusion (confirmed / not rejected / exploratory), confirmed = (status == "confirmed")."""
    fam = {k: boot[k]["p_two"] for k in ("E0_minus_script_W4", "E0_minus_random_W4") if k in boot}
    h = holm(fam, alpha)
    ok = bool(calib and calib.get("holm_ok"))
    for k, v in h.items():
        v["raw_reject"] = bool(v.pop("reject"))
        v["status"] = ("confirmed" if v["raw_reject"] else "not rejected") if ok else "exploratory"
        v["confirmed"] = v["status"] == "confirmed"
    return {"family": h, "calibrated": ok,
            "calibration_note": None if ok else "no passing calibration for this design: the three-arm differences "
                                                "are exploratory (no confirmed difference)",
            "secondary": {k: boot[k] for k in ("E0_minus_script_Y", "E0_minus_random_Y") if k in boot}}


def conservative_upper(W64: dict, per_group_w8, n_boot: int, seed: int = 11) -> dict:
    """The three one-sided 95% upper bounds of W_8^64 (points) and their maximum (audit-01 #1, user 2026-12-05):
    nested = the nested bootstrap's 95% quantile (W64["hi1"]); group_resample = the 95% quantile of the mean of the 6
    per-group W_8 resampled with replacement; t = mean + t_{0.95, G-1} · sd / sqrt(G) over the per-group W_8.
    Fewer than 2 groups: the group bounds are +inf (no Z)."""
    pg = np.asarray(list(per_group_w8), dtype=float)
    pg = pg[~np.isnan(pg)]
    out = {"nested_hi1": float(W64["hi1"])}
    G = int(pg.size)
    if G >= 2:
        rng = np.random.default_rng(seed)
        gb = pg[rng.integers(0, G, (int(n_boot), G))].mean(axis=1)
        out["group_resample_hi1"] = float(np.quantile(gb, 0.95))
        out["t_hi1"] = float(pg.mean() + T95.get(G - 1, 1.645) * pg.std(ddof=1) / math.sqrt(G))
    else:
        out["group_resample_hi1"] = out["t_hi1"] = float("inf")
    out["n_groups"] = G
    out["max_hi1"] = max(out["nested_hi1"], out["group_resample_hi1"], out["t_hi1"])
    return out


# ---------------------------------------------------------------- branches (02 E2 决策规则; rule v2, audit-01)
def _conf_ok(confirmed: list[dict]) -> list[dict]:
    return [c for c in confirmed if c.get("strict_lo", -1) > 0 and c.get("bf_lo", -1) > 0]


def branch_conditions(W64: dict, delta_D: float, winner_bf_lo1: float | None, confirmed: list[dict],
                      upper: dict | None = None, calib: dict | None = None) -> list[str]:
    """The raw conditions of each branch, before priority (several can hold at once; decide_branch takes the first)."""
    lo1 = W64["lo1"]
    hi = (upper or {}).get("max_hi1", float("inf"))
    conf_ok = _conf_ok(confirmed)
    bf_ok = winner_bf_lo1 is not None and winner_bf_lo1 > 0
    out = []
    if lo1 > 0 and bf_ok:
        out.append("R")
    if conf_ok:
        out.append("R'")
    if lo1 > 0 and not bf_ok:
        out.append("Z_bf_fail")
    if hi < delta_D and not conf_ok:
        out.append("Z" if (calib and calib.get("Z_ok")) else "Z_bounds_only_uncalibrated")
    return out


def decide_branch(W64: dict, delta_D: float, winner_bf_lo1: float | None, confirmed: list[dict], *,
                  upper: dict | None = None, calib: dict | None = None, any_pass: bool = True,
                  over_selection_ub: float | None = None) -> dict:
    """Pre-registered branches, first satisfied in the order R > R' > Z_bf_fail > Z > U (02 E2 L119-123, amended by
    rule v2 before any E2 reading: audit-01 #1 / #7 / #31, user 2026-12-05; run_report 偏离设计 #19-#20).
    W64 = bootstrap()["W8_E0_strict64"] (points); winner_bf_lo1 = one-sided 95% lower bound of the W_8^64 policy read
    out in the BF-64k column (None = not measured); confirmed = P_dev B_max confirmations that passed the
    confirmation-set Holm [{cid, strict_lo, bf_lo}]; upper = conservative_upper(...); calib = the calibration file
    (fw01/calibrate.py) checked against this design, None when missing or not matching.
    - R: nested lower bound > 0 and the winners pass BF-64k (unchanged; the lower bound is conservative).
    - R': not R and at least one confirmed candidate (v2: no longer also needs the upper bound < δ_D, which made the
      rule non-monotone); mean_small = the widest upper bound is < δ_D AND the calibration passed (Z_ok); an upper
      bound below δ_D without a passing calibration is written "exploratory, not calibrated" (audit-02 V2-m1).
    - Z_bf_fail: strict lower bound > 0 but BF-64k does not agree (acts as Z, never written as "gain < δ_D").
    - Z: the WIDEST of the three upper bounds < δ_D, nothing confirmed, AND the calibration shows the rule's false-Z
      rate <= CALIB_MAX_ERR; without that calibration the same bounds give U (flag Z_not_calibrated).
    - U: the rest. any_pass = False is flagged on Z (the over-selection upper bound is reported, 02 L124)."""
    lo1 = W64["lo1"]
    up = upper or {"nested_hi1": W64["hi1"], "max_hi1": float("inf")}
    hi = up["max_hi1"]
    conf_ok = _conf_ok(confirmed)
    bf_ok = winner_bf_lo1 is not None and winner_bf_lo1 > 0
    if lo1 > 0 and bf_ok:
        return {"branch": "R", "why": f"W8^64 one-sided lower bound {lo1:+.3f} > 0 and the winners pass BF-64k "
                                      f"(lower bound {winner_bf_lo1:+.3f})"}
    if conf_ok:
        # audit-02 V2-m1: "mean small" is a Z-type statement; it needs the calibrated widest upper bound
        z_cal = bool(calib and calib.get("Z_ok"))
        small = bool(hi < delta_D and z_cal)
        if small:
            txt = "< δ_D: mean small"
        elif hi < delta_D:
            txt = "< δ_D: upper bound below δ_D (exploratory, not calibrated)"
        else:
            txt = ">= δ_D: mean not shown small"
        d = {"branch": "R'", "confirmed": [c["cid"] for c in conf_ok], "mean_small": small,
             "why": f"{len(conf_ok)} candidate(s) confirmed on P_dev (strict and BF-64k lower bounds > 0); widest W8^64 "
                    f"upper bound {hi:+.3f} " + txt}
        if hi < delta_D and not z_cal:
            d["upper_below_delta_uncalibrated"] = True
        if lo1 > 0:
            d["flag"] = "strict_positive_bf_fails"
        return d
    if lo1 > 0:
        return {"branch": "Z_bf_fail", "acts_as": "Z",
                "why": f"W8^64 lower bound {lo1:+.3f} > 0 but BF-64k does not agree: not an improvement; acts as Z, "
                       f"never read as 'selectable gain < δ_D'"}
    if hi < delta_D:
        if not (calib and calib.get("Z_ok")):
            return {"branch": "U", "flag": "Z_not_calibrated", "upper": up,
                    "why": f"widest W8^64 upper bound {hi:+.3f} < δ_D {delta_D}, but no passing calibration of the Z "
                           f"rule for this design: reported as U (point estimate and exploratory interval)"}
        d = {"branch": "Z", "upper": up,
             "why": f"widest W8^64 upper bound {hi:+.3f} < δ_D {delta_D} (nested {up['nested_hi1']:+.3f}, groups "
                    f"{up.get('group_resample_hi1', float('nan')):+.3f}, t {up.get('t_hi1', float('nan')):+.3f}); "
                    f"calibrated false-Z rate {calib.get('Z_max_rate')}; nothing confirmed"
                    + ("; harmful (upper bound < 0)" if hi < 0 else "")}
        if not any_pass:
            d.update(flag="no_candidate_passed_selection", over_selection_ub95=over_selection_ub,
                     why=d["why"] + "; no candidate passed selection in the point estimate: the interval is not "
                                    "read as equivalence, the over-selection upper bound is reported")
        return d
    return {"branch": "U", "upper": up,
            "why": f"W8^64 lower bound {lo1:+.3f}, widest upper bound {hi:+.3f}: no branch resolved"}
