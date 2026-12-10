"""iter-2 readouts (research-plan/iter-2/plan.md §2).

Per trajectory outcome at a cap c (finish / n_tok / correct of a fw01.gen sample record):
    C  finished naturally within c (finish == 'stop' and n_tok <= c) and graded correct
    W  finished naturally within c and graded wrong
    T  anything else (truncated). A sample whose finish is not 'stop' is T even when a grader gave it credit.
Per item: rates c_i, w_i, t_i = counts / samples (a pooled reference sums the counts of all its zero adapters first).

For a candidate against the contemporaneous reference of the same scoring stage, all in POINTS:
    dC = mean_i (c_i^cand - c_i^ref)      dW, dT likewise
    L  = dC - T_ref           T_ref = mean_i t_i^ref       (the decision readout: a lower bound of non-truncation gain)
    B  = min(dC, -dW) = dC - max(0, T_ref - T_cand)       (screening only, not a lower bound)
    NI = one-sided 95% UPPER bound of dT; passes iff NI <= margin
    vs random = dC(cand) - dC(matched random) = mean_i (c_i^cand - c_i^rand)
Intervals: by-item bootstrap with ONE shared item resample per comparison; every statistic (L, B, min, differences) is
computed inside each resample; one-sided 95% bounds = the 5% / 95% quantiles. An unusable candidate is the zero edit
(its rates = the reference's).

Hard sets (plan §2.3): items with >= 1 W among a stated set of SELECTION samples. Every sample has a key (source,
model, item, j) and, when its stage's seed scheme is known, an (item, sample seed); a comparison refuses a selection
sample by either (SampleOverlap: a same-seed re-draw of a selection sample is a selection sample too). References are contemporaneous: every record
set carries the scoring stage it came from and compare() refuses a reference of another stage (ReferenceStage); the
only exception is policy='iter1-regression' used by the regression tests on iter-1 records (whose reference was
imported from iter-0) and never by an iter-2 stage.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rse.i2 import config as K

OUTCOMES = ("C", "W", "T")


class SampleOverlap(SystemExit):
    pass


class ReferenceStage(SystemExit):
    pass


def outcome(s: dict, cap: int) -> str:
    if s.get("finish") != "stop" or int(s.get("n_tok") or 0) > int(cap):
        return "T"
    c = s.get("correct")
    if c not in (0, 1):
        raise SystemExit(f"rse.i2: a finished sample without a 0/1 grade (j={s.get('j')}, correct={c!r})")
    return "C" if c == 1 else "W"


def sample_seed(seed: int, j: int, block_n: int) -> int:
    """fw01.gen.sample_seed (seed + 1000 * (j // n) + j % n), restated here so the readouts need no fw01 import."""
    return int(seed) + 1000 * (int(j) // int(block_n)) + int(j) % int(block_n)


def selection_seed_keys(ids, seed: int, blocks, block_n: int) -> set:
    """{(item, sample seed)} of selection samples given by their decoding seed and blocks (e.g. H_dev's iter-0
    selection samples, which are not records of this run)."""
    return {(i, sample_seed(seed, block_n * b + k, block_n)) for i in ids for b in blocks for k in range(block_n)}


@dataclass
class Records:
    """Samples of ONE model (or a pooled reference) in one scoring stage: {item: [(key, sample)]}. seed / block_n:
    the decoding seed scheme of the stage (None: unknown, e.g. imported iter-0 / iter-1 records); with them every
    sample has an (item, sample seed) used by the selection / comparison seed check."""
    stage: str
    model: str
    samples: dict = field(default_factory=dict)
    seed: int | None = None
    block_n: int | None = None

    @classmethod
    def from_job_dirs(cls, stage: str, model: str, dirs: list, source: str | None = None, seed: int | None = None,
                      block_n: int | None = None) -> "Records":
        """Per job dir the LAST line of an item wins (fw01.gen appends a line per finished block and on resume, like
        rse.readouts.load_records); the same (item, j) in two dirs of one model is refused."""
        r = cls(stage, model, seed=seed, block_n=block_n)
        seen = {}
        for d in dirs:
            p = Path(d) / "records.jsonl"
            if not p.exists():
                raise SystemExit(f"rse.i2: {p} missing")
            tag = source or Path(d).name
            last = {}
            for line in p.read_text().splitlines():
                if line.strip():
                    x = json.loads(line)
                    last[x["id"]] = x["samples"]
            for i, samples in last.items():
                js = [int(s["j"]) for s in samples]
                if len(set(js)) != len(js):
                    raise SystemExit(f"rse.i2: {p}: item {i} holds a sample index twice ({sorted(js)})")
                for j in js:
                    if (i, j) in seen:
                        raise SystemExit(f"rse.i2: item {i} sample j={j} of {model} is in two job dirs "
                                         f"({seen[(i, j)]}, {d})")
                    seen[(i, j)] = str(d)
                r.add(i, samples, tag)
        return r

    def add(self, item: str, samples: list, tag: str) -> None:
        lst = self.samples.setdefault(item, [])
        for s in samples:
            lst.append(((self.stage, tag, item, int(s["j"])), s))

    def keys(self, ids=None) -> set:
        ids = self.samples if ids is None else ids
        return {k for i in ids for k, _ in self.samples.get(i, [])}

    def seed_keys(self, ids=None) -> set | None:
        """{(item, sample seed)}; None when the stage's seed scheme is unknown."""
        if self.seed is None or self.block_n is None:
            return None
        ids = self.samples if ids is None else ids
        return {(i, sample_seed(self.seed, k[3], self.block_n)) for i in ids for k, _ in self.samples.get(i, [])}

    def merged(self, other: "Records", model: str | None = None) -> "Records":
        if other.stage != self.stage:
            raise ReferenceStage(f"rse.i2: cannot pool records of stages {self.stage!r} and {other.stage!r}")
        if (other.seed, other.block_n) != (self.seed, self.block_n):
            raise SystemExit("rse.i2: cannot pool records of different seed schemes")
        out = Records(self.stage, model or f"{self.model}+{other.model}", seed=self.seed, block_n=self.block_n)
        for src in (self, other):
            for i, lst in src.samples.items():
                out.samples.setdefault(i, []).extend(lst)
        dup = [i for i, lst in out.samples.items() if len({k for k, _ in lst}) != len(lst)]
        if dup:
            raise SystemExit(f"rse.i2: duplicate sample keys when pooling ({len(dup)} items)")
        return out

    def subset_samples(self, keep) -> "Records":
        """Only samples whose key satisfies keep(key)."""
        out = Records(self.stage, self.model, seed=self.seed, block_n=self.block_n)
        for i, lst in self.samples.items():
            kept = [(k, s) for k, s in lst if keep(k)]
            if kept:
                out.samples[i] = kept
        return out

    def counts(self, ids: list, cap: int) -> np.ndarray:
        """[n_items, 3] counts of C / W / T at cap; an item without samples raises."""
        out = np.zeros((len(ids), 3), dtype=float)
        for n, i in enumerate(ids):
            lst = self.samples.get(i)
            if not lst:
                raise SystemExit(f"rse.i2: {self.model} has no samples for item {i}")
            for _, s in lst:
                out[n, OUTCOMES.index(outcome(s, cap))] += 1
        return out


def rates(counts: np.ndarray) -> np.ndarray:
    return counts / counts.sum(axis=1, keepdims=True)


def summary(rec: Records, ids: list, cap: int) -> dict:
    r = rates(rec.counts(ids, cap))
    return {k: round(100 * float(r[:, n].mean()), 2) for n, k in enumerate(OUTCOMES)} | {
        "n_items": len(ids), "samples_per_item": float(rec.counts(ids, cap).sum(1).mean())}


# ---------------------------------------------------------------- hard sets
def select_hard(sel: Records, ids: list, cap: int, min_w: int = 1) -> list:
    """Items (in the order of ids) with >= min_w W among the selection samples."""
    c = sel.counts(ids, cap)
    return [i for n, i in enumerate(ids) if c[n, 1] >= min_w]


def assert_disjoint(selection: Records | set, *comparison: Records, ids=None, selection_seeds: set | None = None) -> None:
    """Refuse when any selection sample is also a comparison sample: by key (stage, model tag, item, j), and by
    (item, sample seed): a comparison sample decoded with the seed of a selection sample of the same item would
    re-draw it (same prompt, same seed; vLLM's seeded sampling does not depend on max_tokens), whatever its stage
    label. selection_seeds: extra selection (item, seed) pairs (e.g. H_dev's iter-0 samples); a Records selection
    with a known seed scheme adds its own. A comparison Records without a seed scheme cannot be checked by seed and
    is refused when selection seeds are given."""
    sk = selection if isinstance(selection, set) else selection.keys(ids)
    ss = set(selection_seeds or ())
    if isinstance(selection, Records) and selection.seed_keys(ids) is not None:
        ss |= selection.seed_keys(ids)
    if ids is not None:
        want = set(ids)
        ss = {x for x in ss if x[0] in want}
    for c in comparison:
        ov = sk & c.keys(ids)
        if ov:
            k = sorted(ov)[0]
            raise SampleOverlap(f"rse.i2: {len(ov)} sample(s) are both selection and comparison samples (e.g. {k}); "
                                "the hard set must be selected on samples that are not compared")
        if ss:
            cs = c.seed_keys(ids)
            if cs is None:
                raise SampleOverlap(f"rse.i2: {c.model} has no seed scheme: cannot check it against the selection "
                                    "seeds")
            ov = ss & cs
            if ov:
                k = sorted(ov)[0]
                raise SampleOverlap(f"rse.i2: {len(ov)} comparison sample(s) of {c.model} reuse the decoding seed of a "
                                    f"selection sample of the same item (e.g. {k}): both selection and comparison "
                                    "samples in effect (a same-seed re-draw)")


# ---------------------------------------------------------------- bootstrap
def item_index(n_items: int, n_boot: int = K.N_BOOT, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_items, size=(n_boot, n_items))


def _bounds(point: float, vals: np.ndarray, level: float = K.ONE_SIDED) -> dict:
    return {"point": round(float(point), 4), "lo": round(float(np.quantile(vals, 1 - level)), 4),
            "hi": round(float(np.quantile(vals, level)), 4)}


def compare(cand: Records | None, ref: Records, ids: list, cap: int, random: Records | None = None,
            n_boot: int = K.N_BOOT, seed: int = 42, ni_margin: float | None = None, policy: str = "contemporaneous",
            selection: Records | set | None = None, idx: np.ndarray | None = None,
            selection_seeds: set | None = None, level: float = K.ONE_SIDED) -> dict:
    """Every iter-2 readout of one candidate (None = unusable = the zero edit) against `ref` on `ids` at `cap`.
    selection: the hard set's selection samples; selection_seeds: their (item, sample seed) pairs when they are not
    records of this run; refused if any is a comparison sample (by key or by item and seed). level: the one-sided
    confidence level of every bound (default K.ONE_SIDED = 0.95; e.g. 0.975 for a Bonferroni family of two)."""
    if not 0.5 < float(level) < 1.0:
        raise SystemExit(f"rse.i2: one-sided level {level!r} is not in (0.5, 1)")
    if policy not in ("contemporaneous", "iter1-regression"):
        raise SystemExit(f"rse.i2: unknown reference policy {policy!r}")
    for other in (cand, random):
        if other is not None and policy == "contemporaneous" and other.stage != ref.stage:
            raise ReferenceStage(f"rse.i2: {other.model} is of stage {other.stage!r}, the reference of "
                                 f"{ref.stage!r}: the reference must be the contemporaneous zero adapters")
    if selection is not None or selection_seeds:
        assert_disjoint(selection if selection is not None else set(), *[x for x in (cand, ref, random) if x is not None],
                        ids=ids, selection_seeds=selection_seeds)
    rr = rates(ref.counts(ids, cap))
    rc = rates(cand.counts(ids, cap)) if cand is not None else rr.copy()
    idx = item_index(len(ids), n_boot, seed) if idx is None else idx
    P = 100.0
    d = rc - rr                                            # per item dC, dW, dT
    tref = rr[:, 2]

    def stats(sl):
        dm = d[sl].mean(axis=-2) * P                        # [.., 3]
        tr = tref[sl].mean(axis=-1) * P
        dC, dW, dT = dm[..., 0], dm[..., 1], dm[..., 2]
        return {"dC": dC, "dW": dW, "dT": dT, "L": dC - tr, "B": np.minimum(dC, -dW), "T_ref": tr,
                "T_cand": (rc[sl][..., 2]).mean(axis=-1) * P}
    pt = stats(slice(None))
    bs = stats(idx)
    out = {k: _bounds(pt[k], bs[k], level) for k in pt}
    out["C_ref"] = round(P * float(rr[:, 0].mean()), 2)
    out["C_cand"] = round(P * float(rc[:, 0].mean()), 2)
    out["W_ref"] = round(P * float(rr[:, 1].mean()), 2)
    out["W_cand"] = round(P * float(rc[:, 1].mean()), 2)
    if random is not None:
        rn = rates(random.counts(ids, cap))
        dv = (rc[:, 0] - rn[:, 0]) * P
        out["vs_random_dC"] = _bounds(dv.mean(), dv[idx].mean(axis=1), level)
        dvb = rn - rr
        bR = np.minimum(dvb[:, 0].mean() * P, -dvb[:, 1].mean() * P)
        out["random_B"] = round(float(bR), 4)
        out["random_dC"] = round(float(dvb[:, 0].mean() * P), 4)
    if ni_margin is not None:
        out["ni"] = {"margin": float(ni_margin), "upper": out["dT"]["hi"], "pass": bool(out["dT"]["hi"] <= ni_margin)}
    out.update(n_items=len(ids), cap=int(cap), n_boot=int(len(idx)), level=f"one-sided {100 * float(level):g}%", policy=policy,
               usable=cand is not None, ref_samples_per_item=float(ref.counts(ids, cap).sum(1).mean()),
               cand_samples_per_item=float(cand.counts(ids, cap).sum(1).mean()) if cand is not None else None)
    return out
