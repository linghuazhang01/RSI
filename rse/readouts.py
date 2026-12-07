"""Per-candidate readouts (idea §2.1, plan §1.3) and the bootstrap helpers (plan §1.5).

All accuracies are strict (finished naturally within the cap AND math_verify-correct; fw01.ladder.strict), per item =
mean over the item's samples, reported in POINTS (x100). For candidate c on replica k with zero adapter z_k:
    Δacc@W   = mean_i [acc_c,W(i) - acc_z,W(i)]                     (W = 64k, the main readout)
    s        = Δacc@16k - Δacc@64k                                 (cap sensitivity, same trajectories)
    T_c, T_z = truncation rates at 64k (share of samples not finished)
    conservative real gain = Δacc@64k - max(T_c, T_z)               (truncation bound, idea §2.1)
    vs random = Δacc@64k(c) - Δacc@64k(matched random r)            (r on the same replica, same reference)
An unusable candidate (failed / over_cap / degenerate / source not ok) is the zero edit: every per-item difference 0,
truncation rates = the reference's.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rse import config as C


def load_records(d: Path) -> dict:
    """{item: [samples]} of one fw01.gen job dir (the last line of an item wins)."""
    p = Path(d) / "records.jsonl"
    out = {}
    if not p.exists():
        return out
    for x in p.read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            out[r["id"]] = sorted(r["samples"], key=lambda s: s["j"])
    return out


def item_acc(recs: dict, ids: list, cap: int, col: str = "strict") -> np.ndarray:
    from fw01 import ladder as LD
    if col == "bf":
        return np.array([np.mean([LD.bf(s, cap) for s in recs[i]]) for i in ids])
    return np.array([np.mean([LD.strict(s, cap) for s in recs[i]]) for i in ids])


def item_trunc(recs: dict, ids: list, cap: int) -> np.ndarray:
    from fw01 import ladder as LD
    return np.array([LD.item_trunc(recs[i], cap) for i in ids])


def item_tokens(recs: dict, ids: list, cap: int) -> np.ndarray:
    return np.array([np.mean([min(int(s["n_tok"]), cap) for s in recs[i]]) for i in ids])


class Scores:
    """Every model of one score dir, read once."""

    def __init__(self, score_dir: Path):
        self.dir = Path(score_dir)
        self.cj = json.loads((self.dir / "candidates.json").read_text())
        from rse import sets as SE
        self.ids = SE.role(self.cj["eval_set"])
        self.rows = {r["name"]: r for r in self.cj["rows"]}
        self.tight, self.wide = C.caps()
        self._recs = {}

    def recs(self, name: str) -> dict:
        if name not in self._recs:
            r = load_records(self.dir / "gen" / name)
            missing = [i for i in self.ids if i not in r]
            if missing:
                raise SystemExit(f"{self.dir}/gen/{name}: {len(missing)} of {len(self.ids)} items not scored")
            self._recs[name] = r
        return self._recs[name]

    def zero_of(self, name: str) -> str:
        return f"zero_r{self.rows[name]['replica']}"

    def vectors(self, name: str, ref: str | None = None) -> dict:
        """Per-item vectors of candidate `name` against `ref` (default: its replica's zero adapter); the zero edit
        when the candidate is not usable (ref = replica 0's zero adapter if it never had a replica)."""
        row = self.rows.get(name)
        usable = bool(row and row.get("usable"))
        if ref is None:
            ref = self.zero_of(name) if usable else "zero_r0"
        z = self.recs(ref)
        out = {"usable": usable, "ref": ref}
        zw, zt = item_acc(z, self.ids, self.wide), item_acc(z, self.ids, self.tight)
        ztr = item_trunc(z, self.ids, self.wide)
        ztok = item_tokens(z, self.ids, self.wide)
        try:
            zbf = item_acc(z, self.ids, self.wide, "bf")
        except KeyError:
            zbf = None
        if usable:
            c = self.recs(name)
            cw, ct = item_acc(c, self.ids, self.wide), item_acc(c, self.ids, self.tight)
            ctr, ctok = item_trunc(c, self.ids, self.wide), item_tokens(c, self.ids, self.wide)
            try:
                cbf = item_acc(c, self.ids, self.wide, "bf")
            except KeyError:
                cbf = None
        else:
            cw, ct, ctr, ctok, cbf = zw, zt, ztr, ztok, zbf
        out.update(acc_c=cw, acc_z=zw, d64=cw - zw, d16=ct - zt, trunc_c=ctr, trunc_z=ztr, tok_c=ctok, tok_z=ztok,
                   dbf=(cbf - zbf) if (cbf is not None and zbf is not None) else None)
        return out


# ---------------------------------------------------------------- formulas (points)
def conservative(d64: np.ndarray, trunc_c: np.ndarray, trunc_z: np.ndarray) -> float:
    return 100.0 * (float(np.mean(d64)) - max(float(np.mean(trunc_c)), float(np.mean(trunc_z))))


def cap_sensitivity(d16: np.ndarray, d64: np.ndarray) -> float:
    return 100.0 * (float(np.mean(d16)) - float(np.mean(d64)))


def vs_random(d64_c: np.ndarray, d64_r: np.ndarray) -> float:
    return 100.0 * (float(np.mean(d64_c)) - float(np.mean(d64_r)))


# ---------------------------------------------------------------- bootstrap
def item_index(n_items: int, n_boot: int = C.N_BOOT, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_items, size=(n_boot, n_items))


def boot(stat, arrays: list[np.ndarray], idx: np.ndarray, level: float = C.LEVEL) -> dict:
    """Point estimate stat(*arrays) and the percentile interval of stat over shared item resamples idx."""
    est = float(stat(*arrays))
    vals = np.array([stat(*[a[ix] for a in arrays]) for ix in idx])
    a = (1 - level) / 2
    lo, hi = float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
    return {"mean": est, "lo": lo, "hi": hi, "tag": tag(lo, hi)}


def tag(lo: float, hi: float) -> str | None:
    return C.INSUFFICIENT if lo <= 0.0 <= hi else None


def fixed_broken(acc_c: np.ndarray, acc_z: np.ndarray, trunc_c: np.ndarray, trunc_z: np.ndarray, ids: list,
                 topics: dict) -> dict:
    """Paper B's item rule (right = item score > 0.5): fixed = cand right & ref not; broken = the reverse. Counted by
    topic label; 'did not finish' = fixed items whose reference had an unfinished sample at 64k / broken items whose
    candidate had one. Counts only: no item id leaves this function."""
    out = {"fixed": {}, "broken": {}, "did_not_finish": {"fixed_ref_unfinished": 0, "broken_cand_unfinished": 0}}
    for k, i in enumerate(ids):
        t = topics.get(i, "unlabeled")
        if acc_c[k] > 0.5 >= acc_z[k]:
            out["fixed"][t] = out["fixed"].get(t, 0) + 1
            out["did_not_finish"]["fixed_ref_unfinished"] += int(trunc_z[k] > 0)
        elif acc_z[k] > 0.5 >= acc_c[k]:
            out["broken"][t] = out["broken"].get(t, 0) + 1
            out["did_not_finish"]["broken_cand_unfinished"] += int(trunc_c[k] > 0)
    out["n_fixed"] = sum(out["fixed"].values())
    out["n_broken"] = sum(out["broken"].values())
    return out


def readout(sc: Scores, name: str, partner: str | None, topics: dict, idx: np.ndarray) -> dict:
    """Every number of a candidate's attribution card, each with a bootstrap interval over items (shared idx)."""
    v = sc.vectors(name)
    P = 100.0
    res = {"name": name, "usable": v["usable"], "ref": v["ref"]}
    res["total_gain"] = boot(lambda d: P * d.mean(), [v["d64"]], idx)
    res["gain_16k"] = boot(lambda d: P * d.mean(), [v["d16"]], idx)
    res["trunc_cand"] = dict(boot(lambda t: P * t.mean(), [v["trunc_c"]], idx), tag=None)   # rates: no sign tag
    res["trunc_ref"] = dict(boot(lambda t: P * t.mean(), [v["trunc_z"]], idx), tag=None)
    res["trunc_change"] = boot(lambda a, b: P * (a.mean() - b.mean()), [v["trunc_c"], v["trunc_z"]], idx)
    res["cap_sensitivity"] = boot(cap_sensitivity, [v["d16"], v["d64"]], idx)
    res["conservative_gain"] = boot(conservative, [v["d64"], v["trunc_c"], v["trunc_z"]], idx)
    if v["dbf"] is not None:
        res["bf_gain"] = boot(lambda d: P * d.mean(), [v["dbf"]], idx)
    if partner is not None:
        vr = sc.vectors(partner, ref=v["ref"] if sc.rows.get(partner, {}).get("usable") else None)
        res["vs_random"] = boot(vs_random, [v["d64"], vr["d64"]], idx)
    res["topics"] = fixed_broken(v["acc_c"], v["acc_z"], v["trunc_c"], v["trunc_z"], sc.ids, topics)
    rel_tok = (v["tok_c"].mean() - v["tok_z"].mean()) / max(v["tok_z"].mean(), 1.0)
    res["length"] = {"cand_mean_tokens": round(float(v["tok_c"].mean()), 1),
                     "ref_mean_tokens": round(float(v["tok_z"].mean()), 1), "rel_change": round(float(rel_tok), 4),
                     "direction": "shorter" if rel_tok < -0.05 else ("longer" if rel_tok > 0.05 else "same")}
    res["acc_cand"] = round(P * float(v["acc_c"].mean()), 2)
    res["acc_ref"] = round(P * float(v["acc_z"].mean()), 2)
    return res
