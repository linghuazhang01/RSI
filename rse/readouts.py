"""Per-candidate readouts (idea §2.1; research-plan/iter-1 plan §2, C5 / C6) and the bootstrap helpers.

All accuracies are strict (finished naturally within the cap AND math_verify-correct; fw01.ladder.strict), per item =
mean over the item's samples, reported in POINTS (x100).

Reference (iter-1): the pool of every zero-adapter trajectory of the eval set, per item (<score>/reference: the iter-0
zero adapters zero_r0..r6 imported by rse.reference, or a fresh pool of this score dir) -- per item the mean over all
pooled samples (14 per item) instead of one replica's 2 samples (iter-0: 7 identical zero adapters spread 4 points).
For candidate c:
    Δacc@W   = mean_i [acc_c,W(i) - acc_ref,W(i)]        W = 64k (main), 32k and 16k prefixes of the same trajectories
    s        = Δacc@16k - Δacc@64k                      (cap sensitivity)
    T_c, T_ref = truncation rates at 64k; truncation change T_c - T_ref (required readout, iter-1)
    conservative real gain = Δacc@64k - max(T_c, T_ref) (secondary, iter-1)
    vs random = Δacc@64k(c) - Δacc@64k(matched random)  (each scored on its own guard result, iter-1 C2)
An unusable candidate (failed / over_cap / degenerate / random whose source was not built) is the zero edit: every
per-item difference 0, truncation rates = the reference's.
Drift check (iter-1 §2): the fresh zero adapter of the stage (zero_drift) minus the pooled reference; its 95% interval
must contain 0, else the stage is marked "reference must be re-run".
A/A (iter-1 C6): pooled zero adapters minus the parent base (x8): passes iff the 95% interval contains 0 and the point
estimate's absolute value is < 1.5 points.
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


def sample_problems(s: dict) -> list[str]:
    """Strict sample schema (audit round 2): j and n_tok integers, finish 'stop' or 'length', and a 'stop' sample
    carries its grade correct in {0, 1} (a 'stop' without a grade is an error, never a 0)."""
    bad = []
    if not isinstance(s.get("j"), int) or not isinstance(s.get("n_tok"), int):
        bad.append("j / n_tok missing or not an integer")
    fin = s.get("finish")
    if fin not in ("stop", "length"):
        bad.append(f"finish {fin!r} not in stop / length")
    if fin == "stop" and s.get("correct") not in (0, 1):
        bad.append(f"a 'stop' sample without its grade (correct={s.get('correct')!r})")
    return bad


def check_records(recs: dict, ids: list, want_js: list[int], label: str) -> list[str]:
    """Exactly the item set `ids` and, per item, exactly the sample indices want_js (no missing, no extra, no
    duplicate), every sample of the strict schema (sample_problems)."""
    bad = []
    missing = [i for i in ids if i not in recs]
    extra = [i for i in recs if i not in set(ids)]
    if missing:
        bad.append(f"{label}: {len(missing)} of {len(ids)} items not scored")
    if extra:
        bad.append(f"{label}: {len(extra)} items that are not in the eval set")
    for i in ids:
        if i in recs:
            js = sorted(int(s["j"]) for s in recs[i])
            if js != list(want_js):
                bad.append(f"{label}: item {i[-8:]} has samples {js}, want exactly {list(want_js)}")
                break
            sp = [f"j={s.get('j')}: {x}" for s in recs[i] for x in sample_problems(s)]
            if sp:
                bad.append(f"{label}: item {i[-8:]} sample schema: {sp[:2]}")
                break
    return bad


def pool_records(recs_list: list[dict]) -> dict:
    """Concatenate the samples of several job dirs per item."""
    out = {}
    for recs in recs_list:
        for i, ss in recs.items():
            out.setdefault(i, []).extend(ss)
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


def side(recs: dict, ids: list) -> dict:
    """Per-item vectors of one model (or the pooled reference) at the three prefix caps. BF is None (UNAVAILABLE, never
    a zero gain) when a triggered sample's forced answer was not materialised."""
    out = {"acc": {c: item_acc(recs, ids, c) for c in C.PREFIX_CAPS},
           "trunc": {c: item_trunc(recs, ids, c) for c in C.PREFIX_CAPS},
           "tok": item_tokens(recs, ids, C.CAP_WIDE)}
    try:
        out["bf"] = item_acc(recs, ids, C.CAP_WIDE, "bf")
    except KeyError:
        out["bf"] = None
    return out


# ---------------------------------------------------------------- score-dir completeness (iter-1 decision 2)
COMPLETE = "score_complete.json"


def job_expect(sc_cj: dict, name: str) -> dict:
    """What a candidate / drift job of a score dir must have been generated with (job lock identity incl. replica)."""
    rows = {r["name"]: r for r in sc_cj["rows"]}
    rep = (sc_cj.get("replica_assignment") or {}).get("replicas") or {}
    if name == C.DRIFT_ZERO:
        return {"model": name, "tok_model": "m0", "identity_prefix": "zero:"}
    r = rows[name]
    return {"model": name, "tok_model": "m0", "identity": f"{r.get('art_digest')}|replica={rep.get(name)}"}


def verify_score_dir(score_dir: Path, role: str | None = None, require_complete: bool = True) -> dict:
    """Before cards and before analysis: the score dir is of `role`, its completion record exists and its hashes hold,
    every usable row + the drift zero adapter has a job dir whose job lock names it (identity incl. replica, cap 64k,
    seed 42, the run's decoding) and whose records hold exactly the eval set's items with exactly j = 0, 1; no grading
    faults; the reference passes the full check (rse.reference.verify_manifest). Raises SystemExit listing problems."""
    import hashlib
    d = Path(score_dir)
    cj = json.loads((d / "candidates.json").read_text())
    bad = []
    if role is not None and cj.get("eval_set") != role:
        bad.append(f"score dir of {cj.get('eval_set')}, expected {role}")
    from rse import sets as SE
    ids = SE.role(cj["eval_set"])
    comp = None
    if require_complete:
        cp = d / COMPLETE
        if not cp.exists():
            bad.append(f"no {COMPLETE}: the scoring stage did not finish")
        else:
            comp = json.loads(cp.read_text())
            for name, h in (comp.get("records_sha256") or {}).items():
                rp = d / "gen" / name / "records.jsonl"
                if not rp.exists() or hashlib.sha256(rp.read_bytes()).hexdigest() != h:
                    bad.append(f"{name}: records changed after the completion record")
            if comp.get("candidates_sha256") != hashlib.sha256((d / "candidates.json").read_bytes()).hexdigest():
                bad.append("candidates.json changed after the completion record")
    from rse import grading as GR
    un = GR.unresolved(d)                      # recomputed from the fault log and the records, never from a flag
    if un:
        bad.append(f"{len(un)} unresolved grading fault unit(s) (grading_faults.jsonl), e.g. "
                   f"{GR.unit_key(un[0].get('unit'))}: scoring is incomplete")
    if comp is not None:
        names_c = sorted([r["name"] for r in cj["rows"] if r.get("usable")] + [C.DRIFT_ZERO])
        if sorted(comp.get("records_sha256") or {}) != names_c:
            bad.append("the completion record does not cover exactly the expected job list")
    names = [r["name"] for r in cj["rows"] if r.get("usable")] + [C.DRIFT_ZERO]
    for name in names:
        jd = d / "gen" / name
        lp = jd / "job_lock.json"
        if not lp.exists():
            bad.append(f"{name}: no job lock")
            continue
        lk = json.loads(lp.read_text())
        exp = job_expect(cj, name)
        if lk.get("model") != exp["model"] or lk.get("tok_model") != exp["tok_model"]:
            bad.append(f"{name}: job lock of model {lk.get('model')} / tok_model {lk.get('tok_model')}")
        if "identity" in exp and lk.get("identity") != exp["identity"]:
            bad.append(f"{name}: job lock identity {lk.get('identity')} != {exp['identity']}")
        if "identity_prefix" in exp and not str(lk.get("identity") or "").startswith(exp["identity_prefix"]):
            bad.append(f"{name}: job lock identity {lk.get('identity')} is not a zero adapter's")
        if int(lk.get("cap") or 0) != C.CAP_WIDE or int(lk.get("seed") or -1) != C.SEED or \
                json.dumps(lk.get("decoding"), sort_keys=True) != json.dumps(dict(C.DECODING), sort_keys=True):
            bad.append(f"{name}: job lock cap / seed / decoding differ from the run's")
        bad += check_records(load_records(jd), ids, [0, 1], name)
    if bad:
        raise SystemExit(f"rse: score dir {d} is not complete / consistent:\n  - " + "\n  - ".join(bad[:40]))
    return {"eval_set": cj["eval_set"], "complete": comp}


class Scores:
    """Every model of one score dir, read once; the reference = the pooled zero adapters of <dir>/reference."""

    def __init__(self, score_dir: Path, verify_reference: bool = True):
        self.dir = Path(score_dir)
        self.cj = json.loads((self.dir / "candidates.json").read_text())
        from rse import sets as SE
        self.ids = SE.role(self.cj["eval_set"])
        self.rows = {r["name"]: r for r in self.cj["rows"]}
        self.tight, self.wide = C.caps()
        self.mid = C.CAP_MID
        mp = self.dir / "reference" / "reference_manifest.json"
        if not mp.exists():
            raise SystemExit(f"{self.dir}: no reference/reference_manifest.json (import the iter-0 reference or score "
                             "with --fresh-reference)")
        self.ref_manifest = json.loads(mp.read_text())
        if verify_reference:                  # the same full check as at import / on resume (rse.reference)
            from rse import reference as REF
            REF.verify_manifest(self.ref_manifest, self.dir, self.cj["eval_set"], bool(self.cj.get("mock")),
                                self.cj.get("model_path"))
        self.ref_names = list(self.ref_manifest["names"]["zero"])
        self.parent_name = self.ref_manifest["names"]["parent"]
        self._recs = {}
        self._side = {}

    def _load(self, d: Path, label: str, want_js: list[int]) -> dict:
        r = load_records(d)
        bad = check_records(r, self.ids, want_js, label)
        if bad:
            raise SystemExit(f"{d}: " + "; ".join(bad))
        return r

    def recs(self, name: str) -> dict:
        if name not in self._recs:
            self._recs[name] = self._load(self.dir / "gen" / name, name, [0, 1])
        return self._recs[name]

    def ref_recs(self, name: str) -> dict:
        key = "ref:" + name
        if key not in self._recs:
            want = list(range(C.PARENT_SAMPLES)) if name == self.parent_name else [0, 1]
            self._recs[key] = self._load(self.dir / "reference" / "gen" / name, key, want)
        return self._recs[key]

    def pooled(self) -> dict:
        if "pool" not in self._recs:
            self._recs["pool"] = pool_records([self.ref_recs(n) for n in self.ref_names])
        return self._recs["pool"]

    def ref_side(self) -> dict:
        if "ref" not in self._side:
            self._side["ref"] = side(self.pooled(), self.ids)
        return self._side["ref"]

    def cand_side(self, name: str) -> dict:
        if name not in self._side:
            self._side[name] = side(self.recs(name), self.ids)
        return self._side[name]

    def vectors(self, name: str) -> dict:
        """Per-item vectors of candidate `name` against the pooled reference; the zero edit when not usable."""
        row = self.rows.get(name)
        usable = bool(row and row.get("usable"))
        z = self.ref_side()
        c = self.cand_side(name) if usable else z
        out = {"usable": usable, "ref": "pooled zero adapters"}
        for cap in C.PREFIX_CAPS:
            out[f"d{cap // 1024}"] = c["acc"][cap] - z["acc"][cap]
        out.update(acc_c=c["acc"][self.wide], acc_z=z["acc"][self.wide], trunc_c=c["trunc"][self.wide],
                   trunc_z=z["trunc"][self.wide], tok_c=c["tok"], tok_z=z["tok"],
                   dbf=(c["bf"] - z["bf"]) if (c["bf"] is not None and z["bf"] is not None) else None)
        return out


# ---------------------------------------------------------------- formulas (points)
def conservative(d64: np.ndarray, trunc_c: np.ndarray, trunc_z: np.ndarray) -> float:
    return 100.0 * (float(np.mean(d64)) - max(float(np.mean(trunc_c)), float(np.mean(trunc_z))))


def cap_sensitivity(d16: np.ndarray, d64: np.ndarray) -> float:
    return 100.0 * (float(np.mean(d16)) - float(np.mean(d64)))


def vs_random(d64_c: np.ndarray, d64_r: np.ndarray) -> float:
    return 100.0 * (float(np.mean(d64_c)) - float(np.mean(d64_r)))


def trunc_change(trunc_c: np.ndarray, trunc_z: np.ndarray) -> float:
    return 100.0 * (float(np.mean(trunc_c)) - float(np.mean(trunc_z)))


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


def contains_zero(c: dict) -> bool:
    return c["lo"] <= 0.0 <= c["hi"]


def aa_pass(c: dict) -> bool:
    """iter-1 C6: the interval contains 0 and |point| < 1.5 points."""
    return contains_zero(c) and abs(c["mean"]) < C.AA_MAX_ABS_POINTS


def drift_check(sc: Scores, n_boot: int = C.N_BOOT) -> dict:
    """The stage's fresh zero adapter minus the pooled reference (64k strict); pass iff the interval contains 0."""
    d = sc.dir / "gen" / C.DRIFT_ZERO
    if not (d / "records.jsonl").exists():
        return {"pass": False, "missing": True, "verdict": "no fresh zero adapter scored: reference must be re-run"}
    z = sc.ref_side()
    n = side(sc.recs(C.DRIFT_ZERO), sc.ids)
    idx = item_index(len(sc.ids), n_boot, seed=11)
    c = boot(lambda a, b: 100 * (a.mean() - b.mean()), [n["acc"][sc.wide], z["acc"][sc.wide]], idx)
    t = boot(lambda a, b: 100 * (a.mean() - b.mean()), [n["trunc"][sc.wide], z["trunc"][sc.wide]], idx)
    ok = contains_zero(c)
    return {"pass": bool(ok), "new_minus_pooled_points": c, "trunc_new_minus_pooled_points": dict(t, tag=None),
            "n_pooled_samples_per_item": int(np.mean([len(sc.pooled()[i]) for i in sc.ids])),
            "verdict": "ok" if ok else "reference must be re-run (drift: the interval of new - pooled excludes 0)"}


def aa_check(sc: Scores, idx: np.ndarray) -> dict:
    """Pooled zero adapters minus the parent base (x8), 64k strict; per zero adapter too (descriptive)."""
    pw = item_acc(sc.ref_recs(sc.parent_name), sc.ids, sc.wide)
    per = {}
    for n in sc.ref_names:
        zw = item_acc(sc.ref_recs(n), sc.ids, sc.wide)
        per[n] = boot(lambda a, b: 100 * (a.mean() - b.mean()), [zw, pw], idx)
    z = sc.ref_side()["acc"][sc.wide]
    pc = boot(lambda a, b: 100 * (a.mean() - b.mean()), [z, pw], idx)
    return {"per_zero_minus_parent": per, "pooled_zero_minus_parent": pc, "pass": bool(aa_pass(pc)),
            "criterion": f"interval contains 0 and |point| < {C.AA_MAX_ABS_POINTS}",
            "parent_acc_points": round(100 * float(pw.mean()), 2),
            "pooled_zero_acc_points": round(100 * float(z.mean()), 2)}


def fixed_broken(acc_c: np.ndarray, trunc_c: np.ndarray, ref_reps: list[tuple[np.ndarray, np.ndarray]], ids: list,
                 topics: dict) -> dict:
    """Symmetric item counts (iter-1 decision 15). The candidate's 2 samples are compared with EACH reference replica's
    2 samples separately (same number of samples on both sides; right = item score > 0.5 on both sides): fixed =
    candidate right & replica not, broken = the reverse; reported as the mean over the replicas (per topic too).
    'did not finish' = mean over replicas of fixed items whose replica had an unfinished sample at 64k / broken items
    whose candidate had one. A zero-like candidate gives fixed ~= broken. Counts only: no item id leaves this
    function. ref_reps = [(acc_z_r, trunc_z_r)] per replica."""
    R_ = max(len(ref_reps), 1)
    fixed, broken, dnf_f, dnf_b = {}, {}, 0.0, 0.0
    for acc_z, trunc_z in ref_reps:
        for k, i in enumerate(ids):
            t = topics.get(i, "unlabeled")
            if acc_c[k] > 0.5 >= acc_z[k]:
                fixed[t] = fixed.get(t, 0) + 1
                dnf_f += int(trunc_z[k] > 0)
            elif acc_z[k] > 0.5 >= acc_c[k]:
                broken[t] = broken.get(t, 0) + 1
                dnf_b += int(trunc_c[k] > 0)
    out = {"fixed": {t: round(v / R_, 2) for t, v in sorted(fixed.items())},
           "broken": {t: round(v / R_, 2) for t, v in sorted(broken.items())},
           "did_not_finish": {"fixed_ref_unfinished": round(dnf_f / R_, 2), "broken_cand_unfinished": round(dnf_b / R_, 2)},
           "n_replicas": len(ref_reps), "rule": "candidate 2 samples vs each reference replica's 2 samples; mean over "
                                                 "replicas"}
    out["n_fixed"] = round(sum(fixed.values()) / R_, 2)
    out["n_broken"] = round(sum(broken.values()) / R_, 2)
    return out


def topic_diff(d64: np.ndarray, ids: list, topics: dict, idx: np.ndarray) -> dict:
    """Per-topic accuracy difference (points, candidate - pooled reference) with a bootstrap interval over the topic's
    items (the shared item resamples restricted to the topic)."""
    out = {}
    lab = np.array([topics.get(i, "unlabeled") for i in ids])
    for t in sorted(set(lab)):
        m = lab == t
        sub = d64[m]
        k = int(m.sum())
        import hashlib
        rng = np.random.default_rng(int(hashlib.sha256(f"topic|{t}".encode()).hexdigest()[:8], 16))
        reps = [100 * sub[rng.integers(0, k, size=k)].mean() for _ in range(max(1, len(idx)))]
        lo, hi = float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))
        out[t] = {"n_items": k, "mean": float(100 * sub.mean()), "lo": lo, "hi": hi, "tag": tag(lo, hi)}
    return out


def readout(sc: Scores, name: str, partner: str | None, topics: dict, idx: np.ndarray) -> dict:
    """Every number of a candidate's attribution card, each with a bootstrap interval over items (shared idx)."""
    v = sc.vectors(name)
    P = 100.0
    res = {"name": name, "usable": v["usable"], "ref": v["ref"]}
    res["total_gain"] = boot(lambda d: P * d.mean(), [v["d64"]], idx)
    res["gain_32k"] = boot(lambda d: P * d.mean(), [v["d32"]], idx)
    res["gain_16k"] = boot(lambda d: P * d.mean(), [v["d16"]], idx)
    res["trunc_cand"] = dict(boot(lambda t: P * t.mean(), [v["trunc_c"]], idx), tag=None)   # rates: no sign tag
    res["trunc_ref"] = dict(boot(lambda t: P * t.mean(), [v["trunc_z"]], idx), tag=None)
    res["trunc_change"] = boot(trunc_change, [v["trunc_c"], v["trunc_z"]], idx)
    res["cap_sensitivity"] = boot(cap_sensitivity, [v["d16"], v["d64"]], idx)
    res["conservative_gain"] = boot(conservative, [v["d64"], v["trunc_c"], v["trunc_z"]], idx)
    if v["dbf"] is not None:
        res["bf_gain"] = boot(lambda d: P * d.mean(), [v["dbf"]], idx)
    if partner is not None:
        vr = sc.vectors(partner)
        res["vs_random"] = boot(vs_random, [v["d64"], vr["d64"]], idx)
    if v["usable"]:
        reps = [(item_acc(sc.ref_recs(n), sc.ids, sc.wide), item_trunc(sc.ref_recs(n), sc.ids, sc.wide))
                for n in sc.ref_names]
        res["topics"] = fixed_broken(v["acc_c"], v["trunc_c"], reps, sc.ids, topics)
    else:                                   # the zero edit: nothing fixed, nothing broken
        res["topics"] = {"fixed": {}, "broken": {}, "n_fixed": 0.0, "n_broken": 0.0, "n_replicas": len(sc.ref_names),
                         "did_not_finish": {"fixed_ref_unfinished": 0.0, "broken_cand_unfinished": 0.0},
                         "rule": "zero edit"}
    res["topic_diff"] = topic_diff(v["d64"], sc.ids, topics, idx)
    rel_tok = (v["tok_c"].mean() - v["tok_z"].mean()) / max(v["tok_z"].mean(), 1.0)
    res["length"] = {"cand_mean_tokens": round(float(v["tok_c"].mean()), 1),
                     "ref_mean_tokens": round(float(v["tok_z"].mean()), 1), "rel_change": round(float(rel_tok), 4),
                     "direction": "shorter" if rel_tok < -0.05 else ("longer" if rel_tok > 0.05 else "same")}
    res["acc_cand"] = round(P * float(v["acc_c"].mean()), 2)
    res["acc_ref"] = round(P * float(v["acc_z"].mean()), 2)
    return res
