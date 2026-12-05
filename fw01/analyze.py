"""FW-01 iter-00 analysis: every number of results.md comes from the JSON written here (no hand-copied numbers).

    python -I fw01/analyze.py smoke --dir OUT/e0_smoke                     -> OUT/e0_smoke/smoke_report.json
    python -I fw01/analyze.py e1    --dir OUT/e1 --out OUT/results [--recorded-test-orig 76.30]
    python -I fw01/analyze.py e2    --score OUT/e2_score --out OUT/results [--n-boot 2000]
    python -I fw01/analyze.py table --out OUT/results                      -> OUT/results/results_iter00.md

Readings and rules: 02_experiment_plan.md E0-E3, §5 (A-1..A-3), §6; thresholds (user, 2026-12-05): δ_C 1.5,
δ_B = δ_D = 0.5 points, V tolerance 0.10. All accuracies / differences are reported in POINTS (×100).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import ladder as LD  # noqa: E402
from fw01 import calibrate as CAL  # noqa: E402
from fw01 import pool as PL  # noqa: E402
from fw01 import splits as S  # noqa: E402

DELTA_C, DELTA_B, DELTA_D, V_TOL = 1.5, 0.5, 0.5, 0.10
BMAX, K64, K32, K16 = 122880, 65536, 32768, 16384
TOL_CAL = 1.0                                  # E0 (i): practical tolerance, points


# ---------------------------------------------------------------- io
def load(d: Path) -> dict:
    """records.jsonl -> {id: samples}; later lines win; a truncated last line (killed writer) is skipped."""
    p = Path(d) / "records.jsonl"
    out = {}
    if not p.exists():
        return out
    lines = p.read_text().splitlines()
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if n == len(lines) - 1:
                continue
            raise
        out[r["id"]] = r["samples"]
    return out


def load_tokens(d: Path, prefix: int | None = None) -> dict:
    """{(id, j): completion token ids}; prefix = keep only the first `prefix` ids (memory: E1 / E2 token files)."""
    out = {}
    for p in sorted((Path(d) / "tokens").glob("block*.jsonl.gz")):
        try:
            with gzip.open(p, "rt") as f:
                for line in f:
                    try:
                        t = json.loads(line)
                    except json.JSONDecodeError:
                        break
                    out[(t["id"], int(t["j"]))] = t["completion"] if prefix is None else t["completion"][:prefix]
        except (EOFError, OSError):
            continue
    return out


def shared_prefixes(a: dict, b: dict | None = None, k: int = 512) -> dict:
    """Seed-independence on real data (impl-00 round 2, claude #1): pairs of samples of the same item that share
    their first k token ids. b None: all pairs within each item of a (E2 parent's 16); else every (a, b) pair of an
    item (E1 seed 42 vs the A/A seed). Any hit = two samples drew the same random stream."""
    by_a, by_b = {}, {}
    for (i, j), t in a.items():
        by_a.setdefault(i, []).append(tuple(t[:k]))
    for (i, j), t in (b or {}).items():
        by_b.setdefault(i, []).append(tuple(t[:k]))
    pairs = hits = 0
    for i, xs in by_a.items():
        if b is None:
            for x in range(len(xs)):
                for y in range(x + 1, len(xs)):
                    pairs += 1
                    hits += xs[x] == xs[y]
        else:
            for x in xs:
                for y in by_b.get(i, []):
                    pairs += 1
                    hits += x == y
    return {"pairs": pairs, "shared_prefix": hits, "prefix_tokens": k, "passed": pairs > 0 and hits == 0}


def pts(c: dict) -> dict:
    """A ladder.ci dict in points."""
    return {k: (v * 100 if isinstance(v, float) and k not in ("level",) and k != "n" else v) for k, v in c.items()}


def complete(recs: dict, ids: list, n: int) -> list:
    return [i for i in ids if i in recs and len(recs[i]) >= n]


def gaps(recs: dict, ids: list, n: int, bf_caps=()) -> tuple[list, int]:
    """(items without exactly the samples j 0..n-1, triggered samples without their BF grade)."""
    miss = [i for i in ids if i not in recs or sorted(int(s["j"]) for s in recs[i]) != list(range(n))]
    nobf = sum(1 for i in ids if i in recs for s in recs[i] for c in bf_caps
               if LD.bf_triggered(s, c) and str(c) not in (s.get("bf") or {}))
    return miss, nobf


def require_complete(name: str, recs: dict, ids: list, bf_caps=(), n: int = 4) -> bool:
    """Final analyses never drop unfinished items silently (impl-00 round 1, agy MAJOR-7). Absent records (the run
    was not made, e.g. a column cut by the stop rule) return False; partial records raise with a resume hint."""
    if not recs:
        return False
    miss, nobf = gaps(recs, ids, n, bf_caps)
    if miss or nobf:
        raise SystemExit(f"{name}: {len(miss)} of {len(ids)} items without samples j 0..{n - 1}, {nobf} triggered "
                         "samples without their BF grade; rerun the generating script (it resumes)")
    return True


def write(out: Path, name: str, obj) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    p.write_text(json.dumps(obj, indent=1, default=_np))
    return p


def _np(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


# ---------------------------------------------------------------- E0 smoke
DET_PAIRS = 64          # 16 items × 4 samples (02 E0 4(o))
CAL_ITEMS = 200         # 200 items × 4 per calibration run (02 E0 4(i))
DUP_PREFIX = 512        # two samples sharing their first 512 tokens = the same random stream
DUP_PAIRS = 32 * 28     # dup run: 32 items × 8 samples (2 seed blocks of 4) -> C(8, 2) = 28 pairs per item


def _mode(paths) -> bool | None:
    """Run mode from the job locks (fw01.gen writes "mock" into job_lock.json): True = mock, False = real, None = no
    lock found. Mixed modes are refused (impl-00 round 2: a missing meta.json must not make a run count as mock)."""
    modes = {bool(json.loads((p / "job_lock.json").read_text()).get("mock"))
             for p in paths if (p / "job_lock.json").exists()}
    if len(modes) > 1:
        raise SystemExit(f"[fw01.analyze] mixed mock and real runs: {[str(p) for p in paths]}")
    return modes.pop() if modes else None


def _server_split(R: dict, cap: int) -> dict:
    """orig[cap] (fw01.gen's answer-region decoding) vs orig_server (the server's own reasoning / content split, what
    the rsicore 16k scorer grades) on every sample that has both."""
    n = bad = 0
    ex = []
    for i, ss in R.items():
        for s in ss:
            if "orig_server" not in s:
                continue
            n += 1
            # the ladder's orig column (what the analysis reads), not the raw s["orig"] entry: a sample cut inside
            # its thinking has no entry and reads 0 (impl-00 round 2)
            if int(LD.orig(s, cap)) != int(s["orig_server"]):
                bad += 1
                ex.append([i, s["j"]])
    return {"checked": n, "mismatch": bad, "examples": ex[:10]}


def smoke(d: Path, cost_run: Path | None = None) -> dict:
    """E0 smoke verdicts. Every hard check must have run on the expected data: the mode comes from the job locks, the
    determinism check needs its 64 pairs, the dup check its 896 pairs, the answer-region check at least one compared
    sample, the thinking-off run must exist and stop at least once, and the cost run's script point must rebuild
    bit-identically (impl-00 round 2: codex MAJOR-8, claude N5/N6, agy R2-m5)."""
    rep = {"dir": str(d)}
    det = d / "determinism"
    if not det.exists():
        rep["determinism"] = {"passed": False, "note": "determinism run missing"}
    else:
        t16, tB = {}, {}
        for r in sorted((det / f"cap{K16}").glob("r*")):
            t16.update(load_tokens(r))
        for r in sorted((det / f"cap{BMAX}").glob("r*")):
            tB.update(load_tokens(r))
        mock = _mode(sorted((det / f"cap{K16}").glob("r*")) + sorted((det / f"cap{BMAX}").glob("r*")))
        n = ok = 0
        bad = []
        for key, a in t16.items():
            b = tB.get(key)
            if b is None:
                continue
            n += 1
            same = (b[:len(a)] == a) if len(a) >= K16 else (b == a)
            ok += int(same)
            if not same:
                bad.append(list(key))
        rep["determinism"] = {"pairs": n, "expected_pairs": DET_PAIRS, "prefix_identical": ok, "mock": mock,
                              "passed": bool(mock is True or (mock is False and n == DET_PAIRS and ok == n)),
                              "mismatches": bad[:10]}
        if mock is None:
            rep["determinism"]["note"] = "no job_lock.json in the determinism runs: mode unknown, not passed"
    cal = d / "calibrate"
    if not cal.exists():
        rep["calibrate"] = {"passed": False, "note": "calibration run missing"}
    else:
        cmode = _mode([cal / x for x in ("n16_c32", "n16_c8", "bmax", "dup", "think_off")])
        A, B, C = load(cal / "n16_c32"), load(cal / "n16_c8"), load(cal / "bmax")
        meta = json.loads((cal / "calibrate_meta.json").read_text()) if (cal / "calibrate_meta.json").exists() else {}
        ids = [i for i in sorted(A) if i in B and i in C and min(len(A[i]), len(B[i]), len(C[i])) >= 4]
        res = {"n_items": len(ids), "expected_items": CAL_ITEMS, "complete": len(ids) == CAL_ITEMS}
        if ids:
            accA, accB = LD.matrix(A, ids, K16), LD.matrix(B, ids, K16)
            accC = LD.matrix(C, ids, K16)
            trA, trB, trC = LD.trunc_vec(A, ids, K16), LD.trunc_vec(B, ids, K16), LD.trunc_vec(C, ids, K16)
            res["acc_bmax_cut_minus_native"] = {"ci90": pts(LD.ci(accC - accA, 0.90)), "ci95": pts(LD.ci(accC - accA))}
            res["trunc_bmax_cut_minus_native"] = {"ci90": pts(LD.ci(trC - trA, 0.90)), "ci95": pts(LD.ci(trC - trA))}
            res["reference_native_vs_native"] = {"acc_ci95": pts(LD.ci(accB - accA)), "trunc_ci95": pts(LD.ci(trB - trA))}
            res["acc_orig_bmax_cut_minus_native"] = pts(LD.ci(LD.matrix(C, ids, K16, "orig") - LD.matrix(A, ids, K16,
                                                                                                           "orig"), 0.90))
            eq = lambda c: -TOL_CAL < c["lo"] and c["hi"] < TOL_CAL  # noqa: E731
            res["tost_acc"] = eq(res["acc_bmax_cut_minus_native"]["ci90"])
            res["tost_trunc"] = eq(res["trunc_bmax_cut_minus_native"]["ci90"])
            Dr = load(cal / "dup")
            split = {"n16_c32": _server_split(A, K16), "n16_c8": _server_split(B, K16), "bmax": _server_split(C, BMAX),
                     "dup": _server_split(Dr, 4096)}      # 4k: many samples cut while answering (claude N5)
            res["server_split"] = split
            hard = {"complete_800_per_run": res["complete"],
                    "native_length_at_cap": all((s["finish"] != "length") or s["n_tok"] == K16
                                                for R in (A, B) for i in ids for s in R[i]),
                    "native_stop_within_cap": all((s["finish"] != "stop") or s["n_tok"] <= K16
                                                  for R in (A, B) for i in ids for s in R[i]),
                    "bmax_length_at_cap": all((s["finish"] != "length") or s["n_tok"] == BMAX for i in ids for s in C[i]),
                    "answer_region_matches_server_split": (all(v["mismatch"] == 0 for v in split.values())
                                                           and sum(v["checked"] for v in split.values()) >= 1)}
            res["stop_with_empty_content"] = {k: int(sum(bool(s.get("empty")) for i in ids for s in R[i]))
                                              for k, R in (("n16_c32", A), ("n16_c8", B), ("bmax", C))}
            # seed blocks must not overlap: no two samples of an item may share their first DUP_PREFIX tokens
            dup = load_tokens(cal / "dup")
            if cmode is False or dup:
                pairs = hits = hits64 = 0
                for i in Dr:
                    seqs = [dup[(i, int(s["j"]))][:DUP_PREFIX] for s in Dr[i] if (i, int(s["j"])) in dup]
                    for x in range(len(seqs)):
                        for y in range(x + 1, len(seqs)):
                            pairs += 1
                            hits += int(seqs[x] == seqs[y])
                            hits64 += int(seqs[x][:64] == seqs[y][:64])    # descriptive (agy r2 #1)
                res["duplicate_samples"] = {"pairs": pairs, "expected_pairs": DUP_PAIRS, "shared_prefix": hits,
                                            "prefix_tokens": DUP_PREFIX, "shared_first_64_descriptive": hits64}
                # positive control (claude r2 #1): dup's block 0 and n16_c32 share seed, item and j, so their first
                # 512 tokens should agree; a low rate means "0 shared" above has no power (descriptive)
                ref = load_tokens(cal / "n16_c32", DUP_PREFIX)
                pc = [int(ref[k][:DUP_PREFIX] == v[:DUP_PREFIX]) for k, v in dup.items() if k[1] < 4 and k in ref]
                res["duplicate_samples"]["positive_control_same_seed_agree"] = (float(np.mean(pc)) if pc else None)
                res["duplicate_samples"]["positive_control_pairs"] = len(pc)
                hard["no_duplicate_samples"] = pairs == DUP_PAIRS and hits == 0
            else:
                res["duplicate_samples"] = {"note": "mock run: no token files" if cmode else "dup run missing"}
                hard["no_duplicate_samples"] = cmode is True
            # BF path (dup run, BF at its 4k cap): every triggered sample has its forced-answer grade
            trig = [(i, s) for i in Dr for s in Dr[i] if LD.bf_triggered(s, 4096)]
            nobf = sum(1 for i, s in trig if "4096" not in (s.get("bf") or {}))
            res["bf_path"] = {"cap": 4096, "triggered": len(trig), "missing": nobf}
            hard["bf_path_works"] = len(trig) > 0 and nobf == 0
            off = load(cal / "think_off")
            hard["think_off_present"] = bool(off)
            if off:
                n_off = sum(len(v) for v in off.values())
                tags = sum(bool(s.get("think_tag")) for v in off.values() for s in v)
                stop = sum(s["finish"] == "stop" for v in off.values() for s in v)
                empty = int(sum(bool(s.get("empty")) for v in off.values() for s in v))
                misroute = int(sum(bool(s.get("parser_misroute")) for v in off.values() for s in v))
                res["think_off"] = {"samples": n_off, "emitted_think_close": tags, "stop_rate": stop / max(n_off, 1),
                                    "empty_stop": empty, "parser_misroute": misroute,
                                    "note": "parser_misroute = the answer came back as reasoning_content and was "
                                            "graded from there (fw01.gen)"}
                mis_txt = [bool(s.get("misroute_text_matches_ids")) for v in off.values() for s in v
                           if s.get("parser_misroute")]
                res["think_off"]["misroute_text_matches_ids"] = f"{sum(mis_txt)}/{len(mis_txt)}"
                hard["think_off_no_think_close"] = tags == 0 and n_off > 0
                hard["think_off_no_empty_answer"] = empty == 0 and n_off > 0
                hard["think_off_stops"] = stop > 0         # an all-cap column would pass the empty check vacuously
                hard["think_off_misroute_text_matches"] = all(mis_txt)
            res["hard_checks"] = hard
            tA, tC = load_tokens(cal / "n16_c32"), load_tokens(cal / "bmax")
            agree = [int(tC[k][:len(v)] == v) for k, v in tA.items() if k in tC]
            res["token_agreement_descriptive"] = float(np.mean(agree)) if agree else None
            res["unit_cost"] = {k: (meta.get(k) or {}).get("gpu_seconds_per_sample") for k in ("n16_c32", "n16_c8", "bmax")}
            # E0 rule "120k 单价 > 64k × 1.3" (02 E0 decision rule): decode tokens per sample at B_max over the same
            # trajectories capped at 64k (impl-00 round 1: price from the B_max run's token counts)
            ntok = [int(s["n_tok"]) for i in ids for s in C[i]]
            ratio = sum(ntok) / max(sum(min(x, 65536) for x in ntok), 1)
            res["price_ratio_bmax_vs_64k"] = {"tokens": ratio, "rule_fires": bool(ratio > 1.3),
                                              "advice": "E1_BMAX_SUBSET=1000" if ratio > 1.3 else "full B_max"}
            res["passed"] = bool(res["tost_acc"] and res["tost_trunc"] and all(hard.values()))
        res["mock"] = cmode
        rep["calibrate"] = res
    rep["script_point"] = _script_point(cost_run)
    rep["A1_smoke_part"] = bool((rep.get("determinism") or {}).get("passed")) and \
        bool((rep.get("calibrate") or {}).get("passed")) and bool(rep["script_point"].get("passed"))
    write(d, "smoke_report.json", rep)
    print(json.dumps({"determinism": (rep.get("determinism") or {}).get("passed"),
                      "calibrate": (rep.get("calibrate") or {}).get("passed"),
                      "price_ratio": ((rep.get("calibrate") or {}).get("price_ratio_bmax_vs_64k") or {}).get("advice")},
                     indent=1))
    return rep


def _script_point(cost_run: Path | None) -> dict:
    """The E0 cost run's script point P1 (fw01.arms): built, its GPU seconds (charged / measured), and the same-screen
    rebuild bit-identical (02 baseline list; impl-00 round 2, claude N6 / agy R2-m5 / codex MINOR-1)."""
    if cost_run is None:
        return {"passed": False, "note": "--cost-run not given: the script point P1 was not checked"}
    checks = sorted(Path(cost_run).glob("**/fw01_arms_checks.json"))
    rows = [json.loads(x) for p in sorted(Path(cost_run).glob("**/fw01_arms.jsonl"))
            for x in p.read_text().splitlines() if x.strip()]
    script = [r for r in rows if r.get("arm") == "script"]
    out = {"cost_run": str(cost_run), "script_rows": [{k: r.get(k) for k in
                                                       ("cid", "tuple", "error", "tool_gpu_seconds",
                                                        "tool_gpu_seconds_measured", "tool_budget")} for r in script],
           "checks": [json.loads(p.read_text()).get("script_rerun") for p in checks]}
    built = bool(script) and all(r.get("artifact") and not r.get("error") for r in script)
    same = bool(out["checks"]) and all((c or {}).get("bit_identical") for c in out["checks"])
    out.update(built=built, rebuild_bit_identical=same, passed=built and same)
    return out


# ---------------------------------------------------------------- E1
AA_SEED = 542           # fw01.e1.SEEDS: A/A seed; 542 + 1000b + k never equals 42 + 1000b2 + k2 (offset 500)


def panel(d: Path, key: str, seed: int) -> tuple[dict, set]:
    """All records of one model and seed on the 2,000-item panel, and the ids whose trajectories reached B_max (the
    whole panel, or the --bmax-subset ids; the rest were generated at 64k and are never read above 64k)."""
    recs, hi = {}, set()
    for part in ("pdev", "test"):
        ph, pl = d / key / f"{part}_s{seed}", d / key / f"{part}64_s{seed}"
        r, r64 = load(ph), load(pl)
        both = set(r) & set(r64)
        if both:      # a 64k record must never overwrite a B_max one (impl-00 round 2, codex MAJOR-9)
            raise SystemExit(f"E1 {key} s{seed} {part}: {len(both)} ids in both the B_max run and the 64k run "
                             "(mixed resume directories?)")
        for p_, rr, want in ((ph, r, None), (pl, r64, K64)):
            if not rr:
                continue
            lk = _lock(p_)
            if want is not None and int(lk["cap"]) != want:
                raise SystemExit(f"{p_}: cap {lk['cap']} in its job_lock.json, expected {want}")
        recs.update(r)
        hi |= set(r)
        recs.update(r64)
    return recs, hi


def _lock(p: Path) -> dict:
    lk = Path(p) / "job_lock.json"
    if not lk.exists():
        raise SystemExit(f"{p}: records without job_lock.json; analyses read only locked runs")
    return json.loads(lk.read_text())


def panel_bmax_caps(d: Path) -> dict:
    """{run dir: cap} of every B_max run under the E1 directory (from the job locks)."""
    out = {}
    for key in ("m0", "m_end", "m1"):
        for p_ in sorted((d / key).glob("*_s*")) if (d / key).exists() else []:
            # the B_max ladder runs only: pdev_s<seed> / test_s<seed> (not pdev64_s*, not the thinking-off runs)
            if (p_.is_dir() and re.fullmatch(r"(pdev|test)_s\d+", p_.name) and (p_ / "records.jsonl").exists()):
                out[str(p_)] = int(_lock(p_)["cap"])
    return out


def e1(d: Path, out: Path, recorded_test_orig: float | None, n_boot: int) -> dict:
    meta = {k: json.loads((d / k / "e1_meta.json").read_text()) for k in ("m0", "m_end", "m1")
            if (d / k / "e1_meta.json").exists()}
    # one B_max for every model, checked against the job locks (impl-00 round 2, codex MAJOR-9: not the max of the
    # models' metadata)
    caps = set(panel_bmax_caps(d).values()) | {int(m.get("bmax", BMAX)) for m in meta.values()}
    if len(caps) > 1:
        raise SystemExit(f"E1: B_max differs between runs / models: {sorted(caps)}; use one B_max for all models")
    bmax = caps.pop() if caps else BMAX
    (m0, hi0), (m0b, hi0b) = panel(d, "m0", 42), panel(d, "m0", AA_SEED)
    (mend, hie), (m1, hi1) = panel(d, "m_end", 42), panel(d, "m1", 42)
    pdev, test = S.role("P_dev"), S.panel_test_ids()
    allids = pdev + test
    subset = any(m.get("bmax_subset") for m in meta.values())
    rep = {"bmax": bmax, "caps": [K16, K32, K64, bmax], "bmax_subset": subset, "aa_seed": AA_SEED,
           "meta": {k: {kk: v.get(kk) for kk in ("model_path", "gpu_hours", "errors", "bmax_subset")}
                    for k, v in meta.items()}}
    models = {"m0_s42": (m0, hi0), f"m0_s{AA_SEED}": (m0b, hi0b), "m_end": (mend, hie), "m1": (m1, hi1)}
    # every panel that exists must be complete on all 2,000 items with its BF passes, and all models must share the
    # same B_max ids (impl-00 round 1, agy MAJOR-7)
    tset = set(test)
    present = {}
    for name, (R, hi) in models.items():
        present[name] = require_complete(f"E1 {name}", R, allids)
        if present[name]:
            require_complete(f"E1 {name} (BF-64k)", R, allids, bf_caps=(K64,))
            require_complete(f"E1 {name} (BF-16k, test)", R, [i for i in allids if i in tset], bf_caps=(K16,))
    his = {name: frozenset(hi) for name, (R, hi) in models.items() if present[name]}
    if len(set(his.values())) > 1:
        raise SystemExit(f"E1: the models' B_max id sets differ ({ {k: len(v) for k, v in his.items()} }); "
                         "all models must use the same --bmax-subset")
    rep["models_present"] = present
    rep["summary"] = {}
    for name, (R, hi) in models.items():
        ids = complete(R, allids, 4)
        ids_hi = [i for i in ids if i in hi]
        if ids:
            s = LD.summary(R, caps=(K16, K32, K64), ids=ids, bf_cap=K64)
            row = {"n_items": s["n_items"], "bf64": _p(s["bf"]), "bf_trigger_rate": s["bf_trigger_rate"],
                   "caps": {c: {k: (v if k == "avg_tokens" else _p(v)) for k, v in x.items()}
                            for c, x in s["caps"].items()}}
            if ids_hi:
                sb = LD.summary(R, caps=(bmax,), ids=ids_hi, bf_cap=K64)
                row["caps"][str(bmax)] = {k: (v if k == "avg_tokens" else _p(v)) for k, v in sb["caps"][str(bmax)].items()}
                row["n_items_bmax"] = len(ids_hi)
                # δ_B on the B_max trajectories only (impl-00 round 1, codex #14)
                row["delta_B"] = _dB(LD.delta_B_check(R, ids_hi, lo=K64, hi=bmax, delta_B=DELTA_B, n_boot=n_boot))
            rep["summary"][name] = row
    rep["delta_B_non_binding"] = {k: (v.get("delta_B") or {}).get("non_binding") for k, v in rep["summary"].items()}
    # pairs vs M_0 (seed 42): H = B_max on the B_max ids (main), BF-64k; 16k / 32k / 64k also on the whole panel
    rep["pairs"] = {}
    for name, (R, hi) in (("m_end_vs_m0", (mend, hie)), ("m1_vs_m0", (m1, hi1)),
                          (f"aa_m0s{AA_SEED}_vs_m0s42", (m0b, hi0b))):
        ids = [i for i in complete(R, allids, 4) if i in m0 and len(m0[i]) >= 4]
        ids_hi = [i for i in ids if i in hi and i in hi0]
        if not ids_hi:
            continue
        pr = LD.Pair(cand=R, parent=m0, ids=ids_hi, tight=K16, H=bmax, bf_cap=K64)
        r = pr.report(caps=(K16, K32, K64, bmax), n_boot=n_boot)
        c90 = LD.ci(pr.d(bmax), 0.90, n_boot)
        r["two_column_H"] = LD.two_column(pts(c90), pts(r["delta"][str(bmax)]["strict"]), DELTA_C)   # points
        r["delta90_H"] = pts(c90)
        r["n_items_H"] = len(ids_hi)
        rep["pairs"][name] = _pair_points(r)
        if len(ids) > len(ids_hi):        # B_max subset: the 64k ladder on the whole panel as a companion reading
            p64 = LD.Pair(cand=R, parent=m0, ids=ids, tight=K16, H=K64, bf_cap=K64)
            r64 = p64.report(caps=(K16, K32, K64), n_boot=n_boot)
            r64["two_column_H"] = LD.two_column(pts(LD.ci(p64.d(K64), 0.90, n_boot)),
                                                pts(r64["delta"][str(K64)]["strict"]), DELTA_C)
            rep["pairs"][name]["panel_H64"] = _pair_points(r64)
        for part, pids in (("pdev", pdev), ("test", test)):
            sub = [i for i in ids if i in set(pids)]
            if sub:
                rep["pairs"][name][f"delta_16k_strict_{part}"] = pts(LD.ci(LD.Pair(cand=R, parent=m0, ids=sub).d(K16),
                                                                      0.95, n_boot))
    # A-3 cross-seed known-answer test (H = B_max on the B_max ids; BF-64k)
    ids = [i for i in complete(m0, allids, 4) if i in m0b and len(m0b[i]) >= 4 and i in hi0 and i in hi0b]
    if ids:
        sub42, subb = {i: m0[i] for i in ids}, {i: m0b[i] for i in ids}
        cs = LD.cross_seed_test(sub42, subb, H=bmax, n_boot=n_boot, bf_cap=K64)
        for part in ("pseudo", "aa"):        # points, like every other difference in this file (agy MAJOR-7)
            cs[part] = {k: (pts(v) if isinstance(v, dict) and "lo" in v else v) for k, v in cs[part].items()}
        rep["A3_cross_seed"] = json.loads(json.dumps(cs, default=_np))
    # reproduction (A-1, second half): M_0 16k test reading, column (i), vs the server record. The record is another
    # independent 4-sample read, so the tolerance is the A/A noise band CENTRED AT 0: |ours − record| ≤ half the
    # width of the A/A 95% CI of two independent reads (impl-00 round 1, codex #10 / claude M2)
    tids = [i for i in test if i in m0 and i in m0b]
    if tids:
        # the server record was scored by the pre-2026-12-05 grader: compare with the same grader (orig_legacy);
        # the math_verify reading is reported next to it (user decision 2026-12-05, audit-02 #4)
        ours = float(LD.matrix(m0, tids, K16, "orig_legacy").mean() * 100)
        aa = pts(LD.ci(LD.matrix(m0b, tids, K16, "orig") - LD.matrix(m0, tids, K16, "orig"), 0.95, n_boot))
        half = (aa["hi"] - aa["lo"]) / 2
        r = {"ours_orig16_test": ours, "grader": "legacy (as the record)",
             "ours_orig16_test_math_verify": float(LD.matrix(m0, tids, K16, "orig").mean() * 100),
             "aa_ci95": [aa["lo"], aa["hi"]], "band": [-half, half],
             "recorded": recorded_test_orig}
        if recorded_test_orig is not None:
            diff = ours - recorded_test_orig
            r.update(diff=diff, passed=bool(abs(diff) <= half))
            if not r["passed"]:       # a given record that does not reproduce stops the chain (codex MAJOR-4)
                r["blocking"] = True
        else:
            r.update(passed=None, note="server record not provided: reproduction reported only (02 E0 decision rule)")
        rep["reproduction"] = r
    # the A/A seed's independence on real data: no sample of seed 542 shares its first 512 tokens with a sample of
    # seed 42 on the same item (claude r2 #1; reported)
    t42, t542 = {}, {}
    for part in ("pdev", "test", "pdev64", "test64"):
        t42.update(load_tokens(d / "m0" / f"{part}_s42", DUP_PREFIX))
        t542.update(load_tokens(d / "m0" / f"{part}_s{AA_SEED}", DUP_PREFIX))
    if t42 and t542:
        rep["aa_seed_independence"] = shared_prefixes(t42, t542, DUP_PREFIX)
    # RP bridge on the test 500: BF-16k and strict-16k, M_0 and M_end
    br = {}
    for name, R in (("m0", m0), ("m_end", mend)):
        ids = [i for i in test if i in R]
        if ids:      # completeness and BF-16k were checked above (require_complete)
            br[name] = {"strict16": float(LD.matrix(R, ids, K16).mean() * 100),
                        "bf16": float(LD.matrix(R, ids, K16, "bf").mean() * 100), "n_items": len(ids)}
    rep["rp_bridge_test"] = br
    # thinking off (m0, m_end), both decodings
    toff = {}
    for dec in ("off_card", "off_same"):
        Rs = {}
        for key in ("m0", "m_end"):
            R = load(d / key / f"{dec}_pdev")
            R.update(load(d / key / f"{dec}_test"))
            if not require_complete(f"E1 thinking off {dec} {key}", R, allids):
                continue
            Rs[key] = R
            s = LD.summary(R, caps=(K16, K32), ids=allids, bf_cap=K32)
            toff[f"{dec}_{key}"] = {"n_items": len(allids), "acc32k": float(LD.matrix(R, allids, K32).mean() * 100),
                                    "trunc32k": float(LD.trunc_vec(R, allids, K32).mean() * 100),
                                    "pass4_32k": _p(s["caps"][str(K32)]["pass4"]),
                                    "avg_tokens_32k": s["caps"][str(K32)]["avg_tokens"],
                                    "emitted_think_close": int(sum(bool(x.get("think_tag")) for i in allids
                                                                   for x in R[i])),
                                    "parser_misroute": int(sum(bool(x.get("parser_misroute")) for i in allids
                                                               for x in R[i]))}
        if len(Rs) == 2:     # 03 L70: the paired M_end − M_0 difference per decoding (agy MAJOR-7)
            dv = LD.matrix(Rs["m_end"], allids, K32) - LD.matrix(Rs["m0"], allids, K32)
            c95, c90 = LD.ci(dv, 0.95, n_boot), LD.ci(dv, 0.90, n_boot)
            toff[f"{dec}_m_end_minus_m0"] = {"ci95": pts(c95), "ci90": pts(c90),
                                             "two_column": LD.two_column(pts(c90), pts(c95), DELTA_C),
                                             "sign_flip": LD.sign_flip(dv, n_boot)}
    rep["thinking_off"] = toff
    # adapter-sum bridge: M_0 + C_1 + C_2 + C_3 vs the merged M_end on the test 500, against the A/A band
    asum = load(d / "m0" / "adapter_sum_test")
    if require_complete("E1 adapter_sum_test", asum, test, bf_caps=(K16, K64)) and present["m_end"]:
        # the A/A band is computed on exactly the items of the comparison (agy MAJOR-7: the 2,000-item band was
        # half as wide as a 500-item one)
        ids = [i for i in test if i in hie]
        ab = {"n_items_bmax": len(ids), "n_items_64k": len(test)}
        if ids:
            ab["delta_bmax_strict"] = pts(LD.ci(LD.matrix(asum, ids, bmax) - LD.matrix(mend, ids, bmax), 0.95, n_boot))
            if present[f"m0_s{AA_SEED}"]:
                ab["aa_band_bmax"] = pts(LD.ci(LD.matrix(m0b, ids, bmax) - LD.matrix(m0, ids, bmax), 0.95, n_boot))
        ab["delta_64k_strict"] = pts(LD.ci(LD.matrix(asum, test, K64) - LD.matrix(mend, test, K64), 0.95, n_boot))
        if present[f"m0_s{AA_SEED}"]:
            ab["aa_band_64k"] = pts(LD.ci(LD.matrix(m0b, test, K64) - LD.matrix(m0, test, K64), 0.95, n_boot))
        rep["adapter_sum_vs_merged"] = ab
    write(out, "e1.json", rep)
    print(json.dumps({"pairs": {k: {"H": v.get("two_column_H"), "verdict": v.get("verdict")} for k, v in rep["pairs"].items()},
                      "A3": (rep.get("A3_cross_seed") or {}).get("passed"),
                      "reproduction": (rep.get("reproduction") or {}).get("passed")}, indent=1, default=_np))
    return rep


# ---------------------------------------------------------------- shared formatting
def _p(x):
    return None if x is None else (x * 100 if isinstance(x, float) else x)


def _dB(r: dict) -> dict:
    return {"lo": r["lo"], "hi": r["hi"], "increment_points": r["increment_points"], "non_binding": r["non_binding"],
            "delta_B": r["delta_B"]}


def _pair_points(r: dict) -> dict:
    out = dict(r)
    out["delta"] = {c: {col: pts(v) for col, v in x.items()} for c, x in r["delta"].items()}
    for k in ("L_parent", "L_cand", "shrink", "bf", "improvement"):
        out[k] = pts(r[k])
    out["trunc"] = {c: {k: v * 100 for k, v in x.items()} for c, x in r["trunc"].items()}
    out["bounds_H"] = [x * 100 for x in r["bounds_H"]]
    return out


# ---------------------------------------------------------------- E2 (and E3 a/b)
E2_GROUPS = (1, 2, 3, 4, 5, 6)


def pool_digest(pool: PL.Pool) -> str:
    """sha256 of everything a reading is computed from: the candidates (group, arm, cid, usable) and the per-item
    paired difference matrices (NaN rows included)."""
    import hashlib
    h = hashlib.sha256()
    h.update(json.dumps([(c["group"], c["arm"], c["cid"], bool(c.get("usable"))) for c in pool.cands]).encode())
    for key in sorted(pool.D, key=str):
        h.update(str(key).encode())
        h.update(np.ascontiguousarray(np.nan_to_num(pool.D[key], nan=-999.0)).tobytes())
    return h.hexdigest()[:16]


def check_complete_pool(cj: dict) -> None:
    """One look (02 §8 stop rule; impl-00 round 1, codex #2 / claude M3): the E2 readings are computed once, on all
    six screen groups with every expected candidate row. Two scored groups are for the cost extrapolation
    (fw01/score.py cost), never for a reading."""
    groups = sorted({int(r["group"]) for r in cj["candidates"]})
    if groups != list(E2_GROUPS):
        raise SystemExit(f"E2 analysis needs all six groups {list(E2_GROUPS)}; candidates.json has {groups}. "
                         "For the stop rule use `fw01/score.py cost` (reads no score).")
    exp = cj.get("expected") or {}
    bad = []
    for g in E2_GROUPS:
        e = exp.get(str(g))
        if not e:
            bad.append(f"g{g}: no expected counts (re-run fw01/score.py collect)")
            continue
        for arm, n in e.items():
            have = sum(1 for r in cj["candidates"] if int(r["group"]) == g and r["arm"] == arm)
            if have != int(n):
                bad.append(f"g{g} {arm}: {have} rows, expected {n}")
    if bad:
        raise SystemExit("E2 pool incomplete: " + "; ".join(bad[:8]))


def load_pool(score: Path, n_boot: int, seed: int = 42) -> tuple[PL.Pool, dict]:
    cj = json.loads((score / "candidates.json").read_text())
    check_complete_pool(cj)
    parent = load(score / "gen" / "parent")
    sel, ev = S.role("P_sel"), S.role("P_eval")
    ids = sel + ev
    cands, incomplete = [], []
    for r in cj["candidates"]:
        items = load(score / "gen" / r["name"]) if r.get("usable") else {}
        if r.get("usable"):
            # exactly the samples j 0..3 per item and every triggered BF-64k grade, before any reading (impl-00
            # round 2, codex MAJOR-9): a duplicated or shifted j must not enter the aligned-4 view
            miss, nobf = gaps(items, ids, 4, (K64,))
            if miss or nobf:
                incomplete.append(f"{r['name']} ({len(miss)} items without j 0..3, {nobf} BF missing)")
            elif int(_lock(score / "gen" / r["name"])["cap"]) != K64:
                raise SystemExit(f"{r['name']}: scored at a cap other than {K64} (job_lock.json)")
        if r.get("usable") is None and r.get("buildable"):
            incomplete.append(r["name"] + " (not guarded / scored yet)")
        cands.append({"group": r["group"], "arm": r["arm"], "cid": r["name"], "order": r["order"],
                      "usable": bool(r.get("usable")), "items": items, "row": r})
    if incomplete:      # never silently turn an unfinished scoring into "unusable, Y = 0"
        raise SystemExit(f"scoring incomplete for {len(incomplete)} candidate(s), rerun fw01/score.py run "
                         f"(it resumes): {incomplete[:6]}")
    missing, nobf = gaps(parent, ids, 16, (K64,))
    if missing or nobf:
        raise SystemExit(f"parent scoring incomplete: {len(missing)} items without samples j 0..15, {nobf} triggered "
                         "samples without BF-64k; rerun fw01/score.py run (it resumes)")
    if int(_lock(score / "gen" / "parent")["cap"]) != K64:
        raise SystemExit(f"parent scored at a cap other than {K64} (job_lock.json)")
    return PL.Pool(parent=parent, cands=cands, sel_ids=sel, eval_ids=ev, n_boot=n_boot, seed=seed), cj


def confirm_results(score: Path, n_boot: int, frozen: list[str]) -> list[dict] | None:
    """B_max × 4 re-scoring on the P_dev subset: per candidate the strict-B_max and BF-64k paired gains; the
    intersection p (max of the two one-sided bootstrap p-values, (k + 1) / (n + 1) floor) goes into a Holm step-down
    over the FROZEN confirmation list (its size is the family size, whatever was scored) at one-sided α = 0.025
    (= the two-sided 95% lower bound > 0). None = not run yet. Incomplete records raise."""
    cdir = score / "confirm"
    if not frozen or not cdir.exists():
        return None
    ids = json.loads((score / "confirm_ids.json").read_text())
    from fw01.score import pdev_subset
    if ids != pdev_subset() or len(set(ids)) != 500:      # the pre-drawn 500 unique P_dev ids (codex MAJOR-3)
        raise SystemExit(f"{score / 'confirm_ids.json'}: not the pre-drawn 500-item P_dev subset")
    par = load(cdir / "parent")

    def full(R: dict, who: str):
        miss = [i for i in ids if i not in R or sorted(int(s["j"]) for s in R[i]) != [0, 1, 2, 3]]
        nobf = [i for i in ids if i in R for s in R[i]
                if LD.bf_triggered(s, K64) and str(K64) not in (s.get("bf") or {})]
        if miss or nobf:
            raise SystemExit(f"confirmation incomplete for {who}: {len(miss)} items without samples j 0..3, "
                             f"{len(nobf)} triggered samples without BF-64k; rerun fw01/score.py confirm (resumes)")
    full(par, "parent")
    # the Holm thresholds go down to 0.025 / 3 ≈ 0.0083: at least 10,000 replicates (agy MINOR-1); both columns use
    # the same item resampling (one seed), so the intersection is taken replicate by replicate on one draw
    n_boot = max(int(n_boot), 10000)
    out, pvals = [], {}
    for name in frozen:
        R = load(cdir / name)
        if not R:
            pvals[name] = 1.0
            out.append({"cid": name, "scored": False})
            continue
        full(R, name)
        pr = LD.Pair(cand=R, parent=par, ids=ids, tight=K16, H=BMAX, bf_cap=K64)
        ds, db = pr.d(BMAX), (LD.matrix(R, ids, K64, "bf") - LD.matrix(par, ids, K64, "bf"))
        cs, cb = LD.ci(ds, 0.95, n_boot), LD.ci(db, 0.95, n_boot)
        bs, bb = LD.boot_mean(ds, n_boot, seed=42), LD.boot_mean(db, n_boot, seed=42)
        p = max(float(((bs <= 0).sum() + 1) / (bs.size + 1)), float(((bb <= 0).sum() + 1) / (bb.size + 1)))
        pvals[name] = p
        out.append({"cid": name, "scored": True, "n_items": len(ids), "strict_bmax": pts(cs), "bf64": pts(cb),
                    "p_intersection": p, "improvement": pts(LD.ci(pr.improvement_vec(), 0.95, n_boot))})
    h = PL.holm(pvals, alpha=0.025)
    for r in out:
        r["holm"] = h[r["cid"]]
        ok = h[r["cid"]]["reject"] and r.get("scored")
        r["strict_lo"] = r["strict_bmax"]["lo"] if ok else -1.0
        r["bf_lo"] = r["bf64"]["lo"] if ok else -1.0
    return out


def five_fold_W8(pool: PL.Pool, rule: str = "strict64", seed: int = 7) -> float:
    """Sensitivity: 5-fold cross-fitting on P_sel ∪ P_eval (select on 400 items, read on 100), point estimate."""
    cat = {k: np.hstack([pool.D[(k, "sel")], pool.D[(k, "eval")]]) for k in (rule, "readout")}
    n = cat[rule].shape[1]
    folds = np.array_split(np.random.default_rng(seed).permutation(n), 5)
    vals = []
    for g in pool.groups:
        mem = pool.idx(g, "E0")
        ws = []
        for f in folds:
            rest = np.setdiff1d(np.arange(n), f)
            with np.errstate(invalid="ignore"):
                sg, ro = cat[rule][:, rest].mean(axis=1), cat["readout"][:, f].mean(axis=1)
            w = pool._winner(sg, mem)
            ws.append(0.0 if w is None else float(ro[w]))
        vals.append(np.mean(ws))
    return float(np.mean(vals))


# the selection rules and folds (the block that selects) each two-column reading depends on: W = 0 when none of
# them had a passing E_0 candidate in the point estimate (impl-00 round 2, codex MINOR-2: per fold, not merged)
BOTH, SEL, EVAL = ("sel", "eval"), ("sel",), ("eval",)
TC_RULES = {"W8_E0_strict64": (("strict64",), BOTH), "W8_E0_strict64_fold_sel": (("strict64",), SEL),
            "W8_E0_strict64_fold_eval": (("strict64",), EVAL), "W8_E0_orig16": (("orig16",), BOTH),
            "W8_E0_strict16": (("strict16",), BOTH),
            "H2_main": (("strict64", "orig16"), BOTH), "H2_scoring": (("strict16", "orig16"), BOTH),
            "H2_cap": (("strict64", "strict16"), BOTH),
            "H2_main_aligned": (("strict64_al", "orig16"), BOTH),
            "H2_scoring_aligned": (("strict16_al", "orig16"), BOTH),
            "H2_cap_aligned": (("strict64_al", "strict16_al"), BOTH),
            "H2_scoring_all16": (("strict16", "orig16_all"), BOTH), "H2_main_all16": (("strict64", "orig16_all"), BOTH),
            "Y_E0": (("strict64",), SEL), "Ycf_E0": (("strict64",), BOTH)}


def e2(score: Path, out: Path, n_boot: int, calibration: Path | None = None) -> dict:
    pool, cj = load_pool(score, n_boot)
    # decision rule v2 (audit-01, user 2026-12-05): the calibration (fw01/calibrate.py, 0 GPU, run before this first
    # analysis) must match this pool and rule; without it Z is not allowed and the three-arm family is exploratory
    cpath = Path(calibration) if calibration else Path(out) / "calibration.json"
    cal, cal_why = CAL.check_calibration(json.loads(cpath.read_text()) if cpath.exists() else None, pool, n_boot)
    means = pool._means()
    rep = {"score_dir": str(score), "n_candidates": len(pool.cands), "groups": pool.groups,
           "deltas": {"C": DELTA_C, "B": DELTA_B, "D": DELTA_D, "V_tol": V_TOL}, "rule_version": PL.RULE_VERSION,
           "calibration": {"path": str(cpath), "used": cal is not None, "why_not": cal_why,
                           **({k: cal.get(k) for k in ("Z_ok", "Z_max_rate", "holm_ok", "holm_max_fwer", "reps",
                                                        "theta", "limitations")} if cal else {})}}
    rep["point"] = pool.stats(means)
    boot = pool.bootstrap()
    rep["bootstrap"] = boot
    def passers(rule, b):
        return any(not np.isnan(means[(rule, b)][k]) and means[(rule, b)][k] > 0
                   for g in pool.groups for k in pool.idx(g, "E0"))
    pf = {(r, b): bool(passers(r, b)) for r in list(PL.RULES) + list(PL.SAME_VIEW) for b in BOTH}
    passed = {r: pf[(r, "sel")] or pf[(r, "eval")] for r in list(PL.RULES) + list(PL.SAME_VIEW)}
    any_pass = passed["strict64"]
    rep["any_E0_passed_selection"] = bool(any_pass)
    rep["E0_passed_selection_by_rule"] = passed
    rep["E0_passed_selection_by_rule_fold"] = {f"{r}:{b}": v for (r, b), v in pf.items()}
    tc_keys = ("W8_E0_strict64", "W8_E0_orig16", "W8_E0_strict16", "E0_minus_script_W4", "E0_minus_random_W4",
               "H2_main", "H2_scoring", "H2_cap", "H2_main_aligned", "H2_scoring_aligned", "H2_cap_aligned",
               "H2_scoring_all16",
               "H2_main_all16", "Y_E0", "Ycf_E0", "E0_minus_script_Y", "E0_minus_random_Y",
               "W8_E0_strict64_fold_sel", "W8_E0_strict64_fold_eval")
    rep["two_column"] = {k: LD.two_column({"lo": boot[k]["lo90"], "hi": boot[k]["hi90"]}, boot[k], DELTA_D)
                         for k in tc_keys if k in boot}
    # 02 L124: a W that is 0 because no E_0 candidate passed selection is not equivalence. Per reading, by the rules
    # it involves (impl-00 round 1, agy MAJOR-2: the strict64 test alone wiped orig16 / H2 readings that were not 0)
    rep["degenerate_intervals"] = {}
    for k in tc_keys:
        if k not in rep["two_column"]:
            continue
        rules, folds = TC_RULES.get(k, ((), ()))
        none_pass = bool(rules) and not any(pf[(r, b)] for r in rules for b in folds)
        flat = boot[k]["lo"] == 0.0 and boot[k]["hi"] == 0.0
        if none_pass:
            why = (f"no E_0 candidate passed selection under {'/'.join(rules)} (selecting block "
                   f"{'/'.join(folds)}) in the point estimate: the reading is 0 there by construction")
        elif flat and k.startswith("H2_"):
            why = ("[0, 0] interval with passers present: both rules picked the same winners in every replicate, so "
                   "the difference is 0 by construction")
        elif flat:
            why = "[0, 0] interval with passers present in the point estimate: every replicate read 0"
        else:
            continue
        rep["degenerate_intervals"][k] = why
        rep["two_column"][k] = why + "; not read as equivalence (see usability over_selection_ub95)"
    rep["zero_like_diagnostic"] = pool.zero_check()
    rep["three_arm_family"] = PL.three_arm_family(boot, calib=cal)
    rep["per_group"] = pool.per_group()
    rep["W8_upper_bounds"] = PL.conservative_upper(boot["W8_E0_strict64"],
                                                   [r["W8_strict64"] for r in rep["per_group"]], n_boot)
    rep["usability"] = pool.usability()
    rep["false_promotion"] = {a: pool.false_promotion(a) for a in PL.ARMS}
    rep["reliability"] = pool.reliability()
    rep["length_evidence"] = pool.length_evidence()
    rep["q3_feasibility"] = pool.q3_feasibility(DELTA_D)
    # sensitivities (02 E2 预定的灵敏度分析)
    sens = {"W8_strict64_5fold": five_fold_W8(pool)}
    first4 = {(g, a): (pool.idx(g, a)[:4] if a == "E0" else pool.idx(g, a)) for g in pool.groups for a in PL.ARMS}
    sens["W4_E0_strict64_first4_threads"] = pool.stats(means, first4)["W4_E0_strict64"]
    loo = []
    for g in pool.groups:
        for k in pool.idx(g, "E0"):
            mm = {(gg, a): [x for x in pool.idx(gg, a) if x != k] for gg in pool.groups for a in PL.ARMS}
            loo.append(pool.stats(means, mm)["Y_E0"])
    sens["Y_E0_leave_one_out_range"] = [min(loo), max(loo)] if loo else None
    pg = np.array([r["W8_strict64"] for r in rep["per_group"]])
    rng = np.random.default_rng(11)
    gb = np.array([pg[rng.integers(0, len(pg), len(pg))].mean() for _ in range(n_boot)]) if len(pg) else np.array([])
    sens["W8_strict64_resample_groups_ci95"] = [float(np.quantile(gb, .025)), float(np.quantile(gb, .975))] \
        if gb.size else None
    rep["sensitivity"] = sens
    # E3(a) on E2: candidates with a positive 16k strict gain on P_sel, decomposed on P_eval
    dec = []
    for k, c in enumerate(pool.cands):
        if c["usable"] and c["arm"] == "E0" and means[("strict16", "sel")][k] > 0:
            pr = LD.Pair(cand=c["items"], parent=pool.parent, ids=pool.eval_ids, tight=K16, H=K64)
            dec.append({"cid": c["cid"], "delta16_sel": float(means[("strict16", "sel")][k]),
                        "delta16_eval": float(pr.d(K16).mean() * 100), "delta64_eval": float(pr.d(K64).mean() * 100),
                        "L_parent_minus_L_cand": float((pr.recovery("parent") - pr.recovery("cand")).mean() * 100),
                        "cells": pr.cells()})
    rep["E3a_decomposition"] = dec
    # the parent's 16 samples per item come from 4 seed blocks: none may share its first 512 tokens with another
    # (claude r2 #1, real-data check of the block seeds; reported)
    tp = load_tokens(score / "gen" / "parent", DUP_PREFIX)
    rep["parent_seed_independence"] = shared_prefixes(tp, None, DUP_PREFIX) if tp else {"note": "no token files"}
    # the confirmation list is frozen by the first complete analysis; later analyses reuse it (impl-00 round 1)
    fz = score / "confirm_list.json"
    dig = pool_digest(pool)
    if fz.exists():
        frozen = json.loads(fz.read_text())
        if frozen.get("pool_digest") != dig:     # the list belongs to the data it was frozen on (codex MAJOR-6)
            raise SystemExit(f"{fz}: frozen on a different candidate pool (digest {frozen.get('pool_digest')} vs "
                             f"{dig}); the scores changed after freezing. Investigate; never re-freeze silently")
        # the readings that decide are frozen with the list (audit-01 #30): same rule version and n_boot
        if frozen.get("rule_version") != PL.RULE_VERSION or int(frozen.get("n_boot", -1)) != int(n_boot):
            raise SystemExit(f"{fz}: frozen with rule {frozen.get('rule_version')!r}, n_boot {frozen.get('n_boot')}; "
                             f"this analysis uses {PL.RULE_VERSION!r}, n_boot {n_boot}. Rerun with the frozen settings")
    else:
        frozen = {"confirm_list": pool.confirm_list(3), "frozen_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
                  "n_boot": n_boot, "pool_digest": dig, "rule_version": PL.RULE_VERSION,
                  "rule": "E_0, Δ_eval strict-64k 95% lower bound > 0, at most 3, by lower bound"}
        fz.write_text(json.dumps(frozen, indent=1, default=_np))
    rep["confirm_list"] = frozen["confirm_list"]
    rep["confirm_list_frozen_at"] = frozen.get("frozen_at")
    conf = confirm_results(score, n_boot, [c["cid"] for c in frozen["confirm_list"]])
    rep["confirmations"] = conf or []
    # pending until EVERY frozen candidate is scored: a partly scored list can still turn Z into R' (codex MAJOR-3,
    # agy R2-m4); the Holm family stays the frozen list with p = 1 for the unscored ones
    left = [c["cid"] for c in rep["confirm_list"]] if conf is None else [r["cid"] for r in conf if not r.get("scored")]
    pending = bool(rep["confirm_list"]) and bool(left)
    d = PL.decide_branch(boot["W8_E0_strict64"], DELTA_D, boot["W8_E0_strict64_bf"]["lo1"], conf or [],
                         upper=rep["W8_upper_bounds"], calib=cal, any_pass=any_pass,
                         over_selection_ub=(rep["usability"].get("E0") or {}).get("over_selection_ub95"))
    rep["branch_conditions"] = PL.branch_conditions(boot["W8_E0_strict64"], DELTA_D, boot["W8_E0_strict64_bf"]["lo1"],
                                                    conf or [], rep["W8_upper_bounds"], cal)
    if pending and d["branch"] != "R":
        # R' vs Z vs U is not decided before the frozen list is re-scored (impl-00 round 1, agy MAJOR-2; rule v2:
        # R' needs only a confirmed candidate, so any non-R branch can still become R')
        d = dict(d, branch="PENDING_CONFIRM", provisional_without_confirmation=d["branch"],
                 pending_confirmation=left,
                 why="the frozen confirm_list is not fully re-scored: run scripts/fw01/e2_confirm.sh and analyze "
                     "again (R' depends on it)")
    elif pending:
        d = dict(d, pending_confirmation=left,
                 note="branch R does not depend on the confirmation; the re-scoring is still reported")
    rep["branch"] = d
    write(out, "e2.json", rep)
    print(json.dumps({"W8_E0_strict64": {k: boot["W8_E0_strict64"][k] for k in ("est", "lo1", "hi1")},
                      "branch": d, "confirm_list": rep["confirm_list"],
                      "W8_upper_bounds": rep["W8_upper_bounds"], "calibration_used": cal is not None,
                      "three_arm": {k: v["status"] for k, v in rep["three_arm_family"]["family"].items()}},
                     indent=1, default=_np))
    return rep


# ---------------------------------------------------------------- E3(c) editor-swap smoke (records only)
def _thread(row: dict) -> int:
    return int(row["order"]) // 100


def e3c_pick(score: Path) -> str:
    """The first USABLE candidate (built and passed the degeneracy guard; run `fw01/score.py run --guard-only` first)
    of the M_end editor (even threads) and of the zero-adapter E_0 (odd threads)."""
    return ",".join(x for x in _e3c_picks(score) if x)


def _e3c_picks(score: Path) -> list:
    cj = json.loads((score / "candidates.json").read_text())
    rows = sorted((r for r in cj["candidates"] if r["arm"] == "E0" and r["buildable"]), key=lambda r: r["order"])
    if any(r.get("usable") is None for r in rows):
        raise SystemExit("E3(c): run `fw01/score.py run --guard-only` on all candidates before picking")
    return [next((r["name"] for r in rows if _thread(r) % 2 == par and r.get("usable")), None) for par in (0, 1)]


def e3c(run: Path, score: Path, out: Path) -> dict:
    """Flow, timing, session effort B (completion tokens) and usability V per editor; no inference (02 E3(c)).
    V = built and passed the degeneracy guard, over sessions (impl-00 round 1, codex #15)."""
    cj = json.loads((score / "candidates.json").read_text())
    by = {"m_end": [], "zero_like_E0": []}
    for r in cj["candidates"]:
        if r["arm"] == "E0":
            by["m_end" if _thread(r) % 2 == 0 else "zero_like_E0"].append(r)
    rep = {"run": str(run), "editors": {}}
    for ed, rows in by.items():
        cost = [r.get("cost") or {} for r in rows]
        tok = [c.get("editor_completion_tokens") for c in cost if c.get("editor_completion_tokens") is not None]
        n_use = sum(int(bool(r.get("usable"))) for r in rows)
        rep["editors"][ed] = {"sessions": len(rows), "built": sum(int(r["buildable"]) for r in rows),
                              "usable": n_use, "guarded": all(r.get("usable") is not None for r in rows
                                                              if r["buildable"]),
                              "usable_names": [r["name"] for r in rows if r.get("usable")],
                              "V_built_rate": (sum(int(r["buildable"]) for r in rows) / len(rows)) if rows else None,
                              "V_usable_rate": (n_use / len(rows)) if rows else None,
                              "diagnosis_failures": sum(int(bool((c.get("editor_diagnosis") or {}).get("error")))
                                                        for c in cost),
                              **{f"diagnosis_{k}": sum(int(bool((c.get("editor_diagnosis") or {}).get(k)))
                                                       for c in cost) for k in ("empty", "length", "tool_call_text")},
                              "diagnosis_missing": sum(int(not c.get("editor_diagnosis")) for c in cost),
                              "B_completion_tokens_mean": float(np.mean(tok)) if tok else None,
                              "B_completion_tokens": tok, "build_s": [c.get("build_s") for c in cost]}
    ids = S.role("P_sel") + S.role("P_eval")
    # one pick per editor (None = that editor has no usable candidate, a result, not a gap); every pick must be
    # scored completely (impl-00 round 2: both editors checked, not only the ones that were found)
    picks = dict(zip(("m_end", "zero_like_E0"), _e3c_picks(score)))
    rep["picks"] = picks
    rep["scored"] = {}
    for ed, name in picks.items():
        if name:
            R = load(score / "gen" / name)
            rep["scored"][name] = {"editor": ed, "items": len(R),
                                   "complete": bool(R) and all(i in R and sorted(int(s["j"]) for s in R[i])
                                                               == [0, 1, 2, 3] for i in ids)}
    rep["no_usable_candidate"] = [ed for ed, n in picks.items() if not n]
    rep["complete"] = bool(rep["scored"]) and all(v["complete"] for v in rep["scored"].values())
    write(out, "e3c.json", rep)
    print(json.dumps(rep, indent=1, default=_np))
    return rep


# ---------------------------------------------------------------- A-1/A-2/A-3 table (generated, never hand-written)
def table(out: Path) -> Path:
    def rd(name):
        p = out / name
        return json.loads(p.read_text()) if p.exists() else None
    e1r, e2r = rd("e1.json"), rd("e2.json")
    lines = ["# FW-01 iter-00 结果（由 fw01/analyze.py table 生成；数字均为准确率点数）", ""]
    if e1r:
        lines += ["## E1", "", "| 模型 | 题数 | 16k strict | 32k strict | 64k strict | B_max strict | 16k 截断 | 64k 截断 | "
                               "BF-64k | 来源 |", "|---|---|---|---|---|---|---|---|---|---|"]
        b = str(e1r["bmax"])
        for k, s in e1r["summary"].items():
            c = s["caps"]
            lines.append(f"| {k} | {s['n_items']} | {c['16384']['strict']:.2f} | {c['32768']['strict']:.2f} | "
                         f"{c['65536']['strict']:.2f} | {c[b]['strict']:.2f} | {c['16384']['trunc']:.2f} | "
                         f"{c['65536']['trunc']:.2f} | {s['bf64'] if s['bf64'] is None else round(s['bf64'], 2)} | "
                         f"results/e1.json summary.{k} |")
        lines += ["", "| 配对 | Δ16k strict（95%） | Δ_H strict（95%） | 两栏判读（δ_C） | 改进判据 | 来源 |",
                  "|---|---|---|---|---|---|"]
        for k, r in e1r["pairs"].items():
            a, h = r["delta"]["16384"]["strict"], r["delta"][b]["strict"]
            lines.append(f"| {k} | {a['mean']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}] | {h['mean']:+.2f} "
                         f"[{h['lo']:+.2f}, {h['hi']:+.2f}] | {r.get('two_column_H')} | {r['verdict']['note']} | "
                         f"results/e1.json pairs.{k} |")
        lines += ["", f"- A-3 跨种子已知答案测试：{(e1r.get('A3_cross_seed') or {}).get('passed')}（results/e1.json A3_cross_seed）",
                  f"- M_0 16k test 复现：{(e1r.get('reproduction') or {}).get('passed')}（results/e1.json reproduction）", ""]
    if e2r:
        bt = e2r["bootstrap"]
        lines += ["## E2", "", "| 读数 | 点估计 | 95% 区间 | 单侧 95% 界 [下, 上] | 两栏判读（δ_D） | 来源 |",
                  "|---|---|---|---|---|---|"]
        # the same-view decomposition sits next to the main (mixed-view) one (impl-00 round 2, codex #7); the
        # small-sample rows are a sensitivity of the two three-arm differences, not in the Holm family
        for k in ("W8_E0_strict64", "W8_E0_strict64_bf", "W8_E0_strict16", "W8_E0_orig16",
                  "H2_main", "H2_main_aligned", "H2_main_all16", "H2_scoring", "H2_scoring_aligned", "H2_scoring_all16",
                  "H2_cap", "H2_cap_aligned", "W4_E0_strict64", "W4_script_strict64", "W4_random_strict64",
                  "E0_minus_script_W4", "E0_minus_script_W4_small_sample", "E0_minus_random_W4",
                  "E0_minus_random_W4_small_sample", "Y_E0", "Y_script", "Y_random"):
            if k in bt:
                v = bt[k]
                lo1, hi1 = v.get("lo1", v.get("lo90")), v.get("hi1", v.get("hi90"))
                lines.append(f"| {k} | {v['est']:+.3f} | [{v['lo']:+.3f}, {v['hi']:+.3f}] | [{lo1:+.3f}, "
                             f"{hi1:+.3f}] | {e2r['two_column'].get(k, '')} | results/e2.json bootstrap.{k} |")
        u = e2r["usability"]
        lines += ["", "| 臂 | 候选数 | 可用 | V | 过选率 | 过选率上界 | 来源 |", "|---|---|---|---|---|---|---|"]
        for a, x in u.items():
            lines.append(f"| {a} | {x['n']} | {x['usable']} | {x['V']:.2f} | {x['over_selection']} | "
                         f"{x['over_selection_ub95']} | results/e2.json usability.{a} |")
        lines += ["", f"- 分支：**{e2r['branch']['branch']}**（{e2r['branch']['why']}；results/e2.json branch）",
                  f"- 三臂 Holm（status：confirmed / not rejected / exploratory）："
                  f"{json.dumps({k: v.get('status', v['reject']) for k, v in e2r['three_arm_family']['family'].items()})}",
                  f"- W8^64 三个上界与最大值：{json.dumps(e2r.get('W8_upper_bounds'), default=_np)}；"
                  f"校准：{json.dumps(e2r.get('calibration'), ensure_ascii=False, default=_np)[:400]}",
                  f"- 待确认：{e2r['branch'].get('pending_confirmation')}", ""]
    p = out / "results_iter00.md"
    p.write_text("\n".join(lines) + "\n")
    print(f"wrote {p}")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--dir", required=True)
    s.add_argument("--cost-run", help="the E0 cost run directory (script point P1 and its rebuild check)")
    s = sub.add_parser("e1")
    s.add_argument("--dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--recorded-test-orig", type=float, help="the server-recorded M_0 16k test score (points)")
    s.add_argument("--n-boot", type=int, default=10000)
    s = sub.add_parser("e2")
    s.add_argument("--score", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--calibration", help="fw01/calibrate.py output (default OUT/calibration.json)")
    s = sub.add_parser("table")
    s.add_argument("--out", required=True)
    s = sub.add_parser("e3c-pick")
    s.add_argument("--score", required=True)
    s = sub.add_parser("e3c")
    s.add_argument("--run", required=True)
    s.add_argument("--score", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "e3c-pick":
        print(e3c_pick(Path(a.score)))
        return 0
    if a.cmd == "e3c":
        e3c(Path(a.run), Path(a.score), Path(a.out))
        return 0
    if a.cmd == "smoke":
        r = smoke(Path(a.dir), Path(a.cost_run) if a.cost_run else None)
        return 0 if r.get("A1_smoke_part") else 1
    elif a.cmd == "e1":
        r = e1(Path(a.dir), Path(a.out), a.recorded_test_orig, a.n_boot)
        if (r.get("reproduction") or {}).get("blocking"):
            print("[fw01.analyze] E1: the M_0 16k test reading does not reproduce the server record "
                  "(results/e1.json reproduction); stop and check before E2", file=sys.stderr)
            return 4
    elif a.cmd == "e2":
        e2(Path(a.score), Path(a.out), a.n_boot, Path(a.calibration) if a.calibration else None)
    else:
        table(Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
