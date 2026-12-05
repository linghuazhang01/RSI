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
from fw01.profile import BMAX, K16, K32, K64  # noqa: E402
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


SPLIT_STATES = ("stop", "cut_thinking", "cut_answer")


def _split_text(R: dict, ids: list, n: int) -> dict:
    """audit-02 #17 (Codex M18): on the SAME native completion, the answer region fw01.gen decoded from the token
    ids vs the server's own reasoning / content split (normalised text, fw01.gen split_check), per stop state. Also
    the complete sample index set: every expected item with exactly j 0..n-1."""
    miss = [i for i in ids if i not in R or sorted(int(s["j"]) for s in R[i]) != list(range(n))]
    by = {st: {"checked": 0, "mismatch": 0} for st in SPLIT_STATES}
    unchecked, ex, mock = 0, [], False
    for i in ids:
        for s in R.get(i, []):
            sc = s.get("split_check")
            if not sc:
                unchecked += 1
                continue
            mock = mock or bool(sc.get("mock"))
            st = sc.get("state") if sc.get("state") in by else "stop"
            by[st]["checked"] += 1
            if not sc.get("match"):
                by[st]["mismatch"] += 1
                ex.append([i, s["j"], st])
    return {"expected_items": len(ids), "samples_per_item": n, "items_incomplete": len(miss),
            "incomplete_examples": miss[:5], "unchecked_samples": unchecked, "by_state": by,
            "mismatch": sum(v["mismatch"] for v in by.values()), "examples": ex[:10], "mock": mock}


def smoke(d: Path, cost_run: Path | None = None) -> dict:
    """E0 smoke verdicts. Every hard check must have run on the expected data: the mode comes from the job locks, the
    determinism check needs its 64 pairs, the dup check its 896 pairs, the thinking-off run must exist and stop at
    least once, and the cost run's script point must rebuild bit-identically (impl-00 round 2: codex MAJOR-8, claude
    N5/N6, agy R2-m5). audit-02 #17: the answer TEXT of every native completion of every calibration run equals the
    server's split (all three stop states covered on real runs, complete j sets), thinking off opens no thinking block
    and its 32 × 4 set is complete; the script point is built by the current implementation (grid hash); real runs
    also need the sandbox self-check and the adapter load probe (smoke.py sandbox / adapters) to pass."""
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
            # audit-02 #17: normalised answer TEXT on the same native completion, every sample of every run, all
            # three stop states covered across the runs (the 4k dup run supplies the cuts), complete j sets
            smoke_ids = sorted(S.role("smoke"))
            stext = {"n16_c32": _split_text(A, smoke_ids, 4), "n16_c8": _split_text(B, smoke_ids, 4),
                     "bmax": _split_text(C, smoke_ids, 4), "dup": _split_text(Dr, smoke_ids[:32], 8)}
            cover = {st: sum(v["by_state"][st]["checked"] for v in stext.values()) for st in SPLIT_STATES}
            res["split_text"] = {"runs": stext, "states_covered": cover}
            hard = {"complete_800_per_run": res["complete"],
                    "native_length_at_cap": all((s["finish"] != "length") or s["n_tok"] == K16
                                                for R in (A, B) for i in ids for s in R[i]),
                    "native_stop_within_cap": all((s["finish"] != "stop") or s["n_tok"] <= K16
                                                  for R in (A, B) for i in ids for s in R[i]),
                    "bmax_length_at_cap": all((s["finish"] != "length") or s["n_tok"] == BMAX for i in ids for s in C[i]),
                    # the 0/1 grades agree (no longer the acceptance on its own: no coverage condition here)
                    "answer_region_grades_match_server_split": all(v["mismatch"] == 0 for v in split.values()),
                    "answer_text_matches_server_split": (
                        all(v["mismatch"] == 0 and v["items_incomplete"] == 0 and v["unchecked_samples"] == 0
                            for v in stext.values())
                        and (cmode is True or all(cover[st] >= 1 for st in SPLIT_STATES)))}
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
                opens = sum(bool(s.get("think_open_tag")) for v in off.values() for s in v)
                ot = _split_text(off, smoke_ids[:32], 4)
                res["think_off"].update(emitted_think_open=opens, split_text=ot)
                hard["think_off_no_think_close"] = tags == 0 and n_off > 0
                # audit-02 #17: no thinking block opened either, the complete 32 × 4 index set, and the graded text
                # equals the decoded completion on every sample (not one natural stop somewhere)
                hard["think_off_no_think_open"] = opens == 0 and n_off > 0
                hard["think_off_complete_32x4"] = ot["items_incomplete"] == 0
                hard["think_off_text_matches_ids"] = ot["mismatch"] == 0 and ot["unchecked_samples"] == 0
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
            ratio = sum(ntok) / max(sum(min(x, K64) for x in ntok), 1)
            res["price_ratio_bmax_vs_64k"] = {"tokens": ratio, "rule_fires": bool(ratio > 1.3),
                                              "advice": "E1_BMAX_SUBSET=1000" if ratio > 1.3 else "full B_max"}
            res["passed"] = bool(res["tost_acc"] and res["tost_trunc"] and all(hard.values()))
        res["mock"] = cmode
        rep["calibrate"] = res
    rep["script_point"] = _script_point(cost_run)
    real = (rep.get("calibrate") or {}).get("mock") is False or (rep.get("determinism") or {}).get("mock") is False
    rep["sandbox"] = _smoke_file(d / "sandbox" / "self_check.json", real, "sandbox self-check (audit-02 #11/#12)")
    rep["adapter_load"] = _smoke_file(d / "adapters" / "adapter_probe.json", real,
                                      "LoRA module combinations load and generate (audit-02 #21)")
    rep["A1_smoke_part"] = bool((rep.get("determinism") or {}).get("passed")) and \
        bool((rep.get("calibrate") or {}).get("passed")) and bool(rep["script_point"].get("passed")) and \
        bool(rep["sandbox"]["ok"]) and bool(rep["adapter_load"]["ok"])
    write(d, "smoke_report.json", rep)
    print(json.dumps({"determinism": (rep.get("determinism") or {}).get("passed"),
                      "calibrate": (rep.get("calibrate") or {}).get("passed"),
                      "price_ratio": ((rep.get("calibrate") or {}).get("price_ratio_bmax_vs_64k") or {}).get("advice")},
                     indent=1))
    return rep


def _smoke_file(p: Path, real: bool, what: str) -> dict:
    """A smoke sub-check written by fw01/smoke.py (sandbox, adapters): on real runs it must exist and pass; on a mock
    chain it is recorded only (the mock has no vLLM / no Linux sandbox)."""
    if not p.exists():
        return {"ok": not real, "present": False, "note": f"{what}: not run" + ("" if real else " (mock: recorded only)")}
    r = json.loads(p.read_text())
    passed = r.get("passed")
    return {"ok": bool(passed) if real else True, "present": True, "passed": passed,
            "mock": r.get("mock"), "failures": r.get("failures") or r.get("failed"), "file": str(p)}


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
    # the script arm's implementation identity (audit-01 #29: acts masks padding, fw01.arms IMPL_VERSION): a point
    # built by the old implementation does not count
    from fw01 import arms as AR
    cur = AR.grid_hash()
    out["grid_hash_current"] = cur
    out["grid_hash_ok"] = bool(script) and all(r.get("grid_hash") == cur for r in script)
    out.update(built=built, rebuild_bit_identical=same, passed=built and same and out["grid_hash_ok"])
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


def merge_reference(m42: dict, m542: dict) -> dict:
    """M_0's two E1 seeds as one reference: per item seed 42's samples (j 0..3) and seed 542's renumbered j + 4
    (audit-01 #4). Items missing from either seed are left out (the pairing then drops them)."""
    out = {}
    for i in set(m42) & set(m542):
        a, b = m42[i], m542[i]
        if sorted(int(s["j"]) for s in a) != [0, 1, 2, 3] or sorted(int(s["j"]) for s in b) != [0, 1, 2, 3]:
            continue
        out[i] = [dict(s) for s in a] + [dict(s, j=int(s["j"]) + 4) for s in b]
    return out


def _e1_pair(R: dict, ref: dict, ids: list, ids_hi: list, bmax: int, n_boot: int, pdev: list, test: list) -> dict:
    """One E1 pair reading (candidate R vs reference ref): the B_max report on the B_max ids, the 64k companion on
    the whole panel when B_max covers a subset only, and Δ16k strict per panel part."""
    pr = LD.Pair(cand=R, parent=ref, ids=ids_hi, tight=K16, H=bmax, bf_cap=K64)
    r = pr.report(caps=(K16, K32, K64, bmax), n_boot=n_boot)
    c90 = LD.ci(pr.d(bmax), 0.90, n_boot)
    r["two_column_H"] = LD.two_column(pts(c90), pts(r["delta"][str(bmax)]["strict"]), DELTA_C)   # points
    r["delta90_H"] = pts(c90)
    r["n_items_H"] = len(ids_hi)
    out = _pair_points(r)
    if len(ids) > len(ids_hi):        # B_max subset: the 64k ladder on the whole panel as a companion reading
        p64 = LD.Pair(cand=R, parent=ref, ids=ids, tight=K16, H=K64, bf_cap=K64)
        r64 = p64.report(caps=(K16, K32, K64), n_boot=n_boot)
        r64["two_column_H"] = LD.two_column(pts(LD.ci(p64.d(K64), 0.90, n_boot)),
                                            pts(r64["delta"][str(K64)]["strict"]), DELTA_C)
        out["panel_H64"] = _pair_points(r64)
    for part, pids in (("pdev", pdev), ("test", test)):
        sub = [i for i in ids if i in set(pids)]
        if sub:
            out[f"delta_16k_strict_{part}"] = pts(LD.ci(LD.Pair(cand=R, parent=ref, ids=sub).d(K16), 0.95, n_boot))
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
    # pairs vs M_0: H = B_max on the B_max ids (main), BF-64k; 16k / 32k / 64k also on the whole panel.
    # audit-01 #4 (02 E1 L78 "两种子合并作参照"): the MAIN column of M_end / M_1 is candidate − mean(M_0 seed 42,
    # M_0 seed 542): the merged reference holds both seeds' samples, 542's renumbered j + 4, so each item's reference
    # is the mean of the two 4-sample means and sample-level pairing (cells) stays aligned with seed 42's j 0..3; the
    # single-seed (42) reading is the companion column `single_seed_42`. The A/A pair, A-3 and the A-1 reproduction
    # keep their single-seed definitions (the merged reference contains the A/A seed itself).
    merged_ref = merge_reference(m0, m0b) if present.get(f"m0_s{AA_SEED}") else None
    rep["pairs"] = {}
    rep["parent_reference"] = ("mean of M_0 seed 42 and seed 542 (j + 4)" if merged_ref is not None else
                               "M_0 seed 42 only: the A/A seed's panel is missing, merged reference unavailable")
    for name, (R, hi) in (("m_end_vs_m0", (mend, hie)), ("m1_vs_m0", (m1, hi1)),
                          (f"aa_m0s{AA_SEED}_vs_m0s42", (m0b, hi0b))):
        aa = name.startswith("aa_")
        cols = [("main", merged_ref if (merged_ref is not None and not aa) else m0)]
        if merged_ref is not None and not aa:
            cols.append(("single_seed_42", m0))
        out_pair = None
        for col, ref in cols:
            nref = 8 if ref is merged_ref else 4
            ids = [i for i in complete(R, allids, 4) if i in ref and len(ref[i]) >= nref]
            ids_hi = [i for i in ids if i in hi and i in hi0]
            if not ids_hi:
                continue
            r = _e1_pair(R, ref, ids, ids_hi, bmax, n_boot, pdev, test)
            r["parent_reference"] = ("m0_s42+m0_s542 (mean)" if ref is merged_ref else "m0_s42")
            if col == "main":
                out_pair = r
            elif out_pair is not None:
                out_pair["single_seed_42"] = r
        if out_pair is not None:
            rep["pairs"][name] = out_pair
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


def check_confirm_locks(score: Path, frozen: list[str], identities: dict | None = None) -> dict:
    """audit-01 #6 / audit-02 R2-4: the confirmation records must be what the frozen list names, made the way the
    E2 pool was made. Every job lock under confirm/ (parent and each scored frozen candidate) must show: cap = B_max;
    the E2 pool's mock flag and grader identity (from gen/parent's lock); the parent's weights identity = the E2
    parent's; a candidate's identity = its adapter digest in candidates.json = the identity of its E2 scoring lock
    (= the digest frozen with the list, when recorded); the same items hash, seed, seed stride and decoding as the
    confirmation parent; model = the candidate's own name. Any mismatch raises (R' would rest on other data)."""
    cdir = score / "confirm"
    main = _lock(score / "gen" / "parent")
    rows = {r["name"]: r for r in json.loads((score / "candidates.json").read_text())["candidates"]}
    par = _lock(cdir / "parent")
    bad = []

    def same(lk: dict, who: str, ref: dict, keys) -> None:
        for k in keys:
            if lk.get(k) != ref.get(k):
                bad.append(f"{who}: {k} {lk.get(k)!r} != {ref.get(k)!r}")
    if int(par.get("cap", -1)) != BMAX:
        bad.append(f"parent: cap {par.get('cap')} != {BMAX}")
    same(par, "parent", main, ("mock", "grader", "identity", "seed", "seed_stride", "decoding"))
    checked = {}
    for name in frozen:
        if not (cdir / name / "records.jsonl").exists():
            continue
        lk = _lock(cdir / name)
        if int(lk.get("cap", -1)) != BMAX:
            bad.append(f"{name}: cap {lk.get('cap')} != {BMAX}")
        same(lk, name, par, ("mock", "grader", "items", "seed", "seed_stride", "decoding", "orig_caps", "dataset"))
        row = rows.get(name)
        e2lock = _lock(score / "gen" / name) if (score / "gen" / name / "job_lock.json").exists() else {}
        want = {"candidates.json digest": (row or {}).get("digest"), "E2 scoring lock": e2lock.get("identity")}
        if identities and name in identities:
            want["frozen with the list"] = identities[name]
        if row is None:
            bad.append(f"{name}: not in candidates.json")
        for src, v in want.items():
            if not v or lk.get("identity") != v:
                bad.append(f"{name}: identity {lk.get('identity')!r} != {src} {v!r}")
        if lk.get("model") != name:
            bad.append(f"{name}: model {lk.get('model')!r} != {name!r}")
        checked[name] = lk.get("identity")
    if bad:
        raise SystemExit("confirmation records do not match the frozen list / the E2 pool (job locks): "
                         + "; ".join(bad[:8]))
    return {"parent_identity": par.get("identity"), "cap": BMAX, "mock": par.get("mock"), "grader": par.get("grader"),
            "candidates": checked}


def confirm_results(score: Path, n_boot: int, frozen: list[str], identities: dict | None = None,
                    lock_report: dict | None = None) -> list[dict] | None:
    """B_max × 4 re-scoring on the P_dev subset: per candidate the strict-B_max and BF-64k paired gains; the
    intersection-union p (max of the two one-sided bootstrap p-values, (k + 1) / (n + 1) floor) goes into a Holm
    step-down over the FROZEN confirmation list (its size is the family size, whatever was scored) at one-sided
    α = 0.025 (= the two-sided 95% lower bound > 0). None = not run yet. Incomplete records raise; so do job locks that
    do not match the frozen list and the E2 pool (check_confirm_locks; lock_report receives its summary)."""
    cdir = score / "confirm"
    if not frozen or not cdir.exists():
        return None
    ids = json.loads((score / "confirm_ids.json").read_text())
    from fw01.score import pdev_subset
    if ids != pdev_subset() or len(set(ids)) != 500:      # the pre-drawn 500 unique P_dev ids (codex MAJOR-3)
        raise SystemExit(f"{score / 'confirm_ids.json'}: not the pre-drawn 500-item P_dev subset")
    locks = check_confirm_locks(score, frozen, identities)
    if lock_report is not None:
        lock_report.update(locks)
    par = load(cdir / "parent")

    def full(R: dict, who: str):
        miss = [i for i in ids if i not in R or sorted(int(s["j"]) for s in R[i]) != [0, 1, 2, 3]]
        nobf = [i for i in ids if i in R for s in R[i]
                if LD.bf_triggered(s, K64) and str(K64) not in (s.get("bf") or {})]
        if miss or nobf:
            raise SystemExit(f"confirmation incomplete for {who}: {len(miss)} items without samples j 0..3, "
                             f"{len(nobf)} triggered samples without BF-64k; rerun fw01/score.py confirm (resumes)")
    full(par, "parent")
    # the Holm thresholds go down to 0.025 / 3 ≈ 0.0083: at least 10,000 replicates (agy MINOR-1). The candidate's p
    # is the intersection-union test p = max(p_strict, p_BF) of the two columns' one-sided bootstrap p-values (both
    # bootstraps use the same item resampling seed); it is not a replicate-by-replicate intersection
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


def freeze_e2(score: Path, pool: PL.Pool, n_boot: int, mock: bool | None, cpath: Path, cal: dict | None,
              cal_why: str | None) -> tuple[dict, dict | None]:
    """The first complete E2 analysis freezes, in SCORE/confirm_list.json: the confirmation list (and its candidates'
    adapter digests), the pool digest, rule version, n_boot, the mock flag and the calibration state (audit-02 R2-2):
    "valid" with the calibration file's digest, or "absent_or_invalid" (digest of whatever file was there, or None).
    Later analyses must see the same pool, settings, mode and calibration file (same digest, same state), else they
    are refused. A frozen "absent_or_invalid" state is a frozen downgrade: Z that rests on the upper bound -> U (flag
    Z_not_calibrated), three-arm Holm -> exploratory; R, confirmation-backed R' and Z_bf_fail keep their meaning.
    Returns (frozen record, the calibration to use)."""
    import time as _t
    fz = score / "confirm_list.json"
    dig = pool_digest(pool)
    state = {"state": "valid" if cal is not None else "absent_or_invalid", "digest": CAL.file_digest(cpath),
             "path": str(cpath), "why_not": cal_why,
             **({k: cal.get(k) for k in ("Z_ok", "holm_ok", "Z_max_rate", "holm_max_fwer", "reps", "spec_digest")}
                if cal else {})}
    if fz.exists():
        frozen = json.loads(fz.read_text())
        if frozen.get("pool_digest") != dig:     # the list belongs to the data it was frozen on (codex MAJOR-6)
            raise SystemExit(f"{fz}: frozen on a different candidate pool (digest {frozen.get('pool_digest')} vs "
                             f"{dig}); the scores changed after freezing. Investigate; never re-freeze silently")
        # the readings that decide are frozen with the list (audit-01 #30): same rule version and n_boot
        if frozen.get("rule_version") != PL.RULE_VERSION or int(frozen.get("n_boot", -1)) != int(n_boot):
            raise SystemExit(f"{fz}: frozen with rule {frozen.get('rule_version')!r}, n_boot {frozen.get('n_boot')}; "
                             f"this analysis uses {PL.RULE_VERSION!r}, n_boot {n_boot}. Rerun with the frozen settings")
        fc = frozen.get("calibration")
        if not isinstance(fc, dict) or "state" not in fc:
            raise SystemExit(f"{fz}: frozen without a calibration state (older code); the first read cannot be "
                             "reconstructed. Investigate; never re-freeze silently")
        if frozen.get("mock") != mock:
            raise SystemExit(f"{fz}: frozen on a {'mock' if frozen.get('mock') else 'real'} pool, this pool is "
                             f"{'mock' if mock else 'real'}")
        if fc.get("digest") != state["digest"] or fc["state"] != state["state"]:
            raise SystemExit(f"{fz}: the first E2 analysis froze calibration state {fc['state']!r} (file digest "
                             f"{fc.get('digest')}); now {state['state']!r} (digest {state['digest']}; {cal_why or 'ok'}). "
                             "A calibration made or changed after the first read is refused (audit-02 R2-2)")
        if fc["state"] != "valid":
            cal = None
    else:
        lst = pool.confirm_list(3)
        rows = {c["cid"]: c.get("row") or {} for c in pool.cands}
        frozen = {"confirm_list": lst, "frozen_at": _t.strftime("%Y-%m-%dT%H:%M:%S"), "n_boot": n_boot,
                  "pool_digest": dig, "rule_version": PL.RULE_VERSION, "mock": mock, "calibration": state,
                  "identities": {c["cid"]: rows.get(c["cid"], {}).get("digest") for c in lst},
                  "rule": "E_0, Δ_eval strict-64k 95% lower bound > 0, at most 3, by lower bound"}
        fz.write_text(json.dumps(frozen, indent=1, default=_np))
    return frozen, cal


# readings a passing calibration covers (audit-02 R2-4): every other W_8 / W_4 / H2 row is never labelled
# "equivalent" / "practically small"
CAL_COVERS = {"W8_E0_strict64": "Z_ok", "E0_minus_script_W4": "holm_ok", "E0_minus_random_W4": "holm_ok"}


def gate_size_label(key: str, label, cal: dict | None, upper: dict | None = None):
    """Two-column label of an E2 reading with the size claim gated by the calibration: a W_8 / W_4 / H2 row says
    "practically small" / "equivalent" only if a passing calibration covers it (W8_E0_strict64: Z_ok and the widest
    upper bound < δ_D; the three-arm W_4 differences: holm_ok); otherwise the interval statement is kept and marked
    exploratory. Y rows are not W_8 / W_4 readings and keep their label."""
    if not isinstance(label, str) or not ("practically small" in label or label.startswith("equivalent")):
        return label
    if not (key.startswith(("W8_", "W4_", "H2_")) or key.endswith("_W4")):
        return label
    need = CAL_COVERS.get(key)
    ok = bool(need and cal and cal.get(need))
    if ok and key == "W8_E0_strict64":
        ok = bool(upper) and upper.get("max_hi1", float("inf")) < DELTA_D
    if ok:
        return label
    if label.startswith("equivalent"):
        return f"90% interval within ±{DELTA_D:.2g} (exploratory, not calibrated)"
    return label.replace("(practically small)", "(90% interval; exploratory, not calibrated)")


def reading_groups(pool: PL.Pool, key: str) -> list[int]:
    """The group ids a reading is computed over (audit-01 #13): three-arm differences over the common groups."""
    for arm in ("script", "random"):
        if key.startswith(f"E0_minus_{arm}"):
            return pool.common_groups(arm)
        if key.startswith((f"W4_{arm}", f"Y_{arm}", f"Ycf_{arm}")):
            return [g for g in pool.groups if pool.idx(g, arm)]
    return list(pool.groups)


def session_readouts(pool: PL.Pool) -> dict:
    """audit-01 #9 (02 L35, 03 §3.3): per E_0 session the spending (explore / build GPU seconds, budget_exhausted,
    when the session records carry them; otherwise reported missing), the effort B (completion tokens), diagnosis
    anomalies (empty, missing, error), a forced final turn, and the failure class (recorded, or derived from the
    error text when the records have none). Reported only."""
    fields = ("explore_gpu_s", "build_gpu_s", "budget_exhausted")

    def get(r: dict, k: str):
        cost = r.get("cost") or {}
        return r[k] if k in r else cost.get(k)

    def fclass(r: dict) -> tuple[str, str]:
        rec = get(r, "failure_class")
        if rec:
            return str(rec), "recorded"
        err = str(r.get("error") or "")
        if get(r, "budget_exhausted"):
            return "budget_exhausted", "derived"
        if r.get("buildable"):
            return ("usable" if r.get("usable") else "guard_rejected"), "derived"
        if err.startswith("no ```python block"):
            return "no_program", "derived"
        if err.startswith("editor failed"):
            return "editor_failure", "derived"
        if "build_fn raised" in err or err:
            return "build_or_program_error", "derived"
        return "empty_artifact", "derived"
    rows = []
    for c in pool.cands:
        if c["arm"] != "E0":
            continue
        r = c.get("row") or {}
        cost = r.get("cost") or {}
        d = cost.get("editor_diagnosis") or {}
        stop = cost.get("editor_stop")
        fc, src = fclass(dict(r, usable=c.get("usable")))
        rows.append({"name": c["cid"], "group": c["group"], "order": c.get("order"), "usable": bool(c.get("usable")),
                     **{k: get(r, k) for k in fields},
                     "completion_tokens": cost.get("editor_completion_tokens"), "rounds": cost.get("editor_rounds"),
                     "stop": stop, "forced_final": isinstance(stop, str) and stop.startswith("forced"),
                     "diagnosis_empty": bool(d.get("empty")), "diagnosis_missing": not d,
                     "diagnosis_error": bool(d.get("error")), "failure_class": fc, "failure_class_source": src})

    def tot(k):
        v = [x[k] for x in rows if isinstance(x[k], (int, float)) and not isinstance(x[k], bool)]
        return {"n": len(v), "sum": float(sum(v)) if v else None, "mean": float(np.mean(v)) if v else None}
    classes: dict = {}
    for x in rows:
        classes[x["failure_class"]] = classes.get(x["failure_class"], 0) + 1
    return {"sessions": rows, "n_sessions": len(rows),
            "missing_fields": {k: sum(1 for x in rows if x[k] is None) for k in fields},
            "explore_gpu_s": tot("explore_gpu_s"), "build_gpu_s": tot("build_gpu_s"),
            "budget_exhausted": sum(1 for x in rows if x["budget_exhausted"]),
            "B_completion_tokens": tot("completion_tokens"),
            "forced_final": sum(1 for x in rows if x["forced_final"]),
            "diagnosis_empty": sum(1 for x in rows if x["diagnosis_empty"]),
            "diagnosis_missing": sum(1 for x in rows if x["diagnosis_missing"]),
            "diagnosis_error": sum(1 for x in rows if x["diagnosis_error"]),
            "failure_classes": classes,
            "failure_class_source": sorted({x["failure_class_source"] for x in rows})}


def parent_finished_64k(pool: PL.Pool) -> dict:
    """03 L122 parent_finished_64k: the share of the parent's samples on P_sel ∪ P_eval that stop naturally within 64k,
    the share of items where all 16 do, and the W_8^64 point estimate with selection and readout restricted to those
    items (the gain where the parent itself finishes). Reported only."""
    ids = list(pool.sel_ids) + list(pool.eval_ids)
    fin = [LD.finished(s, K64) for i in ids for s in pool.parent.get(i, [])]
    done = {b: np.array([bool(pool.parent.get(i)) and all(LD.finished(s, K64) for s in pool.parent[i])
                         for i in pool.blocks[b]], dtype=bool) for b in ("sel", "eval")}
    out = {"share_samples": float(np.mean(fin)) if fin else None, "n_samples": len(fin),
           "share_items_all16": float(np.mean(np.concatenate(list(done.values())))) if ids else None,
           "items_all16": {b: int(v.sum()) for b, v in done.items()}}
    if all(v.any() for v in done.values()):
        with np.errstate(invalid="ignore"):
            means = {(k, b): pool.D[(k, b)][:, done[b]].mean(axis=1) for k in ("strict64", "readout")
                     for b in ("sel", "eval")}
        out["W8_E0_strict64_on_parent_finished_items"] = pool._stat_W8(means, "strict64", None)
    return out


def _sha16(p: Path) -> str | None:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] if Path(p).exists() else None


def _run_identity(score: Path) -> dict:
    """The identity of the scored group runs: model path and, per run dir, the digest of its locked run_config.yaml."""
    cj = json.loads((score / "candidates.json").read_text())
    return {"model_path": cj.get("model_path"),
            "runs": {str(r): _sha16(Path(r) / "run_config.yaml") for r in cj.get("runs") or []},
            "groups": sorted({int(r["group"]) for r in cj["candidates"]})}


def e2_cost_decision(score: Path, mock: bool) -> dict:
    """audit-01 #10: the cost decision after groups 1-2 (02 §8 stop rule), bound to the run identity: written next to
    fw01/score.py cost's cost_extrapolation.json (whose digest it carries) as SCORE/cost_decision.json. Groups 3-6
    start only against this file (e2_gate)."""
    ce = score / "cost_extrapolation.json"
    if not ce.exists():
        raise SystemExit(f"{ce} missing: run fw01/score.py cost first")
    rep = json.loads(ce.read_text())
    if rep.get("mode") != ("mock" if mock else "gpu"):
        raise SystemExit(f"{ce}: mode {rep.get('mode')!r} does not match this run ({'mock' if mock else 'gpu'})")
    ident = _run_identity(score)
    if ident["groups"] != [1, 2]:        # made once, on groups 1-2 exactly; never rewritten later
        msg = f"no cost decision written: it is made on groups 1-2 exactly (scored groups {ident['groups']})"
        print(f"[fw01.analyze] {msg}")
        return {"decision": None, "note": msg}
    over = list(rep.get("over_1p2x") or [])
    dec = {"decision": "stop_rule_fired" if over else "continue", "over_1p2x": over, "advice": rep.get("advice"),
           "mock": bool(mock), **ident, "cost_extrapolation_digest": _sha16(ce),
           "written": __import__("time").strftime("%Y-%m-%dT%H:%M:%S")}
    dec["digest"] = __import__("hashlib").sha256(json.dumps(dec, sort_keys=True).encode()).hexdigest()[:16]
    write(score, "cost_decision.json", dec)
    return dec


def e2_gate(score: Path, results: Path, groups: list[int], mock: bool, override: str | None = None) -> tuple[int, str]:
    """audit-01 #10 entry check of scripts/fw01/e2_sessions.sh: (exit code, message). Stops when E1's reproduction is
    blocking (results/e1.json reproduction.blocking). Groups 3-6 need SCORE/cost_decision.json, made after groups
    1-2 and still matching the run identity (same group run configs, model, mode, cost extrapolation file); a fired
    stop rule needs the author's explicit override = the decision's digest."""
    e1p = Path(results) / "e1.json"
    if e1p.exists() and ((json.loads(e1p.read_text()).get("reproduction") or {}).get("blocking")):
        return 4, (f"{e1p}: reproduction.blocking (the M_0 16k test reading does not reproduce the server record); "
                   "stop and check before E2")
    note = "" if e1p.exists() else f"note: {e1p} not found (E1 not analysed yet); "
    late = sorted(g for g in groups if int(g) >= 3)
    if not late:
        return 0, note + f"groups {groups}: no cost decision needed"
    dp = score / "cost_decision.json"
    if not dp.exists():
        return 5, (f"groups {late} need {dp}: run groups 1-2 (bash scripts/fw01/e2_sessions.sh 1; ... 2), then "
                   "bash scripts/fw01/e2_score.sh (writes the cost decision)")
    dec = json.loads(dp.read_text())
    body = {k: v for k, v in dec.items() if k != "digest"}
    bad = []
    if __import__("hashlib").sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16] != dec.get("digest"):
        bad.append("the decision file was edited after it was written")
    if bool(dec.get("mock")) != bool(mock):
        bad.append(f"made in {'mock' if dec.get('mock') else 'real'} mode")
    for rd, h in (dec.get("runs") or {}).items():
        if _sha16(Path(rd) / "run_config.yaml") != h:
            bad.append(f"{rd}: run_config.yaml changed since the decision")
    cj = score / "candidates.json"
    if cj.exists() and json.loads(cj.read_text()).get("model_path") != dec.get("model_path"):
        bad.append("model path changed since the decision")
    if _sha16(score / "cost_extrapolation.json") != dec.get("cost_extrapolation_digest"):
        bad.append("cost_extrapolation.json changed since the decision")
    if bad:
        return 5, f"{dp} does not match the current runs: " + "; ".join(bad)
    if dec.get("decision") != "continue" and override != dec.get("digest"):
        return 3, (f"{dp}: the stop rule fired ({dec.get('over_1p2x')}); {dec.get('advice')}. Groups {late} run only "
                   f"after the author decides: FW01_COST_OVERRIDE={dec.get('digest')}")
    return 0, note + f"groups {late}: cost decision {dec.get('decision')} ({dp}, digest {dec.get('digest')})"


def e2(score: Path, out: Path, n_boot: int, calibration: Path | None = None) -> dict:
    pool, cj = load_pool(score, n_boot)
    mock = _mode([score / "gen" / "parent"] + [score / "gen" / c["cid"] for c in pool.cands if c.get("usable")])
    # decision rule v2 (audit-01, user 2026-12-05) + audit-02 R2-2: the calibration (fw01/calibrate.py, 0 GPU, run
    # before the first analysis) must be bound to this pool, rule, scorer and mode; the first read freezes its state
    cpath = Path(calibration) if calibration else Path(out) / "calibration.json"
    cal, cal_why = CAL.check_calibration(json.loads(cpath.read_text()) if cpath.exists() else None,
                                         CAL.context(score, pool), n_boot)
    frozen, cal = freeze_e2(score, pool, n_boot, mock, cpath, cal, cal_why)
    means = pool._means()
    rep = {"score_dir": str(score), "n_candidates": len(pool.cands), "groups": pool.groups, "mock": mock,
           "deltas": {"C": DELTA_C, "B": DELTA_B, "D": DELTA_D, "V_tol": V_TOL}, "rule_version": PL.RULE_VERSION,
           "calibration": {"path": str(cpath), "used": cal is not None, "why_not": cal_why,
                           "frozen": frozen["calibration"],
                           **({k: cal.get(k) for k in ("Z_ok", "Z_max_rate", "holm_ok", "holm_max_fwer",
                                                        "boundary_max_rate", "reps", "theta", "spec_digest",
                                                        "limitations")} if cal else {})}}
    if frozen["calibration"]["state"] != "valid":
        rep["calibration"]["downgrade"] = ("frozen at the first read: Z resting on the upper bound -> U (flag "
                                           "Z_not_calibrated); three-arm Holm exploratory; R, confirmation-backed R' "
                                           "and Z_bf_fail keep their meaning")
    rep["common_groups"] = {"W8": list(pool.groups), "E0_minus_script": pool.common_groups("script"),
                            "E0_minus_random": pool.common_groups("random")}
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
    for k, v in rep["three_arm_family"]["family"].items():
        v["groups"] = reading_groups(pool, k)
    rep["per_group"] = pool.per_group()
    rep["W8_upper_bounds"] = PL.conservative_upper(boot["W8_E0_strict64"],
                                                   [r["W8_strict64"] for r in rep["per_group"]], n_boot)
    # audit-02 R2-4: the size claims of uncalibrated W_8 / W_4 rows are marked exploratory
    rep["two_column"] = {k: gate_size_label(k, v, cal, rep["W8_upper_bounds"]) for k, v in rep["two_column"].items()}
    rep["reading_groups"] = {k: reading_groups(pool, k) for k in boot}
    rep["usability"] = pool.usability()
    rep["sessions"] = session_readouts(pool)
    rep["parent_finished_64k"] = parent_finished_64k(pool)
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
    # the confirmation list was frozen by the first complete analysis (freeze_e2); later analyses reuse it
    rep["confirm_list"] = frozen["confirm_list"]
    rep["confirm_list_frozen_at"] = frozen.get("frozen_at")
    locks: dict = {}
    conf = confirm_results(score, n_boot, [c["cid"] for c in frozen["confirm_list"]], frozen.get("identities"), locks)
    rep["confirmations"] = conf or []
    rep["confirmation_locks"] = locks or None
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
                      "calibration_frozen": frozen["calibration"]["state"],
                      "three_arm": {k: {"status": v["status"], "raw_reject": v["raw_reject"], "groups": v["groups"]}
                                    for k, v in rep["three_arm_family"]["family"].items()}},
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
    # R2-6 (Codex): per editor, separately -- 4 sessions recorded, guard complete, a usable pick, that pick's scoring
    # path complete (exact j 0..3 on all 500 items, every triggered BF-64k graded, scored at 64k); "no usable
    # candidate" is its own state (a result, but the smoke did not exercise that arm's scoring path). Complete only
    # when BOTH editors are complete.
    exp_e0 = int((cj.get("expected") or {}).get("0", {}).get("E0") or 0) or \
        max([int(v.get("E0") or 0) for v in (cj.get("expected") or {}).values()] or [0])
    # even threads = m_end, odd = zero_like: ceil / floor of the thread count (8 -> 4 + 4; a 3-thread mock -> 2 + 1)
    exp_ed = ({"m_end": (exp_e0 + 1) // 2, "zero_like_E0": exp_e0 // 2} if exp_e0 else
              {"m_end": E3C_SESSIONS_PER_EDITOR, "zero_like_E0": E3C_SESSIONS_PER_EDITOR})
    rep["sessions_expected_per_editor"] = exp_ed
    guarded = {ed: all(r.get("usable") is not None for r in rows if r["buildable"]) for ed, rows in by.items()}
    picks = {}
    for k, ed in enumerate(("m_end", "zero_like_E0")):
        rows = sorted((r for r in by[ed] if r["buildable"]), key=lambda r: r["order"])
        picks[ed] = next((r["name"] for r in rows if r.get("usable")), None) if guarded[ed] else None
    rep["picks"] = picks
    rep["scored"], rep["arms"] = {}, {}
    for ed in ("m_end", "zero_like_E0"):
        e = rep["editors"][ed]
        st = {"sessions": e["sessions"], "sessions_ok": e["sessions"] == exp_ed[ed], "guard_complete": guarded[ed],
              "pick": picks[ed], "scoring_complete": False}
        if picks[ed]:
            name = picks[ed]
            gd = score / "gen" / name
            R = load(gd)
            miss, nobf = gaps(R, ids, 4, (K64,)) if R else (list(ids), 0)
            cap_ok = (gd / "job_lock.json").exists() and int(_lock(gd)["cap"]) == K64
            st["scoring_complete"] = bool(R) and not miss and not nobf and cap_ok
            rep["scored"][name] = {"editor": ed, "items": len(R), "items_incomplete": len(miss), "bf_missing": nobf,
                                   "cap_64k": cap_ok, "complete": st["scoring_complete"]}
        if not st["sessions_ok"]:
            st["state"] = "sessions_incomplete"
        elif not st["guard_complete"]:
            st["state"] = "guard_incomplete"
        elif not st["pick"]:
            st["state"] = "no_usable_candidate"
        elif not st["scoring_complete"]:
            st["state"] = "scoring_incomplete"
        else:
            st["state"] = "complete"
        rep["arms"][ed] = st
    rep["no_usable_candidate"] = [ed for ed, v in rep["arms"].items() if v["state"] == "no_usable_candidate"]
    rep["complete"] = all(v["state"] == "complete" for v in rep["arms"].values())
    rep["exit_code"] = 0 if rep["complete"] else (
        3 if all(v["state"] in ("complete", "no_usable_candidate") for v in rep["arms"].values()) else 1)
    write(out, "e3c.json", rep)
    print(json.dumps(rep, indent=1, default=_np))
    return rep


E3C_SESSIONS_PER_EDITOR = 4       # 02 E3(c): 4 + 4 sessions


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
            lines.append(f"| {k} | {s['n_items']} | {c[str(K16)]['strict']:.2f} | {c[str(K32)]['strict']:.2f} | "
                         f"{c[str(K64)]['strict']:.2f} | {c[b]['strict']:.2f} | {c[str(K16)]['trunc']:.2f} | "
                         f"{c[str(K64)]['trunc']:.2f} | {s['bf64'] if s['bf64'] is None else round(s['bf64'], 2)} | "
                         f"results/e1.json summary.{k} |")
        lines += ["", "| 配对 | Δ16k strict（95%） | Δ_H strict（95%） | 两栏判读（δ_C） | 改进判据 | 来源 |",
                  "|---|---|---|---|---|---|"]
        for k, r in e1r["pairs"].items():
            a, h = r["delta"][str(K16)]["strict"], r["delta"][b]["strict"]
            lines.append(f"| {k} | {a['mean']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}] | {h['mean']:+.2f} "
                         f"[{h['lo']:+.2f}, {h['hi']:+.2f}] | {r.get('two_column_H')} | {r['verdict']['note']} | "
                         f"results/e1.json pairs.{k} |")
        lines += ["", f"- A-3 跨种子已知答案测试：{(e1r.get('A3_cross_seed') or {}).get('passed')}（results/e1.json A3_cross_seed）",
                  f"- M_0 16k test 复现：{(e1r.get('reproduction') or {}).get('passed')}（results/e1.json reproduction）", ""]
    if e2r:
        bt = e2r["bootstrap"]
        rg = e2r.get("reading_groups") or {}
        lines += ["## E2", "", "| 读数 | 组 | 点估计 | 95% 区间 | 单侧 95% 界 [下, 上] | 两栏判读（δ_D） | 来源 |",
                  "|---|---|---|---|---|---|---|"]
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
                gk = rg.get(k, rg.get(k.replace("_small_sample", ""), e2r.get("groups")))
                lines.append(f"| {k} | {','.join(str(g) for g in gk or [])} | {v['est']:+.3f} | [{v['lo']:+.3f}, "
                             f"{v['hi']:+.3f}] | [{lo1:+.3f}, {hi1:+.3f}] | {e2r['two_column'].get(k, '')} | "
                             f"results/e2.json bootstrap.{k} |")
        u = e2r["usability"]
        lines += ["", "| 臂 | 候选数 | 可用 | V | 过选率 | 过选率上界 | 来源 |", "|---|---|---|---|---|---|---|"]
        for a, x in u.items():
            lines.append(f"| {a} | {x['n']} | {x['usable']} | {x['V']:.2f} | {x['over_selection']} | "
                         f"{x['over_selection_ub95']} | results/e2.json usability.{a} |")
        # audit-02 R2-4: the Holm rows show the raw step-down result apart from the conclusion (status)
        lines += ["", "| 三臂 Holm | 组 | p（双侧） | 阈值 | raw_reject | status（结论） | 来源 |",
                  "|---|---|---|---|---|---|---|"]
        for k, v in e2r["three_arm_family"]["family"].items():
            lines.append(f"| {k} | {','.join(str(g) for g in v.get('groups') or [])} | {v['p']:.4f} | "
                         f"{v['threshold']:.4f} | {v.get('raw_reject')} | {v.get('status')} | "
                         f"results/e2.json three_arm_family.family.{k} |")
        cal = e2r.get("calibration") or {}
        fz = cal.get("frozen") or {}
        ses = e2r.get("sessions") or {}
        pf = e2r.get("parent_finished_64k") or {}
        lines += ["", f"- 分支：**{e2r['branch']['branch']}**（{e2r['branch']['why']}；results/e2.json branch）",
                  f"- W8^64 三个上界与最大值（组 {','.join(str(g) for g in e2r.get('groups') or [])}）："
                  f"{json.dumps(e2r.get('W8_upper_bounds'), default=_np)}",
                  f"- 校准：首次正式读取冻结的状态 {fz.get('state')}（文件摘要 {fz.get('digest')}）；本次使用 "
                  f"{cal.get('used')}；Z_ok {cal.get('Z_ok')}（最大误判率 {cal.get('Z_max_rate')}），holm_ok "
                  f"{cal.get('holm_ok')}（最大 FWER {cal.get('holm_max_fwer')}）；不可用原因：{cal.get('why_not')}"
                  + (f"；{cal['downgrade']}" if cal.get("downgrade") else "") + "（results/e2.json calibration）",
                  f"- 共同组号：E0 − 脚本 {(e2r.get('common_groups') or {}).get('E0_minus_script')}；E0 − 随机 "
                  f"{(e2r.get('common_groups') or {}).get('E0_minus_random')}（results/e2.json common_groups）",
                  f"- 会话投入：探索 GPU 秒 {ses.get('explore_gpu_s')}，构建 GPU 秒 {ses.get('build_gpu_s')}，"
                  f"budget_exhausted {ses.get('budget_exhausted')}，缺字段 {ses.get('missing_fields')}；B（completion "
                  f"token）{ses.get('B_completion_tokens')}；诊断为空 {ses.get('diagnosis_empty')}、缺失 "
                  f"{ses.get('diagnosis_missing')}、出错 {ses.get('diagnosis_error')}；强制收尾 {ses.get('forced_final')}；"
                  f"失败类别 {ses.get('failure_classes')}（{ses.get('failure_class_source')}；results/e2.json sessions）",
                  f"- parent_finished_64k：样本 {pf.get('share_samples')}，16 样本全写完的题 {pf.get('share_items_all16')}，"
                  f"这些题上的 W8^64 {pf.get('W8_E0_strict64_on_parent_finished_items')}（results/e2.json "
                  f"parent_finished_64k）",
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
    s = sub.add_parser("e2-cost-decision", help="after groups 1-2: SCORE/cost_decision.json bound to the runs")
    s.add_argument("--score", required=True)
    s.add_argument("--mock", action="store_true")
    s = sub.add_parser("e2-gate", help="entry check of e2_sessions.sh (E1 blocking, cost decision for groups 3-6)")
    s.add_argument("--score", required=True)
    s.add_argument("--results", required=True)
    s.add_argument("--groups", type=int, nargs="+", required=True)
    s.add_argument("--mock", action="store_true")
    s.add_argument("--override", help="the cost decision's digest (author's decision after a fired stop rule)")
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
    if a.cmd == "e3c":       # R2-6: non-zero unless both editors are complete (3 = only "no usable candidate")
        return int(e3c(Path(a.run), Path(a.score), Path(a.out))["exit_code"])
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
    elif a.cmd == "e2-cost-decision":
        print(json.dumps(e2_cost_decision(Path(a.score), a.mock), indent=1, default=_np))
    elif a.cmd == "e2-gate":
        rc, msg = e2_gate(Path(a.score), Path(a.results), a.groups, a.mock, a.override or None)
        print(f"[fw01.analyze] e2-gate: {msg}", file=sys.stderr if rc else sys.stdout)
        return rc
    else:
        table(Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
