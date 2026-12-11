"""Paper A's final comparison (2026-12-03): collect every method's and baseline's final config, score them 3 times on
the selection set and the three report sets (done by run_final.sh with score_configs.py), and evaluate the
pre-registered criteria S1-A / S1-B / S1-S / S1-G / S2 / S3 / S5 (plan/prereg/paper_a.json).

    python -I edit_code/extra/final_compare.py picks --run-dir $R --method-runs N1 N2 N3 [--e4b-run D] [--e4c-run D]
        -> $R/extra/configs/final/*.json + $R/extra/configs/final_index.json
    python -I edit_code/extra/final_compare.py score --run-dir $R --gpus $GPUS [--repeats 3]
        -> $R/extra/final_<set>_r<i>/scores.json (+ per-trace records); every config is served ONCE per repeat and
           reads every set in that one session (repeat 1: the selection set and the three report sets; repeats 2..:
           the report sets only); configs run in parallel, one GPU slot each; rerunning skips what is written
    python -I edit_code/extra/final_compare.py summary --run-dir $R   -> markdown on stdout, $R/extra/final_summary.json

Picks (cid = file name): q0; n1..n3 (each method run's incumbent after generation 5); orig_gen05 / orig_gen10 (the
original-prompt main run); the blind baselines of extra/configs/blind (b1*, b2*, b3*, b4a*, b4b*, b4c_best); d2_recipe
(distilled, analysis only); b5a_s* (extra/b5a_s*/best_full40.json), b5b_s* (extra/b5b_s*/best_gpuh.json), b6_s*
(extra/b6_s*/best_gen05.json), no fallback; e4b / e4c (the ablation runs' generation-1 incumbents).

2026-12-05 (F1, judge-03): --method-runs takes LABEL=DIR (n1=... n2=... n3=...), so a missing run cannot shift the
names; summary reports 'not judgeable' with the missing inputs instead of judging on what happens to be there (see
summary()); S3 is a real Holm correction.

2026-12-09 (fix1 round, plan/prereg/paper_a_fix1.md):
  --tag T     every output of picks / score / summary is version-tagged (configs/final_T/, configs/final_T_index.json,
              final_T_<set>_r<i>/, final_summary_T.json); without --tag the names stay final* as before
  --no-b5a    B5(a) (the 40-full-evaluation EvoPress-style arm) was not run: picks skip b5a_s*, and the criteria
              needing it (S1-A, S1-S) read 'not tested as registered (B5(a) not run)'; every other criterion as before
  posthoc_tpe Solver-TPE (tpe2_s*/best_gen05.json, and the first version's tpe_s*/best_gen05.json where it exists) is
              picked and scored like the others, shown in a descriptive section only, never in a criterion
  w3-picks / w3-summary   the W3 judgment of paper_a_fix1.md on the W3-1 run's directory (default --tag w3)
  preview     selection-set-only summary of the method runs (no report set is read)

2026-12-11:
  posthoc_archive  the archive-evolution search baseline (search_baseline.py --proposer archive_evo; arch_s*/
              best_gen05.json, the incumbent after generation 5 = 40 evaluations: it scores nothing before generation
              1, so it is one evaluation short of tpe2 / B6's 41) is picked and scored with the others in the same
              pass, like posthoc_tpe, and reported in its own descriptive section (per seed vs Q_0 and vs B4(c), each
              method run vs the per-trace mean of the complete seeds, the same paired bootstrap as S1, and the charged
              GPU-hour ratio); it enters no criterion. Without arch_s* directories every output is byte-identical to
              the version before (edit_code/tests/test_freeze_curves.py checks it against commit f3dd9fc).
              (2026-12-11, review) A seed that stopped before generation 5 (the --gpu-hours cap, or a generation with
              no new proposal) has no best_gen05.json but a best.json (written when its search ended, carrying the
              generation reached): it is picked from best.json and labelled 'stopped after generation k' in the
              section, kept out of the seed mean (not endpoint-matched); a seed directory with neither file (crashed
              or still running) is reported as such, 'not run' only when the directory is absent.
  run_final.sh verifies the freeze manifest (freeze_manifest.py) before picks / score; this module is unchanged by it.
  score (performance audit of 2026-12-11, finding 2(a) and 3): no barrier between repeats (one job queue over
              every (repeat, config), repeat-major) and rsicore.kl.token_kl_streamed (memoised reference parse, KL per
              text as each response arrives). Each job is still one fresh server of one config reading the same sets
              in the same order; the records and scores.json files are byte-identical to the version before
              (edit_code/tests/test_speedups.py compares both on synthetic data). Final scoring is not charged.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra.rescore import boot_rel  # noqa: E402

SETS = ["selection", "heldout_math", "ood_code", "ood_instruction_following"]


def rj(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def prefix(tag: str = "") -> str:
    """(2026-12-09) 'final' (the registered outputs, unchanged) or 'final_<tag>' (e.g. final_fix1, final_w3)."""
    return f"final_{tag}" if tag else "final"


POSTHOC_TPE = (("tpe2", "best_gen05.json"), ("tpe", "best_gen05.json"))   # (2026-12-09) dedupe v2 first, then v1
POSTHOC_ARCH = (("arch", "best_gen05.json"),)    # (2026-12-11) archive_evo search: generation 5 = 40 evals (no g00)
ARCH_STOPPED = "best.json"                       # (2026-12-11, review) a seed that ended before generation 5


def picks(run: Path, method_runs: list[str], e4b: str | None, e4c: str | None, no_b5a: bool = False) -> list[dict]:
    X = run / "extra"
    out = []

    def add(name, role, cfg, src):
        if cfg:
            out.append({"name": name, "role": role, "config": cfg, "src": str(src)})
        else:
            print(f"[final] {name}: not found ({src})")
    q0 = rj(run / "baseline/q0/record.json") or {}
    add("q0", "q0", q0.get("config"), run / "baseline/q0/record.json")
    for i, d in enumerate(method_runs, 1):     # 2026-12-05: LABEL=DIR (run_final passes n1=<N1> n2=<N2> n3=<N3>)
        label, d = d.split("=", 1) if "=" in d else (f"n{i}", d)
        p = Path(d) / "gen_05" / "incumbent.json"
        add(label, "method", (rj(p) or {}).get("config"), p)
    for g in (5, 10):
        p = run / f"gen_{g:02d}" / "incumbent.json"
        add(f"orig_gen{g:02d}", "orig", (rj(p) or {}).get("config"), p)
    for p in sorted((X / "configs" / "blind").glob("*.json")):
        add(p.stem, "b4c" if p.stem == "b4c_best" else "blind", rj(p), p)
    p = X / "configs" / "distilled" / "d2_recipe.json"
    add("d2_recipe", "distilled", rj(p), p)
    # 2026-12-05 (F1): the registered endpoints only, no fallback to best.json (a search continued past them, e.g. B6
    # to 81 evaluations for A1, keeps them): B5(a) after 41 full evaluations, B5(b) the last incumbent within the
    # GPU-hour budget, B6 after generation 5 (41 evaluations)
    for kind, fname in (("b5a", "best_full40.json"), ("b5b", "best_gpuh.json"), ("b6", "best_gen05.json")):
        if kind == "b5a" and no_b5a:          # 2026-12-09: B5(a) not run (user decision), its criteria not tested
            print("[final] b5a_s*: skipped (--no-b5a)")
            continue
        for d in sorted(X.glob(f"{kind}_s*")):
            p = d / fname
            add(d.name, kind, (rj(p) or {}).get("config"), p)
    for name, d in (("e4b", e4b), ("e4c", e4c)):
        if d:
            p = Path(d) / "gen_01" / "incumbent.json"
            add(name, name, (rj(p) or {}).get("config"), p)
    # 2026-12-09: Solver-TPE, added after the method's results were seen: role posthoc_tpe, descriptive only
    for kind, fname in POSTHOC_TPE:
        for d in sorted(X.glob(f"{kind}_s*")):
            p = d / fname
            if p.exists():
                add(d.name, "posthoc_tpe", (rj(p) or {}).get("config"), p)
            else:
                print(f"[final] {d.name}: no {fname} (post hoc Solver-TPE, not picked)")
    # 2026-12-11: the archive-evolution search, added after the method's results were seen: role posthoc_archive,
    # descriptive only; no arch_s* directory = nothing picked, nothing printed (the picks stay as before)
    # (2026-12-11, review) no best_gen05.json but best.json: the search ended before generation 5 (GPU-hour cap or no
    # new proposal): picked from best.json, the section says which generation it reached; neither: not picked
    for kind, fname in POSTHOC_ARCH:
        for d in sorted(X.glob(f"{kind}_s*")):
            p = d / fname
            if p.exists():
                add(d.name, "posthoc_archive", (rj(p) or {}).get("config"), p)
            elif (d / ARCH_STOPPED).exists():
                q = d / ARCH_STOPPED
                print(f"[final] {d.name}: no {fname}; picked {ARCH_STOPPED} (search stopped after generation "
                      f"{(rj(q) or {}).get('gen', '?')}, post hoc archive search)")
                add(d.name, "posthoc_archive", (rj(q) or {}).get("config"), q)
            else:
                print(f"[final] {d.name}: no {fname} nor {ARCH_STOPPED} (post hoc archive search crashed or still "
                      "running, not picked)")
    return out


def picks_w3(run: Path, w3_runs: list[str]) -> list[dict]:
    """(2026-12-09) the W3 judgment's picks on the W3-1 run's directory: its own Q_0 (W3 uniform GPTQ), the W3 method
    runs' generation-5 incumbents (w3n1, w3n2 registered; w3n3 exploratory), its blind baselines with B4(c) (best of
    the 27 grid cells on the selection set) and the B6 reference row(s) (descriptive)."""
    X = run / "extra"
    out = []

    def add(name, role, cfg, src):
        if cfg:
            out.append({"name": name, "role": role, "config": cfg, "src": str(src)})
        else:
            print(f"[final-w3] {name}: not found ({src})")
    q0 = rj(run / "baseline/q0/record.json") or {}
    add("q0", "q0", q0.get("config"), run / "baseline/q0/record.json")
    for d in w3_runs:
        label, d = d.split("=", 1)
        p = Path(d) / "gen_05" / "incumbent.json"
        add(label, "w3_method" if label in W3_RUNS else "w3_explore", (rj(p) or {}).get("config"), p)
    for p in sorted((X / "configs" / "blind").glob("*.json")):
        add(p.stem, "b4c" if p.stem == "b4c_best" else "blind", rj(p), p)
    for d in sorted(X.glob("b6_s*")):
        p = d / "best_gen05.json"
        add(d.name, "b6", (rj(p) or {}).get("config"), p)
    return out


def load_scores(X: Path, s: str, pre: str = "final"):
    """-> (name -> trace -> mean KL over the repeats of set s, name -> [repeat means], name -> {repeat: trace ids},
    the repeats found for s). pre (2026-12-09): the output prefix (prefix(tag))."""
    per, means, cover = {}, {}, {}
    sps = sorted(X.glob(f"{pre}_{s}_r*/scores.json"))
    reps = [sp.parent.name.rsplit("_r", 1)[-1] for sp in sps]
    for sp, rep in zip(sps, reps):
        for r in (rj(sp) or {}).get("rows", []):
            if r.get("kl") is None or not r.get("records") or not Path(r["records"]).exists():
                continue
            means.setdefault(r["cid"], []).append(r["kl"])
            ids = set()
            for line in Path(r["records"]).read_text().splitlines():
                if line.strip():
                    x = json.loads(line)
                    key = f"{x.get('ds')}:{x['id']}"
                    ids.add(key)
                    per.setdefault(r["cid"], {}).setdefault(key, []).append(float(x["kl"]))
            cover.setdefault(r["cid"], {})[rep] = ids
    return {n: {t: statistics.mean(v) for t, v in d.items()} for n, d in per.items()}, means, cover, reps


def avg_traces(dicts: list[dict]) -> dict:
    keys = set.intersection(*[set(d) for d in dicts]) if dicts else set()
    return {k: statistics.mean(d[k] for d in dicts) for k in keys}


def boot_draws(a: dict, b: dict, n: int = 5000, seed: int = 0) -> tuple[float, list[float]]:
    """The paired bootstrap of rescore.boot_rel (same draws), returning the estimate and every draw."""
    import random
    keys = sorted(set(a) & set(b))
    xa, xb = [a[k] for k in keys], [b[k] for k in keys]
    rng = random.Random(seed)
    m = len(keys)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        s = sum(xb[i] for i in idx)
        vals.append(sum(xa[i] for i in idx) / s - 1 if s > 0 else 0.0)
    return sum(xa) / sum(xb) - 1, vals


def p_two_sided(draws: list[float]) -> float:
    """Two-sided bootstrap p-value of 'relative difference = 0' (at least 1 / number of draws)."""
    n = len(draws)
    return min(1.0, max(2 * min(sum(1 for v in draws if v >= 0), sum(1 for v in draws if v <= 0)) / n, 1 / n))


def holm(ps: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm's step-down: which hypotheses are rejected, in the given order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    for j, i in enumerate(order):
        if ps[i] > alpha / (len(ps) - j):
            break
        rej[i] = True
    return rej


METHOD = ("n1", "n2", "n3")                  # pre-registered: N1-N3
SEEDS = (0, 1, 2)                            # B5(a), B6, B5(b): 3 seeds each
REPEATS_NEEDED = 3                           # every final config scored 3 times on each report set


def expected_traces(run: Path, s: str) -> set:
    d = run / "baseline" / "kl_gate" if s == "selection" else run / "report_sets" / s
    return {f"{it.get('ds')}:{it['id']}" for it in (rj(d / "traces.json") or {}).get("items", [])}


NOT_TESTED = "not tested as registered (B5(a) not run)"     # 2026-12-09, --no-b5a
NEEDS_B5A = ("S1-A", "S1-S")                                # the registered criteria that read the B5(a) seeds


def summary(run: Path, tag: str = "", no_b5a: bool = False, pauses=()) -> str:
    """The pre-registered criteria on the report sets. 2026-12-05 (F1, judge-03): a criterion whose inputs are not all
    there -- the three N, three seeds of each search baseline it names, every repeat (3) of every config it reads, every
    trace of the set -- is 'not judgeable' (listing what is missing), never 'holds'; S3 is a real Holm correction over
    the two out-of-domain sets (paired-bootstrap p-values); the best blind baseline is picked on heldout_math itself
    (the minimum over the blind configs: conservative for the method). 2026-12-09: tag -> version-tagged inputs and
    final_summary_<tag>.json; no_b5a -> S1-A / S1-S read NOT_TESTED; posthoc_tpe rows in a descriptive section only."""
    X = run / "extra"
    P = prefix(tag)
    idx = rj(X / "configs" / f"{P}_index.json") or []
    role = {p["name"]: p["role"] for p in idx}
    pre = rj(Path(__file__).resolve().parents[2] / "plan" / "prereg" / "paper_a.json") or {}
    delta = float((pre.get("criteria") or {}).get("delta", 0.03))
    md = [f"# Paper A final comparison (delta {delta:.0%}, pre-registered {pre.get('frozen_at', 'NOT FROZEN')})", ""]
    if tag:
        md += [f"Version `{tag}` (plan/prereg/paper_a_fix1.md): reported separately from the registered runs.", ""]
    if no_b5a:
        md += ["B5(a) (40 full evaluations, EvoPress-style) was not run: S1-A and S1-S are not tested as registered.",
               ""]
    res = {"delta": delta, "sets": {}, "criteria": {}, "status": {}, "missing": {}}
    if tag or no_b5a:
        res.update(tag=tag, no_b5a=no_b5a)
    tr, mean, cover, reps = {}, {}, {}, {}
    for s in SETS:
        tr[s], mean[s], cover[s], reps[s] = load_scores(X, s, P)
    want = {s: expected_traces(run, s) for s in SETS}

    def complete(n: str, s: str) -> str | None:
        """None when n has every repeat and every trace of set s, else what is missing."""
        if n not in role:
            return f"{n}: not picked"
        need = 1 if s == "selection" else REPEATS_NEEDED
        if len(reps[s]) < need:
            return f"{s}: {len(reps[s])} of {need} repeats scored"
        got = cover[s].get(n) or {}
        miss = [r for r in reps[s] if r not in got]
        if miss:
            return f"{n} on {s}: repeat(s) {', '.join(miss)} missing"
        if not want[s]:
            return f"{s}: no traces.json"
        for r, ids in sorted(got.items()):
            if ids != want[s]:
                return f"{n} on {s} r{r}: {len(want[s] - ids)} trace(s) missing, {len(ids - want[s])} unexpected"
        return None

    def need(names, s="heldout_math"):
        return [m for m in (complete(n, s) for n in names) if m]

    names = [p["name"] for p in idx]
    md += ["| pick | role | " + " | ".join(SETS) + " |", "|---|---|" + "---|" * len(SETS)]
    for n in names:
        cells = []
        for s in SETS:
            ks = mean[s].get(n) or []
            cells.append("" if not ks else f"{statistics.mean(ks):.6f}" + (f" ±{statistics.stdev(ks):.6f}"
                                                                            if len(ks) > 1 else "") + f" ({len(ks)})")
        md.append(f"| {n} | {role.get(n)} | " + " | ".join(cells) + " |")
    md += ["", "(n) = repeats scored.", ""]
    H = tr.get("heldout_math") or {}
    meth = [n for n in METHOD if n in H]
    blind = [n for n in names if role.get(n) in ("blind", "b4c")]
    seeds = {k: [f"{k}_s{s}" for s in SEEDS] for k in ("b5a", "b5b", "b6")}

    def mk(n):
        return statistics.mean(H[n].values())
    blind_ok = [n for n in blind if n in H and not complete(n, "heldout_math")]
    best_blind = min(blind_ok, key=mk) if blind_ok else None
    pooled = {k: avg_traces([H[n] for n in v]) for k, v in seeds.items() if v and all(n in H for n in v)}

    def ci(a, b):
        e, lo, hi = boot_rel(H[a] if isinstance(a, str) else a, H[b] if isinstance(b, str) else b)
        return e, lo, hi

    def fmt(t):
        return f"{100 * t[0]:+.2f}% [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]"
    md += ["## S1 (held-out math traces; method run vs reference, relative KL, paired 95% CI)", "",
           f"Best blind = the lowest heldout_math KL among the blind configs ({best_blind}; picked on the report set "
           "itself, which favours the baseline).", ""]
    rows = []
    for n in meth:
        r = {"run": n}
        if "q0" in H:
            r["vs_q0"] = ci(n, "q0")
        if "b4c_best" in H:
            r["vs_b4c"] = ci(n, "b4c_best")
        if best_blind:
            r["vs_best_blind"] = (best_blind, ci(n, best_blind))
        for k in ("b5a", "b6", "b5b"):
            if k in pooled:
                r[f"vs_{k}_mean"] = ci(n, pooled[k])
        rows.append(r)
        md.append(f"- {n}: vs Q_0 {fmt(r['vs_q0']) if 'vs_q0' in r else 'n/a'}; vs B4(c) "
                  f"{fmt(r['vs_b4c']) if 'vs_b4c' in r else 'n/a'}; vs best blind ({best_blind}) "
                  f"{fmt(r['vs_best_blind'][1]) if best_blind else 'n/a'}; "
                  + "; ".join(f"vs {k} seed mean {fmt(r[f'vs_{k}_mean'])}" for k in ("b5a", "b6", "b5b")
                              if f"vs_{k}_mean" in r))
    res["s1_rows"] = rows
    R = {r["run"]: r for r in rows}
    st, miss = {}, {}

    def decide(name, missing, fn, no="fails"):
        if no_b5a and name in NEEDS_B5A:      # 2026-12-09: never 'holds' / 'fails' without the registered arm
            miss[name], st[name] = ["B5(a) not run (--no-b5a)"], NOT_TESTED
            return
        miss[name] = missing
        st[name] = "not judgeable" if missing else ("holds" if fn() else no)

    base = need(METHOD)
    decide("S1-B", base + need(["q0", "b4c_best"]),
           lambda: all(R[n]["vs_q0"][2] < 0 and R[n]["vs_b4c"][2] <= delta for n in METHOD))
    decide("S1-A", base + need(blind) + need(seeds["b5a"] + seeds["b6"]) + ([] if blind else ["no blind config"]),
           lambda: all(R[n]["vs_best_blind"][1][2] < 0 and all(mk(n) < mk(s) for s in seeds["b5a"] + seeds["b6"])
                       for n in METHOD))
    decide("S1-S", base + need(seeds["b5a"] + seeds["b6"]),
           lambda: all(R[n]["vs_b5a_mean"][2] < 0 and R[n]["vs_b6_mean"][2] < 0 for n in METHOD))
    decide("S1-G", base + need(seeds["b5b"]), lambda: all(R[n]["vs_b5b_mean"][2] < 0 for n in METHOD))
    s2txt = None

    def s2():
        nonlocal s2txt
        drops = {n: mk(n) / mk("q0") - 1 for n in METHOD}
        lo, hi = min(mk(n) for n in METHOD), max(mk(n) for n in METHOD)
        spread, mu, orig = hi / lo - 1, statistics.mean(mk(n) for n in METHOD), mk("orig_gen05")
        orig_ok = lo <= orig <= hi or abs(orig / mu - 1) <= delta
        s2txt = (f"drops vs Q_0 {', '.join(f'{n} {100 * d:+.1f}%' for n, d in drops.items())}; spread "
                 f"{100 * spread:.1f}%; original prompt gen 5 {orig:.6f} (N range {lo:.6f}-{hi:.6f}, mean {mu:.6f})")
        return all(d <= -0.08 for d in drops.values()) and spread <= 0.04 and orig_ok
    decide("S2", base + need(["q0", "orig_gen05"]), s2)
    s3 = []

    def s3fn():
        for s in ("ood_code", "ood_instruction_following"):
            T = tr[s]
            e, draws = boot_draws(avg_traces([T[n] for n in METHOD]), T["q0"])
            ds = sorted(draws)
            s3.append({"set": s, "est": e, "lo": ds[int(0.025 * len(ds))], "hi": ds[int(0.975 * len(ds)) - 1],
                       "p": p_two_sided(draws)})
        rej = holm([x["p"] for x in s3])
        for x, rj_ in zip(s3, rej):
            x["holm_rejects"] = rj_
        return all(x["est"] < 0 and x["holm_rejects"] for x in s3)
    decide("S3", [m for s in ("ood_code", "ood_instruction_following") for m in need(list(METHOD) + ["q0"], s)], s3fn)
    gaps = {}

    def s5():
        gaps.update({n: mk("e4b") / mk(n) - 1 for n in METHOD})
        return all(g > delta for g in gaps.values())
    decide("S5", base + need(["e4b"]), s5, no="descriptive only")
    md += ["", "| criterion | status | missing inputs |", "|---|---|---|"]
    for k in ("S1-A", "S1-B", "S1-S", "S1-G", "S2", "S3", "S5"):
        md.append(f"| {k} | {st[k]} | {'; '.join(miss[k][:6]) + (' ...' if len(miss[k]) > 6 else '') or '-'} |")
    if s2txt:
        md += ["", f"S2: {s2txt}"]
    if s3:
        md += ["", "S3 (method runs pooled vs Q_0; two-sided paired-bootstrap p, Holm over the two sets at 0.05): "
               + "; ".join(f"{x['set']} {100 * x['est']:+.2f}% [{100 * x['lo']:+.2f}, {100 * x['hi']:+.2f}] "
                           f"p={x['p']:.4f}{' (rejected)' if x['holm_rejects'] else ''}" for x in s3)]
    if gaps:
        md += ["", "S5 (E4b vs each method run): " + ", ".join(f"{n} {100 * g:+.1f}%" for n, g in gaps.items())]
    res["status"], res["missing"] = st, miss
    res["criteria"] = {k: (None if v in ("not judgeable", NOT_TESTED) else v == "holds") for k, v in st.items()}
    res["s3"] = s3
    tpe = [n for n in names if role.get(n) == "posthoc_tpe"]
    if tpe:                                   # 2026-12-09: after every criterion above; reads nothing they read
        md += posthoc_tpe_section(tpe, H, [n for n in METHOD if n in H and not complete(n, "heldout_math")],
                                  lambda n: complete(n, "heldout_math"), res)
    arch = [n for n in names if role.get(n) == "posthoc_archive"]
    # 2026-12-11: same place and rule as posthoc_tpe; no arch_s* at all = no section. (2026-12-12, review) arch_s*
    # directories without any pick (every seed crashed or still running) still get the section, saying so
    if arch or any(d.is_dir() for d in X.glob("arch_s*")):
        md += posthoc_archive_section(arch, H, [n for n in METHOD if n in H and not complete(n, "heldout_math")],
                                      lambda n: complete(n, "heldout_math"), res, X,
                                      {p["name"]: p.get("src") for p in idx}, pauses=pauses)
    (X / (f"final_summary_{tag}.json" if tag else "final_summary.json")).write_text(
        json.dumps(res, indent=1, default=str))
    return "\n".join(md)


def posthoc_tpe_section(tpe: list[str], H: dict, meth: list[str], incomplete, res: dict) -> list[str]:
    """(2026-12-09) Solver-TPE, descriptive only: per seed and seed-mean heldout_math KL, each complete method run vs
    the per-trace mean of the complete tpe2 seeds (the same paired bootstrap as S1). Not an input of any criterion."""
    md = ["", "## Post hoc: Solver-TPE (descriptive; not part of any pre-registered criterion)", "",
          "Solver-TPE (Optuna TPE over the knapsack's arguments, 5 x 8 evaluations) was added after the method's "
          "results had been seen, and its duplicate handling was changed (dedupe v2, runs tpe2_s*) after the first "
          "Solver-TPE results (tpe_s*, shown per seed only). It enters no criterion above.", ""]
    out = {"seeds": {}}
    for n in tpe:
        why = incomplete(n)
        kl = statistics.mean(H[n].values()) if n in H and H[n] else None
        out["seeds"][n] = {"heldout_math_kl": kl, "incomplete": why}
        md.append(f"- {n}: heldout_math KL {'n/a' if kl is None else f'{kl:.6f}'}" + (f" (incomplete: {why})" if why
                                                                                       else ""))
    ok = [n for n in tpe if n.startswith("tpe2_") and not incomplete(n)]
    if ok:
        pooled = avg_traces([H[n] for n in ok])
        out["seed_mean"] = {"seeds": ok, "heldout_math_kl": statistics.mean(pooled.values())}
        md.append(f"- tpe2 seed mean ({', '.join(ok)}): heldout_math KL {out['seed_mean']['heldout_math_kl']:.6f}")
        out["method_vs_seed_mean"] = {}
        for n in meth:
            e, lo, hi = boot_rel(H[n], pooled)
            out["method_vs_seed_mean"][n] = (e, lo, hi)
            md.append(f"- {n} vs tpe2 seed mean: {100 * e:+.2f}% [{100 * lo:+.2f}, {100 * hi:+.2f}]")
    else:
        md.append("- no complete tpe2 seed: no seed mean")
    res["posthoc_tpe"] = out
    return md


def search_gpu_hours(X: Path, name: str, gen: int = 5) -> float | None:
    """(2026-12-11) the charged GPU-hours of search baseline <name> after generation <gen> (search.json's trajectory,
    wall clock x GPUs of generations 1.., the start not charged: search_baseline.py's accounting), None if absent."""
    for row in (rj(X / name / "search.json") or {}).get("trajectory") or []:
        if row.get("gen") == gen and row.get("gpu_hours") is not None:
            return float(row["gpu_hours"])
    return None


def method_gpu_hours(src: dict, meth: list[str], gens: int = 5, pauses=()) -> dict:
    """(2026-12-11) GPU-hours of each method run (gpu_hours.run_hours over generations 1..gens, the accounting of
    S1-G and B5(b)); the run directory is read from the pick's src (<run>/gen_05/incumbent.json). A run whose
    hours cannot be measured (no state.json done marks, no run_config.yaml) is left out. (2026-12-12, review) pauses:
    the (start, end) intervals of gpu_hours.py --pause (summary --pause START/END), not counted."""
    out = {}
    for n in meth:
        try:
            from edit_code.extra.gpu_hours import run_hours
            out[n] = run_hours(Path(src.get(n) or "").parents[1], gens, pauses=list(pauses))[0]
        except (Exception, SystemExit):      # noqa: BLE001 - descriptive only: an unmeasured run is reported n/a
            continue
    return out


def posthoc_archive_section(arch: list[str], H: dict, meth: list[str], incomplete, res: dict, X: Path,
                            src: dict, pauses=()) -> list[str]:
    """(2026-12-11) the archive-evolution search (search_baseline.py --proposer archive_evo, arch_s*), descriptive
    only, never an input of S1..S6: per seed its heldout_math KL, vs Q_0 and vs B4(c) (the paired bootstrap of S1,
    rescore.boot_rel), its charged GPU-hours after generation 5 and their ratio to the method runs' mean; each
    complete method run vs the per-trace mean of the complete arch seeds. A reference (Q_0, B4(c)) that is not
    complete on heldout_math is not compared (n/a). (2026-12-11, review) A seed picked from best.json (its search
    stopped before generation 5: GPU-hour cap or no new proposal) is labelled with the generation it reached, its
    GPU-hours are those after that generation, and it stays out of the seed mean (not endpoint-matched); a seed whose
    directory exists without a pick is 'stopped before generation 5' (last generation of its search.json), 'not run'
    only when its directory is absent."""
    md = ["", "## Post hoc: archive-evolution search (descriptive; not part of any pre-registered criterion)", "",
          "The archive-evolution search baseline (search_baseline.py --proposer archive_evo, 5 x 8 = 40 evaluations "
          "from the BF16 start, incumbent after generation 5) was added after the method's results had been seen. It "
          "is scored in the same pass as every other config and enters no criterion above.", ""]

    def fmt(t):
        return f"{100 * t[0]:+.2f}% [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]"
    refs = [r for r in ("q0", "b4c_best") if r in H and not incomplete(r)]
    mg = method_gpu_hours(src, meth, pauses=pauses)
    mean_gh = statistics.mean(mg.values()) if mg else None
    out = {"seeds": {}, "method_gpu_hours": mg, "method_gpu_hours_mean": mean_gh,
           "method_gpu_hours_pauses": [list(p) for p in pauses]}
    if not arch:                              # 2026-12-12 (review): directories exist, nothing pickable
        md.append("- all seeds crashed or still running: no arch_s* seed has best_gen05.json or best.json, nothing "
                  "scored")
    stopped = {}
    for n in arch:                            # picked from best.json: the generation its search reached
        if str(src.get(n) or "").endswith("/" + ARCH_STOPPED):
            stopped[n] = (rj(Path(src[n])) or {}).get("gen")
    for n in arch:
        why = incomplete(n)
        kl = statistics.mean(H[n].values()) if n in H and H[n] else None
        gh = search_gpu_hours(X, n, stopped[n]) if n in stopped and isinstance(stopped[n], int) else \
            (None if n in stopped else search_gpu_hours(X, n))
        row = {"heldout_math_kl": kl, "incomplete": why, "gpu_hours_gen05": None if n in stopped else gh,
               "gpu_hour_ratio_vs_method_mean": (gh / mean_gh) if gh is not None and mean_gh else None}
        if n in stopped:
            row.update(stopped_after_gen=stopped[n], gpu_hours_at_stop=gh)
        txt = f"- {n}: heldout_math KL {'n/a' if kl is None else f'{kl:.6f}'}"
        if n in stopped:
            txt += (f" (search stopped after generation {stopped[n] if stopped[n] is not None else '?'}, before "
                    "generation 5: best.json; not endpoint-matched, not in the seed mean)")
        if why:
            txt += f" (incomplete: {why})"
        else:
            for r, lab in (("q0", "Q_0"), ("b4c_best", "B4(c)")):
                if r in refs:
                    row[f"vs_{r}"] = boot_rel(H[n], H[r])
                    txt += f"; vs {lab} {fmt(row[f'vs_{r}'])}"
                else:
                    txt += f"; vs {lab} n/a"
        txt += (f"; {gh:.2f} GPU-h charged after generation {stopped[n] if n in stopped else 5}" if gh is not None
                else "; GPU-h n/a")
        if row["gpu_hour_ratio_vs_method_mean"] is not None:
            txt += f" ({row['gpu_hour_ratio_vs_method_mean']:.2f}x the method runs' mean {mean_gh:.2f} GPU-h)"
        out["seeds"][n] = row
        md.append(txt)
    # (2026-12-11, review) 'not run' only without a directory; a directory without a pick: stopped before generation
    # 5 with neither best_gen05.json nor best.json (crashed or still running); no arch_s* at all = no section
    out["stopped"] = {n: g for n, g in stopped.items()}
    unpicked = sorted({f"arch_s{s}" for s in SEEDS} | {d.name for d in X.glob("arch_s*") if d.is_dir()})
    out["not_run"] = [n for n in unpicked if n not in arch and not (X / n).is_dir()]
    out["not_picked"] = {}
    for n in unpicked:
        if n in arch:
            continue
        if n in out["not_run"]:
            md.append(f"- {n}: not run")
            continue
        traj = (rj(X / n / "search.json") or {}).get("trajectory") or []
        last = max((r.get("gen") for r in traj if isinstance(r.get("gen"), int)), default=None)
        out["not_picked"][n] = last
        md.append(f"- {n}: stopped before generation 5 without best_gen05.json or best.json (crashed or still running; "
                  f"last generation in search.json: {'none' if last is None else last}); not scored")
    ok = [n for n in arch if not incomplete(n) and n not in stopped]
    if ok:
        pooled = avg_traces([H[n] for n in ok])
        out["seed_mean"] = {"seeds": ok, "heldout_math_kl": statistics.mean(pooled.values())}
        md.append(f"- arch seed mean ({', '.join(ok)}): heldout_math KL {out['seed_mean']['heldout_math_kl']:.6f}")
        out["method_vs_seed_mean"] = {}
        for n in meth:
            e, lo, hi = boot_rel(H[n], pooled)
            out["method_vs_seed_mean"][n] = (e, lo, hi)
            md.append(f"- {n} vs arch seed mean: {fmt((e, lo, hi))}")
    else:
        md.append("- no complete arch seed: no seed mean")
    md.append("- GPU-hours: method runs " + (", ".join(f"{n} {v:.2f}" for n, v in mg.items()) + f" (mean {mean_gh:.2f})"
                                            if mg else "not measured here (gpu_hours.py)")
              + "; state the ratio with every comparison above."
              # 2026-12-12 (review): manual mid-generation stops are counted unless given (summary --pause)
              + (f" Pauses not counted: {len(pauses)} interval(s) (--pause)." if pauses else
                 " No --pause interval given: a manual mid-generation stop of a method run is counted in its hours "
                 "(and in the ratio)."))
    res["posthoc_archive"] = out
    return md


W3_RUNS = ("w3n1", "w3n2")                  # paper_a_fix1.md: the registered W3 judgment uses the first two runs
W3_REL_MAX = 0.03                            # upper CI bound of (KL - KL_B4c) / KL_B4c must be <= 3%


def boot_abs(a: dict, b: dict, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """(2026-12-09) paired bootstrap of mean(a) - mean(b) over the common traces, the same draws as rescore.boot_rel
    (seed 0, 5000 draws, percentile 95% interval)."""
    import random
    keys = sorted(set(a) & set(b))
    xa, xb = [a[k] for k in keys], [b[k] for k in keys]
    rng = random.Random(seed)
    m = len(keys)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        vals.append((sum(xa[i] for i in idx) - sum(xb[i] for i in idx)) / m)
    vals.sort()
    return sum(xa) / m - sum(xb) / m, vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def summary_w3(run: Path, tag: str = "w3") -> str:
    """(2026-12-09) the W3 judgment of plan/prereg/paper_a_fix1.md, on the W3-1 run's directory (picks of w3-picks,
    scores of `score --tag w3`). On heldout_math, every config scored 3 times, KL averaged per trace over the repeats,
    5000 paired bootstraps. Each of W3-1 and W3-2 must have (1) the 95% upper bound of KL - KL_Q0 < 0 (its own W3 Q_0)
    and (2) the 95% upper bound of (KL - KL_B4c) / KL_B4c <= 3% (W3's own B4(c)). A run lacking complete data
    (3 repeats, every trace, for itself, Q_0 and B4(c)) is 'pending'; joint: 'fails' when a complete run fails, else
    'pending' when a run is pending, else 'holds'. w3n3 (exploratory) and B6 are descriptive. Does not touch the W4
    criteria (summary())."""
    X = run / "extra"
    P = prefix(tag)
    idx = rj(X / "configs" / f"{P}_index.json") or []
    role = {p["name"]: p["role"] for p in idx}
    names = [p["name"] for p in idx]
    s = "heldout_math"
    tr, mean, cover, reps = load_scores(X, s, P)
    want = expected_traces(run, s)

    def complete(n: str) -> str | None:
        if n not in role:
            return f"{n}: not picked"
        if len(reps) < REPEATS_NEEDED:
            return f"{s}: {len(reps)} of {REPEATS_NEEDED} repeats scored"
        got = cover.get(n) or {}
        miss = [r for r in reps if r not in got]
        if miss:
            return f"{n} on {s}: repeat(s) {', '.join(miss)} missing"
        if not want:
            return f"{s}: no traces.json"
        for r, ids in sorted(got.items()):
            if ids != want:
                return f"{n} on {s} r{r}: {len(want - ids)} trace(s) missing, {len(ids - want)} unexpected"
        return None
    md = ["# Paper A W3 judgment (plan/prereg/paper_a_fix1.md; heldout_math, 3 fresh scorings averaged per trace, "
          "5000 paired bootstraps)", "", f"Run directory: {run}", "",
          "| pick | role | heldout_math KL (repeats) |", "|---|---|---|"]
    for n in names:
        ks = mean.get(n) or []
        md.append(f"| {n} | {role.get(n)} | " + ("" if not ks else f"{statistics.mean(ks):.6f}"
                                                 + (f" ±{statistics.stdev(ks):.6f}" if len(ks) > 1 else "")
                                                 + f" ({len(ks)})") + " |")
    md += ["", "Criteria per run: (1) upper 95% bound of KL - KL(W3 Q_0) < 0; (2) upper 95% bound of "
           f"(KL - KL(W3 B4(c))) / KL(W3 B4(c)) <= {W3_REL_MAX:.0%}.", ""]
    res = {"tag": tag, "set": s, "runs": {}, "rel_max": W3_REL_MAX}
    for n in [x for x in names if role.get(x) in ("w3_method", "w3_explore")] + \
            [x for x in W3_RUNS if x not in role]:
        missing = [m for m in (complete(x) for x in (n, "q0", "b4c_best")) if m]
        r = {"registered": n in W3_RUNS, "missing": missing}
        if missing:
            r["status"] = "pending"
        else:
            r["vs_q0_abs"] = boot_abs(tr[n], tr["q0"])
            r["vs_q0_rel"] = boot_rel(tr[n], tr["q0"])
            r["vs_b4c_rel"] = boot_rel(tr[n], tr["b4c_best"])
            r["c1"] = r["vs_q0_abs"][2] < 0
            r["c2"] = r["vs_b4c_rel"][2] <= W3_REL_MAX
            r["status"] = "holds" if r["c1"] and r["c2"] else "fails"
        res["runs"][n] = r
        if missing:
            md.append(f"- {n}{'' if n in W3_RUNS else ' (exploratory)'}: pending ({'; '.join(missing[:4])})")
        else:
            a, q, b = r["vs_q0_abs"], r["vs_q0_rel"], r["vs_b4c_rel"]
            md.append(f"- {n}{'' if n in W3_RUNS else ' (exploratory)'}: vs W3 Q_0 {a[0]:+.6f} [{a[1]:+.6f}, "
                      f"{a[2]:+.6f}] ({100 * q[0]:+.2f}% [{100 * q[1]:+.2f}, {100 * q[2]:+.2f}]) -> (1) "
                      f"{'yes' if r['c1'] else 'no'}; vs W3 B4(c) {100 * b[0]:+.2f}% [{100 * b[1]:+.2f}, "
                      f"{100 * b[2]:+.2f}] -> (2) {'yes' if r['c2'] else 'no'}; {r['status']}")
    reg = [res["runs"][n]["status"] for n in W3_RUNS]
    joint = "fails" if "fails" in reg else ("pending" if "pending" in reg else "holds")
    res["joint"] = joint
    md += ["", f"**W3 joint criterion (W3-1 and W3-2): {joint}** (a complete run that misses a condition fails it; "
           "otherwise missing data leaves it pending)"]
    if "fails" in reg and "pending" in reg:   # 2026-12-09 (audit): say which rule decided
        md += ["", "One run fails, the other is pending: the joint verdict is 'fails'."]
    md += ["", "Rule read from paper_a_fix1.md: \"任一次缺少完整数据时，结论为待定。任一次完整结果未达到判据时，联合判据未通过。\" "
           "(when either run lacks complete data the conclusion is pending; when either run's complete result misses "
           "the criterion the joint criterion is not met). Read here: a complete failing run decides 'fails' even when "
           "the other run is pending, because no data of the other run can make the joint criterion hold."]
    desc = [n for n in names if role.get(n) in ("b6", "blind") and n in tr and not complete(n)]
    if desc:
        md += ["", "Descriptive (no criterion): " + "; ".join(
            f"{n} {statistics.mean(tr[n].values()):.6f}" for n in desc)]
    (X / (f"final_summary_{tag}.json" if tag else "final_summary.json")).write_text(json.dumps(res, indent=1, default=str))
    return "\n".join(md)


def preview(run: Path, method_runs: list[str], e4b: str | None, ref_runs: list[str]) -> str:
    """(2026-12-09) selection-set-only preview (no report set, no report_kl/ is read): per method run the incumbent KL
    of every generation (selection set), the candidates with a KL / without, and the final incumbent vs Q_0 and vs
    B4(c) (paired bootstrap over the selection traces when the per-trace records are on disk); E4b's candidates;
    ref_runs (e.g. the registered N1-N3) for comparison."""
    X = run / "extra"
    q0 = rj(run / "baseline/q0/record.json") or {}
    b4 = None
    sc = rj(X / "b4c_grid" / "scores.json") or {}
    rows = [r for r in sc.get("rows", []) if r.get("kl") is not None]
    if rows:
        b4 = min(rows, key=lambda r: r["kl"])

    def recs(p):
        if not p or not Path(p).exists():
            return None
        out = {}
        for line in Path(p).read_text().splitlines():
            if line.strip():
                x = json.loads(line)
                out[f"{x.get('ds')}:{x['id']}"] = float(x["kl"])
        return out or None
    rq, rb = recs(q0.get("kl_records")), recs((b4 or {}).get("records"))
    md = ["# Paper A preview: selection set only (no report set read)", "",
          f"Q_0 selection KL {q0.get('kl')}; B4(c) = {(b4 or {}).get('cid')} selection KL {(b4 or {}).get('kl')}", "",
          "| run | " + " | ".join(f"gen {g}" for g in range(1, 6)) + " | candidates with KL / all (per gen) | "
          "gen 5 vs Q_0 | gen 5 vs B4(c) |", "|---|" + "---|" * 8]

    def one(label, d):
        d = Path(d)
        summ = (rj(d / "summary.json") or {}).get("gens") or {}
        kls, cands = [], []
        for g in range(1, 6):
            inc = rj(d / f"gen_{g:02d}" / "incumbent.json") or {}
            kls.append("" if inc.get("kl") is None else f"{inc['kl']:.6f}" + ("*" if inc.get("accepted") else ""))
            gs = summ.get(str(g)) or {}
            ck = gs.get("candidate_kl") or {}
            cands.append(f"{sum(1 for v in ck.values() if v is not None)}/{(gs.get('candidates') or {}).get('n', '?')}"
                         if gs else "-")
        inc = rj(d / "gen_05" / "incumbent.json") or {}
        ri = recs(inc.get("kl_records"))

        def vs(ref_kl, ref_recs):
            if inc.get("kl") is None or not ref_kl:
                return "n/a"
            txt = f"{100 * (inc['kl'] / ref_kl - 1):+.2f}%"
            if ri and ref_recs:
                e, lo, hi = boot_rel(ri, ref_recs)
                txt += f" [{100 * lo:+.2f}, {100 * hi:+.2f}]"
            return txt
        md.append(f"| {label} | " + " | ".join(kls) + f" | {' '.join(cands)} | {vs(q0.get('kl'), rq)} | "
                  f"{vs((b4 or {}).get('kl'), rb)} |")
    for m in method_runs:
        one(*m.split("=", 1))
    for m in ref_runs:
        label, d = m.split("=", 1)
        one(f"{label} (reference)", d)
    md += ["", "(*) = a new incumbent accepted in that generation; candidates = with a selection KL / all submitted."]
    if e4b:
        gs = ((rj(Path(e4b) / "summary.json") or {}).get("gens") or {}).get("1") or {}
        ck = gs.get("candidate_kl") or {}
        ok = [v for v in ck.values() if v is not None]
        inc = rj(Path(e4b) / "gen_01" / "incumbent.json") or {}
        md += ["", f"E4b ({e4b}): {len(ok)} of {(gs.get('candidates') or {}).get('n', '?')} candidates with a selection "
               f"KL; incumbent KL {inc.get('kl')}"]
    return "\n".join(md)


def score(run: Path, gpus: str, repeats: int, tag: str = "") -> None:
    """Every final config served once per repeat on one GPU slot, reading every set of that repeat."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from edit_code.common import write_json, write_jsonl
    from edit_code.extra._ctx import config_files, make_problem, open_run, read_config
    from rsicore.kl import token_kl_streamed
    from rsicore.servers import install_exit_handlers
    install_exit_handlers()
    rc, cfg = open_run(run, gpus)
    X = run / "extra"
    prob = make_problem(rc, cfg, "final_score", log=print)
    top_k = int(prob.kl_cfg.get("top_k", 20))
    set_dir = {"selection": run / "baseline" / "kl_gate",
               **{s: run / "report_sets" / s for s in SETS if s != "selection"}}
    texts = {s: [it["text"] for it in (rj(d / "traces.json") or {}).get("items", [])] for s, d in set_dir.items()}
    items = {s: (rj(d / "traces.json") or {}).get("items", []) for s, d in set_dir.items()}
    for s, v in texts.items():
        if not v:
            raise SystemExit(f"no traces for set {s} ({set_dir[s]})")
    arts = {}
    P = prefix(tag)                          # 2026-12-09: version-tagged inputs / outputs (final_<tag>)
    for p in config_files([str(X / "configs" / P)]):
        arts[p.stem] = prob.build(read_config(p), p.stem, check_budget=True)
    lock = threading.Lock()

    # (2026-12-11, performance audit finding 2(a)) One job queue over every (repeat, config) instead of one
    # ThreadPoolExecutor pass per repeat with a barrier after it: a slot that finishes its last config of repeat i
    # starts a config of repeat i+1 instead of idling until the slowest config of repeat i is done (the last wave of a
    # repeat was ~3/8 busy). Jobs are submitted repeat-major (repeat 1's configs in sorted order first, as before), so
    # repeat 1 still starts first. Every job is what one() did before: ONE fresh prob.serve() of one config on one
    # slot, the same served name, the same sets in the same order, one token_kl request stream per set, the same
    # records; only which job a free slot takes next changes (which slot serves a config was already arbitrary).
    # KL: rsicore.kl.token_kl_streamed, the same numbers as token_kl bit for bit (memoised reference parse, per-text
    # KL computed as each response arrives); this path is charge-free (no GPU-hour accounting reads it).
    # (2026-12-11, review) Failures, as close to the version before as a queue without a barrier allows:
    #   - a failed job of repeat i: no job of repeat i or later that has not started yet is started (the version
    #     before cancelled the pending configs of the failing repeat and never started a later one); jobs already
    #     running finish and their records stay (a rerun reuses them; the KLs are unaffected). The one difference
    #     left: a job of repeat i+1 can already be running when a repeat-i job fails late; it finishes.
    #   - scores.json files are written by the MAIN thread (as each job completes, repeat i once all of its jobs are
    #     done and repeats 1..i-1 are written, so in repeat order as before), never from a worker: an exception there
    #     (e.g. ENOSPC) stops every job not yet started and is raised, as the version before raised right after
    #     repeat i's pass. scores.json of a repeat with a failed job (and of later repeats) is not written.
    #   - the first failure in job order is raised at the end, as ex.map raised it before.
    def outd_of(i):
        return {s: X / f"{P}_{s}_r{i}" for s in (SETS if i == 1 else [s for s in SETS if s != "selection"])}

    def rec_path(i, s, cid):  # keyed by the config hash too: a re-picked config under the same name is rescored
        return outd_of(i)[s] / "evals" / f"{cid}_{arts[cid]['config_hash']}" / "kl.jsonl"

    def write_scores(i):
        outd = outd_of(i)
        for s in outd:
            rows = []
            for cid, art in sorted(arts.items()):
                recs = [json.loads(x) for x in rec_path(i, s, cid).read_text().splitlines() if x.strip()]
                kl = round(statistics.mean(r["kl"] for r in recs), 6) if recs else None
                rows.append({"cid": cid, "kl": kl, "bytes_gib": art["bytes_gib"], "config_hash": art["config_hash"],
                             "linear_avg_bits": art["linear_avg_bits"], "records": str(rec_path(i, s, cid))})
            write_json(outd[s] / "scores.json", {"kl_set": str(set_dir[s]), "repeat": i, "rows": rows})
        with lock:
            print(f"[final] repeat {i} of {repeats} done ({', '.join(outd)})", flush=True)

    left = {i: len(arts) for i in range(1, repeats + 1)}     # main thread only
    failed: list = []                     # repeats with a failed job (workers append under the lock)
    stop = {"all": False}                 # the main thread failed: start nothing more
    state = {"written": 0}

    def flush():                          # main thread only
        while state["written"] < repeats:
            n = state["written"] + 1
            with lock:
                first_failed = min(failed) if failed else None
            if left[n] or (first_failed is not None and n >= first_failed):
                break
            write_scores(n)
            state["written"] = n

    def one(job):
        i, cid = job
        with lock:
            if stop["all"] or (failed and i >= min(failed)):
                return                    # not started (cancelled, as the version before did)
        ok = False
        try:
            sets = list(outd_of(i))
            todo = [s for s in sets if not rec_path(i, s, cid).exists()]
            if todo:
                art = arts[cid]
                name = f"{rc.run_id}-{P.replace('_', '-')}-r{i}-{art['config_hash']}"
                t0 = time.time()
                with prob.serve(art, name) as srv:
                    for s in todo:
                        r = token_kl_streamed(set_dir[s] / "ref.jsonl", [srv.endpoint], name, texts[s], top_k=top_k)
                        recs = [{"id": it["id"], "ds": it["ds"], "kl": round(k, 6), "n_positions": n}
                                for it, k, n in zip(items[s], r["per_text"], r["n_positions"])]
                        rec_path(i, s, cid).parent.mkdir(parents=True, exist_ok=True)
                        write_jsonl(rec_path(i, s, cid), recs)
                with lock:
                    print(f"[final] r{i} {cid}: {', '.join(todo)} in {time.time() - t0:.0f}s", flush=True)
            ok = True
        finally:
            if not ok:
                with lock:
                    failed.append(i)
    jobs = [(i, cid) for i in range(1, repeats + 1) for cid in sorted(arts)]
    ex = ThreadPoolExecutor(max_workers=max(1, prob.n_slots))
    futs = []
    try:
        futs = [ex.submit(one, j) for j in jobs]
        job_of = {f: j for f, j in zip(futs, jobs)}
        for f in as_completed(futs):
            left[job_of[f][0]] -= 1
            flush()
        flush()                           # no configs at all: empty scores.json per repeat, as before
    except BaseException:
        with lock:
            stop["all"] = True
        raise
    finally:
        ex.shutdown(wait=True)
    for f in futs:                        # the first failure in job order, as ex.map raised it before
        f.result()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["picks", "score", "summary", "w3-picks", "w3-summary", "preview"])
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--method-runs", nargs="*", default=[])
    ap.add_argument("--e4b-run", default=None)
    ap.add_argument("--e4c-run", default=None)
    # 2026-12-09 (fix1 round)
    ap.add_argument("--tag", default=None, help="version tag of the outputs (final_<tag>*); w3-*: default w3")
    ap.add_argument("--no-b5a", action="store_true", help="B5(a) not run: S1-A / S1-S 'not tested as registered'")
    ap.add_argument("--w3-runs", nargs="*", default=[], help="w3-picks: w3n1=DIR w3n2=DIR [w3n3=DIR]")
    ap.add_argument("--ref-runs", nargs="*", default=[], help="preview: LABEL=DIR runs shown for reference")
    ap.add_argument("--out", default=None, help="preview: also write the markdown here")
    ap.add_argument("--pause", action="append", default=[],
                    help="summary (2026-12-12): START/END not counted in the method runs' GPU-hours of the post hoc "
                         "archive section, as gpu_hours.py --pause")
    a = ap.parse_args(argv)
    run = Path(a.run_dir).resolve()
    tag = a.tag if a.tag is not None else ("w3" if a.cmd.startswith("w3-") else "")
    if a.cmd.startswith("w3-") and not tag:   # 2026-12-09: an untagged W3 summary would take the W4 file names
        raise SystemExit("w3-picks / w3-summary need a non-empty --tag (default w3)")
    if a.cmd in ("picks", "w3-picks"):
        from edit_code.extra._ctx import write_config
        d = run / "extra" / "configs" / prefix(tag)
        if d.exists():
            for p in d.glob("*.json"):
                p.unlink()
        ps = (picks(run, a.method_runs, a.e4b_run, a.e4c_run, no_b5a=a.no_b5a) if a.cmd == "picks"
              else picks_w3(run, a.w3_runs))
        for p in ps:
            write_config(d / f"{p['name']}.json", p["config"])
        write_config(d.parent / f"{prefix(tag)}_index.json", [{k: v for k, v in p.items() if k != "config"} for p in ps])
        print(f"[final] {len(ps)} picks -> {d}")
        for p in ps:
            print(f"   {p['name']:22s} {p['role']:10s} {p['src']}")
    elif a.cmd == "score":
        if not a.gpus:
            raise SystemExit("score needs --gpus")
        score(run, a.gpus, a.repeats, tag=tag)
    elif a.cmd == "w3-summary":
        print(summary_w3(run, tag=tag))
    elif a.cmd == "preview":
        md = preview(run, a.method_runs, a.e4b_run, a.ref_runs)
        if a.out:
            Path(a.out).write_text(md + "\n")
        print(md)
    else:
        from edit_code.extra.gpu_hours import parse_pause
        print(summary(run, tag=tag, no_b5a=a.no_b5a, pauses=[parse_pause(x) for x in a.pause]))


if __name__ == "__main__":
    main()
