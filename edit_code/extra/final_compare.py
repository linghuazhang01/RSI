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


def picks(run: Path, method_runs: list[str], e4b: str | None, e4c: str | None) -> list[dict]:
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
        for d in sorted(X.glob(f"{kind}_s*")):
            p = d / fname
            add(d.name, kind, (rj(p) or {}).get("config"), p)
    for name, d in (("e4b", e4b), ("e4c", e4c)):
        if d:
            p = Path(d) / "gen_01" / "incumbent.json"
            add(name, name, (rj(p) or {}).get("config"), p)
    return out


def load_scores(X: Path, s: str):
    """-> (name -> trace -> mean KL over the repeats of set s, name -> [repeat means], name -> {repeat: trace ids},
    the repeats found for s)."""
    per, means, cover = {}, {}, {}
    sps = sorted(X.glob(f"final_{s}_r*/scores.json"))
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


def summary(run: Path) -> str:
    """The pre-registered criteria on the report sets. 2026-12-05 (F1, judge-03): a criterion whose inputs are not all
    there -- the three N, three seeds of each search baseline it names, every repeat (3) of every config it reads, every
    trace of the set -- is 'not judgeable' (listing what is missing), never 'holds'; S3 is a real Holm correction over
    the two out-of-domain sets (paired-bootstrap p-values); the best blind baseline is picked on heldout_math itself
    (the minimum over the blind configs: conservative for the method)."""
    X = run / "extra"
    idx = rj(X / "configs" / "final_index.json") or []
    role = {p["name"]: p["role"] for p in idx}
    pre = rj(Path(__file__).resolve().parents[2] / "plan" / "prereg" / "paper_a.json") or {}
    delta = float((pre.get("criteria") or {}).get("delta", 0.03))
    md = [f"# Paper A final comparison (delta {delta:.0%}, pre-registered {pre.get('frozen_at', 'NOT FROZEN')})", ""]
    res = {"delta": delta, "sets": {}, "criteria": {}, "status": {}, "missing": {}}
    tr, mean, cover, reps = {}, {}, {}, {}
    for s in SETS:
        tr[s], mean[s], cover[s], reps[s] = load_scores(X, s)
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
    res["criteria"] = {k: (None if v == "not judgeable" else v == "holds") for k, v in st.items()}
    res["s3"] = s3
    (X / "final_summary.json").write_text(json.dumps(res, indent=1, default=str))
    return "\n".join(md)


def score(run: Path, gpus: str, repeats: int) -> None:
    """Every final config served once per repeat on one GPU slot, reading every set of that repeat."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from edit_code.common import write_json, write_jsonl
    from edit_code.extra._ctx import config_files, make_problem, open_run, read_config
    from rsicore.kl import token_kl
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
    for p in config_files([str(X / "configs" / "final")]):
        arts[p.stem] = prob.build(read_config(p), p.stem, check_budget=True)
    lock = threading.Lock()
    for i in range(1, repeats + 1):
        sets = SETS if i == 1 else [s for s in SETS if s != "selection"]
        outd = {s: X / f"final_{s}_r{i}" for s in sets}

        def rec_path(s, cid):     # keyed by the config hash too: a re-picked config under the same name is rescored
            return outd[s] / "evals" / f"{cid}_{arts[cid]['config_hash']}" / "kl.jsonl"

        def one(cid):
            todo = [s for s in sets if not rec_path(s, cid).exists()]
            if not todo:
                return
            art = arts[cid]
            name = f"{rc.run_id}-final-r{i}-{art['config_hash']}"
            t0 = time.time()
            with prob.serve(art, name) as srv:
                for s in todo:
                    r = token_kl(set_dir[s] / "ref.jsonl", [srv.endpoint], name, texts[s], top_k=top_k)
                    recs = [{"id": it["id"], "ds": it["ds"], "kl": round(k, 6), "n_positions": n}
                            for it, k, n in zip(items[s], r["per_text"], r["n_positions"])]
                    rec_path(s, cid).parent.mkdir(parents=True, exist_ok=True)
                    write_jsonl(rec_path(s, cid), recs)
            with lock:
                print(f"[final] r{i} {cid}: {', '.join(todo)} in {time.time() - t0:.0f}s", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, prob.n_slots)) as ex:
            list(ex.map(one, sorted(arts)))
        for s in sets:
            rows = []
            for cid, art in sorted(arts.items()):
                recs = [json.loads(x) for x in rec_path(s, cid).read_text().splitlines() if x.strip()]
                kl = round(statistics.mean(r["kl"] for r in recs), 6) if recs else None
                rows.append({"cid": cid, "kl": kl, "bytes_gib": art["bytes_gib"], "config_hash": art["config_hash"],
                             "linear_avg_bits": art["linear_avg_bits"], "records": str(rec_path(s, cid))})
            write_json(outd[s] / "scores.json", {"kl_set": str(set_dir[s]), "repeat": i, "rows": rows})
        print(f"[final] repeat {i} of {repeats} done ({', '.join(sets)})", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["picks", "score", "summary"])
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--method-runs", nargs="*", default=[])
    ap.add_argument("--e4b-run", default=None)
    ap.add_argument("--e4c-run", default=None)
    a = ap.parse_args(argv)
    run = Path(a.run_dir).resolve()
    if a.cmd == "picks":
        from edit_code.extra._ctx import write_config
        d = run / "extra" / "configs" / "final"
        if d.exists():
            for p in d.glob("*.json"):
                p.unlink()
        ps = picks(run, a.method_runs, a.e4b_run, a.e4c_run)
        for p in ps:
            write_config(d / f"{p['name']}.json", p["config"])
        write_config(d.parent / "final_index.json", [{k: v for k, v in p.items() if k != "config"} for p in ps])
        print(f"[final] {len(ps)} picks -> {d}")
        for p in ps:
            print(f"   {p['name']:22s} {p['role']:10s} {p['src']}")
    elif a.cmd == "score":
        if not a.gpus:
            raise SystemExit("score needs --gpus")
        score(run, a.gpus, a.repeats)
    else:
        print(summary(run))


if __name__ == "__main__":
    main()
