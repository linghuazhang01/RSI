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
(distilled, analysis only); b5a_s* (extra/b5a_s*/best_full40.json), b5b_s* (extra/b5b_s*/best.json), b6_s*
(extra/b6_s*/best_gen05.json); e4b / e4c (the ablation runs' generation-1 incumbents).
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
    for i, d in enumerate(method_runs, 1):
        p = Path(d) / "gen_05" / "incumbent.json"
        add(f"n{i}", "method", (rj(p) or {}).get("config"), p)
    for g in (5, 10):
        p = run / f"gen_{g:02d}" / "incumbent.json"
        add(f"orig_gen{g:02d}", "orig", (rj(p) or {}).get("config"), p)
    for p in sorted((X / "configs" / "blind").glob("*.json")):
        add(p.stem, "b4c" if p.stem == "b4c_best" else "blind", rj(p), p)
    p = X / "configs" / "distilled" / "d2_recipe.json"
    add("d2_recipe", "distilled", rj(p), p)
    for kind, fname in (("b5a", "best_full40.json"), ("b5b", "best.json"), ("b6", "best_gen05.json")):
        for d in sorted(X.glob(f"{kind}_s*")):
            p = d / fname if (d / fname).exists() else d / "best.json"
            add(d.name, kind, (rj(p) or {}).get("config"), p)
    for name, d in (("e4b", e4b), ("e4c", e4c)):
        if d:
            p = Path(d) / "gen_01" / "incumbent.json"
            add(name, name, (rj(p) or {}).get("config"), p)
    return out


def load_scores(X: Path, s: str) -> dict:
    """name -> trace -> mean KL over the repeats of set s; and name -> [repeat means]."""
    per, means = {}, {}
    for sp in sorted(X.glob(f"final_{s}_r*/scores.json")):
        for r in (rj(sp) or {}).get("rows", []):
            if r.get("kl") is None or not r.get("records"):
                continue
            means.setdefault(r["cid"], []).append(r["kl"])
            for line in Path(r["records"]).read_text().splitlines():
                if line.strip():
                    x = json.loads(line)
                    per.setdefault(r["cid"], {}).setdefault(f"{x.get('ds')}:{x['id']}", []).append(float(x["kl"]))
    return {n: {t: statistics.mean(v) for t, v in d.items()} for n, d in per.items()}, means


def avg_traces(dicts: list[dict]) -> dict:
    keys = set.intersection(*[set(d) for d in dicts]) if dicts else set()
    return {k: statistics.mean(d[k] for d in dicts) for k in keys}


def summary(run: Path) -> str:
    X = run / "extra"
    idx = rj(X / "configs" / "final_index.json") or []
    role = {p["name"]: p["role"] for p in idx}
    pre = rj(Path(__file__).resolve().parents[2] / "plan" / "prereg" / "paper_a.json") or {}
    delta = float((pre.get("criteria") or {}).get("delta", 0.03))
    md = [f"# Paper A final comparison (delta {delta:.0%}, pre-registered {pre.get('frozen_at', 'NOT FROZEN')})", ""]
    res = {"delta": delta, "sets": {}, "criteria": {}}
    tr, mean = {}, {}
    for s in SETS:
        tr[s], mean[s] = load_scores(X, s)
    names = [p["name"] for p in idx]
    md += ["| pick | role | " + " | ".join(SETS) + " |", "|---|---|" + "---|" * len(SETS)]
    for n in names:
        cells = []
        for s in SETS:
            ks = mean[s].get(n) or []
            cells.append("" if not ks else f"{statistics.mean(ks):.6f}" + (f" ±{statistics.stdev(ks):.6f}"
                                                                            if len(ks) > 1 else ""))
        md.append(f"| {n} | {role.get(n)} | " + " | ".join(cells) + " |")
    md.append("")
    H = tr.get("heldout_math") or {}
    if not H:
        md.append("(no heldout_math scores yet)")
        return "\n".join(md)
    meth = [n for n in names if role.get(n) == "method" and n in H]
    blind = [n for n in names if role.get(n) in ("blind", "b4c") and n in H]

    def mk(n):
        return statistics.mean(H[n].values())
    best_blind = min(blind, key=mk) if blind else None
    seeds = {k: [n for n in names if role.get(n) == k and n in H] for k in ("b5a", "b5b", "b6")}
    pooled = {k: avg_traces([H[n] for n in v]) for k, v in seeds.items() if v}

    def ci(a, b):
        e, lo, hi = boot_rel(H[a] if isinstance(a, str) else a, H[b] if isinstance(b, str) else b)
        return e, lo, hi

    def fmt(t):
        return f"{100 * t[0]:+.2f}% [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]"
    md += ["## S1 (held-out math traces; method run vs reference, relative KL, paired 95% CI)", ""]
    rows, ok = [], {"S1-A": bool(meth), "S1-B": bool(meth), "S1-S": bool(meth), "S1-G": bool(meth and pooled.get("b5b"))}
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
        b_ok = r.get("vs_q0", (0, 0, 1))[2] < 0 and r.get("vs_b4c", (0, 0, 1))[2] <= delta
        a_ok = (best_blind is not None and r["vs_best_blind"][1][2] < 0
                and all(mk(n) < mk(s) for k in ("b5a", "b6") for s in seeds.get(k, [])))
        s_ok = all(r.get(f"vs_{k}_mean", (0, 0, 1))[2] < 0 for k in ("b5a", "b6") if k in pooled) and \
            any(k in pooled for k in ("b5a", "b6"))
        g_ok = r.get("vs_b5b_mean", (0, 0, 1))[2] < 0
        ok["S1-A"] &= a_ok
        ok["S1-B"] &= b_ok
        ok["S1-S"] &= s_ok
        ok["S1-G"] &= g_ok
        rows.append(r)
        md.append(f"- {n}: vs Q_0 {fmt(r['vs_q0']) if 'vs_q0' in r else 'n/a'}; vs B4(c) "
                  f"{fmt(r['vs_b4c']) if 'vs_b4c' in r else 'n/a'}; vs best blind ({best_blind}) "
                  f"{fmt(r['vs_best_blind'][1]) if best_blind else 'n/a'}; "
                  + "; ".join(f"vs {k} seed mean {fmt(r[f'vs_{k}_mean'])}" for k in ("b5a", "b6", "b5b")
                              if f"vs_{k}_mean" in r))
    md += ["", "| criterion | holds |", "|---|---|"] + [f"| {k} | {'yes' if v else 'no'} |" for k, v in ok.items()]
    res["criteria"].update(ok)
    res["s1_rows"] = rows
    # S2
    if meth and "q0" in H:
        drops = {n: mk(n) / mk("q0") - 1 for n in meth}
        spread = (max(mk(n) for n in meth) / min(mk(n) for n in meth) - 1) if len(meth) > 1 else 0.0
        orig = mk("orig_gen05") if "orig_gen05" in H else None
        lo, hi, mu = min(mk(n) for n in meth), max(mk(n) for n in meth), statistics.mean(mk(n) for n in meth)
        orig_ok = orig is not None and (lo <= orig <= hi or abs(orig / mu - 1) <= delta)
        s2 = all(d <= -0.08 for d in drops.values()) and spread <= 0.04 and orig_ok
        res["criteria"]["S2"] = s2
        md += ["", f"S2: drops vs Q_0 {', '.join(f'{n} {100 * d:+.1f}%' for n, d in drops.items())}; spread "
               f"{100 * spread:.1f}%; original prompt gen 5 {orig if orig is None else f'{orig:.6f}'} (N range "
               f"{lo:.6f}-{hi:.6f}) -> {'holds' if s2 else 'fails'}"]
    # S3
    s3 = []
    for s in ("ood_code", "ood_instruction_following"):
        T = tr.get(s) or {}
        if meth and "q0" in T:
            pooled_m = avg_traces([T[n] for n in meth if n in T])
            e, lo, hi = boot_rel(pooled_m, T["q0"])
            s3.append((s, e, lo, hi))
    if s3:
        # Holm over the two sets at alpha 0.05: the 95% CI of the stricter test is approximated by requiring both
        # upper bounds < 0 (conservative), as pre-registered
        holds = all(hi < 0 for _, _, _, hi in s3)
        res["criteria"]["S3"] = holds
        md += ["", "S3 (method runs pooled vs Q_0): " + "; ".join(f"{s} {100 * e:+.2f}% [{100 * lo:+.2f}, "
                                                                  f"{100 * hi:+.2f}]" for s, e, lo, hi in s3)
               + f" -> {'holds' if holds else 'fails'}"]
    # S5
    if "e4b" in H and meth:
        gaps = {n: mk("e4b") / mk(n) - 1 for n in meth}
        s5 = all(g > delta for g in gaps.values())
        res["criteria"]["S5"] = s5
        md += ["", "S5 (E4b vs each method run): " + ", ".join(f"{n} {100 * g:+.1f}%" for n, g in gaps.items())
               + f" -> {'holds' if s5 else 'descriptive only'}"]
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
