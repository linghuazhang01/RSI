"""CPU-only diagnosis of Paper A runs (2026-12-04, experiment_method/paper-a__FW-01-selfquant iter-01): which levers each
candidate uses, generation by generation. SELECTION SET ONLY: it reads gen_*/evals/<cid>/kl.jsonl and the Q_0 baseline,
never report_kl/ or report_sets/ (the test sets stay unseen until the method is final).

    python -I edit_code/extra/diagnose_levers.py --run main=$R --run N1=<N1 run> --run N2=<N2 run> --max-gen 5 \
        --configs $R/extra/configs/blind --scores $R/extra/blind/scores.json --out $R/extra/diagnose/iter01

Per run and generation: candidates, scored ones, duplicates (config already scored), errors by kind; best / median KL
vs Q_0, the share of scored candidates below Q_0 and the number of distinct configs; per scored candidate the levers B3 encodes:
  - 3-bit MLP: share of all linear parameters in gate_up / down at 3 bit, and the layers that have them;
  - early 3-bit MLP: gate_up / down at 3 bit in the first quarter of the layers;
  - finer groups: share of quantized parameters at g32 and at g64;
  - 8-bit and 2-bit shares.
The first generation where a candidate uses early 3-bit MLP, where >= 10% of parameters sit below g128, and where
one candidate uses both (proposed / scored / incumbent, the three timelines kept apart); the incumbent
after each generation with the same numbers. Extra configs (--configs, e.g. the B3 depth rules) are broken down the same
way, with their selection-set KL from --scores (score_configs.py output) when given.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import action_space, load_lock, load_spec_tables  # noqa: E402
from edit_code.extra.analyze_run import jl, per_trace, rj  # noqa: E402

MLP = ("gate_up", "down")


def levers(config: dict, spec, space: dict) -> dict:
    from edit_code.quant import schema
    norm = schema.normalize({k: v for k, v in config.items() if k != "note"}, spec, space)
    params = {k: sum(m.numel for m in ms) for k, ms in spec.groups().items()}
    tot = sum(params.values())
    L = spec.num_layers
    out = Counter()
    mlp3_layers, early = set(), set()
    for k, s in norm["groups"].items():
        layer, grp = int(k.split(".")[0]), k.split(".", 1)[1]
        b, p = int(s["bits"]), params[k]
        out[f"b{b}"] += p
        if b < 16:
            out["quant"] += p
            out[f"g{s.get('group_size')}"] += p
        if b == 3 and grp in MLP:
            out["mlp3"] += p
            mlp3_layers.add(layer)
            if layer < L // 4:
                early.add(layer)
    q = out["quant"] or 1
    return {"p3": out["b3"] / tot, "p2": out["b2"] / tot, "p8": out["b8"] / tot, "p16": out["b16"] / tot,
            "mlp3": out["mlp3"] / tot, "mlp3_layers": sorted(mlp3_layers), "early_mlp3_layers": sorted(early),
            "g32": out["g32"] / q, "g64": out["g64"] / q, "g128": out["g128"] / q,
            "fine": (out["g32"] + out["g64"]) / q}


def fmt_layers(ls: list[int]) -> str:
    if not ls:
        return "-"
    runs, start, prev = [], ls[0], ls[0]
    for x in ls[1:] + [None]:
        if x is not None and x == prev + 1:
            prev = x
            continue
        runs.append(f"{start}" if start == prev else f"{start}-{prev}")
        if x is not None:
            start = prev = x
    return ",".join(runs)


def analyze(label: str, run: Path, max_gen: int) -> dict:
    lk = load_lock(run)
    space = action_space(lk["paper_cfg"])
    spec, _tables = load_spec_tables(run)
    q0 = per_trace(run / "baseline" / "q0" / "evals" / "q0" / "kl.jsonl")
    q0kl = sum(q0.values()) / len(q0) if q0 else None
    gens = sorted(int(d.name.split("_")[1]) for d in run.glob("gen_[0-9][0-9]")
                  if (d / "candidates.jsonl").exists() and int(d.name.split("_")[1]) <= max_gen)
    seen_hash, rows, inc = {}, [], []
    for g in gens:
        gd = run / f"gen_{g:02d}"
        for c in jl(gd / "candidates.jsonl"):
            art = c.get("artifact") or {}
            tr = per_trace(gd / "evals" / c["cid"] / "kl.jsonl")
            kl = sum(tr.values()) / len(tr) if tr else None
            h = art.get("config_hash")
            if kl is not None:
                status = "scored"
                if h:
                    seen_hash.setdefault(h, c["cid"])
            elif c.get("error"):
                status = "error: " + str(c["error"]).strip().splitlines()[0][:60]
            elif not art.get("config"):
                status = "no config"
            elif h and h in seen_hash:
                status = "duplicate"
            else:
                status = "not scored"
            r = {"gen": g, "cid": c["cid"], "status": status, "kl": kl, "hash": h,
                 "rel_q0": (kl / q0kl - 1) if (kl is not None and q0kl) else None, "note": (art.get("note") or "")[:300]}
            if art.get("config"):
                try:
                    r.update(levers(art["config"], spec, space))
                except Exception as e:           # a config the schema rejects is reported, not fatal
                    r["lever_error"] = str(e)[:80]
            rows.append(r)
        ic = rj(gd / "incumbent.json", {}) or {}
        inc.append({"gen": g, "cid": ic.get("cid"), "kl": ic.get("kl")})
    by_cid = {r["cid"]: r for r in rows}
    gen_rows = []
    for g in gens:
        rs = [r for r in rows if r["gen"] == g]
        sc = [r for r in rs if r["status"] == "scored" and r.get("mlp3") is not None]
        rel = sorted(r["rel_q0"] for r in sc if r["rel_q0"] is not None)
        gen_rows.append({
            "gen": g, "n": len(rs), "scored": len(sc),
            "status": dict(Counter(r["status"] for r in rs if r["status"] != "scored")),
            "best_rel": rel[0] if rel else None, "median_rel": statistics.median(rel) if rel else None,
            "below_q0": sum(1 for x in rel if x < 0), "with_mlp3": sum(1 for r in sc if r["mlp3"] > 0),
            "with_early_mlp3": sum(1 for r in sc if r["early_mlp3_layers"]),
            "mean_fine": statistics.mean(r["fine"] for r in sc) if sc else None,
            "with_8bit": sum(1 for r in sc if r["p8"] > 0), "with_2bit": sum(1 for r in sc if r["p2"] > 0),
            "unique_configs": len({r["hash"] for r in rs if r.get("hash")})})
    first_early = next((r["gen"] for r in rows if r.get("early_mlp3_layers")), None)
    first_fine = next((r["gen"] for r in rows if (r.get("fine") or 0) >= 0.10), None)

    def both(r):                      # one candidate using both levers B3 encodes
        return bool(r.get("early_mlp3_layers")) and (r.get("fine") or 0) >= 0.10
    inc_cids = {i["cid"] for i in inc}
    first_both = {"proposed": next((r["gen"] for r in rows if both(r)), None),
                  "scored": next((r["gen"] for r in rows if both(r) and r["status"] == "scored"), None),
                  "incumbent": next((r["gen"] for r in rows if both(r) and r["cid"] in inc_cids), None)}
    for i in inc:
        r = by_cid.get(i["cid"]) or {}
        i.update({k: r.get(k) for k in ("rel_q0", "p3", "mlp3", "mlp3_layers", "early_mlp3_layers", "g32", "g64", "fine",
                                         "p8", "note")})
        if i["kl"] is not None and q0kl and i.get("rel_q0") is None:
            i["rel_q0"] = i["kl"] / q0kl - 1
    return {"label": label, "run": str(run), "q0_kl": q0kl, "gens": gen_rows, "incumbents": inc,
            "first_gen_early_mlp3": first_early, "first_gen_fine_ge_10pct": first_fine,
            "first_gen_both_levers": first_both, "candidates": rows}


def extra_configs(dirs: list[Path], scores: list[Path], ref_run: Path, q0kl: float | None) -> list[dict]:
    lk = load_lock(ref_run)
    space = action_space(lk["paper_cfg"])
    spec, _ = load_spec_tables(ref_run)
    kl = {}
    for s in scores:
        d = json.loads(s.read_text())
        for r in d.get("rows", []):
            kl[r["cid"]] = r.get("kl")
    out = []
    for d in dirs:
        for p in sorted(d.glob("*.json")):
            cfg = json.loads(p.read_text())
            r = {"cid": p.stem, "file": str(p), "kl": kl.get(p.stem)}
            r["rel_q0"] = (r["kl"] / q0kl - 1) if (r["kl"] is not None and q0kl) else None
            try:
                r.update(levers(cfg, spec, space))
            except Exception as e:
                r["lever_error"] = str(e)[:80]
            out.append(r)
    return out


def pct(x, digits=1):
    return "-" if x is None else f"{100 * x:+.{digits}f}%"


def share(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="LABEL=RUN_DIR (repeat)")
    ap.add_argument("--max-gen", type=int, default=5, help="compare runs up to this generation (default 5)")
    ap.add_argument("--configs", action="append", default=[], help="directory of extra config JSONs (repeat)")
    ap.add_argument("--scores", action="append", default=[], help="score_configs.py scores.json for --configs")
    ap.add_argument("--out", required=True, help="output prefix directory")
    a = ap.parse_args(argv)
    runs = []
    for s in a.run:
        label, _, path = s.partition("=")
        runs.append(analyze(label, Path(path).resolve(), a.max_gen))
    q0kl = runs[0]["q0_kl"]
    extras = extra_configs([Path(d) for d in a.configs], [Path(s) for s in a.scores], Path(runs[0]["run"]), q0kl) \
        if a.configs else []
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "levers.json").write_text(json.dumps({"runs": runs, "extra_configs": extras}, indent=1))

    md = ["# Levers by generation (selection set only)", "",
          f"Runs compared up to generation {a.max_gen}. KL vs Q_0 is relative to each run's own Q_0 "
          f"(first run: {q0kl}). 'early' = first quarter of the layers.", ""]
    for r in runs:
        md += [f"## {r['label']}: {r['run']}", "",
               f"First generation with an early 3-bit MLP candidate: {r['first_gen_early_mlp3']}; with >= 10% of "
               f"quantized parameters below g128: {r['first_gen_fine_ge_10pct']}. The same candidate with both "
               f"(early 3-bit MLP and >= 10% below g128): first proposed in generation "
               f"{r['first_gen_both_levers']['proposed']}, first scored {r['first_gen_both_levers']['scored']}, "
               f"first incumbent {r['first_gen_both_levers']['incumbent']}.", "",
               "| gen | cand | unique | scored | not scored | best vs Q0 | median vs Q0 | below Q0 | 3-bit MLP "
               "| early 3-bit MLP | mean g32+g64 | 8-bit | 2-bit |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in r["gens"]:
            ns = ", ".join(f"{k} {v}" for k, v in g["status"].items()) or "-"
            md.append(f"| {g['gen']} | {g['n']} | {g['unique_configs']} | {g['scored']} | {ns} | {pct(g['best_rel'])} "
                      f"| {pct(g['median_rel'])} | {g['below_q0']} | {g['with_mlp3']} | {g['with_early_mlp3']} "
                      f"| {share(g['mean_fine'])} | {g['with_8bit']} | {g['with_2bit']} |")
        md += ["", "Incumbent after each generation:", "",
               "| gen | cid | vs Q0 | 3-bit share | 3-bit MLP layers | g32 | g64 | 8-bit | note |",
               "|---|---|---|---|---|---|---|---|---|"]
        for i in r["incumbents"]:
            note = (i.get("note") or "").replace("|", "/").replace("\n", " ")[:160]
            md.append(f"| {i['gen']} | {i['cid']} | {pct(i.get('rel_q0'), 2)} | {share(i.get('p3'))} "
                      f"| {fmt_layers(i.get('mlp3_layers') or [])} | {share(i.get('g32'))} | {share(i.get('g64'))} "
                      f"| {share(i.get('p8'))} | {note} |")
        md.append("")
    if extras:
        md += ["## Extra configs", "", "| config | KL | vs Q0 | 3-bit share | 3-bit MLP layers | g32 | g64 | 8-bit |",
               "|---|---|---|---|---|---|---|---|"]
        for e in sorted(extras, key=lambda e: (e["kl"] is None, e["kl"] or 0)):
            md.append(f"| {e['cid']} | {e['kl'] if e['kl'] is not None else '-'} | {pct(e['rel_q0'], 2)} "
                      f"| {share(e.get('p3'))} | {fmt_layers(e.get('mlp3_layers') or [])} | {share(e.get('g32'))} "
                      f"| {share(e.get('g64'))} | {share(e.get('p8'))} |")
        md.append("")
    (out / "levers.md").write_text("\n".join(md))
    print(f"[diagnose_levers] wrote {out / 'levers.md'} and levers.json")


if __name__ == "__main__":
    main()
