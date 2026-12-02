"""Why a re-scored KL differs from the run's recorded one (2026-12-02: E1 re-scored the final incumbent at +0.25%
while Q_0 matched exactly). Three checks, each one rules a cause in or out:

  1. config: the recorded config normalized by today's code gives the hash recorded in the run (else the re-score
     was of a different config, e.g. a schema change since the run)
  2. per-trace KL: recorded vs re-scored, trace by trace, for every config scored more than once (Q_0, the final
     incumbent, solver_default in E1 and as the start of the E2 searches, Q_0 as the start of the Q_0-start
     searches): which configs move, by how much, on how many traces
  3. weights (GPU 0 of --gpus, a few minutes; --no-export skips it): a fresh export of the final incumbent vs the
     run's own checkpoint gen_XX/model, tensor by tensor (else the layer cache / export is not reproducible)

Plus the selection context: how many of the run's candidates scored within the measured noise of the final pick
(a pick that is the lowest of many near-tied, noisily measured candidates is biased low: the winner's curse).

    python -I edit_code/extra/repro_check.py --run-dir experiment_records/<run> --gpus 0,1,2,3,4,5,6,7
-> <run>/extra/repro/report.md (+ report.json)
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import action_space, load_lock, load_spec_tables  # noqa: E402


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def rj(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def per_trace(p: Path) -> dict[str, float]:
    return {f"{r.get('ds')}:{r['id']}": float(r["kl"]) for r in jl(p)}


def mean(d: dict) -> float | None:
    return sum(d.values()) / len(d) if d else None


def compare(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> dict | None:
    """b against a, paired over the common traces: relative change of the mean with a bootstrap 95% CI, and how many
    traces changed (KL is stored with 6 decimals, so 'changed' means a difference in the stored value)."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    xa, xb = [a[k] for k in keys], [b[k] for k in keys]
    d = [y - x for x, y in zip(xa, xb)]
    rng = random.Random(seed)
    m, sa = len(keys), sum(xa)
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(m) for _ in range(m)]
        s = sum(xa[i] for i in idx)
        boots.append(sum(xb[i] for i in idx) / s - 1 if s > 0 else 0.0)
    boots.sort()
    changed = [x for x in d if abs(x) > 5e-7]
    return {"n": m, "mean_a": sa / m, "mean_b": sum(xb) / m, "rel": sum(xb) / sa - 1 if sa else None,
            "ci": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
            "n_changed": len(changed), "mean_abs_diff": sum(abs(x) for x in d) / m,
            "max_abs_diff": max(abs(x) for x in d),
            "rel_abs_per_trace": (sum(abs(x) for x in d) / m) / (sa / m) if sa else None}


def _has_export(d: Path) -> bool:
    from edit_code.quant.export import read_marker
    return bool(read_marker(d)) and any(d.glob("*.safetensors"))


def compare_weights(a: Path, b: Path) -> dict:
    """Tensor-by-tensor comparison of two checkpoints' *.safetensors (CPU)."""
    import torch
    from safetensors import safe_open

    def index(d: Path) -> dict[str, Path]:
        out = {}
        for f in sorted(d.glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as h:
                for k in h.keys():
                    out[k] = f
        return out
    ia, ib = index(a), index(b)
    only_a, only_b = sorted(set(ia) - set(ib)), sorted(set(ib) - set(ia))
    diff, n = [], 0
    handles: dict[Path, object] = {}

    def get(f: Path, k: str):
        if f not in handles:
            handles[f] = safe_open(str(f), framework="pt")
        return handles[f].get_tensor(k)
    for k in sorted(set(ia) & set(ib)):
        n += 1
        ta, tb = get(ia[k], k), get(ib[k], k)
        if ta.shape != tb.shape or ta.dtype != tb.dtype or not torch.equal(ta, tb):
            mx = None
            if ta.shape == tb.shape and ta.is_floating_point():
                mx = float((ta.float() - tb.float()).abs().max())
            diff.append({"key": k, "shape": [list(ta.shape), list(tb.shape)], "dtype": [str(ta.dtype), str(tb.dtype)],
                         "max_abs": mx})
    return {"n_common": n, "only_run": only_a[:20], "only_fresh": only_b[:20], "n_only_run": len(only_a),
            "n_only_fresh": len(only_b), "n_differ": len(diff), "differ": diff[:30]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpus", default=None, help="GPUs of the run (the export uses the first candidate slot)")
    ap.add_argument("--no-export", action="store_true", help="skip check 3 (no GPU)")
    ap.add_argument("--keep-export", action="store_true", help="keep the fresh export (default: removed, ~18 GB)")
    a = ap.parse_args(argv)

    from edit_code.common import config_hash
    from edit_code.quant import schema
    run = Path(a.run_dir).resolve()
    X = run / "extra"
    out = X / "repro"
    out.mkdir(parents=True, exist_ok=True)
    lk = load_lock(run)
    cfg = lk["paper_cfg"]
    space = action_space(cfg)
    spec, _ = load_spec_tables(run)
    rep: dict = {"run": str(run)}
    md = [f"# Reproducibility check of {run.name}", ""]

    # the final incumbent (the last generation's incumbent.json)
    inc = None
    for d in sorted(run.glob("gen_[0-9][0-9]")):
        r = rj(d / "incumbent.json")
        if r and r.get("config"):
            inc = r
    if inc is None:
        raise SystemExit("no gen_*/incumbent.json with a config")
    inc_dir = run / f"gen_{int(inc['gen']):02d}"
    q0rec = rj(run / "baseline" / "q0" / "record.json", {}) or {}

    # ---------------------------------------------------------------- 1. config hash
    md += ["## 1. Config: today's normalization vs the run's recorded hash", ""]
    rows1 = []
    for name, rec in (("Q_0", q0rec), (f"final ({inc['cid']}, gen {inc['gen']})", inc)):
        if not rec.get("config"):
            continue
        h = config_hash(schema.normalize(rec["config"], spec, space))
        rows1.append({"config": name, "recorded": rec.get("config_hash"), "today": h,
                      "same": h == rec.get("config_hash")})
    e1 = {r["cid"]: r for r in (rj(X / "e1_main" / "scores.json", {}) or {}).get("rows", [])}
    for cid, rec in (("uniform_gptq_w4g128", q0rec), ("run_final", inc)):
        if cid in e1:
            rows1.append({"config": f"E1 row {cid}", "recorded": rec.get("config_hash"),
                          "today": e1[cid].get("config_hash"), "same": e1[cid].get("config_hash") == rec.get("config_hash")})
    md += ["| config | recorded hash | hash now | same |", "|---|---|---|---|"]
    md += [f"| {r['config']} | {r['recorded']} | {r['today']} | {'yes' if r['same'] else '**NO**'} |" for r in rows1]
    md.append("")
    rep["config"] = rows1
    hash_ok = all(r["same"] for r in rows1)

    # ---------------------------------------------------------------- 2. per-trace KL of repeated scorings
    q0_run = run / "baseline" / "q0" / "evals" / "q0" / "kl.jsonl"
    fin_run = inc_dir / "evals" / inc["cid"] / "kl.jsonl"
    groups = {
        "Q_0 (uniform W4 g128 GPTQ)": [("run (gen 0)", q0_run), ("E1", X / "e1_main/evals/uniform_gptq_w4g128/kl.jsonl")]
        + [(f"{n} start", X / n / "evals/g00_start/kl.jsonl") for n in ("e2_evo_q0_s0", "e2_toolrand_q0_s0")],
        f"final incumbent ({inc['cid']})": [("run", fin_run), ("E1", X / "e1_main/evals/run_final/kl.jsonl")],
        "solver_default": [("E1", X / "e1_main/evals/solver_default/kl.jsonl")]
        + [(f"{n} start", X / n / "evals/g00_start/kl.jsonl") for n in ("e2_evo_s0", "e2_toolrand_s0")],
    }
    md += ["## 2. The same config scored more than once (per-trace, paired against the first scoring)", "",
           "changed = traces whose stored KL differs; |d|/KL = mean absolute per-trace difference relative to the "
           "mean KL.", "",
           "| config | scoring | KL | vs first | 95% CI | changed traces | |d|/KL |", "|---|---|---|---|---|---|---|"]
    rep["repeats"] = {}
    spreads = {}
    for gname, items in groups.items():
        got = [(lab, per_trace(p)) for lab, p in items if p.exists()]
        got = [(lab, t) for lab, t in got if t]
        if len(got) < 2:
            continue
        first_lab, first = got[0]
        rows = [{"scoring": first_lab, "kl": mean(first)}]
        md.append(f"| {gname} | {first_lab} | {mean(first):.6f} | | | | |")
        for lab, t in got[1:]:
            c = compare(first, t)
            rows.append(dict(c, scoring=lab, kl=mean(t)))
            md.append(f"| | {lab} | {mean(t):.6f} | {100 * c['rel']:+.3f}% | [{100 * c['ci'][0]:+.3f}%, "
                      f"{100 * c['ci'][1]:+.3f}%] | {c['n_changed']}/{c['n']} | {100 * c['rel_abs_per_trace']:.2f}% |")
        ks = [r["kl"] for r in rows]
        spreads[gname] = (max(ks) - min(ks)) / statistics.mean(ks)
        rep["repeats"][gname] = rows
    md.append("")
    if spreads:
        md.append("Spread (max - min) / mean of the repeated scorings: "
                  + "; ".join(f"{g}: {100 * s:.3f}%" for g, s in spreads.items()))
        md.append("")
    rep["spreads"] = spreads

    # ---------------------------------------------------------------- 3. weights
    w = None
    run_ckpt = inc_dir / "model"
    if a.no_export:
        md += ["## 3. Weights", "", "skipped (--no-export)", ""]
    elif lk.get("mock"):
        md += ["## 3. Weights", "", "skipped (mock run: no checkpoints)", ""]
    elif not _has_export(run_ckpt):
        md += ["## 3. Weights", "", f"skipped: the run's checkpoint {run_ckpt} is not there", ""]
    else:
        from edit_code.extra._ctx import make_problem, open_run
        from rsicore.servers import install_exit_handlers
        install_exit_handlers()
        rc, pcfg = open_run(run, a.gpus)
        prob = make_problem(rc, pcfg, "repro", log=print)
        art = prob.build(inc["config"], "final")
        dst = out / f"fresh_{art['config_hash']}"
        if dst.exists():
            shutil.rmtree(dst)
        prob.materialize(art, dst=dst, slot=0)
        w = compare_weights(run_ckpt, dst)
        w["run_checkpoint"], w["fresh_export"] = str(run_ckpt), str(dst)
        if not a.keep_export:
            shutil.rmtree(dst, ignore_errors=True)
        md += ["## 3. Weights: a fresh export of the final incumbent vs the run's checkpoint", "",
               f"{run_ckpt} vs a fresh export from the same layer cache: {w['n_common']} common tensors, "
               f"{w['n_differ']} differ, {w['n_only_run']} only in the run's, {w['n_only_fresh']} only in the fresh one.",
               ""]
        for x in w["differ"][:10]:
            md.append(f"- {x['key']}: shapes {x['shape']}, dtypes {x['dtype']}, max |diff| {x['max_abs']}")
        md.append("")
    rep["weights"] = w

    # ---------------------------------------------------------------- selection context
    cands = []
    for d in sorted(run.glob("gen_[0-9][0-9]")):
        for e in sorted((d / "evals").glob("*/kl.jsonl")):
            t = per_trace(e)
            if t:
                cands.append((mean(t), e.parent.name))
    cands.sort()
    fin_kl = mean(per_trace(fin_run)) if fin_run.exists() else inc.get("kl")
    noise = spreads.get(f"final incumbent ({inc['cid']})")
    band = max(noise or 0.0, 0.003)
    near = [(k, c) for k, c in cands if fin_kl and k <= fin_kl * (1 + band)]
    md += ["## Selection context", "",
           f"The run scored {len(cands)} candidates. Within {100 * band:.2f}% of the final pick's recorded KL "
           f"{fin_kl:.6f} (the larger of the measured re-scoring spread and 0.3%): {len(near)}: "
           + ", ".join(f"{c} {k:.6f}" for k, c in near[:12]) + ".", ""]
    rep["near_ties"] = [{"cid": c, "kl": k} for k, c in near]

    # ---------------------------------------------------------------- verdict
    q0s = spreads.get("Q_0 (uniform W4 g128 GPTQ)")
    sds = spreads.get("solver_default")
    md += ["## Verdict", ""]
    if not hash_ok:
        v = ("CONFIG CHANGED: today's code normalizes a recorded config to a different hash, so the re-score is of a "
             "different config. Find the schema change since the run before using any re-scored number.")
    elif spreads and max(spreads.values()) == 0 and (w is None or w["n_differ"] == 0):
        v = "NO DIFFERENCE: every config scored more than once got the same KL."
    elif w is not None and w["n_differ"] + w["n_only_run"] + w["n_only_fresh"] > 0:
        v = ("WEIGHTS DIFFER: the same config exports to different tensors than the run's checkpoint (layer cache or "
             "export not reproducible). Score the run's own checkpoints, not fresh exports.")
    else:
        v = ("SAME CONFIG" + (", SAME WEIGHTS" if w is not None else " (weights not checked)") +
             ": the difference comes from the KL measurement itself (vLLM / kernel numerics). "
             + (f"Q_0 repeats spread {100 * q0s:.3f}%. " if q0s is not None else "")
             + (f"solver_default repeats spread {100 * sds:.3f}%. " if sds is not None else "")
             + f"The final pick is the lowest of {len(near)} candidates within that band, so its recorded KL is biased "
               "low (winner's curse). Report every method's final pick re-scored in fresh evaluations "
               "(run_rescore.sh), not the recorded KL of the search that picked it.")
    md += [v, ""]
    rep["verdict"] = v
    (out / "report.md").write_text("\n".join(md))
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
