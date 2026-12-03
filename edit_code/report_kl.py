"""Report KL sets (2026-12-03): the KL of a quantized model to M_0 on trace sets that are NEVER used for selection.

A report set is a directory run_dir/report_sets/<name>/ with traces.json (M_0's own answers, one per item) and
ref.jsonl (M_0's top-k logprobs on them), written by edit_code/extra/heldout_traces.py:
  heldout_math                 new items of the run's own pool (in-domain, disjoint from the KL set and calibration)
  ood_code                     simple_code_pool (TACO-verified)
  ood_instruction_following    simple_instruction_following_pool (RLVR-IFEval)

With `report.kl_sets: [names]` in the run config, every generation scores its incumbent on each set after the
generation is decided (run.Runner.report_incumbent), and Q_0 once. The scores go to run_dir/report_kl/ (never into
gen_XX/, the archive or any tool), so the editor never sees them; they only report. The score is the same quantity as
the selection KL (rsicore.kl.token_kl: per-trace mean over the answer positions, then the mean over the traces).
edit_code/extra/report_run.py writes the same files for a finished run.
"""
from __future__ import annotations

from pathlib import Path

from .common import read_json, write_json, write_jsonl

SETS_DIR = "report_sets"
OUT_DIR = "report_kl"


def report_sets(run_dir, cfg: dict) -> list[tuple[str, Path]]:
    """[(name, dir)] of the configured report sets (report.kl_sets; empty = no report)."""
    names = list(((cfg.get("report") or {}).get("kl_sets")) or [])
    return [(n, Path(run_dir) / SETS_DIR / n) for n in names]


def missing_sets(sets: list[tuple[str, Path]]) -> list[str]:
    return [n for n, d in sets if not ((d / "traces.json").exists() and (d / "ref.jsonl").exists())]


def check_sets(sets: list[tuple[str, Path]]) -> None:
    miss = missing_sets(sets)
    if miss:
        raise RuntimeError(f"report.kl_sets: {miss} have no traces.json / ref.jsonl under {SETS_DIR}/; write them first "
                           "with edit_code/extra/heldout_traces.py (see its doc), or drop them from report.kl_sets")


def score_sets(prob, art: dict, name: str, sets: list[tuple[str, Path]], out_dir: Path, top_k: int = 20) -> dict:
    """Serve `art` once on every free candidate slot and read every report set: {set: {kl, token_mean_kl, n_traces,
    n_tokens, records}}. Per-trace records go to out_dir/<set>.jsonl."""
    from rsicore.kl import token_kl
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    with prob.serve_all(art, name) as srvs:
        eps = [s.endpoint for s in srvs]
        for sname, sdir in sets:
            items = list((read_json(sdir / "traces.json") or {}).get("items") or [])
            r = token_kl(sdir / "ref.jsonl", eps, name, [it["text"] for it in items], top_k=int(top_k))
            recs = [{"id": it["id"], "ds": it["ds"], "kl": round(k, 6), "n_positions": n}
                    for it, k, n in zip(items, r["per_text"], r["n_positions"])]
            write_jsonl(out_dir / f"{sname}.jsonl", recs)
            res[sname] = {"kl": round(float(r["mean"]), 6), "token_mean_kl": round(float(r["token_mean"]), 6),
                          "n_traces": r["n_texts"], "n_tokens": r["n_tokens"], "records": str(out_dir / f"{sname}.jsonl")}
    return res


def write_record(run_dir, key: str, rec: dict) -> Path:
    """run_dir/report_kl/<key>.json (key: q0, gen_01, ...) and the summary table report_kl/summary.json."""
    d = Path(run_dir) / OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / f"{key}.json", rec)
    summ = read_json(d / "summary.json", None) or {}
    summ[key] = {"cid": rec.get("cid"), "gen": rec.get("gen"), "config_hash": rec.get("config_hash"),
                 "selection_kl": rec.get("selection_kl"), **{s: v.get("kl") for s, v in (rec.get("sets") or {}).items()}}
    write_json(d / "summary.json", dict(sorted(summ.items(), key=lambda kv: (kv[0] != "q0", kv[0]))))
    return d / f"{key}.json"


def read_record(run_dir, key: str) -> dict | None:
    return read_json(Path(run_dir) / OUT_DIR / f"{key}.json", None)
