"""AIME 2024 + AIME 2025 reporting benchmark of a finished math chain (2026-12-12; REPORTING ONLY).

Run once after the final evaluation (`cli.py bench`, scripts/rse/rchain_bench.sh). Every model of the final
comparison answers every AIME24 and AIME25 problem (30 + 30) with 16 samples at the chain's 32,768-token cap and
decoding (rse.config.DECODING, thinking on, the strict math grader rse.grading as in every chain stage), all models in
ONE concurrent scoring stage (rse.i2.score.run: interleaved scheduling across the adapters served on each replica):

    M_0 (zero adapter), M_final, the selection-matched control R_sel, the path-matched R_final (the final's saved
    stacked adapters on M_0, final/adapters), the recipe baseline BL_SD_t02 when the final scored it, and (switch
    RSE_RCHAIN_BENCH_GENS=on) M_g01, M_g02, ... = M_0 + the accepted edits of generations <= g for every accepted
    generation before the last one (a per-generation curve; the last one is M_final).

Seeds: blocks BENCH_BLOCKS [10..17] (16 samples, block n = 2), a range no chain stage uses (chain stages use 0-9);
every model gets the same seeds (paired by problem and sample index).

Readouts (bench.json, report.md) per benchmark and pooled (60): avg@16 (mean per-sample accuracy), pass@16 (share of
problems with at least one correct sample), truncation rate, mean generated tokens; paired by-problem bootstrap 95%
intervals (BENCH_IDX_SEED) of the differences of avg@16 and pass@16 to M_0 and to R_sel.

Reporting only: no editor, probe, notes, gate or selection step ever loads the benchmark role 'rchain_bench:aime'
(rse.rchain.roles refuses the bench role outside a bench run dir; the editor's access guard forbids the AIME ids and
the id pattern aime2[45]/<n>; cards / notes scans refuse them). The chain lock carries 'rchain_bench' {reporting_only,
ids sha256} once the bench ran. Disjointness: the AIME ids and their normalised problem texts are checked against the
screen, every gate fold and the final fold (refused on any overlap). The strict accept / reject claim of the chain
rests on the 300-item final fold G_final, never on these 2 x 30 problems.

Items: data/splits/aime2X_eval/pool.json (ids) + data/processed/aime2X_eval.jsonl (rows), built by the repository's data
pipeline (data/scripts/normalize.py --only aime_amc; data/scripts/make_splits.py); exported once (CPU) to
<items dir>/heldout/rchain_bench_aime.jsonl with rchain_bench_manifest.json (sha256 of the rows, of the ids and of
BUILD.json); refused with the build command when absent. Mock (RSE_MOCK=1) without the files: synthetic ids.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from rse.b32 import common as CM
from rse.rchain import config as K

BENCHES = ("aime24", "aime25")
ROLE = "rchain_bench:aime"
N_SAMPLES = 16
BENCH_BLOCKS = list(range(10, 18))
BENCH_IDX_SEED = 9032
ITERATION = "rchain_bench"
GENS_ENV = "RSE_RCHAIN_BENCH_GENS"
ITEMS_FILE = "heldout/rchain_bench_aime.jsonl"
ITEMS_MANIFEST = "rchain_bench_manifest.json"
LABEL = "rchain_bench_aime"
AIME_ID = re.compile(r"aime2[45]/\d+")
BUILD_HINT = ("build them with the repository's data pipeline: eval/.venv/bin/python -I data/scripts/normalize.py "
              "--only aime_amc && eval/.venv/bin/python -I data/scripts/make_splits.py")


def _repo() -> Path:
    from rse import config as C
    return Path(C.REPO)


def split_dir(b: str) -> Path:
    return _repo() / "data" / "splits" / f"{b}_eval"


def processed_file(b: str) -> Path:
    return _repo() / "data" / "processed" / f"{b}_eval.jsonl"


def _mock() -> bool:
    return os.environ.get("RSE_MOCK") == "1"


def bench_ids(mock: bool | None = None) -> dict:
    """{bench: sorted ids} from data/splits/<b>_eval/pool.json (30 each; BUILD.json n checked)."""
    mock = _mock() if mock is None else mock
    out = {}
    for b in BENCHES:
        pj, bj = split_dir(b) / "pool.json", split_dir(b) / "BUILD.json"
        if not pj.exists() or not bj.exists():
            if mock:
                out[b] = [f"{b}/{60 + i}" for i in range(30)]
                continue
            raise SystemExit(f"rse.rchain bench: {pj} / {bj} missing: {BUILD_HINT}")
        ids = sorted(json.loads(pj.read_text()))
        n = int(json.loads(bj.read_text()).get("n", -1))
        if len(ids) != n or len(ids) != 30 or not all(str(i).startswith(f"{b}/") for i in ids):
            raise SystemExit(f"rse.rchain bench: {pj} holds {len(ids)} ids (BUILD n {n}; 30 {b}/<n> ids expected)")
        out[b] = ids
    return out


def all_ids(mock: bool | None = None) -> list:
    d = bench_ids(mock)
    return sorted(i for b in BENCHES for i in d[b])


def role() -> dict:
    ids = all_ids()
    return {"role": ROLE, "ids": ids, "sha256": CM.sha_ids(ids), "n": len(ids)}


# ---------------------------------------------------------------- items
def export_items(items_dir: Path | None = None) -> dict:
    from rse import items as IT
    d = Path(items_dir) if items_dir is not None else IT.items_dir()
    if IT.inside_data_tree(d):
        raise SystemExit(f"rse.rchain bench: refusing to write {d} inside data/")
    ids = bench_ids(False)
    rows, src = {}, {}
    for b in BENCHES:
        pf = processed_file(b)
        if not pf.exists():
            raise SystemExit(f"rse.rchain bench: {pf} missing: {BUILD_HINT}")
        want = set(ids[b])
        for line in pf.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("id") in want:
                    rows[r["id"]] = r
        miss = sorted(want - set(rows))
        if miss:
            raise SystemExit(f"rse.rchain bench: {len(miss)} {b} ids have no row in {pf} (e.g. {miss[0]})")
        src[b] = {"processed_sha256": CM.sha_file(pf), "build_sha256": CM.sha_file(split_dir(b) / "BUILD.json")}
    for i, r in rows.items():
        if not r.get("prompt") or r.get("reference") in (None, ""):
            raise SystemExit(f"rse.rchain bench: row {i} has no prompt / reference")
    p = d / ITEMS_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    IT._write(p, "".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in sorted(rows)))
    rec = {"file": ITEMS_FILE, "sha256": IT._sha_file(p), "n": len(rows), "ids_sha256": CM.sha_ids(sorted(rows)),
           "sources": src}
    IT._write(d / ITEMS_MANIFEST, json.dumps(rec, indent=1))
    return rec


def verify_items(items_dir: Path | None = None, export: bool = True) -> dict:
    from rse import items as IT
    d = Path(items_dir) if items_dir is not None else IT.items_dir()
    mp = d / ITEMS_MANIFEST
    if not mp.exists():
        if not export:
            raise SystemExit(f"rse.rchain bench: {mp} missing")
        export_items(d)
    rec = json.loads(mp.read_text())
    p = d / rec["file"]
    if not p.exists() or IT._sha_file(p) != rec["sha256"] or rec["ids_sha256"] != CM.sha_ids(all_ids(False)):
        raise SystemExit(f"rse.rchain bench: {p} changed after its export or is not of the current AIME splits")
    return rec


def load_items(role_name: str, items_dir: Path | None = None) -> dict:
    """{id: row with 'messages'} of the bench role (the math template of every chain stage)."""
    from rse import items as IT
    if role_name != ROLE:
        raise SystemExit(f"rse.rchain bench: unknown role {role_name!r}")
    rec = verify_items(items_dir)
    d = Path(items_dir) if items_dir is not None else IT.items_dir()
    from fw01.gen import math_template
    tpl = math_template()
    out = {}
    for x in (d / rec["file"]).read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            if not r.get("messages"):
                r["messages"] = [{"role": "user", "content": tpl.format(problem=r["prompt"])}]
            out[r["id"]] = r
    return out


# ---------------------------------------------------------------- disjointness / leak checks
def norm_text(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(t or "").lower())


def chain_role_ids(domain: str = "math") -> dict:
    from rse.rchain import roles as RR
    out = {"screen": RR.screen(domain)["ids"], "final": RR.final(domain)["ids"]}
    for k in range(1, RR.n_folds(domain) + 1):
        out[f"G_{k}"] = RR.fold(domain, k)["ids"]
    return out


def check_disjoint(mock: bool, texts: dict | None = None, role_texts: dict | None = None) -> dict:
    """Refuse AIME ids / normalised problem texts that meet the screen, a gate fold or the final fold. texts: {id:
    prompt} of the bench (real: the exported rows); role_texts: {role: {id: prompt}} (real: the chain's item rows;
    tests inject)."""
    ids = set(all_ids(mock))
    roles = chain_role_ids("math")
    bad = {r: sorted(ids & set(v)) for r, v in roles.items() if ids & set(v)}
    if bad:
        raise SystemExit(f"rse.rchain bench: AIME ids in chain roles {bad}: refused")
    n_text = None
    if texts is None and not mock:
        texts = {i: r["prompt"] for i, r in load_items(ROLE).items()}
    if role_texts is None and not mock:
        from rse.i2 import sets2 as S2
        from rse.rchain import folds as F
        role_texts = {"screen": {i: r.get("prompt") for i, r in S2.load_items("E_a").items()
                                 if i in set(roles["screen"])}}
        for r in roles:
            if r != "screen":
                nm = F.FINAL_NAME if r == "final" else r
                role_texts[r] = {i: x.get("prompt") for i, x in F.load_items(f"{F.ROLE_PREFIX}{nm}").items()}
    if texts and role_texts:
        bt = {norm_text(t): i for i, t in texts.items() if norm_text(t)}
        hits = {}
        for r, d in role_texts.items():
            h = sorted({bt[norm_text(t)] for t in d.values() if norm_text(t) in bt})
            if h:
                hits[r] = h
        if hits:
            raise SystemExit(f"rse.rchain bench: AIME problem texts appear in chain roles {hits}: refused")
        n_text = len(bt)
    return {"ids_checked": len(ids), "roles": {r: len(v) for r, v in roles.items()}, "texts_checked": n_text,
            "rule": "no AIME id and no normalised AIME problem text (lowercase, alphanumerics only) in the screen, "
                    "any gate fold or the final fold"}


# ---------------------------------------------------------------- paths / models
class BenchPaths:
    def __init__(self, chain_root):
        self.chain_root = Path(chain_root)
        self.root = self.chain_root / "bench"
        self.lock = self.root / "run_lock.json"
        self.guard = self.root / "guard"
        self.guard_calib = self.guard / "calibration_v3.json"
        self.adapters = self.root / "adapters"
        self.stage = self.root / "stage"
        self.record = self.root / "bench.json"
        self.report = self.root / "report.md"


def gens_on(env: dict | None = None) -> bool:
    env = os.environ if env is None else env
    v = env.get(GENS_ENV, "off")
    if v not in ("on", "off"):
        raise SystemExit(f"rse.rchain bench: {GENS_ENV}={v!r} must be on or off")
    return v == "on"


def model_rows(cp, bp, final: dict, mock: bool, with_gens: bool) -> tuple[list, int]:
    """Scorer rows of the bench models (adapters on M_0) + their max rank."""
    from rse.collect import edit_facts
    from rse.rchain import final as F
    fa = Path(F._paths(cp).adapters)
    rows, ranks = [], []
    store = None
    if not mock:
        from lora_code.primitives.weights import WeightStore
        store = WeightStore(Path(final["model_path"]))
    names = [n for n in (F.M_FINAL, F.R_SEL, F.R_FINAL, F.BASELINE) if n in (final.get("stacked") or {})]
    paths = {n: fa / (f"{n}.json" if mock else f"{n}.safetensors") for n in names}
    if with_gens:
        edits = F.accepted_edits(F.load_chain(cp))
        Path(bp.adapters).mkdir(parents=True, exist_ok=True)
        for j in range(len(edits) - 1):
            parts = [F._load_part(F._resolve(cp, e["edit_file"]), mock) for e in edits[:j + 1]]
            g = int(edits[j]["g"])
            lo = F.stack(parts, mock, {"rchain": f"M_g{g:02d}"})
            p = Path(bp.adapters) / (f"M_g{g:02d}.json" if mock else f"M_g{g:02d}.safetensors")
            if not p.exists():
                p.write_text(json.dumps(lo.to_json())) if mock else lo.save_raw(p)
            names.append(f"M_g{g:02d}")
            paths[f"M_g{g:02d}"] = p
    for n in names:
        p = paths[n]
        if not p.exists():
            raise SystemExit(f"rse.rchain bench: {p} missing (run the final evaluation first)")
        lo = F._load_part(p, mock)
        if n in (final.get("stacked") or {}) and lo.digest() != final["stacked"][n]["digest"]:
            raise SystemExit(f"rse.rchain bench: {p} is not the adapter the final scored")
        ranks.append(int(F.max_rank_of(lo)))
        facts = edit_facts(p, mock, store)
        row = {"name": n, "kind": "candidate", "path": str(p), "art_digest": lo.digest(), "edit": facts,
               "status": "ok", "paired_with": None,
               "tau_cap": None if n == F.BASELINE else round(F.tau_cap(max(1, len(final["accepted_generations"]))), 6)}
        if mock:
            row["mock_skill"] = round(float(facts.get("mock_gain") or 0.0) - float(facts.get("mock_damage") or 0.0), 6)
        rows.append(row)
    return rows, max(ranks) if ranks else 0


# ---------------------------------------------------------------- readouts
def per_problem(rec, ids: list) -> dict:
    """{'acc': [n], 'pass': [n], 'trunc': [n], 'tokens': [n]} per problem from one model's records."""
    from rse.i2.outcomes import outcome
    acc, pas, tr, tok = [], [], [], []
    for i in ids:
        ss = [s for _, s in rec.samples.get(i, [])]
        if len(ss) != N_SAMPLES:
            raise SystemExit(f"rse.rchain bench: {rec.model} has {len(ss)} samples of {i} (want {N_SAMPLES})")
        oc = [outcome(s, K.CAP) for s in ss]
        acc.append(oc.count("C") / len(oc))
        pas.append(1.0 if "C" in oc else 0.0)
        tr.append(oc.count("T") / len(oc))
        tok.append(sum(int(s.get("n_tok") or 0) for s in ss) / len(ss))
    return {k: np.array(v) for k, v in (("acc", acc), ("pass", pas), ("trunc", tr), ("tokens", tok))}


def _ci(d: np.ndarray, idx: np.ndarray) -> dict:
    bs = 100.0 * d[idx].mean(axis=1)
    return {"point": round(100.0 * float(d.mean()), 2), "lo": round(float(np.quantile(bs, 0.025)), 2),
            "hi": round(float(np.quantile(bs, 0.975)), 2)}


def readouts(per: dict, ids_by: dict, n_boot: int) -> dict:
    """per: {model: {id: (acc, pass, trunc, tokens)}} -> {bench | pooled: {models: {...}, diffs: {...}}}."""
    out = {}
    sets = dict(ids_by, pooled=sorted(i for v in ids_by.values() for i in v))
    for k, ids in sets.items():
        idx = np.random.default_rng(BENCH_IDX_SEED + len(ids)).integers(0, len(ids), size=(int(n_boot), len(ids)))
        m = {}
        vec = {}
        for name, d in per.items():
            a = np.array([d[i][0] for i in ids])
            p = np.array([d[i][1] for i in ids])
            vec[name] = (a, p)
            m[name] = {"avg@16": round(100.0 * float(a.mean()), 2), "pass@16": round(100.0 * float(p.mean()), 2),
                       "truncation_rate": round(100.0 * float(np.mean([d[i][2] for i in ids])), 2),
                       "mean_tokens": round(float(np.mean([d[i][3] for i in ids])), 1), "n_problems": len(ids)}
        diffs = {}
        for ref in ("M_0", "R_sel"):
            if ref not in vec:
                continue
            for name in vec:
                if name == ref:
                    continue
                diffs[f"{name} - {ref}"] = {"avg@16": _ci(vec[name][0] - vec[ref][0], idx),
                                            "pass@16": _ci(vec[name][1] - vec[ref][1], idx)}
        # the final's primary definition (review round 2, item 1): equal-item-weight dC (= avg@16) over all problems,
        # paired by problem, by-problem bootstrap; both one-sided 97.5% lower bounds > 0 (reporting only)
        pm0, psel = diffs.get("M_final - M_0", {}).get("avg@16"), diffs.get("M_final - R_sel", {}).get("avg@16")
        prim = {"M_final_vs_M_0": pm0, "M_final_vs_R_sel": psel,
                "both_lower_bounds_above_0": (bool(pm0["lo"] > 0 and psel["lo"] > 0) if pm0 and psel else None),
                "rule": "equal-item-weight dC (avg@16) over all problems, paired by problem, by-problem bootstrap; "
                        "lower = one-sided 97.5%"}
        out[k] = {"models": m, "diffs": diffs, "n_problems": len(ids), "primary": prim}
    return out


# ---------------------------------------------------------------- run
def run(cp, *, gpus: list, mock: bool, n_boot: int = K.N_BOOT) -> dict:
    from rse import runlock as RL
    from rse.rchain import final as F
    from rse.rchain import lock as LK
    from rse.rchain import roles as RR
    from rse.i2 import score as SC2
    bp = BenchPaths(cp.root)
    lk = LK.verify_chain(cp, mock)
    if lk["core"]["domain"] != "math":
        raise SystemExit("rse.rchain bench: AIME24 / AIME25 is the math chain's reporting benchmark")
    if Path(bp.record).exists():
        return CM.load_sealed(bp.record, "the bench record")
    fp = F._paths(cp)
    if not Path(fp.record).exists():
        raise SystemExit(f"rse.rchain bench: {fp.record} missing: run the final evaluation first")
    final = CM.load_sealed(fp.record, "the final record")
    if final.get("verdict") == "no_accepted_edit":
        raise SystemExit("rse.rchain bench: the chain accepted no edit: nothing to compare with M_0")
    if not mock:
        from rse.rchain.notes import require_gpu
        require_gpu("the AIME bench")
        verify_items()
    disj = check_disjoint(mock)
    r = role()
    m0 = lk["core"]["model_path"]
    final = dict(final, model_path=m0)
    with_gens = gens_on()
    Path(bp.root).mkdir(parents=True, exist_ok=True)
    rows, srank = model_rows(cp, bp, final, mock, with_gens)
    mlr = F.padded_max_rank(max(srank, 1))
    conc, conc_src = F.final_concurrency(LK.concurrency(lk), mlr)
    n_loras = max(6, len(rows) + 2)
    from rse import config as C
    core = {"iteration": ITERATION, "domain": "math", "chain_core_sha": lk["core_sha"], "model_path": m0,
            "model_fingerprint": lk["core"]["model_fingerprint"], "mock": bool(mock), "backend": C.gdn_backend(),
            "cap": K.CAP, "role": {"role": ROLE, "n": r["n"], "sha256": r["sha256"]}, "blocks": BENCH_BLOCKS,
            "models": ["M_0"] + [x["name"] for x in rows], "digests": {x["name"]: x["art_digest"] for x in rows},
            "final_record_sha256": final["record_sha256"], "reporting_only": True, "max_lora_rank": mlr,
            "max_loras": n_loras, "concurrency": {str(K.CAP): int(conc)}, "concurrency_source": conc_src}
    RL.create(bp.root, core)
    if "rchain_bench" not in RL.load(cp.root):
        RL.add(cp.root, "rchain_bench", {"reporting_only": True, "role": ROLE, "ids_sha256": r["sha256"],
                                         "benchmarks": list(BENCHES),
                                         "rule": "never read by the editor, probe, notes, gate or any selection"})
    F.guard(cp, bp, m0, gpus, mock)
    dom = RR.RchainDomain("math", "bench", model_path=m0, mock=mock)
    blocks = {"M_0": BENCH_BLOCKS, **{x["name"]: BENCH_BLOCKS for x in rows}}
    meta = dom.score(bp.stage, run_dir=bp.root, label=LABEL, role="E", ids=r["ids"],
                     adapters=[{"name": "M_0", "kind": "zero"}] + rows, blocks=blocks, selection=None,
                     keep_tokens=False, gpus=list(gpus), mock=mock, cap=K.CAP, concurrency=int(conc),
                     max_lora_rank=int(mlr), max_loras=n_loras)
    if (meta or {}).get("errors"):
        F._exit(2, f"rse.rchain bench: the stage ended with {meta.get('errors')} error(s): rerun to resume")
    comp = SC2.verify_complete(bp.stage)
    ids_by = bench_ids(mock)
    per = {}
    for n in ["M_0"] + [x["name"] for x in rows]:
        if n != "M_0" and not comp["usable"].get(n):
            continue
        pp = per_problem(dom.records(bp.stage, n), r["ids"])
        per[n] = {i: (pp["acc"][k], pp["pass"][k], pp["trunc"][k], pp["tokens"][k]) for k, i in enumerate(r["ids"])}
    ro = readouts(per, ids_by, n_boot)
    out = CM.sealed({
        "benchmarks": list(BENCHES), "samples_per_problem": N_SAMPLES, "n_problems": {b: len(v) for b, v in
                                                                                        ids_by.items()},
        "cap": K.CAP, "blocks": BENCH_BLOCKS, "models": list(per), "unusable": [x["name"] for x in rows
                                                                                if x["name"] not in per],
        "with_generations": with_gens, "readouts": ro, "disjointness": disj, "reporting_only": True,
        "mock": bool(mock), "final_verdict": final.get("verdict"), "sel_random_construction":
            final.get("sel_random_construction"), "n_boot": int(n_boot),
        "note": ("Reporting only: AIME 2024 and AIME 2025, 30 problems each (60 pooled), 16 samples per problem; "
                 "the strict accept / reject claim of the chain rests on the 300-item final fold G_final, not on "
                 "these benchmarks; no chain step read them."),
        "stage_complete_sha256": CM.sha_file(Path(bp.stage) / SC2.COMPLETE), "written": time.strftime("%FT%TZ",
                                                                                                    time.gmtime())})
    CM.dump(bp.record, out)
    Path(bp.report).write_text(report_md(out))
    return out


def report_md(b: dict) -> str:
    L = []
    if b.get("mock"):
        L += ["> **MOCK RUN**: synthetic trajectories, not a result.", ""]
    L += ["# rchain AIME 2024 / AIME 2025 benchmark (reporting only)", "",
          f"{b['note']} Final-fold verdict: {b.get('final_verdict')}; R_sel construction "
          f"{b.get('sel_random_construction')}.", "",
          f"Cap {b['cap']:,} tokens, {b['samples_per_problem']} samples per problem (seed blocks {b['blocks']}), all "
          "models in one concurrent stage; differences with paired by-problem bootstrap 95% intervals. With 30 "
          "problems a single problem is 3.3 points of pass@16.", ""]
    for k in list(b["benchmarks"]) + ["pooled"]:
        x = b["readouts"][k]
        L += [f"## {k} ({x['n_problems']} problems)", "", "| model | avg@16 | pass@16 | truncation | mean tokens |",
              "|---|---|---|---|---|"]
        for n, m in x["models"].items():
            L.append(f"| {n} | {m['avg@16']:.2f} | {m['pass@16']:.2f} | {m['truncation_rate']:.2f} | "
                     f"{m['mean_tokens']:.0f} |")
        pr = x.get("primary") or {}
        L += ["", f"Primary (as the final): M_final vs M_0 and vs R_sel on avg@16, both one-sided 97.5% lower bounds "
                  f"> 0: {pr.get('both_lower_bounds_above_0')}", ""]
        L += ["", "| difference | avg@16 [95%] | pass@16 [95%] |", "|---|---|---|"]
        for n, d in x["diffs"].items():
            L.append(f"| {n} | {d['avg@16']['point']:+.2f} [{d['avg@16']['lo']:+.2f}, {d['avg@16']['hi']:+.2f}] | "
                     f"{d['pass@16']['point']:+.2f} [{d['pass@16']['lo']:+.2f}, {d['pass@16']['hi']:+.2f}] |")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- CLI
def _cmd_bench(a) -> int:
    from rse.rchain import cli as CL
    r = run(CL.chain_paths(a), gpus=CM.gpus(a.gpus), mock=a.mock, n_boot=int(a.n_boot))
    print(json.dumps({"models": r["models"], "record": str(BenchPaths(CL.chain_paths(a).root).record)}))
    return 0


def _cmd_export(a) -> int:
    print(json.dumps(export_items()))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("bench", help="AIME24 + AIME25 avg@16 / pass@16 of the final comparison's models (reporting "
                                     "only; after the final)")
    CL.add_common(p, gpu=True)
    p.add_argument("--n-boot", type=int, default=K.N_BOOT)
    p.set_defaults(func=_cmd_bench)
    p = sub.add_parser("bench-export", help="export the AIME24 / AIME25 item rows next to the other item files (CPU)")
    p.set_defaults(func=_cmd_export)


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
