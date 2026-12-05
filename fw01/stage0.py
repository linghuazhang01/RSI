"""FW-01 E0 analyses (0 GPU): pilot reconciliation and interval bounds, the null pseudo-candidate distribution, and the
decision-rule simulation (02 E0 items 1-3).

    python -I fw01/stage0.py pilot    --run-dir experiment_records/B_math_s42_single_simple_r30_nosig --out OUT/e0 \
                                      [--test m0=DIR --test m_end=DIR ...]
    python -I fw01/stage0.py null     --records GEN_DIR [GEN_DIR ...] --out OUT/e0 [--reps 200 --boot-reps 200]
    python -I fw01/stage0.py simulate --out OUT/e0

pilot     reads the pilot's run directory READ-ONLY: the locked run_config.yaml (protocol fields), state.json, every
          gen_XX/gate.json and the per-item evaluation records gen_XX/evals/<model>/<level>/<ds>_raw/<ds>.jsonl. Per
          record file it re-scores the 16k samples in three columns (orig = the stored, normalised score; strict = a
          sample that hit max_tokens scores 0; the truncation split "cut in thinking" / "cut while answering"), gives
          each option's high-cap interval [a, a + p] (a = strict accuracy, p = truncation rate) and classifies every
          generation as "certainly the same winner" / "possibly a different winner" / "records incomplete" (keeping the
          parent counts as an option). History exposure of the FW-01 ids in three categories (appeared in an
          evaluation / sent to the editor / editor log missing); only complete editor logs prove non-exposure.
          --test KEY=DIR reads the MERGED simple_math_test.jsonl under DIR (shards _part<k>/ skipped).
null      pseudo-candidates from E2's M_0 records (16 samples per item, seed blocks 0..3): per replicate and item,
          2 random blocks are the parent (8 samples; the first is the aligned view) and each pseudo-candidate draws 4
          samples from the other 2 blocks, so a pseudo-candidate never shares a sample with the parent's view
          (impl-00 round 1, codex #13); gives the null distribution of Δ_sel, Y and W_8, the branch frequencies and
          the three-arm Holm false-rejection rate under the null.
simulate  constructed inputs (small-and-certain positive; all-zero over-selection; one right-tail candidate) through
          the full Pool -> bootstrap -> decide_branch pipeline: each must land in exactly one branch (and the one
          expected), plus the re-selection check (a candidate that did not win originally wins in resamples; every
          winner has an independent readout on the other block).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import ladder as LD  # noqa: E402
from fw01 import pool as PL  # noqa: E402

ID_RE = re.compile(r"dapo/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
PROTOCOL_KEYS = ["editor.tool_rounds", "editor.turn_max_tokens", "editor.max_tokens", "gate.require_significant",
                 "gate.min_gain", "tools", "search.threads", "search.steps", "method.mode", "merge.mode", "decoding",
                 "simple", "budget", "sandbox"]


# ---------------------------------------------------------------- record files
def _get(d: dict, dotted: str):
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def read_records(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _as_list(v, n):
    if isinstance(v, list):
        return v + [None] * (n - len(v))
    return [v] * n


def sample_states(r: dict) -> list[dict]:
    """Per sample of one stored record: score as stored (orig, already normalised by rsicore.evaluate), finish, and
    whether a length cut happened inside thinking or while answering. The test reads the qwen3 reasoning parser's
    split (fw01.gen.cut_in_thinking, audit-01 #3): an unterminated thinking is filed under `reasoning` with an empty
    answer, so "no reasoning" (the old test) called nearly every thinking cut a cut while answering."""
    from fw01.gen import cut_in_thinking
    ss = r.get("sample_scores") or ([r.get("score")] if r.get("score") is not None else [])
    n = len(ss)
    fr = _as_list(r.get("finish_reason"), n)
    outs, reas = _as_list(r.get("raw_output"), n), _as_list(r.get("reasoning"), n)
    out = []
    for i in range(n):
        cut = fr[i] == "length"
        in_think = cut and cut_in_thinking(outs[i], reas[i])
        out.append({"orig": float(ss[i] or 0), "finish": fr[i], "cut": cut, "cut_thinking": in_think,
                    "cut_answer": cut and not in_think, "strict": 0.0 if cut else float(ss[i] or 0)})
    return out


def file_summary(recs: list[dict]) -> dict:
    per = [sample_states(r) for r in recs]
    items = [x for x in per if x]
    if not items:
        return {"n_items": 0}

    def m(key):
        return float(np.mean([np.mean([s[key] for s in x]) for x in items]))
    a, p = m("strict"), m("cut")
    return {"n_items": len(items), "n_samples": int(sum(len(x) for x in items)), "orig": m("orig"), "strict": a,
            "trunc": p, "trunc_thinking": m("cut_thinking"), "trunc_answer": m("cut_answer"),
            "high_cap_interval": [a, a + p], "ids_sha256": hashlib.sha256(json.dumps(sorted(r["id"] for r in recs))
                                                                          .encode()).hexdigest()}


def gen_records(gd: Path) -> dict:
    """{(model_key, level, dataset): summary} for every evaluation record file of one generation directory."""
    out = {}
    for f in sorted(gd.glob("evals/*/*/*_raw/*.jsonl")):
        key, level, ds = f.parts[-4], f.parts[-3], f.stem
        out[(key, level, ds)] = {"path": str(f), **file_summary(read_records(f))}
    return out


SHARD_RE = re.compile(r"^_part\d+$")


def merged_test_file(d: Path, name: str = "simple_math_test.jsonl") -> Path:
    """The merged test-500 record file under d (audit-01 #2). rsicore.evaluate writes per-replica shards to
    out_dir/_part{i}/ and the merged file to out_dir/, and keeps the shards; "_" sorts before "s", so the old
    sorted(glob)[0] read a shard. Shards are skipped; zero or several merged files are refused (no silent pick)."""
    allf = sorted(Path(d).glob(f"**/{name}"))
    merged = [f for f in allf if not any(SHARD_RE.match(p) for p in f.relative_to(d).parts[:-1])]
    if len(merged) == 1:
        return merged[0]
    if not merged:
        raise SystemExit(f"{d}: no merged {name} (found {len(allf)} shard file(s) only: "
                         f"{[str(x) for x in allf[:4]]}); point --test at the evaluation directory with the merged file")
    raise SystemExit(f"{d}: {len(merged)} merged {name} files, ambiguous: {[str(x) for x in merged[:6]]}; "
                     "point --test at the one evaluation directory")


def winner_class(options: dict, winner: str | None) -> str:
    """options = {name: [lo, hi]} incl. 'parent'. Certain = the recorded choice's lower bound exceeds every other
    option's upper bound; else possible switch."""
    if not options or winner not in options:
        return "records_incomplete"
    lo = options[winner][0]
    return "certain_same_winner" if all(lo > hi for k, (_, hi) in options.items() if k != winner) \
        else "possibly_different_winner"


def _transcript_ids(f: Path) -> tuple[set, bool]:
    """(ids in an editor transcript, every line parsed). A transcript line holds the messages exchanged with the
    editor (system / user / tool results / the editor's replies): an id in it was sent to the editor."""
    ids, ok = set(), True
    try:
        for line in f.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError:
                ok = False
            ids |= set(ID_RE.findall(line))
    except OSError:
        return set(), False
    return ids, ok


def exposure(run_dir: Path, protocol: dict) -> dict:
    """History exposure of the FW-01 ids in the pilot, three categories kept apart (audit-01 #12):
    appeared_in_evaluation = the id is in an evaluation / gate / candidate record of a generation (it was answered,
    which by itself is not exposure to the editor); sent_to_editor = the id is in an editor transcript (it was in a
    message the editor received or wrote); log_missing = generations whose editor transcripts are absent or damaged
    (one complete thread_<t>.jsonl per session thread, protocol search.threads). Non-exposure of a role is proven
    only when every generation that ran sessions has complete transcripts AND none of them contains a role id."""
    from fw01 import splits as S
    threads = protocol.get("search.threads")
    sent, evaluated, gens = set(), set(), []
    for gd in sorted(run_dir.glob("gen_*")):
        ran = any((gd / x).exists() for x in ("candidates.jsonl", "gate.json", "editor"))
        tr = sorted((gd / "editor").glob("thread_*.jsonl")) if (gd / "editor").exists() else []
        damaged = []
        for f in tr:
            ids, ok = _transcript_ids(f)
            sent |= ids
            if not ok:
                damaged.append(f.name)
        for f in gd.glob("**/*.json*"):
            if f.parent == gd / "editor" or not f.is_file():
                continue
            try:
                evaluated |= set(ID_RE.findall(f.read_text(errors="ignore")))
            except OSError:
                continue
        if not ran:
            continue
        complete = (threads is not None and len(tr) == int(threads) and not damaged)
        gens.append({"gen": gd.name, "transcripts": len(tr), "expected": threads, "damaged": damaged,
                     "complete": bool(complete)})
    missing = [g["gen"] for g in gens if not g["complete"]]
    covered = bool(gens) and not missing
    roles = dict(S.load()["roles"])
    roles["panel_test"] = S.panel_test_ids()

    def cat(ids):
        v = set(ids)
        s = len(v & sent)
        return {"n": len(v), "appeared_in_evaluation": len(v & evaluated), "sent_to_editor": s,
                # ids not seen in the logs we have, but the logs are incomplete: neither exposed nor cleared
                "log_missing_unverified": 0 if covered else len(v - sent),
                "non_exposure_proven": bool(covered and s == 0)}
    return {"generations": gens, "generations_with_sessions": len(gens), "log_missing_generations": missing,
            "coverage_complete": covered, "threads_expected": threads,
            "ids_sent_to_editor": len(sent), "ids_appeared_in_evaluation": len(evaluated),
            "roles": {r: cat(v) for r, v in roles.items()},
            # kept for the old report readers: overlap = sent to the editor (the exposure that matters)
            "overlap": {r: len(set(v) & sent) for r, v in roles.items()}}


def pilot(run_dir: Path, out: Path, tests: dict) -> dict:
    import yaml

    rep = {"run_dir": str(run_dir), "read_only": True}
    lock = yaml.safe_load((run_dir / "run_config.yaml").read_text()) if (run_dir / "run_config.yaml").exists() else {}
    cfg = (lock or {}).get("paper_cfg") or {}
    rep["protocol"] = {k: _get(cfg, k) for k in PROTOCOL_KEYS}
    rep["protocol"].update({k: (lock or {}).get(k) for k in ("model_path", "seed", "gens", "domain", "mock")})
    rep["state_keys"] = sorted(json.loads((run_dir / "state.json").read_text())) if (run_dir / "state.json").exists() \
        else None
    gens = []
    for gd in sorted(run_dir.glob("gen_*")):
        gate = json.loads((gd / "gate.json").read_text()) if (gd / "gate.json").exists() else {}
        recs = gen_records(gd)
        acc = gate.get("accepted")
        acc_id = acc.get("cid") if isinstance(acc, dict) else acc
        options, missing = {}, []
        subs = gate.get("submissions") or []
        # evaluator layout (lora_code/evaluator.py L230, L297-305): evals/<key>/<level>[@<decoding hash>]/<ds>_raw/;
        # key = "__parent__" for the current model, the candidate's served LoRA name "<prefix>-<digest>" otherwise;
        # the gate level shares the screen level's cache when items and decoding agree (Paper B: screen = gate)
        def pick(key):
            hits = {lv.split("@")[0]: v for (k, lv, ds), v in recs.items()
                    if k == key and lv.split("@")[0] in ("gate", "screen")}
            return hits.get("gate") or hits.get("screen")
        digest = {}
        for line in ((gd / "candidates.jsonl").read_text().splitlines() if (gd / "candidates.jsonl").exists() else []):
            if line.strip():
                c = json.loads(line)
                digest[c.get("cid")] = (c.get("artifact") or {}).get("digest")
        par = pick("__parent__")
        if par:
            options["parent"] = par["high_cap_interval"]
        keys = sorted({k for (k, lv, ds) in recs})
        for s in subs:
            cid = s.get("cid")
            dg = digest.get(cid) or (s.get("info") or {}).get("digest")
            key = next((k for k in keys if dg and (k == dg or k.endswith("-" + str(dg)))), None)
            hit = pick(key) if key else None
            if hit:
                options[cid] = hit["high_cap_interval"]
            elif cid:
                missing.append(cid)
        cls = winner_class(options, acc_id if acc_id in options else ("parent" if not acc_id else acc_id))
        if missing or "parent" not in options:      # no parent record: nothing to classify against (agy R2-m3)
            cls = "records_incomplete"
            if "parent" not in options:
                missing.append("parent")
        gens.append({"gen": gd.name, "accepted": acc_id, "n_submissions": len(subs), "missing_records": missing,
                     "options": options, "class": cls,
                     "files": {f"{k}|{lv}|{ds}": {kk: v.get(kk) for kk in ("n_items", "orig", "strict", "trunc",
                                                                           "trunc_thinking", "trunc_answer")}
                               for (k, lv, ds), v in recs.items()}})
    rep["generations"] = gens
    # endpoints on the test 500 (author-seen scores): Δ_hi ∈ [Δ_16k − p_0, Δ_16k + p_end] (strict accuracies)
    ep = {}
    for key, d in tests.items():
        f = merged_test_file(Path(d))
        ep[key] = {"path": str(f), **file_summary(read_records(f))}
    if "m0" in ep and "m_end" in ep:
        a0, p0, a1, p1 = ep["m0"]["strict"], ep["m0"]["trunc"], ep["m_end"]["strict"], ep["m_end"]["trunc"]
        ep["delta_16k_strict"] = a1 - a0
        ep["delta_16k_orig"] = ep["m_end"]["orig"] - ep["m0"]["orig"]
        ep["delta_hi_bounds"] = [a1 - (a0 + p0), (a1 + p1) - a0]
    rep["endpoints_test"] = ep
    rep["exposure"] = exposure(run_dir, rep["protocol"])
    if not rep["exposure"]["coverage_complete"]:
        rep["exposure"]["note"] = ("editor logs incomplete: non-exposure is NOT proven; P_dev is marked "
                                   "历史暴露未核实 (02 E0 decision rule)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pilot_reconcile.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"generations": [(g["gen"], g["accepted"], g["class"]) for g in gens],
                      "exposure_overlap": rep["exposure"]["overlap"],
                      "delta_hi_bounds": ep.get("delta_hi_bounds")}, indent=1))
    return rep


# ---------------------------------------------------------------- null pseudo-candidates
def load_gen_records(d: Path, j_offset: int = 0) -> dict:
    recs = {}
    for line in (Path(d) / "records.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["id"]] = [dict(s, j=int(s["j"]) + j_offset) for s in r["samples"]]
    return recs


def merge_records(dirs: list[Path]) -> dict:
    """Several fw01.gen record dirs of the same model and items (e.g. E1 seeds 42 and 43): samples concatenated,
    later dirs shifted to j + 100·k so the first dir's block 0 (j 0..3) stays the 'parent' block."""
    out = {}
    for k, d in enumerate(dirs):
        for i, ss in load_gen_records(d, j_offset=100 * k).items():
            out.setdefault(i, []).extend(ss)
    return out


PARENT_J = 8          # null parent = 2 seed blocks (8 samples); pseudo-candidates come from the other 2 blocks


def _split_blocks(ss: list, rng: random.Random) -> tuple[list, list]:
    """One item's 16 parent samples -> (null parent: 2 random blocks relabelled j 0..7, pool: the other 2 blocks).
    A fixed split (blocks 0-1 vs 2-3) would give every replicate the same realised offset between the two halves of
    this one record set, so the null would be shifted by that noise; a random split per replicate and item averages
    it out (found in the mock chain, 2026-12-05)."""
    blocks = sorted({int(s["j"]) // 4 for s in ss})
    rng.shuffle(blocks)
    par_b, pool_b = blocks[:2], blocks[2:]
    par = [dict(s, j=4 * par_b.index(int(s["j"]) // 4) + int(s["j"]) % 4) for s in ss if int(s["j"]) // 4 in par_b]
    pool = [s for s in ss if int(s["j"]) // 4 in pool_b]
    return par, pool


def pseudo_pool(recs: dict, rng: random.Random, n_groups: int = 6, k: int = 8, n_items: int = 250,
                cap_check: int = LD.K64, arms: dict | None = None) -> PL.Pool:
    """arms = {"script": 4, "random": 4}: also null pseudo-candidates for the two baseline arms (same draw), so the
    three-arm Holm family's false-rejection rate under the null can be measured (impl-00 round 1, codex #17)."""
    ids = sorted(i for i, ss in recs.items()
                 if sorted({int(s["j"]) // 4 for s in ss}) == [0, 1, 2, 3] and len(ss) == 16)
    if len(ids) < 2 * n_items:
        n_items = len(ids) // 2
    pick = rng.sample(ids, 2 * n_items)
    sel, ev = pick[:n_items], pick[n_items:]
    parent, pools = {}, {}
    for i in pick:
        parent[i], pools[i] = _split_blocks(recs[i], rng)
    cands = []
    for g in range(1, n_groups + 1):
        for arm, n in [("E0", k)] + list((arms or {}).items()):
            for o in range(int(n)):
                items = {i: [dict(s, j=jj) for jj, s in enumerate(rng.sample(pools[i], 4))] for i in pick}
                cid = f"null_g{g}_{o}" if arm == "E0" else f"null_{arm}_g{g}_{o}"
                cands.append({"group": g, "arm": arm, "cid": cid, "order": o, "usable": True, "items": items})
    return PL.Pool(parent=parent, cands=cands, sel_ids=sel, eval_ids=ev, n_boot=0)


def null(dirs: list[Path], out: Path, reps: int, boot_reps: int, n_boot: int, delta_D: float, seed: int) -> dict:
    recs = merge_records(dirs)
    rng = random.Random(seed)
    W, Y, dsel, branches, holm_any = [], [], [], {}, []
    for r in range(reps):
        pool = pseudo_pool(recs, rng, arms={"script": 4, "random": 4} if r < boot_reps else None)
        st = pool.stats(pool._means())
        W.append(st["W8_E0_strict64"])
        Y.append(st["Y_E0"])
        dsel += [float(x) for x in pool._means()[("strict64", "sel")]]
        if r < boot_reps:
            pool.n_boot, pool.seed = n_boot, seed + r
            b = pool.bootstrap()
            # rule v2 (audit-01): the bound part of Z (widest of three upper bounds), calibration taken as passed
            # here, so P(Z | null) measures the bounds themselves
            up = PL.conservative_upper(b["W8_E0_strict64"], [x["W8_strict64"] for x in pool.per_group()], n_boot)
            br = PL.decide_branch(b["W8_E0_strict64"], delta_D, b["W8_E0_strict64_bf"]["lo1"], [], upper=up,
                                  calib={"Z_ok": True}, any_pass=_any_pass(pool))["branch"]
            branches[br] = branches.get(br, 0) + 1
            fam = PL.three_arm_family(b)["family"]
            holm_any.append(int(any(v["raw_reject"] for v in fam.values())))

    def q(v):
        a = np.asarray(v, dtype=float)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "q05": float(np.quantile(a, .05)),
                "q95": float(np.quantile(a, .95)), "frac_positive": float((a > 0).mean()), "n": int(a.size)}
    res = {"dirs": [str(d) for d in dirs], "reps": reps, "W8_strict64": q(W), "Y_E0": q(Y), "delta_sel_strict64": q(dsel),
           "branches_under_null": branches, "boot_reps": boot_reps, "n_boot": n_boot, "delta_D": delta_D,
           "P_Z_given_null": branches.get("Z", 0) / max(1, sum(branches.values())),
           "three_arm_holm_fwer_under_null": (float(np.mean(holm_any)) if holm_any else None),
           "fwer_resolution": (1 / len(holm_any)) if holm_any else None}
    out.mkdir(parents=True, exist_ok=True)
    (out / "null.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("W8_strict64", "branches_under_null", "P_Z_given_null")}, indent=1))
    return res


def _any_pass(pool: PL.Pool) -> bool:
    m = pool._means()
    return any((not np.isnan(m[("strict64", b)][k])) and m[("strict64", b)][k] > 0
               for b in ("sel", "eval") for g in pool.groups for k in pool.idx(g, "E0"))


# ---------------------------------------------------------------- synthetic records (simulation and tests)
def synth(n_items: int = 500, seed: int = 0, parent_noise: bool = False) -> tuple[dict, list, list, np.random.Generator]:
    """Parent with 16 samples per item; without parent_noise every block repeats block 0 (so a candidate built from
    block 0 plus flips has an exactly known gain). Samples finish well inside 16k (no truncation, no BF trigger)."""
    rng = np.random.default_rng(seed)
    ids = [f"syn/{k:05d}" for k in range(n_items)]
    p = rng.uniform(0.2, 0.9, n_items)
    parent = {}
    for t, i in enumerate(ids):
        b0 = (rng.random(4) < p[t]).astype(int)
        ss = []
        for b in range(4):
            bb = b0 if (b == 0 or not parent_noise) else (rng.random(4) < p[t]).astype(int)
            ss += [{"j": 4 * b + k, "n_tok": 5000, "finish": "stop", "think_end": 4000, "correct": int(bb[k]),
                    "orig": {}, "bf": {}} for k in range(4)]
        parent[i] = ss
    half = n_items // 2
    return parent, ids[:half], ids[half:], rng


def cand_from(parent: dict, ids: list, gain_points: float, rng, cid: str, group: int, order: int) -> dict:
    """Candidate = the parent's block 0 with sample flips worth `gain_points` on EACH block (wrong->right if > 0,
    right->wrong if < 0)."""
    items = {i: [dict(s) for s in parent[i] if int(s["j"]) < 4] for i in ids}
    half = len(ids) // 2
    for block in (ids[:half], ids[half:]):
        n_flip = int(round(abs(gain_points) / 100 * len(block) * 4))
        want = 0 if gain_points > 0 else 1
        pool = [(i, k) for i in block for k in range(4) if items[i][k]["correct"] == want]
        for t in rng.choice(len(pool), size=min(n_flip, len(pool)), replace=False):
            i, k = pool[int(t)]
            items[i][k]["correct"] = 1 - want
    return {"group": group, "arm": "E0", "cid": cid, "order": order, "usable": True, "items": items}


def constructed(kind: str, seed: int = 0) -> tuple[PL.Pool, list]:
    parent, sel, ev, rng = synth(seed=seed)
    ids = sel + ev
    cands, confirmed = [], []
    for g in range(1, 7):
        for o in range(8):
            if kind == "small_certain_positive":
                gp = 1.0
            elif kind == "all_zero_over_selection":
                gp = -1.0
            elif kind == "one_right_tail":
                gp = 2.4 if (g == 1 and o == 3) else -1.0
            else:
                raise ValueError(kind)
            cands.append(cand_from(parent, ids, gp, rng, f"{kind}_g{g}_{o}", g, o))
    if kind == "one_right_tail":
        confirmed = [{"cid": f"{kind}_g1_3", "strict_lo": 0.8, "bf_lo": 0.6}]   # its P_dev confirmation (constructed)
    return PL.Pool(parent=parent, cands=cands, sel_ids=sel, eval_ids=ev, n_boot=400, seed=seed), confirmed


EXPECTED = {"small_certain_positive": "R", "all_zero_over_selection": "Z", "one_right_tail": "R'"}
# decision-rule cases on the bootstrap summaries directly (BF needs truncated samples the synthetic records lack):
# (W8^64 one-sided bounds, winner BF lower bound, confirmations) -> expected branch (impl-00 round 1: R' outranks
# "strict positive, BF fails" = Z; U when nothing resolves)
# rule v2 (audit-01, user 2026-12-05): (W8 bounds, winner BF lower bound, confirmations, conservative upper bounds,
# calibration) -> expected branch
_C = [{"cid": "c", "strict_lo": 0.3, "bf_lo": 0.2}]
_OK = {"Z_ok": True, "Z_max_rate": 0.04}


def _up(nested, group=None, t=None):
    group, t = (nested if group is None else group), (nested if t is None else t)
    return {"nested_hi1": nested, "group_resample_hi1": group, "t_hi1": t, "max_hi1": max(nested, group, t)}


RULE_CASES = {
    "strict_pos_bf_fails": ({"lo1": 0.2, "hi1": 0.9}, -0.1, [], _up(0.9), _OK, "Z_bf_fail"),
    "strict_pos_bf_fails_right_tail": ({"lo1": 0.1, "hi1": 0.4}, -0.1, _C, _up(0.4), _OK, "R'"),
    "confirmed_wide_upper": ({"lo1": -0.3, "hi1": 0.9}, None, _C, _up(0.9), _OK, "R'"),   # v2: no longer U
    "unresolved": ({"lo1": -0.3, "hi1": 0.8}, None, [], _up(0.8), _OK, "U"),
    "harmful": ({"lo1": -1.2, "hi1": -0.2}, None, [], _up(-0.2), _OK, "Z"),
    "small_but_uncalibrated": ({"lo1": -0.3, "hi1": 0.3}, None, [], _up(0.3), None, "U"),
    "nested_small_groups_wide": ({"lo1": -0.3, "hi1": 0.3}, None, [], _up(0.3, 0.7), _OK, "U"),
    "certain_positive_bf_ok": ({"lo1": 0.2, "hi1": 0.9}, 0.1, [], _up(0.9), _OK, "R"),
}


def reselection_check(seed: int = 1, reps: int = 300) -> dict:
    """Candidate A wins on the point estimate, candidate B (slightly smaller selection gain) wins in some resamples;
    every replicate's winner must have a finite readout on the other block (all candidates scored on both blocks)."""
    parent, sel, ev, rng = synth(seed=seed, parent_noise=True)
    ids = sel + ev
    cands = [cand_from(parent, ids, 1.2, rng, "A", 1, 0), cand_from(parent, ids, 1.0, rng, "B", 1, 1)]
    for o in range(2, 8):
        cands.append(cand_from(parent, ids, -2.0, rng, f"neg{o}", 1, o))
    pool = PL.Pool(parent=parent, cands=cands, sel_ids=sel, eval_ids=ev, n_boot=0, seed=seed)
    point = pool._winner(pool._means()[("strict64", "sel")], pool.idx(1, "E0"))
    r = np.random.default_rng(seed)
    winners = {}
    for _ in range(reps):
        item_idx = {"sel": r.integers(0, len(sel), len(sel)), "eval": r.integers(0, len(ev), len(ev))}
        m = pool._means(item_idx)
        for s, e in (("sel", "eval"), ("eval", "sel")):
            w = pool._winner(m[("strict64", s)], pool.idx(1, "E0"))
            if w is not None:
                winners[w] = winners.get(w, 0) + 1
                assert np.isfinite(m[("readout", e)][w]), "winner without an independent readout"
    names = {pool.cands[k]["cid"]: v for k, v in winners.items()}
    return {"point_winner": pool.cands[point]["cid"] if point is not None else None, "winners_in_resamples": names,
            "non_point_winner_seen": any(k != point for k in winners), "all_winners_have_readout": True}


def simulate(out: Path, seed: int = 0, delta_D: float = 0.5) -> dict:
    res = {"delta_D": delta_D, "inputs": {}}
    ok = True
    for kind, want in EXPECTED.items():
        pool, confirmed = constructed(kind, seed)
        b = pool.bootstrap()
        up = PL.conservative_upper(b["W8_E0_strict64"], [x["W8_strict64"] for x in pool.per_group()], pool.n_boot)
        d = PL.decide_branch(b["W8_E0_strict64"], delta_D, b["W8_E0_strict64_bf"]["lo1"], confirmed, upper=up,
                             calib=_OK, any_pass=_any_pass(pool),
                             over_selection_ub=pool.usability().get("E0", {}).get("over_selection_ub95"))
        hits = PL.branch_conditions(b["W8_E0_strict64"], delta_D, b["W8_E0_strict64_bf"]["lo1"], confirmed, up, _OK)
        res["inputs"][kind] = {"expected": want, "got": d["branch"], "decision": d, "conditions_met": hits,
                               "W8_strict64": b["W8_E0_strict64"]}
        ok = ok and d["branch"] == want
    res["rule_cases"] = {}
    for kind, (w, bf, conf, up, cal, want) in RULE_CASES.items():
        d = PL.decide_branch(w, delta_D, bf, conf, upper=up, calib=cal)
        res["rule_cases"][kind] = {"expected": want, "got": d["branch"], "decision": d}
        ok = ok and d["branch"] == want
    res["reselection"] = reselection_check(seed + 1)
    ok = ok and res["reselection"]["non_point_winner_seen"]
    res["passed"] = bool(ok)
    out.mkdir(parents=True, exist_ok=True)
    (out / "simulate.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (v["expected"], v["got"]) for k, v in (res["inputs"] | res["rule_cases"]).items()}
                     | {"passed": ok}, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("pilot")
    a1.add_argument("--run-dir", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--test", action="append", default=[], help="KEY=DIR with the test-500 records of m0 / m_end")
    a2 = sub.add_parser("null")
    a2.add_argument("--records", nargs="+", required=True,
                    help="fw01.gen record dir(s) of M_0 with 16 samples per item (E2's gen/parent)")
    a2.add_argument("--out", required=True)
    a2.add_argument("--reps", type=int, default=200)
    # ≥ 200 outer replicates with the bootstrap: at 40 a false-rejection rate is resolved only to 0.025, which cannot
    # tell 5% from 2.5% (impl-00 round 2, claude #17)
    a2.add_argument("--boot-reps", type=int, default=200)
    a2.add_argument("--n-boot", type=int, default=300)
    a2.add_argument("--delta-D", type=float, default=0.5)
    a2.add_argument("--seed", type=int, default=42)
    a3 = sub.add_parser("simulate")
    a3.add_argument("--out", required=True)
    a3.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "pilot":
        pilot(Path(a.run_dir), Path(a.out), dict(x.split("=", 1) for x in a.test))
    elif a.cmd == "null":
        null([Path(x) for x in a.records], Path(a.out), a.reps, a.boot_reps, a.n_boot, a.delta_D, a.seed)
    else:
        return 0 if simulate(Path(a.out), a.seed)["passed"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
