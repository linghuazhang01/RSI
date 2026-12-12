"""b32 candidate construction (fixed 32k budget, code + math, generation 1): T1 self-distillation and C1 within-item
contrastive direction, each with a matched random of the same per-module norm, built from the domain's S samples ONLY.

    <run>/build/T1/  <run>/build/C1/  <run>/build/R-T1/  <run>/build/R-C1/  <run>/build/candidates.json
    (stage 'b32-<domain>-build'; layout, resume, kept-record checks, randoms and the concurrent T1 || C1 schedule are
    rse.lcb.build.build_all's, driven by the profile of this module)

Material = the zero-adapter health samples of S (blocks 0-1, cap 32,768, 4 per item; code: S = T_S, TACO-Verified,
stage <run>/health_s; math: S = E_a minus the defective items, stage <run>/health), plus those of the optional
s_extra stage (zero adapter 'zS', S only, blocks 2-3, cap 32,768, token ids kept) when it is complete. Each sample is
C / W / T by rse.i2.outcomes.outcome at 32,768 (C = finished with a stop, n_tok <= cap, graded correct; W = finished,
graded wrong; T = otherwise). The health records are restricted to S (rse.b32.health.view(...).records(s_ids)) before
they reach rse.lcb.build, whose material builder refuses any other id (no E outcome can reach construction).

T1  rse.lcb.build.t1_training_set with pick seed 'b32:<domain>:T1:pick': one C sample per S item among its C samples
    WITH an answer region (text after '</think>'), seeded choice; trained on prompt (masked) + the whole completion
    (+ eos when it does not end with a stop token). C at a fresh 32k generation implies n_tok <= 32,768. The rse.i2
    hyperparameters (rank 16, alpha 16, lr 1e-4, 1 epoch, batch 8, rel_cap 0.098).

C1  Region rule (fixed before any b32 sample was seen; spec F1). The lcb C1 uses the answer region, which a sample
    truncated inside its thinking does not have, so W / T negatives would be impossible. b32 uses a thinking-prefix
    region with a per-item common length:

        span(s) = te - C1_CLOSE_TOKENS          if te (one past '</think>') is not None
                = n_tok - 1                      if te is None and o in (C, W)   (finished: final stop token excluded)
                = n_tok                          if te is None and o == T        (cut inside the thinking)
        usable(s)    iff span(s) >= C1_MIN_SPAN (256) + C1_END_MARGIN (512)
        mixed item i iff >= 1 usable C sample and >= 1 usable non-C (W or T) sample
        R_i = min(C1_REGION_MAX (8192), min over the usable samples of i of span(s) - C1_END_MARGIN)
        region(s) = the first R_i generated tokens (completion[0:R_i]); inside the thinking for every sample that
                    closed '</think>' and never past it

    End margin (audit b32 #2): without it, R_i of a C+T item is pinned to the short C sample's whole thinking, so the
    region would average C's convergence / wrap-up tokens just before '</think>' against only the early exploration
    prefix of a 32k truncated sample (a "finish thinking now" contrast). With the margin, NO sample contributes its
    last C1_END_MARGIN thinking tokens before the closing tag (or before the cut): R_i <= span(s) - 512 for every
    usable s. The build record keeps per item R_i (C1 build_record.json pairs[].R; candidates.json
    material.c1_region.R_by_item), the distribution of R_i, and the mixed items lost to the margin (items mixed at
    span >= C1_MIN_SPAN that are not mixed at span >= C1_MIN_SPAN + C1_END_MARGIN).

    The encoded text is prompt ids + completion[:R_i] (only the prefix is fed: the model is causal, so these are the
    full trajectory's activations at those positions), answer_start = n_prompt, answer_end = n_prompt + R_i.
    Per layer L in 10..21 (mlp.down_proj): d_L = normalised mean over mixed items of (mean over C of the region-mean
    output - mean over non-C), key = mean region input, m_L = mean per-sample region-mean output norm,
    rse.i2.build._c1_compute_encoded unchanged (from_direction, grid 0.25..4, rel_cap 0.098). The amplitude rule is
    unchanged and stays on the ANSWER region: check items = 64 S items outside the mixed set with a C sample that has
    an answer region (seed 'b32:<domain>:C1:split'), encoded with rse.lcb.build.Encoder.encode; the largest a whose
    mean answer-region NLL is <= 1.01 x the zero edit's; none is a recorded construction failure.
    MIN_MIXED = 20: fewer mixed items and no s_extra -> LB.TooFewMixed (CLI exit 7, nothing built, the run lock
    untouched); with s_extra present -> C1 is a recorded construction failure (the zero edit).

T1 devices (spec F12): at 32k the longest text is about 34k tokens; estimate 18 GB weights + 8.9 GB stored layer
inputs + about 16 GiB recompute (+ about 10 GB loss chunk, not concurrent), about 45 GiB: one 80 GiB card. T1 trains on
the first build GPU ($RSE_B32_T1_GPUS=2 is the fallback), C1 shards over the other GPUs (one replica each). The
preflight passes of T1 (train_lora preflight=True) and C1 (c1_preflight) run on the longest text before any step.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from rse.b32 import config as K
from rse.i2 import config as K2
from rse.lcb import build as LB

T1_GPUS_ENV = "RSE_B32_T1_GPUS"
S_EXTRA_SAMPLES = 4
S_EXTRA_BLOCKS = [2, 3]
S_EXTRA_ADAPTER = "zS"
C1_REGION_MAX = 8192
C1_MIN_SPAN = 256
C1_END_MARGIN = 512           # the last 512 thinking tokens before '</think>' (or the cut) are never in a region
C1_CLOSE_TOKENS = 1
MIN_MIXED = 20
CHECK_ITEMS = 64
BUILD_GPUH_NOTE = ("T1 training (1 GPU, 32k texts) || C1 forward passes (the other GPUs): about 1-1.5 h wall x all "
                   "GPUs (about 8-12 GPU-h on 8 x H800); an unmeasured estimate (no b32 build has run)")

REGION_RULE = {
    "name": "thinking_prefix",
    "span": "te - 1 if '</think>' closed (te = one past it); n_tok - 1 if finished without '</think>'; n_tok if "
            "truncated without '</think>'",
    "usable": f"span >= {C1_MIN_SPAN} + {C1_END_MARGIN}",
    "mixed": ">= 1 usable C sample and >= 1 usable non-C (W or T) sample",
    "R_i": f"min({C1_REGION_MAX}, the shortest span among the item's usable samples - {C1_END_MARGIN})",
    "region": "completion tokens [0, R_i) (the first R_i generated tokens); no sample contributes its last "
              f"{C1_END_MARGIN} thinking tokens before '</think>' (or before the cut)",
    "region_max": C1_REGION_MAX, "min_span": C1_MIN_SPAN, "end_margin": C1_END_MARGIN,
    "close_tokens": C1_CLOSE_TOKENS,
}


def _check_domain(domain: str) -> str:
    if domain not in K.DOMAINS:
        raise SystemExit(f"rse.b32.build: unknown domain {domain!r} (domains {K.DOMAINS})")
    return domain


def t1_cfg(domain: str) -> dict:
    return dict(K2.T1, pick_seed=f"b32:{_check_domain(domain)}:T1:pick")


def c1_cfg(domain: str) -> dict:
    return dict(K2.C1, construction_seed=f"b32:{_check_domain(domain)}:C1:split", n_construction=None,
                min_mixed=MIN_MIXED, check_items=CHECK_ITEMS, position="thinking_prefix_mean",
                region=dict(REGION_RULE),
                amplitude_rule="largest a on the grid (each module projected to ||dW||/||W|| <= 0.098) whose mean "
                               "answer-region NLL on the check items (S items outside the mixed set, one C sample "
                               "with an answer region each) is at most 1% above the zero edit's",
                amplitude_scale="alpha_L = a * m_L, m_L = the mean over the construction samples (C and non-C) of "
                                "the norm of the sample's thinking-prefix-region MEAN output vector of "
                                "layers.L.mlp.down_proj (the norm of the per-sample mean)")


def digest(domain: str) -> str:
    """sha256[:16] of the construction config (T1, C1 with the region rule incl. the end margin, minimum, random
    namespace, cap)."""
    return hashlib.sha256(json.dumps({"profile": "b32", "domain": domain, "T1": t1_cfg(domain), "C1": c1_cfg(domain),
                                      "c1_region": [C1_MIN_SPAN, C1_END_MARGIN, C1_REGION_MAX, C1_CLOSE_TOKENS],
                                      "min_mixed": MIN_MIXED, "random_ns": f"b32:{domain}:random", "cap": K.CAP},
                                     sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- C1 region rule
def c1_span(s: dict) -> int:
    """The number of leading completion tokens of material sample s usable as its C1 region (module doc)."""
    te, n, o = s.get("te"), int(s.get("n_tok") or 0), s["o"]
    if te is not None:
        return int(te) - C1_CLOSE_TOKENS
    if o in ("C", "W"):
        return n - 1
    return n


def c1_pairs(mat: dict, end_margin: int | None = None) -> list:
    """Mixed items: [{id, C: [(src, j)] usable C, W: [(src, j)] every usable non-C, R: R_i, neg_outcomes}] (the key
    'W' is the negative side rse.i2.build._c1_compute_encoded expects; it holds W AND T samples). end_margin: None =
    C1_END_MARGIN (the rule); 0 only for the 'lost to the margin' count of c1_region_stats."""
    m = C1_END_MARGIN if end_margin is None else int(end_margin)
    out = []
    for i in sorted(mat):
        use = [s for s in mat[i] if c1_span(s) >= C1_MIN_SPAN + m]
        c = [(s["src"], s["j"]) for s in use if s["o"] == "C"]
        neg = [s for s in use if s["o"] != "C"]
        if c and neg:
            out.append({"id": i, "C": c, "W": [(s["src"], s["j"]) for s in neg],
                        "R": min(C1_REGION_MAX, min(c1_span(s) for s in use) - m),
                        "neg_outcomes": {"W": sum(s["o"] == "W" for s in neg), "T": sum(s["o"] == "T" for s in neg)}})
    return out


def c1_region_stats(mat: dict) -> dict:
    """The C1 region record (candidates.json material.c1_region): per mixed item R_i, the distribution of R_i, and
    the mixed items lost to the end margin (mixed at span >= C1_MIN_SPAN, not mixed at span >= C1_MIN_SPAN +
    C1_END_MARGIN)."""
    pairs = c1_pairs(mat)
    rs = sorted(p["R"] for p in pairs)
    kept = {p["id"] for p in pairs}
    lost = sorted(p["id"] for p in c1_pairs(mat, end_margin=0) if p["id"] not in kept)

    def q(f):
        return rs[min(len(rs) - 1, int(f * (len(rs) - 1) + 0.5))] if rs else None
    dist = {"n": len(rs), "min": rs[0] if rs else None, "p10": q(0.10), "p25": q(0.25), "median": q(0.5),
            "p75": q(0.75), "p90": q(0.90), "max": rs[-1] if rs else None,
            "mean": round(sum(rs) / len(rs), 1) if rs else None,
            "at_region_max": sum(r == C1_REGION_MAX for r in rs)}
    return {"rule": dict(REGION_RULE), "n_mixed": len(pairs), "R_by_item": {p["id"]: p["R"] for p in pairs},
            "R_distribution": dist, "n_mixed_without_margin": len(pairs) + len(lost),
            "n_lost_to_end_margin": len(lost), "lost_to_end_margin": lost}


def mixed_count(mat: dict) -> int:
    return len(c1_pairs(mat))


def c1_plan(mat: dict, domain: str) -> tuple:
    """(pairs, check items) of C1 (seeded): check items = S items outside the mixed set with a C sample that has an
    answer region (rse.lcb.build.c1_check_items)."""
    pairs = c1_pairs(mat)
    check = LB.c1_check_items(mat, {p["id"] for p in pairs}, CHECK_ITEMS, f"b32:{_check_domain(domain)}:C1:split")
    return pairs, check


def encode_region(prompt_ids: list, completion: list, *, n_tok: int, te, o: str, R: int, close_ids: list) -> dict:
    """The C1 construction text of one sample: ids = prompt + completion[:R], region [n_prompt, n_prompt + R).
    BuildInfraError when the '</think>' ids are not C1_CLOSE_TOKENS long, the completion is not n_tok long, te is
    not just past '</think>', or R is outside 1..span."""
    from rse.i2 import train as TR
    close = [int(x) for x in close_ids]
    if len(close) != C1_CLOSE_TOKENS:
        raise TR.BuildInfraError(f"C1 region: '</think>' is {len(close)} token(s), the rule assumes "
                                 f"{C1_CLOSE_TOKENS}")
    comp = [int(x) for x in completion]
    if len(comp) != int(n_tok):
        raise TR.BuildInfraError(f"C1 region: the kept completion has {len(comp)} token ids, the record says "
                                 f"n_tok {n_tok}")
    if te is not None:
        t = int(te)
        if not C1_CLOSE_TOKENS <= t <= len(comp) or comp[t - C1_CLOSE_TOKENS:t] != close:
            raise TR.BuildInfraError(f"C1 region: think_end {te} is not just past the '</think>' ids {close}")
    span = c1_span({"te": te, "n_tok": n_tok, "o": o})
    if not 1 <= int(R) <= span:
        raise TR.BuildInfraError(f"C1 region: R {R} outside 1..{span} (the sample's span)")
    p = [int(x) for x in prompt_ids]
    R = int(R)
    ids = p + comp[:R]
    e = {"ids": ids, "labels": [-100] * len(p) + ids[len(p):], "n_prompt": len(p), "n_target": R,
         "truncated": o == "T", "answer_start": len(p), "answer_end": len(p) + R, "n_answer": R, "ends_stop": False,
         "region": "thinking_prefix"}
    TR._answer_slice(e)
    return e


def region_text(encoder, i: str, s: dict, R: int) -> dict:
    """encode_region from the shared rse.lcb.build.Encoder (prompt ids: server's or chat template; completion ids:
    the stage's kept token ids)."""
    from rse.i2 import train as TR
    comp = encoder.tokens.get(s["src"], {}).get((i, int(s["j"])))
    if comp is None:
        raise TR.BuildInfraError(f"no generated token ids for {i} j={s['j']} in stage {s['src']} (the stage must "
                                 "keep its token ids: keep_tokens)")
    return encode_region(encoder.prompt(i, s["src"]), comp, n_tok=s["n_tok"], te=s["te"], o=s["o"], R=R,
                         close_ids=encoder.close)


def c1_texts(mat: dict, pairs: list, check: list, encoder) -> tuple:
    """(texts, where, chk) for rse.i2.build._c1_compute_encoded: construction texts = thinking-prefix regions of
    every usable sample of every mixed item (side 'C' / 'W'), check texts = answer regions of the check samples."""
    texts, where = [], []
    for pi, p in enumerate(pairs):
        for side in ("C", "W"):
            for src, j in p[side]:
                where.append((pi, side))
                texts.append(region_text(encoder, p["id"], LB._sample(mat, p["id"], src, j), p["R"]))
    chk = [encoder.encode(x["id"], x["src"], x["j"], LB._sample(mat, x["id"], x["src"], x["j"])["te"]) for x in check]
    return texts, where, chk


# ---------------------------------------------------------------- profile
def t1_gpus(n_devs: int, total_gib=None) -> int:
    """T1's device count: 1 (spec F12, about 45 GiB at 32k on an 80 GiB card); $RSE_B32_T1_GPUS overrides (1..n)."""
    v = os.environ.get(T1_GPUS_ENV, "").strip()
    if v:
        if not v.isdigit() or not 1 <= int(v) <= max(1, n_devs):
            raise SystemExit(f"rse.b32.build: {T1_GPUS_ENV}={v!r} must be an integer in 1..{n_devs}")
        return int(v)
    return max(1, min(1, n_devs))


def too_few_msg(n: int, domain: str) -> str:
    return (f"rse.b32.build ({domain}): only {n} mixed S items (>= 1 usable C and >= 1 usable W or T sample, span >= "
            f"{C1_MIN_SPAN} + {C1_END_MARGIN} tokens) among the health samples, below the pre-stated minimum {MIN_MIXED}. Run the "
            f"optional extra sampling on S first (s-extra: zero adapter, {K.CAP} tokens, blocks {S_EXTRA_BLOCKS}; "
            f"scripts: RSE_B32_DOMAIN={domain} RSE_B32_S_EXTRA=1 bash scripts/rse/b32_02_build.sh), then build "
            "again. Nothing was built.")


def profile(domain: str) -> LB.BuildProfile:
    _check_domain(domain)
    return LB.BuildProfile(name=f"b32-{domain}", t1=t1_cfg(domain), c1=c1_cfg(domain), min_mixed=MIN_MIXED,
                           random_ns=f"b32:{domain}:random", digest=lambda: digest(domain),
                           c1_plan=lambda mat: c1_plan(mat, domain), c1_texts=c1_texts, mixed_count=mixed_count,
                           t1_gpus=t1_gpus, too_few_msg=lambda n: too_few_msg(n, domain), meta_tag=f"b32-{domain}",
                           material_cap=K.CAP, t1_gpus_env=T1_GPUS_ENV)


def build_lock_value(dom) -> dict:
    """The run-lock field 'b32_build' (added by build, verified by every later stage)."""
    return {"config_digest": profile(dom.name).digest(), "min_mixed": MIN_MIXED}


# ---------------------------------------------------------------- material, s_extra
def material_sources(run_dir: Path, dom, s_ids: list) -> tuple:
    """([(tag, Records restricted to S)], {tag: token-map loader}, provenance). The health records are restricted to
    S HERE, before anything reaches rse.lcb.build (which refuses any other id)."""
    from rse.b32 import common as CM
    from rse.b32 import health as H
    from rse.i2 import score as SC2
    P = CM.Paths(run_dir)
    s_ids = list(s_ids)
    sst = dom.health_stage("S")                       # math: health (S u E); code: health_s (T_S only)
    SC2.verify_complete(P.run / sst)
    H.headroom(run_dir, dom)                          # the health stages are those fixed with H / V (before any build)
    hl = H.view(run_dir, dom, sst)
    dom.check_stage_spec(hl.spec, dict(dom.health_stages())[sst], hl.dir)
    src = [("health", hl.records(s_ids))]
    tok = {"health": lambda: hl.tokens(s_ids)}
    info = {"domain": dom.name, "S_role": dom.role_names["S"], "S_sha256": CM.sha_ids(s_ids), "cap": K.CAP,
            "health_stage": sst, "health": hl.fingerprint(), "s_extra": None}
    if (P.s_extra / SC2.COMPLETE).exists():
        SC2.verify_complete(P.s_extra)
        hx = H.view(run_dir, dom, "s_extra", require_selection=False)
        dom.check_stage_spec(hx.spec, "S", hx.dir)
        if set(hx.blocks) & set(hl.blocks):
            raise SystemExit("rse.b32.build: s_extra reuses a health block")
        src.append(("s_extra", hx.records(s_ids)))
        tok["s_extra"] = lambda: hx.tokens(s_ids)
        info["s_extra"] = hx.fingerprint()
    elif (P.s_extra / "stage.json").exists():
        raise SystemExit("rse.b32.build: s_extra was started but is not complete (rerun s-extra to finish it)")
    return src, tok, info


def s_extra(run_dir: Path, dom, gpus: list, mock: bool, samples: int = S_EXTRA_SAMPLES) -> dict:
    """Optional extra zero-adapter samples on S only ('zS', cap 32,768, blocks from 2, token ids kept): more
    construction material when the health samples give < MIN_MIXED mixed items. Refused once candidates.json exists
    (the material is fixed by then); a complete s_extra is then reported as such (a resumed script)."""
    from rse.b32 import common as CM
    from rse.b32 import health as H
    from rse.b32 import lock as LK
    from rse.i2 import score as SC2
    LK.lock(Path(run_dir), dom, mock)
    P = CM.Paths(run_dir)
    if (P.build / "candidates.json").exists():
        if (P.s_extra / SC2.COMPLETE).exists():
            SC2.verify_complete(P.s_extra)
            return {"complete": True, "note": "s_extra is complete and the candidates were built from it"}
        raise SystemExit("rse.b32 s-extra: the candidates are already built from the existing material")
    dom.check_items(mock)
    H.require_gate(Path(run_dir), dom, mock)
    s_ids = list(dom.ids("S")["ids"])
    blocks = SC2.blocks_of(int(samples), K.COMPARISON_FIRST_BLOCK)
    ads = [{"name": S_EXTRA_ADAPTER, "kind": "zero", "samples": int(samples)}]
    return H.run_stage(Path(run_dir), dom, "s_extra", label="s_extra", role="S", ids=s_ids, adapters=ads,
                       blocks={S_EXTRA_ADAPTER: blocks}, selection=None, keep_tokens=True, gpus=list(gpus or []),
                       mock=mock)


# ---------------------------------------------------------------- build
def build(run_dir: Path, dom, mock: bool, gpus: list | None = None, ids_file: Path | None = None) -> dict:
    """{name: status} of T1, C1, R-T1, R-C1. Raises LB.TooFewMixed (CLI exit 7) before any token load and before the
    run lock records a construction when there are < MIN_MIXED mixed S items and no s_extra."""
    from rse import runlock as RL
    from rse.b32 import common as CM
    from rse.b32 import health as H
    from rse.b32 import lock as LK
    run_dir = Path(run_dir)
    LK.lock(run_dir, dom, mock)
    P = CM.Paths(run_dir)
    dom.check_items(mock)
    hg = H.require_gate(run_dir, dom, mock)
    s_ids = list(dom.ids("S")["ids"])
    if ids_file is not None:
        sub = [str(x) for x in json.loads(Path(ids_file).read_text())]
        dom.check_construction_ids(sub, s_ids, "build --ids-file")
        keep = set(sub)
        s_ids = [i for i in s_ids if i in keep]
    src, tok_loaders, info = material_sources(run_dir, dom, s_ids)
    info["ids_file_sha256"] = CM.sha_ids(s_ids) if ids_file is not None else None
    info["health_gate"] = hg
    prof = profile(dom.name)
    mat = LB.material(src, s_ids, cap=K.CAP)
    info["c1_region"] = c1_region_stats(mat)          # per item R_i, its distribution, mixed items lost to the margin
    print(f"[b32] C1 region: {info['c1_region']['n_mixed']} mixed S items ({info['c1_region']['n_lost_to_end_margin']}"
          f" lost to the {C1_END_MARGIN}-token end margin); R_i {info['c1_region']['R_distribution']}", flush=True)
    if not (P.build / "candidates.json").exists() and info["s_extra"] is None:
        n = prof.mixed_count(mat)                    # the TooFewMixed stop BEFORE the token files load
        if n < prof.min_mixed:                       # and before the run lock records a construction
            raise LB.TooFewMixed(prof.too_few_msg(n))
    RL.add(run_dir, "b32_build", build_lock_value(dom))
    enc_fn = None
    if not mock:
        token_maps = {t: f() for t, f in tok_loaders.items()}
        if not any(token_maps.values()):
            raise SystemExit("rse.b32.build: the health stage kept no token ids for S (keep_tokens); the token ids "
                             "are the construction texts")
        items = dom.items("S")
        miss = [i for i in s_ids if i not in items]
        if miss:
            raise SystemExit(f"rse.b32.build: {len(miss)} S item row(s) missing (e.g. {miss[0]})")
        items = {i: items[i] for i in s_ids}
        shared = {}

        def enc_fn(tok):                              # ONE encoder for T1 and C1 (rse.lcb.build pre_encode)
            if "e" not in shared:
                shared["e"] = LB.Encoder(tok, items, token_maps, s_ids)
            return shared["e"]
    cj = LB.build_all(P.build, mock, mat, s_ids, have_extra=info["s_extra"] is not None, info=info,
                      encoder_fn=enc_fn, iter1_run=None, gpus=gpus, log=lambda m: print(m, flush=True), prof=prof)
    return {r["name"]: r["status"] for r in cj["rows"]}


def _cj(run_dir: Path) -> dict:
    p = Path(run_dir) / "build" / "candidates.json"
    if not p.exists():
        raise SystemExit(f"rse.b32: {p} missing (run build first)")
    return json.loads(p.read_text())


def rows(run_dir: Path) -> dict:
    """{name: row} of build/candidates.json with absolute adapter paths (as rse.lcb.stage._rows)."""
    b = Path(run_dir) / "build"
    out = {}
    for r in _cj(run_dir)["rows"]:
        r = dict(r)
        if r.get("path"):
            r["path"] = str((b / r["name"] / Path(r["path"]).name).resolve())
        out[r["name"]] = r
    return out


def build_state(run_dir: Path) -> str:
    """'candidates' when T1 or C1 was built usable (status ok), else 'no_usable_candidate'."""
    rs = rows(run_dir)
    return "candidates" if any(rs.get(c, {}).get("status") == "ok" for c in K.CANDIDATES) else "no_usable_candidate"


def verify(run_dir: Path, dom, mock: bool) -> dict:
    """candidates.json of this run: the run lock's b32_build, this profile's digest and stage, the adapter digests."""
    from rse import runlock as RL
    from rse.i2 import build as B
    RL.verify(Path(run_dir), b32_build=build_lock_value(dom))
    cj = _cj(run_dir)
    prof = profile(dom.name)
    if cj.get("config_digest") != prof.digest() or cj.get("stage") != f"{prof.name}-build":
        raise SystemExit("rse.b32: build/candidates.json was built with another construction config or domain")
    B.verify_built(Path(run_dir) / "build", cj, mock)
    return cj


def estimate_build(run_dir: Path, dom) -> dict:
    return {"what": "build", "gpu_hours": None, "domain": dom.name, "note": BUILD_GPUH_NOTE}


# ---------------------------------------------------------------- CLI
def _print_estimate(r: dict) -> None:
    gh = r.get("gpu_hours")
    print(f"[b32] estimated cost of {r['what']}: {gh if gh is not None else '?'} GPU-h "
          f"({json.dumps({k: v for k, v in r.items() if k not in ('what', 'gpu_hours')}, default=str)})")


def cmd_s_extra(a) -> int:
    from rse.b32 import common as CM
    m = s_extra(Path(a.run_dir), CM.domain_of(a), CM.gpus(a.gpus), a.mock, samples=a.samples)
    return 2 if m.get("errors") else 0


def cmd_build(a) -> int:
    from rse.b32 import common as CM
    try:
        r = build(Path(a.run_dir), CM.domain_of(a), a.mock, CM.gpus(a.gpus), Path(a.ids_file) if a.ids_file else None)
    except LB.TooFewMixed as e:
        print(str(e), file=sys.stderr)
        return 7
    print(json.dumps(r))
    return 0


def cmd_build_state(a) -> int:
    from rse.b32 import common as CM
    from rse.b32 import lock as LK
    dom = CM.domain_of(a)
    LK.lock(Path(a.run_dir), dom, a.mock)
    verify(Path(a.run_dir), dom, a.mock)
    print(build_state(Path(a.run_dir)))
    return 0


def cmd_estimate_build(a) -> int:
    from rse.b32 import common as CM
    _print_estimate(estimate_build(Path(a.run_dir), CM.domain_of(a)))
    return 0


def cmd_estimate_s_extra(a) -> int:
    from rse.b32 import common as CM
    from rse.b32 import health as H
    from rse.b32 import lock as LK
    dom = CM.domain_of(a)
    LK.lock(Path(a.run_dir), dom, a.mock)
    s_ids = list(dom.ids("S")["ids"])
    _print_estimate(H.estimate(Path(a.run_dir), dom, s_ids, int(a.samples), what="s-extra"))
    return 0


def register(sub) -> None:
    """s-extra, build, build-state, estimate-build, estimate-s-extra (rse/b32/cli.py)."""
    from rse.b32 import common as CM
    for name, fn, gpu in (("s-extra", cmd_s_extra, True), ("build", cmd_build, True),
                          ("build-state", cmd_build_state, False), ("estimate-build", cmd_estimate_build, False),
                          ("estimate-s-extra", cmd_estimate_s_extra, False)):
        p = sub.add_parser(name)
        CM.add_common(p, gpu=gpu)
        if name == "build":
            p.add_argument("--ids-file", help="restrict construction to these S ids (any other id is refused)")
        if name in ("s-extra", "estimate-s-extra"):
            p.add_argument("--samples", type=int, default=S_EXTRA_SAMPLES, help="samples per S item (even)")
        p.set_defaults(func=fn)
