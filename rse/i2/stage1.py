"""iter-2 stage 1 orchestration (research-plan/iter-2/plan.md §3.2 - §3.4): subcommands of rse/i2/cli.py.

    prepare       run lock (iter-2 core: model, fingerprint, mock, backend, grader, item files, sets_i2, H_dev,
                  exclusions, iter-2 config), item files verified (hash only), held-out locations
    guard         guard v3 calibration + stability (rse.degen.run_calibration, the iter-1 rule) for THIS run
    build         T1 / C1 / F1 + matched randoms (rse.i2.build)                                    GPU
    screen        H_dev (frozen), 64k, 4 samples per adapter, 4 zero adapters x 4, items spread by shard   GPU
    select        the loose screening rule -> finalist.json (frozen digest) or the terminal 'no finalist'; once
                  finalist.json exists, select only verifies and returns it (screening.json is never rewritten)
    finalist-state  'finalist' / 'no_finalist' from the verified record (the scripts skip i2_02 / i2_03 on the latter)
    hconf-score   Hc_pool (1,200 items), base (zero adapter) x 2 samples at 64k, seed block 0 = the selection
                  samples; refused without a frozen finalist (the finalist is frozen before H_conf exists)  GPU
    hconf-freeze  hard = >= 1 W among those selection samples, exclusions by rule (+ an optional review made
                  before any confirmation trajectory), frozen with its hash
    confirm       H_conf at 120k: zero reference, finalist, its matched random (counts: rse.i2.config), seed
                  blocks from 1 (never the selection block 0); zero adapters on disjoint blocks          GPU
    gate          G1 (pass / reject / unresolved), the 64k-only flag, analysis/report.md
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from rse import config as C
from rse.i2 import config as K

ZERO_SCREEN = [f"z{k}" for k in range(K.SCREEN_ZERO_ADAPTERS)]
ZERO_CONF = [f"c{k}" for k in range(K.CONF_ZERO_ADAPTERS)]
ZSEL = "zsel"


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)


def _sealed(obj: dict) -> dict:
    body = {k: v for k, v in obj.items() if k != "record_sha256"}
    return dict(body, record_sha256=_sha(body))


def _load_sealed(p: Path, what: str) -> dict:
    if not Path(p).exists():
        raise SystemExit(f"rse.i2: {p} missing ({what})")
    d = json.loads(Path(p).read_text())
    if _sha({k: v for k, v in d.items() if k != "record_sha256"}) != d.get("record_sha256"):
        raise SystemExit(f"rse.i2: {p} was edited after it was written ({what})")
    return d


class Paths:
    def __init__(self, run_dir: Path):
        self.run = Path(run_dir)
        self.guard = self.run / "guard"
        self.calib = self.guard / "calibration_v3.json"
        self.build = self.run / "build"
        self.screen = self.run / "screen"
        self.finalist = self.run / "finalist.json"
        self.hconf = self.run / "hconf"
        self.hconf_screen = self.hconf / "screen"
        self.hconf_frozen = self.hconf / "frozen.json"
        self.confirm = self.run / "confirm"
        self.analysis = self.run / "analysis"


# ---------------------------------------------------------------- prepare / guard / build
def i2_config_digest() -> str:
    return _sha({"T1": K.T1, "C1": K.C1, "F1": K.F1, "caps": [K.CAP_64K, K.CAP_120K], "screen": [
        K.SCREEN_SAMPLES, K.SCREEN_ZERO_ADAPTERS, K.SCREEN_ZERO_SAMPLES, K.SCREEN_TRUNC_MAX_POINTS],
        "hconf": [K.HCONF_N, K.HCONF_SEED, K.HCONF_BASE_SAMPLES], "reject": K.REJECT_UPPER_POINTS})


def prepare(run_dir: Path, mock: bool, model_path: str | None, sets_i2: Path | None = None) -> dict:
    from fw01 import gen as G
    from rse import items as IT
    from rse import runlock as RL
    from rse import sets as SE
    from rse.i2 import exclusions as X
    from rse.i2 import sets2 as S2
    vf = SE.verify_files()
    if not vf["ok"]:
        raise SystemExit(f"rse.i2 prepare: role files do not match the manifest: {vf['problems']}")
    items = IT.verify()
    hdev = S2.load_hdev()
    rev = X.load_reviewed()
    hc = S2.load_hconf(sets_i2 or S2.MANIFEST2, extra_used={"H_dev": hdev["ids"],
                                                            "reviewed exclusions": [i["id"] for i in rev["items"]]})
    if not mock:
        S2.load_items(K.HCONF_ROLE)                 # the exported Hc_pool rows (hash check)
    from rse.cli import _location_problems
    bad, loc = _location_problems({"heldout_items": IT.heldout_dir(), "run_dir": str(run_dir)}, mock)
    if bad:
        raise SystemExit("rse.i2 prepare: held-out material is readable by the sandbox:\n  - " + "\n  - ".join(bad))
    tok_sha = None
    if mock:
        fp = f"mock:{C.MODEL}"
    else:
        from rsicore.config import resolve_model

        from rse import note as N
        ck = Path(resolve_model(str(model_path or C.MODEL)))
        fp = G.model_fingerprint(ck, False)
        tok_sha = N.tokenizer_fingerprint(ck)
        if os.environ.get(C.TOKENIZER_SHA_ENV) != tok_sha:
            raise SystemExit("rse.i2 prepare: RSE_TOKENIZER_SHA is not the checkpoint's tokenizer (common.sh sets it)")
    core = {"iteration": "iter-2 stage 1", "model": C.MODEL, "model_fingerprint": fp, "mock": bool(mock),
            "backend": C.gdn_backend(), "grader": G.grader_version(), "items_manifest_sha256": _sha(items),
            "tokenizer_sha256": tok_sha, "sets_sha256": SE.load()["sha256"], "sets_i2_sha256": hc["sha256"],
            "h_dev_sha256": hdev["sha256"], "exclusions_sha256": rev["items_sha256"], "i2_config": i2_config_digest()}
    lk = RL.create(Path(run_dir), core)
    return {"run_lock": str(RL.path(Path(run_dir))), "core_sha": lk["core_sha"], "locations": loc,
            "h_dev": len(hdev["ids"]), "hconf_pool": hc["n"]}


def lock_want(mock: bool) -> dict:
    """The run-lock core fields every stage re-derives and compares (impl-audit M5): model, backend, grader, tokenizer
    fingerprint (RSE_TOKENIZER_SHA, set by i2_common.sh from the checkpoint; None in mock), H_dev and exclusions."""
    from fw01 import gen as G
    from rse.i2 import exclusions as X
    from rse.i2 import sets2 as S2
    return {"mock": bool(mock), "i2_config": i2_config_digest(), "model": C.MODEL, "backend": C.gdn_backend(),
            "grader": G.grader_version(),
            "tokenizer_sha256": None if mock else os.environ.get(C.TOKENIZER_SHA_ENV),
            "h_dev_sha256": S2.load_hdev()["sha256"], "exclusions_sha256": X.load_reviewed()["items_sha256"]}


def lock(run_dir: Path, mock: bool) -> dict:
    from rse import runlock as RL
    lk = RL.load(Path(run_dir))
    if lk["core"].get("iteration") != "iter-2 stage 1":
        raise SystemExit(f"rse.i2: {run_dir} is not an iter-2 stage-1 run dir")
    return RL.verify(Path(run_dir), **lock_want(mock))


def guard(run_dir: Path, gpus: list, mock: bool) -> dict:
    from rse import degen as DEG
    lock(run_dir, mock)
    P = Paths(run_dir)
    mp = None if mock else C.MODEL
    r = DEG.run_calibration(P.guard, mp, gpus, mock, run_dir=Path(run_dir))
    if not r["stability_pass"]:
        raise SystemExit(f"rse.i2 guard: the stability check failed ({P.guard}/guard_stability.json)")
    return r


def build(run_dir: Path, mock: bool, gpus: list | None = None) -> dict:
    from rse.i2 import build as B
    lock(run_dir, mock)
    P = Paths(run_dir)
    sb = os.environ.get("RSE_I2_S_BASELINE")
    run1 = os.environ.get("RSE_I2_ITER1_RUN")
    if not mock and not sb and run1:
        sb = str(Path(run1) / B.S_BASELINE_REL)
    if not mock and not sb:
        raise SystemExit("rse.i2 build: set RSE_I2_ITER1_RUN (the iter-1 run dir) or RSE_I2_S_BASELINE")
    cj = B.build_all(P.build, mock, sb, run1, log=lambda m: print(m, flush=True), gpus=gpus)
    return {r["name"]: r["status"] for r in cj["rows"]}


# ---------------------------------------------------------------- scoring stages
def _rows(P: Paths) -> list:
    """build/candidates.json rows with each adapter path resolved inside THIS run dir (build/<name>/<file>): a moved or
    copied run dir never reads another run's adapter files."""
    cj = json.loads((P.build / "candidates.json").read_text())
    for r in cj["rows"]:
        if r.get("path"):
            r["path"] = str(P.build / r["name"] / Path(r["path"]).name)
    return cj["rows"]


def seed_layout(zero_names: list, zero_samples: int, cand_samples: int, first: int = K.COMPARISON_FIRST_BLOCK) -> dict:
    """Seed blocks of one comparison stage (rse.i2.config seed rules): zero adapter k gets its own consecutive blocks
    starting at `first` (past the selection blocks); every candidate and its matched random get the first
    cand_samples / 2 blocks from `first`, i.e. z0's blocks (common random numbers). {'zero': {name: blocks},
    'candidate': blocks}."""
    from rse.i2 import score as SC2
    nz = int(zero_samples) // K.BLOCK_N
    return {"zero": {z: SC2.blocks_of(int(zero_samples), first + k * nz) for k, z in enumerate(zero_names)},
            "candidate": SC2.blocks_of(int(cand_samples), first)}


def _adapters_screen(P: Paths) -> list:
    lay = seed_layout(ZERO_SCREEN, K.SCREEN_ZERO_SAMPLES, K.SCREEN_SAMPLES)
    out = []
    for r in _rows(P):
        out.append({"name": r["name"], "kind": "candidate", "samples": K.SCREEN_SAMPLES, "path": r.get("path"),
                    "art_digest": r.get("art_digest"), "edit": r.get("edit"), "status": r["status"],
                    "paired_with": r.get("paired_with"), "mock_skill": r.get("mock_skill", 0.0),
                    "blocks": lay["candidate"]})
    out += [{"name": z, "kind": "zero", "samples": K.SCREEN_ZERO_SAMPLES, "blocks": lay["zero"][z]} for z in ZERO_SCREEN]
    return out


def screen(run_dir: Path, gpus: list, mock: bool) -> dict:
    from rse.i2 import build as B
    from rse.i2 import score as SC2
    from rse.i2 import sets2 as S2
    lock(run_dir, mock)
    P = Paths(run_dir)
    B.verify_built(P.build, json.loads((P.build / "candidates.json").read_text()), mock)
    hdev = S2.load_hdev()
    return SC2.run(P.screen, label="screen", role="H_dev", ids=hdev["ids"], cap=K.CAP_64K, adapters=_adapters_screen(P),
                   gpus=gpus, mock=mock, guard_calib=P.calib, run_dir=Path(run_dir), orig_caps=K.ORIG_CAPS,
                   bf_caps=K.BF_CAPS, selection=K.SELECTION_BLOCKS["H_dev"], keep_tokens=K.KEEP_TOKENS["screen"])


def hdev_selection_seeds(ids: list) -> set:
    """(item, sample seed) of H_dev's selection samples (iter-0 zero_r0..r6, block 0 at seed 42; not records of this
    run): no screening sample may reuse one."""
    from rse.i2 import outcomes as O
    s = K.SELECTION_BLOCKS["H_dev"]
    return O.selection_seed_keys(ids, s["seed"], s["blocks"], s["block_n"])


def _ref(stage: Path, names: list):
    from rse.i2 import score as SC2
    recs = [SC2.records(stage, n) for n in names]
    p = recs[0]
    for r in recs[1:]:
        p = p.merged(r, "ref")
    return p


def length_summary(recs, ids) -> dict | None:
    """Descriptive generation-length summary of one model's samples on ids (n_tok of every sample; finished = finish
    'stop'): the after-training length record of the build (T1 vs the zero adapters, build t1_lengths 'length_after').
    Not used by any rule."""
    import numpy as np
    if recs is None:
        return None
    n = [int(s.get("n_tok") or 0) for i in ids for _, s in recs.samples.get(i, [])]
    fin = [int(s.get("n_tok") or 0) for i in ids for _, s in recs.samples.get(i, []) if s.get("finish") == "stop"]
    if not n:
        return None
    q = lambda x: {f"p{k}": float(np.percentile(x, k)) for k in (25, 50, 75, 90)} if x else None  # noqa: E731
    return {"n_samples": len(n), "mean_n_tok": float(np.mean(n)), "n_tok": q(n), "finished_share": len(fin) / len(n),
            "finished_n_tok": q(fin)}


def screening(run_dir: Path, n_boot: int = K.N_BOOT) -> dict:
    """Plan §3.2 loose rule: eligible = B point > 0, B point > its matched random's B point, truncation point rise
    <= 2 points; finalist = the highest B, ties -> the smaller norm (rel_total). An unusable adapter is the zero
    edit (B = 0: never eligible)."""
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    from rse.i2 import sets2 as S2
    P = Paths(run_dir)
    comp = SC2.verify_complete(P.screen)
    ids = S2.load_hdev()["ids"]
    ref = _ref(P.screen, ZERO_SCREEN)
    rows = {r["name"]: r for r in _rows(P)}
    usable = comp["usable"]
    idx = O.item_index(len(ids), n_boot, seed=2026)
    sel_seeds = hdev_selection_seeds(ids)
    from rse import sets as SE
    eb = set(SE.role("E_b"))
    ids_eb = [i for i in ids if i in eb]
    res = {}
    for c in K.CANDIDATES:
        rn = K.RANDOM_OF[c]
        cand = SC2.records(P.screen, c) if usable.get(c) else None
        rand = SC2.records(P.screen, rn) if usable.get(rn) else None
        rd = O.compare(cand, ref, ids, K.CAP_64K, random=rand if rand is not None else ref, idx=idx,
                       selection_seeds=sel_seeds)
        if rand is None:
            rd["random_B"] = 0.0
            rd["random_dC"] = 0.0
            rd["random_usable"] = False
        if c == "F1" and ids_eb:
            # descriptive only (impl-audit opus #13, winner's curse): F1 = iter-1's H_t03 was picked on its E_a hard
            # items, which are part of H_dev; its readout on the E_b part of H_dev alone is not affected by that pick.
            # The screening rule below uses the full H_dev readout, unchanged.
            reb = O.compare(cand, ref, ids_eb, K.CAP_64K, random=rand if rand is not None else ref,
                            idx=O.item_index(len(ids_eb), n_boot, seed=2028), selection_seeds=sel_seeds)
            f1_eb = {"n_items": len(ids_eb), "B": reb["B"], "dC": reb["dC"], "dW": reb["dW"], "dT": reb["dT"],
                     "random_B": reb["random_B"] if rand is not None else 0.0,
                     "note": "descriptive: F1 on the E_b-only part of H_dev (not used by the screening rule)"}
        B = rd["B"]["point"]
        el = bool(cand is not None and B > 0 and B > rd["random_B"] and rd["dT"]["point"] <= K.SCREEN_TRUNC_MAX_POINTS)
        res[c] = {"readout": rd, "eligible": el, "usable": cand is not None, "random": rn,
                  "rel_total": (rows[c].get("edit") or {}).get("rel_total")}
        if c == "F1" and ids_eb:
            res[c]["readout_E_b_only"] = f1_eb
    el = [c for c in K.CANDIDATES if res[c]["eligible"]]
    fin = None
    if el:
        fin = sorted(el, key=lambda c: (-res[c]["readout"]["B"]["point"], res[c]["rel_total"] or 0.0, c))[0]
    out = {"rule": {"eligible": "B point > 0 and B point > matched random's B point and dT point <= "
                                f"{K.SCREEN_TRUNC_MAX_POINTS} points", "finalist": "highest B; ties: smaller rel_total"},
           "h_dev_sha256": S2.load_hdev()["sha256"], "n_items": len(ids), "cap": K.CAP_64K, "candidates": res,
           "seeds": {"selection": K.SELECTION_BLOCKS["H_dev"],
                     "blocks": {a["name"]: a.get("blocks") for a in
                                json.loads((P.screen / "stage.json").read_text())["spec"]["adapters"]}},
           "finalist": fin, "screen_complete_sha256": _sha_file(P.screen / SC2.COMPLETE)}
    lens = {"zero_pooled": length_summary(ref, ids)}
    for c in K.CANDIDATES:
        for m in (c, K.RANDOM_OF[c]):
            if m not in lens:
                lens[m] = length_summary(SC2.records(P.screen, m) if usable.get(m) else None, ids)
    out["lengths"] = {"note": "descriptive only (not used by the screening rule): n_tok of every H_dev sample at 64k",
                      "models": lens}
    _dump(P.screen / "screening.json", out)
    return out


def select(run_dir: Path, mock: bool, n_boot: int = K.N_BOOT) -> dict:
    """Once a finalist record exists it is returned (verified) and screening.json is NOT recomputed or rewritten (a
    rerun with another --n-boot would otherwise change the screening record the finalist was frozen on)."""
    lock(run_dir, mock)
    P = Paths(run_dir)
    if P.finalist.exists():
        return finalist(run_dir, mock)
    sc = screening(run_dir, n_boot)
    fin = sc["finalist"]
    if fin is None:
        rec = {"finalist": None, "terminal": "no_finalist", "screening_sha256": _sha_file(P.screen / "screening.json")}
    else:
        rows = {r["name"]: r for r in _rows(P)}
        dep = json.loads((P.screen / "deployed_adapters.json").read_text())
        rn = K.RANDOM_OF[fin]
        rec = {"finalist": fin, "terminal": None, "random": rn,
               "adapter": {"path": str(Path(rows[fin]["path"]).relative_to(P.run)), "art_digest": rows[fin]["art_digest"],
                           "file_sha256": _sha_file(Path(rows[fin]["path"])), "deployed_digest": dep.get(fin)},
               "random_adapter": {"path": str(Path(rows[rn]["path"]).relative_to(P.run)) if rows[rn].get("path") else None,
                                  "art_digest": rows[rn].get("art_digest"),
                                  "file_sha256": _sha_file(Path(rows[rn]["path"])) if rows[rn].get("path") else None,
                                  "deployed_digest": dep.get(rn), "status": rows[rn]["status"]},
               "screening_sha256": _sha_file(P.screen / "screening.json")}
    rec = _sealed(dict(rec, created=time.strftime("%F %T")))
    _dump(P.finalist, rec)
    return rec


def finalist(run_dir: Path, mock: bool) -> dict:
    """The frozen finalist; refused if the screening record it was frozen on changed, or its adapter (file, digest)
    changed since the screening froze it."""
    from rse.i2 import build as B
    P = Paths(run_dir)
    rec = _load_sealed(P.finalist, "the finalist record of the screening (select)")
    sp = P.screen / "screening.json"
    if not sp.exists() or _sha_file(sp) != rec.get("screening_sha256"):
        raise SystemExit(f"rse.i2: {sp} is missing or changed after the finalist was frozen on it: refused")
    if rec["finalist"] is None:
        if rec.get("terminal") != "no_finalist":
            raise SystemExit(f"rse.i2: {P.finalist}: no finalist and no terminal record")
        return rec
    a = rec["adapter"]
    p = P.run / a["path"]
    if not p.exists() or _sha_file(p) != a["file_sha256"] or B._digest(p, mock) != a["art_digest"]:
        raise SystemExit(f"rse.i2: the finalist {rec['finalist']}'s adapter {p} changed after it was frozen "
                         "(digest / file hash): refused")
    ra = rec["random_adapter"]
    if ra.get("path") and (not (P.run / ra["path"]).exists() or _sha_file(P.run / ra["path"]) != ra["file_sha256"]):
        raise SystemExit(f"rse.i2: the matched random {rec['random']}'s adapter changed after the finalist was frozen")
    return rec


def hconf_score(run_dir: Path, gpus: list, mock: bool, sets_i2: Path | None = None) -> dict:
    from rse.i2 import exclusions as X
    from rse.i2 import score as SC2
    from rse.i2 import sets2 as S2
    lock(run_dir, mock)
    P = Paths(run_dir)
    fin = require_finalist(run_dir, mock, "hconf-score")
    hc = S2.load_hconf(sets_i2 or S2.MANIFEST2, extra_used={
        "H_dev": S2.load_hdev()["ids"], "reviewed exclusions": [i["id"] for i in X.load_reviewed()["items"]]})
    from rse import runlock as RL
    if RL.load(Path(run_dir))["core"]["sets_i2_sha256"] != hc["sha256"]:
        raise SystemExit("rse.i2 hconf-score: the Hc_pool draw is not the run lock's")
    sel = K.SELECTION_BLOCKS[K.HCONF_ROLE]
    ads = [{"name": ZSEL, "kind": "zero", "samples": K.HCONF_BASE_SAMPLES, "blocks": list(sel["blocks"])}]
    fa = P.hconf / "finalist_at_start.json"
    if fa.exists() and json.loads(fa.read_text())["finalist_record_sha256"] != fin["record_sha256"]:
        raise SystemExit(f"rse.i2 hconf-score: {fa}: the H_conf screen was started under another finalist record")
    if not fa.exists():
        _dump(fa, {"finalist_record_sha256": fin["record_sha256"], "created": time.strftime("%F %T")})
    return SC2.run(P.hconf_screen, label="hconf", role=K.HCONF_ROLE, ids=hc["ids"], cap=K.CAP_64K, adapters=ads,
                   gpus=gpus, mock=mock, guard_calib=P.calib, run_dir=Path(run_dir), orig_caps=K.ORIG_CAPS,
                   bf_caps=K.BF_CAPS, selection=None, keep_tokens=K.KEEP_TOKENS["hconf"])


def require_finalist(run_dir: Path, mock: bool, what: str) -> dict:
    """H_conf exists only for a frozen finalist (plan §3.3: the finalist is frozen before H_conf is drawn and scored):
    a verified finalist record with a finalist; refused before select or after the terminal 'no finalist'."""
    P = Paths(run_dir)
    if not P.finalist.exists():
        raise SystemExit(f"rse.i2 {what}: no finalist record ({P.finalist}): run the screening and select first "
                         "(the finalist is frozen before H_conf exists)")
    fin = finalist(run_dir, mock)
    if fin["finalist"] is None:
        raise SystemExit(f"rse.i2 {what}: the screening ended with the terminal 'no finalist': there is nothing to "
                         "confirm (no H_conf is drawn)")
    return fin


def hconf_freeze(run_dir: Path, mock: bool, review: Path | None = None) -> dict:
    from rse.i2 import exclusions as X
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    from rse.i2 import sets2 as S2
    lock(run_dir, mock)
    P = Paths(run_dir)
    fin = require_finalist(run_dir, mock, "hconf-freeze")
    if P.hconf_frozen.exists():
        rec = _load_sealed(P.hconf_frozen, "frozen H_conf")
        if review is not None and rec.get("review_sha256") != X.load_reviewed(review)["items_sha256"]:
            raise SystemExit("rse.i2 hconf-freeze: H_conf is frozen with another review")
        return rec
    if (P.confirm / "stage.json").exists():
        raise SystemExit("rse.i2 hconf-freeze: the confirmation stage has started: H_conf can no longer be frozen "
                         "(a review must come before any confirmation trajectory)")
    SC2.verify_complete(P.hconf_screen)
    spec = json.loads((P.hconf_screen / "stage.json").read_text())["spec"]
    fa = P.hconf / "finalist_at_start.json"
    if not fa.exists() or json.loads(fa.read_text())["finalist_record_sha256"] != fin["record_sha256"]:
        raise SystemExit("rse.i2 hconf-freeze: the H_conf screen was not started under the frozen finalist record")
    sel_spec = K.SELECTION_BLOCKS[K.HCONF_ROLE]
    zs = SC2.spec_adapter(P.hconf_screen, ZSEL)
    if zs is None or zs.get("blocks") != list(sel_spec["blocks"]) or int(spec["seed"]) != int(sel_spec["seed"]) \
            or int(spec.get("block_n", 0)) != int(sel_spec["block_n"]):
        raise SystemExit(f"rse.i2 hconf-freeze: the selection screen's seed blocks ({zs}) are not the declared "
                         f"selection blocks {sel_spec}")
    sel = SC2.records(P.hconf_screen, ZSEL)
    ids = sorted(sel.samples)
    if _sha(sorted(ids)) != spec["ids_sha256"]:
        raise SystemExit("rse.i2 hconf-freeze: the selection records do not cover the Hc_pool items")
    hard = O.select_hard(sel, ids, K.CAP_64K)
    items = {i: {"id": i, "prompt": "", "reference": ""} for i in hard} if mock else S2.load_items(K.HCONF_ROLE)
    rev = X.load_reviewed(review) if review is not None else None
    res = X.apply(hard, items, {i: [s for _, s in sel.samples[i]] for i in hard}, rev)
    rec = _sealed({"ids": res["kept"], "sha256": S2.sha_ids(res["kept"]), "n_pool": len(ids), "n_hard": len(hard),
                   "excluded": res["excluded"], "rules": res["rules"],
                   "review_sha256": rev["items_sha256"] if rev else None,
                   "selection": {"stage_dir": str(P.hconf_screen.relative_to(P.run)),
                                 "stage_sha256": _sha_file(P.hconf_screen / "stage.json"),
                                 "complete_sha256": _sha_file(P.hconf_screen / SC2.COMPLETE), "model": ZSEL,
                                 "samples_per_item": K.HCONF_BASE_SAMPLES,
                                 "seed": int(spec["seed"]), "block_n": int(spec["block_n"]),
                                 "blocks": list(zs["blocks"]),
                                 "sample_seeds": sorted({s for _, s in sel.seed_keys()})},
                   "finalist_record_sha256": fin["record_sha256"],
                   "created": time.strftime("%F %T")})
    _dump(P.hconf_frozen, rec)
    return rec


def hconf(run_dir: Path, fin: dict | None = None) -> dict:
    """The frozen H_conf; its selection stage dir is relative to the run dir (a moved / copied run dir reads its own),
    unchanged since the freeze, and (given the frozen finalist record) frozen under that finalist."""
    from rse.i2 import score as SC2
    P = Paths(run_dir)
    rec = _load_sealed(P.hconf_frozen, "frozen H_conf (hconf-freeze)")
    sd = selection_dir(P, rec)
    if _sha_file(sd / "stage.json") != rec["selection"]["stage_sha256"] or \
            _sha_file(sd / SC2.COMPLETE) != rec["selection"]["complete_sha256"]:
        raise SystemExit("rse.i2: the selection stage of H_conf changed after the freeze")
    if fin is not None and rec.get("finalist_record_sha256") != fin["record_sha256"]:
        raise SystemExit("rse.i2: H_conf was frozen under another finalist record")
    return rec


def selection_dir(P: Paths, rec: dict) -> Path:
    sd = Path(rec["selection"]["stage_dir"])
    if sd.is_absolute() or ".." in sd.parts:
        raise SystemExit(f"rse.i2: hconf/frozen.json selection stage_dir {sd} must be relative to the run dir")
    return P.run / sd


def confirm(run_dir: Path, gpus: list, mock: bool) -> dict:
    from rse.i2 import score as SC2
    lk = lock(run_dir, mock)
    P = Paths(run_dir)
    fin = finalist(run_dir, mock)
    if fin["finalist"] is None:
        print(json.dumps({"terminal": "no_finalist", "confirmation": "not run"}))
        return {"terminal": "no_finalist"}
    hc = hconf(run_dir, fin)
    cnt = K.confirmation_counts()
    rows = {r["name"]: r for r in _rows(P)}
    f, rn = fin["finalist"], fin["random"]
    if rows[f]["art_digest"] != fin["adapter"]["art_digest"]:
        raise SystemExit(f"rse.i2 confirm: build/candidates.json digest of {f} != the frozen finalist's")
    if rows[rn].get("art_digest") != fin["random_adapter"].get("art_digest") or \
            rows[rn]["status"] != fin["random_adapter"].get("status"):
        raise SystemExit(f"rse.i2 confirm: build/candidates.json digest / status of {rn} != the frozen matched random's")
    sel = confirm_selection(hc)
    per = int(cnt["ref_samples"]) // K.CONF_ZERO_ADAPTERS
    lay = seed_layout(ZERO_CONF, per, int(cnt["finalist_samples"]))
    if int(cnt["random_samples"]) != int(cnt["finalist_samples"]):
        raise SystemExit("rse.i2 confirm: the matched random must have the finalist's sample count (same seed blocks)")
    ads = [{"name": f, "kind": "candidate", "samples": int(cnt["finalist_samples"]), "path": rows[f]["path"],
            "art_digest": rows[f]["art_digest"], "edit": rows[f].get("edit"), "status": rows[f]["status"],
            "mock_skill": rows[f].get("mock_skill", 0.0), "blocks": lay["candidate"]},
           {"name": rn, "kind": "candidate", "samples": int(cnt["random_samples"]), "path": rows[rn].get("path"),
            "art_digest": rows[rn].get("art_digest"), "edit": rows[rn].get("edit"), "status": rows[rn]["status"],
            "paired_with": f, "mock_skill": rows[rn].get("mock_skill", 0.0), "blocks": lay["candidate"]}]
    ads += [{"name": z, "kind": "zero", "samples": per, "blocks": lay["zero"][z]} for z in ZERO_CONF]
    cp = P.confirm / "counts.json"
    want = dict(cnt, run_lock_core_sha=lk["core_sha"])
    if cp.exists() and json.loads(cp.read_text()) != json.loads(json.dumps(want)):
        raise SystemExit(f"rse.i2 confirm: {cp} records other sample counts / margin; a started stage keeps its counts")
    _dump(cp, want)
    return SC2.run(P.confirm, label="confirm", role=K.HCONF_ROLE, ids=hc["ids"], cap=K.CAP_120K, adapters=ads,
                   gpus=gpus, mock=mock, guard_calib=P.calib, run_dir=Path(run_dir), orig_caps=K.ORIG_CAPS,
                   bf_caps=K.BF_CAPS, selection=sel, keep_tokens=K.KEEP_TOKENS["confirm"])


def confirm_selection(hc: dict) -> dict:
    """The seed scheme of H_conf's selection samples as frozen in hconf/frozen.json (must be the declared one)."""
    s = hc["selection"]
    want = K.SELECTION_BLOCKS[K.HCONF_ROLE]
    got = {"seed": s.get("seed"), "blocks": s.get("blocks"), "block_n": s.get("block_n")}
    if got != {k: want[k] for k in ("seed", "blocks", "block_n")}:
        raise SystemExit(f"rse.i2: hconf/frozen.json records selection seeds {got}, not the declared {want}")
    return dict(got, source=want["source"])


# ---------------------------------------------------------------- gate G1
def g1(rd: dict, margin: float) -> dict:
    """Plan §3.3 in the table's order: pass (all three) -> reject (dC upper < +5) -> unresolved."""
    conds = {"L_lower_gt_0": rd["L"]["lo"] > 0, "vs_random_lower_gt_0": rd["vs_random_dC"]["lo"] > 0,
             "truncation_non_inferior": rd["dT"]["hi"] <= margin}
    if all(conds.values()):
        v = "pass"
    elif rd["dC"]["hi"] < K.REJECT_UPPER_POINTS:
        v = "reject"
    else:
        v = "unresolved"
    return {"verdict": v, "conditions": conds, "margin": margin,
            "overlap_note": "pass with dC upper < +5" if v == "pass" and rd["dC"]["hi"] < K.REJECT_UPPER_POINTS else None}


def flag_64k_only(rd64: dict, rd: dict, verdict: str) -> dict:
    """Plan §3.4 'effect only at 64k, gone at 120k': raised only when the 64k prefix readout shows dC lower > 0 AND
    the 120k verdict is 'reject' (dC upper < +5: no measurable gain at 120k). When the 120k result is 'unresolved'
    (imprecise), it is 'pending' (judge again after adding samples / items), never a length-mechanism conclusion."""
    at64 = bool(rd64["dC"]["lo"] > 0)
    return {"flag": bool(at64 and verdict == "reject"),
            "pending": bool(at64 and verdict == "unresolved" and not rd["dC"]["lo"] > 0)}


def g1_notes(rd: dict, verdict: str) -> list:
    """Descriptive notes next to the G1 verdict (the rule is unchanged)."""
    notes = []
    if verdict == "unresolved" and rd["L"]["hi"] <= 0:
        notes.append("L 的上界 ≤ 0：在这个效应下加样本也无法使 L 的下界 > 0（规则的下一步只有加样本或题；花费之前由用户决定）")
    if verdict == "unresolved" and rd["vs_random_dC"]["hi"] <= 0:
        notes.append("入围者 − 匹配随机的 ΔC 上界 ≤ 0")
    return notes


def check_confirm_stage(P: Paths, fin: dict) -> None:
    """The confirmation stage was scored with the frozen finalist's and matched random's digests (impl-audit opus
    #16): a finalist.json / build replaced after a completed confirmation is refused."""
    from rse.i2 import score as SC2
    for name, a in ((fin["finalist"], fin["adapter"]), (fin["random"], fin["random_adapter"])):
        sa = SC2.spec_adapter(P.confirm, name)
        if sa is None or sa.get("art_digest") != a.get("art_digest"):
            raise SystemExit(f"rse.i2 gate: confirm/stage.json scored {name} with digest "
                             f"{(sa or {}).get('art_digest')}, the frozen record has {a.get('art_digest')}: refused")


def gate(run_dir: Path, mock: bool, n_boot: int = K.N_BOOT) -> dict:
    from rse.i2 import outcomes as O
    from rse.i2 import report as RP
    from rse.i2 import score as SC2
    lock(run_dir, mock)
    P = Paths(run_dir)
    fin = finalist(run_dir, mock)              # also: screening.json unchanged since the finalist was frozen on it
    scr = json.loads((P.screen / "screening.json").read_text())
    out = {"screening": scr, "finalist": fin, "mock": bool(mock)}
    if fin["finalist"] is None:
        out.update(verdict="no_finalist", next="plan §3.4: run the pre-registered follow-up branches (T2, T3, C2, C3) "
                                                "once; otherwise report to the user")
    else:
        hc = hconf(run_dir, fin)
        comp = SC2.verify_complete(P.confirm)
        check_confirm_stage(P, fin)
        cnt = json.loads((P.confirm / "counts.json").read_text())
        ids = hc["ids"]
        ref = _ref(P.confirm, ZERO_CONF)
        f, rn = fin["finalist"], fin["random"]
        cand = SC2.records(P.confirm, f) if comp["usable"].get(f) else None
        rand = SC2.records(P.confirm, rn) if comp["usable"].get(rn) else None
        sel = SC2.records(selection_dir(P, hc), hc["selection"]["model"])
        idx = O.item_index(len(ids), n_boot, seed=2027)
        rd = O.compare(cand, ref, ids, K.CAP_120K, random=rand if rand is not None else ref,
                       ni_margin=float(cnt["ni_margin_points"]), selection=sel, idx=idx)
        rd64 = O.compare(cand, ref, ids, K.CAP_64K, random=rand if rand is not None else ref,
                         ni_margin=float(cnt["ni_margin_points"]), selection=sel, idx=idx)
        verdict = g1(rd, float(cnt["ni_margin_points"]))
        fl = flag_64k_only(rd64, rd, verdict["verdict"])
        nxt = {"pass": ("finalist T1: stop and ask the user whether self-training may become an editor operation"
                        if f == "T1" else "stage 2 (plan §4)"),
               "reject": "plan §3.4: run the pre-registered follow-up branches once; otherwise report to the user",
               "unresolved": "add samples or items only, then judge again; never write 'no headroom'"}[verdict["verdict"]]
        if fl["flag"]:
            nxt += "; the effect is present at 64k but gone at 120k: report it as a length mechanism, not a capability gain"
        if fl["pending"]:
            nxt += "; 64k shows dC lower > 0 while 120k is unresolved: the 64k-only question is pending, not answered"
        out.update(verdict=verdict["verdict"], g1=verdict, readout_120k=rd, readout_64k=rd64, flag_64k_only=fl["flag"],
                   flag_64k_only_pending=fl["pending"], notes=g1_notes(rd, verdict["verdict"]),
                   counts=cnt, h_conf={"n": len(ids), "sha256": hc["sha256"], "n_hard": hc["n_hard"],
                                       "n_pool": hc["n_pool"], "n_excluded": len(hc["excluded"])},
                   usable={"finalist": cand is not None, "random": rand is not None}, next=nxt)
    _dump(P.analysis / "gate.json", out)
    (P.analysis / "report.md").write_text(RP.stage1_md(out))
    return out


# ---------------------------------------------------------------- CLI
def _gpus(s: str) -> list:
    return [int(x) for x in s.split(",") if x.strip()]


def add_parsers(sub) -> None:
    for name in ("prepare", "guard", "build", "screen", "select", "hconf-score", "hconf-freeze", "confirm", "gate",
                 "export-hconf-items", "stage-state", "finalist-state"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir")
        p.add_argument("--gpus", default="0,1,2,3,4,5,6")
        p.add_argument("--mock", action="store_true")
        p.add_argument("--model-path")
        p.add_argument("--n-boot", type=int, default=K.N_BOOT)
        p.add_argument("--review", help="hconf-freeze: a reviewed exclusion list of H_conf items (made from the base "
                                        "selection samples only, before any confirmation trajectory)")
        p.add_argument("--sets-i2", help="Hc_pool manifest (default rse/data/sets_i2.json)")
        p.add_argument("--stage")


def dispatch(a) -> int:
    rd = Path(a.run_dir) if a.run_dir else None
    si = Path(a.sets_i2) if getattr(a, "sets_i2", None) else None
    if a.cmd == "export-hconf-items":
        from rse.i2 import sets2 as S2
        print(json.dumps(S2.export_items()))
        return 0
    if a.cmd == "stage-state":
        from rse.i2 import score as SC2
        try:
            SC2.verify_complete(Path(a.stage))
            print("complete")
            return 0
        except SystemExit:
            print("incomplete")
            return 1
    if rd is None:
        raise SystemExit("--run-dir is required")
    if a.cmd == "finalist-state":
        # i2_02 / i2_03 / i2_04: 'finalist' or 'no_finalist' from the VERIFIED finalist record (exit 0); anything
        # else (no record, an edited record, a changed screening record or adapter) exits non-zero
        lock(rd, a.mock)
        print("no_finalist" if finalist(rd, a.mock)["finalist"] is None else "finalist")
        return 0
    if a.cmd == "prepare":
        print(json.dumps(prepare(rd, a.mock, a.model_path, si)))
    elif a.cmd == "guard":
        print(json.dumps(guard(rd, _gpus(a.gpus), a.mock), default=str))
    elif a.cmd == "build":
        print(json.dumps(build(rd, a.mock, _gpus(a.gpus))))
    elif a.cmd == "screen":
        m = screen(rd, _gpus(a.gpus), a.mock)
        return 2 if m.get("errors") else 0
    elif a.cmd == "select":
        r = select(rd, a.mock, a.n_boot)
        print(json.dumps({"finalist": r["finalist"], "terminal": r["terminal"]}))
    elif a.cmd == "hconf-score":
        m = hconf_score(rd, _gpus(a.gpus), a.mock, si)
        return 2 if m.get("errors") else 0
    elif a.cmd == "hconf-freeze":
        r = hconf_freeze(rd, a.mock, Path(a.review) if a.review else None)
        print(json.dumps({"n_pool": r["n_pool"], "n_hard": r["n_hard"], "n_kept": len(r["ids"]),
                          "n_excluded": len(r["excluded"])}))
    elif a.cmd == "confirm":
        m = confirm(rd, _gpus(a.gpus), a.mock)
        return 2 if m.get("errors") else 0
    elif a.cmd == "gate":
        r = gate(rd, a.mock, a.n_boot)
        print(json.dumps({"verdict": r["verdict"], "flag_64k_only": r.get("flag_64k_only")}))
    return 0
