"""rchain final evaluation (spec section 9): once, after the chain stopped, M_final (M_0 plus every accepted edit),
two random controls and M_0 on the final role (math G_final: 300 never-scored items outside G_1..G_5 and Hc_pool,
rse.rchain.folds; NOT E_b, which iter-1 selection touched (impl audit finding 1); code L_E, 282 LiveCodeBench v6, used
by nothing else in the chain and touched by no iter-1 selection), with the rse.b32 design and its strict levels.

Controls (impl audit finding 4): R_final = M_0 + the matched random of every accepted edit (PATH-matched: the random
partner of each accepted edit, an unselected draw) and R_sel = M_0 + the gate-best random of every accepted generation
(SELECTION-matched: the random that won its generation's gate among the gated randoms, as the accepted edit won among
the gated candidates). The strict rule uses the stricter control R_sel; R_final is reported. Both are served in the
SAME concurrent stage (--max-loras 6). Recipe baseline (switch baseline=on): BL_SD_t02 built on M_0, reported only.

Serving decision. Reference drift between separate launches is about 1 point, so the comparison must be concurrent:
M_final and R_final are served as STACKED ADAPTERS on M_0 (ranks of the accepted LoRA factors from R/edits
concatenated per module, as fw01.e1.concat_adapters; R_final the same over the matched randoms) next to the M_0 zero
adapters in ONE scoring stage (every adapter on every replica, items sharded by item, within-replica comparison,
interleaved requests). A merged M_final checkpoint could not share replicas with M_0 (one base per vLLM server). The
stacked rank can exceed 64: --max-lora-rank = lora_code.primitives.lora.padded_rank(max stacked rank) (<= 320 for 5
edits of rank 64; > 512 refused), --max-loras 4 (M_final, R_final, zero, guard tiny), and the rows carry tau_cap =
1.1**n - 1 (triangle bound of n edits each <= 0.1 of its own base) for the served-norm check of the export. LoRA
buffers of a larger rank shrink the KV pool: concurrency = the chain value when the rank stays 64, else
max(4, floor(0.75 x value / 4) x 4) ($RSE_RCHAIN_FINAL_CONCURRENCY overrides, recorded). The merged checkpoints' bf16
rounding (merge_report max_realised_rel_err per accepted edit) is recorded with the verdict. Every final stage uses
the same serving flags (the runtime identity is locked once per run dir). The final evaluates the STACKED adapters on
M_0 (the exact linear sum of the accepted LoRA factors), not the sequentially bf16-merged checkpoints the chain ran on
(finding 5): the per-generation merge errors and their warnings are reported next to the verdict.

Steps (each resumable; final/state.json lists the finished ones):
    lock       final/run_lock.json (iteration 'rchain_final'; core: chain core sha, chain.json hash at the start,
               M_0 path / fingerprint, mock, backend, cap, concurrency, final role, accepted generations, stacked
               max rank, max_lora_rank)
    guard      guard v3 calibration on M_0: a copy of gens/g01/guard when generation 1 served M_0 (the normal case),
               else a fresh calibration
    adapters   final/adapters/M_final.<ext>, R_final.<ext> (digests of every part verified against chain.json)
    selection  final/selection: M_0 zero adapter, seed blocks [0, 1] (4 samples per item) on the final role
    freeze     final/frozen.json (sealed): H = items with >= 1 non-C selection sample at 32,768, V = the rest
    H          final/H: zT [2..5] + zC [6..9] (pooled reference, 16 per item), M_final [2..5], R_final [2..5]
    V          final/V: M_final, R_final, zV on [2..5] (8 per item); skipped when V is empty
    judge      rse.b32.gate.judge: pass iff one-sided 97.5% lower bound of dC_H(M_final - M_0) > 0 AND lower bound of
               dC_H(M_final) - dC_H(R_sel) > 0 AND one-sided 95% lower bound of dC_V > -3 points (the same judge
               against R_final is reported as the path-matched readout) -> final/final.json (sealed) + report.md
A finished final (final.json present) is returned as it is: a rerun never rewrites it (finding 9).
Composition (finding 3): accepted edits split into model-written / seed-like (generation-1 editor edits matching the
seed family) / scripted seed, with the chain's seed mode and whether the prior-evidence note was present.
No accepted edit -> final.json {verdict 'no_accepted_edit'}, no GPU work. A chain that has not stopped -> exit 4.
Mock: RSE_RCHAIN_MOCK_FINAL 'pass' -> M_final +0.25, R_final 0.0; 'fail' -> both 0.0 (rse.rchain.mock).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

from rse.rchain import config as K

MAX_LORAS = 6                                   # M_final, R_final, R_sel, baseline, zero, guard tiny
RANK_LIMIT = 512
IDX_SEED_H, IDX_SEED_V = 5032, 5033
IDX_SEED_ALL = 5034
PRIMARY_RULE = ("primary (review round 2, item 1): equal-item-weight dC@32k over ALL final items (H and V), paired by "
                "item; every model 8 samples per item on seed blocks 2-5 (M_0 = zT on H and zV on V; the selection "
                "blocks 0-1 never enter the estimate); by-item bootstrap. pass = one-sided 97.5% lower bound of "
                "dC_all(M_final - M_0) > 0 AND of dC_all(M_final - R_sel) > 0 AND the V non-inferiority check (one-sided "
                "95% lower bound of dC_V > -3 points); reject = upper bound of dC_all(M_final - M_0) <= 0 or the V check "
                "fails; else unresolved; undecidable when a primary model or a part of R_sel is missing or unusable")
M_FINAL, R_FINAL, R_SEL = "M_final", "R_final", "R_sel"
BASELINE = K.BASELINE_NAME
LABEL_H, LABEL_V = "rchain_final_H", "rchain_final_V"
LOCK_FROZEN = "rchain_final_frozen"
STEPS = ("lock", "guard", "adapters", "selection", "freeze", "H", "V", "judge")
VERDICT_EN = {"pass": "pass: on ALL final items M_final gains over M_0 and over R_sel at the fixed 32k budget, "
                      "solved items kept",
              "reject": "reject: no gain on all items (upper bound of dC_all(M_final - M_0) <= 0) or the V check fails",
              "unresolved": "unresolved: not precise enough",
              "undecidable": "undecidable: a primary model or a part of the strict control R_sel is missing or "
                             "unusable (never replaced by R_final)",
              "no_accepted_edit": "no accepted edit: M_final = M_0, nothing to evaluate"}


def _exit(code: int, msg: str):
    print(msg, file=sys.stderr)
    raise SystemExit(code)


def _utc() -> str:
    return time.strftime("%FT%TZ", time.gmtime())


# ---------------------------------------------------------------- pure helpers (tested on the laptop)
def tau_cap(n_accepted: int) -> float:
    """Served-norm cap of a stack of n edits, each <= TAU of its own base: (1 + TAU)**n - 1 (triangle bound)."""
    return (1.0 + K.TAU) ** int(n_accepted) - 1.0


def padded_max_rank(stacked_rank: int) -> int:
    from lora_code.primitives.lora import padded_rank
    r = padded_rank(int(stacked_rank))
    if int(stacked_rank) > RANK_LIMIT or r > RANK_LIMIT:
        raise SystemExit(f"rse.rchain final: stacked rank {stacked_rank} > {RANK_LIMIT} (vLLM's largest LoRA rank): "
                         "refused")
    return int(max(r, 64))


def final_concurrency(chain_value: int, max_lora_rank: int, env: dict | None = None) -> tuple[int, str]:
    env = os.environ if env is None else env
    v = env.get(K.FINAL_CONCURRENCY_ENV)
    if v not in (None, ""):
        x = int(v)
        if x < 1:
            raise SystemExit(f"rse.rchain final: {K.FINAL_CONCURRENCY_ENV}={v} must be >= 1")
        return x, "env"
    if int(max_lora_rank) <= 64:
        return int(chain_value), "chain"
    return max(4, int(math.floor(0.75 * int(chain_value) / 4)) * 4), "chain x 0.75 (LoRA buffers of a larger rank)"


def chain_generations(chain: dict) -> list:
    gens = chain.get("generations") or {}
    items = gens.values() if isinstance(gens, dict) else gens
    return sorted((dict(e) for e in items), key=lambda e: int(e["g"]))


def accepted_edits(chain: dict) -> list:
    out = []
    for e in chain_generations(chain):
        a = e.get("accepted")
        if e.get("status") == "accepted" and a:
            out.append(dict(a, g=int(e["g"])))
    return out


def stopped(chain: dict) -> tuple[bool, str | None]:
    st = chain.get("stop") or {}
    return bool(st.get("stopped")), st.get("reason")


def _resolve(cp, f) -> Path:
    p = Path(f)
    return p if p.is_absolute() else Path(cp.root) / p


def _load_part(p: Path, mock: bool):
    if mock:
        from lora_code.mock import MockLoRA
        return MockLoRA.from_json(json.loads(Path(p).read_text()))
    from lora_code.primitives.lora import LoRA
    return LoRA.load_raw(Path(p))


def stack(parts: list, mock: bool, meta: dict):
    """The sum of the parts as ONE adapter (ranks concatenated per module)."""
    if mock:
        from lora_code.mock import MockLoRA
        mods = {}
        for lo in parts:
            for m, v in lo.modules_.items():
                cur = mods.get(m, {"rank": 0, "rel": 0.0})
                mods[m] = {"rank": cur["rank"] + int(v["rank"]), "rel": round(cur["rel"] + float(v["rel"]), 6)}
        return MockLoRA(mods, gain=sum(p.gain for p in parts), damage=sum(p.damage for p in parts), meta=meta)
    from lora_code.primitives.lora import LoRA
    tot = LoRA(meta=meta)
    for lo in parts:
        for m in lo.modules():
            A, B = lo.factors[m]
            tot.add(m, A, B)
    return tot


def max_rank_of(lo) -> int:
    return int(lo.max_rank())


def stacked_adapters(cp, edits: list, mock: bool) -> dict:
    """{M_final, R_final, R_sel: adapter object} + the per-part digests (verified against chain.json). R_sel needs the
    gate-best random of every accepted generation (sel_random_file); a chain record without one (an older chain) has
    no R_sel (None: the strict rule then falls back to R_final, recorded)."""
    eds, rds, sds, parts = [], [], [], []
    have_sel = all(e.get("sel_random_file") for e in edits)
    for e in edits:
        todo = [("edit_file", "art_digest", eds), ("random_file", "random_digest", rds)]
        if have_sel:
            todo.append(("sel_random_file", "sel_random_digest", sds))
        for key, dkey, out in todo:
            if not e.get(key):
                raise SystemExit(f"rse.rchain final: accepted generation {e['g']} has no {key} in chain.json")
            p = _resolve(cp, e[key])
            if not p.exists():
                raise SystemExit(f"rse.rchain final: {p} missing (R/edits holds every accepted edit and its random)")
            lo = _load_part(p, mock)
            if e.get(dkey) and lo.digest() != e[dkey]:
                raise SystemExit(f"rse.rchain final: {p} digest {lo.digest()} != chain.json {e[dkey]}: refused")
            out.append(lo)
        parts.append({"g": e["g"], "name": e.get("name"), "art_digest": e.get("art_digest"),
                      "random_name": e.get("random_name"), "random_digest": e.get("random_digest"),
                      "sel_random_name": e.get("sel_random_name"), "sel_random_digest": e.get("sel_random_digest")})
    m = stack(eds, mock, {"rchain": "M_final", "parts": [(p["g"], p["art_digest"]) for p in parts]})
    r = stack(rds, mock, {"rchain": "R_final", "parts": [(p["g"], p["random_digest"]) for p in parts]})
    sel = stack(sds, mock, {"rchain": "R_sel", "parts": [(p["g"], p["sel_random_digest"]) for p in parts]}) \
        if have_sel else None
    return {M_FINAL: m, R_FINAL: r, R_SEL: sel, "parts": parts,
            "missing_sel": [int(e["g"]) for e in edits if not e.get("sel_random_file")]}


# ---------------------------------------------------------------- state / lock
def _paths(cp):
    return cp.final_paths()


def _state(fp) -> dict:
    p = Path(fp.state)
    return json.loads(p.read_text()) if p.exists() else {"steps": {}}


def _mark(fp, step: str, **extra) -> None:
    from rse.b32 import common as CM
    st = _state(fp)
    st["steps"][step] = dict({"done": _utc()}, **extra)
    CM.dump(fp.state, st)


def load_chain(cp) -> dict:
    from rse.b32 import common as CM
    return CM.load_sealed(cp.record, "the chain record (rchain_00_prepare.sh creates it)")


def final_core(cp, chain_lock: dict, chain_sha: str, accepted: list, stacked_rank: int, max_lora_rank: int,
               conc: int, conc_src: str, final_role: dict, mock: bool, controls: list = (R_FINAL,),
               baseline: bool = False) -> dict:
    from rse import config as C
    core = chain_lock["core"]
    return {"iteration": K.FINAL_ITERATION, "domain": core["domain"], "chain_core_sha": chain_lock["core_sha"],
            "chain_record_sha256": chain_sha, "model_path": core["model_path"],
            "model_fingerprint": core["model_fingerprint"], "mock": bool(mock), "backend": C.gdn_backend(),
            "tokenizer_sha256": core.get("tokenizer_sha256"), "cap": K.CAP,
            "concurrency": {str(K.CAP): int(conc)}, "concurrency_source": conc_src,
            "sets": {"E": {"role": final_role["role"], "n": final_role["n"], "sha256": final_role["sha256"]}},
            "accepted": [int(e["g"]) for e in accepted], "stacked_max_rank": int(stacked_rank),
            "max_lora_rank": int(max_lora_rank), "max_loras": MAX_LORAS, "controls": controls,
            "baseline": bool(baseline)}


def guard(cp, fp, model_path: str, gpus: list, mock: bool) -> dict:
    """Guard v3 calibration of the final run dir on M_0: a copy of generation 1's (its run lock serves M_0) when
    complete, else a fresh calibration in a side run dir (its servers use the default serving flags, so the final run
    dir's runtime identity stays the one of its scoring stages)."""
    from rse import degen as DEG
    from rse import runlock as RL
    st = DEG.state(fp.guard, fp.root)
    if st["complete"]:
        return {"source": "existing", "calibration": st["hash"]}
    fcore = RL.load(fp.root)["core"]
    g1 = cp.gen(1)
    if (Path(g1.lock)).exists() and not Path(fp.guard_calib).exists():
        gcore = RL.load(g1.root)["core"]
        if gcore.get("model_fingerprint") == fcore["model_fingerprint"] and DEG.state(g1.guard, g1.root)["complete"]:
            Path(fp.guard).mkdir(parents=True, exist_ok=True)
            for f in (DEG.CALIB_NAME, DEG.STABILITY):
                shutil.copy2(Path(g1.guard) / f, Path(fp.guard) / f)
            cal = DEG.load_calibration(Path(fp.guard_calib))
            RL.add(fp.root, "guard_calibration", cal["hash"])
            DEG.require_state(fp.guard, fp.root)
            return {"source": "copied from gens/g01/guard", "calibration": cal["hash"]}
    side = Path(fp.root) / "guard_run"
    RL.create(side, {"iteration": "rchain_final_guard", "final_core_sha": RL.load(fp.root)["core_sha"],
                     "mock": bool(mock), "backend": fcore["backend"]})
    r = DEG.run_calibration(fp.guard, None if mock else model_path, list(gpus), mock, run_dir=side)
    if not r.get("stability_pass"):
        _exit(1, f"rse.rchain final: the guard stability check failed ({r.get('stopped') or r.get('state')})")
    cal = DEG.load_calibration(Path(fp.guard_calib))
    RL.add(fp.root, "guard_calibration", cal["hash"])
    DEG.require_state(fp.guard, fp.root)
    return {"source": "fresh calibration (side run dir final/guard_run)", "calibration": cal["hash"]}


# ---------------------------------------------------------------- adapters
def save_adapters(fp, st: dict, mock: bool) -> dict:
    """Write final/adapters/M_final.<ext>, R_final.<ext> once; an existing file must hold the same digest."""
    d = Path(fp.adapters)
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in (M_FINAL, R_FINAL, R_SEL, BASELINE):
        lo = st.get(name)
        if lo is None:
            continue
        p = d / (f"{name}.json" if mock else f"{name}.safetensors")
        if p.exists():
            have = _load_part(p, mock).digest()
            if have != lo.digest():
                raise SystemExit(f"rse.rchain final: {p} holds another stacked adapter ({have} != {lo.digest()})")
        elif mock:
            p.write_text(json.dumps(lo.to_json()))
        else:
            lo.save_raw(p)
        out[name] = {"path": str(p), "digest": lo.digest(), "max_rank": max_rank_of(lo)}
    return out


def adapter_rows(fp, saved: dict, n_acc: int, mock: bool, model_path: str | None) -> dict:
    """{M_final, R_final: scoring row} (rse.i2.score.run / rse.lcb.score.run adapter rows)."""
    from rse.collect import edit_facts
    store = None
    if not mock:
        from lora_code.primitives.weights import WeightStore
        store = WeightStore(Path(model_path))
    rows = {}
    for name in (M_FINAL, R_FINAL, R_SEL, BASELINE):
        if name not in saved:
            continue
        facts = edit_facts(Path(saved[name]["path"]), mock, store)
        row = {"name": name, "kind": "candidate", "path": saved[name]["path"], "art_digest": saved[name]["digest"],
               "edit": facts, "status": "ok", "paired_with": M_FINAL if name in (R_FINAL, R_SEL) else None,
               "tau_cap": round(tau_cap(n_acc), 6) if name != BASELINE else None}
        if mock:
            row["mock_skill"] = round(float(facts.get("mock_gain") or 0.0) - float(facts.get("mock_damage") or 0.0), 6)
        rows[name] = row
    return rows


# ---------------------------------------------------------------- stages
def selection_label(domain: str) -> str:
    """The selection stage label: 'health' for code (rse.lcb.score exempts only that label from the L_E rule that a
    comparison stage starts at seed block 2), 'rchain_final_selection' for math."""
    return "health" if domain == "code" else "rchain_final_selection"


def _score(dom, stage, *, fp, label, ids, adapters, blocks, selection, gpus, mock, conc, max_lora_rank, skills=None,
           priority=None):
    from rse.rchain import mock as MK
    names = [M_FINAL, R_FINAL, R_SEL] if skills else []
    with MK.mock_skill_env(label, names, None) if (mock and skills) else _null():
        meta = dom.score(Path(stage), run_dir=fp.root, label=label, role="E", ids=list(ids), adapters=adapters,
                         blocks=blocks, selection=selection, keep_tokens=False, gpus=list(gpus), mock=mock, cap=K.CAP,
                         concurrency=int(conc), max_lora_rank=int(max_lora_rank), max_loras=MAX_LORAS,
                         priority=priority)
    if meta.get("errors"):
        _exit(2, f"rse.rchain final: stage {Path(stage).name} ended with {meta.get('errors')} error(s) "
                 f"({str(meta.get('incomplete') or meta.get('stalled') or '')[:300]}); rerun to resume")
    return meta


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def freeze(fp, dom) -> dict:
    """final/frozen.json (sealed) from the complete selection stage; an existing record is verified."""
    from rse import runlock as RL
    from rse.b32 import common as CM
    from rse.b32 import health as HL
    from rse.i2 import outcomes as O
    from rse.lcb import stage as ST
    view = dom.view(fp.root, "selection")
    fpr = view.fingerprint()
    e = dom.ids("E")
    if Path(fp.frozen).exists():
        rec = CM.load_sealed(fp.frozen, "the frozen final H / V")
        if {k: rec["selection"][k] for k in fpr} != fpr:
            raise SystemExit("rse.rchain final: the selection stage changed after H / V were frozen")
        have = RL.load(fp.root).get(LOCK_FROZEN)
        if have is None:
            # a crash between writing frozen.json and binding it (finding 9): nothing read it yet; it is sealed and
            # its selection fingerprint was just checked, so it is bound now
            RL.add(fp.root, LOCK_FROZEN, _frozen_lock(rec))
        elif have != _frozen_lock(rec):
            raise SystemExit(f"rse.rchain final: {fp.frozen} is not the record of the final run lock")
        if rec["E_sha256"] != e["sha256"]:
            raise SystemExit("rse.rchain final: the final role changed after H / V were frozen")
        return rec
    rec_s = view.records(e["ids"])
    H, V = HL.headroom_split(rec_s, e["ids"], K.CAP)
    if not H:
        _exit(1, "rse.rchain final: no final-role item has a non-C selection sample (H is empty): nothing to judge")
    out = CM.sealed({"H": {"ids": H, "sha256": CM.sha_ids(H), "n": len(H)},
                     "V": {"ids": V, "sha256": CM.sha_ids(V), "n": len(V)},
                     "n_E": len(e["ids"]), "E_sha256": e["sha256"], "role": e["role"],
                     "rule": "H = final-role items with >= 1 non-C (W or T at 32,768) among the 4 M_0 selection samples; "
                             "V = the rest",
                     "selection": dict(view.selection(), stage_dir="selection", model=view.zero,
                                       samples_per_item=len(view.blocks) * view.block_n, cap=K.CAP,
                                       sample_seeds=sorted({O.sample_seed(view.seed, view.block_n * b + k, view.block_n)
                                                            for b in view.blocks for k in range(view.block_n)}),
                                       **fpr),
                     "records_sha256": ST.records_sha(rec_s, e["ids"]), "created": _utc()})
    CM.dump(fp.frozen, out)
    RL.add(fp.root, LOCK_FROZEN, _frozen_lock(out))
    return out


def _frozen_lock(rec: dict) -> dict:
    return {"H_sha256": rec["H"]["sha256"], "V_sha256": rec["V"]["sha256"], "record_sha256": rec["record_sha256"]}


def h_layout(names=(M_FINAL, R_FINAL)) -> dict:
    """zT [2..5] + zC [6..9]; M_final and its controls (R_final, R_sel: paired, the same blocks) on [2..5]; the recipe
    baseline on [6..9]."""
    out = {"zT": list(K.FINAL_ZEROS["zT"]), "zC": list(K.FINAL_ZEROS["zC"])}
    for n in names:
        out[n] = list(K.FINAL_ZEROS["zC"]) if n == BASELINE else list(K.FINAL_CAND_BLOCKS)
    return out


def v_layout(names=(M_FINAL, R_FINAL)) -> dict:
    out = {n: list(K.FINAL_V_BLOCKS) for n in names}
    out["zV"] = list(K.FINAL_V_BLOCKS)
    return out


def _item_arrays(rec_H, rec_V, H: list, V: list) -> dict:
    """{'C', 'W', 'T', 'len'} per item over H + V (equal item weight) of one model."""
    import numpy as np
    from rse.i2 import outcomes as O
    parts = []
    for rec, ids in ((rec_H, H), (rec_V, V)):
        if not ids:
            continue
        r = O.rates(rec.counts(ids, K.CAP))
        ln = np.array([np.mean([int(s.get("n_tok") or 0) for _, s in rec.samples[i]]) for i in ids])
        parts.append(np.column_stack([r, ln]))
    a = np.vstack(parts)
    return {"C": a[:, 0], "W": a[:, 1], "T": a[:, 2], "len": a[:, 3]}


def _boot(d, idx, level: float = K.FINAL_LEVEL, scale: float = 100.0) -> dict:
    import numpy as np
    bs = scale * d[idx].mean(axis=1)
    return {"point": round(scale * float(d.mean()), 4), "lo": round(float(np.quantile(bs, 1 - level)), 4),
            "hi": round(float(np.quantile(bs, level)), 4)}


def all_items_readout(a: dict, b: dict, idx) -> dict:
    """Paired by-item readout of model a minus model b over all items (points; len in tokens)."""
    return {"dC": _boot(a["C"] - b["C"], idx), "dW": _boot(a["W"] - b["W"], idx), "dT": _boot(a["T"] - b["T"], idx),
            "dLen_tokens": _boot(a["len"] - b["len"], idx, scale=1.0), "n_items": int(len(a["C"]))}


def primary_verdict(m0: dict | None, sel: dict | None, guard_ok: bool | None, missing: list) -> tuple[str, dict]:
    crit = {"dC_all_vs_M0_lo_gt_0": bool(m0 and m0["dC"]["lo"] > 0),
            "dC_all_vs_R_sel_lo_gt_0": bool(sel and sel["dC"]["lo"] > 0),
            "guard_V_ok": guard_ok, "undecidable": list(missing)}
    if missing:
        return "undecidable", crit
    if crit["dC_all_vs_M0_lo_gt_0"] and crit["dC_all_vs_R_sel_lo_gt_0"] and guard_ok is not False:
        return "pass", crit
    if m0["dC"]["hi"] <= 0 or guard_ok is False:
        return "reject", crit
    return "unresolved", crit


def judge_records(dom, fp, frozen: dict, n_boot: int, missing_sel: list | None = None) -> dict:
    """rse.b32.gate.judge on the complete H / V stages (an unusable adapter = the zero edit / the reference). The
    strict judge uses R_sel (when scored), the path-matched judge R_final (reported as 'path_matched')."""
    from rse.b32 import gate as BG
    from rse.i2 import outcomes as O
    from rse.i2 import score as SC2
    H, V = list(frozen["H"]["ids"]), list(frozen["V"]["ids"])
    view = dom.view(fp.root, "selection")
    compH = SC2.verify_complete(fp.H)
    uH = compH["usable"]

    def recH(n):
        return dom.records(fp.H, n) if uH.get(n) else None
    cand, rand, rsel = recH(M_FINAL), recH(R_FINAL), recH(R_SEL)
    ref = dom.records(fp.H, "zT").merged(dom.records(fp.H, "zC"), "ref")
    idx_H = O.item_index(len(H), int(n_boot), seed=IDX_SEED_H)
    cV = rV = sV = zV = sel_V = idx_V = None
    uV = {}
    if V:
        compV = SC2.verify_complete(fp.V)
        uV = compV["usable"]
        zV = dom.records(fp.V, "zV")
        cV = dom.records(fp.V, M_FINAL) if uV.get(M_FINAL) else None
        rV = dom.records(fp.V, R_FINAL) if uV.get(R_FINAL) else None
        sV = dom.records(fp.V, R_SEL) if uV.get(R_SEL) else None
        sel_V = view.records(V)
        idx_V = O.item_index(len(V), int(n_boot), seed=IDX_SEED_V)
    sel_H = view.records(H)
    has_sel = R_SEL in uH and not missing_sel
    path = BG.judge(cand, rand, ref, H, sel_H, idx_H, cV, rV, zV, V, sel_V, idx_V)
    # secondary (H-only) readouts of the strict control; NO silent substitution of R_final for R_sel (item 2)
    rec = BG.judge(cand, rsel if has_sel else None, ref, H, sel_H, idx_H, cV, sV if has_sel else None, zV, V, sel_V,
                   idx_V)
    rec["strict_control"] = R_SEL
    rec["secondary_verdict_H"] = rec.get("verdict")
    # ---- primary: all items, equal weight, 8 samples per model per item (blocks 2-5)
    zT = dom.records(fp.H, "zT")
    missing = []
    for g in missing_sel or []:
        missing.append(f"missing R_sel part of generation {g}")
    usable_all = {}
    for n, rh in ((M_FINAL, cand), (R_SEL, rsel), (R_FINAL, rand)):
        ok = rh is not None and (not V or uV.get(n))
        usable_all[n] = bool(ok)
    if not usable_all[M_FINAL]:
        missing.append("M_final unusable at the final (H or V)")
    if not has_sel and not missing_sel:
        missing.append("R_sel not scored")
    elif not usable_all[R_SEL] and not missing_sel:
        missing.append("R_sel unusable at the final (H or V)")
    idx_all = O.item_index(len(H) + len(V), int(n_boot), seed=IDX_SEED_ALL)
    arr = {"M_0": _item_arrays(zT, zV, H, V)}
    for n, rh, rv in ((M_FINAL, cand, cV), (R_SEL, rsel, sV), (R_FINAL, rand, rV)):
        if usable_all[n]:
            arr[n] = _item_arrays(rh, rv, H, V)
    pm = {}
    if M_FINAL in arr:
        pm["M_final_vs_M_0"] = all_items_readout(arr[M_FINAL], arr["M_0"], idx_all)
        if R_SEL in arr and has_sel:
            pm["M_final_vs_R_sel"] = all_items_readout(arr[M_FINAL], arr[R_SEL], idx_all)
        if R_FINAL in arr:
            pm["M_final_vs_R_final"] = all_items_readout(arr[M_FINAL], arr[R_FINAL], idx_all)
    for n in (R_SEL, R_FINAL):
        if n in arr:
            pm[f"{n}_vs_M_0"] = all_items_readout(arr[n], arr["M_0"], idx_all)
    gd = rec.get("guard_V")
    guard_ok = None if not V else bool(gd is not None and gd["dC"]["lo"] > K.FINAL_GUARD_MARGIN)
    verdict, crit = primary_verdict(pm.get("M_final_vs_M_0"), pm.get("M_final_vs_R_sel"), guard_ok, missing)
    rec["verdict"] = verdict
    rec["criteria"] = crit
    rec["primary"] = dict(pm, rule=PRIMARY_RULE, n_items=len(H) + len(V), samples_per_model_per_item=8,
                          usable=usable_all)
    rec["path_matched"] = {"control": R_FINAL, "verdict": path["verdict"], "criteria": path["criteria"],
                           "vs_random_dC": path["readout_H"].get("vs_random_dC"),
                           "random_dC": path["readout_H"].get("random_dC")}
    if BASELINE in uH:
        bh = recH(BASELINE)
        rd = O.compare(bh, ref, H, K.CAP, selection=sel_H, idx=idx_H, level=K.FINAL_LEVEL)
        gd = None
        if V and uV.get(BASELINE):
            gd = O.compare(dom.records(fp.V, BASELINE), zV, V, K.CAP, selection=sel_V, idx=idx_V,
                           level=K.FINAL_GUARD_LEVEL)
        rec["baseline"] = {"name": BASELINE, "recipe": K.BASELINE_RECIPE, "usable_H": bh is not None,
                           "readout_H": rd, "guard_V": gd, "note": "recipe baseline on M_0 (scripted): reported only"}
    rec["usable"] = {"H": uH, "V": uV}
    rec["reference_cwt"] = O.summary(ref, H, K.CAP)
    return rec


# ---------------------------------------------------------------- the run
def no_accepted(cp, fp, chain: dict, reason) -> dict:
    from rse.b32 import common as CM
    out = CM.sealed({"verdict": "no_accepted_edit", "domain": chain.get("domain"), "stop_reason": reason,
                     "generations": [{"g": e["g"], "status": e.get("status")} for e in chain_generations(chain)],
                     "chain_record_sha256": CM.sha_file(cp.record), "gpu_work": False, "written": _utc()})
    CM.dump(fp.record, out)
    Path(fp.report).write_text(report_md(out))
    return out


def run(cp, *, gpus: list, mock: bool, n_boot: int = K.N_BOOT, dom=None) -> dict:
    """The final evaluation (module doc) -> the final.json record. dom: the final RchainDomain (tests inject one)."""
    from rse import runlock as RL
    from rse.b32 import common as CM
    from rse.b32 import config as BK
    from rse.rchain import lock as LK
    from rse.rchain import mock as MK
    MK.refuse_outside_mock()
    MK.final_mode()                                  # a bad / non-mock RSE_RCHAIN_MOCK_FINAL is refused here
    if not mock and int(n_boot) < BK.N_BOOT:
        _exit(1, f"rse.rchain final: n_boot {n_boot} < {BK.N_BOOT}: the bounds of a real run need at least "
                 f"{BK.N_BOOT} by-item resamples")
    fp = _paths(cp)
    chain_lock = LK.verify_chain(cp, mock)
    if Path(fp.record).exists():
        # a finished final is never rewritten (finding 9): its lock must still be this chain's
        rec = CM.load_sealed(fp.record, "the final record")
        if Path(fp.lock).exists() and RL.load(fp.root)["core"].get("chain_core_sha") != chain_lock["core_sha"]:
            _exit(1, f"rse.rchain final: {fp.record} belongs to another chain")
        return rec
    chain = load_chain(cp)
    is_stopped, reason = stopped(chain)
    if not is_stopped:
        _exit(4, "rse.rchain final: the chain has not stopped (chain.json stop.stopped is not true): finish the "
                 "generations first (rchain_loop.sh)")
    edits = accepted_edits(chain)
    Path(fp.root).mkdir(parents=True, exist_ok=True)
    if not edits:
        if Path(fp.record).exists():
            return CM.load_sealed(fp.record, "the final record")
        return no_accepted(cp, fp, chain, reason)
    if not mock:
        from rse.rchain.notes import require_gpu
        require_gpu("the final evaluation")
    domain = chain_lock["core"]["domain"]
    m0 = chain_lock["core"]["model_path"]
    if dom is None:
        from rse.rchain import roles as RO
        dom = RO.RchainDomain(domain, "final", model_path=m0, mock=mock)
    st = stacked_adapters(cp, edits, mock)
    srank = max(max_rank_of(st[n]) for n in (M_FINAL, R_FINAL, R_SEL) if st.get(n) is not None)
    mlr = padded_max_rank(srank)
    conc, conc_src = final_concurrency(LK.concurrency(chain_lock), mlr)
    e = dom.ids("E")
    sw = LK.chain_switches(cp)
    controls = [R_FINAL] + ([R_SEL] if st.get(R_SEL) is not None else [])
    baseline = sw.get("baseline") == "on"
    # ---- lock
    lk = RL.create(fp.root, final_core(cp, chain_lock, CM.sha_file(cp.record), edits, srank, mlr, conc, conc_src, e,
                                       mock, controls, baseline))
    LK.bind_lcb_plan(cp, fp.root)
    _mark(fp, "lock", core_sha=lk["core_sha"])
    # ---- guard
    gr = guard(cp, fp, m0, gpus, mock)
    _mark(fp, "guard", **gr)
    # ---- adapters
    if baseline:
        from rse.rchain import seeds as SD
        store = None
        if not mock:
            from lora_code.primitives.weights import WeightStore
            store = WeightStore(Path(m0), device=K.SEED_DEVICE)
        b = SD.baseline_row(Path(fp.adapters) / "baseline_build", store, mock, "final")
        st[BASELINE] = _load_part(Path(b["path"]), mock)
    saved = save_adapters(fp, st, mock)
    rows = adapter_rows(fp, saved, len(edits), mock, m0)
    names = [M_FINAL] + controls + ([BASELINE] if baseline else [])
    _mark(fp, "adapters", digests={k: v["digest"] for k, v in saved.items()})
    common = dict(fp=fp, gpus=gpus, mock=mock, conc=conc, max_lora_rank=mlr)
    from rse.i2 import score as SC2
    pool = SC2.server_pool()                  # item 12b: selection -> H -> V -> stacked screen check, one server set
    pool.__enter__()
    try:
        out = _run_stages(cp, fp, dom, common, e, domain, rows, names, st, chain, edits, saved, srank, mlr, conc,
                          conc_src, n_boot, mock, sw, gpus)
    finally:
        pool.__exit__(None, None, None)
    return out


def _run_stages(cp, fp, dom, common, e, domain, rows, names, st, chain, edits, saved, srank, mlr, conc, conc_src,
                n_boot, mock, sw, gpus):
    # ---- selection (M_0, blocks [0, 1])
    _score(dom, fp.selection, label=selection_label(domain), ids=e["ids"],
           adapters=[{"name": "zero", "kind": "zero"}], blocks={"zero": list(K.FINAL_SELECTION_BLOCKS)},
           selection=None, **common)
    _mark(fp, "selection")
    # ---- freeze
    frozen = freeze(fp, dom)
    _mark(fp, "freeze", record_sha256=frozen["record_sha256"])
    sel = dom.view(fp.root, "selection").selection()
    # ---- H
    zero = lambda n: {"name": n, "kind": "zero"}  # noqa: E731
    prio = final_priority(dom, fp, frozen)
    _score(dom, fp.H, label=LABEL_H, ids=frozen["H"]["ids"],
           adapters=[zero("zT"), zero("zC")] + [rows[n] for n in names], blocks=h_layout(names), selection=sel,
           skills=True, priority=prio, **common)
    _mark(fp, "H")
    # ---- V
    if frozen["V"]["ids"]:
        _score(dom, fp.V, label=LABEL_V, ids=frozen["V"]["ids"],
               adapters=[rows[n] for n in names] + [zero("zV")], blocks=v_layout(names), selection=sel, skills=True,
               priority=prio, **common)
        _mark(fp, "V")
    # ---- judge
    rec = judge_records(dom, fp, frozen, n_boot, missing_sel=st.get("missing_sel"))
    # ---- merged-vs-stacked check (item 8; cheap, screen probe subset; no claim rests on it)
    mc = merged_check(cp, gpus=gpus, mock=mock, n_boot=n_boot, rows=rows, conc=conc, mlr=mlr)
    _mark(fp, "merged_check", dC=(mc.get("dC") or {}).get("point"))
    out = record(cp, fp, chain, edits, saved, rec, frozen, srank, mlr, conc, conc_src, n_boot, mock, domain, e,
                 switches=sw, merged_check=mc)
    _mark(fp, "judge", verdict=out["verdict"])
    return out


def final_priority(dom, fp, frozen) -> dict | None:
    """Expected lengths of the final items from M_0's selection samples (item 12c; math only)."""
    import os
    if getattr(dom, "name", "math") != "math" or os.environ.get("RSE_RCHAIN_LENGTH_ORDER", "on") == "off":
        return None
    from rse.rchain import health as HL
    ids = list(frozen["H"]["ids"]) + list(frozen["V"]["ids"])
    return HL.expected_lengths(dom.records(fp.selection, "zero"), ids)


def prior_presence(cp) -> dict:
    """{g: bool} whether a generation's editors read the prior-evidence note (inputs.json prior_evidence)."""
    out = {}
    g = 1
    while cp.gen(g).root.exists():
        p = Path(cp.gen(g).experience) / "inputs.json"
        if p.exists():
            out[str(g)] = bool(json.loads(p.read_text()).get("prior_evidence"))
        g += 1
    return out


def composition(edits: list) -> dict:
    """model_written (editor, not seed-like) / seed_like (generation-1 editor edits matching the seed family) /
    scripted_seed."""
    def kind(x):
        return x.get("kind") or "editor"
    return {"model_written": [int(x["g"]) for x in edits if kind(x) == "editor" and not x.get("seed_like")],
            "seed_like": [int(x["g"]) for x in edits if kind(x) == "editor" and x.get("seed_like")],
            "scripted_seed": [int(x["g"]) for x in edits if kind(x) == "seed"]}


def aa_by_generation(cp, chain: dict) -> dict:
    """{g: {zT_vs_zC dC point, zero_vs_zero_would_accept}} of every gated generation (the A/A noise readout)."""
    from rse.b32 import common as CM
    out = {}
    for e in chain_generations(chain):
        g = int(e["g"])
        p = Path(cp.gen(g).gate_record)
        if not p.exists():
            continue
        aa = (CM.load_sealed(p, "a gate record") or {}).get("aa_noise")
        if aa:
            out[str(g)] = {"zT_vs_zC": aa["zT_vs_zC"]["dC"], "zero_vs_zero_would_accept": aa["zero_vs_zero_would_accept"]}
    return out


MERGED_CHECK_BLOCKS = [2, 3]           # block 2 = the probe's seeds; + block 3: 4 samples per item and model


def merged_check(cp, *, gpus: list, mock: bool, n_boot: int = K.N_BOOT, rows: dict | None = None, conc: int = 16,
                 mlr: int = 64) -> dict:
    """The merged M_final checkpoint (the object the chain would load next) vs the stacked adapters on M_0 (the final's
    evaluated object) on the screen probe subset of generation 1 (development items), the same seeds (paired):
    dC / dT / dLen by-item bootstrap 95%. Two stages: final/merged_check_stacked (final run dir, M_0 + M_final adapter)
    and final/merged_check/run/stage (own run dir serving the merged checkpoint, zero adapter). Resumable; usable
    standalone (cli.py merged-check). No claim rests on it."""
    import numpy as np
    from rse import runlock as RL
    from rse.b32 import common as CM
    from rse.i2 import outcomes as O
    from rse.rchain import health as HL
    from rse.rchain import lock as LK
    from rse.rchain import merge as MG
    from rse.rchain import roles as RO
    fp = _paths(cp)
    out_p = Path(fp.root) / "merged_check" / "check.json"
    if out_p.exists():
        return json.loads(out_p.read_text())
    gens = MG.merged_generations(cp)
    if not gens:
        return {"skipped": "no merged checkpoint"}
    k, mrec = gens[-1]
    merged = mrec["path"]
    if not Path(merged).exists():
        MG.rebuild(cp, k, gpus, mock)
    chain_lock = LK.verify_chain(cp, mock)
    domain = chain_lock["core"]["domain"]
    ids = list(HL.load_frozen(cp.gen(1))["probe"]["ids"])
    if rows is None:
        rows = adapter_rows(fp, {M_FINAL: {"path": str(Path(fp.adapters) / (f"{M_FINAL}.json" if mock else
                                                                               f"{M_FINAL}.safetensors")),
                                           "digest": None}}, 1, mock, chain_lock["core"]["model_path"])
    row = dict(rows[M_FINAL])
    row.pop("mock_skill", None)
    sk = {"stacked": row}
    m0 = chain_lock["core"]["model_path"]
    dom0 = RO.RchainDomain(domain, "final", model_path=m0, mock=mock)
    st_s = Path(fp.root) / "merged_check_stacked"
    meta = dom0.score(st_s, run_dir=fp.root, label="rchain_merged_check_stacked", role="S", ids=ids,
                      adapters=[sk["stacked"]], blocks={M_FINAL: MERGED_CHECK_BLOCKS}, selection=None,
                      keep_tokens=False, gpus=list(gpus), mock=mock, cap=K.CAP, concurrency=int(conc),
                      max_lora_rank=int(mlr), max_loras=MAX_LORAS)
    if (meta or {}).get("errors"):
        _exit(2, "rse.rchain merged check: the stacked stage is incomplete: rerun to resume")
    run_dir = Path(fp.root) / "merged_check" / "run"
    from rse import config as C
    RL.create(run_dir, {"iteration": K.FINAL_ITERATION, "domain": domain, "model_path": str(merged),
                        "model_fingerprint": LK.fingerprint(str(merged), mock), "mock": bool(mock),
                        "backend": C.gdn_backend(), "purpose": "merged-vs-stacked check",
                        "chain_core_sha": chain_lock["core_sha"]})

    from rse.i2 import score as SC2
    SC2.release_pool()                        # the guard calibration of the merged checkpoint needs the GPUs
    class _P:  # noqa: E306
        root = run_dir
        guard = run_dir / "guard"
        guard_calib = run_dir / "guard" / "calibration_v3.json"
    guard(cp, _P, str(merged), gpus, mock)
    domm = RO.RchainDomain(domain, "final", model_path=str(merged), mock=mock)
    st_m = run_dir / "stage"
    meta = domm.score(st_m, run_dir=run_dir, label="rchain_merged_check_merged", role="S", ids=ids,
                      adapters=[{"name": "merged", "kind": "zero"}], blocks={"merged": MERGED_CHECK_BLOCKS},
                      selection=None, keep_tokens=False, gpus=list(gpus), mock=mock, cap=K.CAP, concurrency=int(conc))
    if (meta or {}).get("errors"):
        _exit(2, "rse.rchain merged check: the merged stage is incomplete: rerun to resume")
    a = _item_arrays(domm.records(st_m, "merged"), None, ids, [])
    b = _item_arrays(dom0.records(st_s, M_FINAL), None, ids, [])
    idx = O.item_index(len(ids), int(n_boot), seed=IDX_SEED_ALL + 1)
    r = all_items_readout(a, b, idx)
    out = dict({k2: r[k2] for k2 in ("dC", "dT", "dW", "dLen_tokens", "n_items")},
               samples_per_item=len(MERGED_CHECK_BLOCKS) * K.BLOCK_N, blocks=MERGED_CHECK_BLOCKS,
               merged_path=str(merged), merged_generation=int(k), items="generation-1 screen probe subset",
               merged_fingerprint=mrec.get("fingerprint"),
               note="merged checkpoint minus stacked adapters on M_0; reported only, no claim rests on it")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=1))
    return out


def record(cp, fp, chain, edits, saved, rec, frozen, srank, mlr, conc, conc_src, n_boot, mock, domain, e,
           switches: dict | None = None, merged_check: dict | None = None) -> dict:
    from rse.b32 import common as CM
    from rse.b32 import config as BK
    from rse.i2 import score as SC2
    from rse.rchain import config as RCF
    prior = prior_presence(cp)
    warn = {str(x["g"]): x.get("merge_fidelity_warning") for x in edits if x.get("merge_fidelity_warning")}
    errs = [float(x["max_realised_rel_err"]) for x in edits if x.get("max_realised_rel_err") is not None]
    out = CM.sealed({
        "verdict": rec["verdict"], "verdict_text": VERDICT_EN.get(rec["verdict"], rec["verdict"]),
        "mock": bool(mock), "domain": domain, "final_role": {"role": e["role"], "n": e["n"], "sha256": e["sha256"]},
        "accepted_generations": [int(x["g"]) for x in edits],
        "edits": [{k: x.get(k) for k in ("g", "name", "kind", "origin", "seed_like", "art_digest", "random_name",
                                         "random_digest", "sel_random_name", "sel_random_digest",
                                         "sel_random_construction", "fork_arm",
                                         "max_realised_rel_err", "merge_fidelity_warning")} for x in edits],
        "accepted_kinds": {str(x["g"]): x.get("kind") or "editor" for x in edits},
        "composition": composition(edits),
        "seeds_mode": (switches or {}).get("seeds"), "switches": switches,
        "switches_by_generation": {str(x["g"]): x.get("switches") for x in edits},
        "fork_arms": {str(x["g"]): x.get("fork_arm") for x in edits if x.get("fork_arm")},
        "prior_evidence_present": prior, "prior_evidence_any": any(prior.values()),
        "merge_fidelity": {str(x["g"]): x.get("max_realised_rel_err") for x in edits},
        "merge_fidelity_warnings": warn, "merge_rel_err_warn_level": RCF.MERGE_REL_ERR_WARN,
        "merge_rel_err_sum": round(sum(errs), 6) if errs else None,
        "evaluated_object": ("stacked adapters on M_0 (the exact linear sum of the accepted LoRA factors); the chain "
                             "ran on merged checkpoints bf16(fp32(W_0) + sum of the accepted deltas), one rounding "
                             "from M_0 (rse.rchain.merge), i.e. this object up to that one bf16 rounding"),
        "sel_random_construction": sorted({str(x.get("sel_random_construction") or K.SEL_RANDOM_GATE)
                                           for x in edits}),
        "aa_noise_by_generation": aa_by_generation(cp, chain), "merged_check": merged_check,
        "stacked": {n: {"digest": saved[n]["digest"], "max_rank": saved[n]["max_rank"]}
                    for n in (M_FINAL, R_FINAL, R_SEL, BASELINE) if n in saved},
        "controls": {"strict": rec.get("strict_control"), "path_matched": R_FINAL,
                     "R_sel_parts": [{"g": int(x["g"]), "name": x.get("sel_random_name"),
                                      "digest": x.get("sel_random_digest")} for x in edits]},
        "serving": "M_final, R_final, R_sel (and the recipe baseline when on) as stacked adapters on M_0 next to the "
                   "M_0 zero adapters, one concurrent stage per item set (within-replica, interleaved)",
        "stacked_max_rank": int(srank), "max_lora_rank": int(mlr), "max_loras": MAX_LORAS,
        "tau_cap": round(tau_cap(len(edits)), 6), "concurrency": int(conc), "concurrency_source": conc_src,
        "counts": {"ref": 16, "cand": 8, "random": 8, "guard": 8},
        "levels": {"H": BK.LEVEL, "guard": BK.GUARD_LEVEL, "guard_margin_points": BK.GUARD_MARGIN_POINTS,
                   "reject_upper_points": BK.REJECT_UPPER_POINTS},
        "n_boot": int(n_boot),
        "headroom": {"n_H": frozen["H"]["n"], "n_V": frozen["V"]["n"], "n_E": frozen["n_E"],
                     "H_sha256": frozen["H"]["sha256"], "V_sha256": frozen["V"]["sha256"],
                     "record_sha256": frozen["record_sha256"]},
        "judge": rec,
        "selection_complete_sha256": CM.sha_file(Path(fp.selection) / SC2.COMPLETE),
        "H_complete_sha256": CM.sha_file(Path(fp.H) / SC2.COMPLETE),
        "V_complete_sha256": CM.sha_file(Path(fp.V) / SC2.COMPLETE) if frozen["V"]["ids"] else None,
        "chain_record_sha256": CM.sha_file(cp.record), "stop_reason": (chain.get("stop") or {}).get("reason"),
        "note": (("The math final role is G_final: 300 never-scored items drawn outside G_1..G_5 and Hc_pool "
                  "(rse.rchain.folds); E_b, on which iter-1 selected the AT_t10 lead behind the seed family and N_0, "
                  "is a development set and is not used by rchain.") if domain == "math" else
                 ("The code final role is L_E (282 LiveCodeBench v6): no iter-1 selection touched it and no rchain "
                  "step used it before this evaluation; LiveCodeBench is used only here.")),
        "written": _utc()})
    CM.dump(fp.record, out)
    Path(fp.report).write_text(report_md(out))
    return out


# ---------------------------------------------------------------- report
def _b(x: dict | None) -> str:
    if not x:
        return "-"
    return f"{x['point']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"


def report_md(f: dict) -> str:
    L = []
    if f.get("mock"):
        L += ["> **MOCK RUN**: synthetic trajectories (fw01.gen mock), not a result.", ""]
    L += [f"# rchain final evaluation ({f.get('domain')}, fixed 32,768-token budget)", "",
          f"**Verdict: {f['verdict']}** - {VERDICT_EN.get(f['verdict'], f['verdict'])}", ""]
    if f["verdict"] == "no_accepted_edit":
        L += [f"The chain stopped ({f.get('stop_reason')}) without an accepted edit; no GPU work was done.", ""]
        return "\n".join(L)
    hd, j = f["headroom"], f["judge"]
    rd = j["readout_H"]
    comp = f.get("composition") or {}
    pm = j.get("path_matched") or {}
    L += [f"Accepted edits by origin: model-written in generations {comp.get('model_written', [])}, seed-like "
          f"(generation-1 editor edits matching the seed family) in generations {comp.get('seed_like', [])}, "
          f"scripted seeds in generations {comp.get('scripted_seed', [])} (a verdict on M_final covers ALL; a pass "
          "that rests on a scripted seed or a seed-like edit is not evidence of autonomous self-written improvement).",
          "", f"Seed mode {f.get('seeds_mode')}; prior-evidence note present in generations "
          f"{[k for k, v in (f.get('prior_evidence_present') or {}).items() if v]} (any: "
          f"{f.get('prior_evidence_any')}); switches {f.get('switches')}; per accepted generation "
          f"{f.get('switches_by_generation')}; fork arms {f.get('fork_arms') or '-'}.", "",
          f"Evaluated object: {f.get('evaluated_object')}.", "",
          f"Controls: strict rule against {j.get('strict_control')} (selection-matched; construction: "
          f"{f.get('sel_random_construction')}); path-matched R_final (the matched random of each accepted edit) reported: verdict "
          f"{pm.get('verdict')}, dC_H(M_final) - dC_H(R_final) {_b(pm.get('vs_random_dC'))}.", "",
          f"Accepted generations: {f['accepted_generations']}; M_final = M_0 + their edits, R_final = M_0 + their matched "
          f"randoms, R_sel = M_0 + their generations' selected randoms (construction above), all served as stacked adapters (max stacked rank {f['stacked_max_rank']}, --max-lora-rank "
          f"{f['max_lora_rank']}, served-norm cap {f['tau_cap']}) next to the M_0 zero adapters in one concurrent "
          f"stage; concurrency {f['concurrency']} ({f['concurrency_source']}).", "",
          f"H = {hd['n_H']} of {hd['n_E']} final-role items (>= 1 non-C among 4 M_0 selection samples); V = {hd['n_V']}.",
          "", f"Rule: {PRIMARY_RULE}.", "",
          "| PRIMARY (all items, equal weight) | dC [lower, upper] | dT | dW | dLen (tokens) |", "|---|---|---|---|---|"]
    for k, v in ((j.get("primary") or {}).items()):
        if isinstance(v, dict) and "dC" in v:
            L.append(f"| {k} | {_b(v['dC'])} | {_b(v['dT'])} | {_b(v['dW'])} | {_b(v['dLen_tokens'])} |")
    if (j.get("criteria") or {}).get("undecidable"):
        L += ["", f"UNDECIDABLE: {'; '.join(j['criteria']['undecidable'])}"]
    L += ["", "Secondary (H only / V only):", "",
          "| readout | value [lower, upper] |", "|---|---|",
          f"| dC_H (M_final - M_0) | {_b(rd['dC'])} |",
          f"| dC_H(M_final) - dC_H({str(j.get('strict_control') or 'R_final').split(' ')[0]}) (strict) | "
          f"{_b(rd.get('vs_random_dC'))} |",
          f"| dC_H(M_final) - dC_H(R_final) (path-matched) | {_b(pm.get('vs_random_dC'))} |",
          f"| dC_V (guard) | {'vacuous (V empty)' if j.get('guard_vacuous') else _b((j.get('guard_V') or {}).get('dC'))} |",
          f"| dW_H | {_b(rd['dW'])} |", f"| dT_H | {_b(rd['dT'])} |",
          f"| C_H M_final / M_0 | {rd['C_cand']:.1f} / {rd['C_ref']:.1f} |",
          f"| strict control's own dC_H | {rd.get('random_dC')} |",
          f"| R_final's own dC_H | {pm.get('random_dC')} |", "",
          "Primary criteria: " + ", ".join(f"{k} {v}" for k, v in j["criteria"].items()), "",
          "Merge fidelity (max realised relative error of each merged bf16 checkpoint): "
          + ", ".join(f"g{k}: {v}" for k, v in f["merge_fidelity"].items())
          + f"; warning level {f.get('merge_rel_err_warn_level')}; warnings {f.get('merge_fidelity_warnings') or 'none'}"
          f"; sum {f.get('merge_rel_err_sum')}", ""]
    aa = f.get("aa_noise_by_generation") or {}
    if aa:
        L += ["A/A noise diagnostic at the gates (zT vs zC, never used for selection; NOT a false-accept rate: see "
              "the null replay of cli.py calibrate): " + ", ".join(f"g{k}: {_b(v['zT_vs_zC'])} would accept "
                                                  f"{'yes' if v['zero_vs_zero_would_accept'] else 'no'}"
                                                  for k, v in aa.items()), ""]
    if j.get("baseline"):
        b = j["baseline"]
        L += [f"Recipe baseline {b['name']} (the frozen scripted recipe {b['recipe']} on M_0, reported only): dC_H "
              f"{_b(b['readout_H']['dC'])}; dC_V {_b((b.get('guard_V') or {}).get('dC'))}", ""]
    mc = f.get("merged_check")
    if mc:
        L += [f"Merged-vs-stacked check (screen probe subset, paired seeds; no claim rests on it): merged M_final "
              f"checkpoint minus stacked adapters on M_0: dC {_b(mc.get('dC'))}, dT {_b(mc.get('dT'))}, dLen "
              f"{_b(mc.get('dLen_tokens'))} tokens ({mc.get('n_items')} items x {mc.get('samples_per_item')} samples).",
              ""]
    L += [f.get("note", ""), ""]
    return "\n".join(L)


# ---------------------------------------------------------------- CLI
def _cmd_final(a) -> int:
    from rse.rchain import cli as CL
    cp = CL.chain_paths(a)
    r = run(cp, gpus=[int(x) for x in str(a.gpus).split(",") if x.strip()], mock=a.mock, n_boot=int(a.n_boot))
    print(json.dumps({"verdict": r["verdict"], "accepted_generations": r.get("accepted_generations"),
                      "record": str(_paths(cp).record)}))
    return 0


def _cmd_state(a) -> int:
    from rse.b32 import common as CM
    from rse.rchain import cli as CL
    cp = CL.chain_paths(a)
    fp = _paths(cp)
    out = {"done": False, "verdict": None, "steps": sorted(_state(fp)["steps"]), "stopped": None, "accepted": None}
    if Path(cp.record).exists():
        ch = load_chain(cp)
        out["stopped"], out["stop_reason"] = stopped(ch)
        out["accepted"] = [int(e["g"]) for e in accepted_edits(ch)]
    if Path(fp.record).exists():
        r = CM.load_sealed(fp.record, "the final record")
        out.update(done=True, verdict=r["verdict"])
    print(json.dumps(out))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("final", help="the final evaluation (once, after the chain stopped)")
    CL.add_common(p, gpu=True)
    p.add_argument("--n-boot", type=int, default=K.N_BOOT)
    p.set_defaults(func=_cmd_final)
    p = sub.add_parser("final-state", help="state of the final evaluation (done, verdict)")
    CL.add_common(p)
    p.set_defaults(func=_cmd_state)
    p = sub.add_parser("merged-check", help="merged M_final checkpoint vs stacked adapters on M_0 (screen probe subset; "
                                           "needs the final's adapters)")
    CL.add_common(p, gpu=True)
    p.add_argument("--n-boot", type=int, default=K.N_BOOT)
    p.set_defaults(func=_cmd_merged_check)


def _cmd_merged_check(a) -> int:
    from rse.rchain import cli as CL
    r = merged_check(CL.chain_paths(a), gpus=[int(x) for x in str(a.gpus).split(",") if x.strip()], mock=a.mock,
                     n_boot=int(a.n_boot))
    print(json.dumps(r))
    return 0
