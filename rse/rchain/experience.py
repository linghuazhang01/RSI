"""The experience a generation's editor sessions read (spec section 7): gens/gNN/experience/

    <arm>.txt      the experience section of the system prompt (English, <= ~8k tokens), six parts (the switches of the
                   generation / fork arm decide parts 4 and 6; the objective is stated in EVERY arm):
                   (1) objective: in-budget accuracy at 32,768 generated tokens (truncation = failure);
                   (2) the measured fact: edits that lengthened the thinking raised truncation and lost accuracy;
                   (3) a suggested recipe (free to deviate): within-item contrast of C versus non-C samples on a
                       thinking-prefix region with an end margin (rse.b32.build REGION_RULE) + project_out;
                   (4) the probe tool (signature, 48 screen problems, 2 samples, readouts incl. dLen / se_dLen, noise,
                       limit) when the probe switch is on; probe off (open loop): a short statement that there is no
                       readout during the session and every submitted edit is probed once by the script afterwards;
                   (5) the strict diagnosis table of the current model on the screen (diagnosis.json; the probe items
                       are NOT marked); from generation 2 on also the diagnosis delta (diagnosis_delta.json, script-
                       computed from screen health samples only: per item C / W / T before and after, flips, change of
                       mean length, totals; vs the previous generation and vs M_0; base material in every arm);
                   (6) experience from earlier generations: notes (attr, default) = the attribution notes the model
                       wrote after the previous generation (gens/g{g-1}/cards/notes.md); raw (raw-native) = the raw
                       practice history: the two best earlier programs by gate dC_H in the text, plus a history dir
                       with EVERY earlier candidate (editor, scripted seed, matched random) as a record: its recoverable
                       construction program (editor: the stripped program; seed: the recipe as a program), its
                       construction trace excerpt and note, and per-candidate aggregate feedback = the same facts as
                       the notes arm's cards (probe history of the session incl. dLen, filter verdict and
                       would_reject_length, gate dC_H / dT_H / vs random / dC_V with bounds, accepted).
    <arm>/         the history dir search_history / read_record read (rse.history._write_dir format, shown as
                   generation 0): attr = every earlier card as feedback/<cid>.json + the last ledger as 'g00_ledger';
                   raw-native = every earlier editor candidate's program with its probe and gate aggregates (no item
                   content of any gate fold).
    prior_evidence_N0.md  generation 1 only and only with the switch prior=on (default off): N_0, a short factual evidence note from the iter-1 trajectory
                   data in the notes format, labelled 'prior evidence from iter-1 (script-written)' (distinct from
                   model-written notes); part (6) of the text. Later generations read the model-written notes only
                   (the generation-1 notes writer sees N_0 and may keep a lesson from it or drop it).
    inputs.json    {arm, text_file, history_dir, inputs_sha256 (= inputs_digest), sources {file: sha256},
                   prior_evidence {label, file, sha256} | None, ...}

Every text the arm is sent is scanned with the chain's access guard (held-out ids) before inputs.json is written.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

NO_NOTES = "No experience notes yet: this is the first generation of the chain (the model has not seen any gate result)."
MAX_TABLE_ROWS = 400


def _sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _read(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def inputs_digest(text_file: Path, history_dir: Path) -> str:
    """sha256 over the experience text and every file of the history dir (relative names + bytes)."""
    h = hashlib.sha256()
    h.update(b"text\0")
    h.update(Path(text_file).read_bytes())
    for p in sorted(Path(history_dir).rglob("*")):
        if p.is_file():
            h.update(b"\0" + str(p.relative_to(history_dir)).encode() + b"\0")
            h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- text sections
PRIOR_LABEL = "prior evidence from iter-1 (script-written)"
PRIOR_FILE = "prior_evidence_N0.md"
PRIOR_N0 = (
    "## Experience from earlier generations: prior evidence from iter-1 (script-written); these are NOT notes written "
    "by the model\n"
    "No generation of this chain has run yet. These entries were written by the experimenters' script from the "
    "iter-1 trajectory data (Qwen3.5-9B, math; 41 scored candidates re-read at a 32,768-token prefix). Each is a "
    "SINGLE candidate (or a handful) at 2 samples per problem: leads to test, not results.\n"
    "- [编辑类] scale_singular(idx 0, factor 0.55) on mlp.down_proj of layers 10-19 (10 modules, rank 1, total "
    "relative norm 0.082; it SHRINKS the leading singular value of each W to 55%) → more correct, fewer truncated, "
    "shorter answers → 证据 dC +6.8, dT -7.8 points, mean generated length -1,710 tokens; its matched random -0.4 points "
    "(依据 iter-1 AT_t10; n=1) 证据不足 → 方向: 尝试 shrinking leading singular directions of mid-layer down_proj at a "
    "small norm, and probe it.\n"
    "- [编辑类] AMPLIFYING leading singular directions in late layers (27-31) and / or self_attn.o_proj → much worse "
    "→ 证据 the six catastrophic candidates of iter-1: dC -10 to -24 points (at 65,536 tokens), generated length +3,700 "
    "to +11,000 tokens longer (依据 iter-1, six single candidates; n=6) 证据不足 → 方向: 避免 amplifying (factor > 1) "
    "late-layer or o_proj singular directions.\n"
    "- [编辑类] matched random edits on the same modules and norms → neutral → 证据 within about +/-1 point up to "
    "relative norm 0.2 (依据 iter-1 matched randoms) 证据不足 → 方向: 尝试 small-norm edits; size alone did not cause "
    "the losses, the direction did.\n"
    "- [流程类] the change in mean generated length was the best early signal → it separated catastrophic edits "
    "(thousands of tokens longer) from neutral ones (within about +/-700 tokens) → 证据 iter-1 re-read (n=41) 证据不足 → "
    "方向: 尝试 reading dLen / se_dLen of api.probe first (dC has a noise of 3-4 points); an edit whose probe dLen "
    "exceeds +1,500 tokens is filtered out before the gate.")
PRIOR_SEEDS = ("\nThis generation also gates up to five scripted seed edits built by a script from the first lead "
               "(SD_t01..SD_t05, reported separately as scripted, not model-written); at least one of the three gated "
               "candidates is always one of YOUR edits.")
PRIOR_LEN_ON = "an edit whose probe dLen exceeds +1,500 tokens is filtered out before the gate."
PRIOR_LEN_OFF = ("an edit whose probe dLen exceeds +1,500 tokens is flagged (it is not removed before the gate in "
                 "this run).")


def prior_evidence_text(g: int, switches: dict | None = None) -> str | None:
    """N_0 for generation 1 when the prior switch is on (default off), else None. Its last sentences follow the
    generation's switches (scripted seeds on / off, length filter on / off)."""
    from rse.rchain import seeds as SD
    sw = dict(switches or {})
    if int(g) != 1 or sw.get("prior", "off") != "on":
        return None
    t = PRIOR_N0
    if sw.get("length_filter", "off") != "on":
        t = t.replace(PRIOR_LEN_ON, PRIOR_LEN_OFF)
    if SD.enabled(sw.get("seeds", "off"), g):
        t += PRIOR_SEEDS
    return t


def prior_evidence_of(gp) -> dict | None:
    """{label, file, sha256, text} of the N_0 the generation's editors were given (None when none)."""
    p = Path(gp.experience) / PRIOR_FILE
    if not p.exists():
        return None
    t = p.read_text()
    return {"label": PRIOR_LABEL, "file": str(p), "sha256": hashlib.sha256(t.encode()).hexdigest(), "text": t}


def objective_text(domain: str) -> str:
    from rse.rchain import config as RC
    task = "math problems (strict grading of the final answer)" if domain == "math" else \
        "programming problems (the program must pass every test)"
    return (f"## Objective of this generation\nAccuracy on {task} within a fixed budget of {RC.CAP:,} generated tokens "
            "per answer, thinking on. An answer counts only if the model closes its thinking, finishes naturally within "
            f"the budget and the answer is right; an answer still running at {RC.CAP:,} tokens is a failure (it is not "
            "forced to answer). Correct answers that finish sooner are not rewarded by themselves: what counts is MORE "
            "answers that finish within the budget AND are right.")


MEASURED_FACT = (
    "## What was measured on this model (iter-1, Qwen3.5-9B, math)\n"
    "- Edits that lengthened the thinking raised truncation and lost accuracy: across the scored edits the change in "
    "truncation and the change in accuracy had rank correlation -0.84 to -1.00. The big losses were truncation "
    "increases.\n"
    "- Edits written by earlier sessions were on average not better than random edits of the same modules and size "
    "(about -1.2 and -7.1 points vs +0.6 for random); their sessions had no readout of what an edit did (open loop) and "
    "the predicted direction of the effect was right in only 9% to 55% of them.\n"
    "- At a 32,768-token budget the base model was about 72.9% correct, 4.0% wrong and 23.1% truncated on math, and "
    "about 40% of the truncated answers were correct when allowed 65,536 tokens: at a fixed budget the lever is "
    "finishing correctly within the budget, not thinking longer or answering more often.")


def recipe_text(switches: dict | None = None) -> str:
    try:
        from rse.b32 import build as B
        m, span, rmax = B.C1_END_MARGIN, B.C1_MIN_SPAN, B.C1_REGION_MAX
    except Exception:  # noqa: BLE001 - the numbers of rse.b32.build REGION_RULE
        m, span, rmax = 512, 256, 8192
    return (
        "## A suggested recipe (you are free to write anything else)\n"
        "The reference construction of this experiment (rse.b32 'C1') contrasts, WITHIN each problem, the current "
        "model's correct (C) answers with its non-correct ones (W wrong and T truncated) on a thinking-prefix region, "
        "so problem difficulty cancels and the direction reads how a successful line of thought differs from a failing "
        "one on the same problem. Its region rule: a sample is usable when its thinking span is at least "
        f"{span} + {m} tokens; per mixed problem (>= 1 usable C and >= 1 usable non-C sample) the region is the first "
        f"R_i = min({rmax:,}, shortest usable span - {m}) generated tokens; no sample contributes its last {m} thinking "
        "tokens before '</think>' (or before the cut), so the contrast cannot simply read 'the answer is about to end'.\n"
        "In toolbox terms:\n"
        "1. pick mixed screen problems from the diagnosis table below or api.screen_results(filter=...): >= 1 C and >= 1 "
        "non-C sample among your own answers, preferring samples whose thinking is long enough to leave the end margin;\n"
        "2. for each such problem i: api.acts(module, ids=[i], source='own', sample=s) for its C samples and for its "
        "non-C samples on mid layers (e.g. mlp.down_proj of the middle third of the layers), then api.direction(C "
        "handle + '.out_mean', non-C handle + '.out_mean'); average the per-problem directions (or build one per "
        "problem and combine them);\n"
        "3. api.from_direction (or api.rank1) on those layers at a small scale, well inside ||dW||/||W|| <= 0.1;\n"
        "4. api.project_out the directions that lengthen thinking (for example the contrast of truncated against "
        "finished samples) so the edit does not push towards longer outputs" + (
            ".\n" if (switches or {}).get("probe", "on") == "off" else
            ";\n5. api.probe the edit (see below); if dT rises or the median thinking length grows, shrink or "
            "re-project before you submit, and submit the edit you probed last."))


OPEN_LOOP_TEXT = (
    "## No readout during the session (open loop)\n"
    "In this run there is no probe tool: no edit is evaluated while you write it. After the session every submitted "
    "edit that builds is probed ONCE by the script ({n} screen problems x {s} samples, thinking on, at most {cap:,} "
    "output tokens) and ranked by that readout before the gate.")


PROBE_NOISE_PRIOR = ("dC has a noise of about 3-4 points (se_dC tells you): do not over-read a difference of a few "
                     "points. dLen is the high-signal readout: edits that derailed the model lengthened its answers by "
                     "thousands of tokens against a noise of a few hundred; ")
PROBE_NOISE_PLAIN = ("se_dC and se_dLen are the standard errors of dC and dLen: do not over-read a difference within "
                     "about two standard errors; ")


def probe_text(switches: dict | None = None) -> str:
    """Part (4): the closed-loop probe tool (probe on) or the open-loop statement (probe off)."""
    from rse.rchain import config as RC
    sw = dict(switches or {})
    if sw.get("probe", "on") == "off":
        return OPEN_LOOP_TEXT.format(n=RC.PROBE_N, s=RC.PROBE_SAMPLES, cap=RC.CAP)
    lf = sw.get("length_filter", "off") == "on"
    length = (f"a submitted edit whose probe dLen exceeds +{RC.LENGTH_INCREASE_MAX_TOKENS:,} tokens is filtered out "
              "before the gate. " if lf else "")
    return (
        "## The probe tool (closed loop)\n"
        f"Inside run_python: res = api.probe(lora) -> {{probe, probes_left, n_items, samples_per_item, dC, dT, dW, se_dC, "
        "median_think_change_tokens, dLen, se_dLen, note}. It serves the LoRA on the current model and answers a fixed set of "
        f"{RC.PROBE_N} of the screen problems ({RC.PROBE_SAMPLES} samples each, thinking on, at most {RC.CAP:,} output "
        "tokens) with the same seeds as the current model's cached answers on the same problems; dC / dW / dT are the "
        "changes in percentage points of correct / wrong-but-finished / truncated answers, se_dC the paired standard "
        "error of dC, median_think_change_tokens the change of the median thinking length, dLen the change of the mean "
        "generated length in tokens (a truncated answer counts the full budget) with its standard error se_dLen. Which "
        "problems are probed is not shown. " + (PROBE_NOISE_PRIOR if sw.get("prior", "off") == "on" else
                                                 PROBE_NOISE_PLAIN) + length +
        f"At most {RC.PROBE_MAX_PER_SESSION} distinct edits per session (probing the same edit again is free and returns "
        f"its result); a probe takes up to ~{RC.PROBE_TIMEOUT_S // 60} minutes; a failed or timed-out probe is not "
        "counted. After the session your submitted edit is ranked by its probe dC (the probe of exactly that edit; an "
        "edit never probed is probed once by the script).")


def diagnosis_text(diag: dict, domain: str) -> str:
    """The strict diagnosis table: summary, one row per not-all-C item sorted by C ascending, all-C items aggregated."""
    s = diag.get("summary") or {}
    rows = list(diag.get("rows") or [])
    spi = int(diag.get("samples_per_item") or 4)
    grading = "strict (final answer)" if domain == "math" else "all tests"
    head = (f"## Diagnosis: the current model on the screen ({s.get('n_items', len(rows))} problems x {spi} samples, "
            f"{int(diag.get('cap') or 32768):,}-token budget, grading {grading})\n"
            f"Overall: C {s.get('C')}% / W {s.get('W')}% / T {s.get('T')}% (percent of samples); "
            f"{s.get('n_all_C')} problems all correct, {s.get('n_not_all_C')} with at least one W or T sample. "
            "This table is the strict diagnosis of the current model; your screen tools (screen_results, screen_output, "
            "acts(source='own')) hold 4 other samples of the same model on the same problems (the session's own "
            "screen), so counts can differ by sampling noise.\n"
            "id | C | W | T (of 4) | mean tokens | mean thinking tokens")
    mixed = [r for r in rows if int(r.get("W", 0)) + int(r.get("T", 0)) > 0]
    mixed.sort(key=lambda r: (int(r.get("C", 0)), -int(r.get("T", 0)), str(r.get("id"))))
    lines = [f"{r['id']} | {r['C']} | {r['W']} | {r['T']} | {r.get('mean_tokens')} | {r.get('mean_think_tokens')}"
             for r in mixed[:MAX_TABLE_ROWS]]
    if len(mixed) > MAX_TABLE_ROWS:
        lines.append(f"... {len(mixed) - MAX_TABLE_ROWS} more rows (screen_results lists every problem)")
    allc = [r for r in rows if int(r.get("W", 0)) + int(r.get("T", 0)) == 0]
    if allc:
        mt = [float(r.get("mean_tokens") or 0) for r in allc]
        th = [float(r.get("mean_think_tokens") or 0) for r in allc]
        lines.append(f"(all-C) {len(allc)} problems | {spi * len(allc)} C | 0 | 0 | {sum(mt) / len(mt):.0f} | "
                     f"{sum(th) / len(th):.0f}")
    return head + "\n" + "\n".join(lines)


DELTA_ROWS = 40


def delta_text(delta: dict | None) -> str | None:
    """The diagnosis delta (generation >= 2; rse.rchain.health.build_delta): totals vs the previous generation and vs
    M_0, and the changed items vs the previous generation (largest change first). Base material in every arm."""
    if not delta:
        return None
    spi = delta.get("samples_per_item") or 4
    L = [f"## Diagnosis delta: how the current model's screen answers changed (script-computed, screen samples only)",
         f"Same screen problems, {spi} samples each, sample j of both models uses the same decoding seed (flips are "
         "counted per sample j). Counts are of samples; d tokens = change of the mean generated length."]
    for key, what in (("vs_previous", "previous generation"), ("vs_M0", "M_0 (the starting model)")):
        d = delta.get(key)
        if not d:
            continue
        t = d["totals"]
        fl = ", ".join(f"{f} {t[f]}" for f in ("T->C", "C->T", "W->C", "C->W", "W->T", "T->W")) \
            if t.get("flips_known") else "flips unknown (an older diagnosis without per-sample outcomes)"
        L.append(f"- vs {what} (generation {d['generation_before']}): C {t['C_before']} -> {t['C_after']}, "
                 f"W {t['W_before']} -> {t['W_after']}, T {t['T_before']} -> {t['T_after']}; flips: {fl}; "
                 f"{t['items_changed']} of {t['items']} problems changed; mean d tokens {t['d_mean_tokens']}")
    d = delta.get("vs_previous")
    if d:
        ch = [r for r in d["rows"] if r["changed"]]
        ch.sort(key=lambda r: (-abs(r["after"]["C"] - r["before"]["C"]), -abs(r["d_mean_tokens"] or 0), r["id"]))
        L.append("id | C W T before | C W T after | flips (T->C C->T W->C C->W) | d tokens (vs previous generation)")
        for r in ch[:DELTA_ROWS]:
            b, a, f = r["before"], r["after"], r["flips"]
            fs = "-" if f is None else f"{f['T->C']} {f['C->T']} {f['W->C']} {f['C->W']}"
            L.append(f"{r['id']} | {b['C']} {b['W']} {b['T']} | {a['C']} {a['W']} {a['T']} | {fs} | {r['d_mean_tokens']}")
        if len(ch) > DELTA_ROWS:
            L.append(f"... {len(ch) - DELTA_ROWS} more changed problems (diagnosis_delta.json holds every row)")
    return "\n".join(L)


# ---------------------------------------------------------------- history dirs
def _cid(k: int, name: str) -> str:
    return f"g{int(k):02d}_{name}"


def _row_artifact(r: dict) -> dict | None:
    if r.get("status") != "ok":
        return None
    ed = r.get("edit") or {}
    return {"kind": "lora", "modules": ed.get("n_modules"), "max_rank": ed.get("max_rank"),
            "strategy": r.get("strategy"), "tools_used": r.get("tools_used") or {}, "edit": r.get("edit_summary")}


def _gate_numbers(gate: dict, name: str) -> dict | None:
    c = (gate.get("candidates") or {}).get(name) or (gate.get("randoms") or {}).get(name)
    if not c:
        return None

    def pick(d):
        d = d or {}
        dc = d.get("dC") if isinstance(d.get("dC"), dict) else d
        return {k: dc.get(k) for k in ("point", "lo", "hi") if k in (dc or {})} or None
    return {"dC_H": pick(c.get("readout_H")), "dC_V": pick(c.get("guard_V")), "criteria": c.get("criteria")}


def _probe_rows(gk) -> dict:
    """{pid: probe result} of a generation's probe dir (aggregates only)."""
    out = {}
    d = Path(gk.probe) / "results"
    if not d.exists():
        return out
    for p in sorted(d.glob("*.json")):
        if p.name.endswith(".items.json") or p.stem.startswith("guard_"):
            continue
        r = _read(p) or {}
        out[r.get("pid") or p.stem] = r
    return out


PROBE_KEYS = ("dC", "dT", "dW", "se_dC", "median_think_change_tokens", "dLen", "se_dLen")


def _session_probes(probes: dict, row: dict) -> list:
    """The candidate's probes in time order: its session's own probes (editor kind, the row's thread) and the script
    probe of its built artifact, each with the probe aggregates."""
    th, name = row.get("thread"), row.get("name")
    rs = [r for r in probes.values() if r.get("ok") and (
        (r.get("kind") == "editor" and th is not None and r.get("thread") is not None and int(r["thread"]) == int(th))
        or (r.get("kind") == "script" and r.get("pid") == f"s_{name}"))]
    rs.sort(key=lambda r: (float(r.get("finished_ts") or 0.0), str(r.get("pid"))))
    return [dict({k: r.get(k) for k in PROBE_KEYS}, seq=n + 1, kind=r.get("kind"),
                 of_submitted=r.get("art_digest") == row.get("art_digest")) for n, r in enumerate(rs)]


SEED_PROGRAM = """# scripted seed (built by the experiment script, NOT written by a model session)
def main(api):
    lo = api.new_lora()['lora']
    for k in range({lo}, {hi} + 1):
        m = f'layers.{{k}}.{leaf}'
        s = api.svd(m, k={k})
        lo = api.scale_singular(lo, m, s['handle'], [{idx}], [{factor}])['lora']
    return {{'lora': lo}}
"""


def _program_of(r: dict) -> str:
    """The recoverable construction program of a row: editor = the stripped program; seed = its recipe as a program;
    random = a statement (a matched random direction, no program)."""
    from rse import note as N
    if r.get("kind") == "editor":
        prog = r.get("program_stripped")
        if prog is None and r.get("program_file") and Path(r["program_file"]).exists():
            prog = N.strip(Path(r["program_file"]).read_text())
        return prog or ""
    if r.get("kind") == "seed":
        rc = r.get("recipe") or {}
        lay = rc.get("layers") or [0, 0]
        return SEED_PROGRAM.format(lo=lay[0], hi=lay[-1], leaf=rc.get("leaf"), k=rc.get("svd_k"), idx=rc.get("idx"),
                                   factor=rc.get("factor"))
    return (f"# matched random edit of {r.get('paired_with')}: a random direction with the same modules, ranks and "
            "deployed norms (no program)\n")


def raw_history(cp, g: int) -> tuple[list, dict, dict, list]:
    """(records, programs, feedback, best) of the raw practice history: EVERY earlier generation's candidates (editor,
    scripted seed, matched random) with their recoverable programs and per-candidate aggregate feedback (the same facts
    as the notes arm's cards: probe history, filter verdict, gate readouts with bounds, accepted), from the collect /
    seeds / filter / probe / gate / accept records. best = the two best earlier editor / seed programs by gate dC_H."""
    from rse.rchain import seeds as SD
    recs, progs, fbs, scored = [], {}, {}, []
    for k in range(1, int(g)):
        gk = cp.gen(k)
        if not Path(gk.candidates).exists():
            continue
        try:
            rows = SD.all_rows(gk)
        except (OSError, ValueError, SystemExit):
            rows = list((_read(gk.candidates) or {}).get("rows") or [])
        flt_rec = _read(gk.filter) or {}
        flt = {r["name"]: r for r in (flt_rec.get("ranked") or [])}
        gate = _read(gk.gate_record) or {}
        acc = _read(gk.accept) or {}
        probes = _probe_rows(gk)
        cards = {c.get("card"): c for c in ((_read(Path(gk.cards) / "cards.json") or []))} \
            if isinstance(_read(Path(gk.cards) / "cards.json"), list) else {}
        for r in rows:
            kind = r.get("kind")
            if kind not in ("editor", "seed", "random"):
                continue
            cid = _cid(k, r["name"])
            f = flt.get(r["name"]) or {}
            gn = _gate_numbers(gate, r["name"])
            dch = ((gn or {}).get("dC_H") or {}).get("point")
            card = cards.get(r["name"]) or {}
            recs.append({"cid": cid, "thread": r.get("thread"), "step": 0, "program": f"programs/{cid}.py",
                         "artifact": _row_artifact(r),
                         "error": None if r.get("status") == "ok" else f"candidate {r.get('status')} (counts as no change)",
                         "score": round(float(dch) / 100.0, 6) if dch is not None else
                         (round(float(f["dC"]) / 100.0, 6) if f.get("dC") is not None else None),
                         "screen": {"score": None}})
            progs[cid] = _program_of(r)
            tr = card.get("trace") or {}
            fbs[cid] = {"cid": cid, "generation": k, "kind": kind, "origin": SD.origin_of(r),
                        "paired_with": _cid(k, r["paired_with"]) if r.get("paired_with") else None,
                        "status": r.get("status"), "not_built_reason": r.get("not_built_reason"),
                        "edit": {x: (r.get("edit") or {}).get(x) for x in ("type", "layers", "leaves", "ranks",
                                                                            "rel_max", "rel_total")} or None,
                        "construction_note": r.get("note"), "trace": (tr.get("text") if tr else None),
                        "probes": _session_probes(probes, r) if kind in ("editor", "seed") else [],
                        "probe": {x: f.get(x) for x in PROBE_KEYS + ("probe_kind",) if x in f} or None,
                        "filter": {x: f.get(x) for x in ("eligible", "why", "reject_reason", "would_reject_length",
                                                         "rank", "guard_reject") if x in f} or None,
                        "gate": gn, "accepted": acc.get("name") == r["name"] and bool(acc.get("accepted"))}
            if dch is not None and kind in ("editor", "seed"):
                scored.append((float(dch), cid, k, r["name"]))
    best = [x for x in sorted(scored, key=lambda x: (-x[0], x[1]))[:2]]
    return recs, progs, fbs, best


def attr_history(cp, g: int) -> tuple[list, dict]:
    """(records, feedback): every earlier generation's cards (editor and random) and the last ledger."""
    recs, fbs = [], {}
    for k in range(1, int(g)):
        gk = cp.gen(k)
        cards = _read(Path(gk.cards) / "cards.json") or []
        if isinstance(cards, dict):
            cards = cards.get("cards") or []
        for c in cards:
            name = c.get("card")
            if not name:
                continue
            cid = _cid(k, name)
            pr = ((c.get("numbers") or {}).get("gate_dC_H") or (c.get("numbers") or {}).get("probe_dC") or {})
            recs.append({"cid": cid, "thread": c.get("thread", -1), "step": 0, "program": None,
                         "artifact": None, "error": None if c.get("usable", True) else
                         f"{c.get('status')} (counts as no change)",
                         "score": round(float(pr["mean"]) / 100.0, 6) if pr.get("mean") is not None else None,
                         "screen": {"score": None}})
            cc = dict(c, card=cid, generation=k,
                      paired_with=_cid(k, c["paired_with"]) if c.get("paired_with") else None)
            fbs[cid] = {"cid": cid, "attribution_card": cc}
    if g > 1:
        led = Path(cp.gen(g - 1).cards) / "ledger.md"
        recs.append({"cid": "g00_ledger", "thread": -1, "step": 0, "program": None, "artifact": None,
                     "error": "not a candidate: the evidence ledger (read_record('g00_ledger', 'feedback'))",
                     "score": None, "screen": {"score": None}})
        fbs["g00_ledger"] = {"cid": "g00_ledger", "ledger": led.read_text() if led.exists() else ""}
    return recs, fbs


NAME_RE = re.compile(r"\b([A-Z]{2,3}_t\d{2})(?:@g(\d+))?\b")


def map_card_names(text: str, g_prev: int) -> str:
    """Card names in the notes ('CA_t03' of the previous generation, 'CA_t03@g1' of earlier ones) -> the cids the
    history tools show ('g01_CA_t03')."""
    return NAME_RE.sub(lambda m: _cid(int(m.group(2)) if m.group(2) else g_prev, m.group(1)), text)


SUMMARY_MAX_CHARS = 24000       # the experience summary of EITHER arm (notes / raw text) is cut at the same budget


def shared_history(cp, g: int) -> tuple[list, dict, dict, list]:
    """The ONE history dir both experience arms get (review round 2, item 4a): every earlier candidate (editor, seed,
    random) with its construction program, its aggregate feedback AND its attribution card, plus the last ledger. The
    arms differ only in the summary in the prompt (raw practice history vs the model-written notes)."""
    recs, progs, fbs, best = raw_history(cp, g)
    arecs, afbs = attr_history(cp, g)
    for cid, fb in afbs.items():
        if cid in fbs:
            fbs[cid] = dict(fbs[cid], attribution_card=fb.get("attribution_card"))
        else:
            fbs[cid] = fb
            recs += [r for r in arecs if r["cid"] == cid]
    return recs, progs, fbs, best


def _cut(text: str) -> str:
    if len(text) <= SUMMARY_MAX_CHARS:
        return text
    return text[:SUMMARY_MAX_CHARS].rsplit("\n", 1)[0] + "\n[... cut at the shared experience budget; the rest is in " \
        "the history (search_history / read_record)]"


HISTORY_ACCESS = ("The evidence can be looked up with search_history / read_record: generation 0 lists {n} earlier "
                  "candidates (your sessions' edits, scripted seeds if any, and the matched random edits; cid "
                  "g<k>_<name>); read_record(cid, 'program') shows the construction program, read_record(cid, "
                  "'feedback') its aggregate feedback (every probe of its session, the filter verdict, the gate "
                  "readouts with bounds when it was gated, whether it was accepted) and its attribution card; "
                  "read_record('g00_ledger', 'feedback') shows the aggregated ledger of the last generation.")


def experience_section(cp, g: int, arm: str, hist_dir: Path, switches: dict | None = None) -> str:
    from rse.history import _write_dir
    prior = prior_evidence_text(g, switches)
    recs, progs, fbs, best = shared_history(cp, g)
    _write_dir(hist_dir, recs, progs, fbs)
    n_cand = sum(1 for r in recs if r["cid"] != "g00_ledger")
    if arm == "attr":
        if g == 1:
            return prior or ("## Experience from earlier generations\n" + NO_NOTES)
        notes_p = Path(cp.gen(g - 1).notes)
        if not notes_p.exists():
            raise SystemExit(f"rse.rchain.experience: {notes_p} missing (the notes step of generation {g - 1})")
        notes = map_card_names(notes_p.read_text(), g - 1).strip()
        return _cut("## Experience from earlier generations (attribution notes written by the model itself)\n"
                    "After each generation the model wrote these notes from the attribution cards of that "
                    "generation's candidates (probe readouts on screen problems; gate readouts on fresh held-out "
                    "problems for the gated ones; points with 95% intervals):\n\n" + notes) + "\n\n" + \
            HISTORY_ACCESS.format(n=n_cand)
    if g == 1:
        return prior or ("## Experience from earlier generations\nNo earlier generation yet: the history is empty.")
    out = ["## Experience from earlier generations (raw practice history)",
           "The two best earlier programs by gate dC_H:"]
    for dch, cid, k, name in best:
        out.append(f"### {cid}: gate dC_H {dch:+.2f} points\n```python\n{progs.get(cid, '').rstrip()}\n```")
    if not best:
        out.append("(no candidate of an earlier generation was gated)")
    return _cut("\n\n".join(out)) + "\n\n" + HISTORY_ACCESS.format(n=n_cand)


# ---------------------------------------------------------------- build
def build(cp, gp, *, mock: bool, guard=None) -> dict:
    """Write experience/<arm>.txt, experience/<arm>/ and experience/inputs.json -> {'arm', 'text_file',
    'history_dir', 'inputs_sha256', 'record_sha256'}. guard: an access guard with scan() (default: the chain's)."""
    from rse import runlock as RL
    from rse.rchain import config as RC
    from rse.rchain import lock as LK
    core = RL.load(cp.root)["core"]
    sw = LK.effective_switches(cp, gp)
    arm, domain, g = RC.EXPERIENCE_ARMS[sw["experience"]], core["domain"], int(gp.g)
    diag = _read(gp.diagnosis)
    if not diag:
        raise SystemExit(f"rse.rchain.experience: {gp.diagnosis} missing (step freeze)")
    fr = _read(gp.frozen)
    if fr and fr.get("diagnosis_sha256") and fr["diagnosis_sha256"] != _sha_file(gp.diagnosis):
        raise SystemExit(f"rse.rchain.experience: {gp.diagnosis} changed after the freeze")
    out = Path(gp.experience)
    out.mkdir(parents=True, exist_ok=True)
    hist = out / arm
    delta = _read(gp.diagnosis_delta) if g >= 2 else None
    if g >= 2 and not delta:
        raise SystemExit(f"rse.rchain.experience: {gp.diagnosis_delta} missing (step freeze of generation {g})")
    if fr and delta and fr.get("diagnosis_delta_sha256") != _sha_file(gp.diagnosis_delta):
        raise SystemExit(f"rse.rchain.experience: {gp.diagnosis_delta} changed after the freeze")
    # iter-1-derived content (the measured facts, the C1 recipe, the probe noise figures) only with prior=on (review
    # round 2, item 4c); the objective / task definition is stated in every arm
    parts = [objective_text(domain)]
    if sw.get("prior", "off") == "on":
        parts += [MEASURED_FACT, recipe_text(sw)]
    parts += [probe_text(sw), diagnosis_text(diag, domain)]
    dt = delta_text(delta)
    if dt:
        parts.append(dt)
    parts.append(experience_section(cp, g, arm, hist, sw))
    text = ("# Experience for this generation (rchain generation %d)\n\n" % g) + "\n\n".join(parts) + "\n"
    tf = out / f"{arm}.txt"
    tf.write_text(text)
    prior = prior_evidence_text(g, sw)
    if prior is not None:
        (out / PRIOR_FILE).write_text(prior)
    else:
        (out / PRIOR_FILE).unlink(missing_ok=True)
    if guard is None:
        from rse.rchain import hooks as HK
        screen = json.loads(Path(cp.screen_ids).read_text())
        guard = HK.RchainGuard(HK.forbidden_roles(domain, screen, mock),
                               patterns=(HK.TACO_ID, HK.LCB_ID) if domain == "code" else (HK.AIME_ID,))
    from rse.history import _arm_texts, scan_arm
    texts = _arm_texts(hist, tf)
    scan = scan_arm(texts, None, guard)          # held-out ids (the probe items are never marked: by construction)
    dig = inputs_digest(tf, hist)
    rec = {"arm": arm, "generation": g, "domain": domain, "switches": sw, "fork_arm": getattr(gp, "arm", None),
           "text_file": str(tf), "history_dir": str(hist),
           "inputs_sha256": dig, "n_text_chars": len(text), "approx_tokens": len(text) // 4,
           "sources": {k: _sha_file(p) for k, p in (("diagnosis", gp.diagnosis), ("diagnosis_delta", gp.diagnosis_delta))
                       if Path(p).exists() and (k == "diagnosis" or g >= 2)},
           "diagnosis_delta": None if not delta else {"vs_previous": delta["vs_previous"]["totals"],
                                                      "vs_M0": delta["vs_M0"]["totals"]},
           "earlier_notes": str(cp.gen(g - 1).notes) if (g > 1 and arm == "attr") else None,
           "prior_evidence": None if prior is None else {
               "label": PRIOR_LABEL, "file": str(out / PRIOR_FILE),
               "sha256": hashlib.sha256(prior.encode()).hexdigest(), "in_text_part": 6},
           "scan": scan}
    body = json.loads(json.dumps(rec, default=str))
    rec = dict(body, record_sha256=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())
    (out / "inputs.json").write_text(json.dumps(rec, indent=1))
    return {"arm": arm, "text_file": str(tf), "history_dir": str(hist), "inputs_sha256": dig,
            "record_sha256": rec["record_sha256"], "switches": sw, "approx_tokens": rec["approx_tokens"]}
