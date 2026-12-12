"""The pre-gate filter of one rchain generation (spec section 7, step 'filter'): gens/gNN/filter.json.

For every editor candidate of collect/candidates.json and every scripted seed of seeds/seeds.json (rse.rchain.seeds;
kind 'seed', a script probe each):
  final probe   the probe result whose LoRA digest equals the built artifact's digest (the editor probed exactly what
                it submitted); otherwise the script probes the built artifact once (kind 'script', also for a
                candidate that never probed);
  guard         degeneracy guard v3 (the generation's calibration) on the probe servers for every ok candidate AND its
                matched random (the random's verdict is recorded; it never decides the candidate's eligibility);
  length        every row records would_reject_length = (the final probe's dLen > LENGTH_INCREASE_MAX_TOKENS, 1,500
                tokens, arithmetic in rse.rchain.config); ONLY with the switch length_filter=on (default off) is such
                a row rejected with reject_reason 'length_increase';
  eligible      status 'ok' and guard pass and a successful final probe (and, length filter on, the length rule).
Script probes (impl audit finding 6): every script probe of the step is submitted at once; the wait is
ceil(n / PROBE_MAX_CONCURRENT) x PROBE_TIMEOUT_S; a script probe that times out or fails for an infrastructure reason
(generation errors, a crashed / failed service) ends the step with exit 2 WITHOUT sealing filter.json (rerun resumes;
a failed result is never served from the cache). Only a deterministic failure of the artifact itself (export failed /
over the cap as deployed) makes the row 'no_probe'.
Probe switch off (open loop): no editor probes exist; every built candidate is probed once by the script (the readout
probe_kind 'script'). seed_like (finding 3): a generation-1 editor row whose edit op and module family match the seed
family (scale_singular on mlp.down_proj only) is flagged.
Every row records reject_reason: None | 'status' | 'degenerate' | 'no_guard_verdict' | 'no_probe' | 'length_increase'.
Ranking: probe dC descending, then the edit's total relative norm ascending, then the name. top = the first TOP_GATE
eligible candidates (each goes to the gate with its matched random), except that at least FILTER_MIN_EDITOR (1)
editor-written candidate is kept when one is eligible: if the first TOP_GATE are all seeds, the last of them is
replaced by the best eligible editor candidate (recorded as editor_kept), so the self-write claim is always gated. filter.json is sealed and its hash is added to
the generation lock (rchain_filter); the probe service is stopped at the end (its results stay on disk).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

RULE = ("eligible = status ok AND guard v3 pass AND a successful final probe (the probe of the submitted artifact's "
        "digest; else one script probe of the artifact){len_rule}; ranked by probe dC desc, edit "
        "rel_total asc, name; top = first {top} eligible, keeping >= {me} editor-written candidate when one is eligible "
        "(the last seed of the top is replaced by the best eligible editor)")
LEN_RULE_ON = " AND probe dLen <= +{lmax} tokens"
LEN_RULE_OFF = " (length filter OFF: dLen > +{lmax} tokens is only flagged as would_reject_length)"
DETERMINISTIC_ERRORS = ("export failed", "over the cap as deployed")


def infra_failure(res: dict | None) -> str | None:
    """Why a script probe result is an infrastructure failure (resume, exit 2), or None (ok / a deterministic failure
    of the artifact)."""
    if res is None:
        return "timed out"
    if res.get("ok"):
        return None
    err = str(res.get("error") or "")
    if any(x in err for x in DETERMINISTIC_ERRORS):
        return None
    return err or "failed"


def script_timeout(n_pending: int) -> float:
    from rse.rchain import config as RC
    import math
    return float(max(1, math.ceil(int(n_pending) / RC.PROBE_MAX_CONCURRENT)) * RC.PROBE_TIMEOUT_S)


def _read(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def _sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def final_probe(probe_dir, row: dict) -> dict | None:
    """The successful probe result of exactly this artifact: an editor probe of the row's thread first, then any
    editor probe with that digest, then the script probe of the row."""
    from rse.rchain import probe as PR
    L = PR.Layout(probe_dir)
    if not L.results.exists() or not row.get("art_digest"):
        return None
    cands = []
    for p in sorted(L.results.glob("*.json")):
        if p.name.endswith(".items.json") or p.stem.startswith(PR.GUARD_PREFIX):
            continue
        r = _read(p) or {}
        if r.get("ok") and r.get("art_digest") == row["art_digest"]:
            pref = (0 if (r.get("kind") == "editor" and r.get("thread") == row.get("thread")) else
                    1 if r.get("kind") == "editor" else 2 if r.get("name") == row["name"] else 3)
            if pref < 3:
                cands.append((pref, float(r.get("finished_ts") or 0.0), p.stem, r))
    if not cands:
        return None
    return sorted(cands, key=lambda x: (x[0], x[1], x[2]))[0][3]


def rank_key(r: dict):
    return (-float(r["dC"]), float(r.get("rel_total") if r.get("rel_total") is not None else 1e9), r["name"])


def rank(rows: list[dict], top_n: int, min_editor: int = 0) -> tuple[list, list]:
    """(ranked rows: eligible first in rank order, then the ineligible by name; top names). min_editor: the top keeps
    at least this many rows of kind 'editor' (a row without kind counts as editor) when that many are eligible: the
    lowest-ranked non-editor rows of the top are replaced by the best eligible editors; the top stays in rank order."""
    el = sorted([r for r in rows if r["eligible"]], key=rank_key)
    rest = sorted([r for r in rows if not r["eligible"]], key=lambda r: r["name"])
    out = el + rest
    for k, r in enumerate(out):
        r["rank"] = k + 1 if r["eligible"] else None
    top = el[:top_n]

    def is_ed(r):
        return r.get("kind", "editor") == "editor"
    need = min(int(min_editor), sum(1 for r in el if is_ed(r)), len(top))
    have = sum(1 for r in top if is_ed(r))
    if have < need:
        extra = [r for r in el[top_n:] if is_ed(r)][:need - have]
        drop = [r for r in reversed(top) if not is_ed(r)][:len(extra)]
        top = sorted([r for r in top if r not in drop] + extra, key=rank_key)
        for r in extra:
            r["editor_kept"] = True
    return out, [r["name"] for r in top]


def probe_randoms(gp, top: list, by: dict, randoms: dict, mock: bool, timeout_s: float | None = None) -> dict | None:
    """Switch gate_randoms=off: script-probe the matched random of every gated candidate (ok, not guard-rejected) on
    the probe subset (the same probe as the candidates) -> {'best': {name, paired_with, dC, pid, art_digest, path},
    'probes': {name: {pid, dC, dLen}}, 'rule'}; the best by probe dC (ties: name) is the generation's part of the
    probe-selected R_sel. Before any gate sample; no gate result is used."""
    from rse.rchain import probe as PR
    want = []
    for c in top:
        rr = randoms.get(c)
        f = by.get(c) or {}
        if rr is None or rr.get("status") != "ok" or not rr.get("path") or f.get("random_guard_reject"):
            continue
        want.append(rr)
    if not want:
        return None
    res, pend = {}, {}
    for rr in want:
        s = PR.submit(gp.probe, thread=None, lora_obj_or_file=rr["path"], kind="script", name=rr["name"],
                      digest=rr.get("art_digest"), cid=rr.get("cid"), mock=mock)
        if s["cached"] is not None:
            res[rr["name"]] = s["cached"]
        else:
            pend[rr["name"]] = s["pid"]
    t_end = time.time() + float(timeout_s if timeout_s is not None else script_timeout(len(pend)))
    for n, pid in pend.items():
        r = PR.wait(gp.probe, pid, max(0.0, t_end - time.time()), 0.05 if mock else 5.0,
                    digest=next(x["art_digest"] for x in want if x["name"] == n))
        why = infra_failure(r)
        if why is not None:
            from rse.rchain import driver as D
            D.die(2, f"generation {gp.g}: the script probe of random {n} failed ({why}); filter.json NOT sealed: rerun")
        res[n] = r
    probes = {n: {"pid": (r or {}).get("pid"), "dC": (r or {}).get("dC"), "dLen": (r or {}).get("dLen"),
                  "ok": bool((r or {}).get("ok"))} for n, r in res.items()}
    ok = [x for x in want if probes[x["name"]]["ok"] and probes[x["name"]]["dC"] is not None]
    if not ok:
        return {"best": None, "probes": probes, "rule": RC_SEL_RULE}
    b = sorted(ok, key=lambda x: (-float(probes[x["name"]]["dC"]), x["name"]))[0]
    return {"best": {"name": b["name"], "paired_with": b.get("paired_with"), "dC": probes[b["name"]]["dC"],
                     "pid": probes[b["name"]]["pid"], "art_digest": b.get("art_digest"), "path": b.get("path")},
            "probes": probes, "rule": RC_SEL_RULE}


RC_SEL_RULE = ("gate_randoms=off: the matched randoms of the gated candidates are script-probed on the probe subset; "
               "the largest probe dC (ties: name) is the generation's probe-selected random (its part of R_sel)")


def run(cp, gp, *, mock: bool, probe_gpus: list | None = None, script_timeout_s: float | None = None,
        guard_timeout_s: float | None = None) -> dict:
    from rse import runlock as RL
    from rse.b32 import common as CM
    from rse.rchain import config as RC
    from rse.rchain import probe as PR
    from rse.rchain import sessions as SS
    if Path(gp.filter).exists():
        rec = CM.load_sealed(gp.filter, "the filter record (step filter)")
        if (RL.load(gp.root).get("rchain_filter") or {}).get("record_sha256") not in (None, rec["record_sha256"]):
            raise SystemExit(f"rse.rchain.filter: {gp.filter} is not the record bound in the generation lock")
        RL.add(gp.root, "rchain_filter", {"record_sha256": rec["record_sha256"]})
        SS.stop_service(gp)
        return rec
    cj = _read(gp.candidates)
    if not cj or (cj.get("rchain") or {}).get("generation") != gp.g:
        raise SystemExit(f"rse.rchain.filter: {gp.candidates} missing or not of generation {gp.g} (step sessions)")
    from rse.rchain import seeds as SD
    rows = SD.all_rows(gp)
    seeds_rec = SD.load(gp)
    editors = [r for r in rows if r.get("kind") in ("editor", SD.KIND)]      # every candidate: editors and seeds
    randoms = {r["paired_with"]: r for r in rows if r.get("kind") == "random" and r.get("paired_with")}
    from rse.rchain import lock as LK
    sw = LK.effective_switches(cp, gp)
    length_on = sw.get("length_filter") == "on"
    if probe_gpus is None:
        probe_gpus = RC.gpu_split()[1]
    SS.ensure_service(cp, gp, probe_gpus, mock)
    # final probes: matched editor probes, else one script probe per ok candidate (submitted together: FIFO, <= 2 run)
    finals, pending = {}, {}
    for r in editors:
        if r.get("status") != "ok":
            continue
        fp = final_probe(gp.probe, r)
        if fp is not None:
            finals[r["name"]] = fp
            continue
        s = PR.submit(gp.probe, thread=None, lora_obj_or_file=r["path"], kind="script", name=r["name"],
                      digest=r.get("art_digest"), cid=r.get("cid"), mock=mock)
        if s["cached"] is not None:
            finals[r["name"]] = s["cached"]
        else:
            pending[r["name"]] = s["pid"]
    tmo = float(script_timeout_s if script_timeout_s is not None else script_timeout(len(pending)))
    t_end = time.time() + tmo
    infra = {}
    for name, pid in pending.items():
        res = PR.wait(gp.probe, pid, max(0.0, t_end - time.time()), 0.05 if mock else 5.0,
                      digest=next(r["art_digest"] for r in editors if r["name"] == name))
        why = infra_failure(res)
        if why is not None:
            infra[name] = why
        finals[name] = res if res is not None else {"pid": pid, "ok": False, "error": "script probe timed out",
                                                    "kind": "script"}
    if infra:
        from rse.rchain import driver as D
        D.die(2, f"generation {gp.g}{(' arm ' + gp.arm) if getattr(gp, 'arm', None) else ''}: {len(infra)} script "
                 f"probe(s) timed out or failed for an infrastructure reason ({json.dumps(infra)[:400]}); filter.json "
                 "NOT sealed: rerun to resume (failed probes are recomputed, finished ones reused)")
    # guard: every ok candidate and its ok matched random
    grows = []
    for r in editors:
        if r.get("status") != "ok":
            continue
        grows.append({"name": r["name"], "lora_file": r["path"], "art_digest": r.get("art_digest"),
                      "rel_max": (r.get("edit") or {}).get("rel_max")})
        rr = randoms.get(r["name"])
        if rr is not None and rr.get("status") == "ok" and rr.get("path"):
            grows.append({"name": rr["name"], "lora_file": rr["path"], "art_digest": rr.get("art_digest"),
                          "rel_max": (rr.get("edit") or {}).get("rel_max")})
    verdicts = PR.guard(gp.probe, grows, timeout_s=guard_timeout_s) if grows else {}
    out_rows = []
    for r in editors:
        rr = randoms.get(r["name"])
        fp = finals.get(r["name"])
        g = verdicts.get(r["name"])
        rg = verdicts.get(rr["name"]) if rr is not None else None
        why, reason = None, None
        ok_probe = fp is not None and bool(fp.get("ok"))
        dlen = (fp or {}).get("dLen") if ok_probe else None
        wrl = bool(dlen is not None and float(dlen) > RC.LENGTH_INCREASE_MAX_TOKENS)
        if r.get("status") != "ok":
            why, reason = f"status {r.get('status')}", "status"
        elif g is None or g.get("reject"):
            why, reason = ("degenerate (guard v3)", "degenerate") if g is not None else \
                ("no guard verdict", "no_guard_verdict")
        elif not ok_probe:
            why, reason = f"no successful final probe ({(fp or {}).get('error') or 'missing'})", "no_probe"
        elif dlen is None:
            why, reason = "the final probe has no length readout (dLen)", "no_probe"
        elif wrl and length_on:
            why, reason = (f"length_increase: probe mean generated length {float(dlen):+.0f} tokens > "
                           f"+{RC.LENGTH_INCREASE_MAX_TOKENS}"), "length_increase"
        out_rows.append({
            "name": r["name"], "kind": r.get("kind"), "origin": SD.origin_of(r), "thread": r.get("thread"),
            "status": r.get("status"), "reject_reason": reason,
            "probe_pid": (fp or {}).get("pid"), "probe_kind": (fp or {}).get("kind"),
            **{k: ((fp or {}).get(k) if ok_probe else None)
               for k in ("dC", "dT", "dW", "se_dC", "median_think_change_tokens", "dLen", "se_dLen")},
            "would_reject_length": wrl, "seed_like": SD.seed_like(r, gp.g),
            "probe_readout": None if not ok_probe else ("script probe" if (fp or {}).get("kind") == "script"
                                                        else "editor probe of the submitted edit"),
            "guard_reject": None if g is None else bool(g.get("reject")),
            "random": rr["name"] if rr is not None else None, "random_status": rr.get("status") if rr else None,
            "random_guard_reject": None if rg is None else bool(rg.get("reject")),
            "rel_total": (r.get("edit") or {}).get("rel_total"), "art_digest": r.get("art_digest"),
            "eligible": why is None, "why": why})
    ranked, top = rank(out_rows, int(RC.TOP_GATE), int(RC.FILTER_MIN_EDITOR))
    psr = None
    if sw.get("gate_randoms", "off") == "off" and top:
        psr = probe_randoms(gp, top, {x["name"]: x for x in out_rows}, randoms, mock, script_timeout_s)
    used = sorted({x["probe_pid"] for x in out_rows if x.get("probe_pid")} |
                  {x["pid"] for x in ((psr or {}).get("probes") or {}).values() if x.get("pid")})
    L = PR.Layout(gp.probe)
    rec = CM.sealed({
        "generation": gp.g, "ranked": ranked, "top": top,
        "randoms": {x["name"]: x["random"] for x in out_rows if x.get("random")},
        "gate_randoms": sw.get("gate_randoms", "off"), "probe_selected_random": psr,
        "rule": RULE.format(top=RC.TOP_GATE, me=RC.FILTER_MIN_EDITOR, len_rule=(
            LEN_RULE_ON if length_on else LEN_RULE_OFF).format(lmax=RC.LENGTH_INCREASE_MAX_TOKENS)),
        "switches": sw, "fork_arm": getattr(gp, "arm", None), "length_filter": "on" if length_on else "off",
        "n_would_reject_length": sum(1 for x in out_rows if x["would_reject_length"]),
        "n_seed_like": sum(1 for x in out_rows if x["seed_like"]),
        "length_increase_max_tokens": RC.LENGTH_INCREASE_MAX_TOKENS, "filter_min_editor": RC.FILTER_MIN_EDITOR,
        "n_editor": sum(1 for x in out_rows if x["kind"] == "editor"),
        "n_seed": sum(1 for x in out_rows if x["kind"] == SD.KIND),
        "n_eligible": sum(x["eligible"] for x in out_rows),
        "n_length_increase": sum(1 for x in out_rows if x["reject_reason"] == "length_increase"),
        "top_kinds": {n: next(x["kind"] for x in out_rows if x["name"] == n) for n in top},
        "editor_kept": [x["name"] for x in out_rows if x.get("editor_kept")],
        "seeds_sha256": (seeds_rec or {}).get("record_sha256"),
        "n_script_probes": sum(1 for x in out_rows if x.get("probe_kind") == "script"),
        "candidates_sha256": _sha_file(gp.candidates),
        "probe_results_sha256": hashlib.sha256(json.dumps(
            {p: _sha_file(L.result(p)) for p in used if L.result(p).exists()}, sort_keys=True).encode()).hexdigest(),
        "guard_sha256": _sha_file(L.guard / "guard.json") if (L.guard / "guard.json").exists() else None,
        "created": time.strftime("%FT%TZ", time.gmtime())})
    CM.dump(gp.filter, rec)
    RL.add(gp.root, "rchain_filter", {"record_sha256": rec["record_sha256"]})
    SS.stop_service(gp)
    return rec
