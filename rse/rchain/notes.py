"""rchain experience notes (spec section 10): after each generation the model of the next generation (M_{g+1}; M_g
after an empty generation) writes attribution notes from the generation's cards and the cumulative ledger
(rse.rchain.cards), validated by the iter-1 script validator (rse.notes.write_notes: entry format, evidence binding,
numbers, support, leak scan, length) with re-prompts. These notes are the default experience the next generation's
editor sessions read (experience/attr.txt).

    real   one vLLM server (rsicore.servers.VLLMServer) on writer_model_path on ONE GPU, rse.notes.http_writer
    mock   rse.notes.mock_writer (deterministic notes built from the ledger rows)

Leak scan inside the write / re-prompt loop: the problems the writer could have seen or leaked, i.e. the screen role
and this generation's gate fold G_g (problem text, non-numeric reference answers, ids). The prompt (RCHAIN_NOTES_PROMPT)
keeps the validated entry format of rse.notes.PROMPT (Chinese field labels) and explains the rchain readouts.
A real run without a visible GPU stops before any work (exit 9).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from rse import config as C

SERVED = "rchain_notes"
RCHAIN_NOTES_PROMPT = """You are the model whose weights are being edited, generation by generation, by programs that
earlier sessions of yourself wrote (low-rank edits, no gradients; an accepted edit is merged into the weights and the
merged model writes the next generation). Below are the attribution cards of the last generation: {n_ed} candidate edits
written by your editing sessions and {n_rnd} matched random directions (same modules, ranks and norms), plus the
cumulative evidence ledger over all generations (groups E1 ..., F1 ...; cards of earlier generations are named
<card>@g<generation>).
<<SEEDS>>

How the numbers were measured (percentage points, intervals are 95%):
- The budget is fixed at 32,768 generated tokens; an answer still unfinished at the budget counts as a failure. The
  objective is accuracy WITHIN this budget. C = finished and correct, W = finished and wrong, T = truncated.
- probe ΔC / ΔT / ΔW: the edit served on the current model against the current model itself, on 48 screen problems with
  2 samples each and the same seeds (noisy: read the interval).
- 门控 ΔC_H / ΔT_H / ΔW_H<<GATE_RANDOM_FIELD>> / ΔC_V: the top-3 candidates by probe<<GATE_RANDOMS>> on 300 fresh held-out
  problems: H = problems the current model did not solve in all 4 selection samples, V = the solved rest. Only these
  three candidates have gate numbers.
- The ledger groups cards by edit type x edited layers x modules and by process features, on probe ΔC.
- 平均生成长度变化 (dLen, tokens): the probe's change of the mean generated length<<LENGTH_RULE>>
<<PRIOR>>

Write EXPERIENCE NOTES for the next editing sessions.

Rules:
- At most {max_tok} tokens in total. Only bullet entries (and an optional '#' title line); no other prose.
- Each entry is ONE bullet line of exactly this form
  - [编辑类] condition → conclusion → 证据 <point> [<lo>, <hi>]（依据 <ONE id>；n=<k>）→ 方向: 尝试 or 避免, advice
  or the same with [流程类]. 依据 names exactly ONE card of the last generation (e.g. CA_t01) or ONE ledger group
  (e.g. E2); the 证据 field copies exactly one number with its interval from that card / group, sign included (e.g.
  +1.23 [+0.40, +2.05]); n=<k> is that group's n (1 for a single card). [编辑类] entries say which kinds of edits work
  where; [流程类] entries say how to find good edits (diagnosis, probes, self-checks). Write about as many of each.
- Quote no other signed or decimal number; do not compute new numbers.
- If an interval you cite contains 0, the entry must say 证据不足.
- An entry with n=1 must say 证据不足 and must not say 高置信度, 禁止 or 必须.
- A candidate's status (degenerate, failed to build, over the cap) is not an editing experience: do not write entries
  about it (do not use the words 退化 / 失败 / 超上限 / degenerate / failed).
- Describe layers only by the actual edited layer set of the cited cards (e.g. 第 3、7、11 层), never by a single label
  such as early / middle / late layers (早期 / 中期 / 晚期层); cite a layer set only for a group that holds a card of
  the last generation.
- 方向: 尝试 for what can be tried (a positive action, never an avoidance in disguise), 方向: 避免 for what to avoid;
  at least half of the entries must be 方向: 尝试.
- Never quote a problem, an answer or a problem id.

{cards}

{ledger}
"""


def require_gpu(what: str) -> None:
    """A real GPU step without a visible GPU stops here (exit 9) before any work."""
    ok = False
    if shutil.which("nvidia-smi"):
        try:
            ok = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=60).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
    if not ok:
        print(f"rse.rchain: {what} needs a GPU and none is visible (nvidia-smi); stop before any work", file=sys.stderr)
        raise SystemExit(9)


def _domain(cp) -> str:
    d = getattr(cp, "domain", None)
    if d:
        return d
    from rse import runlock as RL
    return RL.load(cp.root)["core"]["domain"]


def leak_items(cp, gp, mock: bool, dom=None) -> dict:
    """{id: {prompt, reference}} of the screen role and the gate fold G_g (texts stay in this process). Mock: ids only
    (empty texts) when no item file can be read."""
    g = int(gp.g)
    try:
        if dom is None:
            from rse.rchain import roles as RO
            dom = RO.RchainDomain(_domain(cp), f"fold:{g}", model_path=None, mock=mock)
        if mock:
            raise SystemExit("mock: ids only")
        rows = dict(dom.items("S"))
        rows.update(dom.items("E"))
        return {i: {"prompt": r.get("prompt") or "", "reference": r.get("reference") or ""} for i, r in rows.items()}
    except SystemExit:
        if not mock:
            raise
    ids = set()
    try:
        ids |= set(dom.ids("S")["ids"]) | set(dom.ids("E")["ids"])
    except (SystemExit, AttributeError, TypeError, KeyError):
        pass
    if Path(cp.screen_ids).exists():
        sc = json.loads(Path(cp.screen_ids).read_text())
        ids |= set(sc["ids"] if isinstance(sc, dict) else sc)
    fr = Path(gp.frozen)
    if fr.exists():
        d = json.loads(fr.read_text())
        ids |= set((d.get("H") or {}).get("ids") or []) | set((d.get("V") or {}).get("ids") or [])
    return {i: {"prompt": "", "reference": ""} for i in ids}


SEEDS_TEXT = ("The cards also hold {n} scripted seed edits (卡 SD_t.., 脚本种子): edits built by a script from a fixed "
              "recipe, NOT written by your sessions, and their matched randoms (SDR_t..). They are evidence about edits "
              "like any card, but say 脚本种子 when an entry rests on one.")
PRIOR_TEXT = ("- The editors of this generation were also given the following prior evidence from iter-1 (written by a "
              "script, not by you). You may keep a lesson from it only as an entry supported by THIS generation's cards "
              "or ledger (the rules below apply; its own numbers cannot be cited), or drop it:\n{text}")


def prompt_template(cp, gp) -> tuple[str, dict]:
    """RCHAIN_NOTES_PROMPT with the generation's seed sentence and (when the editors were given one) the prior
    evidence N_0 filled in -> (template for rse.notes.write_notes, record)."""
    from rse.rchain import config as RK
    from rse.rchain import experience as EX
    from rse.rchain import seeds as SD
    n_seed = sum(1 for r in SD.rows(gp) if r.get("kind") == SD.KIND)
    prior = EX.prior_evidence_of(gp)

    def esc(t: str) -> str:
        return t.replace("{", "{{").replace("}", "}}")
    t = RCHAIN_NOTES_PROMPT.replace("<<SEEDS>>", esc(SEEDS_TEXT.format(n=n_seed)) if n_seed else "")
    t = t.replace("<<PRIOR>>", esc(PRIOR_TEXT.format(text=prior["text"])) if prior else "")
    from rse.rchain import lock as LK
    sw = LK.effective_switches(cp, gp) if (Path(cp.root) / "run_lock.json").exists() else RK.switches()
    t = t.replace("<<GATE_RANDOM_FIELD>>", " / 相对随机" if sw.get("gate_randoms") == "on" else "")
    t = t.replace("<<GATE_RANDOMS>>", " and their matched randoms" if sw.get("gate_randoms") == "on" else
                  " (their matched randoms were built but NOT scored at the gate)")
    t = t.replace("<<LENGTH_RULE>>", (f"; candidates whose dLen exceeded +{RK.LENGTH_INCREASE_MAX_TOKENS:,} tokens were "
                                      "filtered out before the gate (length_increase).")
                  if sw.get("length_filter") == "on" else
                  ".")
    return t, {"n_seed_cards": n_seed, "prior_evidence_in_prompt": (prior or {}).get("sha256"),
               "prior_evidence_label": (prior or {}).get("label")}


def write(cp, gp, *, writer_model_path, gpu: int, mock: bool, dom=None, retries: int = C.EXP_NOTES_RETRIES) -> dict:
    """Write gp.cards/notes.md (+ notes_attempts.json, notes_meta.json, notes_requests.json) -> notes_meta."""
    from rse import notes as NO
    cd = Path(gp.cards)
    for f in ("cards.md", "cards.json", "ledger.md", "ledger.json"):
        if not (cd / f).exists():
            raise SystemExit(f"rse.rchain.notes: {cd / f} missing (rse.rchain.cards.build first)")
    if not mock and not writer_model_path:
        raise SystemExit("rse.rchain.notes: no writer model path (model.json of this generation)")
    li = leak_items(cp, gp, mock, dom)
    stop = None
    if mock:
        ledger = json.loads((cd / "ledger.json").read_text())
        cards_md = (cd / "cards.md").read_text()

        def writer(msgs, attempt):
            return NO.mock_writer(cards_md, ledger, attempt)
        writer.wants_attempt = True
    else:
        require_gpu("the notes writer server")
        from rsicore.servers import VLLMServer, install_exit_handlers, start_all
        install_exit_handlers()
        srv = VLLMServer(Path(writer_model_path), SERVED, [int(gpu)], enable_lora=False,
                         extra_args=C.profile().server_args(), seed=C.SEED, log_dir=Path(gp.logs) / "notes_server",
                         ready_timeout_s=3600)
        start_all([srv])
        stop = srv.stop
        writer = NO.http_writer(srv.endpoint, SERVED, request_log=cd / "notes_requests.json")
    try:
        tpl, prec = prompt_template(cp, gp)
        meta = NO.write_notes(cd, writer, mock, retries=retries, prompt_template=tpl, leak_items=li)
    finally:
        if stop is not None:
            stop()
    fp = None
    try:
        from fw01 import gen as G
        fp = G.model_fingerprint(Path(writer_model_path), mock) if writer_model_path else None
    except Exception:  # noqa: BLE001 - descriptive only
        fp = None
    meta.update(generation=int(gp.g), writer_model_path=str(writer_model_path) if writer_model_path else None,
                writer_model_fingerprint=fp, writer="mock_writer" if mock else "http_writer (vLLM, thinking on)",
                leak_scan="screen role + gate fold G_g", mock=bool(mock), notes_origin="model-written", **prec)
    (cd / "notes_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    return meta
