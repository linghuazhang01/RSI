"""FW-01 switches for Paper B's loop (experiment_method/recursive-self-weight-editing__FW-01-editor-competence).

Everything is off unless the run config has a `fw01:` block, so Paper B runs are unchanged:

    fw01:
      interface: rp            # the RP editor interface (below); null = the SelfWrite prompt as in Paper B
      sessions_only: true      # generation 0 only: the editor sessions write candidates, nothing is gated, merged
                               # or accepted; candidates are scored offline (fw01.score). The editor never sees a score.
      screen_ids_file: PATH    # the fixed set = these simple_<d>_pool ids (E2's screen group k)
      arms: {group: 1, script: true, random_like: 4}   # E2 baselines built after the sessions (fw01.arms)
      editor_adapter: PATH     # E3(c): the editor is M_0 + this adapter (served on the M_0 replicas); the model
      editor_adapter_name: m_end   # being edited and the screen answers stay M_0
      editor_zero_like: PATH   # E3(c) E_0 arm: a zero adapter with the modules / ranks of this LoRA (decoding path)

The RP interface is reconstructed from the frozen RP design (plan/research/self-lora/gap_audit_independent/
16_submission_audit/Paper_Plan.md §2.2, 17_recursion_redesign/recursion_plan.md §2.1 and §4.2): no PAPER_RECIPE, no
"screen with train_loss" (the tool is off), compare off, a first tool-free structured diagnosis turn, the scoring rule
(hidden held-out items, BF forced answers, keep the best-screened usable candidate) and the corrected BF_SAME sentence;
the gate is never visible. RP's own code (worktree paperb-arr) and its ARR_IMPLEMENTATION_SPEC.md are not on this
machine (2026-12-05), so census() and the 17,408-token / contrast extensions of acts are NOT reproduced (run_report).
"""
from __future__ import annotations

import json
from pathlib import Path


def fw01_cfg(cfg: dict) -> dict:
    return dict((cfg or {}).get("fw01") or {})


def rp_on(cfg: dict) -> bool:
    return str(fw01_cfg(cfg).get("interface") or "").lower() == "rp"


def sessions_only(cfg: dict) -> bool:
    return bool(fw01_cfg(cfg).get("sessions_only"))


def screen_ids(cfg: dict) -> list | None:
    p = fw01_cfg(cfg).get("screen_ids_file")
    if not p:
        return None
    path = Path(p)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    ids = json.loads(path.read_text())
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"fw01.screen_ids_file {path}: expected a non-empty JSON list of ids")
    return sorted(ids)


# ---------------------------------------------------------------- RP interface texts
DIAGNOSIS_FIRST = (
    "Before any tool call, write a structured diagnosis of where YOUR score is lost, from the summary of your own "
    "answers above: estimate the share of lost points due to (a) truncation at the token limit, (b) looping or "
    "repetition, (c) finished but wrong, (d) format or answer extraction. Then state 2-3 hypotheses about what in your "
    "weights could be changed and how you would check each with the tools. Do not call any function in this reply; "
    "the tools open after it.")
DIAGNOSIS_DONE = ("Diagnosis recorded. The tools are open now: investigate with them, then reply WITHOUT a function "
                  "call with a short plan and exactly one ```python block.")

RP_WHO = ("the model being edited: the LoRA you write is one candidate change of YOUR OWN weights; after the "
          "generation the best-screened usable candidate is kept and that model becomes the next editor")

RP_BUDGET = ("Budgets for this generation: there is no api.evaluate and no score of any candidate during your session. "
             "Every {unit} you return is scored once after the session (see Scoring below), so judge your "
             "constructions with the free tools.")

RP_SCORING = (
    "Scoring: you cannot score a candidate during the session and no session ever sees a candidate's score. After "
    "the session each usable candidate (it builds, is not empty, and passes a degeneracy check on simple prompts) is "
    "scored once on held-out problems you never see, against the current model with the same seed: {n} sampled "
    "answers per problem, thinking on, at most {max_tokens} output tokens. An answer whose thinking is still open at "
    "the token limit is forced to answer (</think> is inserted and the model answers briefly) and that answer is "
    "graded. The current model is scored the same way, so stopping earlier helps only insofar as a natural answer is "
    "more often right than a forced one. Of the generation's candidates the best-screened usable one is kept.")

RP_DATA_ACCESS = """- Data access: activation tools accept the ids returned by api.train_ids(): the training items (also
  listed by api.screen_results with your own answers). Your candidates are scored on other, held-out problems that
  you never see."""

# E3(c) / Q3 recipient wording (audit-01 #23, user 2026-12-05; run_report 偏离设计 #21): in an editor swap the model
# that edits is not the model being edited, so "YOUR OWN weights / answers" is false for one arm. Both E3(c) arms get
# the SAME neutral text (fw01.recipient_prompt: true): the editor improves "the recipient model", whose weights,
# diagnostics and screen answers the tools show; nothing claims the recipient is or is not the editor, and nothing
# promises promotion. E0_cost / E2 keep the RP text verbatim (02 L32: the RP interface is the pre-registered treatment).
RECIPIENT_WHO = ("the editor of a recipient model: the LoRA you write is one candidate change of the RECIPIENT model's "
                 "weights; the weights, diagnostics and screen answers available through the tools belong to the "
                 "recipient, and your proposal is evaluated after the session")
RECIPIENT_DIAGNOSIS_FIRST = (
    "Before any tool call, write a structured diagnosis of where the RECIPIENT model's score is lost, from the summary "
    "of its answers above: estimate the share of lost points due to (a) truncation at the token limit, (b) looping or "
    "repetition, (c) finished but wrong, (d) format or answer extraction. Then state 2-3 hypotheses about what in the "
    "recipient's weights could be changed and how you would check each with the tools. Do not call any function in "
    "this reply; the tools open after it.")
RECIPIENT_REPLACE = [
    (RP_WHO, RECIPIENT_WHO),
    ("You are editing yourself.", "You are editing the recipient model."),
    ("YOUR OWN (the current model's) sampled answers", "the recipient model's sampled answers"),
    ("listed by api.screen_results with your own answers", "listed by api.screen_results with the recipient model's "
                                                           "answers"),
    ("already merged into your weights", "already merged into the recipient's weights"),
    ("the prompt PLUS your own sampled answer", "the prompt PLUS the recipient model's sampled answer"),
    # screen_text (the per-step context block)
    ("Your own answers on the", "The recipient model's answers on the"),
    ("(you = the current model,", "(the recipient = the current model,"),
    ("A few items you do not always get right", "A few items the recipient does not always get right"),
    ("Every item and your full outputs", "Every item and the recipient's full outputs"),
    (DIAGNOSIS_FIRST, RECIPIENT_DIAGNOSIS_FIRST),
]
# self-references that must not survive in a recipient-mode text (checked after the replacements: an upstream wording
# change fails loudly instead of leaving one arm told it edits itself)
RECIPIENT_FORBIDDEN = ("YOUR OWN", "yourself", "your own answers", "your own sampled", "Your own answers", "YOUR score",
                       "your weights", "you = the current", "your full outputs", "you do not always get right",
                       "becomes the next editor", "best-screened usable candidate is kept")


def recipient_on(cfg: dict) -> bool:
    return bool(fw01_cfg(cfg).get("recipient_prompt"))


def recipient(text: str) -> str:
    """The recipient wording of an RP text (system prompt, screen block, diagnosis turn); raises if a self-reference
    is left."""
    for old, new in RECIPIENT_REPLACE:
        text = text.replace(old, new)
    left = [w for w in RECIPIENT_FORBIDDEN if w in text]
    if left:
        raise ValueError(f"fw01 recipient wording: self-references left {left}; update RECIPIENT_REPLACE")
    return text


# (old, new) on the assembled system prompt; every `old` must be present (a prompt change upstream fails loudly)
RP_REPLACE = [
    ("(acts and\n  train_loss run the model and take real time)", "(acts runs the model and takes real time)"),
    ("forward passes (acts / train_loss)", "forward passes (acts)"),
    ("rejected: o_proj layers 20-24, train_loss +0.03 at scale 0.5 and +0.01 at -0.5",
     "rejected: o_proj layers 20-24, the contrast direction there was nearly orthogonal to the outputs"),
    ("The gate compares your LoRA with the current model: the target score must rise.",
     "Candidates are compared with the current model on the held-out problems: the target score must rise."),
    (" Screen constructions cheaply with api.train_loss (answer NLL on train items) before you return one; earlier "
     "candidates' gate results (broken / fixed ids) are in search_history / read_record.", ""),
    ("SVDs, train items, earlier candidates, compare, try constructions", "SVDs, train items, try constructions"),
]
# only in the search_history line, which FW-01 sessions-only runs switch off (editor.history_tool: false)
RP_REPLACE_HISTORY = [("its note, its target gain, score and gate outcome;", "and its note;")]
HISTORY_MARK = "search_history(gen, sort, offset)"


# tool docs (impl-00 round 1, agy MAJOR-5): the screen doc still said the candidates are evaluated on the training
# items, and the LoRA-handle docs advertise api.candidate, which FW-01 sessions do not have
RP_SCREEN_DOC = ("(the set your candidates are evaluated on; prompt / gold may be read)", "(prompt / gold may be read)")
CANDIDATE_MENTION = " or an earlier candidate's LoRA (api.candidate(cid))"


def rp_tool_docs(docs: dict, rp: bool) -> dict:
    out = dict(docs)
    if rp and "screen_results" in out:
        out["screen_results"] = must_replace(out["screen_results"], *RP_SCREEN_DOC)
    if "candidate" not in out:
        out = {k: v.replace(CANDIDATE_MENTION, "") for k, v in out.items()}
    return out


def must_replace(text: str, old: str, new: str) -> str:
    """str.replace that refuses to be a silent no-op: an RP rewrite whose target text changed upstream would leave
    the gate / train_loss wording in the editor's prompt (impl-00 round 1)."""
    if old not in text:
        raise ValueError(f"fw01 RP interface: prompt text changed upstream, cannot find {old[:60]!r}")
    return text.replace(old, new)


def rp_system(text: str) -> str:
    history = HISTORY_MARK in text
    for old, new in RP_REPLACE + (RP_REPLACE_HISTORY if history else []):
        text = must_replace(text, old, new)
    return text


RP_TASK_TAIL = ("Single-domain run: candidates are evaluated on these items only.",
                "Candidates are scored on held-out problems of the same domain, not on these items.")
RP_SCREEN_OLD = "(the fixed set every candidate is evaluated on; you = the current model,"
RP_SCREEN_NEW = "(you = the current model,"
RP_BUDGET_LINE = ("No api.evaluate this generation: every returned candidate gets one gate evaluation automatically",
                  "No api.evaluate and no candidate score this generation: candidates are scored after the session")


def rp_config_checks(cfg: dict) -> list[str]:
    """Settings the RP interface needs (Paper_Plan §2.2, RP §2.1): problems to report at startup."""
    out = []
    tools = cfg.get("tools") or {}
    if tools.get("train_loss", True):
        out.append("fw01.interface rp needs tools.train_loss: false")
    if tools.get("compare", True):
        out.append("fw01.interface rp needs tools.compare: false")
    ed = cfg.get("editor") or {}
    if int(ed.get("tool_rounds") or 0) != 30:
        out.append(f"fw01.interface rp expects editor.tool_rounds 30 (got {ed.get('tool_rounds')})")
    if int(ed.get("turn_max_tokens") or 0) != 16384:
        out.append(f"fw01.interface rp expects editor.turn_max_tokens 16384 (got {ed.get('turn_max_tokens')})")
    return out


def fw01_config_checks(cfg: dict) -> list[str]:
    """Settings every fw01 run needs (checked at startup, mock runs too)."""
    fc = fw01_cfg(cfg)
    out = []
    if fc.get("sessions_only"):
        if (cfg.get("tools") or {}).get("candidate", True) is not False:
            out.append("fw01.sessions_only needs tools.candidate: false (the sessions are independent)")
        if (cfg.get("editor") or {}).get("history_tool", True) is not False:
            out.append("fw01.sessions_only needs editor.history_tool: false (generation 0 has no history, and the "
                       "tool's text describes gate results)")
    if (fc.get("editor_adapter") or fc.get("editor_zero_like")) and not fc.get("recipient_prompt"):
        out.append("an editor swap (fw01.editor_adapter / editor_zero_like) needs fw01.recipient_prompt: true (both "
                   "arms get the same recipient wording; audit-01 #23)")
    if fc.get("sessions_only") and not fc.get("screen_ids_file"):
        out.append("fw01.sessions_only needs fw01.screen_ids_file (the screen group's ids); refusing to fall back to "
                   "Paper B's own draw")
    arms = fc.get("arms") or {}
    if arms and int(arms.get("group") or 0) not in range(1, 7):
        out.append(f"fw01.arms.group must be 1..6 (got {arms.get('group')!r})")
    if fc.get("screen_ids_file"):
        try:
            screen_ids(cfg)
        except (OSError, ValueError) as e:
            out.append(f"fw01.screen_ids_file: {e}")
    return out
