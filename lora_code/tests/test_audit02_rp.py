"""audit-01 / audit-02 pre-GPU fixes of the RP interface, the editor loop, the mock chain and the old eval chain
(experiment_method/recursive-self-weight-editing__FW-01-editor-competence/discussion/audit-0{1,2}/decisions.md).

  python3 -I -m pytest -q lora_code/tests/test_audit02_rp.py
"""
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

HAVE_YAML = importlib.util.find_spec("yaml") is not None
HAVE_TORCH = importlib.util.find_spec("torch") is not None
needs_yaml = pytest.mark.skipif(not HAVE_YAML, reason="needs yaml")


# ---------------------------------------------------------------- configs as the FW-01 launch scripts merge them
def _merge(a, b):
    for k, v in b.items():
        a[k] = _merge(a.get(k) or {}, v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def _cfg(*extra):
    import yaml
    cfg = yaml.safe_load((REPO / "lora_code/configs/base.yaml").read_text())
    for f in ("lora_code/configs/domains/math.yaml", "plan/configs/run/B_math_r30_nosig.yaml") + extra:
        if (REPO / f).exists():
            _merge(cfg, yaml.safe_load((REPO / f).read_text()) or {})
    cfg.setdefault("fw01", {})["screen_ids_file"] = "fw01/data/roles/screen_1.json"
    if "group" in (cfg["fw01"].get("arms") or {}):
        cfg["fw01"]["arms"]["group"] = 1
    return cfg


def _e2():
    return _cfg("fw01/configs/E2_sessions.yaml")


def _e3():
    return _cfg("fw01/configs/E2_sessions.yaml", "fw01/configs/E3c_swap.yaml")


SUMMARY = {"n_items": 3, "samples_per_item": 4, "accuracy": 0.5, "correct_counts": {"0": 1, "1": 2},
           "truncation_rate": 0.1, "cut_thinking": 2, "cut_answer": 1, "stopped_no_answer": 0,
           "failing": [{"id": "x", "prompt": "Prove that your weights add up; YOUR OWN answers count.",
                        "answers": ["1"], "scores": [0.0], "finish": ["length"], "length_chars": [99]}]}


# ---------------------------------------------------------------- 1. E3(c) recipient templates (R2-5 / V2-M3)
@needs_yaml
def test_e2_rp_treatment_text_is_pinned():
    """E0_cost / E2 keep the pre-registered RP text verbatim (user 2026-12-05): the RP sentences are present byte for
    byte, no recipient template leaks in, and the prompt head (everything before the tool list, which other edits
    may document differently) is pinned by hash."""
    from lora_code import fw01_hooks as FW
    from lora_code.prompts import SCREEN_STRATEGY, screen_text, system_prompt
    for cfg in (_e2(), _cfg("fw01/configs/E0_cost.yaml")):
        assert not FW.recipient_on(cfg)
        t = system_prompt(cfg, budget={"gpu_seconds": 300}, mode="scratch", gate_n=500)
        for s in ("You are " + FW.RP_WHO + ".", "You are editing yourself.",
                  FW.RP_SCORING.format(n=4, max_tokens=16384), FW.RP_DATA_ACCESS, SCREEN_STRATEGY.format(n=4)):
            assert s in t, s[:80]
        assert "Of the generation's candidates the best-screened usable one is kept." in t
        for r in (FW.RECIPIENT_WHO, FW.RECIPIENT_WHOSE, FW.RECIPIENT_DATA_ACCESS, "recipient"):
            assert r not in t
        head = t.split("\nTools\n", 1)[0]
        assert hashlib.sha256(head.encode()).hexdigest() == E2_HEAD_SHA256, hashlib.sha256(head.encode()).hexdigest()
    s = screen_text(SUMMARY, rp=True)
    assert s == E2_SCREEN_TEXT
    assert FW.DIAGNOSIS_FIRST.startswith("Before any tool call, write a structured diagnosis of where YOUR score")


# sha256 of the E0_cost / E2 system prompt before "\nTools\n" (2026-12-05). Changes since 529d945: audit-01 #26 (the
# note example's gradient wording) and the read_record line dropped (the tool is not registered in sessions_only
# runs without history, moderator 2026-12-05); update only with a run_report deviation
E2_HEAD_SHA256 = "c6bd8ccd0acdf10023e5b68ddf6f869ac0e6eb5e54426f19254999493aad3558"
E2_SCREEN_TEXT = (
    "Your own answers on the 3 training items (you = the current model, 4 sampled answer(s) per item with the scoring "
    "decoding): accuracy avg@4 0.5; items by number of correct samples {\"0\": 1, \"1\": 2}; truncation rate 0.1 "
    "(samples cut at the token limit: 2 while still thinking, 1 while answering); finished samples without an "
    "extracted answer: 0.\nA few items you do not always get right:\n"
    + json.dumps(SUMMARY["failing"][0], ensure_ascii=False)
    + "\nEvery item and your full outputs: api.screen_results(filter=...) / api.screen_output(id, sample) (free, also "
      "in run_python).")


@needs_yaml
def test_e3c_every_text_is_a_recipient_template(tmp_path):
    from lora_code import fw01_hooks as FW
    from lora_code.prompts import screen_text, system_prompt
    from lora_code.tools import tools_for_mode
    cfg = _e3()
    assert FW.recipient_on(cfg) and FW.rp_on(cfg) and FW.fw01_config_checks(cfg) == []
    t = system_prompt(cfg, budget={"gpu_seconds": 300}, mode="scratch", gate_n=500)
    blob = t + "\n" + "\n".join(tools_for_mode("scratch", cfg=cfg).values()) + FW.RECIPIENT_DIAGNOSIS_FIRST
    for bad in FW.RECIPIENT_FORBIDDEN + ("answered by YOU", "your extracted answers", "Find what you get wrong",
                                         "one of your sampled answers", "usable one is kept"):
        assert bad not in blob, bad
    assert "answered by the recipient model" in t and "the recipient's extracted answers" in t
    assert "the recipient model's sampled answers" in blob and FW.RECIPIENT_SCORING.format(n=4, max_tokens=16384) in t
    # the item text says "your weights" / "YOUR OWN": the check runs on the templates, so it does not trip
    s = screen_text(SUMMARY, rp=True, recipient=True)
    assert s.startswith("The recipient model's answers") and "Prove that your weights add up" in s
    assert "Every item and the recipient's full outputs" in s
    # api.describe() is what run_python's api shows: the same recipient docs (the mock workspace registers them)
    if HAVE_TORCH:
        from lora_code.mock import MockStore
        from lora_code.primitives.train import TrainData
        from lora_code.tools import Workspace
        ws = Workspace(mock=True, store=MockStore(), cfg=cfg, out_dir=tmp_path, budget={"gpu_seconds": 300},
                       train=TrainData({"t/0": {"messages": [{"role": "user", "content": "q"}], "target": "a",
                                                "source": "gold"}}))
        desc = ws.build_api().describe()
        assert "the recipient model's sampled answers" in desc
        assert not [w for w in FW.RECIPIENT_FORBIDDEN if w in desc]


@needs_yaml
def test_recipient_needs_the_rp_interface():
    from lora_code import fw01_hooks as FW
    from lora_code.prompts import screen_text, system_prompt
    cfg = _e3()
    cfg["fw01"]["interface"] = None
    assert any("recipient_prompt needs fw01.interface rp" in m for m in FW.fw01_config_checks(cfg))
    with pytest.raises(ValueError):
        system_prompt(cfg, budget={"gpu_seconds": 300}, mode="scratch", gate_n=500)
    with pytest.raises(ValueError):
        screen_text(SUMMARY, rp=False, recipient=True)
    with pytest.raises(ValueError):
        FW.check_recipient("Find what you get wrong and why", "x")


@needs_yaml
def test_no_gradient_wording_and_lengths_are_characters():
    """audit-01 #26 and #19: no gradient statistic in the note example; screen lengths are characters."""
    from lora_code.prompts import system_prompt
    from lora_code.tools import RECIPIENT_SCREEN_DOCS, SCREEN_DOCS
    for cfg in (_e2(), _e3()):
        t = system_prompt(cfg, budget={"gpu_seconds": 300}, mode="scratch", gate_n=500)
        assert "gradient statistic" not in t and "gradient norm" not in t
    for docs in (SCREEN_DOCS, RECIPIENT_SCREEN_DOCS):
        assert "characters of each sample" in docs["screen_results"] and "not tokens" in docs["screen_results"]


# ---------------------------------------------------------------- 2. mock: per-session thread / editor (M10, P-m5)
class _Tools:
    """Chat tools stand-in: run_python answers {} (the mock policy's exploration rounds)."""

    def schemas(self):
        return [{"type": "function", "function": {"name": "run_python", "parameters": {"type": "object"}}}]

    def call(self, name, arguments, ctx, r, i, deadline_s=None):
        return {"content": "{}", "ok": True, "seconds": 0.0, "args": None}


@needs_yaml
def test_mock_sessions_take_distinct_paths_per_thread_and_arm(tmp_path):
    """Both E3(c) arms and both threads of each arm get distinct mock programs after the diagnosis turn (the
    follow-up message has no thread tag), each arm with its own skill, and the mock diagnosis is not empty."""
    from rsicore.editor import Editor
    from lora_code import fw01_hooks as FW
    from lora_code.run import mock_policy
    from lora_code.tools import editor_mock_policy
    cfg = _e3()
    arms = {0: "m_end", 1: "editor_zero_like", 2: "m_end", 3: "editor_zero_like"}
    skill = {"m_end": 0.9, "editor_zero_like": 0.3}
    progs, firsts = {}, {}
    for th, name in arms.items():
        pol = editor_mock_policy(mock_policy(42, 0, "scratch", skill=skill[name], thread=th, editor=name,
                                             tensor_compute=True, paper=False), cfg)
        ed = Editor("http://unused", name, system_prompt="S", seed=th, transcript=tmp_path / f"t{th}.jsonl",
                    tools=_Tools(), mock_policy=pol, tool_rounds=3, diagnosis_first=FW.RECIPIENT_DIAGNOSIS_FIRST,
                    diagnosis_done=FW.DIAGNOSIS_DONE)
        progs[th] = ed.propose(f"[thread={th} step=0]\nGeneration 0.", ctx={"cid": f"g00_t{th}_s00"})
        lines = [json.loads(x) for x in (tmp_path / f"t{th}.jsonl").read_text().splitlines()]
        diag = [x for x in lines if x.get("kind") == "diagnosis"][0]["detail"]["content"]
        assert diag.strip() and f"thread {th}" in diag and name in diag
        users = [x["content"] for x in lines if x.get("role") == "user"]
        firsts[th] = users
        assert ed.last_stats["diagnosis"]["empty"] is False
        assert f"thread {th} step 0" in progs[th] and f"# mock editor model: {name}" in progs[th]
    assert len(set(progs.values())) == 4


def test_mock_policy_finds_the_tagged_message_and_explicit_thread():
    from lora_code.mock import make_mock_policy
    hist = [{"role": "user", "content": "[thread=3 step=0]\ncontext"}, {"role": "assistant", "content": "diag"},
            {"role": "user", "content": "Diagnosis recorded. The tools are open now."}]
    assert "thread 3 step 0" in make_mock_policy(1)(hist)              # no collapse to thread 0
    assert "thread 5 step 0" in make_mock_policy(1, thread=5)(hist)    # the explicit thread wins
    assert make_mock_policy(1).diagnosis(hist).strip()


# ---------------------------------------------------------------- 8. editor: empty diagnosis, forced notice, retries
def test_empty_diagnosis_is_not_acknowledged_and_forced_notice_survives_an_empty_loop(tmp_path):
    from rsicore.chat_tools import FORCED_MARK
    from rsicore.editor import Editor
    seen = []

    def pol(msgs):
        seen.append(msgs)
        return "def main(api):\n    return {'lora': None}\n"
    pol.diagnosis = lambda msgs: ""
    ticks = iter([0.0] + [1e9] * 100)                     # the wall limit is passed right after the diagnosis
    ed = Editor("http://unused", "m", system_prompt="S", seed=1, transcript=tmp_path / "e.jsonl", tools=_Tools(),
                mock_policy=pol, tool_rounds=3, proposal_wall_s=10, clock=lambda: next(ticks),
                diagnosis_first="Diagnose first.", diagnosis_done="Diagnosis recorded. The tools are open now.")
    code = ed.propose("[thread=0 step=0] ctx", ctx={"cid": "c0"})
    assert "def main" in code and ed.last_stats["diagnosis"]["acknowledged"] is False
    users = [m["content"] for m in seen[-1] if m["role"] == "user"]
    assert users[-1].startswith("No diagnosis was recorded (your reply was empty).")
    assert "Diagnosis recorded" not in users[-1] and FORCED_MARK in users[-1]
    ev = [json.loads(x) for x in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert [x for x in ev if x.get("kind") == "forced_final"][0]["detail"]["on"] == "user_message"


def test_extract_python_drops_an_unclosed_think_block():
    from rsicore.editor import extract_python
    assert extract_python("<think>\nplan\n```python\nbad = 1\n```") == ""
    assert extract_python("plan\n```python\nok = 1\n```\n<think> more ```python\nbad = 2\n```") == "ok = 1\n"
    assert extract_python("<think>a</think>\n```python\nx = 1\n```") == "x = 1\n"


def test_infra_failures_retry_and_are_not_replayed(tmp_path):
    """audit-01 #15: an infrastructure EditorReplyError (INFRA_MARK) is retried live with the same message and seed,
    and a recorded one is never replayed on a rerun."""
    from rsicore.editor import INFRA_MARK, Editor, EditorReplyError

    class Flaky(Editor):
        fails = 1

        def _run_loop(self, base, p, ctx, emit):
            if Flaky.fails > 0:
                Flaky.fails -= 1
                raise EditorReplyError(f"{INFRA_MARK} editor reply timed out after 10s on the final turn")
            return super()._run_loop(base, p, ctx, emit)
    pol = lambda msgs: "def main(api):\n    return {'lora': None}\n"   # noqa: E731
    t = tmp_path / "f.jsonl"
    ed = Flaky("http://unused", "m", system_prompt="S", seed=1, transcript=t, tools=_Tools(), mock_policy=pol,
               tool_rounds=2, infra_retries=2)
    assert "def main" in ed.propose("msg", ctx={"cid": "c0"}) and ed.last_stats["infra_retries"] == 1
    Flaky.fails = 5                                         # every attempt fails: raised after 1 + 2 attempts
    t2 = tmp_path / "g.jsonl"
    ed2 = Flaky("http://unused", "m", system_prompt="S", seed=1, transcript=t2, tools=_Tools(), mock_policy=pol,
                tool_rounds=2, infra_retries=2)
    with pytest.raises(EditorReplyError):
        ed2.propose("msg", ctx={"cid": "c0"})
    assert Flaky.fails == 2
    calls = []
    ed3 = Editor("http://unused", "m", system_prompt="S", seed=1, transcript=t2, tools=_Tools(),
                 mock_policy=lambda msgs: calls.append(1) or "def main(api):\n    return {'lora': None}\n",
                 tool_rounds=2)
    assert "def main" in ed3.propose("msg", ctx={"cid": "c0"}) and calls      # ran live, not the recorded failure


def test_failure_classes_and_requeue(tmp_path):
    from lora_code.common import failure_class
    from lora_code.run import requeue_infra_failures
    assert failure_class(None, {"modules": 3})[0] == "ok"
    assert failure_class(None, {"keep": True, "modules": 0}) == ("no_submission", "kept")
    assert failure_class("no ```python block in the reply")[0] == "no_submission"
    assert failure_class("editor failed: editor request rejected: context")[0] == "no_submission"
    assert failure_class("editor failed: [infra] editor reply timed out after 3600s")[0] == "infra"
    assert failure_class("program failed: ToolError: RuntimeError: CUDA out of memory")[0] == "infra"
    assert failure_class("program failed: BudgetExceeded: budget 'gpu_seconds' exhausted")[0] == "budget_exhausted"
    # moderator 2026-12-05: the build's BUDGET_EXHAUSTED prefix is a candidate outcome even with infra-like text
    from lora_code.common import BUDGET_EXHAUSTED_PREFIX
    from lora_code.tools import BUDGET_EXHAUSTED
    assert BUDGET_EXHAUSTED_PREFIX == BUDGET_EXHAUSTED
    assert failure_class(BUDGET_EXHAUSTED + "program failed: ToolError: connection refused, budget")[0] == \
        "budget_exhausted"
    assert failure_class("program failed: timeout: killed after 1800s")[0] == "program"
    assert failure_class("program failed: KeyError: 'x'")[0] == "program"
    assert failure_class("build_fn raised OSError: disk")[0] == "infra"
    rows = [{"cid": "a", "error": None, "artifact": {"modules": 2}},
            {"cid": "b", "error": "program failed: ConnectionError: Connection refused", "artifact": None},
            {"cid": "c", "error": "program failed: ValueError", "artifact": None}]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert requeue_infra_failures(tmp_path) == ["b"]
    left = [json.loads(x)["cid"] for x in (tmp_path / "candidates.jsonl").read_text().splitlines()]
    assert left == ["a", "c"] and requeue_infra_failures(tmp_path) == []


# ---------------------------------------------------------------- 4. E3(c) pairs share a replica (M20)
def test_e3c_pairs_share_a_replica():
    from lora_code import fw01_hooks as FW
    cfg = {"fw01": {"editor_interleave": True}}
    reps = [FW.replica_index(cfg, th, 6) for th in range(8)]
    assert reps == [0, 0, 1, 1, 2, 2, 3, 3]
    arm_a = {FW.replica_index(cfg, th, 6) for th in range(0, 12, 2)}
    arm_b = {FW.replica_index(cfg, th, 6) for th in range(1, 12, 2)}
    assert arm_a == arm_b == set(range(6))                   # both arms on every replica, never split by parity
    assert [FW.replica_index({}, th, 6) for th in range(8)] == [0, 1, 2, 3, 4, 5, 0, 1]


# ---------------------------------------------------------------- 5. eval.limit refused, screen bound by hash
def test_real_runs_refuse_eval_limit_and_screen_binding(tmp_path):
    from lora_code import fw01_hooks as FW
    from lora_code.run import Run
    rc = SimpleNamespace(domain="math", run_dir=tmp_path, mock=False)
    with pytest.raises(RuntimeError, match="eval.limit"):
        Run(rc, {"eval": {"limit": 2}}).fixed_ids()
    p = REPO / "fw01/data/roles/screen_1.json"
    if not p.exists():
        pytest.skip("no FW-01 screen file on this machine")
    cfg = {"fw01": {"screen_ids_file": "fw01/data/roles/screen_1.json"}}
    ids = FW.screen_ids(cfg)
    items = {i: {"prompt": f"p{i}", "reference": "1"} for i in ids}
    b1 = FW.screen_binding(cfg, items)
    assert b1["n"] == len(ids) and b1 == FW.screen_binding(cfg, dict(items)) and len(b1["items_sha256"]) == 64
    items[ids[0]] = {"prompt": "changed", "reference": "1"}
    assert FW.screen_binding(cfg, items)["items_sha256"] != b1["items_sha256"]
    with pytest.raises(ValueError):
        FW.screen_binding(cfg, {})
    # moderator 2026-12-05: the laptop mock chain lacks the screen texts: recorded, not a hard failure
    lax = FW.screen_binding(cfg, {ids[0]: items[ids[0]]}, strict=False)
    assert lax["ids_sha256"] == b1["ids_sha256"] and lax["items_missing"] == len(ids) - 1
    assert "items_sha256" not in lax and len(lax["items_missing_sample"]) <= 5


# ---------------------------------------------------------------- moderator 2026-12-05 follow-ups
@needs_yaml
def test_tool_protocol_matches_the_switches():
    """read_record only when registered (sessions_only + no history: not), the exploration budget as it is, and the
    per-session build budget named in non-RP isolated runs (the RP wording is pre-registered and kept)."""
    from lora_code.prompts import (BUDGET_SESSION, EXPLORE_GPU, READ_RECORD_LINE, ContextRenderer, system_prompt)
    rr = READ_RECORD_LINE.split("(")[0].strip()
    e2 = system_prompt(_e2(), budget={"gpu_seconds": 900}, mode="scratch", gate_n=500)
    assert rr not in e2 and "exploring spends none of the budgets below (the GPU tools" in e2
    cfg = _e2()
    cfg["fw01"]["interface"] = None                       # non-RP isolated run
    t = system_prompt(cfg, budget={"gpu_seconds": 900}, mode="scratch", gate_n=500)
    assert rr not in t and BUDGET_SESSION in t and EXPLORE_GPU.format(secs=600) in t
    base = _cfg()                                         # not isolated, history on: read_record is listed
    base["fw01"]["sessions_only"] = False
    base["editor"]["history_tool"] = True
    t = system_prompt(base, budget={"gpu_seconds": 900}, mode="scratch", gate_n=500)
    assert rr in t and BUDGET_SESSION not in t
    ctx = ContextRenderer.__new__(ContextRenderer)
    ctx.budget_fn, ctx.rp, ctx.timeout_s = (lambda: {"gpu_seconds": 900, "gpu_seconds_left": 800,
                                                      "per_session": True}), False, None
    assert "of this session's own budget" in ctx.budget_line([])
    ctx.rp = True
    assert "own budget" not in ctx.budget_line([])


def test_failed_builds_keep_their_session_budget_use(tmp_path):
    """rsicore.search merges build_fn.failed_cost(cid) into the cost of a failed candidate."""
    from rsicore import editor as E
    from rsicore import search as S
    from lora_code.common import failure_class

    def build(program, cid):
        if cid.endswith("t1_s00"):
            return {"cid": cid, "modules": 1, "explore_gpu_s": 0.0}, None
        return None, "budget exhausted (candidate outcome): program failed: BudgetExceeded"
    build.failed_cost = lambda cid: {"explore_gpu_s": 1.5, "build_gpu_s": 900.0, "budget_exhausted": True}

    def factory(th):
        return E.Editor("http://unused", "m", system_prompt="S", seed=th,
                        transcript=tmp_path / "editor" / f"thread_{th}.jsonl",
                        mock_policy=lambda h: "def main(api):\n    return None\n")
    rc = SimpleNamespace(paper="B", run_dir=tmp_path, out_dir=tmp_path)
    out = S.inner_search(rc, 0, editor_factory=factory, render_context=lambda h, th: "ctx", build_fn=build,
                         screen_fn=lambda art, cid: (None, {}), threads=2, steps=1, out_dir=tmp_path / "gen")
    bad = [c for c in out if c.error][0]
    assert bad.cost["build_gpu_s"] == 900.0 and bad.cost["budget_exhausted"] is True
    assert failure_class(bad.error, bad.artifact)[0] == "budget_exhausted"
    good = [c for c in out if not c.error][0]
    assert "build_gpu_s" not in good.cost                 # a built candidate carries it in its artifact
    rec = [json.loads(x) for x in (tmp_path / "gen" / "candidates.jsonl").read_text().splitlines()]
    assert any((r.get("cost") or {}).get("budget_exhausted") for r in rec)


# ---------------------------------------------------------------- 7 / 9. screen views: true cut state, no forced </think>
def test_screen_cut_state_counts_and_no_forced_close():
    from rsicore import screen_view as SV
    assert SV.cut_state("", "long thinking", "length") == "thinking"          # qwen3 parser: unterminated thinking
    assert SV.cut_state("partial answer", "thinking", "length") == "answer"   # parser split, cut while answering
    assert SV.cut_state("thinking only", None, "length") == "thinking"        # no parser, no </think>
    assert SV.cut_state("t</think> ans", None, "length") == "answer"
    assert SV.cut_state("ans", "t", "stop") is None
    rec = {"id": "q", "score": 0.25, "sample_scores": [1.0, 0.0, 0.0, 0.0], "parsed_answer": ["1", None, None, None],
           "raw_output": ["\\boxed{1}", "", "half", "no box"], "reasoning": ["r0", "r1 " * 10, "r2", "r3"],
           "finish_reason": ["stop", "length", "length", "stop"]}
    s = SV.summary({"d": [rec]}, {"d": {"q": {"prompt": "P", "reference": "1"}}})
    assert (s["cut_thinking"], s["cut_answer"], s["stopped_no_answer"]) == (1, 1, 1)
    f = s["failing"][0]
    assert f["finish"] == rec["finish_reason"] and f["length_chars"][0] == len("r0") + len("\\boxed{1}")
    assert f["cut"] == [None, "thinking", "answer", None]
    o = SV.output(rec, sample=1)
    assert o["cut"] == "thinking" and o["text"].startswith("<think>\nr1") and "</think>" not in o["text"]
    assert "</think>" in SV.output(rec, sample=2)["text"]
    row = SV.rows({"d": [rec]})[0]
    assert row["cut"] == [None, "thinking", "answer", None] and "truncated_thinking" not in row


def test_normalise_records_true_cut_counts(tmp_path):
    from rsicore import evaluate as EV
    recs = [{"id": "a", "sample_scores": [0.0, 1.0], "score": 0.5, "finish_reason": ["length", "length"],
             "raw_output": ["", "answer 42"], "reasoning": ["thinking", "thought"]}]
    s = EV._normalise("t", {"accuracy": 0.5}, recs, True, tmp_path)
    assert recs[0]["score"] == 0.5 and (recs[0]["cut_thinking"], recs[0]["cut_answer"]) == (1, 1)
    assert (s["cut_thinking"], s["cut_answer"]) == (1, 1) and s["accuracy"] == 0.5


# ---------------------------------------------------------------- 3. old eval chain: incomplete is never a 0
def test_client_rejects_empty_and_partial_replies():
    from evallib.client import choice_view, response_problem
    ok = {"choices": [{"index": 1, "message": {"content": "b"}, "finish_reason": "stop"},
                      {"index": 0, "message": {"content": "a"}, "finish_reason": "length"}]}
    assert response_problem(ok, {"n": 2}) is None
    assert [c["content"] for c in choice_view(ok)] == ["a", "b"]               # sample k = choice index k
    assert response_problem({"choices": []}, {"n": 1}) == "no choices"
    assert "1 of 2" in response_problem({"choices": ok["choices"][:1]}, {"n": 2})
    assert "indices" in response_problem({"choices": [dict(c, index=0) for c in ok["choices"]]}, {"n": 2})
    assert "finish_reason" in response_problem({"choices": [{"index": 0, "message": {}, "finish_reason": None}]}, {})


def test_failed_generation_is_pending_not_zero():
    from evallib.tasks import Task
    task = Task.__new__(Task)
    task.name, task.dataset = "math", "math"
    rec = task.make_record({"id": "q", "split_pool": "pool"}, "0", [], [], [], [])
    assert rec["score"] is None and rec["status"] == "generation_failed"


def _fake_run_eval(monkeypatch, plan):
    """subprocess.run stand-in for run_eval: writes <out>/<task>.jsonl + summary.json; plan(call_no, ids) -> records."""
    import subprocess
    calls = []

    def fake(cmd, capture_output=True, text=True):
        out = Path(cmd[cmd.index("--out") + 1])
        task = cmd[cmd.index("--task") + 1]
        ids = json.loads(Path(cmd[cmd.index("--ids-file") + 1]).read_text())
        calls.append(ids)
        recs = plan(len(calls), ids)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        (out / "summary.json").write_text(json.dumps({task: {"accuracy": 0.0, "n": len(recs), "decoding": {"n": 2},
                                                             "status_counts": {"ok": len(recs)},
                                                             "n_generation_errors": 0}}))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", fake)
    return calls


def _rec(i, ok=True):
    if ok:
        return {"id": i, "unit_id": "0", "sample_scores": [1.0, 0.0], "score": 0.5, "finish_reason": ["stop", "stop"],
                "raw_output": ["a", "b"], "reasoning": [None, None], "status": "ok"}
    return {"id": i, "unit_id": "0", "sample_scores": [], "score": None, "finish_reason": [], "raw_output": None,
            "reasoning": None, "status": "generation_failed"}


def test_score_retries_incomplete_items_then_marks_them(monkeypatch, tmp_path):
    from rsicore import evaluate as EV
    # first pass: "b" failed, "c" missing; the retry returns both complete
    calls = _fake_run_eval(monkeypatch, lambda k, ids: [_rec(i, ok=(k > 1 or i == "a")) for i in ids if k > 1 or i != "c"])
    r = EV.score("http://x", "m", "simple_math_pool", pool="pool", ids=["a", "b", "c"], out_dir=tmp_path / "s1",
                 decoding={"n": 2})
    assert calls == [["a", "b", "c"], ["b", "c"]]
    assert [x["status"] for x in r.records] == ["ok", "ok", "ok"] and r.summary["n_incomplete"] == 0
    # the retry fails too: incomplete with score None (never 0), counted in the summary
    _fake_run_eval(monkeypatch, lambda k, ids: [_rec(i, ok=(i == "a")) for i in ids])
    r = EV.score("http://x", "m", "simple_math_pool", pool="pool", ids=["a", "b"], out_dir=tmp_path / "s2",
                 decoding={"n": 2})
    b = [x for x in r.records if x["id"] == "b"][0]
    assert b["status"] == "incomplete" and b["score"] is None and r.summary["n_incomplete"] == 1
    assert r.summary["status_counts"] == {"ok": 1, "incomplete": 1} and r.summary["accuracy"] == 0.5
    assert not EV.is_complete(b, 2) and EV.is_complete(r.records[0], 2)
    assert EV.incomplete_reason(dict(_rec("z"), finish_reason=["stop"], sample_scores=[1.0]), 2) == "1 of 2 samples"
    assert "finish state" in EV.incomplete_reason(dict(_rec("z"), finish_reason=["stop", "abort"]), 2)


def test_score_split_counts_status_over_all_parts(monkeypatch, tmp_path):
    from rsicore import evaluate as EV
    _fake_run_eval(monkeypatch, lambda k, ids: [_rec(i, ok=(i != "d")) for i in ids])
    r = EV.score_split(["http://a", "http://b"], "m", "simple_math_pool", pool="pool", ids=["a", "b", "c", "d"],
                       out_dir=tmp_path, decoding={"n": 2})
    assert r.summary["status_counts"] == {"ok": 3, "incomplete": 1} and r.summary["n_incomplete"] == 1
    assert r.summary["n"] == 4 and abs(r.summary["accuracy"] - 0.5) < 1e-12           # the incomplete item is not a 0
