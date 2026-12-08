"""Unit tests of the iter-0 code (rse/). Run: python3 -I -m pytest -q rse/tests"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

_old = {k: os.environ.get(k) for k in ("FW01_MODEL", "FW01_BUDGET")}
from rse import config as C  # noqa: E402
from rse import guard as GU  # noqa: E402
from rse import note as N  # noqa: E402
from rse import notes as NO  # noqa: E402
from rse import readouts as R  # noqa: E402
from rse import sets as SE  # noqa: E402
from rse.analyze import RULES, decide, paired_bootstrap  # noqa: E402

for _k, _v in _old.items():          # rse.config sets FW01_MODEL on import; do not leak it into other test modules
    if _v is None:
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = _v


# ---------------------------------------------------------------- sets
def test_sets_disjoint_exclusions_and_hashes():
    src = SE.source()
    d = SE.build(src)
    roles = d["roles"]
    assert {r: len(v) for r, v in roles.items()} == C.SET_SIZES
    SE.assert_disjoint(roles)
    excl = src["selfwrite_eval"] | src["selfwrite_test"] | src["paperb_screens_seed42_r0_6"] | src["fw01_roles"]
    for ids in roles.values():
        assert not set(ids) & excl
        assert set(ids) <= set(src["pool"])
    man = SE.load()                                   # the committed manifest equals a fresh draw
    assert man["sha256"] == d["sha256"]
    assert "sealed" not in man["roles"] and man["sealed"]["sha256"] == SE.sha(roles["sealed"])
    assert len(man["sealed"]["id_sha256"]) == 1000
    assert SE.build(src)["sha256"] == d["sha256"]     # deterministic
    with pytest.raises(PermissionError):
        SE.role("sealed")


def test_sets_fail_loudly_when_pool_too_small():
    src = SE.source()
    small = dict(src, pool=src["pool"][:3000])
    with pytest.raises(SystemExit, match="too small"):
        SE.build(small)


# ---------------------------------------------------------------- guard
class FakeTrain:
    def __init__(self, ids):
        self._ids = list(ids)

    def ids(self):
        return list(self._ids)

    def get(self, ids):
        for i in ids:
            if i not in self._ids:
                raise PermissionError("not a train id")
        return [{"messages": [{"content": f"problem {i}"}], "target": "", "source": "gold"} for i in ids]


class FakeWS:
    def __init__(self, ids):
        self.train = FakeTrain(ids)
        self._registered = False

    def t_train_example(self, id):  # noqa: A002
        ex = self.train.get([id])[0]
        return {"prompt": ex["messages"][0]["content"]}

    def t_acts(self, module, ids=None, k=4, source="prompt", sample=0):
        self.train.get(ids or [])
        return {"module": module, "n": len(ids or [])}

    def t_screen_output(self, id, sample=0, offset=0):  # noqa: A002
        return {"text": "an answer that mentions " + str(id)}

    def t_svd(self, module, k=8):
        return {"S": [1.0]}


def _guard_and_ids():
    man = SE.load()
    return GU.AccessGuard.from_manifest(), man["roles"]


def test_guard_refuses_heldout_ids_and_scans_text():
    g, roles = _guard_and_ids()
    for r in ("E_a", "E_b", "P"):
        with pytest.raises(PermissionError, match="refused"):
            g.check_ids([roles[r][0]], "acts")
        assert g.scan(f"look at {roles[r][3]} please") == [r]
        assert g.role_of(roles[r][0].split("/", 1)[1]) == r          # bare uuid form too
    synth = GU.synthetic_probes(g, 2)                                # the sealed list itself is never read
    with pytest.raises(PermissionError):
        g.check_ids(synth, "train_example")
    mem = GU.sealed_membership(g, SE.load())
    assert mem["ok"] and mem["missing_from_guard"] == 0 and mem["n_hashes"] == mem["n_manifest"] > 0
    assert not hasattr(SE, "sealed_probe_ids")
    g.check_ids(roles["S"][:5], "acts")                               # S passes
    assert g.scan(json.dumps(roles["S"][:5])) == []


def test_install_workspace_guard_and_selfcheck():
    g, roles = _guard_and_ids()
    ws = FakeWS(roles["S"][:10])
    names = GU.install_workspace_guard(ws, g)
    assert set(names) == {"acts", "screen_output", "train_example"}
    with pytest.raises(PermissionError, match="rse access guard"):
        ws.t_train_example(id=roles["E_a"][0])
    with pytest.raises(PermissionError, match="rse access guard"):
        ws.t_acts("layers.1.mlp.down_proj", ids=[roles["E_b"][0]])
    with pytest.raises(PermissionError, match="result would contain"):
        ws.t_screen_output(id=roles["S"][0] + " " + roles["E_b"][1])   # output scan: a held-out id in the result
    probes = {"E_a": roles["E_a"][:1], "E_b": roles["E_b"][:1], "synthetic": GU.synthetic_probes(g, 1)}
    rep = GU.selfcheck(ws, {}, g, probes, roles["S"][0], module="layers.1.mlp.down_proj")
    assert rep["pass"] and rep["n_refused"] == rep["n_calls"] == 9 and rep["positive_control"]["ok"]


class FakeChat:
    def __init__(self, leak: str | None = None):
        self.leak = leak

    def names(self):
        return ["run_python", "read_record", "search_history"]

    def call(self, name, arguments, ctx, r, i, deadline_s=None):
        return {"content": json.dumps({"ok": True, "rows": [], "text": self.leak or "fine"}), "ok": True}


def test_guarded_chat_tools_refuse_arguments_and_results():
    g, roles = _guard_and_ids()
    ct = GU.GuardedChatTools(FakeChat(), g)
    res = ct.call("read_record", json.dumps({"cid": roles["E_a"][0]}), {}, 0, 0)
    assert not res["ok"] and GU.REFUSAL in res["content"]
    ct2 = GU.GuardedChatTools(FakeChat(leak=f"item {roles['E_b'][2]} was fixed"), g)
    res = ct2.call("search_history", "{}", {}, 0, 0)
    assert not res["ok"] and GU.REFUSAL in res["content"]
    assert GU.GuardedChatTools(FakeChat(), g).call("search_history", "{}", {}, 0, 0)["ok"]


# ---------------------------------------------------------------- construction note
GOOD = {"诊断": "I read screen_results and acts on wrong vs right items; late layers carry the wrong direction.",
        "假设": "Removing that direction from the down projection should fix finished but wrong answers.",
        "构造": "project_out on layers 30-32 mlp.down_proj, rank 1 each, alpha 0.1.",
        "自检": "Checked the relative norm with inspect and that the LoRA is not empty.",
        "预期": "gain: +1.0 points; length: same"}


def _prog(note: dict) -> str:
    return ("CONSTRUCTION_NOTE = " + json.dumps(note, ensure_ascii=False) +
            "\n\ndef main(api):\n    lo = api.new_lora()['lora']\n    return {'lora': lo}\n")


def test_note_extract_validate_strip():
    p = _prog(GOOD)
    assert N.check_program(p) is None
    assert N.parse_expectation(GOOD) == {"gain_points": 1.0, "length": "same"}
    assert "CONSTRUCTION_NOTE" not in N.strip(p) and "def main" in N.strip(p)
    assert "no top-level" in N.check_program("def main(api):\n    return 1\n")
    bad = dict(GOOD)
    bad.pop("自检")
    assert "missing field" in N.check_program(_prog(bad))
    noexp = dict(GOOD, 预期="it will be better")
    msg = N.check_program(_prog(noexp))
    assert "gain:" in msg and "length:" in msg
    long = dict(GOOD, 诊断="word " * 1100)            # iter-1 C8: at most 1,000 tokens (iter-0: 300)
    assert "too long" in N.check_program(_prog(long))
    assert N.check_program(_prog(dict(GOOD, 诊断="word " * 400))) is None
    assert "dict literal" in N.check_program("CONSTRUCTION_NOTE = dict(a=1)\ndef main(api):\n    return 1\n")
    assert N.freeze(GOOD) == N.freeze(dict(GOOD))


def test_consistency_checker():
    edit = {"layers": [30, 31, 32], "leaves": ["down_proj"], "ranks": [1]}
    session = ["screen_results", "acts", "acts", "project_out", "inspect"]
    ok = N.consistency(GOOD, session, ["new_lora", "project_out"], edit)
    assert ok["consistent"] and ok["flag"] == "一致", ok
    assert ok["claims"]["layers"] == [30, 31, 32] and ok["claims"]["ranks"] == [1]
    bad = N.consistency(GOOD, ["acts"], ["new_lora"], {"layers": [5], "leaves": ["o_proj"], "ranks": [8]})
    assert not bad["consistent"] and bad["flag"] == "说明与实际不符"
    txt = " ".join(bad["mismatches"])
    assert "screen_results" in txt and "layer(s) [30, 31, 32]" in txt and "down_proj" in txt and "rank(s) [1]" in txt
    plain = dict(GOOD, 诊断="I looked at the diagnostics table and the scale of modules.", 构造="a small change", 自检="none run")
    assert N.consistency(plain, [], [], edit)["flag"] == "无可核对内容"
    pf = N.process_features(session)
    assert pf["diag_first"] and pf["self_check"] and pf["diag_calls"] == 4      # inspect counts as a diagnostic call too
    assert not N.process_features(["new_lora", "acts"])["diag_first"]


# ---------------------------------------------------------------- generation: exactly 2 samples
def test_two_sample_generation_and_parent_eight(tmp_path):
    from fw01 import gen as G
    ids = ["dapo/a", "dapo/b", "dapo/c"]
    base = {"dataset": "simple_math_pool", "ids": ids, "cap": 65536, "orig_caps": [16384, 65536], "bf": [65536],
            "block_n": 2, "seed": 42}
    jobs = G.build_jobs([dict(base, model="cand", out=str(tmp_path / "cand"), blocks=[0]),
                         dict(base, model="m0", out=str(tmp_path / "parent"), blocks=[0, 1, 2, 3])], mock=True)
    assert [j.block_n for j in jobs] == [2, 2]
    assert len(jobs[0].todo()) == 3 and len(jobs[1].todo()) == 12
    G.run_jobs.__wrapped__ if hasattr(G.run_jobs, "__wrapped__") else None
    import asyncio
    asyncio.run(G.run_jobs(jobs, [], 10, mock=True))
    c = R.load_records(tmp_path / "cand")
    p = R.load_records(tmp_path / "parent")
    assert all(sorted(s["j"] for s in v) == [0, 1] for v in c.values())
    assert all(sorted(s["j"] for s in v) == list(range(8)) for v in p.values())
    assert jobs[0].todo() == [] and jobs[1].todo() == []
    # seeds: block 0 of the parent = the candidate's; blocks never share a seed
    assert [G.sample_seed(42, j, 2) for j in range(4)] == [42, 43, 1042, 1043]
    assert G.sample_seed(42, 5) == 1043                        # FW-01's n = 4 default unchanged
    with pytest.raises(SystemExit):
        G.job_block_n({"block_n": 0})


def test_gen_block_requests_exactly_n(tmp_path, monkeypatch):
    from fw01 import gen as G
    seen = {}

    async def fake_post(client, url, body, timeout, retries=6):
        seen["n"] = body["n"]
        return {"prompt_token_ids": [1, 2], "choices": [
            {"index": k, "finish_reason": "stop", "token_ids": [5, 9, 7], "message": {"content": "\\boxed{3}",
                                                                                   "reasoning_content": "x"}}
            for k in range(body["n"])]}

    class Tok:
        async def close(self, *a):
            return [9]

        @staticmethod
        async def text(*a):
            return ""
    monkeypatch.setattr(G, "post", fake_post)
    monkeypatch.setattr(G, "grade", lambda text, ref: 1)
    monkeypatch.setattr(G, "grade_legacy", lambda text, ref: 1)
    job = G.Job({"model": "c", "ids": ["x"], "out": str(tmp_path / "j"), "cap": 65536, "block_n": 2, "mock": True,
                 "orig_caps": [16384, 65536], "keep_tokens": False}, {"x": {"messages": [], "reference": "3"}})
    import asyncio
    asyncio.run(G.gen_block(None, G.Endpoint("http://x/v1", 1), job, Tok(), "x", 0, 10))
    assert seen["n"] == 2 and sorted(s["j"] for s in job.recs["x"]["samples"]) == [0, 1]


# ---------------------------------------------------------------- readouts
def _s(j, n_tok, finish, correct, te=None):
    return {"j": j, "n_tok": n_tok, "finish": finish, "think_end": te if te is not None else int(n_tok * 0.8),
            "correct": correct, "orig": {}, "bf": {}}


def test_prefix_readouts_from_one_trajectory():
    recs = {"a": [_s(0, 20000, "stop", 1), _s(1, 8000, "stop", 1)],
            "b": [_s(0, 65536, "length", None, te=None), _s(1, 3000, "stop", 0)]}
    recs["b"][0]["think_end"] = None
    assert list(R.item_acc(recs, ["a", "b"], 16384)) == [0.5, 0.0]
    assert list(R.item_acc(recs, ["a", "b"], 65536)) == [1.0, 0.0]
    assert list(R.item_trunc(recs, ["a", "b"], 16384)) == [0.5, 0.5]
    assert list(R.item_trunc(recs, ["a", "b"], 65536)) == [0.0, 0.5]


def test_conservative_s_and_vs_random_formulas():
    d64 = np.array([0.5, 0.0, 0.0, 0.5])          # Δacc = 0.25
    d16 = np.array([0.5, 0.5, 0.0, 0.5])          # Δ16 = 0.375
    tc, tz = np.array([0.0, 0.5, 0, 0]), np.array([0.5, 0.5, 0.5, 0])   # T_c = 0.125, T_z = 0.375
    assert R.conservative(d64, tc, tz) == pytest.approx(100 * (0.25 - 0.375))
    assert R.cap_sensitivity(d16, d64) == pytest.approx(100 * (0.375 - 0.25))
    assert R.vs_random(d64, np.array([0.0, 0.0, 0.5, 0.0])) == pytest.approx(100 * (0.25 - 0.125))
    idx = R.item_index(4, 50)
    b = R.boot(lambda d: 100 * d.mean(), [d64], idx)
    assert b["mean"] == pytest.approx(25.0) and b["lo"] <= 25.0 <= b["hi"]
    assert R.boot(lambda d: 100 * d.mean(), [np.array([0.1, -0.1, 0.0, 0.05])], idx)["tag"] == C.INSUFFICIENT
    # candidate (acc, trunc) vs one reference replica (acc, trunc): symmetric 2-vs-2 sample comparison
    fb = R.fixed_broken(np.array([1.0, 0.0, 0.5]), np.array([0.0, 1.0, 0.5]),
                        [(np.array([0.0, 1.0, 0.0]), np.array([0.5, 0, 0]))], ["x", "y", "z"],
                        {"x": "algebra", "y": "geometry"})
    assert fb["fixed"] == {"algebra": 1} and fb["broken"] == {"geometry": 1}
    assert fb["did_not_finish"] == {"fixed_ref_unfinished": 1, "broken_cand_unfinished": 1}


def test_paired_bootstrap_shares_items_and_pairs_random_with_source():
    rng = np.random.default_rng(0)
    attr = rng.normal(0.02, 0.2, size=(12, 300))
    random_attr = attr - 0.01                      # every pair differs by exactly 1 point
    raw = attr.copy()                              # identical to attr
    out = paired_bootstrap({"raw-native": raw, "attr": attr, "random-attr": random_attr}, {"random-attr": "attr"},
                           n_boot=200)
    assert out["D1"]["mean"] == pytest.approx(1.0) and out["D1"]["lo"] == pytest.approx(1.0) \
        and out["D1"]["hi"] == pytest.approx(1.0)
    # raw-native draws its own candidates (independent within arm) but shares the item ids: D2 is not degenerate
    assert out["D2"]["mean"] == pytest.approx(0.0) and out["D2"]["lo"] < 0 < out["D2"]["hi"]
    # unpaired resampling would blur D1
    out2 = paired_bootstrap({"attr": attr, "random-attr": random_attr}, {}, n_boot=200)
    assert out2["D1"]["hi"] - out2["D1"]["lo"] > 0.5


def test_decision_rules_four_branches():
    def c(m, lo, hi):
        return {"mean": m, "lo": lo, "hi": hi}
    assert decide(c(0.5, -1, 2), c(0.2, -2, 3)) == 0
    assert decide(c(-0.2, -1.5, 0.9), c(3, 1, 5)) == 1
    assert decide(c(0.3, -1, 1.5), c(-0.1, -1.0, 0.8)) == 2
    assert decide(c(-0.2, -2, 1.5), c(1, 0, 2)) == 3
    assert decide(c(0.3, -1, 1.5), c(-0.1, -2, 1.2)) == 3
    assert decide(c(0.0, -1, 0.5), c(0.0, -1, 0.5)) == 1          # D1 <= 0 has priority
    assert RULES[0][1] == "方向成立" and RULES[3][1] == "未分辨"


# ---------------------------------------------------------------- experience-note validator
CARDS = "## 卡 H_t00\n- 总增益 Δacc@64k: +1.25 [-0.50, +3.00] 证据不足\n- 编辑: 层 30-32; n=8\n"
LEDGER = "| construct | late | mlp:down_proj | 3 | +2.10 [+0.40, +3.80] | H_t00 |"


def test_notes_validator_leak_numbers_insufficient_length():
    allowed = NO.allowed_numbers(CARDS, LEDGER)
    leak = NO.LeakIndex({"dapo/1111": {"prompt": "Find the number of ordered pairs of positive integers whose sum is "
                                                 "twenty and whose product is a perfect square", "reference": "\\frac{3}{7}x"}})
    # iter-1 rules (plan §3.3): support n=k on every entry, the actual layer set, at least half "可以尝试"
    good = ("- [编辑类] 第 30-32 层 down_proj → 有效 → +2.10 [+0.40, +3.80]（n=3） → 方向: 尝试，中置信度\n"
            "- [流程类] 先诊断 → 可能有效 → +1.25 [-0.50, +3.00] 证据不足（n=8） → 方向: 避免，低置信度，跳过诊断")
    v = NO.validate(good, allowed, leak)
    assert v["ok"], v
    v = NO.validate(good.replace("+2.10", "+2.70"), allowed, leak)
    assert v["numbers"] and not v["ok"]
    v = NO.validate(good.replace(" 证据不足", ""), allowed, leak)
    assert v["insufficient"]
    v = NO.validate(good + "\n- [编辑类] ordered pairs of positive integers whose sum is twenty and whose → x → +1.25 → y",
                    allowed, leak)
    assert any("8-gram" in x for x in v["leak"])
    assert NO.validate(good + " \\frac{3}{7}x", allowed, leak)["leak"]
    assert NO.validate(good + " see 1111", allowed, NO.LeakIndex({"dapo/1111": {"prompt": "", "reference": ""}}))["leak"]
    assert NO.validate(good + " 词" * 1600, allowed, leak)["length"]
    v = NO.validate("- [编辑类] a → b → +1.25 n=3 → 方向: 尝试\n- [编辑类] a → b → +1.25 n=3 → 方向: 尝试\n"
                    "- [编辑类] a → b → +1.25 n=3 → 方向: 尝试", allowed, leak)
    assert any("[流程类]" in x for x in v["format"])


def test_write_notes_retries_then_fails(tmp_path, monkeypatch):
    (tmp_path / "cards.md").write_text(CARDS)
    (tmp_path / "ledger.md").write_text(LEDGER)
    (tmp_path / "ledger.json").write_text(json.dumps({"by_edit": [], "by_process": []}))
    (tmp_path / "cards.json").write_text(json.dumps([{"card": "H_t00", "kind": "editor", "edit": {"layers": [30, 31, 32]},
                                                      "numbers": {"d64": {"mean": 1.25, "lo": -0.5, "hi": 3.0}}},
                                                     {"card": "R_t00", "kind": "random"}]))
    (tmp_path / "ledger.json").write_text(json.dumps({"by_edit": [{"id": "E1", "cards": ["H_t00"], "lo": 0.4, "hi": 3.8,
                                                                   "mean": 2.1, "n": 1}], "by_process": []}))
    monkeypatch.setattr(NO, "problem_items", lambda mock, roles=None: {})
    good = ("- [编辑类] 第 30-32 层 → ok → +2.10 [+0.40, +3.80] 证据不足 n=1 → 方向: 尝试 依据 E1\n"
            "- [流程类] diag → maybe → +1.25 [-0.50, +3.00] 证据不足 n=1 → 方向: 避免 依据 H_t00")
    calls = []

    def writer(msgs):
        calls.append(msgs)
        return good.replace("+2.10", "+9.99") if len(calls) == 1 else good
    meta = NO.write_notes(tmp_path, writer, mock=True)
    assert meta["attempts"] == 2 and "failed the script check" in calls[1][-1]["content"]
    assert (tmp_path / "notes.md").read_text().strip() == good
    with pytest.raises(SystemExit, match="after 4 attempts"):
        NO.write_notes(tmp_path, lambda msgs: "nothing useful 123", mock=True)


# ---------------------------------------------------------------- layouts
def test_arm_assignment_balanced_and_replicas_paired():
    from rse import hooks as H
    from rse.score import assign_replicas
    cfg = {"rse": {"stage": "main", "arms": ["raw-native", "attr"]}}
    a = H.assign_arms(cfg, 24, 6)
    assert sum(v == "attr" for v in a.values()) == 12
    for r in range(6):
        labs = [a[t] for t in range(24) if t % 6 == r]
        assert labs.count("attr") == 2
    a7 = H.assign_arms(cfg, 24, 7)
    assert sum(v == "attr" for v in a7.values()) == 12
    assert H.assign_arms(cfg, 24, 6) == a                       # seeded
    rows = []
    for k in range(12):
        rows.append({"name": f"RN_t{k:02d}", "arm": "raw-native", "kind": "editor", "status": "ok"})
        rows.append({"name": f"AT_t{k:02d}", "arm": "attr", "kind": "editor", "status": "ok" if k else "failed"})
        rows.append({"name": f"RA_t{k:02d}", "arm": "random-attr", "kind": "random", "paired_with": f"AT_t{k:02d}",
                     "status": "ok" if k else "source_failed"})
    order = [3, 0, 6, 1, 5, 2, 4]                                # a pre-registered (frozen) replica order
    for o in (None, order):
        rep = assign_replicas(rows, 7, o)
        for k in range(12):
            assert rep[f"RA_t{k:02d}"] == rep[f"AT_t{k:02d}"]   # random-attr stays with its attr source
        # decision 3: every ALLOCATED row gets a replica (outcome-independent), failures included
        assert "AT_t00" in rep and "RA_t00" in rep and len(rep) == len(rows)
        per = {arm: [sum(1 for r in rows if r["arm"] == arm and rep[r["name"]] == k) for k in range(7)]
               for arm in ("raw-native", "attr", "random-attr")}
        # audit round 2 B8: both editor arms get the SAME quota on every replica (remainder on the same replicas)
        assert per["raw-native"] == per["attr"] == per["random-attr"], per
        assert max(per["attr"]) - min(per["attr"]) <= 1
        first = (o or list(range(7)))[: 12 % 7]
        assert all(per["attr"][k] == 2 for k in first) and sum(per["attr"]) == 12
    with pytest.raises(SystemExit, match="permutation"):
        assign_replicas(rows, 7, [0, 0, 1, 2, 3, 4, 5])


def test_rewrite_system_and_profile():
    from fw01 import profile as P
    assert P.MODELS["qwen3.5-9b"]["caps"]["wide"] == 65536 and P.QWEN35_9B_MAX_MODEL_LEN >= 65536 + 2048
    assert P.MODELS["qwen3.8-27b"]["caps"] == {"tight": 16384, "mid": 32768, "wide": 65536, "verify": 122880}


# ---------------------------------------------------------------- editor submission check (rsicore Editor)
class _NoTools:
    def names(self):
        return ["run_python"]

    def schemas(self):
        return []

    def call(self, *a, **k):
        return {"content": "{}", "ok": True, "seconds": 0.0, "args": {}}


def test_editor_rejects_submission_without_note_then_accepts_repair(tmp_path):
    from rsicore.editor import Editor
    replies = []

    def policy(messages):
        last = str(messages[-1].get("content") or "")
        replies.append(last)
        body = "def main(api):\n    return {'lora': api.new_lora()['lora']}\n"
        return body if "not accepted" not in last else _prog(GOOD)
    ed = Editor("http://x/v1", "m", system_prompt="s", seed=1, transcript=tmp_path / "t.jsonl", mock_policy=policy,
                tools=_NoTools(), tool_rounds=3, submission_validator=lambda code, ctx: N.check_program(code))
    code = ed.propose("write a program", {"cid": "g00_t0_s00"})
    assert "CONSTRUCTION_NOTE" in code and N.check_program(code) is None
    assert ed.last_stats["submission_repairs"] == 1 and "not accepted" in replies[-1]


@pytest.mark.skipif(not (REPO / "eval" / ".venv" / "bin" / "python").exists(), reason="needs eval/.venv (mock python)")
def test_mock_end_to_end(tmp_path):
    """Every stage of scripts/rse in mock mode, ending in the decision report."""
    import subprocess
    env = dict(os.environ, RSE_OUT_BASE=str(tmp_path), RSE_N_BOOT="100")     # iter-1: one dir per scenario
    env.pop("FW01_MODEL", None)
    env.pop("RSE_OUT", None)
    r = subprocess.run(["bash", str(REPO / "scripts" / "rse" / "mock_e2e.sh"), "healthy"], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = tmp_path / "healthy" / "rse_mock"
    rep = (out / "analysis" / "report.md").read_text()
    assert "触发的分支" in rep and "MOCK RUN" in rep
    sm = json.loads((out / "smoke" / "report" / "smoke_report.json").read_text())
    assert sm["pass"]
    an = json.loads((out / "analysis" / "analysis.json").read_text())
    assert an["arms"]["attr"]["k"] == 12 and an["arms"]["raw-native"]["k"] == 12 and an["arms"]["random-attr"]["k"] == 12
