"""LiveCodeBench stage (rse/lcb/stage.py, build.py, report.py): token-id encoding of a code answer and its answer
region (stub tokenizer), construction-material rules and leak guards (L_E / L_T ids or outcomes never reach
construction), the evaluation seed layout, G1 at one-sided 97.5% on synthetic records with a known answer (Bonferroni
applied), the run verdict, hard-freeze ordering, C1 / T1 real code paths on a tiny torch model, and the mock pipeline
(scripts/rse/lcb_mock_e2e.sh pass). The data / scoring contract is replaced by small injected fakes."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.i2 import outcomes as O  # noqa: E402
from rse.lcb import build as LB  # noqa: E402
from rse.lcb import stage as LS  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch missing")
CFG = dict(LS.FALLBACK_CONFIG)


# ---------------------------------------------------------------- stubs
class StubTok:
    """Char-level tokenizer; '</think>', '<think>', '<|im_end|>' single tokens; eos = 1 = <|im_end|>."""
    eos_token_id = 1
    unk_token_id = 0
    SPECIAL = {"</think>": 2, "<think>": 3, "<|im_end|>": 1}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        return "<u>" + "".join(m["content"] for m in messages) + "<a><think>\n"

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL.get(t, 0)

    def __call__(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            for s, v in self.SPECIAL.items():
                if text.startswith(s, i):
                    out.append(v)
                    i += len(s)
                    break
            else:
                out.append(10 + ord(text[i]) % 40)
                i += 1
        return {"input_ids": out}


CODE = "Use a prefix sum.\n```python\nn=int(input())\nprint(n*(n+1)//2)\n```"


def _completion(tok, reasoning, answer, stop=True):
    ids = tok(reasoning)["input_ids"] + [2] + tok(answer)["input_ids"]
    te = len(tok(reasoning)["input_ids"]) + 1
    return ids + ([1] if stop else []), te


def _rec(stage, model, outcomes_by_item, j0=0, seed=42, n_tok=100, te=50):
    """Records from {item: 'CWT..'}; sample j = j0 + k."""
    r = O.Records(stage, model, seed=seed, block_n=2)
    for i, oc in outcomes_by_item.items():
        ss = []
        for k, o in enumerate(oc):
            ss.append({"j": j0 + k, "finish": "length" if o == "T" else "stop", "n_tok": 90000 if o == "T" else n_tok,
                       "correct": None if o == "T" else int(o == "C"), "think_end": None if o == "T" else te})
        r.add(i, ss, model)
    return r


# ---------------------------------------------------------------- encoding of a code answer
def test_encode_code_answer_from_token_ids():
    tok = StubTok()
    prompt = tok(tok.apply_chat_template([{"role": "user", "content": "sum 1..n"}]))["input_ids"]
    comp, te = _completion(tok, "think about </think-ish> sums", CODE)
    e = LB.encode_ids(prompt, comp, te, LB.default_stop_ids(tok), tok.eos_token_id, close_ids=[2])
    ans = tok(CODE)["input_ids"]
    assert e["ids"] == prompt + comp                                       # no eos appended: it ends with a stop
    assert e["ids"][e["answer_start"]:e["answer_end"]] == ans               # the code answer, stop token excluded
    assert e["ids"][e["answer_start"] - 1] == 2 and e["n_answer"] == len(ans) and e["ends_stop"]
    assert e["labels"][:len(prompt)] == [-100] * len(prompt) and e["labels"][-1] == 1   # reasoning + code + stop
    assert e["labels"][len(prompt):] == comp
    # a completion that does not end with a stop token gets the eos appended (trained on), not in the region
    comp2, te2 = _completion(tok, "r", CODE, stop=False)
    e2 = LB.encode_ids(prompt, comp2, te2, {1}, 1, [2])
    assert e2["ids"][-1] == 1 and e2["answer_end"] == len(prompt) + len(comp2) and not e2["ends_stop"]


def test_answer_region_refusals():
    from rse.i2 import train as TR
    tok = StubTok()
    comp, te = _completion(tok, "abc", CODE)
    with pytest.raises(TR.BuildInfraError, match="not just past"):
        LB.encode_ids([5, 6], comp, te - 1, {1}, 1, [2])                    # think_end off by one
    with pytest.raises(TR.BuildInfraError, match="outside"):
        LB.encode_ids([5, 6], comp, None, {1}, 1, [2])
    empty, te3 = _completion(tok, "abc", "")                                # '</think>' then stop: empty region
    with pytest.raises(TR.BuildInfraError, match="empty answer region"):
        LB.encode_ids([5, 6], empty, te3, {1}, 1, [2])


def test_encoder_prompt_sources_and_leak_guard():
    tok = StubTok()
    items = {"s1": {"messages": [{"role": "user", "content": "p1"}]}, "s2": {"messages": [{"role": "user", "content": "p2"}]}}
    c1, te1 = _completion(tok, "r1", CODE)
    tmpl = tok(tok.apply_chat_template(items["s1"]["messages"]))["input_ids"]
    toks = {"health": {("s1", 0): c1, ("s1", "prompt"): tmpl, ("s2", 1): c1}}
    enc = LB.Encoder(tok, items, toks, ["s1", "s2"])
    e = enc.encode("s1", "health", 0, te1)
    assert e["n_prompt"] == len(tmpl)
    enc.encode("s2", "health", 1, te1)
    assert enc.prompt_source == {"server": 1, "template": 1, "template_differs_from_server": 0}
    from rse.i2 import train as TR
    with pytest.raises(TR.BuildInfraError, match="no generated token ids"):
        enc.encode("s2", "health", 3, te1)
    with pytest.raises(LB.LeakRefused):
        LB.Encoder(tok, dict(items, e1={"messages": []}), toks, ["s1", "s2"])
    with pytest.raises(LB.LeakRefused):
        LB.Encoder(tok, items, {"health": {("e9", 0): c1}}, ["s1", "s2"])


# ---------------------------------------------------------------- material rules and leak guards
def _mat():
    rec = _rec("health:x", "z0", {"s1": "CWCW", "s2": "CCCC", "s3": "WWTW", "s4": "CTTC"})
    rec.samples["s4"][0][1]["think_end"] = None                       # a C without '</think>' -> no answer region
    return LB.material([("health", rec)], ["s1", "s2", "s3", "s4"])


def test_material_rules():
    mat = _mat()
    assert [p["id"] for p in LB.c1_pairs(mat)] == ["s1"]
    t1 = LB.t1_training_set(mat)
    assert [x["id"] for x in t1] == ["s1", "s2", "s4"] and t1 == LB.t1_training_set(mat)   # seeded
    assert all(_o(mat, x) == "C" for x in t1)
    assert next(x for x in t1 if x["id"] == "s4")["j"] == 3     # never the C sample without an answer region (j 0)
    chk = LB.c1_check_items(mat, {"s1"}, 5, "seed")
    assert {x["id"] for x in chk} <= {"s2", "s4"} and all(_o(mat, x) == "C" for x in chk)
    s = LB.material_summary(mat)
    assert s["mixed_items"] == 1 and s["outcomes"] == {"C": 8, "W": 5, "T": 3}
    assert s["finished_without_answer_region"] == {"C": 1, "W": 0}


def _o(mat, x):
    return next(s["o"] for s in mat[x["id"]] if s["j"] == x["j"] and s["src"] == x["src"])


def test_material_refuses_ids_outside_L_S():
    rec = _rec("health:x", "z0", {"s1": "CWCW", "e1": "CWCW"})
    with pytest.raises(LB.LeakRefused, match="outside the construction role"):
        LB.material([("health", rec)], ["s1", "s2"])
    with pytest.raises(LB.LeakRefused):
        LB.build_all(Path("/nonexistent"), True, {"s1": [], "e1": []}, ["s1"], have_extra=False, info={})


class FakeDeps(LS.Deps):
    def __init__(self, recs: dict, s_ids, e_ids):
        self.recs = recs
        sets = {"L_S": {"ids": list(s_ids), "sha256": "s"}, "L_E": {"ids": list(e_ids), "sha256": "e"}}

        def sets_load(role):
            if role not in sets:
                raise SystemExit(f"sealed {role}")
            return sets[role]
        super().__init__(CFG, sets_load, lambda role, items_dir=None: {}, None,
                         lambda d, a: self.recs[(Path(d).name, a)], lambda run_dir, mock: {"core": {}}, "fake")


def _fake_health_run(tmp_path, e_outcome="WWWW"):
    """A run dir with a fake complete health stage (stage.json + completion file) over 25 L_S + 3 L_E items."""
    from rse import runlock as RL
    s_ids = [f"s{k:02d}" for k in range(25)]
    e_ids = ["e1", "e2", "e3"]
    hd = tmp_path / "health"
    hd.mkdir(parents=True)
    (hd / "stage.json").write_text(json.dumps({"spec": {"cap": 81920, "seed": 42, "block_n": 2, "adapters": [
        {"name": "z0", "kind": "zero", "samples": 4, "blocks": [0, 1]}]}}))
    (hd / "score_complete.json").write_text("{}")
    oc = {i: "CWCW" for i in s_ids} | {i: e_outcome for i in e_ids}
    deps = FakeDeps({("health", "z0"): _rec("health:x", "z0", oc)}, s_ids, e_ids)
    RL.create(tmp_path, {"mock": True})
    return deps, s_ids, e_ids


def test_build_never_sees_L_E_outcomes(tmp_path, monkeypatch):
    """The material of a mock build is identical whatever the L_E outcomes are, and an L_E id in --ids-file is
    refused (L_T is not even loadable)."""
    seen = []
    monkeypatch.setattr(LB, "build_all", lambda out, mock, mat, s_ids, **kw: seen.append((mat, list(s_ids))) or
                        {"rows": []})
    for k, eo in enumerate(("WWWW", "CCCC")):
        d = tmp_path / str(k)
        deps, s_ids, e_ids = _fake_health_run(d, eo)
        LS.hard_check(d, True, deps, accept_short=True)
        LS.build(d, True, deps)
    assert seen[0] == seen[1] and not ({i for i in seen[0][0]} & {"e1", "e2", "e3"})
    f = tmp_path / "ids.json"
    f.write_text(json.dumps(["s00", "e1"]))
    with pytest.raises(LB.LeakRefused, match="outside the construction role"):
        LS.build(tmp_path / "0", True, deps, ids_file=f)
    with pytest.raises(SystemExit, match="sealed"):
        deps.sets_load("L_T")


def test_too_few_mixed_stops_before_any_build(tmp_path):
    rec = _rec("health:x", "z0", {f"s{k}": "CWCW" for k in range(5)} | {"s9": "CCCC"})
    mat = LB.material([("health", rec)], list(rec.samples))
    with pytest.raises(LB.TooFewMixed, match="s-extra"):
        LB.build_all(tmp_path / "b", True, mat, list(rec.samples), have_extra=False, info={})
    assert not (tmp_path / "b" / "candidates.json").exists()
    cj = LB.build_all(tmp_path / "b", True, mat, list(rec.samples), have_extra=True, info={})   # after s-extra
    st = {r["name"]: r["status"] for r in cj["rows"]}
    assert st["C1"] == "failed" and st["T1"] == "ok" and st["R-C1"] == "source_failed"


# ---------------------------------------------------------------- hard set, freeze order
def test_hard_freeze_rule_and_order(tmp_path):
    deps, s_ids, e_ids = _fake_health_run(tmp_path)
    deps.recs[("health", "z0")] = _rec("health:x", "z0", {i: "CWCW" for i in s_ids} |
                                       {"e1": "CCCC", "e2": "CCTW", "e3": "TTTC"})
    with pytest.raises(SystemExit, match="below 80"):
        LS.hard_check(tmp_path, True, deps)
    assert LS.hard_check(tmp_path, True, deps, accept_short=True)["n_hard"] == 1
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "stage.json").write_text("{}")
    with pytest.raises(SystemExit, match="evaluation stage has started"):
        LS.hard_freeze(tmp_path, True, deps)
    (tmp_path / "eval" / "stage.json").unlink()
    fr = LS.hard_freeze(tmp_path, True, deps)
    assert fr["ids"] == ["e2"] and fr["selection"]["blocks"] == [0, 1] and fr["selection"]["sample_seeds"] == [42, 43, 1042, 1043]
    (tmp_path / "health" / "score_complete.json").write_text('{"x": 1}')
    with pytest.raises(SystemExit, match="changed after the hard set was frozen"):
        LS.hard_frozen(tmp_path, deps)


def test_health_must_be_the_selection_stage(tmp_path):
    deps, _, _ = _fake_health_run(tmp_path)
    sp = tmp_path / "health" / "stage.json"
    d = json.loads(sp.read_text())
    d["spec"]["adapters"][0]["blocks"] = [2, 3]
    sp.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="selection blocks"):
        LS.Health(tmp_path / "health", deps)


def test_eval_refused_before_hard_freeze(tmp_path):
    from rse import runlock as RL
    deps, _, _ = _fake_health_run(tmp_path)
    RL.add(tmp_path, "lcb_build", LS.build_lock_value())
    with pytest.raises(SystemExit, match="no frozen hard set"):
        LS.evaluate(tmp_path, [0], True, deps)


# ---------------------------------------------------------------- seed layout
def test_eval_layout_default_and_custom():
    cnt = LS.counts({})
    lay = LS.check_layout(LS.eval_layout(cnt, 2, 2, f1=True), {"seed": 42, "blocks": [0, 1], "block_n": 2}, 42, 2)
    assert lay["zT"] == [2, 3, 4, 5] and lay["zC"] == [6, 7, 8, 9]
    assert lay["T1"] == lay["R-T1"] == lay["F1"] == lay["zT"] and lay["C1"] == lay["R-C1"] == lay["zC"]
    c2 = LS.counts({LS.COUNTS_ENV: json.dumps({"cand_samples": 8, "random_samples": 8, "ref_samples": 24})})
    lay2 = LS.check_layout(LS.eval_layout(c2, 2), {"seed": 42, "blocks": [0, 1], "block_n": 2}, 42, 2)
    assert lay2["zT"] == [2, 3, 4, 5, 6, 7] and lay2["T1"] == [2, 3, 4, 5] and lay2["C1"] == [8, 9, 10, 11]
    assert min(min(b) for b in lay2.values()) >= 2


def test_seed_plan_refusals():
    sel = {"seed": 42, "blocks": [0, 1], "block_n": 2}
    with pytest.raises(SystemExit, match="selection block"):
        LS.check_layout(LS.eval_layout(LS.counts({}), 1), sel, 42, 2)
    lay = LS.eval_layout(LS.counts({}), 2)
    with pytest.raises(SystemExit, match="share block"):
        LS.check_layout(dict(lay, zC=[5, 6, 7, 8]), sel, 42, 2)
    with pytest.raises(SystemExit, match="must be equal"):
        LS.check_layout(dict(lay, **{"R-T1": [6, 7, 8, 9]}), sel, 42, 2)
    with pytest.raises(SystemExit, match="not blocks of its zero adapter"):
        LS.check_layout(dict(lay, T1=[6, 7, 8, 9], **{"R-T1": [6, 7, 8, 9]}), sel, 42, 2)
    for bad in ({"random_samples": 4}, {"ref_samples": 18}, {"cand_samples": 10, "random_samples": 10}, {"cand_samples": 3}):
        with pytest.raises(SystemExit):
            LS.counts({LS.COUNTS_ENV: json.dumps(bad)})


def test_max_loras_fits():
    assert 5 + 1 + 1 <= LS.MAX_LORAS == 9


# ---------------------------------------------------------------- gate at 97.5% (synthetic records, known answer)
def _arms(n_items, extra_c, seed=0):
    """ref: 16 samples per item, 8 C 8 W; random: 8 per item, 4 C 4 W; candidate: 8 per item with
    4 + extra_c[i] C. Known dC point = mean(extra_c) / 8 * 100."""
    ids = [f"e{k:03d}" for k in range(n_items)]
    ref = _rec("eval:x", "ref", {i: "CW" * 8 for i in ids}, j0=4)
    rnd = _rec("eval:x", "R", {i: "CW" * 4 for i in ids}, j0=4)
    cand = _rec("eval:x", "T1", {i: "C" * (4 + extra_c[n]) + "W" * (4 - extra_c[n]) for n, i in enumerate(ids)}, j0=4)
    sel = _rec("health:y", "z0", {i: "CWCW" for i in ids}, j0=0)
    return ids, ref, rnd, cand, sel


def test_gate_known_answer_at_975():
    import numpy as np
    from rse.i2 import stage1 as ST
    n = 60
    extra = [int(x) for x in np.random.default_rng(1).integers(0, 3, size=n)]
    ids, ref, rnd, cand, sel = _arms(n, extra)
    idx = O.item_index(n, 1000, seed=5)
    rd = LS.readouts(cand, rnd, ref, ids, 81920, sel=sel, idx=idx, margin=3.0)
    assert rd["level"] == "one-sided 97.5%"
    assert abs(rd["dC"]["point"] - 100 * sum(extra) / n / 8) < 1e-3
    assert rd["T_ref"]["point"] == 0 and rd["L"]["point"] == rd["dC"]["point"]
    assert ST.g1(rd, 3.0)["verdict"] == "pass"
    # the zero edit (unusable candidate) never passes; with dC = 0 exactly it is a reject
    z = LS.readouts(None, rnd, ref, ids, 81920, sel=sel, idx=idx, margin=3.0)
    assert ST.g1(z, 3.0)["verdict"] == "reject"


def test_bonferroni_is_applied():
    """Find a synthetic candidate whose L lower bound is > 0 at 95% but <= 0 at 97.5%: it passes a single-candidate
    95% gate and does NOT pass the stage's gate."""
    import numpy as np
    from rse.i2 import stage1 as ST
    n = 80
    rng = np.random.default_rng(3)
    found = False
    for k in range(1, 40):
        extra = [int(x) for x in rng.choice([-1, 0, 1, 2], size=n, p=[0.3, 0.3 - k / 200, 0.2 + k / 200, 0.2])]
        extra = [max(-4, min(4, x)) for x in extra]
        ids, ref, rnd, cand, sel = _arms(n, extra)
        idx = O.item_index(n, 2000, seed=7)
        r95 = LS.readouts(cand, ref, ref, ids, 81920, sel=sel, idx=idx, margin=3.0, level=0.95)
        r975 = LS.readouts(cand, ref, ref, ids, 81920, sel=sel, idx=idx, margin=3.0)
        assert r975["L"]["lo"] <= r95["L"]["lo"] and r975["dC"]["hi"] >= r95["dC"]["hi"]
        if ST.g1(r95, 3.0)["verdict"] == "pass" and ST.g1(r975, 3.0)["verdict"] != "pass":
            found = True
            break
    assert found
    assert LS.LEVEL == 0.975 and LS.FAMILY == 2


def test_gate_refuses_selection_seed_overlap():
    ids, ref, rnd, cand, _ = _arms(10, [1] * 10)
    sel = _rec("health:y", "z0", {i: "CWCW" for i in ids}, j0=4)     # same seeds as the comparison samples
    with pytest.raises(O.SampleOverlap):
        LS.readouts(cand, rnd, ref, ids, 81920, sel=sel, idx=O.item_index(10, 50), margin=3.0)


def test_run_verdict():
    P, R, U = ({"verdict": v} for v in ("pass", "reject", "unresolved"))
    F, N = {"verdict": "construction_failed"}, {"verdict": "not_built"}
    assert LS.run_verdict({"T1": P, "C1": R}) == {"verdict": "pass", "passed": ["T1"], "evaluated": ["T1", "C1"],
                                                  "not_evaluated": []}
    assert LS.run_verdict({"T1": P, "C1": P})["passed"] == ["T1", "C1"]
    assert LS.run_verdict({"T1": R, "C1": R})["verdict"] == "reject"
    assert LS.run_verdict({"T1": R, "C1": U})["verdict"] == "unresolved"
    # a candidate that was never built is not a zero-edit reject: the run cannot claim both edits showed no gain
    assert LS.run_verdict({"T1": R, "C1": F}) == {"verdict": "reject_partial", "passed": [], "evaluated": ["T1"],
                                                  "not_evaluated": ["C1"]}
    assert LS.run_verdict({"T1": P, "C1": N})["verdict"] == "pass"
    assert LS.run_verdict({"T1": U, "C1": F})["verdict"] == "unresolved"
    assert LS.run_verdict({"T1": F, "C1": N})["verdict"] == "no_usable_candidate"
    assert LS.not_built_verdict({"status": "failed"}) == "construction_failed"
    assert LS.not_built_verdict({"status": "pair_unmatched"}) == "not_built"


def test_i2_compare_default_level_unchanged():
    ids, ref, rnd, cand, sel = _arms(10, [1] * 10)
    rd = O.compare(cand, ref, ids, 81920, random=rnd, idx=O.item_index(10, 50))
    assert rd["level"] == "one-sided 95%"
    with pytest.raises(SystemExit):
        O.compare(cand, ref, ids, 81920, level=1.2)


def test_report_renders_no_candidate_and_limits():
    from rse.lcb import report as RP
    md = RP.gate_md({"verdict": "no_usable_candidate", "mock": True, "level": 0.975, "family": 2, "next": "x",
                     "hard": {"n_pool": 300, "n_hard": 120, "sha256": "a" * 64},
                     "build": {"T1": {"status": "failed", "error": "e"}}, "material": None})
    assert "MOCK" in md and "不能说明" in md and "does not" in md


# ---------------------------------------------------------------- real code paths on a tiny model
def _tiny(seed=0, layers=3, d=8, vocab=50):
    import torch
    from torch import nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.up_proj = nn.Linear(d, 2 * d, bias=False)
            self.down_proj = nn.Linear(2 * d, d, bias=False)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MLP()

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([Block() for _ in range(layers)])
            self.norm = nn.LayerNorm(d)

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, logits_to_keep=None, use_cache=None):
            h = self.model.embed(input_ids)
            for b in self.model.layers:
                h = h + b.mlp.down_proj(torch.tanh(b.mlp.up_proj(h)))
            h = self.model.norm(h)
            return self.lm_head(h[:, -(logits_to_keep or h.shape[1]):])

    torch.manual_seed(seed)
    return TinyLM().eval()


class StubStore:
    prefix = "model."

    def __init__(self, model):
        self.m = model

    def full_name(self, short):
        return "model." + short

    def shape(self, short):
        return tuple(self.m.get_submodule(self.full_name(short)).weight.shape)

    def norm(self, short):
        return float(self.m.get_submodule(self.full_name(short)).weight.norm())


class Wk:
    def __init__(self, model):
        self.model, self.device = model, "cpu"


def _tiny_material():
    tok = StubTok()
    ids = ["s0", "s1", "s2", "s3", "s4"]
    oc = {"s0": "CWCW", "s1": "WCWC", "s2": "CCWT", "s3": "CCCC", "s4": "CTCT"}
    rec = O.Records("health:x", "z0", seed=42, block_n=2)
    toks = {}
    for n, i in enumerate(ids):
        ss = []
        for j, o in enumerate(oc[i]):
            comp, te = _completion(tok, f"reason {n} {j} " * (2 + j), CODE.replace("n*", f"n*{j}*"), stop=o != "T")
            toks[(i, j)] = comp
            ss.append({"j": j, "finish": "length" if o == "T" else "stop", "n_tok": len(comp),
                       "correct": None if o == "T" else int(o == "C"), "think_end": te})
        rec.add(i, ss, "z0")
    items = {i: {"messages": [{"role": "user", "content": f"problem {i}"}]} for i in ids}
    mat = LB.material([("health", rec)], ids)
    return tok, items, toks, mat, ids


@needs_torch
def test_c1_on_token_encoded_code_answers(monkeypatch):
    import copy

    import torch
    monkeypatch.setitem(LB.C1, "amplitude_grid", [0.25, 1.0, 64.0])
    tok, items, toks, mat, ids = _tiny_material()
    pairs = LB.c1_pairs(mat)
    check = LB.c1_check_items(mat, {p["id"] for p in pairs}, 4, "seed")
    assert [p["id"] for p in pairs] == ["s0", "s1", "s2"] and {c["id"] for c in check} == {"s3", "s4"}
    enc = LB.Encoder(tok, items, {"health": toks}, ids)
    texts, where, chk = LB.c1_texts(mat, pairs, check, enc)
    assert all(e["ids"][e["answer_start"] - 1] == 2 for e in texts + chk)
    model = _tiny(seed=2)
    st = StubStore(model)
    mods = ["layers.0.mlp.down_proj", "layers.2.mlp.down_proj"]
    from rse.i2 import build as B
    best1, amp1 = B._c1_compute_encoded([Wk(model)], st, texts, where, chk, mods, cfg=LB.C1)
    best2, amp2 = B._c1_compute_encoded([Wk(model), Wk(copy.deepcopy(model))], st, texts, where, chk, mods, cfg=LB.C1)
    assert amp1["tried"] == amp2["tried"] and amp1["n_texts"] == len(texts) and amp1["truncated_texts"] == 0
    assert amp1["rule"] == LB.C1["amplitude_rule"] and "L_S" in amp1["rule"]
    assert [t["a"] for t in amp1["tried"]] == [0.25, 1.0, 64.0]
    if best1 is not None:
        assert torch.equal(best1[1].delta(mods[0]), best2[1].delta(mods[0]))


@needs_torch
def test_t1_trains_on_token_encoded_examples():
    from rse.i2 import train as TR
    tok, items, toks, mat, ids = _tiny_material()
    data = LB.t1_training_set(mat)
    enc = LB.Encoder(tok, items, {"health": toks}, ids)
    ex = [enc.encode(x["id"], x["src"], x["j"], x["te"]) for x in data]
    model = _tiny(seed=4)
    cfg = dict(LB.T1, batch_seqs=2, warmup_steps=1, loss_chunk_tokens=16)
    lo, info = TR.train_lora(model, StubStore(model), ex, cfg, ["layers.1.mlp.down_proj"])
    assert info["steps"] == 3 and all(x == x for x in info["losses"])
    assert float(lo.fro_norm("layers.1.mlp.down_proj")) > 0


# ---------------------------------------------------------------- the mock pipeline
@pytest.mark.skipif(not (REPO / "eval" / ".venv" / "bin" / "python").exists(), reason="eval venv missing")
def test_mock_e2e_pass(tmp_path):
    env = dict(os.environ, RSE_OUT_BASE=str(tmp_path), RSE_LCB_FAKE_DEPS="1")
    r = subprocess.run(["bash", str(REPO / "scripts" / "rse" / "lcb_mock_e2e.sh"), "pass"], env=env,
                       capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    g = json.loads((tmp_path / "pass" / "analysis" / "gate.json").read_text())
    assert g["verdict"] == "pass" and g["passed"] == ["T1"] and g["candidates"]["C1"]["verdict"] != "pass"
    spec = json.loads((tmp_path / "pass" / "eval" / "stage.json").read_text())["spec"]
    assert min(min(a["blocks"]) for a in spec["adapters"]) >= 2


def test_single_80k_cap_and_descriptive_prefix_flag(tmp_path):
    assert LS.FALLBACK_CONFIG["CAP_80K"] == 81920 and "CAP_120K" not in LS.FALLBACK_CONFIG
    assert LB.CAP_MATERIAL == 81920 and LS.PREFIX_CAPS == (16384, 32768, 65536)
    deps, _, _ = _fake_health_run(tmp_path)
    sp = tmp_path / "health" / "stage.json"
    d = json.loads(sp.read_text())
    d["spec"]["cap"] = 65536
    sp.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="cap 65536"):
        LS.Health(tmp_path / "health", deps)
    b = lambda lo: {"dC": {"lo": lo}}  # noqa: E731
    assert LS.prefix_flag(b(0.5), b(-0.1)) and not LS.prefix_flag(b(0.5), b(0.2)) and not LS.prefix_flag(b(-1), b(-1))
    # a sample finishing between 64k and 80k is T at the 64k prefix and counts at the 80k cap
    r = O.Records("eval:x", "m", seed=42, block_n=2)
    r.add("e1", [{"j": 4, "finish": "stop", "n_tok": 70000, "correct": 1}], "m")
    assert r.counts(["e1"], 65536).tolist() == [[0, 0, 1]] and r.counts(["e1"], 81920).tolist() == [[1, 0, 0]]


def test_health_tokens_read_fw01_token_files(tmp_path):
    """Integration of the two halves: the health stage keeps token ids (rse.lcb.health -> keep_tokens=True -> fw01.gen
    writes <job>/tokens/block<b>.jsonl.gz rows {id, j, prompt (first sample of a block only), completion}); build
    reads them through Health.tokens, restricted to the requested ids."""
    import gzip
    import inspect
    from rse.lcb import health as LH
    assert "keep_tokens=True" in inspect.getsource(LH.health)
    fw_src = Path(__file__).resolve().parents[2].joinpath("fw01", "gen.py").read_text()
    assert '{"id": item_id, "j": s["j"], "prompt": prompt_ids if k == 0 else None, "completion": ids}' in fw_src
    deps = LS.mock_deps()
    st = tmp_path / "health"
    (st / "gen" / "z0__s0" / "tokens").mkdir(parents=True)
    (st / "gen" / "z0__s1" / "tokens").mkdir(parents=True)
    (st / "stage.json").write_text(json.dumps({"spec": {"adapters": [{"name": "z0", "kind": "zero", "blocks": [0, 1]}],
                                                        "cap": 81920, "seed": 42, "block_n": 2}}))
    rows0 = [{"id": "s1", "j": 0, "prompt": [5, 6], "completion": [1, 2]}, {"id": "s1", "j": 1, "prompt": None,
                                                                            "completion": [3]},
             {"id": "e1", "j": 0, "prompt": [9], "completion": [9, 9]}]
    rows1 = [{"id": "s1", "j": 2, "prompt": [5, 6], "completion": [4]}]
    for d, rows in (("z0__s0", rows0), ("z0__s1", rows1)):
        with gzip.open(st / "gen" / d / "tokens" / "block0.jsonl.gz", "wt") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    tk = LS.Health(st, deps).tokens(["s1"])
    assert tk == {("s1", 0): [1, 2], ("s1", 1): [3], ("s1", 2): [4], ("s1", "prompt"): [5, 6]}


# ---------------------------------------------------------------- 2026-12-10 audit fixes
def test_t1_skips_c_samples_without_answer_region():
    """A C sample without an answer region (no '</think>', or nothing after it) is never a T1 pick, whatever the
    seed; the item is skipped when it has no other C sample; the counts are recorded (audit: such a pick made the
    encoding raise BuildInfraError on every rerun)."""
    rec = _rec("health:x", "z0", {"a": "CWWW", "b": "CCWW", "c": "CWTW"})
    rec.samples["a"][0][1]["think_end"] = None                 # the only C of 'a': never closed '</think>'
    rec.samples["b"][0][1]["think_end"] = 99                   # '</think>' as the last token before the stop: empty
    mat = LB.material([("health", rec)], ["a", "b", "c"])
    for seed in range(30):
        t1 = LB.t1_training_set(mat, pick_seed=f"s{seed}")
        assert [x["id"] for x in t1] == ["b", "c"] and next(x for x in t1 if x["id"] == "b")["j"] == 1
    sk = LB.t1_skipped(mat)
    assert sk["C_samples_skipped"] == 2 and sk["items_skipped"] == 1 and sk["items_skipped_ids"] == ["a"]
    # every pick encodes with the real encoder (no BuildInfraError)
    tok = StubTok()
    comp, te = _completion(tok, "reason", CODE)
    toks = {("b", 1): comp, ("c", 0): comp}
    rec2 = _rec("health:x", "z0", {"b": "CCWW", "c": "CWTW"}, n_tok=len(comp), te=te)
    rec2.samples["b"][0][1]["think_end"] = None
    mat2 = LB.material([("health", rec2)], ["b", "c"])
    enc = LB.Encoder(tok, {i: {"messages": [{"role": "user", "content": i}]} for i in "bc"}, {"health": toks},
                     ["b", "c"])
    pre = LB.pre_encode(mat2, enc, ["T1"])
    assert len(pre["T1"]) == 2 and all(e["n_answer"] > 0 for e in pre["T1"])


def test_mock_build_records_t1_skips_and_material_stamp(tmp_path):
    rec = _rec("health:x", "z0", {f"s{k:02d}": "CWCW" for k in range(25)})
    rec.samples["s00"][0][1]["think_end"] = None
    mat = LB.material([("health", rec)], list(rec.samples))
    cj = LB.build_all(tmp_path / "b", True, mat, list(rec.samples), have_extra=False, info={})
    r1 = json.loads((tmp_path / "b" / "T1" / "build_record.json").read_text())
    assert r1["t1_skipped"]["C_samples_skipped"] == 1 and r1["material_sha256"] == LB.material_sha(mat)
    assert cj["material"]["t1_skipped"]["C_samples_skipped"] == 1 and cj["schedule"]["concurrent"] == []
    # a kept T1 from other material (e.g. before s-extra) is refused, never mixed with a C1 of new material
    (tmp_path / "b" / "candidates.json").unlink()
    import shutil
    shutil.rmtree(tmp_path / "b" / "C1")
    mat2 = {i: v for i, v in mat.items() if i != "s24"}
    with pytest.raises(SystemExit, match="another .*material"):
        LB.build_all(tmp_path / "b", True, mat2, list(mat2), have_extra=False, info={})


class ThreadCheckTok(StubTok):
    """A tokenizer that fails like the Rust fast tokenizer when entered from two threads at once, and records the
    threads that called it."""

    def __init__(self):
        import threading
        self.active, self.threads, self.lock = 0, set(), threading.Lock()

    def __call__(self, text, add_special_tokens=False):
        import threading
        import time
        with self.lock:
            self.active += 1
            self.threads.add(threading.current_thread().name)
            busy = self.active > 1
        try:
            if busy:
                raise RuntimeError("Already borrowed")
            time.sleep(0.0005)
            return StubTok.__call__(self, text, add_special_tokens)
        finally:
            with self.lock:
                self.active -= 1


def test_encoder_is_thread_safe():
    import threading
    tok = ThreadCheckTok()
    ids = [f"s{k}" for k in range(12)]
    comp, te = _completion(tok, "r", CODE)
    toks = {"health": {(i, j): comp for i in ids for j in range(4)}}
    enc = LB.Encoder(tok, {i: {"messages": [{"role": "user", "content": i}]} for i in ids}, toks, ids)
    errs = []

    def run(k):
        try:
            for i in ids:
                enc.encode(i, "health", (k + len(i)) % 4, te)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    th = [threading.Thread(target=run, args=(k,)) for k in range(8)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not errs, errs[:1]
    assert enc.prompt_source["template"] == len(ids) and enc.prompt_source["server"] == 0


class _FakeHF:
    """lora_code.primitives.train.HFModel stand-in for the real build path: a tiny torch model per instance; records
    every load and forward; its tokenizer must never be used by a builder."""
    events: list = []
    slow_device = None
    extra_unused = False

    def __init__(self, model_dir, store, device="cuda:0", max_len=4096, **kw):
        self.device, self._m = device, None

    @property
    def tokenizer(self):
        raise AssertionError("a builder thread touched the tokenizer")

    @property
    def model(self):
        import time
        if self._m is None:
            from torch import nn
            if self.device == _FakeHF.slow_device:
                time.sleep(0.3)
            m = _tiny(seed=2)
            if _FakeHF.extra_unused:
                m.model.layers[1].mlp.gate_proj = nn.Linear(8, 16, bias=False)     # never called in forward
            m.register_forward_pre_hook(lambda mod, args, kwargs: _FakeHF.events.append(("fwd", self.device)),
                                        with_kwargs=True)
            _FakeHF.events.append(("load", self.device))
            self._m = m
        return self._m

    def release(self):
        self._m = None


def _real_build_env(monkeypatch, mods=("layers.1.mlp.down_proj",)):
    from lora_code.primitives import train as LT
    from lora_code.primitives import weights as LW
    from rse.i2 import build as B
    ref = _tiny(seed=2)
    if _FakeHF.extra_unused:
        from torch import nn
        ref.model.layers[1].mlp.gate_proj = nn.Linear(8, 16, bias=False)
    store = StubStore(ref)
    monkeypatch.setattr(LT, "HFModel", _FakeHF)
    monkeypatch.setattr(LW, "WeightStore", lambda p: store)
    monkeypatch.setattr(B, "_store", lambda p: store)
    monkeypatch.setattr(B, "_model_path", lambda: "/fake/model")
    monkeypatch.setattr(B, "build_devices", lambda gpus=None: ["cpu:0", "cpu:1"])
    monkeypatch.setattr(B, "allowed_modules", lambda st: list(mods))
    monkeypatch.setitem(LB.T1, "batch_seqs", 2)
    monkeypatch.setitem(LB.T1, "warmup_steps", 1)
    monkeypatch.setitem(LB.T1, "loss_chunk_tokens", 16)
    monkeypatch.setitem(LB.C1, "layers", [0, 2])
    monkeypatch.setitem(LB.C1, "amplitude_grid", [0.25, 1.0])
    monkeypatch.setattr(LB, "MIN_MIXED", 2)


@needs_torch
def test_real_build_concurrent_encodes_in_main_thread_and_loads_before_compute(tmp_path, monkeypatch):
    """The real (non-mock) build_all path with T1 || C1 on two devices: every text is encoded in the main thread
    (the builders never touch a tokenizer), and every model load finishes before any forward pass, even when T1's
    load is slow (audit: T1 used to load after `ready`, racing from_pretrained against C1's forwards). The serial
    switch builds the same candidates without the concurrent schedule."""
    import threading
    _real_build_env(monkeypatch)
    tok0, items, toks, mat, ids = _tiny_material()
    for serial in (False, True):
        _FakeHF.events, _FakeHF.slow_device = [], "cpu:0"
        tok = ThreadCheckTok()
        monkeypatch.setenv(LB.SERIAL_ENV, "1" if serial else "0")
        out = tmp_path / ("serial" if serial else "conc")
        cj = LB.build_all(out, False, mat, ids, have_extra=False, info={},
                          encoder_fn=lambda t: LB.Encoder(t, items, {"health": toks}, ids),
                          tokenizer_fn=lambda mp: tok)
        st = {r["name"]: r["status"] for r in cj["rows"]}
        assert st["T1"] == "ok" and st["C1"] in ("ok", "failed"), st
        assert tok.threads == {threading.main_thread().name}
        assert cj["schedule"]["concurrent"] == ([] if serial else ["T1", "C1"]) and cj["schedule"]["serial_switch"] == serial
        ev = _FakeHF.events
        loads = [k for k, e in enumerate(ev) if e[0] == "load"]
        fwds = [k for k, e in enumerate(ev) if e[0] == "fwd"]
        assert loads and fwds and (serial or max(loads) < min(fwds)), ev[:6]
        r1 = json.loads((out / "T1" / "build_record.json").read_text())
        assert r1["material_sha256"] == LB.material_sha(mat) and "shared encoder" in r1["prompt_source"]
        assert cj["material"]["encoding"]["where"].startswith("main thread")


@needs_torch
def test_real_t1_zero_norm_module_is_an_infra_error(tmp_path, monkeypatch):
    from rse.i2 import train as TR
    monkeypatch.setattr(_FakeHF, "extra_unused", True)
    _real_build_env(monkeypatch, mods=("layers.1.mlp.down_proj", "layers.1.mlp.gate_proj"))
    _FakeHF.events, _FakeHF.slow_device = [], None
    tok, items, toks, mat, ids = _tiny_material()
    enc = LB.Encoder(tok, items, {"health": toks}, ids)
    pre = LB.pre_encode(mat, enc, ["T1"])
    with pytest.raises(TR.BuildInfraError, match=r"\|\|dW\|\| = 0"):
        LB.build_t1(tmp_path, mat, False, None, "/fake/model", device="cpu:0", encoded=pre["T1"])
    assert not (tmp_path / "T1" / "adapter.safetensors").exists()


def test_f1_failure_is_a_descriptive_row(tmp_path):
    r = LB._f1_descriptive(tmp_path, False, str(tmp_path / "no_iter1_run"))
    assert r["status"] == "failed" and r["descriptive"] and "F1" in r["error"]


def test_health_gate_helper(tmp_path):
    from rse import runlock as RL
    RL.create(tmp_path, {"mock": False})
    assert LS.require_health_gate(tmp_path, True, env={})["status"].startswith("absent")
    with pytest.raises(SystemExit, match="gate.json missing"):
        LS.require_health_gate(tmp_path, False, env={})
    gp = tmp_path / "health" / "gate.json"
    gp.parent.mkdir(parents=True)
    gp.write_text(json.dumps({"pass": "yes"}))
    with pytest.raises(SystemExit, match="lacks"):
        LS.require_health_gate(tmp_path, False, env={})
    g = {"pass": True, "W_share": 0.25, "T_share": 0.03, "n_hard": 120, "reasons": []}
    gp.write_text(json.dumps(g))
    assert LS.require_health_gate(tmp_path, False, env={})["status"] == "pass"
    gp.write_text(json.dumps(dict(g, **{"pass": False, "W_share": 0.09, "reasons": ["W share 9% < 15%"]})))
    for mock in (False, True):                      # a present failing record refuses in mock too
        with pytest.raises(SystemExit, match="did not pass.*W share 9%"):
            LS.require_health_gate(tmp_path, mock, env={})
    r = LS.require_health_gate(tmp_path, False, env={LS.HEALTH_GATE_ENV: "1"})
    assert r["status"].startswith("failed, accepted") and RL.load(tmp_path)["lcb_health_gate_override"]["W_share"] == 0.09


def test_build_preconditions(tmp_path, monkeypatch):
    """build refuses without a hard-check record and on a failed health gate; the TooFewMixed stop of a REAL build
    happens before any token file is read and before the run lock records a construction."""
    from rse import runlock as RL
    deps, s_ids, e_ids = _fake_health_run(tmp_path)
    with pytest.raises(SystemExit, match="no hard-check record"):
        LS.build(tmp_path, True, deps)
    LS.hard_check(tmp_path, True, deps, accept_short=True)
    (tmp_path / "health" / "gate.json").write_text(json.dumps(
        {"pass": False, "W_share": 0.1, "T_share": 0.02, "n_hard": 3, "reasons": ["W share 10% < 15%"]}))
    with pytest.raises(SystemExit, match="health gate did not pass"):
        LS.build(tmp_path, True, deps)
    assert not (tmp_path / "build" / "candidates.json").exists()
    # real mode, a passing gate, no mixed L_S item: TooFewMixed before the token files and the run-lock entry
    (tmp_path / "health" / "gate.json").write_text(json.dumps(
        {"pass": True, "W_share": 0.3, "T_share": 0.02, "n_hard": 3, "reasons": []}))
    deps.recs[("health", "z0")] = _rec("health:x", "z0", {i: "CCCC" for i in s_ids} | {i: "WWWW" for i in e_ids})
    LS.hard_check(tmp_path, False, deps, accept_short=True)
    monkeypatch.setattr(LS.Health, "tokens", lambda self, ids: (_ for _ in ()).throw(AssertionError("tokens read")))
    with pytest.raises(LB.TooFewMixed):
        LS.build(tmp_path, False, deps)
    assert "lcb_build" not in RL.load(tmp_path)


def test_hard_freeze_enforces_min_hard(tmp_path):
    deps, _, _ = _fake_health_run(tmp_path)
    with pytest.raises(SystemExit, match="accepting the short hard set"):
        LS.hard_freeze(tmp_path, True, deps)
    LS.hard_check(tmp_path, True, deps, accept_short=True)
    assert LS.hard_freeze(tmp_path, True, deps)["n_hard"] == 3


def test_items_check_against_the_split(tmp_path):
    """Real data layer: the exported item files must be of the current split (after the one-time rebalance the
    operator must rerun lcb_00_prepare.sh); the fakes and a mock without item files are exempt."""
    deps = LS.default_deps(False)
    assert deps.source == "rse.lcb"
    d = tmp_path / "items"
    with pytest.raises(SystemExit, match="lcb_00_prepare.sh"):
        LS.items_check(deps, ["L_S"], False, items_dir=d)
    assert LS.items_check(deps, ["L_S"], True, items_dir=d) is None
    d.mkdir()
    want = {r: deps.sets_load(r)["sha256"] for r in ("L_S", "L_E")}
    man = {"roles": {"L_S": {"ids_sha256": want["L_S"]}, "L_E": {"ids_sha256": "0" * 64}}}
    (d / "manifest.json").write_text(json.dumps(man))
    assert LS.items_check(deps, ["L_S"], False, items_dir=d) == {"L_S": want["L_S"]}
    with pytest.raises(SystemExit, match="not of the current split.*lcb_00_prepare.sh"):
        LS.items_check(deps, ["L_E"], False, items_dir=d)
    fake, _, _ = _fake_health_run(tmp_path / "run")
    assert LS.items_check(fake, ["L_E"], False, items_dir=d) is None


def test_s_extra_rerun_after_build_is_complete(tmp_path):
    import hashlib
    deps, _, _ = _fake_health_run(tmp_path)
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "candidates.json").write_text("{}")
    with pytest.raises(SystemExit, match="already built"):
        LS.s_extra(tmp_path, [0], True, deps)
    sx = tmp_path / "s_extra"
    sx.mkdir()
    h = {}
    for f in ("stage.json", "shards.json", "deployed_adapters.json"):
        (sx / f).write_text("{}")
        h[f] = hashlib.sha256(b"{}").hexdigest()
    (sx / "score_complete.json").write_text(json.dumps({"stage_sha256": h["stage.json"], "shards_sha256": h["shards.json"],
                                                        "deployed_sha256": h["deployed_adapters.json"],
                                                        "records_sha256": {}}))
    assert LS.s_extra(tmp_path, [0], True, deps)["complete"] is True


def test_gate_needs_full_bootstrap_in_real_runs(tmp_path):
    deps, _, _ = _fake_health_run(tmp_path)
    with pytest.raises(SystemExit, match="n_boot 300"):
        LS.gate(tmp_path, False, deps, n_boot=300)


def test_report_renders_not_built_candidate():
    from rse.lcb import report as RP
    md = RP.gate_md({"verdict": "reject_partial", "mock": False, "level": 0.975, "family": 2, "next": "x",
                     "hard": {"n_pool": 282, "n_hard": 120, "sha256": "a" * 64},
                     "build": {"C1": {"status": "failed", "error": "too few mixed"}},
                     "material": {"health_gate": {"status": "pass", "W_share": 0.3, "T_share": 0.02, "n_hard": 120},
                                  "t1_skipped": {"C_samples_skipped": 2, "items_skipped": 1}},
                     "counts": {"cand_samples": 8, "random_samples": 8, "ref_samples": 16, "source": "d",
                                "ni_margin_points": 3.0},
                     "candidates": {"C1": {"verdict": "construction_failed", "evaluated": False,
                                           "build_status": "failed", "not_built_reason": "too few mixed"}}})
    assert "构造失败" in md and "不是这个构造的负结果" in md and "partial reject" in md and "跳过的 C 样本" in md


def test_estimate_concurrency_note(tmp_path):
    """The GPU-hour estimate scales the health stage's rate; it flags a step that runs at another per-replica
    concurrency (e.g. the eval stages after set-eval-concurrency on an 80 GB card) and says nothing otherwise."""
    P = LS.Paths(tmp_path)
    assert LS.concurrency_note(P, "eval") is None
    P.health.mkdir(parents=True)
    (P.health / "throughput.jsonl").write_text(
        json.dumps({"type": "open"}) + "\n"
        + json.dumps({"type": "close", "gpu_hours": 40.0, "gpus": 8, "concurrency_per_replica": 24}) + "\n")
    lk = {"core": {"lcb_concurrency": 24}, "core_sha": "x"}
    (tmp_path / "run_lock.json").write_text(json.dumps(lk))
    assert LS.concurrency_note(P, "eval") is None and LS.concurrency_note(P, "s-extra") is None
    (tmp_path / "run_lock.json").write_text(json.dumps(dict(lk, lcb_concurrency_eval=32)))
    assert "over-estimate" in LS.concurrency_note(P, "eval") and "32" in LS.concurrency_note(P, "eval-rest")
    assert LS.concurrency_note(P, "s-extra") is None                  # s-extra keeps the prepare value
