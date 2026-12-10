"""iter-2 stage-1 candidate builds (rse/i2/build.py, rse/i2/train.py): the real-mode encoding / activation / NLL code
on a hand-made tiny torch model and a stub tokenizer (no transformers, no GPU), C1's sharded path vs the serial path,
infrastructure errors vs recorded construction failures, resume digest checks, F1's program check, the unmatched-random
handling and the T1 length record."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.i2 import build as B  # noqa: E402
from rse.i2 import config as K  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch missing")


# ---------------------------------------------------------------- stubs
class StubTok:
    """Char-level tokenizer with '</think>' and '<think>' as single special tokens; eos = 1."""
    eos_token_id = 1
    SPECIAL = {"</think>": 2, "<think>": 3}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        return "<u>" + "".join(m["content"] for m in messages) + "<a><think>\n"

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


MSG = [{"role": "user", "content": "q?"}]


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
    m = TinyLM().eval()
    return m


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

    def modules(self):
        return [f"layers.{i}.mlp.{x}" for i in range(len(self.m.model.layers)) for x in ("up_proj", "down_proj")]


class W:
    """A C1 worker (HFModel stand-in): .model, .device."""

    def __init__(self, model):
        self.model, self.device = model, "cpu"


# ---------------------------------------------------------------- encoding (fix 4)
def test_encode_answer_region_from_pieces_not_from_string_search():
    from rse.i2 import train as TR
    tok = StubTok()
    e = TR.encode_example(tok, MSG, "step </think> fake close", "ANSWER")
    ans = tok("ANSWER")["input_ids"]
    assert e["ids"][e["answer_start"]:e["answer_end"]] == ans              # the real close, not the literal one
    assert e["ids"][e["answer_start"] - 1] == StubTok.SPECIAL["</think>"]
    assert e["ids"][-1] == tok.eos_token_id and e["answer_end"] == len(e["ids"]) - 1   # eos not in the act region
    assert e["n_answer"] == len(ans) and not e["truncated"]
    assert e["labels"][:e["n_prompt"]] == [-100] * e["n_prompt"] and e["labels"][-1] == tok.eos_token_id
    # completion_tokens counts the same pieces (no prompt, no eos)
    assert TR.completion_tokens(tok, "step </think> fake close", "ANSWER") == e["n_target"] - 1


# ---------------------------------------------------------------- C1 truncation (fix 1)
@needs_torch
def test_cut_inside_reasoning_raises_infra_error_not_nan():
    from rse.i2 import train as TR
    tok = StubTok()
    model = _tiny()
    st = StubStore(model)
    e = TR.encode_example(tok, MSG, "r" * 200, "ANS", max_tokens=50)       # cut inside the reasoning
    assert e["truncated"] and e["n_answer"] == 0
    with pytest.raises(TR.BuildInfraError, match="empty answer region"):
        TR.region_acts(model, st, [e], ["layers.1.mlp.down_proj"])
    with pytest.raises(TR.BuildInfraError, match="empty answer region"):
        TR.region_nll(model, st, [e])
    ok = TR.encode_example(tok, MSG, "r" * 20, "ANS")
    with pytest.raises(TR.BuildInfraError):                                 # a cut check text is never dropped
        TR.region_nll(model, st, [ok, e])


@needs_torch
def test_long_text_is_not_cut_with_the_c1_config():
    from rse.i2 import train as TR
    assert K.C1["max_tokens_text"] is None or K.C1["max_tokens_text"] > 65536 + 8192
    tok = StubTok()
    model = _tiny()
    st = StubStore(model)
    e = TR.encode_example(tok, MSG, "x" * 70000, "final \\boxed{1}", K.C1["max_tokens_text"])
    assert not e["truncated"] and len(e["ids"]) > 70000 and e["n_answer"] == len("final \\boxed{1}")
    a = TR.region_acts(model, st, [e], ["layers.0.mlp.down_proj", "layers.2.mlp.down_proj"])[0]
    import torch
    assert all(bool(torch.isfinite(v).all()) for pair in a.values() for v in pair)
    nll = TR.region_nll(model, st, [e])
    assert nll == nll and nll > 0


@needs_torch
def test_region_acts_mean_matches_manual_and_excludes_eos():
    import torch
    from rse.i2 import train as TR
    tok = StubTok()
    model = _tiny()
    st = StubStore(model)
    e = TR.encode_example(tok, MSG, "think", "ab")
    cap = {}
    mod = model.get_submodule("model.layers.1.mlp.down_proj")
    hd = mod.register_forward_hook(lambda _m, i, o: cap.update(x=i[0][0], y=o[0]))
    with torch.no_grad():
        model(input_ids=torch.tensor([e["ids"]]))
    hd.remove()
    a = TR.region_acts(model, st, [e], ["layers.1.mlp.down_proj"])[0]["layers.1.mlp.down_proj"]
    sl = slice(e["answer_start"], e["answer_end"])
    assert torch.allclose(a[1], cap["y"][sl].mean(0)) and torch.allclose(a[0], cap["x"][sl].mean(0))
    assert e["answer_end"] - e["answer_start"] == 2


@needs_torch
def test_region_nll_non_finite_raises():
    import torch
    from lora_code.primitives.lora import LoRA
    from rse.i2 import train as TR
    tok = StubTok()
    model = _tiny()
    st = StubStore(model)
    e = TR.encode_example(tok, MSG, "think", "ab")
    lo = LoRA()
    m = "layers.1.mlp.down_proj"
    out_f, in_f = st.shape(m)
    lo.add(m, torch.ones(1, in_f), torch.full((out_f, 1), float("nan")))
    with pytest.raises(TR.BuildInfraError, match="non-finite|NLL"):
        TR.region_nll(model, st, [e], lora=lo)
    with pytest.raises(TR.BuildInfraError):
        TR.mean_nll([])


# ---------------------------------------------------------------- project_cap (fix 5)
@needs_torch
def test_project_cap_refuses_non_finite():
    import torch
    from lora_code.primitives.lora import LoRA
    from rse.i2 import train as TR
    model = _tiny()
    st = StubStore(model)
    m = "layers.0.mlp.down_proj"
    out_f, in_f = st.shape(m)
    lo = LoRA()
    lo.add(m, torch.ones(1, in_f), torch.full((out_f, 1), float("nan")))
    with pytest.raises(TR.BuildInfraError, match="non-finite"):
        TR.project_cap(lo, st, 0.098)
    lo2 = LoRA()
    lo2.add(m, torch.ones(1, in_f), torch.ones(out_f, 1) * 100)
    rep = TR.project_cap(lo2, st, 0.05)
    assert rep[m][0] > 0.05 and abs(rep[m][1] - 0.05) < 1e-6


@needs_torch
def test_hooks_init_float32_under_another_default_dtype():
    import torch
    from rse.i2 import train as TR
    model = _tiny()
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        hk = TR.Hooks({"m": model.model.layers[0].mlp.down_proj}, 2, 2.0, 1)
    finally:
        torch.set_default_dtype(old)
    A, Bm = hk.params["m"]
    hk.remove()
    assert A.dtype == torch.float32 and Bm.dtype == torch.float32


# ---------------------------------------------------------------- C1 compute: sharded == serial (fix 1, 3, 7)
def _c1_inputs():
    """Synthetic S rows: 3 mixed items (C and W), 4 check candidates; reasoning lengths vary."""
    rows, items = [], {}
    for n in range(7):
        i = f"s{n}"
        items[i] = {"messages": [{"role": "user", "content": f"problem {n}"}]}
        if n < 3:
            fin, sc = ["stop"] * 4, [1.0, 0.0, 1.0, 0.0]
        else:
            fin, sc = ["stop", "length", "stop", "length"], [1.0, 1.0, 1.0, 0.0]
        rows.append({"id": i, "finish_reason": fin, "sample_scores": sc,
                     "reasoning": [f"reason {n} {k} " * (3 + n + k) for k in range(4)],
                     "raw_output": [f"ans{n}{k} \\boxed{{{k}}}" for k in range(4)]})
    return rows, items


@needs_torch
def test_c1_compute_sharded_equals_serial_and_records_scale(monkeypatch):
    import torch
    monkeypatch.setitem(K.C1, "amplitude_grid", [0.25, 1.0, 64.0])
    model = _tiny(seed=3)
    st = StubStore(model)
    rows, items = _c1_inputs()
    pairs = B.c1_pairs(rows)
    check = B.c1_check_items(rows, {p["id"] for p in pairs}, 4, "seed")
    assert len(pairs) == 3 and len(check) == 4
    mods = ["layers.0.mlp.down_proj", "layers.1.mlp.down_proj"]
    best1, amp1 = B._c1_compute([W(model)], st, StubTok(), items, rows, pairs, check, mods)
    import copy
    reps = [W(model), W(copy.deepcopy(model)), W(copy.deepcopy(model))]      # one replica per worker (as on GPUs)
    best3, amp3 = B._c1_compute(reps, st, StubTok(), items, rows, pairs, check, mods)
    with pytest.raises(ValueError, match="distinct"):
        B._c1_compute([W(model), W(model)], st, StubTok(), items, rows, pairs, check, mods)
    assert amp1["tried"] == amp3["tried"] and amp1["zero_edit_nll"] == amp3["zero_edit_nll"]   # bit-identical
    assert amp1["m_L"] == amp3["m_L"] and amp3["workers"] == 3 and amp1["truncated_texts"] == 0
    assert amp1["scale"] == K.C1["amplitude_scale"]
    if best1 is not None:
        assert best1[0] == best3[0]
        for m in mods:
            assert torch.equal(best1[1].delta(m), best3[1].delta(m))
    # m_L is the mean over samples of the norm of the per-sample MEAN output (the stated definition)
    from rse.i2 import train as TR
    texts = []
    by = {r["id"]: r for r in rows}
    for p in pairs:
        for k in p["C"] + p["W"]:
            texts.append(TR.encode_example(StubTok(), items[p["id"]]["messages"], by[p["id"]]["reasoning"][k],
                                           by[p["id"]]["raw_output"][k]))
    acts = TR.region_acts(model, st, texts, mods)
    want = sum(float(a[mods[0]][1].norm()) for a in acts) / len(acts)
    assert abs(amp1["m_L"][mods[0]] - want) < 1e-9


@needs_torch
def test_c1_compute_refuses_a_cut_check_text_before_any_forward(monkeypatch):
    from rse.i2 import train as TR
    monkeypatch.setitem(K.C1, "max_tokens_text", 30)
    model = _tiny()
    rows, items = _c1_inputs()
    pairs = B.c1_pairs(rows)
    check = B.c1_check_items(rows, {p["id"] for p in pairs}, 4, "seed")
    calls = []
    monkeypatch.setattr(TR, "region_acts", lambda *a, **k: calls.append(1))
    with pytest.raises(TR.BuildInfraError, match="empty answer region"):
        B._c1_compute([W(model)], StubStore(model), StubTok(), items, rows, pairs, check, ["layers.0.mlp.down_proj"])
    assert not calls


def test_pmap_order_and_error():
    class Wk:
        device = None
    out = B._pmap([Wk(), Wk(), Wk()], list(range(50)), lambda w, t: t * t)
    assert out == [t * t for t in range(50)]

    def bad(w, t):
        if t == 7:
            raise RuntimeError("CUDA out of memory")
        return t
    with pytest.raises(RuntimeError, match="out of memory"):
        B._pmap([Wk(), Wk()], list(range(20)), bad)


# ---------------------------------------------------------------- infrastructure vs construction (fix 2)
def test_run_builders_infra_error_aborts_and_partner_keeps_record(tmp_path):
    def t1():
        raise RuntimeError("CUDA out of memory")

    def c1():
        (tmp_path / "C1").mkdir()
        (tmp_path / "C1" / "build_record.json").write_text(json.dumps({"row": {"name": "C1", "status": "ok"}}))
        return {"name": "C1", "status": "ok"}
    ran = []
    with pytest.raises(RuntimeError, match="infrastructure error.*out of memory"):
        B.run_builders(tmp_path, {"T1": t1, "C1": c1, "F1": lambda: ran.append(1)}, concurrent=("T1", "C1"))
    assert (tmp_path / "C1" / "build_record.json").exists() and not (tmp_path / "T1").exists() and not ran


def test_run_builders_records_construction_failure(tmp_path):
    def t1():
        raise B.ConstructionFailure("no training data", {"n": 0})
    rows = B.run_builders(tmp_path, {"T1": t1, "F1": lambda: {"name": "F1", "status": "ok"}})
    assert rows["T1"]["status"] == "failed" and "construction failure" in rows["T1"]["error"]
    rec = json.loads((tmp_path / "T1" / "build_record.json").read_text())
    assert rec["row"]["status"] == "failed" and rec["n"] == 0
    with pytest.raises(SystemExit):
        B.run_builders(tmp_path, {"F1": lambda: (_ for _ in ()).throw(SystemExit("refused"))})


def test_run_builders_concurrent_really_overlaps(tmp_path):
    ev = threading.Event()

    def t1():
        assert ev.wait(5), "C1 did not run at the same time"
        return {"name": "T1", "status": "ok"}

    def c1():
        ev.set()
        return {"name": "C1", "status": "ok"}
    rows = B.run_builders(tmp_path, {"T1": t1, "C1": c1}, concurrent=("T1", "C1"))
    assert rows["T1"]["status"] == rows["C1"]["status"] == "ok"


def test_build_all_mock_infra_error_not_frozen_then_resume(tmp_path, monkeypatch):
    real = B.build_c1

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(B, "build_c1", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        B.build_all(tmp_path, True, None, None)
    assert not (tmp_path / "candidates.json").exists()
    assert json.loads((tmp_path / "T1" / "build_record.json").read_text())["row"]["status"] == "ok"
    monkeypatch.setattr(B, "build_c1", real)
    t1_calls = []
    orig_t1 = B.build_t1
    monkeypatch.setattr(B, "build_t1", lambda *a, **k: t1_calls.append(1) or orig_t1(*a, **k))
    cj = B.build_all(tmp_path, True, None, None)
    assert not t1_calls                                                     # T1 kept, not rebuilt
    st = {r["name"]: r["status"] for r in cj["rows"]}
    assert st == {"T1": "ok", "C1": "ok", "F1": "ok", "R-T1": "ok", "R-C1": "ok", "R-F1": "ok"}
    lb = json.loads((tmp_path / "T1" / "build_record.json").read_text())["length_before"]["chars"]
    assert set(lb) == {"chosen", "all_correct", "all_stop"} and lb["chosen"]["n"] <= lb["all_correct"]["n"]


def test_build_all_resume_rechecks_kept_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "build_c1", lambda *a, **k: (_ for _ in ()).throw(OSError("io")))
    with pytest.raises(RuntimeError):
        B.build_all(tmp_path, True, None, None)
    p = tmp_path / "T1" / "adapter.json"
    d = json.loads(p.read_text())
    d["modules"]["layers.0.mlp.down_proj"]["rel"] = 0.07
    p.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="digest differs"):
        B.build_all(tmp_path, True, None, None)


def test_build_all_real_without_baseline_refuses(tmp_path):
    with pytest.raises(SystemExit, match="S baseline"):
        B.build_all(tmp_path, False, None, None)


def test_pair_unmatched_makes_both_sides_zero_edits(tmp_path, monkeypatch):
    from rse import collect as CO
    real = CO.random_deployed

    def rd(src, seed, mock):
        lo, rep = real(src, seed, mock=mock)
        if src.meta.get("rse") == "mock C1":
            rep = dict(rep, ok=False)
        return lo, rep
    monkeypatch.setattr(CO, "random_deployed", rd)
    cj = B.build_all(tmp_path, True, None, None)
    r = {x["name"]: x for x in cj["rows"]}
    assert r["C1"]["status"] == r["R-C1"]["status"] == "pair_unmatched"
    assert not r["C1"]["usable_build"] and not r["R-C1"]["usable_build"]
    assert r["T1"]["status"] == "ok" and r["R-T1"]["status"] == "ok"


# ---------------------------------------------------------------- F1 program check (fix 2)
def test_f1_refuses_when_program_file_is_absent(tmp_path, monkeypatch):
    run = tmp_path / "run"
    src = run / K.F1["lora_rel"]
    src.parent.mkdir(parents=True)
    src.write_bytes(b"not read before the program check")
    monkeypatch.delenv("RSE_I2_F1_ALLOW_NO_PROGRAM", raising=False)
    with pytest.raises(SystemExit, match="program file .* is absent"):
        B.build_f1(tmp_path / "out", mock=False, iter1_run=str(run))
    prog = run / "runs/rse_hist/gen_00/programs" / f"{K.F1['cid']}.py"
    prog.parent.mkdir(parents=True)
    prog.write_text("other program")
    with pytest.raises(SystemExit, match="not H_t03's program"):
        B.build_f1(tmp_path / "out", mock=False, iter1_run=str(run))


# ---------------------------------------------------------------- T1 length record (fix 6)
def test_t1_lengths_chosen_vs_all_correct():
    rows = [{"id": "a", "finish_reason": ["stop", "stop", "length", "stop"], "sample_scores": [1.0, 0.0, 1.0, 1.0],
             "reasoning": ["r" * 10, "r" * 20, "r" * 30, "r" * 40], "raw_output": ["o"] * 4},
            {"id": "b", "finish_reason": ["stop"] * 4, "sample_scores": [0.0] * 4, "reasoning": ["x"] * 4,
             "raw_output": ["y"] * 4}]
    data = B.t1_training_set(rows)
    L = B.t1_lengths(rows, data, lambda r, c: len(r) + len(c))
    assert L["all_correct"]["n"] == 2 and L["all_correct"]["max"] == 41.0      # the 'length' sample is not correct
    assert L["chosen"]["n"] == 1 and L["chosen"]["max"] in (11.0, 41.0)
    assert L["all_stop"]["n"] == 7
    toks = B.t1_lengths(rows, data, lambda r, c: __import__("rse.i2.train", fromlist=["x"]).completion_tokens(
        StubTok(), r, c))
    assert toks["all_correct"]["n"] == 2


def test_c1_config_states_the_scale_and_no_cut():
    assert K.C1["max_tokens_text"] is None
    assert "norm of the per-sample mean" in K.C1["amplitude_scale"]
