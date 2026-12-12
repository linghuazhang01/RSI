"""The LiveCodeBench build on 8 x 80 GB cards (rse/lcb/build.py, rse/i2/train.py; 2026-12-10): T1's GPU count
(default, override, refusals), the device partition of build_all for 8, 2 and 1 devices (T1 split over the first 2,
C1 on the rest; serial / kept cases), the C1 replica fallback, the T1 preflight (training result bit-identical with
and without it, out of memory -> BuildInfraError), the C1 preflight, and the split-model device pins. CPU only: a tiny
torch model and the HFModel stand-in of test_lcb_stage."""
from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.lcb import build as LB  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch missing")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in (LB.T1_GPUS_ENV, LB.C1_SPLIT_ENV, LB.SERIAL_ENV):
        monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------- T1 GPU count / device plan
def test_t1_gpu_count_defaults():
    assert LB.t1_gpu_count(8, 79.6) == 2                 # H800 / H20 / A100 80 GB
    assert LB.t1_gpu_count(8, 0.0) == 2                  # CUDA card of unknown size (build_all) -> treated as small
    assert LB.t1_gpu_count(7, 268.0) == 1                # B300
    assert LB.t1_gpu_count(8, None) == 1                 # no CUDA device (tests, CPU)
    assert LB.t1_gpu_count(1, 79.6) == 1                 # never more than the devices there are
    assert LB.t1_gpu_count(2, 79.6) == 2


def test_t1_gpu_count_env_override_and_refusals(monkeypatch):
    for v, n in (("1", 1), ("3", 3), ("8", 8), (" 4 ", 4)):
        monkeypatch.setenv(LB.T1_GPUS_ENV, v)
        assert LB.t1_gpu_count(8, 79.6) == n
    monkeypatch.setenv(LB.T1_GPUS_ENV, "1")
    assert LB.t1_gpu_count(8, 268.0) == 1
    for bad in ("0", "9", "-1", "2.5", "two", "1,2"):
        monkeypatch.setenv(LB.T1_GPUS_ENV, bad)
        with pytest.raises(SystemExit, match=LB.T1_GPUS_ENV):
            LB.t1_gpu_count(8, 79.6)
    monkeypatch.setenv(LB.T1_GPUS_ENV, "")
    assert LB.t1_gpu_count(8, 79.6) == 2                 # empty = unset


def test_device_plan_partitions():
    d8 = [f"cuda:{k}" for k in range(8)]
    assert LB.device_plan(d8, 2) == (d8[:2], d8[2:])
    assert LB.device_plan(d8, 1) == (d8[:1], d8[1:])
    assert LB.device_plan(d8, 8) == (d8, [])
    assert LB.device_plan(d8[:2], 2) == (d8[:2], [])
    assert LB.device_plan(d8[:1], 2) == (d8[:1], [])
    with pytest.raises(SystemExit):
        LB.device_plan([], 1)


def test_c1_replica_groups_and_env(monkeypatch):
    d6 = [f"cuda:{k}" for k in range(2, 8)]
    assert LB.c1_replica_groups(d6, 1) == [[d] for d in d6]
    assert LB.c1_replica_groups(d6, 2) == [d6[0:2], d6[2:4], d6[4:6]]
    assert LB.c1_replica_groups(d6, 4) == [d6[0:4]]          # the remaining 2 GPUs stay idle
    with pytest.raises(SystemExit, match=LB.C1_SPLIT_ENV):
        LB.c1_replica_groups(d6, 7)
    assert LB.c1_gpus_per_replica(8) == 1
    monkeypatch.setenv(LB.C1_SPLIT_ENV, "2")
    assert LB.c1_gpus_per_replica(8) == 2
    for bad in ("0", "9", "x"):
        monkeypatch.setenv(LB.C1_SPLIT_ENV, bad)
        with pytest.raises(SystemExit, match=LB.C1_SPLIT_ENV):
            LB.c1_gpus_per_replica(8)


def test_card_gib_without_cuda_devices_is_none():
    assert LB.card_gib(["cpu"]) is None and LB.card_gib(["cpu:0", "cpu:1"]) is None


# ---------------------------------------------------------------- build_all device partition (real path, stubs)
def _hf_recorder():
    from rse.tests import test_lcb_stage as S

    class HF(S._FakeHF):
        made: list = []

        def __init__(self, model_dir, store, device="cuda:0", max_len=4096, **kw):
            super().__init__(model_dir, store, device=device, max_len=max_len, **kw)
            HF.made.append({"device": device, "devices": kw.get("devices"), "balanced": kw.get("balanced", False)})
    return HF


def _env(monkeypatch, n_dev):
    from lora_code.primitives import train as LT
    from rse.i2 import build as B
    from rse.tests import test_lcb_stage as S
    S._real_build_env(monkeypatch)
    HF = _hf_recorder()
    HF.made = []
    S._FakeHF.events, S._FakeHF.slow_device = [], None
    monkeypatch.setattr(LT, "HFModel", HF)
    devs = [f"cpu:{k}" for k in range(n_dev)]
    monkeypatch.setattr(B, "build_devices", lambda gpus=None: list(devs))
    monkeypatch.setattr(LB, "card_gib", lambda d: 79.6)          # 80 GB cards
    return HF, devs, S


def _build(tmp_path, S, name):
    tok, items, toks, mat, ids = S._tiny_material()
    out = tmp_path / name
    cj = LB.build_all(out, False, mat, ids, have_extra=False, info={},
                      encoder_fn=lambda t: LB.Encoder(t, items, {"health": toks}, ids), tokenizer_fn=lambda mp: tok)
    return out, cj, (mat, ids, items, toks, tok)


@needs_torch
@pytest.mark.parametrize("n_dev", [8, 2, 1])
def test_build_all_device_partition(tmp_path, monkeypatch, n_dev):
    HF, devs, S = _env(monkeypatch, n_dev)
    out, cj, _ = _build(tmp_path, S, f"d{n_dev}")
    sc = cj["schedule"]
    st = {r["name"]: r["status"] for r in cj["rows"]}
    assert st["T1"] == "ok" and st["C1"] in ("ok", "failed"), st
    t1_made = [m for m in HF.made if m["device"] == devs[0] and (m["devices"] or n_dev == 1)][:1]
    if n_dev == 8:
        assert sc["t1_devices"] == devs[:2] and sc["c1_devices"] == devs[2:] and sc["concurrent"] == ["T1", "C1"]
        assert t1_made and t1_made[0]["devices"] == devs[:2] and t1_made[0]["balanced"]
        c1_made = [m["device"] for m in HF.made if m["devices"] is None]
        assert sorted(c1_made) == sorted(devs[2:])          # one whole model per C1 card, none on T1's cards
    elif n_dev == 2:
        assert sc["t1_devices"] == devs and sc["concurrent"] == [] and sc["c1_devices"] == devs
        assert t1_made and t1_made[0]["devices"] == devs
        assert sorted(m["device"] for m in HF.made if m["devices"] is None) == devs   # C1 after T1, on both
    else:
        assert sc["t1_devices"] == devs and sc["c1_devices"] == devs and sc["concurrent"] == []
        assert all(m["devices"] is None for m in HF.made)    # nothing split on one device
    assert sc["t1_device"] == devs[0] and sc["card_gib"] == 79.6 and sc["c1_gpus_per_replica"] == 1
    r1 = json.loads((out / "T1" / "build_record.json").read_text())
    assert r1["devices"] == sc["t1_devices"] and r1["train"]["preflight"]["tokens"] > 0
    if st["C1"] == "ok":
        r2 = json.loads((out / "C1" / "build_record.json").read_text())
        assert r2["amplitude"]["preflight"]["tokens"] > 0
        assert r2["amplitude"]["replica_devices"] == [[d] for d in sc["c1_devices"]]
    # the matched randoms are built for both candidates as before
    assert {r["name"] for r in cj["rows"]} >= {"T1", "C1", "R-T1", "R-C1"}


@needs_torch
def test_build_all_kept_t1_gives_c1_every_device_and_serial_switch(tmp_path, monkeypatch):
    HF, devs, S = _env(monkeypatch, 8)
    out, cj, _ = _build(tmp_path, S, "k")
    (out / "candidates.json").unlink()
    shutil.rmtree(out / "C1")
    shutil.rmtree(out / "R-C1", ignore_errors=True)
    HF.made = []
    out2, cj2, _ = _build(tmp_path, S, "k")
    assert cj2["schedule"]["kept"] == ["T1"] and cj2["schedule"]["built_now"] == ["C1"]
    assert cj2["schedule"]["concurrent"] == [] and cj2["schedule"]["c1_devices"] == devs
    assert sorted(m["device"] for m in HF.made) == sorted(devs)
    # serial switch: T1 still split over 2, C1 afterwards on all 8
    monkeypatch.setenv(LB.SERIAL_ENV, "1")
    HF.made = []
    _, cj3, _ = _build(tmp_path, S, "serial")
    assert cj3["schedule"]["concurrent"] == [] and cj3["schedule"]["t1_devices"] == devs[:2]
    assert cj3["schedule"]["c1_devices"] == devs


@needs_torch
def test_build_all_c1_split_fallback_and_refusal(tmp_path, monkeypatch):
    HF, devs, S = _env(monkeypatch, 8)
    monkeypatch.setenv(LB.C1_SPLIT_ENV, "2")
    out, cj, _ = _build(tmp_path, S, "split")
    assert cj["schedule"]["c1_gpus_per_replica"] == 2
    c1_made = [m for m in HF.made if m["devices"] and m["device"] != devs[0]]
    assert [m["devices"] for m in c1_made] == [devs[2:4], devs[4:6], devs[6:8]] and all(m["balanced"] for m in c1_made)
    # a replica larger than C1's share of the GPUs is refused before any model is loaded
    monkeypatch.setenv(LB.C1_SPLIT_ENV, "7")
    HF.made = []
    S._FakeHF.events = []
    with pytest.raises(SystemExit, match=LB.C1_SPLIT_ENV):
        _build(tmp_path, S, "split7")
    assert not [e for e in S._FakeHF.events if e[0] == "load"]


# ---------------------------------------------------------------- T1 preflight
def _drop_tiny(seed=0, layers=3, d=8, vocab=50, p=0.3):
    """A tiny LM with dropout (training draws from the global torch RNG, so a preflight that consumed it and did
    not reseed would change the result)."""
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
            self.drop = nn.Dropout(p)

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
                h = h + self.model.drop(b.mlp.down_proj(torch.tanh(b.mlp.up_proj(h))))
            h = self.model.norm(h)
            return self.lm_head(h[:, -(logits_to_keep or h.shape[1]):])

    torch.manual_seed(seed)
    return TinyLM().eval()


class _Store:
    prefix = "model."

    def __init__(self, model):
        self.m = model

    def full_name(self, short):
        return "model." + short

    def shape(self, short):
        return tuple(self.m.get_submodule(self.full_name(short)).weight.shape)

    def norm(self, short):
        return float(self.m.get_submodule(self.full_name(short)).weight.norm())


def _examples(n=5, seed=1):
    import random
    rng = random.Random(seed)
    out = []
    for k in range(n):
        L = 12 + 7 * k
        ids = [rng.randrange(4, 50) for _ in range(L)]
        p = 4
        out.append({"ids": ids, "labels": [-100] * p + ids[p:]})
    return out


MODS = ["layers.0.mlp.down_proj", "layers.1.mlp.up_proj", "layers.2.mlp.down_proj"]


def _cfg():
    return dict(LB.T1, batch_seqs=2, warmup_steps=1, loss_chunk_tokens=8, epochs=2)


@needs_torch
def test_t1_preflight_leaves_training_bit_identical():
    import torch

    from rse.i2 import train as TR
    base = _drop_tiny(seed=5)
    m = copy.deepcopy(base).train()
    x = torch.tensor([[5, 6, 7, 8, 9, 10]])
    assert not torch.equal(m(x), m(x))                       # dropout really draws from the RNG in train mode
    ex = _examples()
    logs = []
    lo0, info0 = TR.train_lora(copy.deepcopy(base), _Store(base), ex, _cfg(), MODS, preflight=False)
    lo1, info1 = TR.train_lora(copy.deepcopy(base), _Store(base), ex, _cfg(), MODS, preflight=True, log=logs.append)
    assert info0["losses"] == info1["losses"] and info0["steps"] == info1["steps"]
    for k in MODS:
        a0, b0 = lo0.factors[k]
        a1, b1 = lo1.factors[k]
        assert torch.equal(a0, a1) and torch.equal(b0, b1), k
    assert info0["preflight"] is None
    assert info1["preflight"]["tokens"] == max(len(e["ids"]) for e in ex) and info1["preflight"]["peak_gib"] == {}
    assert any("T1 preflight" in s for s in logs)


@needs_torch
@pytest.mark.parametrize("kind", ["torch_oom", "runtime_oom"])
def test_t1_preflight_oom_becomes_build_infra_error(monkeypatch, kind):
    import torch

    from rse.i2 import train as TR
    model = _drop_tiny(seed=2)
    ex = _examples()
    real = TR._hidden
    calls = []

    def boom(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise (torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 9.00 GiB") if kind == "torch_oom"
                   else RuntimeError("CUDA error: out of memory"))
        return real(*a, **k)
    monkeypatch.setattr(TR, "_hidden", boom)
    logs = []
    with pytest.raises(TR.BuildInfraError, match=r"T1 preflight: out of GPU memory .*\(%d tokens\).*RSE_LCB_T1_GPUS"
                       % max(len(e["ids"]) for e in ex)) as ei:
        TR.train_lora(model, _Store(model), ex, _cfg(), MODS, preflight=True, log=logs.append)
    assert ei.value.__context__ is None or not TR.is_oom(ei.value.__context__)   # the OOM traceback is not kept
    assert len(calls) == 1 and any("out of GPU memory" in s for s in logs)        # no training step ran
    for k in MODS:                                                                 # every hook removed
        assert not model.get_submodule("model." + k)._forward_hooks


@needs_torch
def test_t1_preflight_oom_names_the_callers_env_var(monkeypatch):
    """Audit b32 #4: the b32 build reads RSE_B32_T1_GPUS, so its T1 preflight must name that variable (not the lcb
    one) and suggest the current GPU count + 1; the b32 profile passes it, the lcb profile keeps RSE_LCB_T1_GPUS."""
    import torch

    from rse.b32 import build as BB
    from rse.i2 import train as TR
    assert BB.profile("code").t1_gpus_env == "RSE_B32_T1_GPUS" == BB.profile("math").t1_gpus_env
    assert LB.lcb_profile().t1_gpus_env == "RSE_LCB_T1_GPUS"
    assert "t1_gpus_env=prof.t1_gpus_env" in Path(LB.__file__).read_text()     # _build_t1 forwards the profile's
    model = _drop_tiny(seed=2)

    def boom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 9.00 GiB")
    monkeypatch.setattr(TR, "_hidden", boom)
    with pytest.raises(TR.BuildInfraError) as ei:
        TR.train_lora(model, _Store(model), _examples(), _cfg(), MODS, preflight=True, t1_gpus_env=BB.T1_GPUS_ENV)
    msg = str(ei.value)
    assert "RSE_B32_T1_GPUS=2" in msg and "RSE_LCB_T1_GPUS" not in msg    # CPU model: 1 GPU now -> suggest 2


@needs_torch
def test_t1_preflight_other_errors_pass_through(monkeypatch):
    from rse.i2 import train as TR
    model = _drop_tiny(seed=2)

    def bad(*a, **k):
        raise ValueError("shape mismatch")
    monkeypatch.setattr(TR, "_hidden", bad)
    with pytest.raises(ValueError, match="shape mismatch"):
        TR.train_lora(model, _Store(model), _examples(), _cfg(), MODS, preflight=True)


def test_is_oom_classes():
    if not HAS_TORCH:
        pytest.skip("torch missing")
    import torch

    from rse.i2 import train as TR
    assert TR.is_oom(torch.OutOfMemoryError("x")) and TR.is_oom(RuntimeError("CUDA out of memory."))
    assert not TR.is_oom(RuntimeError("illegal memory access")) and not TR.is_oom(ValueError("out of memory"))
    assert not TR.is_oom(TR.BuildInfraError("T1 preflight: out of GPU memory"))


# ---------------------------------------------------------------- C1 preflight
@needs_torch
def test_c1_preflight_neutral_and_oom(monkeypatch):
    import torch

    from rse.i2 import build as B
    from rse.i2 import train as TR
    from rse.tests import test_lcb_stage as S
    monkeypatch.setitem(LB.C1, "amplitude_grid", [0.25, 1.0, 64.0])
    tok, items, toks, mat, ids = S._tiny_material()
    pairs = LB.c1_pairs(mat)
    check =LB.c1_check_items(mat, {p["id"] for p in pairs}, 4, "seed")
    enc = LB.Encoder(tok, items, {"health": toks}, ids)
    texts, where, chk = LB.c1_texts(mat, pairs, check, enc)
    model = S._tiny(seed=2)
    st = S.StubStore(model)
    mods = ["layers.0.mlp.down_proj", "layers.2.mlp.down_proj"]
    best0, amp0 = B._c1_compute_encoded([S.Wk(model)], st, texts, where, chk, mods, cfg=LB.C1)
    logs = []
    pre = LB.c1_preflight([S.Wk(model)], st, texts, chk, mods, log=logs.append)
    assert pre["tokens"] == max(len(e["ids"]) for e in texts + chk) and any("C1 preflight" in s for s in logs)
    for m in mods:
        assert not model.get_submodule("model." + m)._forward_hooks
    best1, amp1 = B._c1_compute_encoded([S.Wk(model)], st, texts, where, chk, mods, cfg=LB.C1)
    assert amp0["tried"] == amp1["tried"]
    if best0 is not None:
        assert torch.equal(best0[1].delta(mods[0]), best1[1].delta(mods[0]))

    def boom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(TR, "region_acts", boom)
    with pytest.raises(TR.BuildInfraError, match=r"C1 preflight: out of GPU memory .*" + LB.C1_SPLIT_ENV + "=2"):
        LB.c1_preflight([S.Wk(model)], st, texts, chk, mods)
    # a replica that already spans 2 GPUs: the message does not suggest the value already in use
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(TR, "model_cuda_devices", lambda _m: [0, 1])
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _c: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(TR.BuildInfraError) as ei:
        LB.c1_preflight([S.Wk(model)], st, texts, chk, mods)
    assert "on 2 GPU(s)" in str(ei.value) and "already spans 2" in str(ei.value)
    assert f"{LB.C1_SPLIT_ENV}=2 " not in str(ei.value) and f"{LB.C1_SPLIT_ENV}=3" in str(ei.value)


# ---------------------------------------------------------------- split-model device pins
@needs_torch
def test_pin_split_devices_sets_current_device_per_submodule(monkeypatch):
    import torch

    from rse.i2 import train as TR
    model = _drop_tiny(seed=1)
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda k: calls.append(k))
    # (the tiny model calls its linear leaves directly, so the map names called modules)
    model.hf_device_map = {"model.embed": 0, "model.layers.0.mlp.up_proj": 0, "model.layers.1.mlp.up_proj": 1,
                           "model.norm": 1, "lm_head": 1}
    hs = TR.pin_split_devices(model)
    assert len(hs) == 5
    model(input_ids=torch.tensor([[5, 6, 7]]))
    assert calls == [0, 0, 1, 1, 1]
    for h in hs:
        h.remove()
    calls.clear()
    model(input_ids=torch.tensor([[5, 6, 7]]))
    assert calls == []
    model.hf_device_map = {"": 0}                           # one device: nothing to pin
    assert TR.pin_split_devices(model) == []
    model.hf_device_map = {"model.layers.0": "cpu", "model.layers.1": "cpu"}
    assert TR.pin_split_devices(model) == []
    # torch.device values (accelerate may store them) count like ints / "cuda:N"; a CPU torch.device is not pinned
    model.hf_device_map = {"model.embed": torch.device("cuda", 0), "model.norm": torch.device("cuda:1"),
                           "lm_head": torch.device("cpu")}
    hs = TR.pin_split_devices(model)
    assert len(hs) == 2
    model(input_ids=torch.tensor([[5, 6, 7]]))
    assert calls == [0, 1]
    for h in hs:
        h.remove()


@needs_torch
def test_t1_preflight_restores_current_device_with_pins(monkeypatch):
    """With the split-model pins active, the preflight leaves the LAST GPU current; train_lora sets the device that was
    current before it back, so step 0 starts as it would without the preflight."""
    import torch

    from rse.i2 import train as TR
    model = _drop_tiny(seed=5)
    model.hf_device_map = {"model.embed": 0, "model.layers.0.mlp.up_proj": 0, "model.layers.1.mlp.up_proj": 1,
                           "model.norm": 1, "lm_head": 1}
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda k: calls.append(k))
    monkeypatch.setattr(TR, "model_cuda_devices", lambda _m: [])
    real = TR._preflight

    def pre(*a, **k):
        out = real(*a, **k)
        calls.append("end")
        return out
    monkeypatch.setattr(TR, "_preflight", pre)
    TR.train_lora(model, _Store(model), _examples(2), dict(_cfg(), epochs=1), MODS, preflight=True)
    i = calls.index("end")
    assert calls[i - 1] == 1 and calls[i + 1] == 0


# ---------------------------------------------------------------- chunked loss with the head on another device
def _ce_reference(hidden, head, labels, chunk):
    """chunked_ce as it was before the head-device change (everything on hidden's device)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    h = hidden[0, :-1]
    y = labels[1:].to(h.device)
    tot = h.new_zeros((), dtype=torch.float32)

    def piece(hh, yy):
        return F.cross_entropy(head(hh).float(), yy, ignore_index=-100, reduction="sum")
    for s in range(0, h.shape[0], chunk):
        yy = y[s:s + chunk]
        if int((yy != -100).sum()) == 0:
            continue
        tot = tot + checkpoint(piece, h[s:s + chunk], yy, use_reentrant=False)
    return tot


def _ce_inputs(dev="cpu"):
    import torch
    g = torch.Generator().manual_seed(3)
    head = torch.nn.Linear(16, 50, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.randn(50, 16, generator=g))
    hidden = torch.randn(1, 37, 16, generator=g).to(dev).requires_grad_(True)
    labels = torch.randint(0, 50, (37,), generator=g)
    labels[:5] = -100
    labels[17:26] = -100                                    # one chunk of 8 with no target at all is skipped
    return head, hidden, labels


@needs_torch
def test_chunked_ce_one_device_bit_identical():
    import torch

    from rse.i2 import train as TR
    head, hidden, labels = _ce_inputs()
    tot, n = TR.chunked_ce(hidden, head, labels, 8)
    ref = _ce_reference(hidden, head, labels, 8)
    assert torch.equal(tot, ref) and n == int((labels[1:] != -100).sum())
    g1, = torch.autograd.grad(tot, hidden)
    g0, = torch.autograd.grad(ref, hidden)
    assert torch.equal(g0, g1)


@needs_torch
def test_chunked_ce_head_on_another_device_cpu_stub(monkeypatch):
    """CPU-only simulation of a split model whose lm_head sits on another card than the final norm: the head reports
    a fake device; every move to it is recorded (and is a no-op on the CPU). Labels, the running sum and each hidden
    chunk go to the head's device; the value is the one-device value."""
    import torch

    from rse.i2 import train as TR
    FAKE = torch.device("cuda", 7)
    head, hidden, labels = _ce_inputs()
    ref = _ce_reference(hidden, head, labels, 8)

    class OnFake(torch.Tensor):
        @property
        def device(self):
            return FAKE

    class Head(torch.nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.lin = lin
            self.seen = []

        def forward(self, x):
            self.seen.append(id(x) in moved_ids)
            return self.lin(x)
    stub = Head(head)
    object.__setattr__(stub, "weight", head.weight.detach().as_subclass(OnFake))
    moved, moved_ids, made = [], set(), []
    to0, zeros0 = torch.Tensor.to, torch.zeros

    def to(self, *a, **k):
        if a and isinstance(a[0], torch.device) and a[0] == FAKE:
            moved.append(tuple(self.shape))
            out = self.view_as(self)
            moved_ids.add(id(out))
            return out
        return to0(self, *a, **k)

    def zeros(*a, **k):
        if k.get("device") == FAKE:
            made.append(a)
            k["device"] = "cpu"
        return zeros0(*a, **k)
    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(torch, "zeros", zeros)
    tot, n = TR.chunked_ce(hidden, stub, labels, 8)
    tot.backward()
    assert moved[0] == (36,) and made == [((),)]           # labels, then the sum on the head's device
    assert stub.seen and all(stub.seen)                     # every head call got a chunk moved to its device
    assert torch.equal(tot.detach(), ref.detach()) and hidden.grad is not None


def _two_devices():
    import torch
    if torch.cuda.device_count() >= 2:
        return "cuda:0", "cuda:1"
    if torch.cuda.is_available():
        return "cpu", "cuda:0"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "cpu", "mps"
    return None


@needs_torch
def test_chunked_ce_head_on_another_real_device():
    """The same on two real devices when the machine has them (hidden on the first, lm_head on the second)."""
    import torch

    from rse.i2 import train as TR
    devs = _two_devices()
    if devs is None:
        pytest.skip("no second torch device (CUDA / MPS)")
    head, hidden, labels = _ce_inputs()
    ref = float(_ce_reference(hidden, head, labels, 8))
    _, hidden2, _ = _ce_inputs(devs[0])
    head2 = copy.deepcopy(head).to(devs[1])
    tot, n = TR.chunked_ce(hidden2, head2, labels.to(devs[0]), 8)
    assert tot.device.type == torch.device(devs[1]).type
    tot.backward()
    assert hidden2.grad is not None and hidden2.grad.device.type == torch.device(devs[0]).type
    assert abs(float(tot) - ref) <= 1e-4 * max(1.0, abs(ref))
