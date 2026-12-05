"""audit-02 fixes of the editor's tool surface and primitives (FW-01 pre-GPU audit; ids in the test names / comments
refer to experiment_method/.../discussion/audit-02/decisions.md and audit-01/decisions.md). CPU only; needs torch +
safetensors (+ transformers for the tokenizer test).

  python3 -m pytest -q lora_code/tests/test_audit02_tools.py
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

MISSING = [m for m in ("torch", "safetensors") if importlib.util.find_spec(m) is None]
pytestmark = pytest.mark.skipif(bool(MISSING), reason=f"missing {MISSING}")

P = "model.language_model."
# a tiny checkpoint with packed groups (linear_attn in_proj_*; self_attn q/k/v; mlp gate/up) and narrow modules
SHAPES = {"layers.0.linear_attn.in_proj_qkv": (12, 16), "layers.0.linear_attn.in_proj_z": (8, 16),
          "layers.0.linear_attn.in_proj_b": (4, 16), "layers.0.linear_attn.in_proj_a": (4, 16),
          "layers.0.linear_attn.out_proj": (16, 8),
          "layers.1.self_attn.q_proj": (16, 16), "layers.1.self_attn.k_proj": (8, 16),
          "layers.1.self_attn.v_proj": (8, 16), "layers.1.self_attn.o_proj": (16, 16),
          "layers.1.mlp.gate_proj": (24, 16), "layers.1.mlp.up_proj": (24, 16), "layers.1.mlp.down_proj": (16, 24),
          "layers.10.mlp.down_proj": (16, 24)}


def _ckpt(d: Path) -> Path:
    import torch
    from safetensors.torch import save_file
    d.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    t = {P + m + ".weight": torch.randn(*s, generator=g).to(torch.bfloat16) for m, s in SHAPES.items()}
    save_file(t, str(d / "model.safetensors"), metadata={"format": "pt"})
    json.dump({"text_config": {"num_hidden_layers": 11}}, open(d / "config.json", "w"))
    return d


@pytest.fixture
def store(tmp_path):
    from lora_code.primitives.weights import WeightStore
    return WeightStore(_ckpt(tmp_path / "m0"))


def _lora(store, mods, r=3, s=0.01, seed=1):
    import torch
    from lora_code.primitives.lora import LoRA
    g = torch.Generator().manual_seed(seed)
    lo = LoRA()
    for m in mods:
        o, i = store.shape(m)
        lo.factors[m] = (torch.randn(r, i, generator=g) * s, torch.randn(o, r, generator=g) * s)
    return lo


def _mock_ws(tmp_path, cfg=None, budget=500.0, mode="scratch"):
    from lora_code.mock import MockStore
    from lora_code.primitives.train import TrainData
    from lora_code.tools import Workspace
    train = TrainData({f"t/{i}": {"messages": [{"role": "user", "content": "q"}], "target": "a", "source": "gold"}
                       for i in range(10)})
    c = {"lora": {"rank_cap": 64, "norm_cap_tau": 0.1}}
    c.update(cfg or {})
    ws = Workspace(mock=True, store=MockStore(), train=train, cfg=c, out_dir=tmp_path,
                   budget={"gpu_seconds": budget}, mode=mode)
    ws.build_api()
    return ws


# ============================================================================ #2 check_lora / served dtype
def test_fro_norm_stable_at_large_scale():
    """audit-02 #2 (Codex C03): the old tr((B^T B)(A A^T)) overflowed fp32 at a factor scale of ~1e10."""
    import torch
    from lora_code.primitives.lora import LoRA, lowrank_fro
    g = torch.Generator().manual_seed(0)
    A, B = torch.randn(4, 32, generator=g) * 1e10, torch.randn(16, 4, generator=g) * 1e10
    exact = float((B.double() @ A.double()).norm())
    assert math.isfinite(lowrank_fro(A, B)) and lowrank_fro(A, B) == pytest.approx(exact, rel=1e-6)
    assert LoRA({"layers.1.mlp.down_proj": (A, B)}).fro_norm("layers.1.mlp.down_proj") == pytest.approx(exact, rel=1e-6)
    assert math.isnan(lowrank_fro(torch.full((2, 3), float("inf")), torch.ones(4, 2)))
    assert lowrank_fro(torch.zeros(0, 3), torch.zeros(4, 0)) == 0.0


def test_check_lora_rejects_nonfinite_ratio_and_rank0(store):
    import torch
    from lora_code.primitives.lora import LoRA, check_lora
    m = "layers.1.mlp.down_proj"

    class NanNorm:
        prefix = store.prefix

        def __getattr__(self, k):
            return getattr(store, k)

        def norm(self, short):
            return float("nan")
    lo = _lora(store, [m])
    assert check_lora(lo, store, rank_cap=64, tau=10)[0]
    ok, rep = check_lora(lo, NanNorm(), rank_cap=64, tau=10)          # `rel > tau` used to let nan pass
    assert not ok and any("non-finite norm" in e for e in rep["errors"])
    o, i = store.shape(m)
    ok, rep = check_lora(LoRA({m: (torch.zeros(0, i), torch.zeros(o, 0))}), store, rank_cap=64, tau=10)
    assert not ok and any("rank 0" in e for e in rep["errors"])


def test_save_peft_served_dtype_recheck(store, tmp_path):
    import torch
    from lora_code.primitives.lora import LoRA, save_peft
    m = "layers.1.mlp.down_proj"
    o, i = store.shape(m)
    # finite in fp32, +inf after the BF16 cast
    huge = LoRA({m: (torch.full((1, i), 3.4e38), torch.ones(o, 1))})
    with pytest.raises(ValueError, match="non-finite"):
        save_peft(huge, tmp_path / "a", store)
    lo = _lora(store, [m], s=0.05)
    rel = lo.fro_norm(m) / store.norm(m)
    save_peft(lo, tmp_path / "b", store, tau=rel * 1.001)               # BF16 rounding inside the 1 % slack
    meta = json.loads((tmp_path / "b" / "lora_meta.json").read_text())
    assert meta["served_max_rel_norm"] == pytest.approx(rel, rel=1e-2) and meta["served_dtype"] == "bfloat16"
    with pytest.raises(ValueError, match="tau"):
        save_peft(lo, tmp_path / "c", store, tau=rel / 2)


# ============================================================================ #21 packed groups / rank tiers
def test_save_peft_completes_packed_groups_and_pads_rank(store, tmp_path):
    import torch
    from safetensors import safe_open
    from lora_code.primitives.lora import LoRA, load_peft, save_peft
    mods = ["layers.0.linear_attn.in_proj_qkv", "layers.1.self_attn.k_proj", "layers.1.mlp.down_proj"]
    lo = _lora(store, mods, r=3)
    p = save_peft(lo, tmp_path / "ad", store, dtype="float32")
    cfg = json.loads((p / "adapter_config.json").read_text())
    assert cfg["r"] == 8                                              # rank 3 -> the next vLLM tier
    assert set(cfg["target_modules"]) == {"in_proj_qkv", "in_proj_z", "q_proj", "k_proj", "v_proj", "down_proj"}
    meta = json.loads((p / "lora_meta.json").read_text())
    assert meta["zero_siblings"] == sorted(["layers.0.linear_attn.in_proj_z", "layers.1.self_attn.q_proj",
                                            "layers.1.self_attn.v_proj"])
    with safe_open(str(p / "adapter_model.safetensors"), "pt") as f:
        z = f.get_tensor(f"base_model.model.{P}layers.0.linear_attn.in_proj_z.lora_A.weight")
        assert tuple(z.shape) == (8, 16) and not z.any()
        assert "base_model.model.model.language_model.layers.1.mlp.gate_proj.lora_A.weight" not in f.keys()
    back, _ = load_peft(p)                                            # zero siblings are dropped on load
    assert set(back.modules()) == set(mods)
    for m in mods:
        assert torch.allclose(back.delta(m), lo.delta(m), atol=1e-6)
    big = LoRA({"layers.1.mlp.down_proj": (torch.zeros(600, 24), torch.zeros(16, 600))})
    with pytest.raises(ValueError, match="512"):
        save_peft(big, tmp_path / "big", store)
    # the empty adapter's placeholder module also gets its packed siblings
    p0 = save_peft(LoRA(), tmp_path / "empty", store, dtype="float32")
    first = store.modules()[0]
    from lora_code.primitives.lora import packed_siblings
    want = {first.split(".")[-1]} | {s.split(".")[-1] for s in packed_siblings(first)}
    assert set(json.loads((p0 / "adapter_config.json").read_text())["target_modules"]) == want


# ============================================================================ R2-6 economy SVD
def test_compact_economy_svd_narrow_module(store):
    """R2-6 (Codex round 2): a concatenated rank above one side's dim (rank 6 on a [4, 16] module) used to give
    singular-vector matrices whose column count differed from len(S), breaking the tolerance boolean index."""
    import torch
    from lora_code.primitives import ops
    from lora_code.primitives.lora import compose_cumulative
    m = "layers.0.linear_attn.in_proj_b"                              # out = 4
    lo = _lora(store, [m], r=6, s=0.1)
    U, S, V = lo.compact(m)
    assert U.shape == (4, 4) and S.shape == (4,) and V.shape == (16, 4)
    assert torch.allclose((U * S) @ V.T, lo.delta(m), atol=1e-6)
    t = ops.truncate_rank(lo, 3)
    assert t.rank(m) == 3
    c = compose_cumulative(_lora(store, [m], r=3, s=0.1, seed=2), lo, budget=2)
    assert c.rank(m) == 2
    re = lo.copy().recompress(cap=None)
    assert re.rank(m) == 4 and torch.allclose(re.delta(m), lo.delta(m), atol=1e-6)


def test_set_from_svd_signed_unsorted():
    """audit-02 #6: S may be signed / unsorted (intruder_scale with a factor, a hand-built triplet)."""
    import torch
    from lora_code.primitives.lora import LoRA
    g = torch.Generator().manual_seed(0)
    U, _ = torch.linalg.qr(torch.randn(8, 3, generator=g))
    V, _ = torch.linalg.qr(torch.randn(6, 3, generator=g))
    S = torch.tensor([-2.0, 5.0, 1.0])
    lo = LoRA()
    lo.set_from_svd("layers.1.mlp.down_proj", U, S, V)
    A, B = lo.factors["layers.1.mlp.down_proj"]
    assert torch.isfinite(A).all() and torch.isfinite(B).all()
    assert torch.allclose(B @ A, (U * S) @ V.T, atol=1e-6)
    lo.set_from_svd("layers.1.mlp.down_proj", U, S, V, k=1)          # top |sigma| = 5, not S[0] = -2
    assert torch.allclose(lo.delta("layers.1.mlp.down_proj"), 5.0 * torch.outer(U[:, 1], V[:, 1]), atol=1e-6)
    with pytest.raises(ValueError):
        lo.set_from_svd("layers.1.mlp.down_proj", U, S, V, k=-1)


# ============================================================================ #6 / #7 operators
def test_operator_argument_validation(store):
    import torch
    from lora_code.primitives import construct, ops
    from lora_code.primitives.lora import LoRA
    mods = ["layers.1.mlp.down_proj", "layers.1.self_attn.o_proj"]
    a, b = _lora(store, mods), _lora(store, mods, seed=2)
    with pytest.raises(ValueError, match="lam"):
        ops.intruder_scale(a, store, lam=-0.5, k0=4)
    with pytest.raises(ValueError, match="weights"):
        ops.combine([a, b], [1.0])                                    # no silent zip truncation
    with pytest.raises(ValueError, match="weights"):
        ops.ties([a, b], [1.0, 2.0, 3.0])
    for d in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="density"):
            ops.ties([a, b], density=d)
    with pytest.raises(ValueError):
        ops.truncate_rank(a, -1)
    c = ops.combine([a, b], [1.0, -0.5])                              # signed weights: finite, exact
    m = mods[0]
    assert torch.allclose(c.delta(m), a.delta(m) - 0.5 * b.delta(m), atol=1e-6)
    s = ops.intruder_scale(a, store, lam=0.0, eps=1.01, k0=4)
    for x in s.factors.values():
        assert torch.isfinite(x[0]).all() and torch.isfinite(x[1]).all()
    t = ops.ties([a, b], [1.0, -1.0], density=0.5, cap=8)
    for x in t.factors.values():
        assert torch.isfinite(x[0]).all() and torch.isfinite(x[1]).all()
    o, i = store.shape(m)
    with pytest.raises(ValueError, match="non-finite"):
        construct.from_direction(LoRA(), m, torch.randn(o), torch.full((i,), float("inf")), 1.0)
    with pytest.raises(ValueError):
        construct.from_direction(LoRA(), m, torch.zeros(o), torch.randn(i), 1.0)
    lo = LoRA()
    d, k = torch.randn(o) * 7, torch.randn(i)
    construct.from_direction(lo, m, d, k, 0.3)                        # direction unit-normalised, key as given
    assert torch.allclose(lo.delta(m) @ k, 0.3 * d / d.norm(), atol=1e-5)


def test_orthogonalize_uses_actual_update_space(store):
    """audit-02 #6: the other adapter's B spans {b1, b2} but its update B A = b1 a1^T (A's 2nd row is 0): only b1
    may be projected out (QR of B also removed b2)."""
    import torch
    from lora_code.primitives import ops
    from lora_code.primitives.lora import LoRA
    from lora_code.tools import _overlap
    m = "layers.1.mlp.down_proj"
    o, i = store.shape(m)
    g = torch.Generator().manual_seed(3)
    b1, b2, a1 = torch.randn(o, generator=g), torch.randn(o, generator=g), torch.randn(i, generator=g)
    other = LoRA({m: (torch.stack([a1, torch.zeros(i)]), torch.stack([b1, b2], 1))})
    lo = LoRA({m: (torch.randn(1, i, generator=g), b2[:, None].clone())})
    out = ops.orthogonalize(lo, [other])
    q = b1 / b1.norm()
    want = (torch.eye(o) - torch.outer(q, q)) @ lo.delta(m)
    assert torch.allclose(out.delta(m), want, atol=1e-5)
    assert float(out.delta(m).norm()) > 0.1 * float(lo.delta(m).norm())
    ov = _overlap(lo, [other])                                        # cos^2 between b2 and b1, not 1
    assert ov == pytest.approx(float((q @ (b2 / b2.norm())) ** 2), abs=1e-3)
    zero = LoRA({m: (torch.zeros(1, i), torch.zeros(o, 1))})
    assert torch.allclose(ops.orthogonalize(lo, [zero]).delta(m), lo.delta(m))


def test_relchange_prune_exact_count_and_cpu(store):
    """audit-02 #9: with most |dW| / |W0| ratios 0 the old quantile threshold was 0 and every nonzero entry was
    pruned; now exactly round(frac * n) entries are zeroed (on the CPU)."""
    import torch
    from lora_code.primitives import ops
    from lora_code.primitives.lora import LoRA
    m = "layers.1.mlp.down_proj"                                     # [16, 24], n = 384
    o, i = store.shape(m)
    A = torch.zeros(1, i)
    A[0, 0] = 1.0                                                     # dW nonzero only in column 0 (16 entries)
    lo = LoRA({m: (A, torch.linspace(0.1, 1.6, o)[:, None])})
    pr = ops.relchange_prune(lo, store, frac=0.01)                    # round(3.84) = 4 entries pruned
    d = pr.delta(m)
    assert int((d.abs() > 1e-6).sum()) == 12
    calls = []
    ops.relchange_prune(lo, store, frac=0.01, should_stop=lambda: calls.append(1))
    assert calls == [1]

    def stop():
        raise TimeoutError("wall clock")
    with pytest.raises(TimeoutError):
        ops.ties([lo, lo], should_stop=stop)
    with pytest.raises(ValueError):
        ops.relchange_prune(lo, store, frac=1.0)


def test_top_svd_leaves_global_rng_alone():
    """audit-02 #13: the randomized branch used torch.manual_seed(0) (process-global, raced by tool threads)."""
    import torch
    from lora_code.primitives.weights import _top_svd
    g = torch.Generator().manual_seed(5)
    Uw, _ = torch.linalg.qr(torch.randn(2200, 16, generator=g))
    Vw, _ = torch.linalg.qr(torch.randn(2100, 16, generator=g))
    sw = torch.logspace(2, 0, 16)                                       # a decaying spectrum + small noise
    w = (Uw * sw) @ Vw.T + 1e-3 * torch.randn(2200, 2100, generator=g)  # min dim > 2048 -> randomized branch
    torch.manual_seed(123)
    before = torch.get_rng_state().clone()
    U, S, V = _top_svd(w, 8, None)
    assert torch.equal(torch.get_rng_state(), before)
    U2, S2, V2 = _top_svd(w, 8, None)
    assert torch.equal(S, S2) and U.shape == (2200, 8) and V.shape == (2100, 8)
    assert torch.allclose(S, torch.linalg.svdvals(w)[:8], rtol=2e-2)


# ============================================================================ #8 selectors
def test_module_selector_segment_boundaries(tmp_path, store):
    from lora_code.primitives import ops
    assert ops.segment_match("layers.1.mlp.down_proj", "layers.1")
    assert not ops.segment_match("layers.10.mlp.down_proj", "layers.1")
    assert ops.segment_match("layers.10.mlp.down_proj", "layers.10.")
    assert ops.segment_match("layers.1.mlp.down_proj", "mlp") and not ops.segment_match("layers.1.mlp.down_proj", "ml")
    lo = _lora(store, ["layers.1.mlp.down_proj", "layers.10.mlp.down_proj"])
    s = ops.scale(lo, 0.0, modules="layers.1")
    assert float(s.delta("layers.1.mlp.down_proj").norm()) == 0
    assert float(s.delta("layers.10.mlp.down_proj").norm()) > 0
    ws = _mock_ws(tmp_path)
    picked = ws._mods("layers.1")
    assert picked and all(m.startswith("layers.1.") for m in picked)
    with pytest.raises(KeyError, match="no module matches"):
        ws._mods("layer.1")
    h = ws.api.call("new_lora", {})["lora"]
    for tool, kw in (("scale", {"s": 0.5}), ("truncate_rank", {"k": 2}), ("intruder_scale", {}),
                     ("relchange_prune", {})):
        with pytest.raises(KeyError):
            ws.api.call(tool, {"lora": h, "modules": ["nonsense.module"], **kw})


def test_tool_argument_validation_mock(tmp_path):
    ws = _mock_ws(tmp_path)
    a = ws.api.call("new_lora", {})["lora"]
    b = ws.api.call("new_lora", {})["lora"]
    for tool, kw, msg in (("combine", {"loras": [a, b], "weights": [1.0]}, "weights"),
                          ("ties", {"loras": [a, b], "weights": [1.0, 1.0, 1.0]}, "weights"),
                          ("ties", {"loras": [a, b], "density": 0.0}, "density"),
                          ("ties", {"loras": [a, b], "density": 2.0}, "density"),
                          ("truncate_rank", {"lora": a, "k": -1}, "k must"),
                          ("intruder_scale", {"lora": a, "lam": -1.0}, "lam")):
        with pytest.raises(ValueError, match=msg):
            ws.api.call(tool, kw)
    s = ws.api.call("svd", {"module": "layers.3.mlp.down_proj", "k": 4})["handle"]
    with pytest.raises(ValueError, match="u<i>"):                    # audit-01 #21: only u / v
        ws.api.call("rank1", {"lora": a, "module": "layers.3.mlp.down_proj", "u": f"{s}.x0", "v": f"{s}.v0", "s": 1})
    with pytest.raises(ValueError, match=r"0\.\.3"):
        ws.api.call("rank1", {"lora": a, "module": "layers.3.mlp.down_proj", "u": f"{s}.u9", "v": f"{s}.v0", "s": 1})
    with pytest.raises(ValueError, match="REFS"):                    # raw nested list into tensor_compute
        ws.api.call("tensor_compute", {"code": "result = 1", "tensors": [], "vectors": [[1.0, 2.0]]})


# ============================================================================ #5 inspect keys
def _doc_keys(doc: str) -> set:
    inner = doc.split("->", 1)[1].split("{", 1)[1].split("}", 1)[0]
    return {k.strip() for k in inner.split(",")}


def test_inspect_doc_keys_match_result(tmp_path, store):
    from lora_code.primitives.train import TrainData
    from lora_code.tools import TOOL_DOCS, Workspace
    keys = _doc_keys(TOOL_DOCS["inspect"])
    assert keys == {"modules", "max_rank", "check_ok", "check_errors", "top_rel_norm", "total_rel_norm",
                    "intruder_mean"}
    ws = _mock_ws(tmp_path / "mock")
    assert keys <= set(ws.api.call("inspect", {"lora": ws.api.call("new_lora", {})["lora"]}))
    train = TrainData({"t/0": {"messages": [{"role": "user", "content": "q"}], "target": "a", "source": "gold"}})
    real = Workspace(mock=False, store=store, train=train, cfg={"lora": {"rank_cap": 64, "norm_cap_tau": 10}},
                     out_dir=tmp_path / "real", budget={"gpu_seconds": 10})
    empty = real.report(real._empty())
    assert keys <= set(empty) and empty["intruder_mean"] is None
    mods = sorted(SHAPES)                                             # 13 modules > 8 shown rows
    lo = _lora(store, mods, r=2, s=0.01)
    calls = []
    orig = store.svd
    store.svd = lambda m, k: (calls.append(m), orig(m, k))[1]
    rep = real.report(lo, max_intruder_modules=12)
    assert keys <= set(rep) and len(rep["top_rel_norm"]) == 8 and isinstance(rep["intruder_mean"], float)
    assert len(set(calls)) == 12                                     # was capped at the 8 shown rows
    assert {"module", "rank", "rel_norm", "norm"} <= set(rep["top_rel_norm"][0])


# ============================================================================ #3 acts masking / tokenizer
class _Tok:
    chat_template = None
    pad_token_id = 7
    eos_token_id = 7

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [1 + (ord(c) % 20) for c in s]}


def _tiny_hf(tmp_path):
    import torch
    from lora_code.primitives.train import HFModel

    class Store:
        def full_name(self, short):
            return short.replace(".", "_")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.emb = torch.nn.Embedding(32, 6)
            self.emb.weight.data = torch.randn(32, 6, generator=g)
            self.layers_0_mlp_down_proj = torch.nn.Linear(6, 5, bias=False)
            self.layers_0_mlp_down_proj.weight.data = torch.randn(5, 6, generator=g)

        def forward(self, input_ids=None, attention_mask=None):
            # causal running mean over positions: right padding never changes a valid position's output
            h = self.emb(input_ids)
            h = torch.cumsum(h, 1) / torch.arange(1, h.shape[1] + 1)[None, :, None]
            return self.layers_0_mlp_down_proj(h)
    hf = HFModel(tmp_path, Store(), device="cpu", dtype="float32", max_len=4096)
    hf._model, hf._tok = Tiny(), _Tok()
    return hf


def test_acts_masks_padding(tmp_path):
    """audit-02 #3 / audit-01 #29: statistics over attention-mask tokens only; batching (padding) must not change
    them; per-text truncation at 1,024 tokens; k <= 0 raises."""
    import torch
    from lora_code.primitives import lora as L
    hf = _tiny_hf(tmp_path)
    m = "layers.0.mlp.down_proj"
    texts = ["ab", "abcdefghij" * 3, "xyz"]
    batched = hf.acts(texts, [m], k=2, batch_size=4)[m]
    single = [hf.acts([t], [m], k=2, batch_size=1)[m] for t in texts]
    n = sum(s["tokens"] for s in single)
    assert batched["tokens"] == n == 2 + 30 + 3
    want_in = sum(s["in_mean"] * s["tokens"] for s in single) / n
    assert torch.allclose(batched["in_mean"], want_in, atol=1e-5)
    assert batched["in_norm"] == pytest.approx(sum(s["in_norm"] * s["tokens"] for s in single) / n, rel=1e-5)
    assert hf.acts(["a" * 3000], [m], k=1)[m]["tokens"] == 1024      # per-text truncation (audit-01 #19)
    with pytest.raises(ValueError):
        hf.acts(texts, [m], k=0)
    lo = L.LoRA({m: (torch.randn(2, 6), torch.randn(5, 2))})
    rb = hf.act_ratio(texts, lo, batch_size=4)[m]
    rs = [hf.act_ratio([t], lo, batch_size=1)[m] for t in texts]
    assert rb == pytest.approx(sum(r * s["tokens"] for r, s in zip(rs, single)) / n, rel=1e-5)
    with pytest.raises(ValueError):
        hf.acts(["", ""], [m])


@pytest.mark.skipif(importlib.util.find_spec("transformers") is None, reason="needs transformers")
def test_tokenizer_failure_raises_on_real_runs(tmp_path):
    from lora_code.primitives.train import HFModel, _ByteTokenizer
    d = tmp_path / "m"
    d.mkdir()
    json.dump({"model_type": "gpt2", "vocab_size": 100}, open(d / "config.json", "w"))
    with pytest.raises(RuntimeError, match="tokenizer"):
        HFModel(d, None, device="cpu").tokenizer
    assert isinstance(HFModel(d, None, device="cpu", allow_byte_tokenizer=True).tokenizer, _ByteTokenizer)


# ============================================================================ #10 GPU ledgers
def test_isolated_sessions_have_their_own_build_budget(tmp_path):
    from rsicore.sandbox import BudgetExceeded
    ws = _mock_ws(tmp_path, cfg={"fw01": {"sessions_only": True}}, budget=10.0)
    for sess in ("g00_t0_s00", "g00_t1_s00"):
        ws.begin_program(sess, timeout_s=600)
        n = 0
        with pytest.raises(BudgetExceeded):
            for _ in range(20):
                ws.api.call("acts", {"module": "layers.3.mlp.down_proj"})
                n += 1
        assert n == 4                                                 # 2.5 s each, 10 s per session
        b = ws.api.call("budget", {})
        assert b["left"]["gpu_seconds"] == 0 and b["program_seconds_left"] > 500
        ws.end_program(sess)
        rec = ws.session_record(sess)
        assert rec["build_gpu_s"] == pytest.approx(10.0) and rec["budget_exhausted"] and rec["build_gpu_budget"] == 10
    assert ws.api.spent.get("gpu_seconds", 0.0) == 0.0               # the shared ledger is not used
    assert ws.budget_status() == {"gpu_seconds_left": 10.0, "gpu_seconds": 10.0, "per_session": True}


def test_gpu_charged_on_failure_and_reserved_while_running(tmp_path):
    ws = _mock_ws(tmp_path, budget=100.0)
    ws.begin_program("g00_t0_s00", timeout_s=600)

    def boom():
        raise RuntimeError("tool crashed")
    with pytest.raises(RuntimeError):
        ws._gpu(boom, est_seconds=7.0)
    assert ws.api.spent["gpu_seconds"] == pytest.approx(7.0)         # charged in finally (audit-02 #10)
    seen = []

    def inner():
        seen.append(ws._gpu_left())                                   # another call would see the reservation
        return 1
    ws._gpu(inner, est_seconds=1.0)
    assert seen[0] <= 1e-6 and ws.api.spent["gpu_seconds"] == pytest.approx(8.0)
    assert ws._gpu_left() == pytest.approx(92.0)
    ws.end_program("g00_t0_s00")


def test_budget_tool_in_exploration_has_program_seconds_left(tmp_path):
    ws = _mock_ws(tmp_path)
    api, cleanup = ws.explore_api("g00_t0_s00~x01_0", gpu_tools=True, gpu_seconds=10)
    try:
        b = api.call("budget", {})
        assert "program_seconds_left" in b and "explore_gpu_seconds_left" in b       # agy T-M2
        assert set(b) >= {"spent", "left", "program_seconds_left"}
    finally:
        cleanup()


def test_budget_exhaustion_is_a_candidate_outcome(tmp_path):
    from lora_code.tools import BUDGET_EXHAUSTED, program_build
    ws = _mock_ws(tmp_path, cfg={"fw01": {"sessions_only": True}}, budget=5.0)
    prog = "def main(api):\n    while True:\n        api.acts(module='layers.3.mlp.down_proj')\n"
    art, err = program_build(ws, prog, "g00_t0_s00", timeout_s=60, mem_gb=4, workdir=tmp_path / "w")
    assert art is None and err.startswith(BUDGET_EXHAUSTED) and "program failed" in err
    rec = json.loads((tmp_path / "budget_sessions" / "g00_t0_s00.json").read_text())
    assert rec["budget_exhausted"] and rec["build_gpu_s"] == pytest.approx(5.0) and rec["isolated"]
    ok = ("def main(api):\n    try:\n        while True:\n            api.acts(module='layers.3.mlp.down_proj')\n"
          "    except api.BudgetExceeded:\n        pass\n    return {'lora': api.new_lora()['lora']}\n")
    art, err = program_build(ws, ok, "g00_t1_s00", timeout_s=60, mem_gb=4, workdir=tmp_path / "w1")
    assert err is None and art["budget_exhausted"] and art["build_gpu_s"] == pytest.approx(5.0)
    assert art["explore_gpu_s"] == 0.0


# ============================================================================ #12 attempts / saved objects
def test_saved_area_cleared_per_attempt_and_no_meta_collision(tmp_path):
    ws = _mock_ws(tmp_path)
    ws.begin_program("g00_t0_s00", timeout_s=60)
    h = ws.api.call("new_lora", {})["lora"]
    ws.api.call("save_edit", {"handle": h, "name": "a"})
    with pytest.raises(ValueError, match="meta"):
        ws.api.call("save_edit", {"handle": h, "name": "a.meta"})
    assert [x["name"] for x in ws.api.call("list_edits", {})] == ["a"]
    ws.end_program("g00_t0_s00")
    ws.begin_attempt("g00_t0_s00")
    assert not (tmp_path / "saved" / "g00_t0_s00").exists()
    ws.begin_program("g00_t0_s00", timeout_s=60)
    with pytest.raises(KeyError):
        ws.api.call("load_edit", {"name": "a"})
    ws.end_program("g00_t0_s00")


# ============================================================================ audit-01 #18 / #22 chat tools
def _editor_cfg(**ed):
    return {"editor": {"tool_rounds": 4, "history_tool": False, "explore": {"gpu_tools": True, "gpu_seconds": 600},
                       **ed}}


def test_run_python_doc_is_consistent(tmp_path):
    from lora_code.tools import editor_chat_tools, explore_doc
    ws = _mock_ws(tmp_path, cfg=_editor_cfg())
    doc = explore_doc(ws, gpu_tools=True, gpu_seconds=600)
    assert "NOT available" not in doc and "Nothing persists" not in doc and "Nothing carries" not in doc
    assert "separate exploration budget" in doc and "save_edit" in doc and "freed after each call" in doc
    doc2 = explore_doc(ws, gpu_tools=False)
    assert "No tool here spends a budget" in doc2 and "api.acts" in doc2
    ws_p = _mock_ws(tmp_path / "p", cfg=_editor_cfg(explore={"persistent": True}))
    assert "persist across your run_python calls" in explore_doc(ws_p) and "freed after each call" not in \
        explore_doc(ws_p)
    ws_i = _mock_ws(tmp_path / "i", cfg={**_editor_cfg(), "fw01": {"sessions_only": True}})
    assert "read_record" not in editor_chat_tools(ws_i, ws_i.cfg).names()            # audit-01 #22
    assert "read_record" in editor_chat_tools(ws, ws.cfg).names()


# ============================================================================ #11 sandbox
def test_network_namespace_required_on_linux(monkeypatch):
    from rsicore import sandbox
    monkeypatch.setattr(sandbox, "_probe_network_prefix", lambda: ([], "none (test)"))
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.delenv(sandbox.ALLOW_NO_NETNS_ENV, raising=False)
    with pytest.raises(RuntimeError, match="network namespace"):
        sandbox._network_prefix()
    monkeypatch.setenv(sandbox.ALLOW_NO_NETNS_ENV, "1")
    assert sandbox._network_prefix() == ([], "none (test)")


def test_self_check_reports_and_never_raises(tmp_path, monkeypatch):
    from rsicore import sandbox
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"x")
    r = sandbox.self_check(mem_gb=8, base_model_dir=base, timeout_s=120)
    for k in ("ok", "platform", "errors", "network_isolation", "netns_active", "network_isolated",
              "rlimit_as_applied", "rlimit_as", "mem_gb", "torch_ok", "torch_version", "torch_seconds",
              "torch_error", "base_model_dir", "base_model_writable_from_child", "writable_paths", "child_ok",
              "child_error", "seconds"):
        assert k in r, k
    assert r["child_ok"] and r["torch_ok"], r
    assert r["base_model_writable_from_child"] is True and not r["ok"]   # a writable temp dir is reported
    monkeypatch.setattr(sandbox, "run_program", lambda *a, **k: (_ for _ in ()).throw(OSError("no fork")))
    r2 = sandbox.self_check(mem_gb=8)
    assert not r2["ok"] and any("no fork" in e for e in r2["errors"])


def test_tensor_compute_child_gets_no_shard_access(tmp_path, monkeypatch):
    """audit-02 #11: the real path materialises the requested tensors into in.safetensors; the child is given no
    read access to the shard files."""
    from lora_code.primitives.weights import WeightStore
    from lora_code.primitives.train import TrainData
    from lora_code.tools import Workspace
    import rsicore.sandbox as sb
    store = WeightStore(_ckpt(tmp_path / "m0"))
    train = TrainData({"t/0": {"messages": [{"role": "user", "content": "q"}], "target": "a", "source": "gold"}})
    ws = Workspace(mock=False, store=store, train=train, cfg={"lora": {"rank_cap": 64, "norm_cap_tau": 0.1}},
                   out_dir=tmp_path / "ws", budget={"gpu_seconds": 10})
    ws.build_api()
    seen = {}
    real = sb.run_program

    def spy(code, api, **kw):
        seen.update(kw)
        return real(code, api, **kw)
    monkeypatch.setattr(sb, "run_program", spy)
    m = "layers.1.mlp.down_proj"
    r = ws.api.call("tensor_compute", {"code": f"result = float(T[{m!r}].norm())", "tensors": [m]})
    assert list(seen["extra_allow_read"]) == []
    assert r["json"] == pytest.approx(float(store.weight(m).norm()), rel=1e-5)
