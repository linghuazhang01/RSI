"""WeightStore.norm() cache (efficiency, iter-1): the same value as float(weight(m).norm()), never stale (keyed by the
store's device and the shard file's identity). Tiny fake checkpoint from test_wedit; skipped without torch /
safetensors.

  python3 -I -m pytest -q lora_code/tests/test_norm_cache.py
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

MISSING = [m for m in ("torch", "safetensors") if importlib.util.find_spec(m) is None]
pytestmark = pytest.mark.skipif(bool(MISSING), reason=f"missing {MISSING}")


def _store(tmp_path, seed=0):
    from lora_code.primitives.weights import WeightStore
    from lora_code.tests.test_wedit import _write_ckpt
    return WeightStore(_write_ckpt(tmp_path / "m0", sharded=True, seed=seed))


def test_norm_cached_equals_uncached(tmp_path):
    st = _store(tmp_path)
    for m in st.modules():
        want = float(st.weight(m).norm())
        assert st.norm(m) == want
        assert st.norm(m) == want                     # served from the cache: bit-identical

    def boom(*a, **k):
        raise AssertionError("weight() read again")
    st.weight = boom                                  # a cached norm does not read the weight again
    assert [st.norm(m) for m in st.modules()]


def test_norm_recomputed_when_the_shard_changes(tmp_path):
    from lora_code.tests.test_wedit import _write_ckpt
    st = _store(tmp_path)
    m = "layers.0.mlp.down_proj"
    old = st.norm(m)
    _write_ckpt(tmp_path / "m0", sharded=True, seed=1)          # same shapes, other values, rewritten shards
    shard = tmp_path / "m0" / st.weight_map[st.key(m)]
    s = shard.stat()
    os.utime(shard, ns=(s.st_atime_ns, s.st_mtime_ns + 10_000_000))   # a distinct mtime even on coarse clocks
    with st._lru_lock:
        st._lru.clear()                               # the weight LRU is keyed by name only (unchanged behaviour)
    new = st.norm(m)
    assert new != old and new == float(st.weight(m).norm())


def test_norm_recomputed_for_another_device(tmp_path, monkeypatch):
    st = _store(tmp_path)
    m = "layers.0.mlp.up_proj"
    st.norm(m)
    calls = []
    real = st.weight
    st.device = "meta-test"                           # another device string: the cached entry does not match
    monkeypatch.setattr(st, "weight", lambda *a, **k: (calls.append(1), real(*a, device="cpu"))[1])
    st.norm(m)
    st.norm(m)
    assert calls == [1]                               # recomputed once for the new device, then cached


def test_overlay_store_norm_unchanged(tmp_path):
    """Paper B / FW-01 merge mode: OverlayStore keeps its own cache; untouched modules read the base store's."""
    import torch

    from lora_code.primitives.lora import LoRA
    from lora_code.primitives.weights import OverlayStore
    st = _store(tmp_path)
    m, other = "layers.0.mlp.down_proj", "layers.0.mlp.up_proj"
    out_f, in_f = st.shape(m)
    g = torch.Generator().manual_seed(0)
    lo = LoRA({m: (torch.randn(2, in_f, generator=g), torch.randn(out_f, 2, generator=g))})
    ov = OverlayStore(st, lo)
    A, B = lo.factors[m]
    assert ov.norm(m) == float((st.weight(m) + B.float() @ A.float()).norm())
    assert ov.norm(other) == st.norm(other) == float(st.weight(other).norm())
