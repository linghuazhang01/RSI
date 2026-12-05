"""LoRA / adapter-stack operators (METHOD_DESIGN §3.3). All return a NEW LoRA (inputs untouched).

scale, interpolate, combine, drop, truncate_rank, intruder_scale, relchange_prune,
orthogonalize, ties; plus intruder_scores() used by diagnostics and feedback.
Dense steps (relchange_prune, ties) run on the CPU (audit-02 #9) and take an optional should_stop() callback,
called before each module, that raises to abort (the caller's wall clock).
"""
from __future__ import annotations

import math

from .lora import LoRA


def segment_match(name: str, pat: str) -> bool:
    """Module selector (audit-02 #8): `pat` matches `name` exactly or as a run of whole dot-separated segments, so
    'layers.1' matches layers.1.* but not layers.10.*; 'mlp', 'down_proj', 'layers.40.' (trailing dot ignored) work."""
    if not isinstance(pat, str):
        raise TypeError(f"module selector must be a string, got {type(pat).__name__}")
    p = pat.strip(".")
    if not p:
        raise ValueError(f"empty module selector {pat!r}")
    return name == p or f".{p}." in f".{name}."


def _sel(lora: LoRA, modules):
    if modules is None:
        return set(lora.factors)
    if isinstance(modules, str):
        modules = [modules]
    out = set()
    for pat in modules:
        for m in lora.factors:
            if segment_match(m, pat):
                out.add(m)
    return out


def _finite(x, what: str) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite, got {x!r}")
    return v


def scale(lora: LoRA, s: float, modules=None) -> LoRA:
    """ΔW ← s·ΔW on the selected modules (all by default). `modules` entries are exact names or runs of whole
    dot-separated segments (e.g. 'mlp', 'layers.40'; 'layers.1' does not select layers.10)."""
    out = lora.copy()
    for m in _sel(out, modules):
        A, B = out.factors[m]
        out.factors[m] = (A, B * float(s))
    out.meta.setdefault("ops", []).append(["scale", s])
    return out


def _weights(loras, weights) -> list[float]:
    """One finite weight per LoRA (audit-02 #7: no silent zip truncation); default all 1."""
    loras = list(loras)
    if not loras:
        raise ValueError("give at least one LoRA")
    if weights is None:
        return [1.0] * len(loras)
    weights = list(weights)
    if len(weights) != len(loras):
        raise ValueError(f"{len(weights)} weights for {len(loras)} LoRAs: give one weight per LoRA")
    return [_finite(w, "weight") for w in weights]


def combine(loras, weights=None, cap: int | None = None) -> LoRA:
    """Σ_i w_i ΔW_i (ranks concatenated, then optionally re-compressed to ≤ cap). Weights may be negative (the
    signed update is re-factored exactly); their count must equal the number of LoRAs."""
    loras = list(loras)
    weights = _weights(loras, weights)
    out = LoRA(meta={"ops": [["combine", list(map(float, weights))]]})
    for lo, w in zip(loras, weights):
        for m, (A, B) in lo.factors.items():
            out.add(m, A.clone(), B * float(w))
    if cap is not None:
        out.recompress(cap)
    return out


def interpolate(a: LoRA, b: LoRA, lam: float, cap: int | None = None) -> LoRA:
    """(1−λ)·ΔW_a + λ·ΔW_b (checkpoint interpolation, or blending with a historical adapter)."""
    out = combine([a, b], [1.0 - float(lam), float(lam)], cap=cap)
    out.meta["ops"] = [["interpolate", lam]]
    return out


def drop(lora: LoRA, modules) -> LoRA:
    out = lora.copy()
    for m in _sel(out, modules):
        out.factors.pop(m)
    return out


def truncate_rank(lora: LoRA, k: int, modules=None) -> LoRA:
    """Keep the top-k singular directions of ΔW per module (PARA: cutting the tail is safe); k >= 0 (0 drops the
    selected modules)."""
    if int(k) != k or int(k) < 0:
        raise ValueError(f"truncate_rank: k must be an integer >= 0, got {k!r}")
    out = lora.copy()
    for m in _sel(out, modules):
        U, S, V = out.compact(m)
        out.set_from_svd(m, U, S, V, k=int(k), tol=1e-7)
    out.meta.setdefault("ops", []).append(["truncate_rank", k])
    return out


def intruder_scores(lora: LoRA, short: str, U0) -> tuple[list[float], list[float]]:
    """For each singular direction u_i of ΔW: max_j |<u_i, U0_j>| against the top-K left singular vectors
    of the base weight (high = aligned with W0's dominant subspace; low = 'intruder' direction).
    Returns (singular values of ΔW, alignment per direction)."""
    U, S, _ = lora.compact(short)
    if S.numel() == 0:
        return [], []
    align = (U.T @ U0.to(U.dtype)).abs().max(dim=1).values
    return S.tolist(), align.tolist()


def intruder_scale(lora: LoRA, store, lam: float = 0.5, eps: float = 0.3, k0: int = 32, modules=None) -> LoRA:
    """Scale the intruder directions of ΔW (alignment with W0's top-k0 left singular subspace < eps) by λ
    (Intruder-dimension paper: shrinking intruders reduces forgetting; shrinking aligned ones increases it).
    lam >= 0 (audit-02 #6: a negative factor gave sqrt of a negative singular value), eps >= 0 (> 1 selects every
    direction), k0 >= 1."""
    lam, eps = _finite(lam, "lam"), _finite(eps, "eps")
    if lam < 0:
        raise ValueError(f"intruder_scale: lam must be >= 0, got {lam}")
    if eps < 0:
        raise ValueError(f"intruder_scale: eps must be >= 0, got {eps}")
    if int(k0) < 1:
        raise ValueError(f"intruder_scale: k0 must be >= 1, got {k0}")
    out = lora.copy()
    n_scaled = 0
    for m in _sel(out, modules):
        U0, _, _ = store.svd(m, k0)
        U, S, V = out.compact(m)
        if S.numel() == 0:
            continue
        align = (U.T @ U0).abs().max(dim=1).values
        f = (align < eps).float() * (float(lam) - 1.0) + 1.0
        n_scaled += int((align < eps).sum())
        out.set_from_svd(m, U, S * f, V, tol=1e-7)
    out.meta.setdefault("ops", []).append(["intruder_scale", lam, eps, k0, n_scaled])
    return out


def _dense_refactor(out: LoRA, m: str, D, k: int) -> None:
    """Re-factor a dense CPU update D to its top-k singular directions (exact for small matrices, a seeded
    randomized SVD otherwise: weights._top_svd, local RNG)."""
    from .weights import _top_svd
    k = max(1, min(int(k), min(D.shape)))
    U, S, V = _top_svd(D, k, None)
    out.set_from_svd(m, U, S, V, tol=1e-7)


def relchange_prune(lora: LoRA, store, frac: float = 0.03, modules=None, device: str = "cpu",
                    should_stop=None) -> LoRA:
    """FAPM-style: zero the round(frac·n) entries of ΔW with the largest relative change |ΔW|/|W0| (per module; an
    exact count, audit-02 #9: a zero quantile threshold used to clear every nonzero entry), then re-factor the pruned
    dense ΔW back to the module's original rank (truncated SVD). 0 <= frac < 1. Runs on the CPU (audit-02 #9: the
    dense SVD was on the replica GPU, unbudgeted); `device` is ignored and kept for older callers."""
    import torch
    frac = _finite(frac, "frac")
    if not 0.0 <= frac < 1.0:
        raise ValueError(f"relchange_prune: frac must be in [0, 1), got {frac}")
    out = lora.copy()
    for m in sorted(_sel(out, modules)):
        if should_stop is not None:
            should_stop()
        r = out.rank(m)
        dW = out.delta(m).float().cpu()
        n_prune = int(round(dW.numel() * frac))
        if n_prune <= 0:
            continue
        W0 = store.weight(m, device="cpu").float()
        ratio = (dW.abs() / (W0.abs() + 1e-8)).flatten()
        idx = torch.topk(ratio, n_prune, sorted=False).indices
        dW = dW.flatten().clone()
        dW[idx] = 0.0
        _dense_refactor(out, m, dW.reshape(W0.shape), r)
    out.meta.setdefault("ops", []).append(["relchange_prune", frac])
    return out


def effective_left(lora: LoRA, m: str, tol: float = 1e-6):
    """Orthonormal basis [out, k] of the column space of the ACTUAL update B @ A of module m: its left singular
    vectors with σ > tol·σ_max (audit-02 #6: QR of B alone kept directions that A cancels and, for a rank-deficient
    B, arbitrary ones). k = 0 for a zero update."""
    U, S, _ = lora.compact(m)
    if S.numel() == 0 or float(S.max()) <= 0:
        return U[:, :0]
    return U[:, S > tol * float(S.max())]


def orthogonalize(lora: LoRA, others, modules=None) -> LoRA:
    """Project the output (column) space of ΔW off the column spaces of the given adapters' actual updates B A
    (effective left singular directions, rank-revealing; O-LoRA / TSV-style de-interference against the stack)."""
    import torch
    out = lora.copy()
    for m in _sel(out, modules):
        cols = [effective_left(o, m) for o in others if m in o.factors]
        cols = [c for c in cols if c.shape[1]]
        if not cols:
            continue
        C = torch.cat(cols, 1)
        if len(cols) > 1:                      # union of several bases: re-orthonormalise, drop ~0 directions
            Uc, Sc, _ = torch.linalg.svd(C, full_matrices=False)
            C = Uc[:, Sc > 1e-6 * float(Sc.max())]
        A, B = out.factors[m]
        C = C.to(B.dtype)
        out.factors[m] = (A, B - C @ (C.T @ B))
    out.meta.setdefault("ops", []).append(["orthogonalize", len(others)])
    return out


def ties(loras, weights=None, density: float = 0.2, cap: int = 64, device: str = "cpu", should_stop=None) -> LoRA:
    """TIES merge on the dense per-module updates (audit-02 #7: the variant implemented here). For each module:
    D_i = w_i · ΔW_i (signed weights; one weight per LoRA); trim each D_i to its k = max(1, round(density·numel))
    largest-|entry| positions (exact count); elect each entry's sign as sign(Σ_i trimmed D_i) (TIES 'total' mass
    election); merged = mean of the trimmed entries that agree with the elected sign (disjoint mean; no extra λ
    scaling); re-factor to rank ≤ cap (truncated SVD). This is PEFT's 'ties_svd' on dense deltas with
    majority_sign_method='total', not PEFT's plain 'ties', which merges the A and B factors separately.
    0 < density <= 1. Runs on the CPU (audit-02 #9); `device` is ignored."""
    import torch
    loras = list(loras)
    weights = _weights(loras, weights)
    density = _finite(density, "density")
    if not 0.0 < density <= 1.0:
        raise ValueError(f"ties: density must be in (0, 1], got {density}")
    out = LoRA(meta={"ops": [["ties", density, list(map(float, weights))]]})
    mods = sorted(set().union(*[set(lo.factors) for lo in loras]))
    for m in mods:
        if should_stop is not None:
            should_stop()
        ds = []
        for lo, w in zip(loras, weights):
            if m in lo.factors:
                d = (lo.delta(m).float().cpu() * float(w)).flatten()
                k = max(1, min(d.numel(), int(round(d.numel() * density))))
                t = torch.zeros_like(d)
                idx = torch.topk(d.abs(), k, sorted=False).indices
                t[idx] = d[idx]
                ds.append(t)
        D = torch.stack(ds)
        sign = torch.sign(D.sum(0))
        agree = (torch.sign(D) == sign) & (D != 0)
        merged = (D * agree).sum(0) / agree.sum(0).clamp_min(1)
        A0, B0 = next(lo.factors[m] for lo in loras if m in lo.factors)
        merged = merged.reshape(B0.shape[0], A0.shape[1])
        if not bool(merged.any()):
            continue
        _dense_refactor(out, m, merged, cap)
    return out
