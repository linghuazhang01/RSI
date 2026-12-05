"""Blind fixed-code allocators for Paper A's baselines (2026-12-03): a damage proxy per (group, bits, group size) and
an exact multiple-choice knapsack over the packed units, both written without reading the run's notes.

Proxies (damage of quantizing ONE group alone; GPTQ):
  hessian       measured Hessian-weighted output error at that exact (bits, group size) (extra/tables/hessian_full.json;
                g128-only rows of prep/diagnostics/hessian_table.json scaled by group-size factors when gs_factor given)
  profile       profile table's whole-model DeltaKL (RTN, g128), times the measured Hessian ratio
                herr(key, bits, gs) / herr(key, bits, 128) for the other group sizes
  hessian_norm  hessian, rescaled per group to the profile's whole-model KL units: herr * dkl(key, 4) / herr(key, 4, 128)
Knapsack: dynamic program over units (a group key, or the tied pair of the packed format) at byte resolution
res_mib, upgrade sizes rounded UP per unit, so the DP's answer always fits; then a repair at exact bytes spends what
the rounding left (2026-12-04, below); then checked with sizes.config_bytes.

2026-12-04 fix: the rounding alone made the budget unreachable whenever it is met by upgrading every unit (W4: the
budget is uniform W4 g128 = Q_0's bytes, and Q_0 is "every unit one level above 3 bit"): a few hundred units each
charged up to one res_mib too much, so every allocator config came out 34-222 MiB under budget and even the {3,4}-bit
g128 cell could not return Q_0 (experiment_method/paper-a__FW-01-selfquant/iterations/iter-01/run_report.md). Now the
DP runs at 1/16 MiB and is followed by a greedy repair at exact bytes: while some single unit can move to a
lower-damage option that fits in the exact remaining bytes, take the move with the largest damage drop per byte.
The result is never worse in the proxy than the DP's answer and leaves no single affordable improving move.
"""
from __future__ import annotations

import math

import numpy as np

from edit_code.allocation import _units
from edit_code.quant import schema, sizes

PILOT_GS_FACTOR = {128: 1.0, 64: 0.8, 32: 0.65}       # configs/base.yaml solver.group_size_factor ("[pilot]", human)


def herr_lookup(rows: list[dict], quantizer: str = "gptq") -> dict:
    """(key, bits, gs) -> herr_per_token for the rows of one quantizer."""
    return {(r["key"], int(r["bits"]), int(r.get("group_size") or 128)): float(r["herr_per_token"])
            for r in rows if r.get("quantizer", quantizer) == quantizer}


def profile_lookup(rows: list[dict]) -> dict:
    """(key, bits) -> profile dkl_mean."""
    return {(r["key"], int(r["bits"])): float(r["dkl_mean"]) for r in rows}


def make_damage(proxy: str, herr: dict, prof: dict | None = None, gs_factor: dict | None = None):
    """damage(key, bits, gs) -> float or None (unknown). bits 16 -> 0. gs_factor: scale g128 values by
    factor[gs] / factor[128] instead of using measured values for other group sizes (the human-factor variants)."""
    def h(key, b, g):
        if gs_factor is not None:
            v = herr.get((key, b, 128))
            return None if v is None else v * gs_factor.get(g, 1.0) / gs_factor.get(128, 1.0)
        return herr.get((key, b, g))

    def dmg(key, b, g):
        if b >= 16:
            return 0.0
        if proxy == "hessian":
            return h(key, b, g)
        if proxy == "profile":
            p = (prof or {}).get((key, b))
            if p is None:
                return None
            if g == 128:
                return p
            num, den = h(key, b, g), h(key, b, 128)
            return None if (num is None or not den) else p * num / den
        if proxy == "hessian_norm":
            v, p4, h4 = h(key, b, g), (prof or {}).get((key, 4)), h(key, 4, 128)
            return None if (v is None or p4 is None or not h4) else v * p4 / h4
        raise ValueError(f"unknown proxy {proxy!r}")
    return dmg


BUDGET_TOL_GIB = 1e-9          # the same tolerance as the final check below and Problem.build's budget check


def repair_exact(unit_exact: list[list[tuple]], chosen: list[int], slack_bytes: float) -> tuple[list[int], float]:
    """Greedy repair at exact bytes (2026-12-04). unit_exact[i] = [(bytes, damage, setting), ...] of unit i,
    chosen[i] = index of its current option, slack_bytes = exact bytes still free under the budget. Repeatedly moves
    one unit to a lower-damage option that fits the slack, best damage drop per byte first (a move that also saves
    bytes goes first), until no such move exists. Returns (chosen, slack left)."""
    chosen = list(chosen)
    while True:
        best = None
        for i, opts in enumerate(unit_exact):
            nb0, d0, _ = opts[chosen[i]]
            for j, (nb, d, _) in enumerate(opts):
                gain, extra = d0 - d, nb - nb0
                if gain <= 0 or extra > slack_bytes:
                    continue
                score = math.inf if extra <= 0 else gain / extra
                if best is None or score > best[0]:
                    best = (score, i, j, extra)
        if best is None:
            return chosen, slack_bytes
        _, i, j, extra = best
        chosen[i] = j
        slack_bytes -= extra


def allocate(spec, space: dict, budget_gib: float, damage, *, bits: list[int], group_sizes: list[int],
             quantizer: str = "gptq", fixed: dict | None = None, res_mib: float = 1 / 16, note: str = "") -> dict:
    """Multiple-choice knapsack: minimise sum of unit damages s.t. packed bytes <= budget (DP at res_mib, then the
    exact-byte repair). fixed: {key: setting} kept as given (its tied partner gets the same). Returns an editor-style
    config."""
    packed = bool(space.get("packed"))
    groups = spec.groups()
    units = _units(spec, packed)
    fixed = dict(fixed or {})
    for u in units:                                  # a fixed key fixes its tied partner too
        hit = [k for k in u if k in fixed]
        for k in u:
            if hit and k not in fixed:
                fixed[k] = dict(fixed[hit[0]])
    base = sizes.precision_bytes(spec.embed, "bf16") + \
        (sizes.precision_bytes(spec.lm_head, "bf16") if spec.lm_head is not None else 0) + spec.other_bytes
    res = res_mib * 2 ** 20
    opts = [(16, 0)] if 16 in bits else []
    opts += [(b, g) for b in bits if b < 16 for g in group_sizes]
    fixed_bytes = 0.0
    used_fixed = 0.0
    cand_units, unit_opts, unit_exact = [], [], []
    for u in units:
        mods = [m for k in u for m in groups[k]]
        if u[0] in fixed:
            fixed_bytes += sum(sizes.modules_bytes(groups[k], fixed[k], spec.weight_dtype_bytes) for k in u)
            continue
        pts = []
        for b, g in opts:
            s = {"bits": 16} if b >= 16 else {"bits": b, "group_size": g, "quantizer": quantizer}
            if b < 16 and packed and schema.setting_packable(mods, s):
                continue
            ds = [damage(k, b, g) for k in u]
            if any(d is None for d in ds):
                continue
            nbytes = sizes.modules_bytes(mods, s if b < 16 else {"bits": 16}, spec.weight_dtype_bytes)
            pts.append((nbytes, float(sum(ds)), s))
        if not pts:
            raise ValueError(f"allocate: no measured, allowed setting for {', '.join(u)}")
        # weights = bytes ABOVE the unit's cheapest option, rounded up: the all-cheapest config is exact (it fits a
        # budget it meets exactly, e.g. W3 = uniform 3 bit), only the upgrades carry the rounding
        wmin = min(p[0] for p in pts)
        used_fixed += wmin
        cand_units.append(u)
        unit_exact.append(pts)
        unit_opts.append([(int(math.ceil((nb - wmin) / res - 1e-9)), d, s) for nb, d, s in pts])
    used_fixed += fixed_bytes
    cap = int(math.floor((budget_gib * 2 ** 30 - base - used_fixed) / res + 1e-6))
    if cap < 0:
        raise ValueError("allocate: infeasible (the fixed groups and the cheapest options exceed the budget)")
    INF = float("inf")
    dp = np.full(cap + 1, INF)
    dp[0] = 0.0
    picks = []
    for pts in unit_opts:                           # dp over capacity: min damage with exactly c bins used
        new = np.full(cap + 1, INF)
        arg = np.full(cap + 1, -1, dtype=np.int8)       # at most 13 options per unit
        for j, (w, d, _) in enumerate(pts):
            if w > cap:
                continue
            cand = np.full(cap + 1, INF)
            cand[w:] = dp[:cap + 1 - w] + d
            better = cand < new
            new[better] = cand[better]
            arg[better] = j
        dp = new
        picks.append(arg)
    c = int(np.argmin(dp))
    if not math.isfinite(dp[c]):
        raise ValueError("allocate: infeasible (cheapest options exceed the budget)")
    dp_damage = float(dp[c])
    chosen = [0] * len(cand_units)
    for i in range(len(cand_units) - 1, -1, -1):
        j = int(picks[i][c])
        chosen[i] = j
        c -= unit_opts[i][j][0]
    # 2026-12-04: spend, at exact bytes, what the per-unit rounding left unused
    used = base + fixed_bytes + sum(unit_exact[i][j][0] for i, j in enumerate(chosen))
    dp_chosen = list(chosen)
    chosen, _ = repair_exact(unit_exact, chosen, budget_gib * 2 ** 30 - used + 0.5)
    moves = sum(a != b for a, b in zip(dp_chosen, chosen))
    best = sum(unit_exact[i][j][1] for i, j in enumerate(chosen))
    groups_cfg = {k: dict(v) for k, v in fixed.items()}
    for i, u in enumerate(cand_units):
        for k in u:
            groups_cfg[k] = dict(unit_exact[i][chosen[i]][2])
    from collections import Counter
    common = Counter(tuple(sorted(s.items())) for s in groups_cfg.values() if s.get("bits", 16) < 16)
    default = dict(common.most_common(1)[0][0]) if common else {"bits": 16}
    cfg = {"default": default, "groups": {k: s for k, s in groups_cfg.items() if s != default},
           "embed": "bf16", "lm_head": "bf16"}
    norm = schema.normalize(cfg, spec, space)
    gib = sizes.config_bytes(norm, spec)["gib"]
    if gib > budget_gib + BUDGET_TOL_GIB:
        raise ValueError(f"allocate: {gib:.4f} GiB > budget {budget_gib:.4f} (rounding bug)")
    cfg["note"] = (f"{note} knapsack (DP at {res_mib:g} MiB, damage {dp_damage:.6g}; exact-byte repair: {moves} "
                   f"unit(s) moved): {gib:.4f} GiB of {budget_gib:.4f}; predicted damage {best:.6g}").strip()
    return cfg


def depth_rule(spec, space: dict, budget_gib: float, sens: dict, k: int, quantizer: str = "gptq") -> dict:
    """B3, a two-line human rule: MLP groups (gate_up, down) of the first k layers at 3 bit g128, everything else 4 bit
    g128; then the remaining bytes move units to g64 and then g32 in decreasing profile sensitivity (dkl at 4 bit).
    (2026-12-05) the fill is mask_rule's; the result is unchanged."""
    three = {x for u in _units(spec, bool(space.get("packed"))) for x in u
             if int(u[0].split(".", 1)[0]) < k and all(y.split(".", 1)[1] in ("gate_up", "down") for y in u)}
    return mask_rule(spec, space, budget_gib, sens, three, quantizer=quantizer,
                     note=f"depth rule k={k}: 3-bit MLP in layers < {k}, then g64 / g32 by profile sensitivity",
                     what=f"depth rule k={k}")


def mask_rule(spec, space: dict, budget_gib: float, sens: dict, three, quantizer: str = "gptq",
              note: str | None = None, what: str = "mask rule") -> dict:
    """(2026-12-05, F8) B3's fill on a given 3-bit set: every unit whose group keys are all in `three` at 3 bit g128,
    everything else 4 bit g128; then the remaining bytes move the 4-bit units to g64 and then g32 in decreasing profile
    sensitivity (sens: group key -> dkl at 4 bit). depth_rule(k) is mask_rule on the MLP groups of layers < k. Used by
    make_blind.py diag-mask (the mask-swap diagnostic)."""
    three = set(three)
    packed = bool(space.get("packed"))
    groups = spec.groups()
    units = _units(spec, packed)
    st = {}
    for u in units:
        st[u] = {"bits": 3 if all(x in three for x in u) else 4, "group_size": 128, "quantizer": quantizer}

    def total():
        base = sizes.precision_bytes(spec.embed, "bf16") + \
            (sizes.precision_bytes(spec.lm_head, "bf16") if spec.lm_head is not None else 0) + spec.other_bytes
        return base + sum(sizes.modules_bytes([m for x in u for m in groups[x]], s, spec.weight_dtype_bytes)
                          for u, s in st.items())
    budget = budget_gib * 2 ** 30
    order = sorted((u for u in units if st[u]["bits"] == 4), key=lambda u: -sum(sens.get(x, 0.0) for x in u))
    for g in (64, 32):
        for u in order:
            old = st[u]
            s = dict(old, group_size=g)
            mods = [m for x in u for m in groups[x]]
            if packed and schema.setting_packable(mods, s):
                continue
            st[u] = s
            if total() > budget:
                st[u] = old
    cfg = {"default": {"bits": 4, "group_size": 128, "quantizer": quantizer},
           "groups": {x: dict(s) for u, s in st.items() for x in u
                      if s != {"bits": 4, "group_size": 128, "quantizer": quantizer}},
           "embed": "bf16", "lm_head": "bf16",
           "note": note or f"{what}: {len(three)} group(s) at 3 bit g128, then g64 / g32 by profile sensitivity"}
    norm = schema.normalize(cfg, spec, space)
    if sizes.config_bytes(norm, spec)["gib"] > budget_gib + 1e-9:
        raise ValueError(f"{what} does not fit the budget")
    return cfg
