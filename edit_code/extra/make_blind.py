"""Configs of the blind fixed-code baselines B1-B4, the tuned grid B4(c) and the distilled recipe (2026-12-03), from the
run's spec, budget, profile table, g128 Hessian table and the full measured table (full_table.py). CPU only.

    python -I edit_code/extra/make_blind.py build --run-dir experiment_records/<run>
        -> <run>/extra/configs/blind/*.json, <run>/extra/configs/b4c_grid/*.json, <run>/extra/configs/distilled/*.json
    (score: score_configs.py --name blind --configs <run>/extra/configs/blind
            score_configs.py --name b4c_grid --configs <run>/extra/configs/b4c_grid)
    python -I edit_code/extra/make_blind.py pick-b4c --run-dir experiment_records/<run>
        -> <run>/extra/configs/blind/b4c_best.json (the grid cell with the lowest KL on the SELECTION set)
    python -I edit_code/extra/make_blind.py diag-mask --run-dir experiment_records/<run>     (2026-12-05, after pick-b4c)
        -> <run>/extra/configs/diag_mask/*.json (the mask-swap diagnostic, see diag_mask(); NOT baselines)

Baselines (all GPTQ, written without reading the run's notes, except the distilled recipe):
  b1a_hawq_g128         HAWQ-V3-style ILP projected to the packed format: Hessian error, g128 only, bits {3,4,8}
  b1b_hessian_pilot     Hessian error at g128 x the human [pilot] group-size factors, bits {3,4} x g {32,64,128}
  b2_profile_pilot      profile DeltaKL x the same factors, same space
  b3_depth_k{4,8,12,16} two-line rule: 3-bit MLP in the first k layers, then g64 / g32 by profile sensitivity
  b4a_full_34           full measured Hessian table, bits {3,4} x g {32,64,128} (space chosen after the run: favours it)
  b4b_full_all          full measured table, every bit width {2,3,4,8,16} x g {32,64,128} (pre-run knowledge only)
  b4c_grid/             27 cells: bit sets {3,4} / {3,4,8} / {2,3,4,8} x proxies hessian / profile / hessian_norm x
                        group-size sets {128} / {64,128} / {32,64,128}; the best on the selection set is B4(c)
  distilled/d2_recipe   NOT a baseline (RQ2): the model's recipe as fixed code -- 3-bit g128 gate_up 0-15 and down 0-8,
                        the rest 4 bit with group sizes by the exact knapsack on the full measured table
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import action_space, budget_gib, load_lock, load_spec_tables, write_config  # noqa: E402

BIT_SETS = {"b34": [3, 4], "b348": [3, 4, 8], "b2348": [2, 3, 4, 8]}
GS_SETS = {"g128": [128], "g64_128": [64, 128], "g32_64_128": [32, 64, 128]}
PROXIES = ["hessian", "profile", "hessian_norm"]


def build(run: Path) -> None:
    from edit_code.common import read_json
    from edit_code.extra import allocators as A
    from edit_code.quant import schema
    cfg = load_lock(run)["paper_cfg"]
    space = action_space(cfg)
    spec, tables = load_spec_tables(run)
    bud = budget_gib(run)
    out = run / "extra" / "configs"
    prof = A.profile_lookup(tables.get("profile") or [])
    h128 = A.herr_lookup(tables.get("hessian") or [])
    full_rows = read_json(run / "extra" / "tables" / "hessian_full.json")
    hfull = A.herr_lookup(full_rows) if full_rows else None
    allg = [g for g in (32, 64, 128) if g in space["group_sizes"]]
    written = []

    def put(sub, name, c):
        norm = schema.normalize(c, spec, space)
        if space.get("packed"):
            bad = schema.packed_problems(norm, spec)
            if bad:
                raise SystemExit(f"{name}: not packable: {bad[:3]}")
        write_config(out / sub / f"{name}.json", c)
        written.append(f"{sub}/{name}")

    def alloc(name, sub, proxy, herr, bits, gss, gs_factor=None, fixed=None):
        dmg = A.make_damage(proxy, herr, prof, gs_factor=gs_factor)
        try:
            c = A.allocate(spec, space, bud, dmg, bits=[b for b in bits if b in space["bits"]],
                           group_sizes=[g for g in gss if g in space["group_sizes"]], fixed=fixed, note=name)
        except ValueError as e:
            print(f"[make_blind] {name}: skipped ({e})")
            return
        put(sub, name, c)

    alloc("b1a_hawq_g128", "blind", "hessian", h128, [3, 4, 8], [128])
    alloc("b1b_hessian_pilot", "blind", "hessian", h128, [3, 4], allg, gs_factor=A.PILOT_GS_FACTOR)
    alloc("b2_profile_pilot", "blind", "profile", h128, [3, 4], allg, gs_factor=A.PILOT_GS_FACTOR)
    sens = {}
    for (k, b), v in prof.items():
        if b == 4:
            sens[k] = v
    for k in (4, 8, 12, 16):
        try:
            put("blind", f"b3_depth_k{k}", A.depth_rule(spec, space, bud, sens, k))
        except ValueError as e:
            print(f"[make_blind] b3_depth_k{k}: skipped ({e})")
    if hfull is None:
        print(f"[make_blind] {run}/extra/tables/hessian_full.json missing: B4 / B4(c) / distilled skipped "
              "(run full_table.py first)")
    else:
        alloc("b4a_full_34", "blind", "hessian", hfull, [3, 4], allg)
        alloc("b4b_full_all", "blind", "hessian", hfull, [2, 3, 4, 8, 16], allg)
        for bn, bits in BIT_SETS.items():
            for proxy in PROXIES:
                for gn, gss in GS_SETS.items():
                    alloc(f"{bn}_{proxy}_{gn}", "b4c_grid", proxy, hfull, bits, gss)
        fixed = {}
        for i in range(spec.num_layers):
            if i <= 15 and f"{i}.gate_up" in spec.group_keys():
                fixed[f"{i}.gate_up"] = {"bits": 3, "group_size": 128, "quantizer": "gptq"}
            if i <= 8 and f"{i}.down" in spec.group_keys():
                fixed[f"{i}.down"] = {"bits": 3, "group_size": 128, "quantizer": "gptq"}
        alloc("d2_recipe", "distilled", "hessian", hfull, [4], allg, fixed=fixed)
    print(f"[make_blind] budget {bud:.4f} GiB; wrote {len(written)} configs under {out}:")
    for w in written:
        print("   ", w)


def pick_b4c(run: Path) -> None:
    from edit_code.common import read_json
    sc = read_json(run / "extra" / "b4c_grid" / "scores.json")
    if not sc:
        raise SystemExit(f"{run}/extra/b4c_grid/scores.json missing: score the grid first (score_configs.py "
                         f"--name b4c_grid --configs {run}/extra/configs/b4c_grid)")
    rows = [r for r in sc["rows"] if r.get("kl") is not None]
    best = min(rows, key=lambda r: r["kl"])
    src = run / "extra" / "configs" / "b4c_grid" / f"{best['cid']}.json"
    c = json.loads(src.read_text())
    c["note"] = f"B4(c): best of {len(rows)} grid cells on the selection set ({best['cid']}, KL {best['kl']}); " + \
        c.get("note", "")
    write_config(run / "extra" / "configs" / "blind" / "b4c_best.json", c)
    print(f"[make_blind] B4(c) = {best['cid']} (selection KL {best['kl']}) -> extra/configs/blind/b4c_best.json")
    # 2026-12-09 (paper_a_fix1.md): every grid cell counts on its own; the distinct configs are reported too
    print(f"[make_blind] grid: {len(sc['rows'])} cells, {len(rows)} scored, "
          f"{len({r.get('config_hash') for r in rows})} distinct configs among the scored cells")
    for r in sorted(rows, key=lambda r: r["kl"])[:5]:
        print(f"    {r['cid']:32s} {r['kl']}")


def three_bit_share(cfg: dict, spec, space) -> tuple[float, set]:
    """(share of the linear parameters at 3 bit, the 3-bit group keys) of a config."""
    from edit_code.quant import schema
    norm = schema.normalize(cfg, spec, space)
    groups = spec.groups()
    par = {k: sum(m.shape[0] * m.shape[1] for m in groups[k]) for k in groups}
    three = {k for k, st in norm["groups"].items() if int(st["bits"]) == 3}
    return sum(par[k] for k in three) / sum(par.values()), three


def diag_mask(run: Path) -> None:
    """(2026-12-05, F8; iter-03 step 3, post hoc and descriptive, NOT baselines) the mask-swap diagnostic: B3's fill
    (allocators.mask_rule: the 3-bit set at g128, then g64 / g32 by profile sensitivity) on three 3-bit sets, the last
    two with the same 3-bit parameter share as B3 k12 (12 x (gate_up + down) = 36 down-equivalents):
      m1_b4c_mask      the 3-bit groups of B4(c) (extra/configs/blind/b4c_best.json): same mask as B4(c), same fill as B3
      m2_gate_up_0_17  gate_up of layers 0-17 only (18 x 2 down-equivalents)
      m3_down_0_35     down of layers 0-35 only
    -> <run>/extra/configs/diag_mask/*.json (score: score_configs.py --name diag_mask --configs <that dir>)"""
    from edit_code.common import read_json
    from edit_code.extra import allocators as A
    from edit_code.quant import schema
    cfg = load_lock(run)["paper_cfg"]
    space = action_space(cfg)
    spec, tables = load_spec_tables(run)
    bud = budget_gib(run)
    prof = A.profile_lookup(tables.get("profile") or [])
    sens = {k: v for (k, b), v in prof.items() if b == 4}
    b4c = read_json(run / "extra" / "configs" / "blind" / "b4c_best.json")
    if not b4c:
        raise SystemExit(f"{run}/extra/configs/blind/b4c_best.json missing: run make_blind.py pick-b4c first")
    keys = set(spec.group_keys())
    masks = {"m1_b4c_mask": three_bit_share(b4c, spec, space)[1],
             "m2_gate_up_0_17": {f"{i}.gate_up" for i in range(18)} & keys,
             "m3_down_0_35": {f"{i}.down" for i in range(36)} & keys}
    out = run / "extra" / "configs" / "diag_mask"
    ref = {"b4c_best": b4c}
    try:
        ref["b3_depth_k12"] = A.depth_rule(spec, space, bud, sens, 12)
    except ValueError as e:
        print(f"[make_blind] b3_depth_k12 (reference row): {e}")
    print(f"[make_blind] diag-mask (budget {bud:.4f} GiB): 3-bit share of the linear parameters")
    for name, c in ref.items():
        print(f"    {name:18s} {100 * three_bit_share(c, spec, space)[0]:.2f}%  (reference, not written)")
    for name, three in masks.items():
        c = A.mask_rule(spec, space, bud, sens, three, what=name,
                        note=f"diag-mask {name} (post-hoc mask-swap diagnostic, not a baseline): {len(three)} groups "
                             "at 3 bit g128, then B3's g64 / g32 fill by profile sensitivity")
        norm = schema.normalize(c, spec, space)
        if space.get("packed"):
            bad = schema.packed_problems(norm, spec)
            if bad:
                raise SystemExit(f"{name}: not packable: {bad[:3]}")
        write_config(out / f"{name}.json", c)
        print(f"    {name:18s} {100 * three_bit_share(c, spec, space)[0]:.2f}%  -> {out / (name + '.json')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "pick-b4c", "diag-mask"])
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    run = Path(a.run_dir).resolve()
    {"build": build, "pick-b4c": pick_b4c, "diag-mask": diag_mask}[a.cmd](run)


if __name__ == "__main__":
    main()
