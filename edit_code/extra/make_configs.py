"""Write the configs of the follow-up experiments as JSON files (CPU only: the run's spec and diagnostics tables).

    python -I edit_code/extra/make_configs.py --run-dir experiment_records/<run> [--out <dir>]

<out>/packed/ (scored with the packed checkpoint, like the run's candidates):
  uniform_gptq_w4g128   Q_0 again (re-scoring it checks that the KL reproduces the run's Q_0)
  uniform_rtn_w4g128    uniform RTN W4 g128 (reference row)
  solver_default        solve_allocation() with its defaults: the editor's own tools without the model (gptq, g128,
                        the knapsack over profile_table's per-group DeltaKL)
  solver_hessian        the same knapsack on hessian_table's GPTQ errors (HAWQ-like proxy, cf. llama.cpp --target-bpw)
  prompt_example        not a baseline: the prompt's own note example (8 bit down 0-3 and v 40-47, 3-bit gate_up
                        20-35, more 3-bit gate_up if needed to fit), the prompt-hygiene check
<out>/dequant/ (fake-quant BF16 checkpoint; AWQ-lite has no packed form):
  uniform_awq_w4g128    uniform AWQ-lite W4 g128 (reference row; its channel scales overshoot the budget slightly:
                        score it with --no-budget-check)
  uniform_gptq_w4g128, uniform_rtn_w4g128   the same format for GPTQ / RTN: AWQ-lite is compared like for like
<out>/run/ (the run's own models, for the held-out KL set and the accuracy evaluations):
  run_q0, run_gen01 .. run_genNN   the uniform reference and each generation's NEW incumbent (accepted generations)
<out>/final/run_final.json        the run's final incumbent (re-scoring it checks that its KL reproduces)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_code.extra._ctx import action_space, budget_gib, load_lock, load_spec_tables, write_config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None, help="default <run-dir>/extra/configs")
    a = ap.parse_args(argv)

    from edit_code.allocation import solve_allocation
    from edit_code.common import read_json
    from edit_code.quant import schema, sizes
    run = Path(a.run_dir).resolve()
    out = Path(a.out).resolve() if a.out else run / "extra" / "configs"
    lk = load_lock(run)
    cfg = lk["paper_cfg"]
    space = action_space(cfg)
    spec, tables = load_spec_tables(run)
    bud = budget_gib(run)
    gsf = (cfg.get("solver") or {}).get("group_size_factor")
    rows = []

    def put(sub: str, name: str, c: dict, sp: dict = space, check: bool = True):
        norm = schema.normalize(c, spec, sp)
        b = sizes.config_bytes(norm, spec)
        if check and b["gib"] > bud + 1e-9:
            raise SystemExit(f"{name}: {b['gib']:.4f} GiB > budget {bud:.4f}")
        if sp.get("packed"):
            bad = schema.packed_problems(norm, spec)
            if bad:
                raise SystemExit(f"{name}: not packable: {bad[:3]}")
        write_config(out / sub / f"{name}.json", c)
        rows.append((sub, name, b["gib"], b["linear_avg_bits"]))

    ref = (cfg.get("budget") or {}).get("reference") or {}
    rbits, rgs = int(ref.get("default", {}).get("bits", 4)), int(ref.get("default", {}).get("group_size", 128))
    tag = f"w{rbits}g{rgs}"
    put("packed", f"uniform_gptq_{tag}", {"default": {"bits": rbits, "group_size": rgs, "quantizer": "gptq"},
                                          "embed": "bf16", "lm_head": "bf16"})
    put("packed", f"uniform_rtn_{tag}", {"default": {"bits": rbits, "group_size": rgs, "quantizer": "rtn"},
                                         "embed": "bf16", "lm_head": "bf16"})
    full = dict(space, packed=False, quantizers=["rtn", "gptq", "awq"])
    for q in ("awq", "gptq", "rtn"):     # gptq / rtn too: the AWQ-lite row's like-for-like comparison (same format)
        put("dequant", f"uniform_{q}_{tag}", {"default": {"bits": rbits, "group_size": rgs, "quantizer": q},
                                              "embed": "bf16", "lm_head": "bf16"}, sp=full, check=False)

    prof = tables.get("profile") or []
    solve = dict(action_space=space, gs_factor=gsf, embed="bf16", lm_head="bf16")
    put("packed", "solver_default", solve_allocation(spec, prof, bud, quantizer="gptq", **solve))
    herr = [{"key": r["key"], "bits": int(r["bits"]), "group_size": int(r.get("group_size") or 128),
             "dkl_mean": float(r["herr_per_token"])}
            for r in (tables.get("hessian") or []) if r.get("quantizer") == "gptq"]
    if herr:
        c = solve_allocation(spec, herr, bud, quantizer="gptq", **solve)
        c["note"] = "solve_allocation on hessian_table gptq herr_per_token (" + c.get("note", "") + ")"
        put("packed", "solver_hessian", c)
    else:
        print("[make_configs] no hessian_table: solver_hessian skipped")

    # the prompt's own note example (no measurement, no model): the prompt-hygiene check, not a baseline
    keys = set(spec.group_keys())
    n = spec.num_layers
    hi = {"bits": 8, "group_size": 128, "quantizer": "gptq"}
    lo = {"bits": 3, "group_size": 128, "quantizer": "gptq"}
    tied = {"v": ["qk", "v"], "qk": ["qk", "v"]} if space.get("packed") else {}   # packed: qk and v share a setting

    def raise_(groups, layers, g):
        for i in layers:
            for gg in tied.get(g, [g]):
                if f"{i}.{gg}" in keys:
                    groups[f"{i}.{gg}"] = dict(hi)

    def gib(groups):
        c = {"default": {"bits": rbits, "group_size": rgs, "quantizer": "gptq"}, "groups": groups,
             "embed": "bf16", "lm_head": "bf16"}
        return sizes.config_bytes(schema.normalize(c, spec, space), spec)["gib"], c

    def pay(groups, stages):
        """Lower groups to 3 bit stage by stage, [(group name, layer order)], until the config fits."""
        lowered = []
        for g, order in stages:
            for i in order:
                if gib(groups)[0] <= bud + 1e-9:
                    break
                k = f"{i}.{g}"
                if k in keys and k not in groups:
                    groups[k] = dict(lo)
                    lowered.append(k)
        gg, c = gib(groups)
        return (c, lowered) if gg <= bud + 1e-9 else (None, lowered)

    mid = sorted(range(n), key=lambda i: (abs(i - (n - 1) / 2), i))
    pe = {}
    raise_(pe, range(0, 4), "down")
    raise_(pe, range(40, 48), "v")
    for i in range(20, 36):          # the example lowers all of 20-35, whether or not the budget needs it
        if f"{i}.gate_up" in keys:
            pe[f"{i}.gate_up"] = dict(lo)
    c, extra = pay(pe, [("gate_up", mid)])
    if c is not None:
        c["note"] = ("the prompt's note example: 8 bit for down 0-3 and v 40-47, paid for with gate_up 20-35 at 3 bit"
                     + (f"; also 3 bit to fit the budget: {', '.join(extra)}" if extra else ""))
        put("packed", "prompt_example", c)
    else:
        print("[make_configs] prompt_example does not fit the budget: skipped")

    q0 = read_json(run / "baseline" / "q0" / "record.json")
    if q0 and q0.get("config"):
        put("run", "run_q0", q0["config"], check=False)
    last = None
    for d in sorted(run.glob("gen_*")):
        inc = read_json(d / "incumbent.json") or {}
        acc = read_json(d / "accepted.json") or {}
        if inc.get("config") and acc.get("accepted"):
            put("run", f"run_{d.name.replace('_', '')}", inc["config"])
        if inc.get("config"):
            last = inc["config"]
    if last is not None:          # the final incumbent, whichever generation accepted it
        write_config(out / "final" / "run_final.json", last)
        rows.append(("final", "run_final", sizes.config_bytes(schema.normalize(last, spec, space), spec)["gib"],
                     sizes.config_bytes(schema.normalize(last, spec, space), spec)["linear_avg_bits"]))

    print(f"budget {bud:.4f} GiB; configs in {out}")
    for sub, name, gib, bits in rows:
        print(f"  {sub:8s} {name:24s} {gib:8.4f} GiB  {bits:5.3f} bits")


if __name__ == "__main__":
    main()
