"""Scripted seed candidates of an rchain generation (driver step 'seeds', after 'sessions'): gens/gNN/seeds/.

A seed is an edit built by THIS SCRIPT (not written by the model) with the existing toolbox primitives on the current
model M_g, and its matched random. Seeds enter the same path as the editor candidates: one script probe each (the
filter), the degeneracy guard, the pre-gate filter (top 3 by probe dC, at least one editor candidate kept), the gate
on the fresh fold with the matched random, the acceptance rule and the merge. Every record labels them kind 'seed' /
origin 'scripted seed (not model-written)', so the reports separate model-written from scripted edits and an accepted
seed is reported as such (accept.json kind, chain.json accepted.kind, final.json accepted_kinds).

Switch RSE_RCHAIN_SEEDS (locked into the chain lock at prepare; core 'seeds' and switches.seeds): 'off' (DEFAULT since
2026-12-12: seeds are a competing scripted baseline, not part of the method), 'gen1' (generation 1 only) or 'all'
(every generation, each on its own M_g).

seed_like (impl audit finding 3): a generation-1 editor candidate whose edit op and module family match the seed family
(the program used scale_singular and every edited module is an mlp.down_proj) is flagged 'seed-like' (filter.json,
accept.json, chain.json, final.json composition), because the N_0 prior (switch prior=on) and the seeds describe that
recipe: the reports separate model-written / seed-like / scripted seed.

Recipe baseline (switch baseline=on, default off): the frozen recipe BASELINE_RECIPE (SD_t02) built on the served
model as its own adapter BL_SD_t02, kind 'baseline', scored in every gate (on M_g) and in the final evaluation (on
M_0) next to the candidates, reported separately, never accepted, never merged (baseline_row).

Default family (rse.rchain.config.SEED_FAMILY), around the iter-1 lead AT_t10 = scale_singular(idx 0, factor 0.55) on
layers 10..19 mlp.down_proj (10 modules, rank 1, total relative norm 0.082; probe-style readout at a 32k prefix: dC
+6.8, dT -7.8, mean generated length -1,710 tokens; its matched random -0.4; ONE candidate at 2 samples per item: a
lead, not a result):
    SD_t01  layers 10-19  factor 0.40        SD_t04  layers 4-9    factor 0.55
    SD_t02  layers 10-19  factor 0.55        SD_t05  layers 20-26  factor 0.55
    SD_t03  layers 10-19  factor 0.70        (matched randoms SDR_t01 .. SDR_t05)

What scale_singular does (lora_code/primitives/construct.py, the api.scale_singular tool of the editor sessions):
for the chosen singular directions of W (U, S, V = WeightStore.svd(module, k), the api.svd tool),
    dW = sum_i (f_i - 1) * sigma_i * u_i v_i^T        (LoRA factors A = v_i^T [1 x in], B = (f_i - 1) sigma_i u_i)
so W + dW has the singular value f_i * sigma_i along (u_i, v_i) and is unchanged elsewhere (the other singular
directions are orthogonal). 'factor' is therefore the MULTIPLIER of the singular value: 0.55 SHRINKS the leading
singular value to 55% (by 45%), 0.40 to 40%, 0.70 to 70%; a factor > 1 amplifies it (what the six catastrophic iter-1
candidates did in late layers). ||dW||_F / ||W||_F = |f - 1| sigma_0 / ||W||_F per module (must stay <= 0.1).

Reproducing AT_t10 exactly: for m in layers.10 .. layers.19 .mlp.down_proj of M_0,
    U, S, V = WeightStore(M_0).svd(m, k=8)      # the api.svd default k; W read in fp32 from the bf16 checkpoint
    scale_singular(lora, m, U, S, V, [0], [0.55])
which is what SD_t02 does on M_g (= M_0 in generation 1). The top triplet comes from lora_code's randomized SVD
(_rand_svd: q = k + 16 columns, 6 power iterations, a local generator seeded 0) because min(shape) > 2048, so
the factors are deterministic for a given (k, device) and agree with any other k / device to the randomized-SVD
error of the leading triplet (relative ~1e-6 with 6 power iterations; the sign of (u, v) cancels in u v^T). A
byte-identical artifact digest additionally needs the iter-1 program's own k and device (not available in this
repo): `cli.py seeds-check --g 1 --name SD_t02 --artifact <iter-1 AT_t10 .safetensors>` prints the relative Frobenius
difference of dW per module (expected <= 1e-4; a larger value means a different recipe).

Mock: MockLoRA seeds (rank 1, rel = |f - 1| x 0.058 per module, SD_t02 with a high mock gain and a shorter mock
length, the others neutral) so the laptop chain can accept a seed in generation 1.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from rse.b32 import common as CM
from rse.rchain import config as K

ORIGIN = "scripted seed (not model-written)"
KIND = "seed"
RANDOM_ARM = "random-seed"
STRATEGY = "scale_singular (scripted seed)"
EDIT_TYPE = "scale_singular (seed)"
MOCK_SIGMA_REL = 0.058              # mock sigma_0 / ||W||_F (AT_t10: 0.082 / sqrt(10) / 0.45)
MOCK_GAIN = {"SD_t02": 0.15}        # mock quality (accuracy offset) of the seeds; others MOCK_GAIN_DEFAULT
MOCK_GAIN_DEFAULT = 0.0
MOCK_LENGTH = {"SD_t02": -0.12}     # mock length multiplier - 1 (rse.rchain.probe mock); others 0


def random_name(name: str) -> str:
    pre, th = name.split("_t", 1)
    return f"{pre}R_t{th}"


def modules_of(spec: dict) -> list:
    lo, hi = spec["layers"]
    return [f"layers.{k}.{K.SEED_LEAF}" for k in range(int(lo), int(hi) + 1)]


def enabled(mode: str, g: int) -> bool:
    if mode not in K.SEED_MODES:
        raise SystemExit(f"rse.rchain.seeds: mode {mode!r} must be one of {K.SEED_MODES}")
    return mode == "all" or (mode == "gen1" and int(g) == 1)


def chain_mode(cp, gp=None) -> str:
    from rse.rchain import lock as LK
    if gp is not None:
        return LK.effective_switches(cp, gp).get("seeds", K.SEEDS_DEFAULT)
    return LK.chain_switches(cp).get("seeds", K.SEEDS_DEFAULT)


def seed_like(row: dict, g: int) -> bool:
    """A generation-1 editor candidate whose op + module family match the seed family (module doc)."""
    if int(g) != 1 or row.get("kind") != "editor" or row.get("status") != "ok":
        return False
    mods = list((row.get("edit") or {}).get("modules") or [])
    tools = set(row.get("program_tools") or []) | set((row.get("tools_used") or {}).keys() if isinstance(
        row.get("tools_used"), dict) else [])
    return bool(mods) and all(str(m).endswith(K.SEED_LEAF) for m in mods) and "scale_singular" in tools


def baseline_row(out: Path, store, mock: bool, g) -> dict:
    """The recipe baseline adapter (module doc) built on the store's model into out/ -> a scorer row (kind
    'baseline'; never paired, never accepted). An existing artifact is rebuilt deterministically and must keep its
    digest."""
    from rse import collect as CL
    spec = dict(next(s for s in K.SEED_FAMILY if s["name"] == K.BASELINE_RECIPE))
    spec["name"] = K.BASELINE_NAME
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lo, facts_r = build_lora(spec, store, mock)
    p = _save(lo, out / K.BASELINE_NAME, mock)
    facts = CL.edit_facts(p, mock, store)
    facts["type"] = "scale_singular (recipe baseline)"
    row = {"name": K.BASELINE_NAME, "kind": "baseline", "origin": f"recipe baseline {K.BASELINE_RECIPE} (scripted, "
           "never merged)", "generation": g, "path": str(p), "art_digest": lo.digest(), "edit": facts,
           "status": "ok", "paired_with": None, "recipe": {"of": K.BASELINE_RECIPE, "layers": spec["layers"],
                                                          "factor": spec["factor"], "leaf": K.SEED_LEAF}}
    if mock:
        row["mock_skill"] = round(float(facts.get("mock_gain") or 0.0) - float(facts.get("mock_damage") or 0.0), 6)
    return row


def _seed_int(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


# ---------------------------------------------------------------- construction
def build_lora(spec: dict, store, mock: bool):
    """The seed's LoRA on the store's model -> (lora, recipe facts)."""
    mods = modules_of(spec)
    f = float(spec["factor"])
    if mock:
        from lora_code.mock import MockLoRA
        rel = round(abs(f - 1.0) * MOCK_SIGMA_REL, 6)
        lo = MockLoRA({m: {"rank": 1, "rel": rel} for m in mods}, gain=MOCK_GAIN.get(spec["name"], MOCK_GAIN_DEFAULT),
                      damage=0.0, ops=[["scale_singular", K.SEED_IDX, f]],
                      meta={"rchain_seed": spec["name"], "mock_length": MOCK_LENGTH.get(spec["name"], 0.0)})
        return lo, {"sigma0": None, "mock": True}
    from lora_code.primitives.construct import scale_singular
    from lora_code.primitives.lora import LoRA
    lo = LoRA(meta={"rchain_seed": spec["name"], "recipe": "scale_singular", "idx": K.SEED_IDX, "factor": f,
                    "svd_k": K.SEED_SVD_K})
    sig = {}
    for m in mods:
        U, S, V = store.svd(m, K.SEED_SVD_K)
        sig[m] = float(S[K.SEED_IDX])
        n = scale_singular(lo, m, U, S, V, [K.SEED_IDX], [f])
        if n != 1:
            raise SystemExit(f"rse.rchain.seeds: {spec['name']} added rank {n} on {m} (want 1)")
    return lo, {"sigma0": sig}


def _save(lo, path_stem: Path, mock: bool) -> Path:
    if mock:
        p = path_stem.with_suffix(".json")
        p.write_text(json.dumps(lo.to_json()))
    else:
        p = path_stem.with_suffix(".safetensors")
        lo.save_raw(p)
    return p


def seed_rows(spec: dict, g: int, out: Path, store, mock: bool) -> list:
    """[seed row, matched random row] in the collect row format (kind 'seed' / 'random')."""
    from rse import collect as CL
    name, rname = spec["name"], random_name(spec["name"])
    recipe = {"tool": "scale_singular", "leaf": K.SEED_LEAF, "layers": list(spec["layers"]), "idx": K.SEED_IDX,
              "factor": float(spec["factor"]), "svd_k": K.SEED_SVD_K, "family_note": spec.get("note")}
    row = {"name": name, "kind": KIND, "arm": KIND, "origin": ORIGIN, "stage": "rchain", "generation": int(g),
           "thread": None, "cid": None, "random_partner": rname, "strategy": STRATEGY, "recipe": recipe,
           "program_tools": ["svd", "scale_singular"], "session_calls": [], "note": None, "process": None,
           "trace": None, "error": None}
    rnd = {"name": rname, "kind": "random", "arm": RANDOM_ARM, "origin": f"matched random of {ORIGIN}",
           "stage": "rchain", "generation": int(g), "thread": None, "paired_with": name, "path": None, "edit": None,
           "note": None, "error": None}
    try:
        lo, facts_r = build_lora(spec, store, mock)
    except (ValueError, KeyError, RuntimeError) as e:
        row.update(status="failed", path=None, art_digest=None, edit=None,
                   not_built_reason=f"the seed could not be built: {str(e)[:200]}")
        rnd.update(status="source_failed", not_built_reason="source failed to build: nothing to match")
        return [row, rnd]
    p = _save(lo, out / name, mock)
    facts = CL.edit_facts(p, mock, store)
    facts["type"] = EDIT_TYPE
    recipe.update(facts_r)
    bad = CL.over_cap(facts)
    row.update(path=str(p), art_digest=lo.digest(), edit=facts, status="over_cap" if bad else "ok", cap_detail=bad)
    if mock:
        row["mock_skill"] = round(float(facts["mock_gain"]) - float(facts["mock_damage"]), 6)
    if bad:
        rnd.update(status="source_over_cap", not_built_reason="source exceeds the caps: the matched direction would "
                                                              "exceed them too (treated as not built)")
        return [row, rnd]
    rseed = _seed_int("rchain:seed-random", g, name, row["art_digest"])
    rl, rep = CL.random_deployed(lo, rseed, mock=mock)
    if not rep["ok"]:
        rnd.update(status="pair_unmatched", deployed_match=rep, seed=rseed,
                   not_built_reason="the matched random direction cannot be built within the deployed-norm band of "
                                    "its source: the pair counts as two zero edits")
        row.update(status="pair_unmatched", pair_unmatched=rep)
        return [row, rnd]
    rp = _save(rl, out / rname, mock)
    rnd.update(status="ok", path=str(rp), seed=rseed, art_digest=rl.digest(), deployed_match=rep,
               strategy="random_like (matched, deployed format)",
               edit=dict({k: facts[k] for k in ("modules", "n_modules", "layers", "leaves", "types", "ranks", "max_rank",
                                                "rel_max", "rel_total", "rel")}, type="random_like (matched)"))
    if mock:
        rnd["mock_skill"] = 0.0
    return [row, rnd]


def build(cp, gp, *, mock: bool) -> dict:
    """gens/gNN/seeds/seeds.json (sealed; its hash in the generation lock as rchain_seeds). An existing record is
    verified and returned (never rebuilt). Disabled generations get {enabled: false, rows: []}."""
    from rse import runlock as RL
    from rse.rchain import lock as LK
    lk = LK.verify_gen(gp, mock)
    p = Path(gp.seeds_record)
    if p.exists():
        rec = CM.load_sealed(p, "the seeds record (step seeds)")
        RL.add(gp.root, "rchain_seeds", {"record_sha256": rec["record_sha256"]})
        return rec
    mode = chain_mode(cp, gp)
    on = enabled(mode, gp.g)
    out = p.parent
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    mp = lk["core"]["model_path"]
    if on:
        store = None
        if not mock:
            from lora_code.primitives.weights import WeightStore
            store = WeightStore(Path(mp), device=K.SEED_DEVICE)
        for spec in K.SEED_FAMILY:
            rows += seed_rows(spec, gp.g, out, store, mock)
    rec = CM.sealed({"generation": gp.g, "mode": mode, "enabled": on, "origin": ORIGIN, "kind": KIND,
                     "family": [dict(s, modules=modules_of(s)) for s in K.SEED_FAMILY] if on else [],
                     "model_path": mp, "model_fingerprint": lk["core"]["model_fingerprint"],
                     "svd": {"k": K.SEED_SVD_K, "device": K.SEED_DEVICE,
                             "algorithm": "lora_code WeightStore.svd (randomized for min(shape) > 2048: q = k + 16, "
                                          "6 power iterations, generator seed 0)"},
                     "rows": rows, "created": time.strftime("%FT%TZ", time.gmtime())})
    CM.dump(p, rec)
    RL.add(gp.root, "rchain_seeds", {"record_sha256": rec["record_sha256"]})
    return rec


# ---------------------------------------------------------------- readers
def load(gp) -> dict | None:
    p = Path(gp.seeds_record)
    if not p.exists():
        return None
    return CM.load_sealed(p, "the seeds record (step seeds)")


def rows(gp) -> list:
    rec = load(gp)
    return list((rec or {}).get("rows") or [])


def all_rows(gp) -> list:
    """collect/candidates.json rows (editor candidates and their randoms) + the seed rows (seeds and their randoms)."""
    cj = json.loads(Path(gp.candidates).read_text())
    out = list(cj["rows"])
    names = {r["name"] for r in out}
    for r in rows(gp):
        if r["name"] in names:
            raise SystemExit(f"rse.rchain.seeds: seed row {r['name']} collides with a candidate name")
        out.append(r)
    return out


def origin_of(row: dict) -> str:
    """'model-written' | 'seed-like (model-written)' | 'scripted seed' | 'matched random' | 'recipe baseline' of a row
    (seed-like: generation-1 editor rows matching the seed family, seed_like)."""
    k = row.get("kind")
    if k == "editor" and seed_like(row, row.get("generation") or 0):
        return "seed-like (model-written)"
    return {"editor": "model-written", KIND: "scripted seed", "random": "matched random",
            "baseline": "recipe baseline"}.get(k, str(k))


# ---------------------------------------------------------------- comparison with an external artifact
def delta_diff(a, b) -> dict:
    """{module: ||dW_a - dW_b||_F / ||dW_b||_F} of two real LoRAs (low-rank algebra, no dense matrix):
    <B1 A1, B2 A2>_F = sum((B1^T B2) * (A1 A2^T))."""
    def ip(Ax, Bx, Ay, By):
        return float(((Bx.T.double() @ By.double()) * (Ax.double() @ Ay.T.double())).sum())
    out = {}
    for m in sorted(set(a.modules()) | set(b.modules())):
        if m not in a.factors or m not in b.factors:
            out[m] = None
            continue
        A1, B1 = a.factors[m]
        A2, B2 = b.factors[m]
        n1, n2, x = ip(A1, B1, A1, B1), ip(A2, B2, A2, B2), ip(A1, B1, A2, B2)
        out[m] = round(max(0.0, n1 + n2 - 2 * x) ** 0.5 / max(n2 ** 0.5, 1e-30), 8)
    return out


def _cmd_check(a) -> int:
    from rse.rchain import cli as CL
    cp = CL.chain_paths(a)
    gp = cp.gen(int(a.g))
    row = next((r for r in rows(gp) if r["name"] == a.name), None)
    if row is None or not row.get("path"):
        raise SystemExit(f"rse.rchain seeds-check: no built seed {a.name} in generation {a.g}")
    from lora_code.primitives.lora import LoRA
    d = delta_diff(LoRA.load_raw(Path(row["path"])), LoRA.load_raw(Path(a.artifact)))
    vals = [v for v in d.values() if v is not None]
    print(json.dumps({"seed": a.name, "artifact": str(a.artifact), "per_module_rel_diff": d,
                      "max_rel_diff": max(vals) if vals else None,
                      "modules_only_in_one": [m for m, v in d.items() if v is None]}, indent=1))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("seeds-check", help="compare a built seed with an external LoRA artifact (relative dW diff)")
    CL.add_common(p)
    p.add_argument("--g", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--artifact", required=True)
    p.set_defaults(func=_cmd_check)
