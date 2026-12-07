"""FW-01 E2 baselines on the same screen group (K4): the deterministic script (strongest) and `random_like`
(simplest), plus `zero_like` for E3(c).

Design: 02_experiment_plan.md §2 baseline list; 03_method.md §3.3a.

Script: the paper-style recipe of Paper B's prompt (two groups of the current model's OWN screen answers → acts →
direction → unit → project_out on a layer's output matrices; lora_code/mock.py PAPER_PROGRAM), with the mock's random
layer / alpha replaced by a LOCKED grid of 8 tuples and a balanced rotation over the 6 groups (each point 3 times):

    P1 (47,51,55)×0.3  P2 (47,51,55)×0.5  P3 (47,51,55)×1  P4 (47,51,55)×2
    P5 (55,59,63)×0.3  P6 (55,59,63)×0.5  P7 (55,59,63)×1  P8 (55,59,63)×2

Modules per layer: down_proj plus the attention output matrix (o_proj in full-attention layers, out_proj in
Gated-DeltaNet layers). Groups: at most 64 items each (claude, agy: the mock's 8 is a straw man); wrong = at most half
of the 4 samples right, right = all 4 right; activations as PAPER_PROGRAM reads them (lora_code/mock.py L693-694:
wrong items on their first sample, sample 0; right items on all samples). When a module's relative norm would exceed
the check threshold τ = 0.1, alpha is shrunk so that it is 0.099 (α_eff, agy); below τ alpha is used as is. The
program runs in the editor's own sandbox with the editor's api, so it reads the same screen; each script build gets
its OWN tool budget equal to an E_0 candidate's (the generation's build budget split over the 8 sessions plus one
session's exploration budget, 7200 / 8 + 600 = 1,500 GPU-s), reset before every build (impl-00 round 1, codex #9 /
claude M6). Its cid carries a thread index (_t1xx_) so the build runs on the tool device of that index. The grid
comes from the pilot editor's proposals (09 L96-99): disclosed, favours the script, so "E_0 beats the script" is
conservative.
Failures: a script that runs but builds nothing / fails the sandbox checks is a candidate failure (recorded,
unbuildable), and so is running out of its tool budget (audit-02 #10: tools.BUDGET_EXHAUSTED, a candidate outcome);
an infrastructure failure (sandbox timeout, tool server error) raises and is NOT recorded as done, so a rerun
retries it.
zero_like in E2 (fw01.arms.zero_like, group 1 only): one all-zero adapter with the first usable E_0 candidate's modules
and ranks, scored like a candidate: the LoRA serving path itself must read as the parent (A/A diagnostic, never in
W / Y / Holm).

random_like (RP §2.9): each random candidate is paired with a usable E_0 candidate of the same group in session order
(first 4 built, non-empty ones; fewer than 4 → cycle within the group with fresh directions), same modules, ranks and
per-module ||BA||_F, random Gaussian directions. Pairing uses no selection information (codex, agy).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fw01 import profile as _P  # noqa: E402

# the locked 27B grid (64 layers); another model size gets the same relative depths (fw01/profile.py layer_map:
# identity for 27B, so the 27B grid and its hash are unchanged; Qwen3-8B / 4B with 36 layers: 47->26, 51->28, ...)
TUPLES_27B = {
    "P1": ((47, 51, 55), 0.3), "P2": ((47, 51, 55), 0.5), "P3": ((47, 51, 55), 1.0), "P4": ((47, 51, 55), 2.0),
    "P5": ((55, 59, 63), 0.3), "P6": ((55, 59, 63), 0.5), "P7": ((55, 59, 63), 1.0), "P8": ((55, 59, 63), 2.0),
}
# a profile whose layer count is not confirmed yet (none today) has no script grid: the rse
# iter-0 code imports this module only for random_like / zero_like / per_module_norms
TUPLES = ({k: (tuple(_P.layer_map(x) for x in ls), a) for k, (ls, a) in TUPLES_27B.items()}
          if _P.MODELS[_P.model_key()]["num_layers"] is not None else {})
ROTATION = {1: ("P1", "P2", "P3", "P4"), 2: ("P5", "P6", "P7", "P8"), 3: ("P1", "P2", "P5", "P6"),
            4: ("P3", "P4", "P7", "P8"), 5: ("P1", "P3", "P5", "P7"), 6: ("P2", "P4", "P6", "P8")}
N_PER_GROUP = 64
TAU = 0.1                  # the sandbox check's relative-norm threshold (shrink only above it)
REL_CAP = 0.099            # ... down to this
SCRIPT_GPU_S = 7200 / 8 + 600    # per-candidate tool budget of an E_0 candidate (base.yaml budgets, editor.explore)

SCRIPT_PROGRAM = '''\
# FW-01 deterministic script {tag}: layers {layers}, alpha {alpha} (locked grid, fw01/arms.py)
def main(api):
    rows, off = [], 0
    while True:
        page = api.screen_results(filter="all", limit=200, offset=off)
        rows += page
        off += len(page)
        if len(page) < 200:
            break

    def n_right(r):
        return sum(1 for s in r["scores"] if s is not None and s > 0.5)
    wrong = [r["id"] for r in rows if r["scores"] and 2 * n_right(r) <= len(r["scores"])][:{n}]
    right = [r["id"] for r in rows if r["scores"] and n_right(r) == len(r["scores"])][:{n}]
    target = api.new_lora()["lora"]
    print("groups: wrong", len(wrong), "right", len(right))
    if not wrong or not right:
        return {{"lora": target, "note": "script {tag}: one screen group is empty, nothing built"}}
    built = []
    for layer in {layers}:
        mats = api.output_matrices(layer=layer)
        down = [m["module"] for m in mats if m["kind"] == "down_proj"]
        attn = [m["module"] for m in mats if m["kind"] in ("o_proj", "out_proj")]
        if not down:
            continue
        for mod in down[:1] + attn[:1]:
            # PAPER_PROGRAM per module: the wrong-minus-right direction of THIS module's own output, projected out of
            # it (impl-00 round 1, agy MAJOR-6: the attention output matrix no longer reuses down_proj's direction)
            a = api.acts(module=mod, ids=wrong, source="own", sample=0)
            b = api.acts(module=mod, ids=right, source="own", sample="all")
            d = api.direction(a=a["handle"] + ".out_mean", b=b["handle"] + ".out_mean")
            u = api.unit(ref=d["vector"])["vector"]
            probe = api.project_out(target=api.new_lora()["lora"], module=mod, u=u, alpha={alpha})["lora"]
            rels = [t.get("rel_norm", 0.0) for t in api.inspect(lora=probe)["top_rel_norm"]]
            rel = max(rels) if rels else 0.0
            alpha_eff = {alpha} if rel <= {tau} else {alpha} * {cap} / rel
            target = api.project_out(target=target, module=mod, u=u, alpha=alpha_eff)["lora"]
            built.append([layer, mod, round(rel, 5), round(alpha_eff, 5)])
    print("built", built)
    return {{"lora": target, "note": "script {tag}: project_out of the wrong-minus-right own-answer direction, "
                                    "layers {layers}, alpha {alpha} (alpha_eff when the norm cap binds): " + str(built)}}
'''


# Known-shortening positive control (02_experiment_plan_lite.md S1, user 2026-12-06): the same recipe as the script,
# but the two groups are the current model's VERBOSE answers (sample 0 cut while still thinking at the screen's cap,
# longest first) and CONCISE answers (sample 0 finished, shortest first); the verbose-minus-concise direction of each
# module's output is projected out. Its intended mechanism is shorter answers, not more correct ones (qzqdz Finding 1
# does the same with a rank-1 verbosity direction), so under the tight-cap rule it should look good and under the
# wide-cap rule it should not. Whether it really shortens is CHECKED on its scores (fw01/lite.py analyze), never assumed.
SHORTEN_LAYERS_27B = (47, 51, 55)
SHORTEN_PROGRAM = '''\
# FW-01 lite shorten control {tag}: layers {layers}, alpha {alpha} (verbose-minus-concise own-answer direction)
def main(api):
    rows, off = [], 0
    while True:
        page = api.screen_results(filter="all", limit=200, offset=off)
        rows += page
        off += len(page)
        if len(page) < 200:
            break

    def cut0(r):
        c = r.get("cut") or []
        return c[0] if c else None

    def len0(r):
        L = r.get("lengths") or []
        return L[0] if L else 0
    done = [r for r in rows if cut0(r) is None and (r.get("finish") or [None])[0] != "length"]
    verbose = [r["id"] for r in sorted(rows, key=len0, reverse=True) if cut0(r) == "thinking"][:{n}]
    n_cut = len(verbose)
    if n_cut < 16:      # few cuts at this cap: fill with the longest finished answers (recorded in the note)
        verbose += [r["id"] for r in sorted(done, key=len0, reverse=True) if r["id"] not in verbose][:{n} - n_cut]
    concise = [r["id"] for r in sorted(done, key=len0) if r["id"] not in verbose][:{n}]
    target = api.new_lora()["lora"]
    print("groups: verbose", len(verbose), "(cut while thinking:", n_cut, ") concise", len(concise))
    if not verbose or not concise:
        return {{"lora": target, "note": "shorten {tag}: one group is empty, nothing built"}}
    built = []
    for layer in {layers}:
        mats = api.output_matrices(layer=layer)
        down = [m["module"] for m in mats if m["kind"] == "down_proj"]
        attn = [m["module"] for m in mats if m["kind"] in ("o_proj", "out_proj")]
        if not down:
            continue
        for mod in down[:1] + attn[:1]:
            a = api.acts(module=mod, ids=verbose, source="own", sample=0)
            b = api.acts(module=mod, ids=concise, source="own", sample=0)
            d = api.direction(a=a["handle"] + ".out_mean", b=b["handle"] + ".out_mean")
            u = api.unit(ref=d["vector"])["vector"]
            probe = api.project_out(target=api.new_lora()["lora"], module=mod, u=u, alpha={alpha})["lora"]
            rels = [t.get("rel_norm", 0.0) for t in api.inspect(lora=probe)["top_rel_norm"]]
            rel = max(rels) if rels else 0.0
            alpha_eff = {alpha} if rel <= {tau} else {alpha} * {cap} / rel
            target = api.project_out(target=target, module=mod, u=u, alpha=alpha_eff)["lora"]
            built.append([layer, mod, round(rel, 5), round(alpha_eff, 5)])
    print("built", built)
    return {{"lora": target, "note": "shorten {tag}: project_out of the verbose-minus-concise direction (verbose "
                                    + str(len(verbose)) + ", of them cut " + str(n_cut) + "), layers {layers}, "
                                    "alpha {alpha}: " + str(built)}}
'''


def shorten_layers() -> list:
    return [_P.layer_map(x) for x in SHORTEN_LAYERS_27B]


def shorten_program(k: int, alpha: float) -> str:
    return SHORTEN_PROGRAM.format(tag=f"S{k}", layers=shorten_layers(), alpha=float(alpha), n=N_PER_GROUP,
                                  cap=REL_CAP, tau=TAU)


def shorten_hash() -> str:
    h = hashlib.sha256(json.dumps([shorten_layers(), N_PER_GROUP, REL_CAP, TAU, SCRIPT_GPU_S, IMPL_VERSION]).encode())
    h.update(SHORTEN_PROGRAM.encode())
    return h.hexdigest()[:16]


def script_program(tag: str) -> str:
    layers, alpha = TUPLES[tag]
    return SCRIPT_PROGRAM.format(tag=tag, layers=list(layers), alpha=alpha, n=N_PER_GROUP, cap=REL_CAP, tau=TAU)


# implementation identity of the script arm beyond its own text: the tools it calls. v2 = api.acts statistics over
# valid (attention-mask) tokens only, padding excluded (audit-01 #29 / audit-02 #3, lora_code/primitives/train.py);
# script candidates built under v1 must not be mixed with v2 builds (fw01.score collect refuses them)
IMPL_VERSION = "v2: acts / act_ratio mask padding (audit-01 #29)"


def grid_hash() -> str:
    """Hash of the locked grid + rotation + program text + IMPL_VERSION (written to README before E2 starts)."""
    h = hashlib.sha256(json.dumps([TUPLES, {str(k): v for k, v in ROTATION.items()}, N_PER_GROUP, REL_CAP, TAU,
                                   SCRIPT_GPU_S, IMPL_VERSION], sort_keys=True).encode())
    h.update(SCRIPT_PROGRAM.encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- random / zero adapters
def _seed(*parts) -> int:
    return int(hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


def random_like(lo, seed: int, mock: bool = False):
    """Same modules, ranks and per-module ||BA||_F as `lo` (× (1 − 1e-5)), Gaussian directions (A, B ~ N(0, 1),
    B rescaled)."""
    if mock:
        from lora_code.mock import MockLoRA
        return MockLoRA(modules={m: dict(v) for m, v in lo.modules_.items()}, gain=0.0, damage=0.0,
                        meta={"fw01": "random_like", "seed": seed})
    import torch

    from lora_code.primitives.lora import LoRA
    g = torch.Generator().manual_seed(int(seed) % (2 ** 63))
    out = LoRA(meta={"fw01": "random_like", "seed": int(seed)})
    for m in lo.modules():
        A, B = lo.factors[m]
        A2 = torch.randn(tuple(A.shape), generator=g, dtype=torch.float32)
        B2 = torch.randn(tuple(B.shape), generator=g, dtype=torch.float32)
        tmp = LoRA({m: (A2, B2)})
        cur, want = float(tmp.fro_norm(m)), float(lo.fro_norm(m))
        # (1 − 1e-5): an E_0 module sitting exactly at the norm cap must not cross it by fp32 rounding (agy MINOR-3)
        out.add(m, A2, B2 * (want * (1 - 1e-5) / max(cur, 1e-30)))
    return out


def zero_like(lo, mock: bool = False):
    """A zero adapter (B = 0) with `lo`'s modules and ranks: E_0 served through the same LoRA decoding path."""
    if mock:
        from lora_code.mock import MockLoRA
        return MockLoRA(modules={m: {"rank": v.get("rank", 1), "rel": 0.0} for m, v in lo.modules_.items()},
                        gain=0.0, damage=0.0, meta={"fw01": "zero_like"})
    import torch

    from lora_code.primitives.lora import LoRA
    g = torch.Generator().manual_seed(0)
    out = LoRA(meta={"fw01": "zero_like"})
    for m in lo.modules():
        A, B = lo.factors[m]
        out.add(m, torch.randn(tuple(A.shape), generator=g) / max(A.shape[1], 1) ** 0.5, torch.zeros(tuple(B.shape)))
    return out


def per_module_norms(lo, mock: bool = False) -> dict:
    if mock:
        return {m: float(v.get("rel", 0.0)) for m, v in lo.modules_.items()}
    return {m: float(lo.fro_norm(m)) for m in lo.modules()}


# ---------------------------------------------------------------- build both arms inside a sessions-only run


def _infra(err: str | None) -> bool:
    """A build error that says nothing about the script itself (retry on rerun, never recorded as done)."""
    if not err:
        return False
    head = err.split("\n")[0].lower()
    if head.startswith("sandbox checks failed") or head.startswith("bad return value"):
        return False
    # audit-01 #15 / audit-02 #10: the same classes as the E_0 candidates (lora_code.common.failure_class); budget
    # exhaustion and the program's own timeout are candidate outcomes, never retried
    from lora_code.common import failure_class
    return failure_class(err, None)[0] == "infra"


def _charged(ws, cid) -> float:
    """GPU seconds booked for this build: its own session ledger in an isolated run (audit-02 #10: the charge no longer
    goes to ws.api.spent there), else the shared ledger that was reset for this build."""
    rec = ws.session_record(cid) if hasattr(ws, "session_record") else {}
    if rec.get("build_gpu_s") is not None:
        return float(rec["build_gpu_s"])
    return float(ws.api.spent.get("gpu_seconds", 0.0))


def _ensure_screen(run, gd: Path, ws, ev):
    """The screen answers the arms read: set by search() in a fresh launch; a resumed launch that skips the finished
    search gets the same (cached) parent screen here (impl-00 round 1, codex #9)."""
    from lora_code.tools import screen_tools_enabled
    if getattr(ws, "screen", None) is None and screen_tools_enabled(run.cfg):
        ws.screen = run.reference_screen(gd, ev)


def build_arms(run, g: int, gd: Path, ws, ev) -> dict:
    """Called by lora_code.run after the E_0 sessions of a sessions-only generation (fw01.arms in the run config).
    Writes gen_XX/fw01_arms.jsonl (one row per baseline candidate) and the LoRAs under gen_XX/loras/."""
    from rsicore.search import load_candidates

    from lora_code.fw01_hooks import fw01_cfg
    from lora_code.tools import program_build
    fa = dict(fw01_cfg(run.cfg).get("arms") or {})
    group = int(fa.get("group") or 1)
    sb = run.cfg.get("sandbox", {}) or {}
    rows = []
    path = gd / "fw01_arms.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["cid"]] = r
    _ensure_screen(run, gd, ws, ev)
    if fa.get("script", True):
        tags = list(fa.get("script_tags") or ROTATION[group])     # script_tags: the E0 cost smoke runs one point
        for k, tag in enumerate(tags):
            cid = f"g{g:02d}_t{100 + k}_script_{tag}"
            if cid in done:
                if done[cid].get("grid_hash") != grid_hash():      # built by another script implementation
                    raise RuntimeError(f"fw01 script {cid} in {path} was built with grid/implementation hash "
                                       f"{done[cid].get('grid_hash')}, current {grid_hash()} ({IMPL_VERSION}); "
                                       "use a new run id rather than mixing the two")
                rows.append(done[cid])
                continue
            prog = script_program(tag)
            (gd / "programs").mkdir(parents=True, exist_ok=True)
            (gd / "programs" / f"{cid}.py").write_text(prog)
            # a fresh per-candidate tool budget (= an E_0 candidate's), whatever the E_0 sessions left over
            saved_b, saved_s = dict(ws.api.budget), dict(ws.api.spent)
            ws.api.budget["gpu_seconds"] = SCRIPT_GPU_S
            ws.api.spent["gpu_seconds"] = 0.0
            m0 = float(getattr(ws, "gpu_measured", 0.0))
            try:
                art, err = program_build(ws, prog, cid, timeout_s=int(sb.get("timeout_s", 1800)),
                                         mem_gb=int(sb.get("mem_gb", 16)), workdir=gd / "work" / cid)
                used = _charged(ws, cid)
                # charged = what the budget accountant booked (capped at the per-candidate budget); measured = the
                # uncapped GPU seconds (impl-00 round 2, codex MINOR-1)
                measured = float(getattr(ws, "gpu_measured", 0.0)) - m0
            finally:
                ws.api.budget.clear(); ws.api.budget.update(saved_b)      # noqa: E702
                ws.api.spent.clear(); ws.api.spent.update(saved_s)        # noqa: E702
            if _infra(err):
                raise RuntimeError(f"fw01 script {cid}: infrastructure failure, not recorded (rerun retries): "
                                   f"{err[:400]}")
            rows.append({"cid": cid, "arm": "script", "tuple": tag, "layers": list(TUPLES[tag][0]),
                         "alpha": TUPLES[tag][1], "artifact": art, "error": err, "grid_hash": grid_hash(),
                         "tool_gpu_seconds": round(used, 1), "tool_gpu_seconds_measured": round(measured, 1),
                         "tool_budget": SCRIPT_GPU_S})
            _append(path, rows[-1])
    for k, alpha in enumerate(fa.get("shorten") or []):            # lite S1 positive control (alphas)
        cid = f"g{g:02d}_t{110 + k}_shorten_{k}"
        if cid in done:
            if done[cid].get("grid_hash") != shorten_hash():
                raise RuntimeError(f"fw01 shorten {cid} in {path} was built by another implementation; new run id")
            rows.append(done[cid])
            continue
        prog = shorten_program(k, alpha)
        (gd / "programs").mkdir(parents=True, exist_ok=True)
        (gd / "programs" / f"{cid}.py").write_text(prog)
        saved_b, saved_s = dict(ws.api.budget), dict(ws.api.spent)
        ws.api.budget["gpu_seconds"] = SCRIPT_GPU_S
        ws.api.spent["gpu_seconds"] = 0.0
        try:
            art, err = program_build(ws, prog, cid, timeout_s=int(sb.get("timeout_s", 1800)),
                                     mem_gb=int(sb.get("mem_gb", 16)), workdir=gd / "work" / cid)
            used = _charged(ws, cid)
        finally:
            ws.api.budget.clear(); ws.api.budget.update(saved_b)      # noqa: E702
            ws.api.spent.clear(); ws.api.spent.update(saved_s)        # noqa: E702
        if _infra(err):
            raise RuntimeError(f"fw01 shorten {cid}: infrastructure failure, not recorded (rerun retries): {err[:400]}")
        rows.append({"cid": cid, "arm": "shorten", "alpha": float(alpha), "layers": shorten_layers(),
                     "artifact": art, "error": err, "grid_hash": shorten_hash(), "tool_gpu_seconds": round(used, 1),
                     "tool_budget": SCRIPT_GPU_S})
        _append(path, rows[-1])
    if fa.get("rerun_check") and fa.get("script", True):
        _rerun_check(run, g, gd, ws, rows, sb)       # 02 baseline list: same screen, rerun bit-identical
    n_rand = int(fa.get("random_like", 4) or 0)
    want_zero = bool(fa.get("zero_like"))
    if n_rand or want_zero:
        cands = sorted(load_candidates(run.rc, g).values(), key=lambda c: (c.thread, c.step))
        usable = [c for c in cands if c.artifact and not c.error and int((c.artifact or {}).get("modules") or 0) > 0]
    for k in range(n_rand):
        cid = f"g{g:02d}_random_{k}"
        if cid in done:
            rows.append(done[cid])
            continue
        if not usable:
            rows.append({"cid": cid, "arm": "random", "artifact": None, "paired_with": None,
                         "error": "no usable E_0 candidate in this group to pair with"})
            _append(path, rows[-1])
            continue
        src = usable[k % len(usable)]
        lo = ws.load_candidate(src.cid)
        seed = _seed("fw01", "random", group, k)
        rl = random_like(lo, seed, mock=run.rc.mock)
        ok, rep = ws.check(rl)
        p = ws.save_candidate(cid, rl) if ok else None
        src_n, new_n = per_module_norms(lo, run.rc.mock), per_module_norms(rl, run.rc.mock)
        worst = max((abs(new_n[m] - v) / max(v, 1e-30) for m, v in src_n.items()), default=0.0)
        rows.append({"cid": cid, "arm": "random", "paired_with": src.cid, "cycle": k >= len(usable), "seed": seed,
                     "artifact": {"cid": cid, "path": str(p) if p else None, "modules": len(rl.modules()),
                                  "max_rank": rl.max_rank(), "digest": rl.digest()} if ok else None,
                     "error": None if ok else f"checks failed: {rep.get('errors', [])[:3]}",
                     "max_rel_norm_mismatch": worst})
        _append(path, rows[-1])
    if want_zero:
        cid = f"g{g:02d}_zero_0"
        if cid in done:
            rows.append(done[cid])
        elif not usable:
            rows.append({"cid": cid, "arm": "zero", "artifact": None, "error": "no usable E_0 candidate"})
            _append(path, rows[-1])
        else:
            src = usable[0]
            z = zero_like(ws.load_candidate(src.cid), mock=run.rc.mock)
            p = ws.save_candidate(cid, z)
            rows.append({"cid": cid, "arm": "zero", "paired_with": src.cid,
                         "artifact": {"cid": cid, "path": str(p), "modules": len(z.modules()),
                                      "max_rank": z.max_rank(), "digest": z.digest()}, "error": None})
            _append(path, rows[-1])
    return {"group": group, "script": sum(1 for r in rows if r["arm"] == "script" and r.get("artifact")),
            "random": sum(1 for r in rows if r["arm"] == "random" and r.get("artifact")),
            "zero": sum(1 for r in rows if r["arm"] == "zero" and r.get("artifact")),
            "shorten": sum(1 for r in rows if r["arm"] == "shorten" and r.get("artifact")), "grid_hash": grid_hash()}


def _rerun_check(run, g: int, gd: Path, ws, rows: list, sb: dict) -> None:
    """Rebuild the first script point on the same screen under another cid and compare the LoRA digests (written to
    gen_XX/fw01_arms_checks.json; never a candidate). The first build's digest is the reference."""
    from lora_code.tools import program_build
    first = next((r for r in rows if r["arm"] == "script" and r.get("artifact")), None)
    out = gd / "fw01_arms_checks.json"
    if out.exists() and (json.loads(out.read_text()).get("script_rerun") or {}).get("grid_hash") == grid_hash():
        return              # done under the current implementation (an older check is redone)
    if first is None:       # nothing to rebuild: recorded as a failed check, never silent (impl-00 round 2, codex)
        bad = next((r for r in rows if r["arm"] == "script"), {})
        out.write_text(json.dumps({"script_rerun": {"tuple": bad.get("tuple"), "first": bad.get("cid"), "rerun": None,
                                                    "error": "no script artifact to rebuild: "
                                                             + str(bad.get("error") or "no script row")[:400],
                                                    "bit_identical": False, "grid_hash": grid_hash()}}, indent=1))
        return
    cid = f"g{g:02d}_t199_script_{first['tuple']}_rerun"
    saved_b, saved_s = dict(ws.api.budget), dict(ws.api.spent)
    ws.api.budget["gpu_seconds"] = SCRIPT_GPU_S
    ws.api.spent["gpu_seconds"] = 0.0
    m0 = float(getattr(ws, "gpu_measured", 0.0))
    try:
        art, err = program_build(ws, script_program(first["tuple"]), cid, timeout_s=int(sb.get("timeout_s", 1800)),
                                 mem_gb=int(sb.get("mem_gb", 16)), workdir=gd / "work" / cid)
        charged = _charged(ws, cid)
        measured = float(getattr(ws, "gpu_measured", 0.0)) - m0
    finally:
        ws.api.budget.clear(); ws.api.budget.update(saved_b)      # noqa: E702
        ws.api.spent.clear(); ws.api.spent.update(saved_s)        # noqa: E702
    d0, d1 = first["artifact"].get("digest"), (art or {}).get("digest")
    out.write_text(json.dumps({"script_rerun": {"tuple": first["tuple"], "first": first["cid"], "rerun": cid,
                                                "digest_first": d0, "digest_rerun": d1, "error": err,
                                                "bit_identical": bool(d0 and d0 == d1), "grid_hash": grid_hash(),
                                                "first_gpu_seconds_charged": first.get("tool_gpu_seconds"),
                                                "first_gpu_seconds_measured": first.get("tool_gpu_seconds_measured"),
                                                "rerun_gpu_seconds_charged": round(charged, 1),
                                                "rerun_gpu_seconds_measured": round(measured, 1)}}, indent=1))


def _append(path: Path, row: dict):
    with open(path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
