"""Shared plumbing of edit_code/extra: open a finished Paper A run (its locked run_config.yaml), a QuantProblem on the
run's layer cache / KL set, config files, and the budget-preserving bit moves used by the random and evolutionary
proposers."""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml  # noqa: E402

from edit_code.common import deep_merge, read_json, write_json  # noqa: E402
from edit_code.quant import schema, sizes  # noqa: E402
from edit_code.quant.spec import ModelSpec  # noqa: E402

# --format dequant: the fake-quant BF16 checkpoint with the full action space (AWQ-lite has no packed form)
DEQUANT_OVERRIDES = {"inference": "dequant", "candidates": {"format": "dequant"},
                     "action_space": {"packed": False, "quantizers": ["rtn", "gptq", "awq"]}}


def load_lock(run_dir: Path) -> dict:
    p = Path(run_dir) / "run_config.yaml"
    if not p.exists():
        raise SystemExit(f"{p} not found: --run-dir must be a Paper A run directory")
    return yaml.safe_load(p.read_text()) or {}


def open_run(run_dir, gpus: str | None = None, *, overrides: dict | None = None):
    """(RunConfig, cfg) of a finished run: the locked config, the given GPUs, cfg + mock_overrides (mock runs) +
    overrides. The run directory is the one given (the lock may hold another machine's path)."""
    from rsicore.config import RunConfig, resolve_model
    run_dir = Path(run_dir).resolve()
    lk = load_lock(run_dir)
    mock = bool(lk.get("mock"))
    mp = Path(str(lk.get("model_path") or ""))
    if not mock and not mp.exists():
        mp = resolve_model(lk["model"])
        if not mp.exists():
            raise SystemExit(f"model not found: {lk.get('model_path')} / {mp}")
    gl = [int(g) for g in str(gpus if gpus is not None else ",".join(map(str, lk.get("gpus") or [0]))).split(",")
          if g.strip() != ""]
    rc = RunConfig(paper="A", domain=lk["domain"], gens=int(lk.get("gens") or 1), run_id=lk["run_id"],
                   run_dir=run_dir, model=lk["model"], model_path=mp, seed=int(lk["seed"]), gpus=gl, mock=mock,
                   paper_cfg=lk["paper_cfg"])
    cfg = dict(lk["paper_cfg"])
    if mock:
        cfg = deep_merge(cfg, cfg.get("mock_overrides") or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return rc, cfg


def budget_gib(run_dir) -> float:
    b = read_json(Path(run_dir) / "baseline" / "budget.json")
    if not b:
        raise SystemExit(f"{run_dir}/baseline/budget.json not found (generation 0 not finished)")
    return float(b["gib"])


def alt_prep(run_dir, damp: float) -> Path:
    """(2026-12-03, Q_0* tuning) A prep dir for another GPTQ damping: the run's spec, diagnostics tables and calibration
    Hessians (symlinked / copied), and its OWN empty layer cache and herr cache -- the layer cache paths do not encode
    the damping, so the run's cache must not be shared. run_dir/extra/prep_damp<d>/."""
    import shutil
    src = Path(run_dir) / "prep"
    dst = Path(run_dir) / "extra" / f"prep_damp{damp:g}"
    (dst / "diagnostics").mkdir(parents=True, exist_ok=True)
    (dst / "cache").mkdir(parents=True, exist_ok=True)
    if (src / "spec.json").exists() and not (dst / "spec.json").exists():
        shutil.copy2(src / "spec.json", dst / "spec.json")
    for f in ("profile_table.json", "activation_table.json", "bytes_table.json", "meta.json", "hessian_table.json"):
        if (src / "diagnostics" / f).exists() and not (dst / "diagnostics" / f).exists():
            shutil.copy2(src / "diagnostics" / f, dst / "diagnostics" / f)
    if (src / "hessians").exists() and not (dst / "hessians").exists():
        os.symlink((src / "hessians").resolve(), dst / "hessians", target_is_directory=True)
    return dst


def make_problem(rc, cfg: dict, name: str, *, kl_dir=None, log=print, lend_editor: bool = True, prep_dir=None):
    """A QuantProblem on the run's layer cache (run_dir/prep) and budget, writing to run_dir/extra/<name>/.
    kl_dir: another KL set (traces.json + ref.jsonl, e.g. from heldout_traces.py); default the run's own.
    lend_editor: the editor role's GPU(s) also serve candidates (no editor runs here)."""
    from edit_code import mock as M
    from edit_code.common import gpu_layout
    from edit_code.problem import QuantProblem
    from rsicore import draws as D
    out = Path(rc.run_dir) / "extra" / name
    prob = QuantProblem(rc, cfg, tag=f"x_{name}", gen=0, out_dir=out,
                        prep_dir=Path(prep_dir) if prep_dir else Path(rc.run_dir) / "prep",
                        source_dir=None if rc.mock else Path(rc.model_path),
                        source_state=M.fresh_state(cfg["mock"]["base_quality"]) if rc.mock else None,
                        budget_gib=budget_gib(rc.run_dir), datasets=[D.train_dataset(rc)], log=log)
    if kl_dir:
        prob.kl_dir = Path(kl_dir).resolve()
        if not (prob.kl_dir / "traces.json").exists() or not (prob.kl_dir / "ref.jsonl").exists():
            raise SystemExit(f"--kl-dir {prob.kl_dir}: traces.json / ref.jsonl missing")
    if lend_editor:
        roles, _ = gpu_layout(rc, cfg)
        if roles["editor"] and not set(roles["editor"]) & set(roles["candidate"]):
            for g in roles["editor"]:      # one slot per GPU (candidate_group_size 1)
                prob.add_slot([g])
    prob.prepare()
    return prob


# ------------------------------------------------------------------------------------------------ config files
def read_config(path) -> dict:
    """A config file: an editor-style config ({"default": ...}), {"config": {...}} (an incumbent / record file) or a
    candidates.jsonl-style {"artifact": {"config": ...}}."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and "default" in d:
        return d
    for k in ("config",):
        if isinstance(d.get(k), dict) and "default" in d[k]:
            return d[k]
    art = d.get("artifact") if isinstance(d, dict) else None
    if isinstance(art, dict) and isinstance(art.get("config"), dict):
        return art["config"]
    raise SystemExit(f"{path}: no config found (expected a 'default' key)")


def config_files(items: list[str]) -> list[Path]:
    out = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            out += sorted(p.glob("*.json"))
        elif p.exists():
            out.append(p)
        else:
            raise SystemExit(f"{it}: not found")
    if not out:
        raise SystemExit("no config files given")
    return out


# ------------------------------------------------------------------------------------------------ spec / tables
def load_spec_tables(run_dir) -> tuple[ModelSpec, dict]:
    """The model spec and the diagnostics tables of generation 0 (CPU only, no layer cache)."""
    from edit_code.diagnostics import load_tables
    prep = Path(run_dir) / "prep"
    sp = read_json(prep / "spec.json")
    if not sp:
        raise SystemExit(f"{prep}/spec.json not found")
    tables = load_tables(prep / "diagnostics") or {}
    h = read_json(prep / "diagnostics" / "hessian_table.json")
    if h is not None:
        tables["hessian"] = h
    return ModelSpec.from_json(sp), tables


def action_space(cfg: dict) -> dict:
    return dict(schema.DEFAULT_ACTION_SPACE, **(cfg.get("action_space") or {}))


# ------------------------------------------------------------------------------------------------ bit moves
class BitSpace:
    """Configs as {unit: level} with one quantizer (default gptq): units are the group keys, or the tied pairs
    (qk + v, gdn_qkv + gdn_z) of the packed format; a level is (bits, group_size), or (16, 0) for BF16. A unit's levels
    are every packable (bits, group size) of the action space (group_sizes: which ones; default [group_size]) plus BF16,
    ordered by size, so "one level up" is the next larger setting (2026-12-01: the evolutionary search moves over the
    same bits AND group sizes as the editor; with one group size the levels are just the bit widths, as before).
    Sizes are exact (sizes.modules_bytes)."""

    def __init__(self, spec: ModelSpec, space: dict, budget_gib: float, *, quantizer: str = "gptq",
                 group_size: int = 128, group_sizes: list[int] | None = None):
        from edit_code.allocation import _units
        self.spec, self.space = spec, space
        self.q, self.gs = quantizer, int(group_size)
        self.gss = sorted({int(g) for g in (group_sizes or [group_size]) if int(g) in space["group_sizes"]}) \
            or [self.gs]
        self.packed = bool(space.get("packed"))
        self.units = _units(spec, self.packed)
        groups = spec.groups()
        self.levels, self.ubytes = {}, {}
        for u in self.units:
            mods = [m for k in u for m in groups[k]]
            lv = []
            for b in sorted(space["bits"]):
                for g in (self.gss if b < 16 else [0]):
                    s = {"bits": b, "group_size": g, "quantizer": self.q}
                    if b < 16 and self.packed and schema.setting_packable(mods, s):
                        continue
                    self.ubytes[(u, (b, g))] = sizes.modules_bytes(mods, s if b < 16 else {"bits": 16},
                                                                   spec.weight_dtype_bytes)
                    lv.append((b, g))
            self.levels[u] = sorted(lv, key=lambda x: (self.ubytes[(u, x)], x))
        self.budget = budget_gib * 2 ** 30
        top = {u: self.levels[u][-1] for u in self.units}
        tot = sizes.config_bytes(schema.normalize(self.to_config(top), spec, space), spec)["total_bytes"]
        self.const = tot - sum(self.ubytes[(u, top[u])] for u in self.units)

    def total(self, st: dict) -> int:
        return self.const + sum(self.ubytes[(u, st[u])] for u in self.units)

    def fits(self, st: dict) -> bool:
        return self.total(st) <= self.budget

    def setting(self, lv) -> dict:
        b, g = lv
        return {"bits": 16} if b >= 16 else {"bits": b, "group_size": g, "quantizer": self.q}

    def to_config(self, st: dict, note: str | None = None) -> dict:
        dflt = {"bits": 4, "group_size": self.gs, "quantizer": self.q}
        groups = {}
        for u in self.units:
            s = self.setting(st[u])
            if s == dflt:
                continue
            for k in u:
                groups[k] = dict(s)
        cfg = {"default": dflt, "groups": groups, "embed": "bf16", "lm_head": "bf16"}
        if note:
            cfg["note"] = note
        return cfg

    def from_config(self, config: dict) -> dict:
        """{unit: level} of any config: its (bits, group size) when the unit offers it, else the largest level that is
        not bigger (the quantizer is not kept)."""
        norm = schema.normalize(config, self.spec, self.space)
        groups = self.spec.groups()
        st = {}
        for u in self.units:
            mods = [m for k in u for m in groups[k]]
            want = 0
            for k in u:
                s = norm["groups"][k]
                b = int(s["bits"])
                ss = {"bits": 16} if b >= 16 else {"bits": b, "group_size": int(s.get("group_size") or self.gs),
                                                  "quantizer": self.q}
                want = max(want, sizes.modules_bytes(mods, ss, self.spec.weight_dtype_bytes))
            lv = self.levels[u]
            ok = [x for x in lv if self.ubytes[(u, x)] <= want]
            st[u] = ok[-1] if ok else lv[0]
        return st

    def uniform(self, bits: int = 4) -> dict:
        out = {}
        for u in self.units:
            lv = self.levels[u]
            want = (bits, self.gs) if bits < 16 else (16, 0)
            out[u] = want if want in lv else max((x for x in lv if x[0] <= bits), key=lambda x: self.ubytes[(u, x)],
                                                 default=lv[0])
        return out

    def _step(self, u, lv, d: int):
        levels = self.levels[u]
        i = levels.index(lv) + d
        return levels[i] if 0 <= i < len(levels) else None

    def mutate(self, st: dict, rng: random.Random, n_moves: int) -> dict | None:
        """EvoPress-style level switches at a fixed budget: n_moves times raise one random unit one level, then lower
        other random units one level each until the config fits again. None when no fitting config came out."""
        st = dict(st)
        for _ in range(n_moves):
            up = [u for u in self.units if self._step(u, st[u], +1) is not None]
            if not up:
                break
            u = rng.choice(up)
            st[u] = self._step(u, st[u], +1)
            tries = 0
            while not self.fits(st) and tries < 10 * len(self.units):
                tries += 1
                down = [v for v in self.units if v != u and self._step(v, st[v], -1) is not None]
                if not down:
                    return None
                v = rng.choice(down)
                st[v] = self._step(v, st[v], -1)
        return st if self.fits(st) else None


def write_config(path: Path, cfg: dict) -> None:
    write_json(Path(path), cfg)
