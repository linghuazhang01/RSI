#!/usr/bin/env python
"""Paper B orchestration: recursive self-written LoRA (plan/PLAN.md §4, RSI_LOOP_DESIGN §3).

  python -I lora_code/run.py --domain math --gens 5 --model qwen3.8-27b --seed 42 --gpus 0,1 --run-id B_math_s42 [--mock]

Data (2026-11-25: ONE fixed set): the training set = simple.screen_n (500) items of generation 0's draw of the training
pool simple_<d>_pool (rsicore.draws), the SAME items in every generation and for everything: the editor's train ids
(train_example / acts / train_loss, the raw LoRA's data), the current model's answers the editor reads
(screen_results / screen_output) and every candidate's evaluation. There is no separate gate set and no held-out test.
Generation g (editor M_g -> successor M_{g+1}; the target domain is --domain in every generation):
  [method.mode=edit, generation 0 only] raw LoRA (fixed `raw` recipe: the ONLY training of a run)
  -> the current model answers the 500 items once (decoding.screen = decoding.gate, n 4; the parent of generation 0 is
     M_0, scored in baseline/gate; a kept or adapter-served model is not scored again)
  -> inner search (editor = M_g on the main GPU with multi-LoRA; candidates built on the train GPU, hot-loaded for
     evaluation): every candidate ONE evaluation on the same 500 items, paired per item vs the current model
  -> accept the candidate with the LARGEST paired gain > 0 (gate.min_gain; gate.require_significant false by default;
     fallback: edit raw in gen 0 if it passes the same rule, else keep) -> merge into weights (gen_XX/model; edit: the
     LoRA replaces L_g) -> summary.
Every step is recorded in state.json (rsicore.state.RunState); rerunning the same run-id resumes.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "eval")]

from lora_code.common import (deep_merge, gate_fallback, gold_target,  # noqa: E402
                              adapter_rank_budget, gpu_layout, load_records, main_groups, main_server_args,
                              merge_mode, method_mode, prompt_text, read_json, render_messages,
                              role_gpus, server_lora_rank, tools_on_replicas, write_json)
from lora_code.common import INFRA_RETRIES, failure_class  # noqa: E402  (audit-01 #15)


# ============================================================================ servers
class Servers:
    """Live servers per slot ('main'); reused while the model is the same. 'main' = one replica per
    main GPU group (main_groups, 2026-11-20: data parallelism; every replica holds the same LoRAs): get() returns
    the first, replicas() all of them."""

    def __init__(self, rc, cfg, weights: bool = False):
        self.rc, self.cfg = rc, cfg
        self.live = {}
        # method.mode weights (2026-11-21): the first main group serves the current model (the editor, with vLLM
        # sleep mode); the other main groups are candidate slots (WeightSlots), one exported candidate each
        self.weights = bool(weights)

    @property
    def main_gpu_groups(self) -> list:
        groups = main_groups(self.rc, self.cfg)
        return groups[:1] if self.weights else groups

    @property
    def slot_groups(self) -> list:
        return main_groups(self.rc, self.cfg)[1:] if self.weights else []

    def get(self, slot: str, model_path, served: str):
        return self.replicas(slot, model_path, served)[0]

    def replicas(self, slot: str = "main", model_path=None, served: str | None = None) -> list:
        """All replicas of `slot` (started for model_path / served if given and different or not running)."""
        from rsicore.servers import VLLMServer, start_all
        cur = self.live.get(slot)
        if model_path is None:
            if cur is None:
                raise RuntimeError(f"no {slot} server running")
            return cur[1]
        if cur is not None and cur[0] == (str(model_path), served) and all(s.alive() for s in cur[1]):
            return cur[1]
        if cur is not None:
            for s in cur[1]:
                s.stop()
        sc = self.cfg.get("server", {})
        if slot != "main":
            raise ValueError(f"unknown server slot {slot!r} (Paper B has only 'main')")
        if self.rc.mock:   # mock_server.py takes none of vLLM's flags
            extra = ["--tasks", ",".join(sc["mock_tasks"])] if sc.get("mock_tasks") else []
        else:
            extra = main_server_args(self.cfg)
        srvs = [VLLMServer(model_path, served, g, enable_lora=True, max_loras=int(sc.get("max_loras", 8)),
                           max_lora_rank=server_lora_rank(self.cfg), extra_args=extra,
                           mock=self.rc.mock, mock_registry=self.rc.run_dir / "mock_registry.json", seed=self.rc.seed,
                           log_dir=self.rc.run_dir / "logs", sleep_mode=self.weights)
                for g in self.main_gpu_groups]
        start_all(srvs)
        self.live[slot] = ((str(model_path), served), srvs)
        return srvs

    def extra_main(self, model_path, served: str) -> list:
        """Temporary servers of model_path on the candidate slots (weights mode; e.g. the generation-0 gate
        scoring on every GPU); the caller stops them. Empty outside weights mode."""
        from rsicore.servers import VLLMServer, start_all
        if not self.slot_groups:
            return []
        extra = [] if self.rc.mock else main_server_args(self.cfg)
        srvs = [VLLMServer(model_path, served, g, extra_args=extra, mock=self.rc.mock,
                           mock_registry=self.rc.run_dir / "mock_registry.json", seed=self.rc.seed,
                           log_dir=self.rc.run_dir / "logs") for g in self.slot_groups]
        start_all(srvs)
        return srvs

    def stop(self, slot=None):
        for k in ([slot] if slot else list(self.live)):
            v = self.live.pop(k, None)
            if v is not None:
                for s in v[1]:
                    s.stop()


class WeightSlots:
    """method.mode weights (2026-11-21): a candidate weight edit cannot be hot-loaded like an adapter, so each one is
    exported (parent model + edit: only the shards with an edited tensor are rewritten, the rest hard-linked) and
    served on a free candidate slot (one GPU group), scored, then the server and the export are removed. Slots =
    the main groups after the first; while the editor sleeps its group is lent as one more (lend / reclaim)."""

    def __init__(self, run):
        self.run = run
        self.q: queue.Queue = queue.Queue()
        self.groups = None                          # the slot GPU groups, filled on first use (lazy)
        self._init_lock = threading.Lock()
        self.lent = None
        self.export_lock = threading.Lock()
        self.parent, self.store = None, None

    def _init(self):
        with self._init_lock:
            if self.groups is None:
                self.groups = [list(g) for g in self.run.servers.slot_groups]
                for g in self.groups:
                    self.q.put(g)

    @property
    def n(self) -> int:
        self._init()
        return len(self.groups) + (1 if self.lent is not None else 0)

    def set_parent(self, parent_dir, store) -> None:
        self.parent, self.store = Path(parent_dir), store

    def lend(self, gpus) -> None:
        self._init()
        if self.lent is None:
            self.lent = list(gpus)
            self.q.put(self.lent)

    def reclaim(self) -> None:
        """Take the lent group back once it is free (waits for a candidate running on it)."""
        if self.lent is None:
            return
        held = []
        while True:
            g = self.q.get()
            if g is self.lent:
                break
            held.append(g)
        for g in held:
            self.q.put(g)
        self.lent = None

    def score(self, name: str, path, ids_by_ds: dict, dirs_by_ds: dict,
              decoding: dict | None = None) -> dict:  # pragma: no cover - GPU path
        """decoding: the level's rsicore decoding dict (the same as the parent's; None = tasks.yaml greedy)."""
        from rsicore.evaluate import score_split
        from rsicore.servers import VLLMServer

        from lora_code.primitives.wedit import WeightEdit, edit_into_model
        if self.n == 0:
            raise RuntimeError("no candidate slot for a weight edit (needs a free main GPU group)")
        run = self.run
        g = self.q.get()
        mdir = run.rc.run_dir / "cand_models" / name
        try:
            with self.export_lock:              # one export at a time (train GPU + disk)
                edit_into_model(WeightEdit.load_raw(path), self.parent, mdir, store=self.store,
                                base_store=run.store(Path(run.rc.model_path)), device=run.train_device())
            srv = VLLMServer(mdir, name, g, extra_args=main_server_args(run.cfg),
                             seed=run.rc.seed, log_dir=run.rc.run_dir / "logs")
            srv.start()
            try:
                return {ds: score_split([srv.endpoint], name, ds, pool="pool", ids=ids, out_dir=dirs_by_ds[ds],
                                        decoding=decoding)
                        for ds, ids in ids_by_ds.items()}
            finally:
                srv.stop()
        finally:
            shutil.rmtree(mdir, ignore_errors=True)
            self.q.put(g)


class _WeightPhases:
    """inner_search phases in weights mode: the editor (current model) proposes, then sleeps (weights -> CPU RAM)
    while the step's candidates are exported and evaluated at the same time on every slot, its GPU group lent as one
    more; editor_phase() takes the group back and wakes it."""

    def __init__(self, run):
        self.run = run

    def editor_phase(self):
        self.run.wslots.reclaim()
        for s in self.run.servers.replicas("main"):
            s.wake_up()

    def eval_phase(self) -> int:
        ed = self.run.servers.replicas("main")[0]
        ed.sleep()
        self.run.wslots.lend(ed.gpu_ids)
        return max(1, self.run.wslots.n)


class _ReplicaPhases:
    """inner_search phases with several main replicas (2026-11-20): every thread proposes at once (thread k on
    replica k mod n), then the candidates are built and evaluated one at a time, each scoring job split over all
    replicas (the editor workspace serialises its tool calls). n > 1 (search.parallel_builds, 2026-11-21): up to n
    candidates (at most the number of replicas) are built and gate-evaluated at once; tool calls stay serialised by
    the workspace lock except tensor_compute."""

    def __init__(self, n: int = 1):
        self.n = max(1, int(n))

    def editor_phase(self):
        pass

    def eval_phase(self) -> int:
        return self.n


# ============================================================================ helpers
_SESSION_LOCK = threading.Lock()        # gen_XX/fw01_session.json writes


def mock_policy(seed: int, g: int, mode: str, *, skill: float, thread: int, editor: str | None = None,
                tensor_compute: bool = False, paper: bool = False):
    """The mock editor policy of one session (audit-02 #20): its thread and (E3(c)) its editor model passed
    explicitly, the skill of that editor (lora_code.mock.make_mock_policy)."""
    from lora_code import mock as M
    return M.make_mock_policy(seed, skill=skill, tag=f"g{g}", mode=mode, tensor_compute=tensor_compute, paper=paper,
                              thread=thread, editor=editor)


def requeue_infra_failures(gd: Path) -> list[str]:
    """audit-01 #15: drop the candidates.jsonl records whose failure class is infra (lora_code.common.failure_class),
    so inner_search (which skips every recorded cid) runs them again with the same cid and seed. Returns their cids."""
    p = Path(gd) / "candidates.jsonl"
    if not p.exists():
        return []
    keep, drop = [], []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            keep.append(line)
            continue
        if failure_class(r.get("error"), r.get("artifact"))[0] == "infra":
            drop.append(str(r.get("cid")))
        else:
            keep.append(line)
    if drop:
        tmp = p.with_name(f"candidates.jsonl.requeue{threading.get_ident()}")
        tmp.write_text("".join(x + "\n" for x in keep))
        tmp.replace(p)
        print(f"[lora_code] re-running {len(drop)} candidate(s) that failed for infrastructure reasons: {drop}",
              flush=True)
    return drop


def limit_ids(ids, n):
    ids = sorted(ids)
    return ids[: int(n)] if n else ids


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


class Run:
    def __init__(self, rc, cfg):
        from rsicore.state import RunState
        self.rc, self.cfg = rc, cfg
        self.st = RunState(rc.run_dir)
        self._gate_lock = threading.Lock()       # gen_XX/gate.json while candidates are gated at once (2026-11-21)
        self.servers = Servers(rc, cfg, weights=method_mode(cfg) == "weights")
        self.wslots = WeightSlots(self) if method_mode(cfg) == "weights" else None
        self.registry = rc.run_dir / "mock_registry.json"
        self.target = rc.domain
        # dataset (2026-11-25): tds = simple_<d>_pool; the fixed training set (fixed_ids: generation 0's draw) is
        # everything the run touches: train ids, the current model's answers and every candidate's evaluation. The
        # "gate" level holds the same dataset and items (gds = tds), so its parent records are the screen records.
        from rsicore import draws as _dr
        self.tds = _dr.train_dataset(rc)
        self.gds = self.tds
        self.mcfg = cfg.get("mock", {})
        self.mode = method_mode(cfg)
        self.merge_mode = "adapter" if self.mode == "edit" else merge_mode(cfg)
        self.budget_rank = adapter_rank_budget(cfg)
        self.gate_fallback = gate_fallback(cfg)
        self._stores = {}
        self._hf = {}

    # ------------------------------------------------------------------ models
    @property
    def chain(self) -> bool:
        """mode=edit: one LoRA, trained once (generation 0) and edited by the model in every generation.
        M_g = M_0 + L_g served as an adapter on the M_0 server (no merge); candidates replace L_g."""
        return self.mode == "edit"

    @property
    def adapter(self) -> bool:
        """scratch + merge.mode adapter (2026-11-22): M_g = M_0 + C_g, C_g the cumulative LoRA (every accepted delta
        rank-concatenated), served as an adapter on the M_0 server; never merged. Candidates are deltas on M_g
        (Evaluator.set_base composes them). Unlike chain, nothing is trained and candidates do not replace C_g."""
        return self.mode == "scratch" and self.merge_mode == "adapter"

    @property
    def on_m0(self) -> bool:
        """M_g is served as an adapter on the one M_0 server (mode=edit, or scratch + merge.mode adapter)."""
        return self.chain or self.adapter

    def served(self, g: int) -> str:
        return "m0" if self.on_m0 else f"m{g}"

    def current_lora(self, g: int):
        """(LoRA, name, file) of the adapter that makes M_g on M_0, from generation g-1's model.json: mode=edit L_g,
        merge.mode adapter the cumulative C_g. None if g == 0 or no LoRA has been accepted yet (M_g = M_0)."""
        if not self.on_m0 or g == 0:
            return None
        info = read_json(self.gdir(g - 1) / "model.json") or {}
        if not info.get("lora_file"):
            return None
        f = Path(info["lora_file"])
        return self.load_lora(f), info["lora"], f

    def editor_name(self, g: int) -> str:
        """Model name of M_g on the main server: the current LoRA's adapter name in mode=edit."""
        cur = self.current_lora(g)
        return cur[1] if cur else self.served(g)

    def model_path(self, g: int) -> Path:
        if g == 0 or self.on_m0:
            return Path(self.rc.model_path)
        info = read_json(self.gdir(g - 1) / "model.json")
        if info is None:
            raise RuntimeError(f"generation {g - 1} has no model.json (run it first)")
        return Path(info["path"])

    def quality_value(self, name: str):
        """Raw mock registry value of `name` (float or per-domain dict; 0.7 if absent); None outside mock."""
        if not self.rc.mock:
            return None
        from rsicore.mock_quality import unwrap
        v = unwrap((read_json(self.registry, {}) or {}).get(name))
        return 0.7 if v is None else v

    def quality(self, name: str) -> float | None:
        """Scalar mock quality (mean over the five domains) of `name`; None outside mock."""
        if not self.rc.mock:
            return None
        from rsicore.mock_quality import scalar
        return scalar(self.quality_value(name))

    def quality_of(self, name: str, domain: str) -> float | None:
        if not self.rc.mock:
            return None
        from rsicore.mock_quality import resolve
        return resolve(self.quality_value(name), domain=domain)

    def set_quality(self, name: str, q) -> None:
        reg = read_json(self.registry, {}) or {}
        reg[name] = {k: round(float(v), 6) for k, v in q.items()} if isinstance(q, dict) else round(float(q), 6)
        write_json(self.registry, reg)

    def store(self, path: Path, device: str | None = None):
        """Weight store of `path` on the train GPU, or (device, 2026-11-22: a main replica's GPU with
        gpu_layout.tools_on_replicas) on that GPU; all share the run's SVD cache."""
        if self.rc.mock:
            from lora_code.mock import MockStore
            return self._stores.setdefault("mock", MockStore())
        key = str(path) if device is None else f"{path}@{device}"
        if key not in self._stores:
            from lora_code.primitives.weights import WeightStore
            dev = device or (self.train_device() if self.cfg.get("train", {}).get("store_on_gpu", True) else "cpu")
            self._stores[key] = WeightStore(path, device=dev, cache_dir=self.rc.run_dir / "cache")
        return self._stores[key]

    def hf(self, path: Path, device: str | None = None):
        """HF model of `path` on the train GPU(s), or (device, 2026-11-22) a whole copy on that one GPU."""
        if self.rc.mock:
            return None
        key = str(path) if device is None else f"{path}@{device}"
        if key not in self._hf:
            from lora_code.primitives.train import HFModel
            tc = self.cfg.get("train", {})
            self._hf[key] = HFModel(path, self.store(path, device), device=device or self.train_device(),
                                    devices=([device] if device else
                                             [f"cuda:{g}" for g in role_gpus(self.rc, self.cfg, "train")]),
                                    micro_batch=tc.get("micro_batch"),
                                    dtype=tc.get("dtype", "bfloat16"), max_len=int(tc.get("max_len", 4096)),
                                    seed=self.rc.seed)
            self._hf[key].base_store = self.store(Path(self.rc.model_path))   # weight edits' toward_base ops
        return self._hf[key]

    def train_device(self) -> str:
        """First GPU of the train role: weight store, diagnostics, merge, HF model inputs."""
        return f"cuda:{role_gpus(self.rc, self.cfg, 'train')[0]}"

    def release_hf(self, devices_only: bool = False):
        """Free the HF models (devices_only, 2026-11-22: only the copies on the main replicas' GPUs, keys
        '<path>@<device>') and the replica GPUs' weight stores (their cached fp32 weights; a workspace still holding
        one reloads from disk on use)."""
        for k in [k for k in self._hf if not devices_only or "@" in k]:
            self._hf.pop(k).release()
        for k in [k for k in self._stores if "@" in k]:
            st = self._stores.pop(k)
            lock = getattr(st, "_lru_lock", None)
            if lock is not None:
                with lock:
                    st._lru.clear()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def gdir(self, g: int) -> Path:
        from rsicore.records import gen_dir
        return gen_dir(self.rc, g)

    def load_lora(self, path: Path):
        """A saved LoRA, or in weights mode a saved weight edit (accepted candidates)."""
        if self.mode == "weights":
            if self.rc.mock:
                from lora_code.mock import MockWeightEdit
                return MockWeightEdit.from_json(read_json(path))
            from lora_code.primitives.wedit import WeightEdit
            return WeightEdit.load_raw(path)
        if self.rc.mock:
            from lora_code.mock import MockLoRA
            return MockLoRA.from_json(read_json(path))
        from lora_code.primitives.lora import LoRA
        return LoRA.load_raw(path)

    def save_lora(self, lo, path_noext: Path) -> Path:
        if self.rc.mock:
            p = path_noext.with_suffix(".json")
            write_json(p, lo.to_json())
        else:
            p = path_noext.with_suffix(".safetensors")
            lo.save_raw(p)
        return p

    def lora_file(self, path_noext: Path) -> Path | None:
        for ext in (".json", ".safetensors"):
            p = path_noext.with_suffix(ext)
            if p.exists():
                return p
        return None

    def raw_file(self, gd: Path, rj: dict) -> Path:
        """File of the raw LoRA described by raw.json `rj` (its "file", else the raw LoRA of gd)."""
        if rj.get("file"):
            return Path(rj["file"])
        return self.lora_file(gd / "baselines" / "raw_lora")

    def stack(self, g: int) -> list:
        if self.chain or self.mode == "weights":   # edit: LoRAs replace each other; weights: dense edits, no adapters
            return []
        out = []
        for k in range(g):
            p = self.lora_file(self.gdir(k) / "accepted_lora")
            if p is not None:
                out.append((k, self.load_lora(p)))
        return out

    # ------------------------------------------------------------------ ids / data
    def fixed_ids(self) -> list:
        """The fixed training set: the screen role of generation 0's draw (simple.screen_n items of the training pool,
        the eval / test items excluded; rsicore.draws), eval.limit items of it when set (mock runs only: a real run
        refuses eval.limit, audit-01 #11, because it silently truncates the screen / training set)."""
        from rsicore import draws
        from lora_code.fw01_hooks import screen_ids
        lim = (self.cfg.get("eval") or {}).get("limit")
        if lim and not getattr(self.rc, "mock", False):
            raise RuntimeError(f"eval.limit {lim} in a real run would truncate the fixed set / FW-01 screen; it is for "
                               "mock runs only (audit-01 #11)")
        own = screen_ids(self.cfg)               # FW-01 E2: the screen group's ids (fw01.screen_ids_file)
        if own is not None:
            return limit_ids(own, lim)
        return limit_ids(draws.ids(self.rc, 0, self.tds, "screen"), lim)

    def level_ids(self, g: int) -> dict:
        """Every level holds the fixed training set (screen = full = gate: one scoring per model, shared by the
        levels through Evaluator._cache_level)."""
        ids = {self.tds: self.fixed_ids()}
        return {"screen": ids, "full": dict(ids), "gate": dict(ids)}

    def gate_level(self) -> dict:
        return {self.tds: self.fixed_ids()}

    def train_data_mode(self, g: int) -> str:
        """Answers are sampled (train_data.mode) only when something is trained: the raw LoRA of mode=edit in
        generation 0. Otherwise 'gold', no sampling: the train items only feed activation statistics and
        api.train_example."""
        if self.chain and g == 0:
            return self.cfg.get("train_data", {}).get("mode", "self_correct")
        return "gold"

    def build_train_data(self, dataset, ids, out_path: Path, *, endpoint=None, served=None, mode="gold"):
        """{id: {messages, target, source}} for train ids. Sampling modes sample the current model on the train
        items (train_data: 4 samples at 0.7 / 0.8 / top_k 20, the run seed) and keep the first correct sample
        (rejection sampling). 'self_correct' (default since 2026-11-20): an item with no correct sample gets no
        target and is skipped by training; 'self_correct_then_gold': it gets the gold response instead;
        'gold': gold responses only, no sampling. messages = the evaluator's own prompt messages (the same
        chat-format request the model is scored with)."""
        got = read_json(out_path)
        if got is not None:
            return got
        recs = load_records(dataset, ids)
        selfs = {}
        tc = self.cfg.get("train_data", {})
        if mode in ("self_correct", "self_correct_then_gold") and endpoint:
            from rsicore.evaluate import score_split
            n = int(tc.get("samples", 4))
            eps = endpoint if isinstance(endpoint, (list, tuple)) else [endpoint]
            er = score_split(eps, served, dataset, pool="pool", ids=list(ids), out_dir=out_path.parent / "train_samples",
                       extra=["--n", str(n)], temperature=float(tc.get("temperature", 0.7)),
                       top_p=float(tc.get("top_p", 0.8)), top_k=tc.get("top_k", 20), seed=self.rc.seed,
                       mock=self.rc.mock)
            for r in er.records:
                outs = r.get("raw_output")
                outs = outs if isinstance(outs, list) else [outs]
                for o, s in zip(outs, r.get("sample_scores") or []):
                    if s is not None and s >= 1 and o:
                        selfs[r["id"]] = o
                        break
        ex = {}
        for i in ids:
            it = recs.get(i)
            if it is None:
                continue
            try:
                msgs = render_messages(dataset, it)
            except Exception:  # noqa: BLE001
                continue
            tgt, src = selfs.get(i), "self"
            if tgt is None and mode in ("gold", "self_correct_then_gold"):
                tgt, src = gold_target(dataset, it), "gold"
            ex[i] = {"messages": msgs, "target": tgt, "source": src if tgt else None}
        for i in ids:  # every train id stays allowed, even without a target
            ex.setdefault(i, {"messages": [], "target": None, "source": None})
        write_json(out_path, ex)
        return ex

    # ------------------------------------------------------------------ evaluator / workspace factories
    def decodings(self) -> dict:
        """{level: rsicore decoding dict | None} of the scoring stages (paper config `decoding`, 2026-11-21; null
        seeds = the run's --seed); None = tasks.yaml greedy."""
        from rsicore.config import stage_decoding
        return {lv: stage_decoding(self.cfg, lv, self.rc.seed) for lv in ("screen", "full", "gate")}

    def evaluator(self, g, out_dir, srv, served, ids, store):
        from lora_code.evaluator import Evaluator
        return Evaluator(self.rc, self.cfg, out_dir=out_dir, endpoint=srv.endpoint, served=served, server=srv,
                         decoding=self.decodings(),
                         replicas=self.servers.replicas("main"),
                         ids=ids, target_dataset=self.tds, gate_dataset=self.gds, store=store,
                         mock=self.rc.mock,
                         registry=self.registry,
                         parent_quality=self.quality_value(self.editor_name(g) if self.adapter else served),
                         max_loaded=int(self.cfg.get("server", {}).get("max_loras", 8)) - 2,
                         weights_scorer=self.wslots.score if (self.wslots is not None and not self.rc.mock) else None)

    def workspace(self, out_dir, ev, store, hf, train, budget, prefix, stack=(), diag=None,
                  raw=None, raw_info=None, base_lora=None):
        from lora_code.primitives.train import TrainData
        from lora_code.tools import Workspace
        return Workspace(mock=self.rc.mock, store=store, train=TrainData(train), cfg=self.cfg, out_dir=out_dir,
                         evaluator=ev, hf=hf, stack=stack, budget=budget,
                         name_prefix=prefix, diagnostics=diag, seed=self.rc.seed, mode=self.mode, raw=raw,
                         raw_info=raw_info, base_store=self.store(Path(self.rc.model_path)), base_lora=base_lora)

    # ================================================================== baseline
    def baseline(self):
        """M_0 on the fixed training set (decoding.gate, the reference of generation 0's candidates; adopted by the
        generation-0 evaluator, so M_0 is sampled once)."""
        from rsicore import draws
        bdir = self.rc.run_dir / "baseline"
        draws.ensure_gate(self.rc)            # the eval / test sets are excluded from the pool draw
        draws.draw_gen(self.rc, 0, target=self.target)
        if self.rc.mock and not (read_json(self.registry, {}) or {}).get(self.served(0)):
            self.set_quality(self.served(0), float(self.mcfg.get("base_quality", 0.6)))
        key = "baseline/gate"
        from lora_code.rse_bridge import hooks as _rse_hooks   # iter-0 (rse): reuse M_0's S answers of an earlier launch
        _RH = _rse_hooks(self.cfg)
        if _RH is not None:
            _RH.adopt_baseline(self)
        if not self.st.done(key):
            gate = self.gate_level()
            self.servers.get("main", self.model_path(0), self.served(0))
            tmp = self.servers.extra_main(self.model_path(0), self.served(0))   # weights mode: the slots too
            eps = [s.endpoint for s in self.servers.replicas("main") + tmp]
            from rsicore.evaluate import score_split
            raw = {ds: score_split(eps, self.served(0), ds, pool="pool", ids=ids, out_dir=bdir / "gate" / ds,
                                   mock=self.rc.mock, decoding=self.decodings()["gate"]).records
                   for ds, ids in gate.items()}
            res = {}
            for ds in gate:
                recs = [{"id": x.get("id"), "score": x.get("score")} for x in raw[ds]]
                sc = [x["score"] for x in recs if x["score"] is not None]
                m = mean_or_none(sc)
                se = (sum((x - m) ** 2 for x in sc) / max(len(sc) - 1, 1) / max(len(sc), 1)) ** 0.5 if sc else None
                res[ds] = {"score": m, "n": len(recs), "n_scored": len(sc), "se": se, "records": recs}
            write_json(bdir / "gate_scores.json", res)
            for s in tmp:
                s.stop()
            self.st.mark(key, {ds: {"score": v["score"]} for ds, v in res.items()})

    # ================================================================== one generation
    def generation(self, g: int):
        from rsicore import draws

        rc, cfg, st = self.rc, self.cfg, self.st
        gd = self.gdir(g)
        P = f"gen{g:02d}"
        parent, served = self.model_path(g), self.served(g)
        draws.draw_gen(rc, 0, target=self.target)        # the one draw (generation 0): the fixed training set
        ids = self.level_ids(g)
        train_ids = self.fixed_ids()
        st.mark(f"{P}/draw", {"train": len(train_ids)}) if not st.done(f"{P}/draw") else None
        store = self.store(parent)
        stack = self.stack(g)
        cur = self.current_lora(g)                        # on M_0, g >= 1: (L_g / C_g, name, file) or None
        edit_later = self.chain and g > 0                 # mode=edit after generation 0: no training at all
        # diagnostics show mode=edit's current LoRA; scratch (merged or adapter) the per-generation accepted deltas
        diag_stack = [(g - 1, cur[0])] if (cur and self.chain) else stack
        base = cur[0] if (cur and self.adapter) else None   # merge.mode adapter: C_g (current model = M_0 + C_g)
        if base is not None and not rc.mock:              # W_g = W_0 + B_C A_C for the diagnostics (fp32 overlay)
            from lora_code.primitives.weights import OverlayStore
            store = OverlayStore(store, base)

        def main_srv():
            return self.servers.get("main", parent, served)

        # ---- train data (sampled answers only when the raw LoRA is trained, see train_data_mode)
        tmode = self.train_data_mode(g)
        tdata = None
        if not st.done(f"{P}/train_data"):
            srv = main_srv() if tmode != "gold" else None
            ex = self.build_train_data(self.tds, train_ids, gd / "train_data.json", mode=tmode,
                                       endpoint=[s.endpoint for s in self.servers.replicas("main")] if srv else None,
                                       served=served)
            st.mark(f"{P}/train_data", {"n": len(ex), "with_target": sum(1 for e in ex.values() if e["target"]),
                                        "self": sum(1 for e in ex.values() if e["source"] == "self")})
            tdata = {k: ex[k] for k in sorted(ex)}         # = the file's (sorted) order, not read back (~72k items)
        if tdata is None:
            tdata = read_json(gd / "train_data.json")

        # ---- diagnostics
        from lora_code import diagnostics as D
        if self.rc.mock:
            from lora_code.mock import mock_diagnostics
            diag = D.load_or_compute(gd / "diagnostics.json", lambda: mock_diagnostics(store, diag_stack, rc.seed))
        else:
            def real_diag():
                from contextlib import nullcontext
                hf = self.hf(parent)
                tt = ["\n\n".join(m["content"] for m in e["messages"]) for e in list(tdata.values())[:64] if e["messages"]]
                with (hf.applied(base) if base is not None else nullcontext()):   # adapter mode: HF model = M_g
                    return D.compute(store, diag_stack, base_store=self.store(Path(rc.model_path)), hf=hf,
                                     target_texts=tt,
                                     svd_k=int(cfg.get("diagnostics", {}).get("svd_k", 8)), device=self.train_device())
            diag = D.load_or_compute(gd / "diagnostics.json", real_diag)
        st.mark(f"{P}/diagnostics", {"rows": diag["n_modules"]}) if not st.done(f"{P}/diagnostics") else None

        # the programs' budget: GPU-seconds of acts / train_loss (there is no evaluate budget, 2026-11-23)
        budget = {"gpu_seconds": float(cfg.get("budget", {}).get("gpu_seconds", 7200))}
        from lora_code.fw01_hooks import fw01_cfg as _fwc, sessions_only as _so
        if _so(cfg):   # audit-02 #10 / audit-01 #5: per-session build budget (Workspace keeps one ledger per session)
            budget = {"gpu_seconds": float(_fwc(cfg).get("session_build_gpu_seconds", 900))}
        state = {}

        def get_ev():
            """Evaluator on the main server; knows the raw LoRA once it exists (also after a resume)."""
            if "ev" not in state:
                srv = main_srv()
                ev = self.evaluator(g, gd, srv, served, ids, store)
                if cur:   # parent / editor = M_0 + L_g (mode=edit) or M_0 + C_g (merge.mode adapter)
                    ev.set_parent(cur[0], cur[1])
                if self.adapter:   # candidates are deltas on M_g: served as C_g (+) delta
                    ev.set_base(base, self.budget_rank)
                if self.wslots is not None:   # weights mode: the slots export edits of M_g (also on a resume that
                    self.wslots.set_parent(parent, self.store(parent))   # skips the search)
                state.update(ev=ev, srv=srv)
                # the current model's records on the fixed set first (adopted from an earlier scoring of the same
                # model when there is one): the raw LoRA's points and the search then read them, never re-sample
                self.gate_reference(gd, ev, g)
            ev = state["ev"]
            info = read_json(gd / "baselines" / "raw.json")
            if not edit_later and info and info.get("name") and ev.raw_name != info["name"]:
                # (edit_later: RAW = the current LoRA = the parent, no separate vs_raw)
                f = self.raw_file(gd, info)
                if f is not None and not ev.known(info["name"]):
                    ev.register(self.load_lora(f), info["name"])
                ev.raw_name = info["name"]
            return ev

        def ctx_objects():
            """(evaluator, editor workspace). In mode=edit the workspace holds the raw LoRA (step raw first)."""
            ev = get_ev()
            if "ws" in state:
                return ev, state["ws"]
            raw, raw_info = None, None
            if self.mode == "edit":
                rj = read_json(gd / "baselines" / "raw.json")
                if rj is None:
                    raise RuntimeError(f"{P}: mode=edit needs the raw LoRA (step {P}/raw) before the workspace")
                raw = self.load_lora(self.raw_file(gd, rj))
                raw_info = dict(rj["train"], source=rj.get("source", "trained"))
            ws = self.workspace(gd, ev, self.store(parent), self.hf(parent), tdata, budget, f"g{g:02d}", stack=stack,
                                diag=diag, raw=raw, raw_info=raw_info, base_lora=base)
            ws.build_api()
            state["ws"] = ws
            return ev, ws

        from lora_code import baselines as BL

        # ---- raw LoRA (mode=edit): the LoRA the editor edits. Generation 0: trained with the `raw` recipe;
        # later generations: the current LoRA L_g (or generation 0's raw LoRA while none was accepted).
        raw = None
        if self.chain and edit_later and not st.done(f"{P}/raw"):
            r0 = read_json(self.gdir(0) / "baselines" / "raw.json") or {}
            if cur:
                rj = {"name": cur[1], "file": str(cur[2]), "source": "current", "check_ok": True,
                      "train": dict(r0.get("train") or {}, trained_in_generation=0, edited_generations=g)}
            else:
                rj = dict(r0, source="generation-0 raw (none accepted yet)",
                          file=str(self.raw_file(self.gdir(0), r0)))
            write_json(gd / "baselines" / "raw.json", rj)
            st.mark(f"{P}/raw", {"name": rj["name"], "source": rj["source"]})
        if self.chain:
            if not st.done(f"{P}/raw"):
                rrec, n_raw, rgb = BL.raw_recipe(cfg)
                ev = get_ev()
                bws = self.workspace(gd, ev, store, self.hf(parent), tdata, {"gpu_seconds": rgb},
                                     f"g{g:02d}", stack=stack)
                rids = BL.subset_ids(bws.train.ids(), n_raw, rc.seed)
                lo, info = BL.train_lora(bws, rrec, rgb, seed=rc.seed, ids=rids)
                info.update({"n_train": len(rids), "rank": int(rrec["rank"])})
                self.save_lora(lo, gd / "baselines" / "raw_lora")
                ok, chk = bws.check(lo)
                pts = {lvl: BL.point(bws, lo, "raw", lvl) for lvl in ("screen", "full")}
                gate = ev.run(bws.lora_name(lo), "gate") if ok else None
                rj = {"name": bws.lora_name(lo), "train": info, "check_ok": ok,
                      "check_errors": chk.get("errors", [])[:10], "points": pts,
                      "gate": {ds: r["score"] for ds, r in (gate or {}).items()}}
                rj["source"] = "trained"
                rj["file"] = str(self.raw_file(gd, rj))
                write_json(gd / "baselines" / "raw.json", rj)
                st.mark(f"{P}/raw", {"name": rj["name"], "n_train": rj["train"].get("n_train"),
                                     "screen": ((rj.get("points") or {}).get("screen") or {}).get("score")})
            raw = read_json(gd / "baselines" / "raw.json")

        # ---- inner search
        ranked = None
        if not st.done(f"{P}/search"):
            ranked = self.search(g, gd, ctx_objects, diag, budget, raw)
            st.mark(f"{P}/search", {"candidates": len(ranked), "built": sum(1 for c in ranked if c.artifact),
                                    "best": ranked[0].cid if ranked else None})
        from lora_code import fw01_hooks as FW
        if FW.sessions_only(cfg):
            # FW-01: nothing is gated, accepted or merged; the baselines of E2 are built on the same screen and
            # workspace, then the candidates are scored offline (fw01.score)
            if not st.done(f"{P}/fw01_arms") and FW.fw01_cfg(cfg).get("arms"):
                from fw01.arms import build_arms
                ev, ws = ctx_objects()
                info = build_arms(self, g, gd, ws, ev)
                st.mark(f"{P}/fw01_arms", info)
            self.release_hf()
            return
        # ---- gate
        if not st.done(f"{P}/gate"):
            from rsicore.search import load_candidates, ranked as rank_fn
            if ranked is None:
                ranked = rank_fn(load_candidates(rc, g).values())
            ev, ws = ctx_objects()
            ref = self.gate_reference(gd, ev, g)
            fallback = "keep" if edit_later else self.gate_fallback
            # every candidate was gate-evaluated during the search (the only flow): the largest passing paired gain
            acc = self.accept_best_gate(gd, ranked)
            if acc is not None:
                lo = ws.load_candidate(acc.cid)
                rec = {"source": "llm", "cid": acc.cid, "name": ws.lora_name(lo) if lo.modules() else None,
                       "gate_reference": ref["kind"]}
            elif fallback == "raw":
                lo = self.load_lora(self.raw_file(gd, raw))
                ok, info = (self.gate_check(ev, ws, lo, ref) if raw.get("check_ok")
                            else (False, {"reasons": ["raw LoRA failed checks"]}))
                if ok:
                    rec = {"source": "raw_fallback", "cid": None, "name": raw["name"], "gate": info,
                           "gate_reference": ref["kind"]}
                else:
                    lo, rec = None, {"source": "keep", "cid": None, "name": None, "gate_reference": ref["kind"],
                                     "reason": "no candidate and no raw LoRA passed the gate",
                                     "fallback_gate": info}
            else:
                lo, rec = None, {"source": "keep", "cid": None, "name": None, "gate_reference": ref["kind"],
                                 "reason": "no candidate passed the gate (fallback: keep)"}
            if lo is not None and lo.modules():
                self.save_lora(lo, gd / "accepted_lora")
                g_res = ev.run(rec["name"], "gate")
                rec["gate_scores"] = {ds: r["score"] for ds, r in g_res.items()}
            write_json(gd / "accepted.json", rec)
            st.mark(f"{P}/gate", {"source": rec["source"], "cid": rec.get("cid")})
        acc = read_json(gd / "accepted.json")

        # (2026-11-22) the search is over: free the HF copies on the main replicas' GPUs (tools_on_replicas) before
        # the merge
        self.release_hf(devices_only=True)

        # ---- merge -> M_{g+1}
        if self.adapter and not st.done(f"{P}/merge"):
            # merge.mode adapter: nothing is merged. C_{g+1} = C_g (+) accepted delta, rebuilt by the same deterministic
            # composition the evaluator served it with (Evaluator.compose: same fp32 inputs, same budget), i.e. the
            # adapter the gate scored, kept under the accepted candidate's adapter name; rejected -> C_g stays.
            lf = self.lora_file(gd / "accepted_lora")
            if lf is not None:
                from lora_code.primitives.lora import compose_cumulative
                C = compose_cumulative(base, self.load_lora(lf), self.budget_rank)
                self.save_lora(C, gd / "cumulative_lora")
                info = {"path": str(parent), "merge_mode": "adapter", "lora": acc["name"],
                        "lora_file": str(self.lora_file(gd / "cumulative_lora")), "source": "adapter (C_g + accepted)",
                        "components": [k for k, _ in stack] + [g], "max_rank": int(C.max_rank()),
                        "modules": len(C.modules()), "recompressed": C.meta.get("recompressed")}
            elif cur:
                info = {"path": str(parent), "merge_mode": "adapter", "lora": cur[1], "lora_file": str(cur[2]),
                        "source": "keep (current adapter)", "components": [k for k, _ in stack]}
            else:
                info = {"path": str(parent), "merge_mode": "adapter", "lora": None, "lora_file": None,
                        "source": "keep (original model)", "components": []}
            if rc.mock:
                info["quality"] = self.quality_value(info["lora"] or served)
            write_json(gd / "model.json", info)
            st.mark(f"{P}/merge", {"merged": False, "merge_mode": "adapter", "lora": info["lora"],
                                   "source": info["source"]})
        if self.chain and not st.done(f"{P}/merge"):
            lf = self.lora_file(gd / "accepted_lora")
            if lf is not None:     # accepted: L_{g+1} = the accepted LoRA (it replaces L_g)
                info = {"path": str(parent), "lora": acc["name"], "lora_file": str(lf), "source": acc["source"]}
            elif cur:              # nothing accepted: L_{g+1} = L_g
                info = {"path": str(parent), "lora": cur[1], "lora_file": str(cur[2]), "source": "keep (current LoRA)"}
            else:
                info = {"path": str(parent), "lora": None, "lora_file": None, "source": "keep (original model)"}
            if rc.mock:
                info["quality"] = self.quality_value(info["lora"] or served)
            write_json(gd / "model.json", info)
            st.mark(f"{P}/merge", {"merged": False, "lora": info["lora"], "source": info["source"]})
        if not st.done(f"{P}/merge"):
            lf = self.lora_file(gd / "accepted_lora")
            if lf is None:
                write_json(gd / "model.json", {"path": str(parent), "source": "parent (no accepted LoRA)"})
                if rc.mock:
                    self.set_quality(self.served(g + 1), self.quality_value(served))
                info = {"merged": False}
            elif rc.mock:   # successor inherits the per-domain qualities of M_g + accepted LoRA
                lo = self.load_lora(lf)
                q = lo.quality(self.quality_value(served), salt=acc["name"], target=self.target)
                self.set_quality(self.served(g + 1), q)
                write_json(gd / "model.json", {"path": str(parent), "source": "mock merge", "quality": q,
                                               "lora": acc["name"]})
                info = {"merged": True, "quality": q}
            else:
                lo = self.load_lora(lf)
                dev = self.train_device() if cfg.get("merge", {}).get("gpu", True) else "cpu"
                if getattr(lo, "kind", "lora") == "weights":   # weights mode: write the edited weights
                    from lora_code.primitives.wedit import edit_into_model
                    rep = edit_into_model(lo, parent, gd / "model", store=store,
                                          base_store=self.store(Path(rc.model_path)), device=dev)
                    rels = [v.get("rel_change", 0.0) for v in (rep.get("modules") or {}).values()]
                    stat = {"max_rel_change": max(rels) if rels else 0.0}
                else:
                    from lora_code.primitives.lora import merge_into_model
                    rep = merge_into_model(lo, parent, gd / "model", store=store, device=dev)
                    stat = {"max_realised_rel_err": rep["max_realised_rel_err"]}
                write_json(gd / "model.json", {"path": str(gd / "model"), "source": "merged", "lora": acc["name"], **stat})
                info = {"merged": True, **stat}
            st.mark(f"{P}/merge", info)

        # ---- shown items, summary
        if not st.done(f"{P}/summary"):
            ev = state.get("ev")
            shown = {}
            for p in [gd / "shown.json"]:
                shown = read_json(p, {}) or {}
            if ev is not None:
                for ds, s in ev.shown.items():
                    shown[ds] = sorted(set(shown.get(ds, [])) | s)
            shown.update(self.shown_from_feedback(gd))
            if shown:                               # a record of the items shown in feedback (never re-drawn:
                write_json(gd / "shown.json", shown)   # every screen comes from the clean pool)
            info = self.summarize(g, gd)
            from rsicore.records import update_summary
            update_summary(rc, g, info)
            st.mark(f"{P}/summary", {"accepted": info.get("accepted", {}).get("source")})
        # (2026-11-22) the next generation works on M_{g+1}: free this generation's HF models (else each generation
        # left one 52 GB model on the train GPU)
        self.release_hf()

    def stall(self, g: int) -> int:
        """Consecutive generations up to g whose gate kept the current model (accepted.json source 'keep')."""
        n = 0
        for k in range(g, -1, -1):
            acc = read_json(self.gdir(k) / "accepted.json") or {}
            if acc.get("source") != "keep":
                break
            n += 1
        return n

    def shown_from_feedback(self, gd: Path) -> dict:
        """Items whose content appeared in feedback files (target errors), recomputed from disk so a resumed run
        still records them."""
        shown = {}
        for p in sorted((gd / "feedback").glob("*.json")):
            fb = (read_json(p, {}) or {}).get("screen") or {}
            fb = fb.get("feedback") or {}
            for e in (fb.get("target") or {}).get("errors") or []:
                if e.get("dataset") and e.get("id"):
                    shown.setdefault(e["dataset"], set()).add(e["id"])
        return {k: sorted(v) for k, v in shown.items()}

    # ------------------------------------------------------------------ search
    def eval_parallelism(self, ev) -> int:
        """Candidates built / gate-evaluated at once outside mode=weights (2026-11-21): the number of main replicas when
        search.parallel_builds is on and there are several, else 1 (one after another, as before)."""
        from lora_code.tools import search_settings
        n_rep = len(ev.endpoints)
        return n_rep if (self.mode != "weights" and n_rep > 1 and search_settings(self.cfg)["parallel_builds"]) else 1

    def search(self, g, gd, ctx_objects, diag, budget, raw=None):
        from rsicore.editor import Editor, editor_kwargs, editor_settings
        from rsicore.search import inner_search

        from lora_code import diagnostics as D
        from lora_code.prompts import ContextRenderer, system_prompt, task_text
        from lora_code.prompts import screen_text
        from lora_code.tools import (editor_chat_tools, editor_mock_policy, paper_tools_enabled, program_build, program_dry_check,
                                     screen_tools_enabled, search_settings, tensor_compute_enabled)
        rc, cfg = self.rc, self.cfg
        ev, ws = ctx_objects()
        from lora_code.rse_bridge import hooks as _rse_hooks
        RH = _rse_hooks(cfg)
        rse_on = RH is not None
        rse_guard = None
        if rse_on:                  # iter-0: the access guard on every id-taking workspace tool (rse/guard.py)
            from rse.guard import install_workspace_guard
            rse_guard = RH.guard_for(cfg)
            install_workspace_guard(ws, rse_guard)
            ws.lineage_on = True    # iter-1: sandbox lineage (lora_code.tools) is recorded for rse launches only
        if tools_on_replicas(cfg) and not ws.devs:
            # (2026-11-22) only for the search: editor session k runs its tools on replica k mod n's GPU (an HF copy
            # of the current model and a weight store there), in the order of the editor endpoints; the copies load
            # now, one after another, outside any budget (the gate / a resumed generation never load them)
            parent = self.model_path(g)
            devs = [{"server": srv, "lock": threading.RLock(),
                     "hf": None if rc.mock else self.hf(parent, device=f"cuda:{srv.gpu_ids[0]}"),
                     "store": None if rc.mock else self.store(parent, device=f"cuda:{srv.gpu_ids[0]}")}
                    for srv in ev.replicas]
            from lora_code.fw01_hooks import fw01_cfg as _fc
            if _fc(cfg).get("editor_interleave") and len(devs) > 1:
                # audit-02 #18: Workspace.dev_index is thread mod len(devs); 2n entries where j -> replica (j // 2) mod n
                # (the same objects and lock twice) put the E3(c) pair (2k, 2k+1) on one replica's tool GPU, the replica
                # its editor talks to (fw01_hooks.replica_index)
                devs = [devs[(j // 2) % len(devs)] for j in range(2 * len(devs))]
            ws.set_devices(devs)
            ws.warm_devices()
        if rse_on and hasattr(RH, "before_proposals"):
            # rchain (review round 2, item 12a): the editor replicas and the tool copies are warm; the proposals (and
            # their timers) start only when the generation's probe service is ready as well
            RH.before_proposals(cfg)
        sc = cfg.get("search", {})
        ss = search_settings(cfg)
        # one step (8 sessions x 1 step): no session sees this generation's other candidates, so
        # each is told its index and to use search_history / the archive to differ from earlier generations
        hist_tool = int(editor_settings(cfg).get("tool_rounds") or 0) > 0 and editor_settings(cfg).get("history_tool", True)
        rawinfo = None
        if raw:
            rp = (raw.get("points") or {}).get("screen") or {}
            tr = raw.get("train") or {}
            rawinfo = {"n_train": tr.get("n_train"), "rank": tr.get("rank"), "steps": tr.get("steps") or tr.get("steps_done"),
                       "target_gain": rp.get("target_gain"), "source": raw.get("source"), "gen": g}
        from lora_code import fw01_hooks as FW
        rp = FW.rp_on(cfg)
        ctx = ContextRenderer(task_text=task_text(gen=g, target=self.target, dataset=self.tds,
                                                  n_train=len(ws.train.ids()), raw_info=rawinfo, rp=rp),
                              rp=rp,
                              diag_text=D.render(diag, adapter=self.adapter),
                              archive_text=(self.archive(g, read_tools=bool(hist_tool),
                                                         max_chars=int(sc.get("archive_chars", 30000)))
                                            if sc.get("archive", True) else ""),
                              budget_fn=lambda: ws.budget_status(), timeout_s=int(cfg.get("sandbox", {}).get("timeout_s", 1800)),
                              sessions=ss["threads"] if ss["steps"] == 1 and ss["threads"] > 1 else None,
                              history_tool=bool(hist_tool))
        # the gate rule as configured (2026-11-21): its item count, and whether the raw LoRA is the fallback (mode=edit,
        # generation 0)
        gate_n = len(((getattr(ev, "ids", None) or {}).get("gate") or {}).get(self.gds) or []) or None
        raw_fb = not (self.chain and g > 0) and self.gate_fallback == "raw"
        sysmsg = system_prompt(cfg, budget=budget, mode=self.mode, gate_n=gate_n, raw_fallback=raw_fb)
        editor = self.editor_name(g)   # M_g: in mode=edit the current LoRA's adapter on the M_0 server (pinned)
        editor = self.fw01_editor(ev, editor)   # FW-01 E3(c): M_0 + editor adapter / zero adapter (else unchanged)
        # mock: with the tensor tool on, thread 1 of a scratch search uses api.tensor_compute (a T-handle vector into
        # rank1 + LoRA factors), so a mock run exercises it end to end (paper + screen tools on: thread 1 uses the
        # paper-style recipe instead)
        # audit-02 #20 (Codex M10): one mock policy per session, told its thread and its editor model explicitly (the
        # RP diagnosis follow-up message has no thread tag), with the skill of THAT editor (E3(c): per arm)
        mock_kw = dict(tensor_compute=self.mode == "scratch" and tensor_compute_enabled(cfg),
                       paper=self.mode in ("scratch", "weights") and paper_tools_enabled(cfg) and screen_tools_enabled(cfg))
        swap = callable(editor)                 # E3(c): two editor models interleaved in one launch
        # 2026-11-21: Qwen3 thinking + the tool loop (editor.tool_rounds; 0 = one call per candidate) with run_python
        # on the workspace's exploration api (no raw_lora / GPU tools, no budget spent) and read_record
        # search_history (2026-11-21): every candidate of the earlier generations' searches, besides this step's
        past = {k: self.gdir(k) for k in range(g) if (self.gdir(k) / "candidates.jsonl").exists()}
        tools = editor_chat_tools(ws, cfg, past=past)
        rse_assign, rse_tools, rse_seeds, rse_reps = {}, {}, {}, {}
        if rse_on:                  # iter-0: thread -> arm (balanced per replica), per-arm chat tools behind the guard
            rse_assign = RH.assign_arms(cfg, ss["threads"], len(ev.endpoints))
            RH.write_allocation(gd, cfg, rse_assign, rc.seed)   # iter-1: the fixed allocation, before any session
            rse_tools = {a: RH.chat_tools_for(ws, cfg, a, rse_guard, tools) for a in RH.arms(cfg)}
        ekw = editor_kwargs(cfg, server_args=main_server_args(cfg))

        def policy_for(th):
            if not rc.mock:
                return None
            name = editor(th) if swap else editor
            if rse_on:
                return editor_mock_policy(RH.mock_policy(mock_policy(rc.seed, g, self.mode, skill=self.quality(name) or 0.7,
                                                                     thread=th, **mock_kw), th, rse_assign[th]), cfg)
            return editor_mock_policy(mock_policy(rc.seed, g, self.mode, skill=self.quality(name) or 0.7, thread=th,
                                                  editor=name if swap else None, **mock_kw), cfg)

        rcp = rp and FW.recipient_on(cfg)     # E3(c): the same recipient wording for both arms (audit-01 #23)
        diag_kw = ({"diagnosis_first": FW.RECIPIENT_DIAGNOSIS_FIRST if rcp else FW.DIAGNOSIS_FIRST,
                    "diagnosis_done": FW.DIAGNOSIS_DONE} if rp else {})
        n_rep = len(ev.endpoints)
        session = self.fw01_session(gd) if FW.fw01_cfg(cfg) else None

        def editor_factory(th):
            k = FW.replica_index(cfg, th, n_rep)     # audit-02 #18: E3(c) pairs share a replica
            name = editor(th) if swap else editor
            if session is not None:              # per thread: editor model, replica, physical GPU ids
                reps = list(getattr(ev, "replicas", None) or [])
                srv = reps[k] if k < len(reps) else None
                session["threads"][str(th)] = {
                    "editor": name, "replica": k, "endpoint": ev.endpoints[k],
                    "gpu_ids": [int(x) for x in (getattr(srv, "gpu_ids", None) or [])] if srv is not None else None,
                    "tool_device": f"replica {k}" if tools_on_replicas(cfg) else "train GPU"}
                self.write_fw01_session(gd, session)
            policy = policy_for(th)
            validator = None
            if os.environ.get("RSI_API_CONTRACT_V2") == "1" and policy is None:
                def validator(code, ctx):
                    return program_dry_check(ws, code, ctx["cid"],
                                             timeout_s=int(sb.get("timeout_s", 1800)),
                                             mem_gb=int(sb.get("mem_gb", 16)),
                                             workdir=gd / "drycheck" / ctx["cid"],
                                             require_nonempty=os.environ.get("RSI_API_CONTRACT_V3") == "1")
            th_sys, th_seed, th_tools, rse_kw = sysmsg, rc.seed + 1000 * g + th, tools, {}
            if rse_on:              # iter-0: the arm's system prompt / tools, independent seed, note check
                from rse.note import check_program as _note_check
                arm = rse_assign[th]
                th_sys, th_seed, th_tools = RH.system_for(sysmsg, cfg, arm), RH.editor_seed(cfg, rc.seed, th), rse_tools[arm]
                rse_kw = {"submission_validator": lambda code, ctx: _note_check(code)}
                rse_seeds[th], rse_reps[th] = th_seed, k
                RH.write_session(gd, cfg, rse_assign, rse_seeds, rse_reps)
            made[th] = Editor(ev.endpoints[k], name, system_prompt=th_sys, seed=th_seed,
                              transcript=gd / "editor" / f"thread_{th}.jsonl", mock_policy=policy, tools=th_tools,
                              program_validator=validator, **rse_kw,
                              **({**ekw, "max_runtime_repairs": 4} if os.environ.get("RSI_API_CONTRACT_V3") == "1" else ekw), **diag_kw)
            return made[th]
        made: dict = {}

        sb = cfg.get("sandbox", {})
        attempts: dict[str, int] = {}

        def build(program, cid):
            # audit-01 #15: an infrastructure failure is retried with the same cid and program (INFRA_RETRIES times);
            # a program failure, no submission or an exhausted budget is the candidate's result
            for k in range(1 + INFRA_RETRIES):
                art, err = program_build(ws, program, cid, timeout_s=int(sb.get("timeout_s", 1800)),
                                         mem_gb=int(sb.get("mem_gb", 16)), workdir=gd / "work" / cid)
                attempts[cid] = k + 1
                if failure_class(err, art)[0] != "infra" or k == INFRA_RETRIES:
                    if rse_on:      # iter-0: a submission without a valid construction note is rejected; note frozen
                        th = int(str(cid).split("_t", 1)[1].split("_", 1)[0])
                        return RH.after_build(gd, cid, th, rse_assign.get(th, "none"), program, art, err)
                    return art, err
                print(f"[lora_code] {cid}: infrastructure failure, build attempt {k + 2}/{1 + INFRA_RETRIES}: "
                      f"{str(err).splitlines()[0][:200]}", flush=True)

        SESSION_KEYS = ("explore_gpu_s", "build_gpu_s", "budget_exhausted")

        def failed_cost(cid):
            # audit-02 #10 (moderator 2026-12-05): a failed candidate's record keeps its session's budget use too
            # (rsicore.search merges this into Candidate.cost of failed builds; built ones carry it in the artifact)
            rec = ws.session_record(cid) if hasattr(ws, "session_record") else {}
            return {k: rec[k] for k in SESSION_KEYS if k in rec}
        build.failed_cost = failed_cost

        # every built candidate gets ONE evaluation on the fixed training set (decoding.gate) paired vs the current
        # model, whose records are computed once per generation (gate_reference = its screen records); the result is
        # recorded in gen_XX/gate.json at once, so later steps / generations see it. score = the paired gain.
        gref = self.gate_reference(gd, ev, g)
        hidden = FW.sessions_only(cfg)

        def screen(art, cid):
            if hidden:                  # FW-01: no score during the search; candidates are scored offline
                return None, {}
            ok, info = self.gate_check(ev, ws, ws.load_candidate(art["cid"]), gref)
            fb = {"gate": self.gate_feedback(ok, info, self.gds)}
            self.record_gate(gd, cid, fb["gate"])
            return fb["gate"].get("gain"), fb

        n_rep = len(ev.endpoints)
        if self.mode == "weights":
            # candidates are scored on the slots while the editor sleeps: the current model's references first (all
            # levels hold the fixed training set and share one scoring)
            parent = self.model_path(g)
            self.wslots.set_parent(parent, self.store(parent))
            for lv in ("screen", "full", "gate"):
                ev.run(None, lv)
            phases, parallel = _WeightPhases(self), 2
        else:
            # several replicas: all threads propose at once, then the builds + gate evaluations run one at a time, or
            # (search.parallel_builds, 2026-11-21) up to one per replica at once
            phases, parallel = (_ReplicaPhases(self.eval_parallelism(ev)), 2) if n_rep > 1 else (None, 1)
        if screen_tools_enabled(cfg):
            # the current model's own answers on the screen items (once per generation): a summary in every step's
            # context, the details through api.screen_results / screen_output / acts(source='own')
            sd = self.reference_screen(gd, ev)
            ws.screen = sd
            ctx.screen_text = screen_text(sd["summary"], rp=rp, recipient=rcp)
        if session is not None and FW.screen_ids(cfg) is not None:
            # audit-01 #11: the screen whitelist bound by hash (ids + item texts); a relaunch on another screen fails
            # item texts = the processed records (lora_code.common.load_records: prompt, reference), so the scoring
            # side recomputes the same hash from the same file
            bind = FW.screen_binding(cfg, load_records(self.tds, FW.screen_ids(cfg)),
                                     strict=not getattr(rc, "mock", False))   # mock: items_missing, no hard fail
            old = session.get("screen")
            if old and {k: old.get(k) for k in ("ids_sha256", "items_sha256")} != \
                    {k: bind.get(k) for k in ("ids_sha256", "items_sha256")}:
                raise RuntimeError(f"fw01 screen changed since this generation started: recorded {old}, now {bind} "
                                   "(audit-01 #11)")
            session["screen"] = bind
            self.write_fw01_session(gd, session)
        # audit-01 #15: candidates recorded with an infrastructure failure are run again (inner_search skips every
        # recorded cid); the editor transcript does not replay such a failure either (rsicore.editor)
        requeued = requeue_infra_failures(gd)
        if session is not None and requeued:
            session.setdefault("requeued", []).append({"ts": time.strftime("%F %T"), "cids": requeued})
            self.write_fw01_session(gd, session)
        from lora_code.fw01_hooks import sessions_only as _fw01_sessions_only
        if rse_on:                  # iter-0 (plan §2.1 check 2): tools called with held-out ids must refuse
            RH.write_session(gd, cfg, rse_assign, rse_seeds, rse_reps)
            RH.guard_selfcheck(ws, {a: t for a, t in rse_tools.items()}, rse_guard, gd, cfg)
        ranked = inner_search(rc, g, editor_factory=editor_factory, render_context=ctx, build_fn=build, screen_fn=screen,
                              threads=ss["threads"], steps=ss["steps"], max_candidates=ss["max_candidates"],
                              parallel=parallel, phases=phases, isolate=_fw01_sessions_only(cfg))
        if session is not None:                  # the failure class of every candidate (audit-01 #15)
            for c in ranked:
                cls, why = failure_class(c.error, c.artifact)
                prev = (session.get("candidates") or {}).get(c.cid) or {}
                ed = made.get(c.thread)          # one proposal per session (steps 1): the editor's last stats are its
                st = getattr(ed, "last_stats", None) if (ed is not None and ss["steps"] == 1) else None
                budget = {k: (c.artifact if c.error is None and c.artifact else c.cost or {}).get(k, prev.get(k))
                          for k in SESSION_KEYS}
                session.setdefault("candidates", {})[c.cid] = {
                    "failure_class": cls, "detail": why, "thread": c.thread, **budget,
                    "build_attempts": attempts.get(c.cid, prev.get("build_attempts")),
                    "editor_infra_retries": ((st or {}).get("infra_retries", 0) if isinstance(st, dict)
                                             else prev.get("editor_infra_retries"))}
            self.write_fw01_session(gd, session)
        return ranked

    # ------------------------------------------------------------------ FW-01 session record
    @staticmethod
    def fw01_session(gd: Path) -> dict:
        """gen_XX/fw01_session.json (FW-01 runs): screen = fw01_hooks.screen_binding (audit-01 #11), threads = per
        editor session {editor, replica, endpoint, gpu_ids, tool_device} (audit-02 #18), candidates = per cid
        {failure_class, detail, thread, build_attempts, editor_infra_retries} (audit-01 #15), requeued = cids re-run
        after an infrastructure failure."""
        rec = read_json(gd / "fw01_session.json") or {}
        rec.setdefault("threads", {})
        return rec

    @staticmethod
    def write_fw01_session(gd: Path, rec: dict) -> None:
        with _SESSION_LOCK:
            write_json(gd / "fw01_session.json", rec)

    def fw01_editor(self, ev, default: str):
        """FW-01 E3(c) editor switch (lora_code/fw01_hooks.py). Returns the editor's served name, or a function
        thread -> name when two editors are interleaved in one launch (fw01.editor_interleave: even threads = the
        editor adapter, odd threads = the zero adapter). fw01.editor_adapter = M_0 + that adapter writes the candidates
        (served by name on the M_0 replicas; the model being edited, its screen answers and the tools stay M_0);
        fw01.editor_zero_like = a zero adapter with the modules and ranks of that LoRA (true = of editor_adapter): the
        E_0 arm on the same LoRA decoding path. Nothing set: the default editor."""
        from lora_code.fw01_hooks import fw01_cfg
        fc = fw01_cfg(self.cfg)
        path, zero = fc.get("editor_adapter"), fc.get("editor_zero_like")
        if not path and not zero:
            return default
        if self.on_m0 or self.mode != "scratch":
            raise RuntimeError("fw01 editor switch needs method.mode scratch with merge.mode merge (served on M_0)")
        from fw01.arms import zero_like

        def serve(lo, name, what):
            if not ev.known(name):
                ev.register(lo, name, full=True)
            ev.pinned.add(name)
            ev.ensure_loaded(name)
            print(f"[lora_code] fw01 editor {name}: {what}", flush=True)
            return name
        names = {}
        if path:
            names["adapter"] = serve(self.load_lora(Path(path)), str(fc.get("editor_adapter_name") or "editor_adapter"),
                                     str(path))
        if zero:
            src = Path(path) if zero is True else Path(zero)
            names["zero"] = serve(zero_like(self.load_lora(src), mock=self.rc.mock), "editor_zero_like",
                                  f"zero adapter with the modules / ranks of {src}")
        if fc.get("editor_interleave"):
            if len(names) != 2:
                raise RuntimeError("fw01.editor_interleave needs both editor_adapter and editor_zero_like")
            return lambda th: names["adapter"] if th % 2 == 0 else names["zero"]
        if len(names) != 1:
            raise RuntimeError("fw01: editor_adapter and editor_zero_like together need editor_interleave: true")
        return next(iter(names.values()))

    def archive(self, g: int, *, read_tools: bool = True, max_chars: int = 30000) -> str:
        """Experience channel (RSI_LOOP_DESIGN §1.1; structured 2026-11-22): per earlier generation a header (accepted,
        best gains, the then-current model's own screen answers) and one row per candidate, failures included
        (prompts.archive_row: what it is, gate result, error, note). read_tools (read_record / search_history reach
        earlier generations): full programs are read on demand; else the best program of each generation is quoted
        (3000 chars) as before. max_chars: the rows of the oldest generations are dropped first to fit."""
        if g == 0:
            return ""
        from rsicore.chat_tools import _gate_outcomes
        from rsicore.search import load_candidates, ranked

        from lora_code.prompts import ARCHIVE_HEAD, ARCHIVE_READ, archive_row
        blocks = []
        for k in range(g):
            cs = ranked(load_candidates(self.rc, k).values())
            acc = read_json(self.gdir(k) / "accepted.json", {}) or {}
            gate_every = (read_json(self.gdir(k) / "gate.json", {}) or {}).get("rule", "").startswith("gate_every")
            gates = _gate_outcomes(self.gdir(k))
            head = [f"- generation {k}: accepted={acc.get('source')} {acc.get('cid') or ''}; "
                    f"{len(cs)} candidates; best " + ("paired gate gains " if gate_every else "scores ") +
                    ", ".join(f"{c.cid}={c.score:.4f}" for c in cs[:3] if c.score is not None)]
            rs = (read_json(self.gdir(k) / "reference_screen.json", {}) or {}).get("summary") or {}
            if rs.get("n_items"):                   # the then-current model's own screen answers (2026-11-21)
                head.append(f"  current model on that generation's screen: accuracy {rs.get('accuracy')} over "
                            f"{rs['n_items']} items x {rs.get('samples_per_item')} samples, correct-count "
                            f"distribution {rs.get('correct_counts')}, truncation {rs.get('truncation_rate')}")
            rows = ["  " + json.dumps(archive_row(c, gates.get(c.cid)), ensure_ascii=False, default=str)
                    for c in sorted(cs, key=lambda c: c.cid)]
            if not read_tools and cs and cs[0].program:
                rows.append(f"  best program of generation {k}:\n```python\n{cs[0].program[:3000]}```")
            blocks.append((k, head, rows))
        tail = [ARCHIVE_READ] if read_tools else []

        def text(drop: int) -> str:
            out = [ARCHIVE_HEAD]
            for i, (k, head, rows) in enumerate(blocks):
                out += head + (rows if i >= drop else
                               [f"  ({len(rows)} rows omitted for length" +
                                (f"; search_history(gen={k}) lists them)" if read_tools else ")")])
            return "\n".join(out + tail)
        drop = 0
        while drop < len(blocks) - 1 and len(text(drop)) > max_chars:
            drop += 1
        return text(drop)

    # ------------------------------------------------------------------ reference screen (2026-11-21)
    def reference_screen(self, gd, ev) -> dict:
        """The current model's own answers on the fixed training set (decoding.screen: thinking, n 4), scored ONCE per generation (the evaluator's parent cache, keyed by the decoding) and shared by
        every session: {"records": {ds: [run_eval records with every sample's text and thinking]}, "items": {ds: {id:
        {prompt, reference, messages}}}, "summary": screen_view.summary}. gen_XX/reference_screen.json keeps the
        summary for later generations (search_history, archive)."""
        from rsicore import screen_view as SV
        from rsicore.evaluate import incomplete_reason
        ev.run(None, "screen")
        recs = ev.full_records(None, "screen")
        # audit-02 #19: the RP screen summary and the script arm's wrong / right groups read only complete records;
        # an item still missing or incomplete after rsicore.evaluate's retries stops the generation (rerun retries)
        n_exp = int((ev.level_decoding("screen") or {}).get("n") or 0) or None
        bad = []
        for ds, want in sorted((ev.ids.get("screen") or {}).items()):
            rs = recs.get(ds)
            if rs is None:
                bad.append(f"{ds}: no records")
                continue
            got = {str(r.get("id")) for r in rs}
            bad += [f"{ds}/{i}: no record" for i in sorted({str(x) for x in want} - got)]
            bad += [f"{ds}/{r.get('id')}: {incomplete_reason(r, n_exp)}" for r in rs if incomplete_reason(r, n_exp)]
        if bad:
            raise RuntimeError(f"the current model's screen is incomplete ({len(bad)} item(s), e.g. {bad[:5]}): the "
                               "screen tools and the script arm need every item complete (audit-02 #19)")
        items = {}
        for ds, rs in recs.items():
            items[ds] = {}
            for i, it in load_records(ds, [r["id"] for r in rs]).items():
                try:
                    msgs = render_messages(ds, it)
                except Exception:  # noqa: BLE001
                    msgs = []
                items[ds][i] = {"prompt": prompt_text(ds, it), "messages": msgs,
                                "reference": it.get("reference") if it.get("reference") is not None else gold_target(ds, it)}
        summ = SV.summary(recs, items, examples=3)
        if read_json(gd / "reference_screen.json") is None:
            write_json(gd / "reference_screen.json", {"summary": summ, "decoding": ev.level_decoding("screen")})
        return {"records": recs, "items": items, "summary": summ}

    @staticmethod
    def gate_feedback(ok: bool, info: dict, gds: str) -> dict:
        """The editor-visible gate result of one candidate (gate per candidate, 2026-11-21): statistics and item ids
        only (keys as rsicore.chat_tools.GATE_STATS reads them from gen_XX/gate.json)."""
        sc = info.get("scores") or {}
        out = {"passed": bool(ok), "accuracy": sc.get(gds), "reference_accuracy": info.get("reference_score"),
               "gain": info.get("paired_gain"), "ci": info.get("paired_ci"), "n": info.get("gate_n"),
               "broken": info.get("broken"), "fixed": info.get("fixed"), "broken_ids": info.get("broken_ids"),
               "fixed_ids": info.get("fixed_ids"), "reasons": list(info.get("reasons") or [])}
        return {k: v for k, v in out.items() if v is not None}

    def record_gate(self, gd, cid: str, fb: dict) -> None:
        """Append / replace one candidate's gate result in gen_XX/gate.json during the search (submissions shape)."""
        with self._gate_lock:
            p = gd / "gate.json"
            log = read_json(p) or {"submissions": []}
            log["submissions"] = [x for x in log["submissions"] if x.get("cid") != cid]
            log["submissions"].append({"cid": cid, "passed": bool(fb.get("passed")), "info": fb,
                                       "t": time.strftime("%Y-%m-%dT%H:%M:%S")})
            log["submissions"].sort(key=lambda x: str(x.get("cid")))
            log["rule"] = "gate_every_candidate: the passing candidate with the largest paired gain is accepted"
            write_json(p, log)

    def accept_best_gate(self, gd, cands):
        """End of a generation: among the candidates whose gate result passed (min_gain, CI with require_significant), the largest paired gain wins (ties: the earlier cid); None when none passed. Marks it in
        gen_XX/gate.json ("accepted")."""
        by = {c.cid: c for c in cands}
        log = read_json(gd / "gate.json") or {"submissions": []}
        ok = [x for x in log["submissions"] if x.get("passed") and x["cid"] in by
              and (x.get("info") or {}).get("gain") is not None
              and float(x["info"]["gain"]) > 0]       # a candidate that changes nothing is never accepted (min_gain 0)

        best = sorted(ok, key=lambda x: (-float(x["info"]["gain"]), x["cid"]))[0] if ok else None
        log["accepted"] = best["cid"] if best else None
        for x in log["submissions"]:
            x["accepted"] = best is not None and x["cid"] == best["cid"]
        write_json(gd / "gate.json", log)
        return by[best["cid"]] if best else None

    # ------------------------------------------------------------------ gate
    def gate_reference(self, gd, ev, g: int) -> dict:
        """Reference of the gate: always the current model (2026-11-23; mode=edit after generation 0: M_0 + the
        current LoRA): {"kind": "parent", "scores": {dataset: gate score}}. The parent's gate scores are computed once
        per generation, or (2026-11-24) taken from an earlier scoring of the same model (parent_gate_source), so the
        fixed training set is not sampled again for a model that was already scored on it."""
        pg = read_json(gd / "parent_gate.json")
        if pg is None:
            src = self.parent_gate_source(g)
            if src is not None and ev.adopt_parent("gate", src[1], layout=src[0]):
                print(f"[lora_code] gen {g}: current model's gate records reused from "
                      f"{src[1].relative_to(self.rc.run_dir)}", flush=True)
            pg = {ds: r["score"] for ds, r in ev.run(None, "gate").items()}
            write_json(gd / "parent_gate.json", pg)
        return {"kind": "parent", "scores": pg}

    def parent_gate_source(self, g: int) -> tuple[str, Path] | None:
        """(layout, dir) of an earlier gate scoring of M_g, the same model on the same gate items with the same
        decoding (2026-11-24), for Evaluator.adopt_parent; None = score it:
        - g = 0: M_g = M_0, scored by the baseline (baseline/gate);
        - generation g-1 kept its model (no LoRA accepted): M_g = M_{g-1}, its parent's records;
        - generation g-1 accepted a LoRA and M_g is served exactly as the gate scored it: mode=edit (M_0 + the
          accepted LoRA) and merge.mode adapter (C_g (+) delta, rebuilt by the same composition): that candidate's
          records. A merged model (merge.mode merge, weights mode) is new weights files whose numerics differ from
          the adapter the gate scored, so it is scored again."""
        if g == 0:
            return "baseline", self.rc.run_dir / "baseline" / "gate"
        prev = read_json(self.gdir(g - 1) / "accepted.json")
        if not prev:
            return None
        if prev.get("source") == "keep" or not prev.get("name"):
            return "cache", self.gdir(g - 1) / "evals" / "__parent__"
        if self.on_m0:
            return "cache", self.gdir(g - 1) / "evals" / str(prev["name"])
        return None

    def gate_check(self, ev, ws, lo, ref) -> tuple[bool, dict]:
        """ref = gate_reference(...): paired per item on the fixed training set vs the current model: mean paired
        gain >= gate.min_gain (0 = strictly positive) and, only with gate.require_significant (default false), the 95%
        CI lower bound of the paired gain > 0 (bootstrap over items, rsicore.evaluate.paired_delta)."""
        gcfg = self.cfg.get("gate", {})
        min_gain = float(gcfg.get("min_gain", 0.0))
        with ws._lock:                               # gate submissions run at once; the checks read the weight store
            ok, rep = ws.check(lo)
        info = {"check_ok": ok, "reasons": []}
        if not ok:
            info["reasons"].append("sandbox checks failed")
            return False, info
        name = ws.lora_name(lo) if lo.modules() else None
        if name is not None and not ev.known(name):
            ev.register(lo, name)
        res = ev.run(name, "gate")
        scores = {ds: r["score"] for ds, r in res.items()}
        info["scores"] = scores
        info["reference"] = ref["kind"]
        info["reference_score"] = (ref.get("scores") or {}).get(self.gds)
        gds = self.gds                               # the fixed training set's dataset (simple_<d>_pool)
        t, s = scores.get(gds), (ref.get("scores") or {}).get(gds)
        if t is None:
            info["reasons"].append("target gate score unavailable")
        else:
            from rsicore.evaluate import paired_delta
            par = (ev.run(None, "gate").get(gds) or {}).get("records") or []
            cand = (res.get(gds) or {}).get("records") or []
            d = paired_delta([r for r in par if r.get("score") is not None],
                             [r for r in cand if r.get("score") is not None], seed=self.rc.seed)
            info["paired_gain"], info["paired_ci"] = d["delta"], d["ci"]
            # item flips vs the parent (ids and counts only; a record is right when its score > 0.5, 2026-11-21)
            pm = {r["id"]: r["score"] for r in par if r.get("score") is not None}
            cm = {r["id"]: r["score"] for r in cand if r.get("score") is not None}
            both = sorted(set(pm) & set(cm))
            broken = [i for i in both if pm[i] > 0.5 >= cm[i]]
            fixed = [i for i in both if cm[i] > 0.5 >= pm[i]]
            info.update(gate_n=len(both), broken=len(broken), fixed=len(fixed), broken_ids=broken[:50],
                        fixed_ids=fixed[:50])
            if s is None or d["delta"] is None:
                info["reasons"].append("parent target gate score unavailable")
            elif d["delta"] < min_gain:
                info["reasons"].append(f"paired gain {d['delta']:+.4f} vs parent ({s:.4f}) < min_gain {min_gain}")
            elif min_gain <= 0 and d["delta"] <= 0:                              # threshold 0: strictly positive
                info["reasons"].append(f"paired gain {d['delta']:+.4f} vs parent ({s:.4f}) <= 0 (must be > 0)")
            elif bool(gcfg.get("require_significant", False)) and not (d["ci"][0] is not None and d["ci"][0] > 0):
                info["reasons"].append(f"paired gain {d['delta']:+.4f} not significant "
                                       f"(95% CI [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}])")
        return not info["reasons"], info

    # ------------------------------------------------------------------ summary
    def summarize(self, g: int, gd: Path) -> dict:
        acc = read_json(gd / "accepted.json", {}) or {}
        gate = read_json(gd / "gate.json", {}) or {}
        raw = read_json(gd / "baselines" / "raw.json", {}) or {}
        info = {"gen": g, "editor": self.editor_name(g), "successor": (read_json(gd / "model.json") or {}).get("lora")
                if self.on_m0 else self.served(g + 1), "method": self.mode, "merge_mode": self.merge_mode,
                "data": {"dataset": self.tds, "items": len(self.fixed_ids())},
                "gate_reference": acc.get("gate_reference") or "parent",
                "gate_fallback": "keep" if (self.chain and g > 0) else self.gate_fallback,
                "accepted": {k: acc.get(k) for k in ("source", "cid", "name", "gate_scores")},
                "gate_submissions": [{"cid": s["cid"], "passed": s["passed"], "reasons": (s.get("info") or {}).get("reasons")}
                                     for s in gate.get("submissions", [])],
                "raw": ({"name": raw.get("name"), "source": raw.get("source"), "gate": raw.get("gate"),
                         "n_train": (raw.get("train") or {}).get("n_train"),
                         "screen": (raw.get("points") or {}).get("screen")} if raw else None),
                "model": read_json(gd / "model.json"),
                "current_model_accuracy": ((read_json(gd / "reference_screen.json", {}) or {}).get("summary")
                                           or {}).get("accuracy")}
        from rsicore.search import load_candidates
        cands = list(load_candidates(self.rc, g).values())
        strat = {}
        for c in cands:
            k = (c.artifact or {}).get("strategy") or ("error" if c.error else "none")
            strat[k] = strat.get(k, 0) + 1
        info["search"] = {"candidates": len(cands), "built": sum(1 for c in cands if c.artifact),
                          "failed": sum(1 for c in cands if c.error), "strategies": strat,
                          "best_screen": max((s for s in ((c.screen or {}).get("score") for c in cands) if s is not None),
                                             default=None)}
        return info

    # ------------------------------------------------------------------ main
    def run(self):
        t0 = time.time()
        try:
            self.baseline()
            patience = (self.cfg.get("loop") or {}).get("patience")
            from lora_code.fw01_hooks import sessions_only
            for g in range(1 if sessions_only(self.cfg) else self.rc.gens):   # FW-01: generation 0 only
                stop = self.st.get("stopped")
                if stop:
                    print(f"[lora_code] stopped at generation {stop.get('gen')}: {stop.get('reason')}", flush=True)
                    break
                self.generation(g)
                stall = self.stall(g)
                if patience and stall >= int(patience):
                    self.st.mark("stopped", {"gen": g, "reason": f"nothing accepted for {stall} generation(s) "
                                                                 f"(loop.patience {patience})"})
        finally:
            self.servers.stop()
            self.release_hf()
        print(f"[lora_code] run {self.rc.run_id}: {self.rc.gens} generation(s) done in {time.time() - t0:.0f}s "
              f"-> {self.rc.run_dir}", flush=True)


def context_shortfall(cfg: dict, prompt_tokens: int = 4096) -> str | None:
    """A configured scoring max_tokens (decoding.screen / full / gate) + prompt_tokens that does not
    fit the --max-model-len of the servers that score it (2026-11-21): the main replicas / weights slots
    (main_server_args). None when everything fits / nothing is set."""
    from rsicore.config import stage_decoding
    from rsicore.servers import max_model_len
    need = [(lv, (stage_decoding(cfg, lv) or {}).get("max_tokens")) for lv in ("screen", "full", "gate")]
    n = max_model_len(main_server_args(cfg))
    for stage, mt in need:
        if mt and n and int(mt) + prompt_tokens > n:
            return (f"{stage} decoding max_tokens {mt} + ~{prompt_tokens} prompt tokens > main --max-model-len "
                    f"{n}: raise it (editor.context_tokens) or lower max_tokens")
    return None


def decoding_mismatch(cfg: dict, seed: int | None = None) -> str | None:
    """None when decoding.screen, decoding.full (falls back to screen) and decoding.gate resolve to the same dict;
    else the error. They must stay equal (2026-11-25): screen / full / gate hold the same fixed training set, scored
    once per model (lora_code.evaluator._cache_level shares screen@<tag>), and the editor reads the current model's
    answers made with the decoding candidates are judged by."""
    from rsicore.config import stage_decoding
    d = {lv: stage_decoding(cfg, lv, seed) for lv in ("screen", "full", "gate")}
    bad = [lv for lv in ("screen", "full") if d[lv] != d["gate"]]
    if bad:
        return (f"decoding.{' / decoding.'.join(bad)} must equal decoding.gate (one fixed set, sampled once per "
                f"model): {', '.join(f'{lv}={d[lv]}' for lv in bad)} vs gate={d['gate']}")
    return None


def main(argv=None):
    from rsicore.config import build_arg_parser, load_run_config
    ap = build_arg_parser("B")
    args = ap.parse_args(argv)
    from rsicore.servers import install_exit_handlers; install_exit_handlers()  # kill -> stop vLLM servers (2026-11-25)
    rc = load_run_config("B", args)
    cfg = rc.paper_cfg   # hardware profile already merged by rsicore.config (before --set)
    hw = cfg.get("hardware", "b300")
    if rc.mock:
        cfg = deep_merge(cfg, cfg.get("mock_overrides", {}) or {})
    from rsicore.evaluate import set_max_tokens
    set_max_tokens(cfg.get("max_tokens"))                # per-task max generation length for every run_eval call
    try:
        roles, unused = gpu_layout(rc, cfg)                                      # fail fast: enough --gpus?
    except ValueError as e:
        print(f"[lora_code] {e}", flush=True)
        return 1
    mode, gfb = method_mode(cfg), gate_fallback(cfg)                            # fail fast: valid method / gate
    mmode = "adapter" if mode == "edit" else merge_mode(cfg)                     # fail fast: valid merge.mode
    lrank = server_lora_rank(cfg)                                                # fail fast: adapter rank <= 512
    from lora_code.fw01_hooks import fw01_config_checks, rp_config_checks, rp_on
    bad = fw01_config_checks(cfg) + (rp_config_checks(cfg) if rp_on(cfg) and not rc.mock else [])
    from lora_code.rse_bridge import hooks as _rse_hooks
    _RH = _rse_hooks(cfg)
    if _RH is not None:
        bad += _RH.config_checks(cfg)
    if (cfg.get("eval") or {}).get("limit") and not rc.mock:                      # audit-01 #11: mock runs only
        bad.append(f"eval.limit {cfg['eval']['limit']} truncates the fixed set / FW-01 screen: mock runs only")
    if bad:                                                                        # FW-01 settings (fail fast)
        print("[lora_code] " + "; ".join(bad), flush=True)
        return 1
    short = (decoding_mismatch(cfg, rc.seed)                                     # fail fast: screen = full = gate
             or (context_shortfall(cfg) if not rc.mock else None))             # fail fast: prompt + max_tokens fit?
    if short:
        print(f"[lora_code] {short}", flush=True)
        return 1
    print(f"[lora_code] hardware={hw} gpus={rc.gpus} roles {roles} method={mode} "
          f"gate reference=parent fallback={gfb} merge={mmode} max_lora_rank={lrank}"
          + (f" (UNUSED {unused}: tensor parallelism needs 1/2/4/8 GPUs per role)" if unused else ""), flush=True)
    try:
        Run(rc, cfg).run()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
