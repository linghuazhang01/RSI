"""Paper A speed-ups of 2026-11-23 that must not change results:
  - parallel exports: one layer cache per candidate slot (QuantProblem._slot_cache), no global export lock; a
    missing cache entry is computed once even when several caches ask for it at the same time;
  - the accepted candidate's gate checkpoint is moved to gen_XX/model (QuantProblem.adopt_checkpoint) instead of
    being exported again;
  - calibration parts: collect_stats(return_stats=False) does not read its Hessians back;
  - scoring.concurrency is passed to run_eval as --concurrency (rsicore.evaluate.score / score_split).
Tests needing transformers skip cleanly when it is not importable (run them with a torch + transformers Python).
    python -I -m pytest -q edit_code/tests/test_speedups.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
try:
    from transformers import Qwen3_5ForConditionalGeneration  # noqa: F401
    HAVE_TF = torch is not None
except Exception:  # pragma: no cover
    HAVE_TF = False


def _problem(root: Path, src: Path, spec, n_slots: int):
    """A real-mode QuantProblem with only what materialize / adopt_checkpoint use (layer caches on the CPU)."""
    from edit_code.problem import QuantProblem
    p = QuantProblem.__new__(QuantProblem)
    p.mock, p.spec, p.source_dir = False, spec, src
    p.out_dir, p.prep_dir = root / "gen_01", root / "prep"
    p.out_dir.mkdir(parents=True, exist_ok=True)
    p.cfg = {"cache": {"device": "cpu", "lazy": True, "gptq_damp": 0.01}, "candidates": {"keep_checkpoints": 1}}
    p.rc = SimpleNamespace(gpus=[0], run_dir=root)
    p.slots = [[i] for i in range(n_slots)]
    p._lock, p._export_lock, p._slot_caches, p.exported = threading.RLock(), threading.Lock(), {}, {}
    p.tag, p.gen, p.budget_gib, p.log = "g01", 1, 99.0, (lambda *a, **k: None)
    p._device = lambda: "cpu"
    return p


@unittest.skipUnless(HAVE_TF, "transformers not importable")
class TestParallelExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from edit_code.quant.spec import spec_from_checkpoint
        from edit_code.tests.test_quant import make_tiny
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.src = make_tiny(cls.root / "src")
        cls.spec = spec_from_checkpoint(cls.src)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _norms(self):
        from edit_code.quant import schema
        return [schema.normalize(c, self.spec) for c in (
            {"default": {"bits": 4, "group_size": 32, "quantizer": "rtn"}, "embed": "bf16", "lm_head": 8},
            {"default": {"bits": 3, "group_size": 64, "quantizer": "rtn"}, "embed": 8, "lm_head": "bf16"},
            {"default": {"bits": 2, "group_size": 32, "quantizer": "rtn"},
             "rules": [{"layers": [0, 1], "bits": 8, "group_size": 32, "quantizer": "rtn"}]})]

    def test_entry_computed_once_across_caches(self):
        from edit_code.quant.cache import QuantCache
        root = self.root / "once"
        caches = [QuantCache(root, self.spec, self.src, log=lambda *a: None) for _ in range(6)]
        m = self.spec.modules[0].name
        with ThreadPoolExecutor(6) as ex:
            outs = list(ex.map(lambda c: c.get(m, "rtn", 3, 32).codes, caches))
        self.assertEqual(sum(c.stats["computed"] for c in caches), 1)
        self.assertTrue(all(torch.equal(o, outs[0]) for o in outs))
        self.assertEqual(list(root.rglob("*.tmp*")), [])

    def test_parallel_materialize_equals_serial_export(self):
        from safetensors.torch import load_file
        from edit_code.common import config_hash, write_json
        from edit_code.quant.cache import QuantCache
        from edit_code.quant.export import export_fake_quant
        root = self.root / "par"
        norms = self._norms()
        # serial reference: one shared cache, one export at a time (the old path)
        ref_cache = QuantCache(root / "ref_cache", self.spec, self.src, log=lambda *a: None)
        refs = []
        for i, n in enumerate(norms):
            out = root / f"ref{i}"
            export_fake_quant(self.src, out, n, self.spec, ref_cache, log=lambda *a: None)
            refs.append(out)
        # parallel: one QuantProblem, three slots exporting at the same time into a fresh cache
        p = _problem(root, self.src, self.spec, n_slots=3)
        arts = []
        for n in norms:
            h = config_hash(n)
            write_json(p.out_dir / "configs" / f"{h}.json", n)
            arts.append({"config_hash": h})
        with ThreadPoolExecutor(3) as ex:
            outs = list(ex.map(lambda i: p.materialize(arts[i], slot=i), range(3)))
        self.assertEqual(len(p._slot_caches), 3)
        for out, ref in zip(outs, refs):
            self.assertEqual(out.parent.name, f"slot{outs.index(out)}")
            for f in sorted(ref.glob("*.safetensors")):
                a, b = load_file(str(f)), load_file(str(out / f.name))
                self.assertEqual(set(a), set(b))
                self.assertTrue(all(torch.equal(a[k], b[k]) for k in a), f.name)
            self.assertEqual(json.loads((out / "fake_quant.json").read_text())["config"],
                             json.loads((ref / "fake_quant.json").read_text())["config"])
        # the accepted candidate's checkpoint is moved, not exported again; another config is not adopted
        dst = root / "gen_01" / "model"
        self.assertTrue(p.adopt_checkpoint(arts[1], dst))
        self.assertTrue((dst / "fake_quant.json").exists() and not outs[1].exists())
        for f in sorted(refs[1].glob("*.safetensors")):
            a, b = load_file(str(f)), load_file(str(dst / f.name))
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertFalse(p.adopt_checkpoint(arts[1], root / "again"))      # already moved
        other = {"config_hash": arts[0]["config_hash"]}
        write_json(p.out_dir / "configs" / f"{other['config_hash']}.json", norms[2])   # hash file now disagrees
        self.assertFalse(p.adopt_checkpoint(other, root / "nope"))

    def test_collect_stats_parts_skip_read_back(self):
        from edit_code.quant.hessian import collect_stats, hessian_path, load_hf_model
        model = load_hf_model(self.src, "cpu")
        batches = [torch.randint(0, 256, (1, 24)) for _ in range(2)]
        out = self.root / "parts"
        self.assertEqual(collect_stats(model, self.spec, batches, out, layers_per_pass=2, log=lambda *a: None,
                                       return_stats=False), {})
        self.assertTrue(hessian_path(out, 3, "down_in").exists())
        self.assertIn("3.down_in", collect_stats(model, self.spec, batches, out, layers_per_pass=2,
                                                 log=lambda *a: None))


class TestScoringConcurrency(unittest.TestCase):
    def test_concurrency_flag(self):
        from rsicore import evaluate as E
        cmds = []

        def fake_run(cmd, **kw):
            cmds.append(cmd)
            out = Path(cmd[cmd.index("--out") + 1])
            ids = json.loads(Path(cmd[cmd.index("--ids-file") + 1]).read_text())
            (out / "summary.json").write_text(json.dumps({"t": {"accuracy": 1.0, "n": len(ids)}}))
            (out / "t.jsonl").write_text("".join(json.dumps({"id": i, "score": 1.0}) + "\n" for i in ids))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        orig = E.subprocess.run
        E.subprocess.run = fake_run
        try:
            with tempfile.TemporaryDirectory() as td:
                E.score("http://x", "m", "t", pool="p", ids=["a", "b"], out_dir=Path(td) / "1", concurrency=96)
                E.score("http://x", "m", "t", pool="p", ids=["a", "b"], out_dir=Path(td) / "2")
                E.score_split(["http://x", "http://y"], "m", "t", pool="p", ids=["a", "b", "c"],
                              out_dir=Path(td) / "3", concurrency=96)
        finally:
            E.subprocess.run = orig
        self.assertEqual(cmds[0][cmds[0].index("--concurrency") + 1], "96")
        self.assertNotIn("--concurrency", cmds[1])
        self.assertTrue(all(c[c.index("--concurrency") + 1] == "96" for c in cmds[2:]) and len(cmds) == 4)


# ------------------------------------------------------------------------------------------------ 2026-12-11
# Performance audit of 2026-12-11, the SAFE and charge-free findings applied (final scoring only):
#   - rsicore.kl.token_kl_streamed / load_reference: the same KL as token_kl, bit for bit (finding 3 (a)+(b));
#   - final_compare.score: one job queue over every (repeat, config), no barrier between repeats (finding 2(a)); the
#     record files and scores.json are byte-identical to final_compare.py at commit f3dd9fc (the reference
#     implementation, loaded with git show), on synthetic run directories with a fake server pool.
import hashlib as _hashlib
import importlib.util as _ilu
import random as _random
import shutil as _shutil
import subprocess as _subprocess
import time as _time
from contextlib import contextmanager as _contextmanager


def _fake_positions(model: str, text: str, top_k: int, n: int) -> list:
    """Deterministic synthetic prompt_logprobs of a served model on a text: [[ids], [logprobs]] per position,
    position 0 empty (as vLLM's), some positions with fewer than top_k entries."""
    rng = _random.Random(_hashlib.sha256(f"{model}|{text}".encode()).hexdigest())
    out = [[[], []]]
    for _ in range(1, n):
        k = rng.randint(1, top_k)
        ids = rng.sample(range(40), k)
        lps = sorted((round(-rng.random() * 6 - 0.01, 6) for _ in range(k)), reverse=True)
        out.append([ids, lps])
    return out


def _write_ref(path: Path, texts: list, top_k: int) -> None:
    from rsicore.kl import _sha
    rows = []
    for j, t in enumerate(texts):
        n = 6 + (j * 7) % 23
        n_prompt = [0, 1, 3, 40][j % 4]                     # 40 > n: a text with no answer position
        rows.append({"sha": _sha(t), "top_k": top_k, "model": "m0", "n_prompt": n_prompt,
                     "pos": _fake_positions("m0", t, top_k, n)})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class _PatchLogprobs:
    """Replace rsicore.kl._prompt_logprobs by the synthetic one (with a small random delay so the responses of a
    call arrive out of order)."""

    def __init__(self, jitter: float = 0.002):
        self.jitter = jitter

    def __enter__(self):
        import rsicore.kl as K
        self.K, self.orig = K, K._prompt_logprobs

        def fake(endpoint, model, text, top_k):
            _time.sleep(_random.random() * self.jitter)
            return _fake_positions(model, text, top_k, 5 + len(text) % 29)
        K._prompt_logprobs = fake
        return self

    def __exit__(self, *exc):
        self.K._prompt_logprobs = self.orig


class TestStreamedKL(unittest.TestCase):
    def test_same_result_as_token_kl(self):
        import rsicore.kl as K
        texts = [f"trace {j} " + "x" * j for j in range(37)] + ["trace 3 xxx"]     # one duplicate text
        with tempfile.TemporaryDirectory() as td, _PatchLogprobs():
            ref = Path(td) / "ref.jsonl"
            _write_ref(ref, texts, 5)
            for eps in (["http://a/v1"], ["http://a/v1", "http://b/v1", "http://c/v1"]):
                for name in ("cand-1", "cand-2"):
                    K.clear_reference_memo()
                    old = K.token_kl(ref, eps, name, texts, top_k=5)
                    new = K.token_kl_streamed(ref, eps, name, texts, top_k=5)
                    self.assertEqual(old, new)                        # == on floats: bit for bit
                    self.assertEqual([x.hex() for x in old["per_text"]], [x.hex() for x in new["per_text"]])
                    self.assertEqual(old["mean"].hex(), new["mean"].hex())
                    self.assertEqual(old["token_mean"].hex(), new["token_mean"].hex())
            self.assertIn(0, old["n_positions"])                     # the no-answer-position case is covered
            with self.assertRaises(KeyError):
                K.token_kl_streamed(ref, ["http://a/v1"], "c", texts + ["not cached"], top_k=5)
            with self.assertRaises(KeyError):
                K.token_kl_streamed(ref, ["http://a/v1"], "c", texts, top_k=20)

    def test_reference_memo(self):
        import os
        import rsicore.kl as K
        calls = []
        orig = K._load

        def counting(p):
            calls.append(str(p))
            return orig(p)
        K.clear_reference_memo()
        K._load = counting
        try:
            with tempfile.TemporaryDirectory() as td:
                ref = Path(td) / "ref.jsonl"
                _write_ref(ref, ["a", "b", "c"], 4)
                with ThreadPoolExecutor(8) as ex:
                    got = list(ex.map(lambda _: K.load_reference(ref), range(16)))
                self.assertEqual(len(calls), 1)                      # parsed once, concurrent callers waited
                self.assertTrue(all(g is got[0] for g in got))
                self.assertEqual(got[0], orig(ref))
                _write_ref(ref, ["a", "b", "c", "d"], 4)             # rewritten: other size -> parsed again
                st = ref.stat()
                os.utime(ref, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
                d2 = K.load_reference(ref)
                self.assertEqual(len(calls), 2)
                self.assertEqual(d2, orig(ref))
                self.assertEqual(len(d2), 4)
                self.assertEqual(K.load_reference(Path(td) / "missing.jsonl"), {})
                # 2026-12-12 (review): an atomic replacement with the same size and mtime (another inode / ctime) is
                # parsed again; a file removed between exists() and stat() reads as {}
                n = len(calls)
                tmp = Path(td) / "ref.new"
                _write_ref(tmp, ["a", "b", "c", "e"], 4)
                st = ref.stat()
                os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
                if tmp.stat().st_size == st.st_size:
                    os.replace(tmp, ref)
                    d3 = K.load_reference(ref)
                    self.assertEqual(len(calls), n + 1)
                    self.assertEqual(d3, orig(ref))
                real_key = K._ref_key

                def gone(p):
                    raise FileNotFoundError(p)
                K._ref_key = gone
                try:
                    self.assertEqual(K.load_reference(ref), {})
                finally:
                    K._ref_key = real_key
                self.assertNotIn(str(ref.resolve()), K._REF_MEMO)
        finally:
            K._load = orig
            K.clear_reference_memo()


REF_COMMIT = "f3dd9fc"      # final_compare.py before the 2026-12-11 score() change (the reference implementation)


def _old_final_compare(tmp: Path):
    try:
        src = _subprocess.run(["git", "-C", str(REPO), "show", f"{REF_COMMIT}:edit_code/extra/final_compare.py"],
                              capture_output=True, text=True, check=True).stdout
    except Exception:  # pragma: no cover - no git / shallow clone
        return None
    p = tmp / "final_compare_ref.py"
    p.write_text(src)
    spec = _ilu.spec_from_file_location("final_compare_ref", p)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeProb:
    """The parts of QuantProblem that final_compare.score uses: build, n_slots, kl_cfg and serve (a pool of slots,
    one fresh 'server' per call, with a random hold time so jobs finish out of order)."""

    def __init__(self, n_slots: int, fail_on=None):
        import queue
        self.n_slots, self.kl_cfg = n_slots, {"top_k": 5}
        self._pool = queue.Queue()
        for i in range(n_slots):
            self._pool.put(i)
        self.served, self.fail_on, self._l = [], fail_on, threading.Lock()
        self.busy, self.max_busy = 0, 0

    def build(self, config, cid, check_budget=True):
        h = _hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
        return {"config_hash": h, "bytes_gib": 1.5, "linear_avg_bits": 4.0}

    @_contextmanager
    def serve(self, art, name):
        slot = self._pool.get()
        with self._l:
            self.served.append(name)
            self.busy += 1
            self.max_busy = max(self.max_busy, self.busy)
        try:
            if self.fail_on and self.fail_on in name:
                raise RuntimeError(f"server {name} failed to start")
            _time.sleep(_random.random() * 0.01)
            yield SimpleNamespace(endpoint=f"http://slot{slot}/v1")
        finally:
            with self._l:
                self.busy -= 1
            self._pool.put(slot)


def _final_run(root: Path, n_cfg: int = 7) -> Path:
    from edit_code.extra.final_compare import SETS
    run = root / "run"
    for s in SETS:
        d = run / "baseline" / "kl_gate" if s == "selection" else run / "report_sets" / s
        items = [{"id": f"{s}-{j}", "ds": s, "text": f"{s} trace {j} " + "y" * (j * 3 % 17)} for j in range(9)]
        d.mkdir(parents=True, exist_ok=True)
        (d / "traces.json").write_text(json.dumps({"items": items}))
        _write_ref(d / "ref.jsonl", [it["text"] for it in items], 5)
    c = run / "extra" / "configs" / "final_fix1"
    c.mkdir(parents=True)
    for j in range(n_cfg):
        (c / f"cfg{j}.json").write_text(json.dumps({"default": {"bits": 4, "group_size": 128}, "k": j}))
    (c / "dup.json").write_text(json.dumps({"default": {"bits": 4, "group_size": 128}, "k": 0}))   # same hash as cfg0
    return run


def _run_score(mod, run: Path, prob, repeats: int = 3) -> None:
    import edit_code.extra._ctx as C
    import rsicore.servers as S
    saved = (C.open_run, C.make_problem, S.install_exit_handlers)
    C.open_run = lambda r, g, **kw: (SimpleNamespace(run_id="rid"), {})
    C.make_problem = lambda rc, cfg, name, **kw: prob
    S.install_exit_handlers = lambda *a, **k: None
    try:
        mod.score(run, "0,1,2", repeats, tag="fix1")
    finally:
        C.open_run, C.make_problem, S.install_exit_handlers = saved


def _outputs(run: Path) -> dict:
    out = {}
    for p in sorted((run / "extra").rglob("*")):
        if p.is_file() and p.parent.name != "final_fix1" and not p.name.endswith(".tmp"):
            out[str(p.relative_to(run))] = p.read_bytes().replace(str(run).encode(), b"<RUN>")
    return out


class TestFinalScoreQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old = _old_final_compare(self.root)
        if self.old is None:
            self.skipTest(f"git show {REF_COMMIT} not available")
        import rsicore.kl as K
        K.clear_reference_memo()

    def tearDown(self):
        self.tmp.cleanup()

    def test_outputs_identical_to_reference(self):
        from edit_code.extra import final_compare as new
        with _PatchLogprobs():
            for n_slots in (1, 3, 8):
                a, b = _final_run(self.root / f"old{n_slots}"), _final_run(self.root / f"new{n_slots}")
                po, pn = _FakeProb(n_slots), _FakeProb(n_slots)
                _run_score(self.old, a, po)
                _run_score(new, b, pn)
                oa, ob = _outputs(a), _outputs(b)
                self.assertEqual(sorted(oa), sorted(ob))
                self.assertEqual(oa, ob)
                self.assertEqual(sum(1 for k in ob if k.endswith("scores.json")), 4 + 3 + 3)
                self.assertEqual(sorted(po.served), sorted(pn.served))   # the same servers (one per job), names
                self.assertLessEqual(pn.max_busy, n_slots)
                # a rerun reuses every record: nothing is served again, files unchanged
                pn2 = _FakeProb(n_slots)
                _run_score(new, b, pn2)
                self.assertEqual(pn2.served, [])
                self.assertEqual(_outputs(b), ob)

    def test_resume_after_partial_records(self):
        from edit_code.extra import final_compare as new
        with _PatchLogprobs():
            a, b = _final_run(self.root / "old"), _final_run(self.root / "new")
            _run_score(self.old, a, _FakeProb(3))
            _run_score(new, b, _FakeProb(3))
            for run in (a, b):            # drop some records and every scores.json of repeat 2
                for p in sorted((run / "extra").glob("final_fix1_*_r2/evals/cfg[13]_*/kl.jsonl")):
                    p.unlink()
                for p in (run / "extra").glob("final_fix1_*_r2/scores.json"):
                    p.unlink()
            po, pn = _FakeProb(3), _FakeProb(3)
            _run_score(self.old, a, po)
            _run_score(new, b, pn)
            self.assertEqual(_outputs(a), _outputs(b))
            self.assertEqual(sorted(po.served), sorted(pn.served))
            self.assertEqual(len(pn.served), 2)

    def test_failure_stops_later_repeats(self):
        from edit_code.extra import final_compare as new
        with _PatchLogprobs():
            b = _final_run(self.root / "new")
            prob = _FakeProb(1, fail_on="-r2-")                     # 1 slot: jobs run strictly in queue order
            with self.assertRaises(RuntimeError):
                _run_score(new, b, prob)
            X = b / "extra"
            self.assertEqual(len(list(X.glob("final_fix1_*_r1/scores.json"))), 4)
            self.assertEqual(list(X.glob("final_fix1_*_r2/scores.json")), [])
            self.assertEqual(list(X.glob("final_fix1_*_r3/**/*")), [])       # repeat 3 never started
            self.assertFalse(any("-r3-" in n for n in prob.served))

    def _cfg0_hash(self, run: Path) -> str:
        return _FakeProb(1).build(json.loads((run / "extra/configs/final_fix1/cfg0.json").read_text()), "cfg0")[
            "config_hash"]

    def test_multi_slot_failure_cancels_the_failing_repeat(self):
        """(2026-12-11, review) several slots, the first config of repeat 1 fails at server start: as in the version
        before (Executor.map cancelled the pending configs of the failing repeat), no job of repeat 1 or later that has
        not started is started; only the jobs already running (at most one per slot) finish. Old and new: no
        scores.json, no repeat-2 / 3 server, records only of the configs that were served without failing; new: at
        most n_slots servers (the old module could start one more per slot before its iterator saw the failure)."""
        from edit_code.extra import final_compare as new
        with _PatchLogprobs():
            for n_slots in (2, 3):
                res = {}
                for tag, mod in (("old", self.old), ("new", new)):
                    run = _final_run(self.root / f"{tag}{n_slots}")
                    prob = _FakeProb(n_slots, fail_on=f"-r1-{self._cfg0_hash(run)}")
                    with self.assertRaises(RuntimeError):
                        _run_score(mod, run, prob)
                    X = run / "extra"
                    recs = sorted(p.parent.name for p in X.glob("final_fix1_*_r*/evals/*/kl.jsonl"))
                    res[tag] = (prob, recs, list(X.glob("final_fix1_*/scores.json")))
                for tag, (prob, recs, scores) in res.items():
                    self.assertEqual(scores, [], tag)
                    # new: only the jobs running when cfg0 failed; old: the same, plus at most one job per slot that
                    # a worker took before Executor.map's iterator reached the failure (timing-dependent)
                    self.assertLessEqual(len(prob.served), n_slots if tag == "new" else 2 * n_slots,
                                         (tag, prob.served))
                    self.assertTrue(all("-r1-" in n for n in prob.served), (tag, prob.served))
                    ok = [n for n in prob.served if prob.fail_on not in n]
                    self.assertEqual(len(recs), 4 * len(ok), (tag, recs, prob.served))   # repeat 1: 4 sets each

    def test_scores_write_failure_stops_the_queue(self):
        """(2026-12-11, review) scores.json is written by the main thread: when writing repeat 1's fails (ENOSPC),
        the error is raised and no job that has not started is started (the version before raised right after repeat
        1's pass and never started repeat 2); with one slot at most the one job already running finishes."""
        import edit_code.common as EC
        from edit_code.extra import final_compare as new
        real = EC.write_json

        def failing(path, obj, *a, **k):
            if str(path).endswith("_r1/scores.json"):
                raise OSError(28, "No space left on device")
            return real(path, obj, *a, **k)
        with _PatchLogprobs():
            run = _final_run(self.root / "wfail")
            prob = _FakeProb(1)
            EC.write_json = failing
            try:
                with self.assertRaises(OSError):
                    _run_score(new, run, prob)
            finally:
                EC.write_json = real
            self.assertLessEqual(sum("-r2-" in n for n in prob.served), 1, prob.served)
            self.assertFalse(any("-r3-" in n for n in prob.served))
            self.assertEqual(list((run / "extra").glob("final_fix1_*/scores.json")), [])
            # a rerun (the disk freed) reuses every record and writes every scores.json
            prob2 = _FakeProb(1)
            _run_score(new, run, prob2)
            self.assertEqual(sum(1 for _ in (run / "extra").glob("final_fix1_*/scores.json")), 4 + 3 + 3)
            self.assertFalse(any("-r1-" in n for n in prob2.served))


if __name__ == "__main__":
    unittest.main(verbosity=2)
