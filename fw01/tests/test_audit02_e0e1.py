"""audit-01 / audit-02 pre-GPU fixes to E0 / E1 / E3(c) and the offline generation (no GPU, no server).

    python3 -m pytest -q fw01/tests/test_audit02_e0e1.py
"""
import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import analyze as AN  # noqa: E402
from fw01 import arms as AR  # noqa: E402
from fw01 import degeneracy as DG  # noqa: E402
from fw01 import gen as G  # noqa: E402
from fw01 import ladder as LD  # noqa: E402
from fw01 import score as SC  # noqa: E402
from fw01 import smoke as SM  # noqa: E402
from fw01 import splits as S  # noqa: E402
from fw01 import stage0 as S0  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


def smp(j, n_tok, finish, think_end, correct, orig=None, bf=None, **kw):
    return dict({"j": j, "n_tok": n_tok, "finish": finish, "think_end": think_end, "correct": correct,
                 "orig": orig or {}, "bf": bf or {}}, **kw)


# ---------------------------------------------------------------- item 1: merged test file, shards refused
def test_merged_test_file_skips_shards_and_refuses_ambiguity(tmp_path):
    d = tmp_path / "ev"
    for sub in ("_part0", "_part1", ""):
        (d / sub).mkdir(parents=True, exist_ok=True)
        (d / sub / "simple_math_test.jsonl").write_text("{}\n")
    assert S0.merged_test_file(d) == d / "simple_math_test.jsonl"      # not _part0 (sorts first)
    (d / "simple_math_test.jsonl").unlink()
    with pytest.raises(SystemExit, match="shard"):
        S0.merged_test_file(d)                                         # shards only: refused
    (d / "a").mkdir()
    (d / "b").mkdir()
    for x in ("a", "b"):
        (d / x / "simple_math_test.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="ambiguous"):
        S0.merged_test_file(d)


# ---------------------------------------------------------------- item 2: thinking-cut test under the qwen3 parser
def test_cut_in_thinking_reads_the_qwen3_parser_split():
    assert G.cut_in_thinking("", "long unterminated thinking ...")            # qwen3 parser: thinking cut
    assert G.cut_in_thinking(None, "thinking")
    assert not G.cut_in_thinking("The answer is", "closed thinking")           # cut while answering
    assert G.cut_in_thinking("thinking without a parser", None)               # no parser: all in content
    assert not G.cut_in_thinking("x </think> answer", None)                   # no parser, closed
    rec = {"id": "x", "sample_scores": [0, 1, 0], "finish_reason": ["length", "length", "stop"],
           "raw_output": ["", "The answer is 4", "done"], "reasoning": ["thinking...", "thought", "t"]}
    st = S0.sample_states(rec)
    assert [s["cut_thinking"] for s in st] == [True, False, False]
    assert [s["cut_answer"] for s in st] == [False, True, False]
    assert G.stop_state("length", None, True) == "cut_thinking" and G.stop_state("length", 5, True) == "cut_answer"
    assert G.stop_state("length", 0, False) == "cut_answer" and G.stop_state("stop", None, True) == "stop"


# ---------------------------------------------------------------- item 3: E1 merged reference
def test_e1_merged_reference_is_the_mean_of_both_seeds():
    ids = ["a", "b"]
    m42 = {i: [smp(j, 100, "stop", 10, int(j < 1)) for j in range(4)] for i in ids}        # 0.25
    m542 = {i: [smp(j, 100, "stop", 10, int(j < 3)) for j in range(4)] for i in ids}       # 0.75
    cand = {i: [smp(j, 100, "stop", 10, int(j < 2)) for j in range(4)] for i in ids}       # 0.50
    ref = AN.merge_reference(m42, m542)
    assert sorted(s["j"] for s in ref["a"]) == list(range(8))
    d = LD.Pair(cand=cand, parent=ref, ids=ids).d(LD.K16)
    assert np.allclose(d, 0.5 - 0.5)                                         # cand − mean(0.25, 0.75)
    assert np.allclose(LD.Pair(cand=cand, parent=m42, ids=ids).d(LD.K16), 0.25)   # single-seed companion
    assert LD.Pair(cand=cand, parent=ref, ids=ids).cells()["pairs"] == 8      # pairing stays on seed 42's j 0..3
    bad = {"a": m542["a"][:3]}                                                 # incomplete seed: item left out
    assert AN.merge_reference(m42, bad) == {}


def test_e1_analysis_main_column_merged_a3_single(tmp_path):
    """Mock E1 chain: pairs use the merged reference, single_seed_42 is the companion, A/A and A-3 stay single."""
    from fw01 import e1 as E1
    out = tmp_path / "e1"
    for k in ("m0", "m_end", "m1"):
        assert E1.main(["run", "--key", k, "--model", "qwen3.8-27b", "--out", str(out), "--gpus", "0",
                        "--mock", "--only", "pdev_s42,test_s42,pdev_s542,test_s542"]) == 0
    rep = AN.e1(out, tmp_path / "res", None, 200)
    p = rep["pairs"]["m_end_vs_m0"]
    assert p["parent_reference"] == "m0_s42+m0_s542 (mean)" and p["single_seed_42"]["parent_reference"] == "m0_s42"
    aa = rep["pairs"][f"aa_m0s{AN.AA_SEED}_vs_m0s42"]
    assert aa["parent_reference"] == "m0_s42" and "single_seed_42" not in aa
    main, single = p["delta"]["16384"]["strict"]["mean"], p["single_seed_42"]["delta"]["16384"]["strict"]["mean"]
    aa_d = aa["delta"]["16384"]["strict"]["mean"]
    assert abs(main - (single - aa_d / 2)) < 1e-9                     # cand − (m42 + m542)/2
    assert "A3_cross_seed" in rep


# ---------------------------------------------------------------- item 4: score identity
def _session_run(rd: Path, ids_file: Path, *, group=1, mock=True, fw_extra=None, model="/m/base", arms_rows=()):
    import yaml
    fw = {"sessions_only": True, "screen_ids_file": str(ids_file), "arms": {"group": group, "random_like": 0,
                                                                              "script": bool(arms_rows)}}
    fw.update(fw_extra or {})
    (rd / "gen_00").mkdir(parents=True, exist_ok=True)
    (rd / "run_config.yaml").write_text(yaml.safe_dump({"model_path": model, "mock": mock,
                                                         "paper_cfg": {"fw01": fw, "search": {"threads": 2}}}))
    (rd / "state.json").write_text(json.dumps({"g0/search": 1, "g0/fw01_arms": 1}))
    rows = [{"cid": f"c{t}", "thread": t, "step": 0, "artifact": {"path": f"/x/c{t}.st", "modules": 3,
                                                                   "digest": f"d{t}"}} for t in range(2)]
    (rd / "gen_00" / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rd / "gen_00" / "fw01_arms.jsonl").write_text("".join(json.dumps(r) + "\n" for r in arms_rows))


def test_collect_locks_identity_and_run_verifies_it(tmp_path, monkeypatch):
    ids = S.role("screen_1")[:5]
    f = tmp_path / "screen.json"
    f.write_text(json.dumps(ids))
    rd = tmp_path / "run"
    _session_run(rd, f)
    out = tmp_path / "score"
    SC.collect([rd], out, phase="e2")
    cj = json.loads((out / "candidates.json").read_text())
    ident = cj["identity"]
    assert ident["phase"] == "e2" and ident["mock"] is True and ident["base_model"] == "/m/base"
    assert ident["screens"]["1"]["ids_sha256"] == S.sha(ids) and ident["arms_grid_hash"] == AR.grid_hash()
    assert all(r["art_digest"] for r in cj["candidates"])
    with pytest.raises(SystemExit, match="a e2 run"):
        SC.collect([rd], tmp_path / "s2", phase="e3c")                    # wrong phase
    import rsicore.config as RC
    monkeypatch.setattr(RC, "resolve_model", lambda m: Path("/m/base") if m == "base" else Path("/m/other"))
    assert SC.verify_identity(cj, None, True) == Path("/m/base")
    assert SC.verify_identity(cj, "base", True) == Path("/m/base")         # --model as a check only
    with pytest.raises(SystemExit, match="only checks"):
        SC.verify_identity(cj, "other", True)                              # never an override
    with pytest.raises(SystemExit, match="mock"):
        SC.verify_identity(cj, None, False)                                # mode
    with pytest.raises(SystemExit, match="phase"):
        SC.verify_identity(cj, None, True, phase="e3c")
    f.write_text(json.dumps(ids[:4]))                                      # the screen changed after collect
    with pytest.raises(SystemExit, match="changed"):
        SC.verify_identity(cj, None, True)
    with pytest.raises(SystemExit, match="no locked identity"):
        SC.verify_identity({"candidates": []}, None, True)


def test_collect_checks_session_screen_hash_and_script_impl(tmp_path):
    ids = S.role("screen_1")[:5]
    f = tmp_path / "screen.json"
    f.write_text(json.dumps(ids))
    rd = tmp_path / "run"
    _session_run(rd, f, fw_extra={"screen_ids_sha256": S.sha(ids)})        # recorded by the session: verified
    SC.collect([rd], tmp_path / "ok")
    _session_run(rd, f, fw_extra={"screen_ids_sha256": "0" * 64})
    with pytest.raises(SystemExit, match="recorded screen hash"):
        SC.collect([rd], tmp_path / "bad")
    old = [{"cid": "g01_t100_script_P1", "arm": "script", "grid_hash": "oldoldoldoldold0",
            "artifact": {"path": "/x/s.st", "modules": 2, "digest": "s"}}]
    _session_run(rd, f, arms_rows=old)
    with pytest.raises(SystemExit, match="implementation hash"):
        SC.collect([rd], tmp_path / "old")                                 # audit-01 #29: not mixed


def test_export_checks_adapter_digest_against_the_session(tmp_path, monkeypatch):
    if not (HAVE_TORCH and HAVE_SAFETENSORS):
        pytest.skip("torch / safetensors missing")
    import torch

    from lora_code.primitives import lora as L
    from lora_code.primitives import weights as W
    lo = L.LoRA({"layers.0.mlp.down_proj": (torch.randn(2, 8), torch.randn(6, 2))})
    p = tmp_path / "c.safetensors"
    lo.save_raw(p)
    monkeypatch.setattr(W, "WeightStore", lambda path: None)
    monkeypatch.setattr(L, "save_peft", lambda *a, **k: None)
    row = {"name": "g1_c0", "buildable": True, "path": str(p), "art_digest": "not-the-digest"}
    with pytest.raises(SystemExit, match="session recorded"):
        SC.export([row], tmp_path, tmp_path, mock=False)
    row["art_digest"] = lo.digest()
    (tmp_path / "adapters" / "g1_c0").mkdir(parents=True)
    SC.export([row], tmp_path, tmp_path, mock=False)
    assert row["digest"] == lo.digest()


# ---------------------------------------------------------------- item 5: exposure categories
def test_exposure_three_categories_and_complete_coverage(tmp_path):
    pdev = S.role("P_dev")
    gd = tmp_path / "run" / "gen_00"
    (gd / "editor").mkdir(parents=True)
    (gd / "evals" / "__parent__" / "gate" / "x_raw").mkdir(parents=True)
    (gd / "gate.json").write_text("{}")
    (gd / "evals" / "__parent__" / "gate" / "x_raw" / "x.jsonl").write_text(json.dumps({"id": pdev[0]}) + "\n")
    (gd / "editor" / "thread_0.jsonl").write_text(json.dumps({"role": "tool", "content": f"row {pdev[1]}"}) + "\n")
    (gd / "editor" / "thread_1.jsonl").write_text(json.dumps({"role": "user", "content": "hi"}) + "\n")
    ex = S0.exposure(tmp_path / "run", {"search.threads": 2})
    r = ex["roles"]["P_dev"]
    assert ex["coverage_complete"] and r["appeared_in_evaluation"] == 1 and r["sent_to_editor"] == 1
    assert not r["non_exposure_proven"] and ex["roles"]["P_sel"]["non_exposure_proven"]
    (gd / "editor" / "thread_1.jsonl").write_text('{"role": "user", "cont')        # damaged log
    ex = S0.exposure(tmp_path / "run", {"search.threads": 2})
    assert not ex["coverage_complete"] and ex["log_missing_generations"] == ["gen_00"]
    assert not ex["roles"]["P_sel"]["non_exposure_proven"]
    assert ex["roles"]["P_sel"]["log_missing_unverified"] == len(S.role("P_sel"))
    assert not S0.exposure(tmp_path / "run", {"search.threads": None})["coverage_complete"]   # unknown threads


# ---------------------------------------------------------------- item 6: degeneracy
def test_degeneracy_checks_reasoning_and_answer_apart():
    loop_reasoning = "Let me reconsider the problem. " * 50                 # ~1,500 chars of loop in the thinking
    assert DG.classify("42.", loop_reasoning, "stop") == "loop"             # missed by the concatenated tail check
    assert not DG.loops(loop_reasoning + "\n" + "42.")
    assert DG.classify("The answer is 4.", "short thinking", "stop") is None
    cjk = "这是一个很长的不同句子，" * 5 + "".join(chr(0x4E00 + k) for k in range(2000))
    assert not DG.loops(cjk)                                                # varied text: no false positive
    v1 = __import__("hashlib").sha256(json.dumps([DG.PROMPTS, DG.DECODING, DG.LOOP_MIN_CHARS, DG.LOOP_MIN_REPEATS,
                                                  DG.LOOP_MAX_UNIT, DG.COMPRESS_RATIO, DG.REJECT_MIN]).encode())
    assert DG.guard_hash() != v1.hexdigest()[:16]                           # old cached verdicts are not reused


# ---------------------------------------------------------------- item 7: sum_adapter
@pytest.mark.skipif(not (HAVE_TORCH and HAVE_SAFETENSORS), reason="torch / safetensors missing")
def test_sum_adapter_module_by_module_errors_over_all_modules(tmp_path):
    import torch

    from fw01 import e1 as E1
    from lora_code.primitives.lora import LoRA
    g = torch.Generator().manual_seed(0)
    wide, narrow, zero = "layers.0.mlp.down_proj", "layers.1.linear_attn.in_proj_b", "layers.2.mlp.up_proj"
    parts = []
    for k in range(3):
        f = {wide: (torch.randn(6, 40, generator=g), torch.randn(30, 6, generator=g)),
             narrow: (torch.randn(6, 40, generator=g), torch.randn(4, 6, generator=g))}   # out 4 < rank 18 (R2-6)
        if k == 0:
            f[zero] = (torch.randn(2, 10), torch.zeros(12, 2))
        parts.append(LoRA(f))
    tot, err, det = E1.sum_and_truncate(parts, rank=8)
    assert set(err) == {wide, narrow, zero} and zero not in tot.factors and err[zero] == 0.0
    for m in (wide, narrow):                                   # the singular-value error equals the dense one
        full = sum(p.factors[m][1] @ p.factors[m][0] for p in parts)
        kept = tot.factors[m][1] @ tot.factors[m][0]
        assert abs(err[m] - float((full - kept).norm() / full.norm())) < 1e-4
        assert tot.rank(m) <= 8 and det[m]["bf16_rel_error"] < 1e-2
    assert tot.rank(narrow) <= 4
    # CLI: build, reuse when identical, refuse when the inputs change
    ps = []
    for k, p in enumerate(parts):
        ps.append(tmp_path / f"C{k}.safetensors")
        p.save_raw(ps[-1])
    out = tmp_path / "e3c" / "m_end_r8.safetensors"
    args = ["--adapters", *map(str, ps), "--rank", "8", "--out", str(out)]
    assert E1.main(["sum-adapter", *args]) == 0
    rep = json.loads(E1.report_path(out).read_text())
    assert rep["modules_in"] == 3 and rep["dropped_modules"] == [zero] and len(rep["inputs"]) == 3
    assert E1.main(["sum-adapter", *args]) == 0                             # reused
    assert E1.main(["verify-sum-adapter", *args]) == 0
    bad = ["--adapters", *map(str, ps[:2]), "--rank", "8", "--out", str(out)]
    assert E1.main(["verify-sum-adapter", *bad]) == 2
    with pytest.raises(SystemExit, match="does not match"):
        E1.main(["sum-adapter", *bad])
    assert E1.main(["verify-sum-adapter", "--adapters", str(ps[0]), "--out", str(tmp_path / "none.st")]) == 1


# ---------------------------------------------------------------- item 8: lock / runtime / records
def test_job_lock_carries_runtime_and_refuses_another(tmp_path):
    rt = {"vllm": "0.24.0", "args": [["serve", "/m", "--max-model-len", "131072"]], "env": {}}
    spec = {"model": "m", "ids": ["a"], "out": str(tmp_path / "j"), "cap": LD.K64, "blocks": [0], "runtime": rt}
    job = G.Job(spec, {"a": {}})
    lock = json.loads((tmp_path / "j" / "job_lock.json").read_text())
    assert lock["runtime"] == rt and "grader" in lock
    hist = json.loads((tmp_path / "j" / "manifest.json").read_text())
    assert hist[-1]["scoring"]["grader"] == lock["grader"] and "fw01" in hist[-1]["generation"]["code"]
    G.Job(spec, {"a": {}})                                                  # same runtime: resumes
    with pytest.raises(SystemExit, match="different settings"):
        G.Job(dict(spec, runtime=dict(rt, vllm="0.25.0")), {"a": {}})
    with pytest.raises(SystemExit, match="runtime"):
        G.Job(dict(spec, out=str(tmp_path / "k"), runtime=None), {"a": {}})   # a real job without runtime
    assert job.keep_tokens


def test_effective_args_drop_port_host_max_loras():
    a = G.effective_args(["/venv/bin/vllm", "serve", "/m", "--port", "8001", "--host", "127.0.0.1", "--max-loras",
                          "12", "--max-lora-rank", "64", "--seed", "42"])
    b = G.effective_args(["vllm", "serve", "/m", "--port=9", "--max-loras", "3", "--max-lora-rank", "64",
                          "--seed", "42"])
    assert a == b == ["serve", "/m", "--max-lora-rank", "64", "--seed", "42"]

    class Srv:
        enable_lora = True

        def __init__(self, port):
            self.port = port

        def command(self):
            return ["vllm", "serve", "/m", "--port", str(self.port), "--enable-lora"]
    G._VLLM_VERSION["v"] = "test"
    try:
        r = G.runtime_identity([Srv(1), Srv(2)])
    finally:
        G._VLLM_VERSION.clear()
    assert r["args"] == [["serve", "/m", "--enable-lora"]] and r["vllm"] == "test"
    assert G.runtime_identity([], mock=True) == {"mock": True}
    m = G.code_manifest()
    assert set(m) == {"fw01", "grading", "serving", "adapter_export"} and len(G.code_hash()) == 16


def test_no_keep_tokens_with_bf_refused(tmp_path):
    spec = {"model": "m", "ids": ["a"], "out": str(tmp_path / "j"), "cap": LD.K64, "bf": [LD.K64],
            "keep_tokens": False, "mock": True}
    with pytest.raises(SystemExit, match="token ids"):
        G.Job(spec, {"a": {}})
    with pytest.raises(SystemExit):
        G.main(["--model", "m", "--ids-file", "x", "--out", str(tmp_path / "c"), "--bf", "65536",
                "--no-keep-tokens", "--mock"])


def test_fingerprint_cache_written_atomically(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    f = tmp_path / "adapter.bin"
    f.write_bytes(b"abc")
    a = G.model_fingerprint(f)
    g = tmp_path / "other.bin"
    g.write_bytes(b"xyz")
    b = G.model_fingerprint(g)
    cache = json.loads((tmp_path / ".cache" / "fw01_fingerprints.json").read_text())
    assert a != b and set(cache.values()) == {a, b}                       # both kept (merged, not overwritten)
    assert not list((tmp_path / ".cache").glob("*.tmp"))


def test_repair_tokens_persists_dropped_blocks(tmp_path):
    import gzip
    out = tmp_path / "j"
    spec = {"model": "m", "ids": ["a", "b"], "out": str(out), "cap": LD.K64, "blocks": [0], "bf": [LD.K64],
            "runtime": {"vllm": "t"}}
    G.Job(spec, {"a": {}, "b": {}})
    (out / "tokens").mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "tokens" / "block0.jsonl.gz", "wt") as fh:
        fh.writelines(json.dumps({"id": "a", "j": j, "prompt": [1] if j == 0 else None, "completion": [5]}) + "\n"
                      for j in range(4))
    recs = [{"id": i, "samples": [smp(j, LD.K64, "length", None, None) for j in range(4)]} for i in ("a", "b")]
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    G.Job(spec, {"a": {}, "b": {}})
    on_disk = {json.loads(x)["id"]: json.loads(x)["samples"] for x in (out / "records.jsonl").read_text().split("\n")
               if x}
    assert len(on_disk["a"]) == 4 and on_disk["b"] == []                   # b's block dropped ON DISK already


def test_ladder_orig_missing_key_pass_at_k_and_bf_cap(monkeypatch):
    s = smp(0, 20000, "stop", 15000, 1)                                    # closed before 16k, cut there, no grade
    with pytest.raises(KeyError, match="not materialised"):
        LD.orig(s, LD.K16)
    assert LD.orig(dict(s, orig={"16384": 1}), LD.K16) == 1.0
    assert LD.orig(smp(0, 20000, "stop", 18000, 1), LD.K16) == 0.0        # thinking still open: 0, no key needed
    with pytest.raises(ValueError):
        LD.pass_at_k([smp(0, 5, "stop", 1, 1)] * 3, LD.K16, 4)
    seen = []
    real = LD.Pair

    class Spy(real):
        def __post_init__(self):
            seen.append(self.bf_cap)
            super().__post_init__()
    monkeypatch.setattr(LD, "Pair", Spy)
    m = {f"x{k}": [smp(j, 100, "stop", 10, j % 2) for j in range(4)] for k in range(10)}
    LD.cross_seed_test(m, m, n_boot=50, bf_cap=LD.K16)
    assert seen and all(c == LD.K16 for c in seen)


# ---------------------------------------------------------------- items 8 / 9: gen_block with a fake server
CLOSE, OPEN, EOS = 999, 998, 997


def _detok(ids):
    return "".join({CLOSE: "</think>", OPEN: "<think>", EOS: "<|im_end|>"}.get(t, chr(t)) for t in ids)


def _ids(text):
    return [ord(c) for c in text]


def test_gen_block_split_check_and_retained_texts(tmp_path, monkeypatch):
    cap = 40
    think = _ids("ab")
    choices = [
        # natural stop: reasoning / content split right
        {"index": 0, "finish_reason": "stop", "token_ids": think + [CLOSE] + _ids("The answer is 4.") + [EOS],
         "message": {"reasoning_content": "ab", "content": "The answer is 4."}},
        # cut in thinking (qwen3 parser: all in reasoning, content empty)
        {"index": 1, "finish_reason": "length", "token_ids": _ids("x" * cap),
         "message": {"reasoning_content": "x" * cap, "content": ""}},
        # cut while answering
        {"index": 2, "finish_reason": "length", "token_ids": (think + [CLOSE] + _ids("The answer is 4" * 3))[:cap],
         "message": {"reasoning_content": "ab", "content": _detok((think + [CLOSE] + _ids("The answer is 4" * 3))
                                                                  [3:cap])}},
        # natural stop, but the server's answer text is not what the ids say
        {"index": 3, "finish_reason": "stop", "token_ids": think + [CLOSE] + _ids("4") + [EOS],
         "message": {"reasoning_content": "ab", "content": "5"}},
    ]

    async def fake_post(client, url, body, *, timeout, retries=6):
        if url.endswith("/tokenize"):
            return {"tokens": {"</think>": [CLOSE], "<think>": [OPEN]}.get(body["prompt"], _ids(body["prompt"]))}
        if url.endswith("/detokenize"):
            return {"prompt": _detok(body["tokens"])}
        if url.endswith("/chat/completions"):
            return {"choices": choices, "prompt_token_ids": [1, 2, 3]}
        if url.endswith("/completions"):
            return {"choices": [{"text": "So 4.", "finish_reason": "stop"}], "usage": {"completion_tokens": 3}}
        raise AssertionError(url)
    monkeypatch.setattr(G, "post", fake_post)
    monkeypatch.setattr(G, "grade", lambda t, ref: int("4" in (t or "")))
    monkeypatch.setattr(G, "grade_legacy", lambda t, ref: int("4" in (t or "")))
    spec = {"model": "m", "ids": ["q"], "out": str(tmp_path / "j"), "cap": cap, "blocks": [0], "orig_caps": [cap],
            "runtime": {"vllm": "t"}, "split_check": True, "bf": []}
    job = G.Job(spec, {"q": {"messages": [], "reference": "4"}})
    (job.out / "tokens").mkdir(exist_ok=True)
    ep = G.Endpoint("http://x/v1", 4)

    async def go():
        await G.gen_block(None, ep, job, G.Tok(), "q", 0, 10)
    asyncio.run(go())
    ss = {s["j"]: s for s in job.recs["q"]["samples"]}
    assert [ss[j]["state"] for j in range(4)] == ["stop", "cut_thinking", "cut_answer", "stop"]
    assert [ss[j]["split_check"]["match"] for j in range(4)] == [True, True, True, False]
    assert ss[3]["split_check"]["ids_text"] is not None                    # evidence kept for the mismatch
    assert ss[0]["answer_text"] == "The answer is 4." and ss[2]["orig_text"][str(cap)].startswith("The answer")
    assert ss[1]["server_cut_thinking"] and not ss[2]["server_cut_thinking"]
    assert ss[1]["orig_server"] == 0
    rep = AN._split_text({"q": job.recs["q"]["samples"]}, ["q"], 4)
    assert rep["mismatch"] == 1 and rep["by_state"]["cut_thinking"]["checked"] == 1 and rep["items_incomplete"] == 0
    # BF continuation text is kept with its grade
    job.recs["q"]["samples"].append(smp(9, 5000, "length", None, None))

    async def bf():
        await G.bf_one(None, ep, job, G.Tok(), "q", 9, 2048, 10, list(range(5000)), [1, 2, 3])
    asyncio.run(bf())
    s9 = [s for s in job.recs["q"]["samples"] if s["j"] == 9][0]
    assert s9["bf"]["2048"] == 1 and s9["bf_text"]["2048"] == "So 4." and s9["bf_finish"]["2048"] == "stop"


def test_split_text_flags_incomplete_and_unchecked():
    R = {"a": [smp(j, 10, "stop", 3, 1, split_check={"state": "stop", "match": True}) for j in range(4)],
         "b": [smp(j, 10, "stop", 3, 1) for j in range(3)]}
    r = AN._split_text(R, ["a", "b", "c"], 4)
    assert r["items_incomplete"] == 2 and r["unchecked_samples"] == 3 and r["by_state"]["stop"]["checked"] == 4


# ---------------------------------------------------------------- item 10: E3(c) completion
def _e3c_dir(tmp_path, usable=(True, True), score_both=True, n_sessions=8):
    out = tmp_path / "e3c_score"
    rows = []
    for t in range(n_sessions):
        rows.append({"name": f"g0_c{t}", "group": 0, "arm": "E0", "cid": f"c{t}", "order": t * 100,
                     "buildable": True, "usable": usable[t % 2], "cost": {}})
    out.mkdir(parents=True)
    (out / "candidates.json").write_text(json.dumps({"expected": {"0": {"E0": 8}}, "candidates": rows}))
    ids = S.role("P_sel") + S.role("P_eval")
    for name in (["g0_c0", "g0_c1"] if score_both else ["g0_c0"]):
        d = out / "gen" / name
        d.mkdir(parents=True)
        (d / "job_lock.json").write_text(json.dumps({"cap": LD.K64, "mock": True}))
        (d / "records.jsonl").write_text("".join(json.dumps({"id": i, "samples": [smp(j, 100, "stop", 10, 1)
                                                                                  for j in range(4)]}) + "\n"
                                                 for i in ids))
    return out


def test_e3c_complete_only_when_both_arms_complete(tmp_path):
    out = _e3c_dir(tmp_path / "a")
    r = AN.e3c(tmp_path, out, tmp_path / "res")
    assert r["complete"] and r["exit_code"] == 0 and r["arms"]["m_end"]["state"] == "complete"
    out = _e3c_dir(tmp_path / "b", score_both=False)                        # one arm's scoring missing
    r = AN.e3c(tmp_path, out, tmp_path / "res")
    assert not r["complete"] and r["arms"]["zero_like_E0"]["state"] == "scoring_incomplete" and r["exit_code"] == 1
    out = _e3c_dir(tmp_path / "c", usable=(True, False), score_both=False)  # no usable candidate in one arm
    r = AN.e3c(tmp_path, out, tmp_path / "res")
    assert r["no_usable_candidate"] == ["zero_like_E0"] and not r["complete"] and r["exit_code"] == 3
    out = _e3c_dir(tmp_path / "d", n_sessions=6)                            # 3 + 3 sessions
    r = AN.e3c(tmp_path, out, tmp_path / "res")
    assert r["arms"]["m_end"]["state"] == "sessions_incomplete" and r["exit_code"] == 1
    assert AN.main(["e3c", "--run", str(tmp_path), "--score", str(out), "--out", str(tmp_path / "res")]) == 1
    cj = json.loads((out / "candidates.json").read_text())                  # guard not finished
    cj["candidates"][0]["usable"] = None
    (out / "candidates.json").write_text(json.dumps(cj))
    assert AN.e3c(tmp_path, out, tmp_path / "res")["arms"]["m_end"]["state"] in ("sessions_incomplete",
                                                                                 "guard_incomplete")


# ---------------------------------------------------------------- item 11: script implementation identity
def test_script_arm_hash_carries_the_implementation_version(monkeypatch):
    h = AR.grid_hash()
    monkeypatch.setattr(AR, "IMPL_VERSION", "v1")
    assert AR.grid_hash() != h


# ---------------------------------------------------------------- item 12: smoke sandbox / adapters
def test_smoke_sandbox_self_check_wiring(tmp_path, monkeypatch):
    from rsicore import sandbox as SB
    assert SM.self_check_failures({"ok": True, "base_model_writable_from_child": False, "errors": []}) == []
    assert SM.self_check_failures({"ok": False, "errors": ["netns"]}) == ["errors: netns", "ok"]
    assert SM.self_check_failures({"netns": True, "rlimit_as": False}) == ["rlimit_as"]
    def bad_check(*, mem_gb=16, base_model_dir=None):
        return {"ok": False, "errors": ["no netns"], "mem_gb": mem_gb, "base_model_dir": str(base_model_dir)}
    monkeypatch.setattr(SB, "self_check", bad_check, raising=False)

    class A:
        out, mock, model, mem_gb = str(tmp_path), False, "qwen3.8-27b", "8"
    import rsicore.config as RC
    monkeypatch.setattr(RC, "resolve_model", lambda m: tmp_path)
    assert SM.sandbox(A) == 2                                              # real: a failure fails the smoke
    A.mock = True
    assert SM.sandbox(A) == 0                                              # mock: recorded only
    rec = json.loads((tmp_path / "sandbox" / "self_check.json").read_text())
    assert rec["result"]["mem_gb=8"]["ok"] is False and rec["passed"] is None
    assert rec["result"]["mem_gb=8"]["base_model_dir"] == str(tmp_path)    # the base dir is handed to the check
    monkeypatch.setattr(SB, "self_check", lambda **kw: {"ok": True, "errors": []}, raising=False)
    A.mock = False
    assert SM.sandbox(A) == 0
    assert AN._smoke_file(tmp_path / "sandbox" / "self_check.json", True, "x")["ok"]
    assert not AN._smoke_file(tmp_path / "nope.json", True, "x")["ok"]     # real: missing = not passed
    assert AN._smoke_file(tmp_path / "nope.json", False, "x")["ok"]        # mock: recorded only


def test_smoke_adapter_probe_combos_and_mock(tmp_path):
    class Store:
        mods = ([f"layers.0.linear_attn.{x}" for x in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
                                                        "out_proj")]
                + [f"layers.3.self_attn.{x}" for x in ("q_proj", "k_proj", "v_proj", "o_proj")]
                + [f"layers.{i}.mlp.{x}" for i in (0, 3) for x in ("gate_proj", "up_proj", "down_proj")])

        def modules(self):
            return self.mods

        def has(self, m):
            return m in self.mods
    c = SM.probe_combos(Store())
    assert c["leaf_in_proj_qkv"] == ["layers.0.linear_attn.in_proj_qkv"]     # a partial packed group alone
    assert set(c["packed_in_proj_qkvz"]) == {"layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.in_proj_z"}
    assert "layers.3.self_attn.o_proj" in c["script_arm"] and "layers.0.linear_attn.out_proj" in c["script_arm"]
    assert len(c["all_leaves"]) >= 12

    class A:
        out, mock, model, gpus, cost_run = str(tmp_path), True, "m", "0", None
    assert SM.adapters(A) == 0
    rec = json.loads((tmp_path / "adapters" / "adapter_probe.json").read_text())
    assert rec["checked"] is False and "not checked" in rec["note"]


# ---------------------------------------------------------------- item 13: unit cost
def test_unit_cost_excludes_bf_and_failed_blocks(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"gen_seconds": 100.0, "bf_seconds": 50.0, "blocks_generated": 10,
                                                    "blocks_failed": 2}))
    u = SM.unit_cost(tmp_path, n_gpus=7)
    assert u["gpu_seconds_per_sample"] == 100.0 * 7 / 40 and u["contaminated_by_errors"]
    assert SM.unit_cost(tmp_path / "none", 7)["gpu_seconds_per_sample"] is None


def test_e1_merge_pilot_digest_inputs_and_rebuilt_check(tmp_path):
    from fw01 import e1 as E1
    rep = {"steps": [{"step": 1, "tensor_digests": {"k": "aa"}}, {"step": 2, "tensor_digests": {"k": "bb"}}]}
    (tmp_path / "r.json").write_text(json.dumps(rep))

    class A:
        expect_digests, pilot_models, adapters = str(tmp_path / "r.json"), None, ["c1", "c2"]
    ex = E1._expected_digests(A, 2)
    assert ex[1] == {"k": "aa"} and ex[2] == {"k": "bb"} and ex["any"]
    A.expect_digests, A.pilot_models = None, ["-"]
    with pytest.raises(SystemExit, match="entries"):
        E1._expected_digests(A, 2)
    m = tmp_path / "merged"
    m.mkdir()
    assert E1.rebuilt_check(m) is None                                     # not a rebuilt checkpoint
    (m / "fw01_merge_report.json").write_text(json.dumps({"pilot_mismatch_steps": [2], "device": "cpu",
                                                          "accepted_as_stand_in": False}))
    with pytest.raises(SystemExit, match="differ"):
        E1.rebuilt_check(m)                                                # never used silently
    (m / "fw01_merge_report.json").write_text(json.dumps({"pilot_mismatch_steps": [2], "device": "cpu",
                                                          "accepted_as_stand_in": True}))
    assert E1.rebuilt_check(m)["accepted_as_stand_in"]


def test_collect_verifies_the_session_record_of_the_screen(tmp_path):
    """lora_code.run records gen_XX/fw01_session.json screen {ids_sha256, items_sha256}: verified when present."""
    ids = S.role("screen_1")[:5]
    f = tmp_path / "screen.json"
    f.write_text(json.dumps(ids))
    rd = tmp_path / "run"
    _session_run(rd, f)
    (rd / "gen_00" / "fw01_session.json").write_text(json.dumps({"screen": {"ids_sha256": S.sha(ids)}}))
    SC.collect([rd], tmp_path / "ok")
    rec = json.loads((tmp_path / "ok" / "candidates.json").read_text())["identity"]["screens"]["1"]
    assert list(rec["session_recorded"].values()) == [True]
    (rd / "gen_00" / "fw01_session.json").write_text(json.dumps({"screen": {"ids_sha256": S.sha(ids[:4])}}))
    with pytest.raises(SystemExit, match="screen changed"):
        SC.collect([rd], tmp_path / "bad")
