"""iter-2 stage 1 pipeline pieces that the mock end-to-end run cannot see (impl-audit, 2026-12-10): real-mode item
loading for H_dev with a stub tokenizer, the seed plan (selection blocks never reused, zero adapters disjoint, common
random numbers for candidate / matched random), a mock stream that depends on (item, sample seed, weights) like vLLM,
records loading (last line wins, duplicates refused), the run-lock re-check, the frozen-record checks and the gate's
reporting flags. CPU only; no server, no model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse import config as C  # noqa: E402
from rse.i2 import config as K  # noqa: E402
from rse.i2 import outcomes as O  # noqa: E402
from rse.i2 import score as SC2  # noqa: E402
from rse.i2 import stage1 as S1  # noqa: E402


# ---------------------------------------------------------------- real item files (exported from the pool)
@pytest.fixture(scope="module")
def items_dir(tmp_path_factory):
    from rse import items as IT
    if not Path(IT.POOL_FILE).exists():
        pytest.skip(f"{IT.POOL_FILE} not present (./download_data.sh)")
    d = tmp_path_factory.mktemp("rse_items_i2")
    IT.export(d)
    return d


class StubTok:
    """Stand-in for the checkpoint tokenizer: a chat template that joins the messages, 1 token per 4 characters."""

    def __init__(self):
        self.calls = 0

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        assert tokenize is False and add_generation_prompt and enable_thinking
        self.calls += 1
        return "".join(f"<|{m['role']}|>{m['content']}" for m in msgs) + "<|assistant|><think>\n"

    def __call__(self, txt, add_special_tokens=False):
        return {"input_ids": list(range(max(1, len(txt) // 4)))}


def test_load_items_hdev_real(items_dir):
    from rse.i2 import sets2 as S2
    hd = S2.load_hdev()
    rows = S2.load_items("H_dev", items_dir)
    assert list(rows) == hd["ids"] and len(rows) == len(hd["ids"]) > 0
    assert all(r["messages"] and r["messages"][0]["role"] == "user" and r.get("reference") is not None
               for r in rows.values())


def test_load_items_hdev_completeness(items_dir, monkeypatch):
    from rse import items as IT
    from rse.i2 import sets2 as S2
    real = IT.load

    def short(role, d=None, *a, **k):
        r = real(role, d, *a, **k)
        if role == "E_b":
            r.pop(next(i for i in S2.load_hdev()["ids"] if i in r))
        return r
    monkeypatch.setattr(IT, "load", short)
    with pytest.raises(SystemExit, match="have no row"):
        S2.load_items("H_dev", items_dir)


def test_check_context_hdev_real_path(items_dir, monkeypatch):
    """BLOCKER B1: the real (non-mock) context check on role H_dev loads the items and runs the tokenizer."""
    from rse import items as IT
    from rse.i2 import sets2 as S2
    monkeypatch.setenv(IT.ITEMS_ENV, str(items_dir))
    ids = S2.load_hdev()["ids"]
    tok = StubTok()
    r = SC2.check_context(ids, "H_dev", K.CAP_120K, mock=False, tokenizer=tok)
    assert tok.calls == len(ids) and r["max_prompt_tokens"] > 20 and not r["mock_estimate"]
    with pytest.raises(SystemExit, match="refusing before any server starts"):
        SC2.check_context(ids, "H_dev", K.MAX_MODEL_LEN, mock=False, tokenizer=tok)
    with pytest.raises(SystemExit, match="have no item row"):
        SC2.check_context(ids + ["nope"], "H_dev", K.CAP_64K, mock=False, tokenizer=tok)


def _screen_adapters():
    lay = S1.seed_layout(S1.ZERO_SCREEN, K.SCREEN_ZERO_SAMPLES, K.SCREEN_SAMPLES)
    ads = []
    for c in K.CANDIDATES:
        ads.append({"name": c, "kind": "candidate", "samples": K.SCREEN_SAMPLES, "blocks": lay["candidate"]})
        ads.append({"name": K.RANDOM_OF[c], "kind": "candidate", "samples": K.SCREEN_SAMPLES, "blocks": lay["candidate"],
                    "paired_with": c})
    ads += [{"name": z, "kind": "zero", "samples": K.SCREEN_ZERO_SAMPLES, "blocks": lay["zero"][z]}
            for z in S1.ZERO_SCREEN]
    return ads


def test_build_jobs_hdev_real_path(items_dir, monkeypatch, tmp_path):
    """BLOCKER B1: real fw01.gen jobs for H_dev (item rows, served names, seed blocks), no server needed to build."""
    from rse import items as IT
    from rse.i2 import sets2 as S2
    monkeypatch.setenv(IT.ITEMS_ENV, str(items_dir))
    ids = S2.load_hdev()["ids"]
    shard = SC2.shard_of(ids, 3)
    by_shard = {k: [i for i in ids if shard[i] == k] for k in range(3)}
    ads = _screen_adapters()
    base = {"dataset": "simple_math_pool", "cap": K.CAP_64K, "seed": C.SEED, "orig_caps": K.ORIG_CAPS,
            "bf": K.BF_CAPS, "decoding": dict(C.DECODING), "block_n": K.BLOCK_N, "runtime": {"stub": True},
            "keep_tokens": True}
    usable = {a["name"]: True for a in ads if a["kind"] != "zero"}
    specs = SC2.job_specs(ads, usable, by_shard, base, tmp_path, "screen", False, {"T1": "d1"}, "fp")
    assert all("mock_skill" not in s for s in specs)
    jobs = SC2._build_jobs(specs, "H_dev", mock=False)
    assert len(jobs) == len(ads) * 3
    zj = [j for j in jobs if j.out.name.startswith("z")]
    assert {j.model for j in zj} == {"z0"}                    # one served zero LoRA
    assert sorted({tuple(j.blocks) for j in zj}) == [(1, 2), (3, 4), (5, 6), (7, 8)]
    assert all(j.items[i]["messages"] for j in jobs for i in j.ids) and not any(j.bf_caps for j in jobs)
    assert all(j.orig_caps == [K.CAP_64K] for j in jobs)      # fw01.gen always keeps the cap itself
    with pytest.raises(SystemExit, match="have no item row"):
        SC2._build_jobs([dict(specs[0], ids=specs[0]["ids"] + ["nope"], out=str(tmp_path / "x"))], "H_dev",
                        mock=False)


def test_load_items_hconf_real(items_dir, tmp_path):
    from rse.i2 import sets2 as S2
    man = S2.export_items(items_dir)
    rows = S2.load_items(K.HCONF_ROLE, items_dir)
    assert man["n"] == len(rows) == K.HCONF_N and all(r["messages"] for r in rows.values())


# ---------------------------------------------------------------- seed plan
def test_seed_layouts_pass_the_plan():
    bl = SC2.check_seed_plan(_screen_adapters(), K.SELECTION_BLOCKS["H_dev"])
    assert bl["T1"] == bl["R-T1"] == bl["z0"] == [1, 2]
    for cnt in (K.CONF_DEFAULT, {"ref_samples": 24, "finalist_samples": 12, "random_samples": 12}):
        per = cnt["ref_samples"] // K.CONF_ZERO_ADAPTERS
        lay = S1.seed_layout(S1.ZERO_CONF, per, cnt["finalist_samples"])
        ads = [{"name": "C1", "kind": "candidate", "samples": cnt["finalist_samples"], "blocks": lay["candidate"]},
               {"name": "R-C1", "kind": "candidate", "samples": cnt["random_samples"], "blocks": lay["candidate"],
                "paired_with": "C1"}]
        ads += [{"name": z, "kind": "zero", "samples": per, "blocks": lay["zero"][z]} for z in S1.ZERO_CONF]
        bl = SC2.check_seed_plan(ads, K.SELECTION_BLOCKS[K.HCONF_ROLE])
        allz = bl["c0"] + bl["c1"]
        assert len(set(allz)) == len(allz) and 0 not in allz and bl["C1"] == bl["c0"][:len(bl["C1"])]
    # every (item, sample seed) of the pooled screening reference is distinct, and none is a selection seed
    ads = _screen_adapters()
    seeds = [O.sample_seed(C.SEED, K.BLOCK_N * b + k, K.BLOCK_N) for a in ads if a["kind"] == "zero"
             for b in a["blocks"] for k in range(K.BLOCK_N)]
    assert len(seeds) == len(set(seeds)) == K.SCREEN_ZERO_ADAPTERS * K.SCREEN_ZERO_SAMPLES
    assert not set(seeds) & {42, 43}


@pytest.mark.parametrize("bad,msg", [
    ({"z1": [1, 2]}, "share block"),
    ({"z0": [0, 1]}, "selection block"),
    ({"R-T1": [3, 4]}, "must be equal"),
])
def test_seed_plan_refusals(bad, msg):
    ads = [dict(a, blocks=bad.get(a["name"], a["blocks"])) for a in _screen_adapters()]
    with pytest.raises(SystemExit, match=msg):
        SC2.check_seed_plan(ads, K.SELECTION_BLOCKS["H_dev"])


def test_legacy_blocks_and_expected_jobs():
    assert SC2.blocks_of(4) == [0, 1] and SC2.blocks_of(4, 3) == [3, 4]
    ads = [{"name": "z1", "kind": "zero", "samples": 4, "blocks": [3, 4]}]
    ej = SC2.expected_jobs(ads, {}, 1, {"a": 0})
    assert ej == {"z1__s0": (["a"], [6, 7, 8, 9])}


def _mock_records(tmp_path, ads, cap=K.CAP_64K, label="screen", seed_dir="gen"):
    from fw01 import gen as G
    ids = ["dapo/a", "dapo/b", "dapo/c"]
    base = {"dataset": "simple_math_pool", "cap": cap, "seed": C.SEED, "orig_caps": [], "bf": [],
            "decoding": dict(C.DECODING), "block_n": K.BLOCK_N, "runtime": {"mock": True}, "keep_tokens": False}
    out = tmp_path / seed_dir
    specs = SC2.job_specs(ads, {a["name"]: True for a in ads}, {0: ids}, base, out, label, True, {"T1": "dT1"}, "fp")
    jobs = SC2._build_jobs(specs, "H_dev", mock=True)
    G.mock_jobs(jobs)
    from rse.readouts import load_records
    return {a["name"]: load_records(out / "gen" / SC2.job_name(a["name"], 0)) for a in ads}


def test_mock_stream_depends_on_item_seed_and_weights(tmp_path, monkeypatch):
    """impl-audit B2 (c): two zero adapters given the same seed blocks produce the SAME trajectories in mock (as
    seeded vLLM would); disjoint blocks give distinct ones; another weights identity gives another stream."""
    monkeypatch.delenv("RSE_I2_MOCK_SKILL", raising=False)
    same = _mock_records(tmp_path / "same", [{"name": "z0", "kind": "zero", "samples": 4, "blocks": [1, 2]},
                                             {"name": "z1", "kind": "zero", "samples": 4, "blocks": [1, 2]}])
    strip = lambda recs: {i: [(s["j"], s["n_tok"], s["finish"], s.get("correct")) for s in v] for i, v in recs.items()}  # noqa: E731
    assert strip(same["z0"]) == strip(same["z1"])
    dis = _mock_records(tmp_path / "dis", [{"name": "z0", "kind": "zero", "samples": 4, "blocks": [1, 2]},
                                           {"name": "z1", "kind": "zero", "samples": 4, "blocks": [3, 4]}])
    a = {i: [s["n_tok"] for s in v] for i, v in dis["z0"].items()}
    b = {i: [s["n_tok"] for s in v] for i, v in dis["z1"].items()}
    assert a != b
    # a selection sample (block 0, 64k) and a comparison sample on the same block at 120k: the same stream
    s64 = _mock_records(tmp_path / "s64", [{"name": "zsel", "kind": "zero", "samples": 2, "blocks": [0]}])
    s120 = _mock_records(tmp_path / "s120", [{"name": "c0", "kind": "zero", "samples": 2, "blocks": [0]}],
                         cap=K.CAP_120K, label="confirm")
    n64 = {i: [s["n_tok"] for s in v] for i, v in s64["zsel"].items()}
    n120 = {i: [s["n_tok"] for s in v] for i, v in s120["c0"].items()}
    assert all(n64[i] == n120[i] for i in n64 if all(x < K.CAP_64K for x in n64[i]))


# ---------------------------------------------------------------- records and the selection seed check
def _write_job(d: Path, lines: list):
    d.mkdir(parents=True, exist_ok=True)
    (d / "records.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def _s(j, fin="stop", c=0, n=100):
    return {"j": j, "n_tok": n, "finish": fin, "correct": c if fin == "stop" else None}


def test_records_last_line_wins_and_duplicates(tmp_path):
    _write_job(tmp_path / "a__s0", [{"id": "x", "samples": [_s(2)]}, {"id": "x", "samples": [_s(2, c=1), _s(3)]}])
    r = O.Records.from_job_dirs("st", "a", [tmp_path / "a__s0"], seed=42, block_n=2)
    assert [s["correct"] for _, s in r.samples["x"]] == [1, 0]           # the last line only
    _write_job(tmp_path / "a__s1", [{"id": "x", "samples": [_s(3)]}])
    with pytest.raises(SystemExit, match="in two job dirs"):
        O.Records.from_job_dirs("st", "a", [tmp_path / "a__s0", tmp_path / "a__s1"])
    _write_job(tmp_path / "b__s0", [{"id": "x", "samples": [_s(2), _s(2)]}])
    with pytest.raises(SystemExit, match="twice"):
        O.Records.from_job_dirs("st", "b", [tmp_path / "b__s0"])


def test_selection_seed_overlap_refused_across_stages(tmp_path):
    _write_job(tmp_path / "sel", [{"id": "x", "samples": [_s(0, c=0), _s(1, c=0)]}])
    _write_job(tmp_path / "ref_bad", [{"id": "x", "samples": [_s(0), _s(1), _s(2), _s(3)]}])
    _write_job(tmp_path / "ref_ok", [{"id": "x", "samples": [_s(2), _s(3), _s(4), _s(5)]}])
    sel = O.Records.from_job_dirs("hconf:1", "zsel", [tmp_path / "sel"], seed=42, block_n=2)
    bad = O.Records.from_job_dirs("confirm:2", "c0", [tmp_path / "ref_bad"], seed=42, block_n=2)
    ok = O.Records.from_job_dirs("confirm:2", "c0", [tmp_path / "ref_ok"], seed=42, block_n=2)
    with pytest.raises(O.SampleOverlap, match="decoding seed of a selection sample"):
        O.compare(None, bad, ["x"], K.CAP_64K, selection=sel, n_boot=10)
    O.compare(None, ok, ["x"], K.CAP_64K, selection=sel, n_boot=10)
    # selection samples that are not records of this run (H_dev: iter-0 block 0)
    ss = O.selection_seed_keys(["x"], 42, [0], 2)
    assert ss == {("x", 42), ("x", 43)}
    with pytest.raises(O.SampleOverlap):
        O.compare(None, bad, ["x"], K.CAP_64K, selection_seeds=ss, n_boot=10)
    unknown = O.Records.from_job_dirs("confirm:2", "c0", [tmp_path / "ref_ok"])
    with pytest.raises(O.SampleOverlap, match="no seed scheme"):
        O.compare(None, unknown, ["x"], K.CAP_64K, selection_seeds=ss, n_boot=10)


def test_hdev_selection_seeds_cover_iter0_block0():
    assert S1.hdev_selection_seeds(["a"]) == {("a", 42), ("a", 43)}


# ---------------------------------------------------------------- run lock, finalist, H_conf records, gate checks
def test_lock_rechecks_core_fields(tmp_path, monkeypatch):
    from rse import runlock as RL
    monkeypatch.setenv(C.TOKENIZER_SHA_ENV, "tok-a")
    core = dict(S1.lock_want(False), iteration="iter-2 stage 1")
    RL.create(tmp_path, core)
    S1.lock(tmp_path, False)
    monkeypatch.setenv(C.TOKENIZER_SHA_ENV, "tok-b")
    with pytest.raises(SystemExit, match="tokenizer_sha256"):
        S1.lock(tmp_path, False)
    monkeypatch.setenv(C.TOKENIZER_SHA_ENV, "tok-a")
    monkeypatch.setattr(C, "MODEL", "qwen3.8-27b")
    with pytest.raises(SystemExit, match="model"):
        S1.lock(tmp_path, False)
    monkeypatch.setattr(C, "MODEL", core["model"])
    monkeypatch.setattr(C, "gdn_backend", lambda: "other-backend")
    with pytest.raises(SystemExit, match="backend"):
        S1.lock(tmp_path, False)


def _no_finalist_run(tmp_path):
    P = S1.Paths(tmp_path)
    S1._dump(P.screen / "screening.json", {"finalist": None, "candidates": {}})
    S1._dump(P.finalist, S1._sealed({"finalist": None, "terminal": "no_finalist",
                                     "screening_sha256": S1._sha_file(P.screen / "screening.json")}))
    return P


def test_finalist_checks_screening_and_select_does_not_rewrite(tmp_path, monkeypatch):
    P = _no_finalist_run(tmp_path)
    monkeypatch.setattr(S1, "lock", lambda run_dir, mock: {})
    before = (P.screen / "screening.json").read_bytes()
    assert S1.select(tmp_path, True, n_boot=50)["terminal"] == "no_finalist"      # no screening recomputation
    assert (P.screen / "screening.json").read_bytes() == before
    with pytest.raises(SystemExit, match="terminal 'no finalist'"):
        S1.require_finalist(tmp_path, True, "hconf-score")
    (P.screen / "screening.json").write_text(json.dumps({"finalist": None, "candidates": {}, "edited": 1}))
    with pytest.raises(SystemExit, match="changed after the finalist was frozen"):
        S1.finalist(tmp_path, True)


def test_require_finalist_before_select(tmp_path):
    with pytest.raises(SystemExit, match="no finalist record"):
        S1.require_finalist(tmp_path, True, "hconf-score")


def test_hconf_selection_dir_must_be_relative(tmp_path):
    P = S1.Paths(tmp_path)
    assert S1.selection_dir(P, {"selection": {"stage_dir": "hconf/screen"}}) == tmp_path / "hconf" / "screen"
    with pytest.raises(SystemExit, match="relative"):
        S1.selection_dir(P, {"selection": {"stage_dir": str(tmp_path / "hconf" / "screen")}})
    with pytest.raises(SystemExit, match="relative"):
        S1.selection_dir(P, {"selection": {"stage_dir": "../other/hconf/screen"}})


def test_confirm_selection_must_match_declared():
    hc = {"selection": {"seed": 42, "blocks": [0], "block_n": 2}}
    assert S1.confirm_selection(hc)["blocks"] == [0]
    with pytest.raises(SystemExit, match="not the declared"):
        S1.confirm_selection({"selection": {"seed": 42, "blocks": [1], "block_n": 2}})


def test_gate_checks_confirm_stage_digests(tmp_path):
    P = S1.Paths(tmp_path)
    SC2.stage_record(P.confirm, {"adapters": [{"name": "C1", "art_digest": "d1"}, {"name": "R-C1", "art_digest": "r1"}]})
    fin = {"finalist": "C1", "random": "R-C1", "adapter": {"art_digest": "d1"}, "random_adapter": {"art_digest": "r1"}}
    S1.check_confirm_stage(P, fin)
    with pytest.raises(SystemExit, match="scored C1 with digest d1"):
        S1.check_confirm_stage(P, dict(fin, adapter={"art_digest": "d2"}))


def _b(point, lo, hi):
    return {"point": point, "lo": lo, "hi": hi}


def test_flag_64k_only_not_on_unresolved():
    rd64 = {"dC": _b(6, 1, 11)}
    unres = {"dC": _b(4, -1, 9)}
    assert S1.flag_64k_only(rd64, unres, "unresolved") == {"flag": False, "pending": True}
    rej = {"dC": _b(0, -3, 3)}
    assert S1.flag_64k_only(rd64, rej, "reject") == {"flag": True, "pending": False}
    assert S1.flag_64k_only({"dC": _b(1, -1, 3)}, rej, "reject") == {"flag": False, "pending": False}


def test_g1_notes_are_descriptive_only():
    rd = {"L": _b(-5, -9, -1), "vs_random_dC": _b(1, -2, 4), "dT": _b(0, -1, 1), "dC": _b(16, 12, 20)}
    assert S1.g1(rd, 3.0)["verdict"] == "unresolved"            # the rule is unchanged
    assert any("L 的上界" in n for n in S1.g1_notes(rd, "unresolved"))
    assert S1.g1_notes(rd, "reject") == []


def _gate_out(verdict="reject", dC_hi=4.0, flag=False, pending=False):
    rd = {k: _b(0.0, -1.0, 1.0) for k in ("dC", "dW", "dT", "L", "B", "T_ref", "vs_random_dC")}
    rd["dC"] = _b(1.0, -2.0, dC_hi)
    return {"mock": True, "verdict": verdict, "next": "x", "screening": None,
            "finalist": {"finalist": "C1", "record_sha256": "a" * 64, "adapter": {"art_digest": "d", "file_sha256": "f" * 64}},
            "readout_120k": rd, "readout_64k": rd, "flag_64k_only": flag, "flag_64k_only_pending": pending,
            "notes": [], "counts": {"ref_samples": 16, "finalist_samples": 8, "random_samples": 8,
                                    "ni_margin_points": 3.0, "source": "s"},
            "h_conf": {"n": 100, "sha256": "b" * 64, "n_hard": 110, "n_pool": 1200, "n_excluded": 10},
            "usable": {"finalist": True, "random": True},
            "g1": {"verdict": verdict, "margin": 3.0, "overlap_note": None,
                   "conditions": {"L_lower_gt_0": False, "vs_random_lower_gt_0": False, "truncation_non_inferior": True}}}


def test_report_uses_reject_constant_and_pending_flag(monkeypatch):
    from rse.i2 import report as RP
    md = RP.stage1_md(_gate_out(dC_hi=4.0))
    assert "否定条件（ΔC 上界 < +5）：是" in md
    monkeypatch.setattr(K, "REJECT_UPPER_POINTS", 3.0)
    md = RP.stage1_md(_gate_out(dC_hi=4.0))
    assert "否定条件（ΔC 上界 < +3）：否" in md
    md = RP.stage1_md(_gate_out(verdict="unresolved", dC_hi=9.0, pending=True))
    assert "待定" in md and "长度机制，不算能力提升" not in md


# ---------------------------------------------------------------- sets, serving
def test_check_disjoint_excluded_source_sets():
    from rse import sets as SE
    from rse.i2 import sets2 as S2
    src = SE.source()
    ok = S2.load_hconf()["ids"]
    S2.check_disjoint(ok, src=src)
    bad = sorted(ok[1:] + [sorted(src["selfwrite_eval"])[0]])
    with pytest.raises(SystemExit, match="selfwrite_eval"):
        S2.check_disjoint(bad, src=src)
    with pytest.raises(SystemExit, match="not in the source pool"):
        S2.check_disjoint(ok[1:] + ["not-a-pool-id"], src=src)


def test_max_loras_matches_guard_launch():
    from rse import score as SC
    assert K.MAX_LORAS == SC.MAX_LORAS
    assert SC2.served_count(_screen_adapters()) == 6 + 1 + 1 <= K.MAX_LORAS
    assert SC2.served_names(_screen_adapters(), {a["name"]: "/x" for a in _screen_adapters()})[-1] == "z0"


def test_no_bf_or_orig_passes():
    assert K.BF_CAPS == [] and K.ORIG_CAPS == [] and K.KEEP_TOKENS["hconf"] is False


# ---------------------------------------------------------------- integration (cross-owner changes, 2026-12-10)
def test_cli_rule_ids_accepts_list_spec_and_audit(tmp_path):
    from rse.i2 import cli
    assert cli._rule_ids(None) == []
    (tmp_path / "l.json").write_text(json.dumps(["a", "b"]))
    assert cli._rule_ids(str(tmp_path / "l.json")) == ["a", "b"]
    spec = {"a": {"rules": ["R2_gold_float"], "p_w": 0.0}}
    (tmp_path / "s.json").write_text(json.dumps(spec))
    assert cli._rule_ids(str(tmp_path / "s.json")) == spec
    (tmp_path / "g.json").write_text(json.dumps({"rows": [], "reviewed": {}, "rule_spec": spec}))
    assert cli._rule_ids(str(tmp_path / "g.json")) == spec


def test_cli_step0_calibrate_uses_suite_and_v2_renderer(tmp_path, monkeypatch):
    """step0-calibrate runs step0.calibration_suite (revision 2) and renders with step0.calibration_md; --from-json
    re-renders without simulating (the old report.calibration_md looked up tau = 0.08, no longer in TAUS)."""
    from rse.i2 import cli
    from rse.i2 import step0 as S
    seen = {}

    def suite(root, reps, rule_ids, quick, log):
        seen.update(root=root, reps=reps, rule_ids=rule_ids, quick=quick)
        return {"seconds": 1.5, "main": {}}
    monkeypatch.setattr(S, "calibration_suite", suite)
    monkeypatch.setattr(S, "calibration_md", lambda res: f"MD {sorted(res)}\n")
    spec = {"x": {"rules": ["R1_format"], "p_w": 0.5}}
    (tmp_path / "ga.json").write_text(json.dumps({"rule_spec": spec}))
    out = tmp_path / "o"
    assert cli.main(["step0-calibrate", "--iter1", str(tmp_path), "--out", str(out), "--reps", "7", "--quick",
                     "--rule-ids", str(tmp_path / "ga.json")]) == 0
    assert seen == {"root": tmp_path, "reps": 7, "rule_ids": spec, "quick": True}
    assert json.loads((out / "calibration.json").read_text())["seconds"] == 1.5
    assert (out / "calibration.md").read_text() == "MD ['main', 'seconds']\n"
    monkeypatch.setattr(S, "calibration_suite", lambda *a, **k: pytest.fail("re-render must not simulate"))
    out2 = tmp_path / "o2"
    assert cli.main(["step0-calibrate", "--iter1", "x", "--out", str(out2), "--from-json",
                     str(out / "calibration.json")]) == 0
    assert (out2 / "calibration.md").exists() and not (out2 / "calibration.json").exists()


def test_report_has_no_stale_revision1_renderers():
    from rse.i2 import report as RP
    for name in ("audit_md", "calibration_md", "calibration_conclusion"):
        assert not hasattr(RP, name)
    assert "unresolved" in RP.JUDGE_ZH


def test_build_passes_the_run_gpus(tmp_path, monkeypatch):
    from rse.i2 import build as B
    seen = {}
    monkeypatch.setattr(S1, "lock", lambda rd, mock: {})
    monkeypatch.setattr(B, "build_all", lambda out, mock, sb, run1, log=None, gpus=None:
                        seen.setdefault("gpus", gpus) and {"rows": []} or {"rows": []})
    S1.build(tmp_path, True, [3, 4])
    assert seen["gpus"] == [3, 4]


def test_length_summary_is_descriptive():
    r = O.Records("screen", "T1")
    r.add("a", [{"j": 0, "n_tok": 100, "finish": "stop"}, {"j": 1, "n_tok": 65536, "finish": "length"}], "d")
    r.add("b", [{"j": 0, "n_tok": 300, "finish": "stop"}], "d")
    s = S1.length_summary(r, ["a", "b"])
    assert s["n_samples"] == 3 and s["finished_share"] == pytest.approx(2 / 3)
    assert s["finished_n_tok"]["p50"] == 200 and s["n_tok"]["p50"] == 300
    assert S1.length_summary(None, ["a"]) is None and S1.length_summary(r, ["zz"]) is None
