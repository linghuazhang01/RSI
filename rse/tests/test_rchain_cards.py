"""rchain cards and the cumulative ledger (rse/rchain/cards.py) on a synthetic generation: the rse.notes file contract
(Evidence.from_files accepts the files, the validator passes the mock notes), probe intervals from the probe item files,
gate numbers recomputed from stage records with rse.i2.outcomes.compare(level=0.975), cumulative ledger naming
('<name>@g<k>'), process features (probes used, shrank after a probe), and the id scan (no fold id on a card)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.b32 import common as CM  # noqa: E402
from rse.i2 import outcomes as O  # noqa: E402
from rse.rchain import cards as CA  # noqa: E402
from rse.rchain import paths as PA  # noqa: E402

H_IDS = [f"dapo/00000000-0000-4000-8000-{k:012d}" for k in range(30)]
V_IDS = [f"dapo/00000000-0000-4000-9000-{k:012d}" for k in range(20)]


def _rec(stage, model, by_item, j0=0):
    r = O.Records(stage, model, seed=42, block_n=2)
    for i, oc in by_item.items():
        r.add(i, [{"j": j0 + k, "finish": "length" if o == "T" else "stop", "n_tok": 32768 if o == "T" else 900,
                   "correct": None if o == "T" else int(o == "C")} for k, o in enumerate(oc)], model)
    return r


class FakeDom:
    """records(stage_dir, adapter) from synthetic per-adapter outcome strings."""

    def __init__(self, gp):
        self.gp = gp
        H, V = H_IDS, V_IDS
        self.r = {("H", "zT"): _rec("H", "zT", {i: "CTCWCTCT" for i in H}, 4),
                  ("H", "zC"): _rec("H", "zC", {i: "CTCTWTCT" for i in H}, 12),
                  ("H", "CA_t01"): _rec("H", "CA_t01", {i: "CCCCCCCT" for i in H}, 4),
                  ("H", "CAR_t01"): _rec("H", "CAR_t01", {i: "CTCTCTCW" for i in H}, 4),
                  ("V", "zV"): _rec("V", "zV", {i: "CCCC" for i in V}, 4),
                  ("V", "CA_t01"): _rec("V", "CA_t01", {i: "CCCC" for i in V}, 4),
                  ("V", "CAR_t01"): _rec("V", "CAR_t01", {i: "CCCW" for i in V}, 4)}

    def records(self, stage_dir, adapter):
        return self.r[(Path(stage_dir).name, adapter)]


def _edit(layers, rel=0.05, leaves=("down_proj",)):
    mods = [f"layers.{x}.mlp.{lf}" for x in layers for lf in leaves]
    return {"modules": mods, "n_modules": len(mods), "layers": list(layers), "leaves": list(leaves),
            "types": [f"mlp.{lf}" for lf in leaves], "ranks": [8], "max_rank": 8, "rel_max": rel, "rel_total": rel * 2,
            "rel": {m: rel for m in mods}, "type": "rank1"}


NOTE = {"诊断": "对照 C 与非 C 样本的思考前缀激活差异", "假设": "差异方向推动思考过长", "构造": "在第 10、12 层 down_proj 上 rank1",
        "自检": "检查范数与秩", "预期": "gain: +1.5 points, length: shorter"}


def make_gen(root: Path, g: int = 1, with_gate: bool = True, probe_shift: int = 0) -> tuple:
    """A synthetic generation g under chain root `root` (math): candidates.json (3 editors + 3 randoms), filter.json,
    probe results and item files, frozen.json, gate.json and two gate stage dirs (records come from FakeDom)."""
    cp = PA.ChainPaths(root, "math")
    gp = cp.gen(g)
    gp.root.mkdir(parents=True, exist_ok=True)
    rows = []
    for th, layers in ((0, [10, 12]), (1, [10, 12]), (2, [20])):
        name, rn = f"CA_t{th:02d}", f"CAR_t{th:02d}"
        calls = ["acts", "direction", "rank1"] + (["probe", "scale", "probe"] if th == 1 else (["probe"] if th == 2 else []))
        rows.append({"name": name, "kind": "editor", "arm": "attr", "status": "ok", "thread": th,
                     "art_digest": f"d{th}", "edit": _edit(layers), "paired_with": None,
                     "process": {"diag_first": True, "diag_calls": 3 if th else 1, "diag_tools": ["acts"],
                                 "self_check": th == 1, "n_calls": len(calls)},
                     "session_calls": calls, "program_tools": ["acts", "rank1"], "note": NOTE if th == 1 else None,
                     "consistency": {"flag": "一致"}, "trace": None})
        rows.append({"name": rn, "kind": "random", "arm": "random-attr", "status": "ok", "thread": th,
                     "paired_with": name, "art_digest": f"r{th}", "edit": dict(_edit(layers), type="random_like (matched)")})
    gp.collect.mkdir(parents=True, exist_ok=True)
    gp.candidates.write_text(json.dumps({"rows": rows, "mock": True}))
    res = gp.probe / "results"
    res.mkdir(parents=True, exist_ok=True)
    probes = {"t01_aaaa": (1, 3, "editor", "2026-12-12T01:00:00Z"), "t01_bbbb": (1, 6, "editor", "2026-12-12T02:00:00Z"),
              "t02_cccc": (2, -2, "editor", "2026-12-12T01:30:00Z"), "s_CA_t00": (0, 1, "script", "2026-12-12T03:00:00Z")}
    for pid, (th, shift, kind, fin) in probes.items():
        shift += probe_shift
        items = [{"k": k, "cand": [1 + (k + shift) % 2, 0, 1 - (k + shift) % 2], "zero": [1 if k % 3 else 0, 0, 1 if not k % 3 else 1],
                  "think_cand": [900, 1000], "think_zero": [1000, 1100]} for k in range(48)]
        for it in items:                                  # every item: 2 samples per side
            it["cand"] = [it["cand"][0], 0, 2 - it["cand"][0]]
            it["zero"] = [it["zero"][0], 0, 2 - it["zero"][0]]
        (res / f"{pid}.items.json").write_text(json.dumps({"items": items}))
        (res / f"{pid}.json").write_text(json.dumps({"pid": pid, "ok": True, "kind": kind, "thread": th, "dC": 1.0 * shift,
                                                     "dT": -1.0 * shift, "dW": 0.0, "se_dC": 3.0,
                                                     "median_think_change_tokens": -300 if th == 1 else 50,
                                                     "finished": fin, "n_items": 48, "samples_per_item": 2}))
    ranked = [{"name": "CA_t01", "probe_pid": "t01_bbbb", "probe_kind": "editor", "dC": 6.0, "eligible": True,
               "random": "CAR_t01", "status": "ok", "rel_total": 0.1, "why": "top", "guard_reject": False},
              {"name": "CA_t00", "probe_pid": "s_CA_t00", "probe_kind": "script", "dC": 1.0, "eligible": True,
               "random": "CAR_t00", "status": "ok", "rel_total": 0.1, "why": "", "guard_reject": False},
              {"name": "CA_t02", "probe_pid": "t02_cccc", "probe_kind": "editor", "dC": -2.0, "eligible": False,
               "random": "CAR_t02", "status": "ok", "rel_total": 0.1, "why": "guard", "guard_reject": True}]
    CM.dump(gp.filter, CM.sealed({"generation": g, "ranked": ranked, "top": ["CA_t01"] if with_gate else [],
                                  "randoms": {"CA_t01": "CAR_t01", "CA_t00": "CAR_t00", "CA_t02": "CAR_t02"}}))
    CM.dump(gp.frozen, CM.sealed({"H": {"ids": H_IDS, "sha256": CM.sha_ids(H_IDS), "n": len(H_IDS)},
                                  "V": {"ids": V_IDS, "sha256": CM.sha_ids(V_IDS), "n": len(V_IDS)}}))
    if with_gate:
        for st, ads in (("H", [("zT", "zero", None), ("zC", "zero", None), ("CA_t01", "candidate", None),
                               ("CAR_t01", "candidate", "CA_t01")]),
                        ("V", [("CA_t01", "candidate", None), ("CAR_t01", "candidate", "CA_t01"), ("zV", "zero", None)])):
            d = gp.gate / st
            d.mkdir(parents=True, exist_ok=True)
            (d / "stage.json").write_text(json.dumps({"spec": {"adapters": [{"name": n, "kind": k, "paired_with": p}
                                                                            for n, k, p in ads]}}))
            (d / "score_complete.json").write_text("{}")
        CM.dump(gp.gate_record, CM.sealed({"generation": g, "accepted": "CA_t01", "skipped": False}))
    else:
        CM.dump(gp.gate_record, CM.sealed({"generation": g, "skipped": True, "reason": "no eligible candidate"}))
    return cp, gp


@pytest.fixture(autouse=True)
def _complete(monkeypatch):
    from rse.i2 import score as SC2
    monkeypatch.setattr(SC2, "verify_complete", lambda out: {"usable": {"CA_t01": True, "CAR_t01": True}})


def test_cards_contract_and_numbers(tmp_path):
    from rse import notes as NO
    cp, gp = make_gen(tmp_path / "R")
    r = CA.build(cp, gp, n_boot=300, mock=True, dom=FakeDom(gp))
    cards = json.loads((gp.cards / "cards.json").read_text())
    led = json.loads((gp.cards / "ledger.json").read_text())
    assert [c["card"] for c in cards] == ["CA_t00", "CAR_t00", "CA_t01", "CAR_t01", "CA_t02", "CAR_t02"]
    ev = NO.Evidence.from_files(cards, led)
    c1 = next(c for c in cards if c["card"] == "CA_t01")
    for k in ("probe_dC", "probe_dT", "probe_dW", "gate_dC_H", "gate_dT_H", "gate_dW_H", "gate_vs_random", "gate_dC_V"):
        v = c1["numbers"][k]
        assert v["lo"] <= v["mean"] <= v["hi"], k
        assert k in ev.cards["CA_t01"]["triples"]
    # the gate numbers equal a direct compare at level 0.975
    dom = FakeDom(gp)
    ref = dom.records(gp.gate_H, "zT").merged(dom.records(gp.gate_H, "zC"), "ref")
    rd = O.compare(dom.records(gp.gate_H, "CA_t01"), ref, H_IDS, 32768, random=dom.records(gp.gate_H, "CAR_t01"),
                   idx=O.item_index(len(H_IDS), 300, seed=3033), level=0.975)
    assert c1["numbers"]["gate_dC_H"]["mean"] == pytest.approx(rd["dC"]["point"])
    assert c1["numbers"]["gate_dC_H"]["lo"] == pytest.approx(rd["dC"]["lo"])
    assert c1["numbers"]["gate_vs_random"]["hi"] == pytest.approx(rd["vs_random_dC"]["hi"])
    # random cards: gate numbers but no probe; non-gated editor: probe only
    cr = next(c for c in cards if c["card"] == "CAR_t01")
    assert "probe_dC" not in cr["numbers"] and "gate_dC_H" in cr["numbers"] and "gate_vs_random" not in cr["numbers"]
    c0 = next(c for c in cards if c["card"] == "CA_t00")
    assert "probe_dC" in c0["numbers"] and not any(k.startswith("gate_") for k in c0["numbers"])
    # process features: probes used and shrink after a probe
    assert c1["process"]["probes_used"] == 2 and c1["process"]["shrank_after_probe"] is True
    assert c0["process"]["probes_used"] == 0
    assert [p["kind"] for p in c0["probes"]] == ["script"]
    assert [p["seq"] for p in c1["probes"]] == [1, 2]
    assert c1["gate"] == {"in_gate": True, "accepted": True, "usable_H": True, "usable_V": True}
    assert next(c for c in cards if c["card"] == "CA_t02")["filter"]["eligible"] is False
    assert c1["expectation"]["actual_source"] == "gate" and c1["expectation"]["actual_length"] == "shorter"
    # ledger rows in the contract: ids E / F, n = number of cards, intervals
    assert all(set(x) >= {"id", "cards", "n", "mean", "lo", "hi"} for x in led["by_edit"] + led["by_process"])
    e1 = next(x for x in led["by_edit"] if x["layers"] == "第 10、12 层")
    assert sorted(e1["cards"]) == ["CA_t00", "CA_t01"] and e1["n"] == 2 and e1["lo"] <= e1["mean"] <= e1["hi"]
    single = next(x for x in led["by_edit"] if x["layers"] == "第 20 层")
    own = next(c for c in cards if c["card"] == "CA_t02")["numbers"]["probe_dC"]
    assert (single["mean"], single["lo"], single["hi"]) == (own["mean"], own["lo"], own["hi"])
    assert any(x["feature"] == "探针次数" and x["value"] == 2 for x in led["by_process"])
    assert r["ledger"] == led


def test_mock_notes_pass_the_validator(tmp_path):
    from rse import notes as NO
    cp, gp = make_gen(tmp_path / "R")
    CA.build(cp, gp, n_boot=200, mock=True, dom=FakeDom(gp))
    led = json.loads((gp.cards / "ledger.json").read_text())

    def writer(msgs, attempt):
        return NO.mock_writer((gp.cards / "cards.md").read_text(), led, attempt)
    writer.wants_attempt = True
    meta = NO.write_notes(gp.cards, writer, True, leak_items={i: {"prompt": "", "reference": ""} for i in H_IDS})
    assert meta["final_ok"] and meta["attempts"] == 1


def test_probe_interval_known_answer():
    items = [{"cand": [2, 0, 0], "zero": [0, 0, 2]} for _ in range(10)] + \
            [{"cand": [0, 0, 2], "zero": [0, 0, 2]} for _ in range(10)]
    n = CA.probe_numbers(items, 500, 1)
    assert n["probe_dC"]["mean"] == pytest.approx(50.0)
    assert n["probe_dT"]["mean"] == pytest.approx(-50.0)
    assert n["probe_dW"]["mean"] == pytest.approx(0.0)
    assert 20.0 < n["probe_dC"]["lo"] < 50.0 < n["probe_dC"]["hi"] < 80.0
    same = CA.probe_numbers([{"cand": [1, 1, 0], "zero": [1, 1, 0]}] * 5, 100, 1)
    assert same["probe_dC"] == {"mean": 0.0, "lo": 0.0, "hi": 0.0, "tag": "证据不足"}


def test_cumulative_ledger_names_earlier_cards(tmp_path):
    root = tmp_path / "R"
    cp, gp1 = make_gen(root, 1)
    CA.build(cp, gp1, n_boot=200, mock=True, dom=FakeDom(gp1))
    cp, gp2 = make_gen(root, 2, with_gate=False, probe_shift=1)
    r = CA.build(cp, gp2, n_boot=200, mock=True)
    led = r["ledger"]
    e1 = next(x for x in led["by_edit"] if x["layers"] == "第 10、12 层")
    assert sorted(e1["cards"]) == ["CA_t00", "CA_t00@g1", "CA_t01", "CA_t01@g1"] and e1["n"] == 4
    assert e1["generations"] == [1, 2]
    assert led["generations"] == {"all": [1, 2], "last_2": [1, 2], "current": 2}
    assert led["by_edit"][0]["id"] == "E1" and any(not "@" in c for c in led["by_edit"][0]["cards"])
    md = (gp2.cards / "ledger.md").read_text()
    assert "CA_t01@g1" in md and "最近 2 代" in md
    cards2 = json.loads((gp2.cards / "cards.json").read_text())
    assert all(c["generation"] == 2 for c in cards2)
    assert not any(k.startswith("gate_") for c in cards2 for k in c["numbers"])
    from rse import notes as NO
    ev = NO.Evidence.from_files(cards2, led)
    assert ev.support_of("E1") == led["by_edit"][0]["n"]


def test_no_ids_on_cards_and_refusal(tmp_path):
    cp, gp = make_gen(tmp_path / "R")
    CA.build(cp, gp, n_boot=100, mock=True, dom=FakeDom(gp))
    text = "".join((gp.cards / f).read_text() for f in ("cards.json", "cards.md", "ledger.json", "ledger.md"))
    for i in H_IDS + V_IDS:
        assert i not in text and i.split("/", 1)[1] not in text
    # a held-out (fold) id inside a construction note: the build refuses and writes nothing new
    cj = json.loads(gp.candidates.read_text())
    cj["rows"][0]["note"] = dict(NOTE, 诊断="looked at " + H_IDS[3])
    gp.candidates.write_text(json.dumps(cj))
    for f in ("cards.json", "cards.md", "ledger.json", "ledger.md"):
        (gp.cards / f).unlink()
    with pytest.raises(SystemExit, match="held-out id"):
        CA.build(cp, gp, n_boot=100, mock=True, dom=FakeDom(gp))
    assert not (gp.cards / "cards.json").exists()
    assert CA.scan_ids("see lcb/abc_123 here", []) == ["a LiveCodeBench id"]
    assert CA.scan_ids("nothing here", ["taco/atcoder/1234567"]) == []
