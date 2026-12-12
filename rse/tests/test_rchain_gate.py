"""rchain gate (Part A): layout + seed plan, the acceptance rule on synthetic Records (accept, point <= 0, lower bound
<= 0, V failing, V empty, unusable on H / on V, ties, random_would_accept), the skip when the filter has no candidate,
and the mock scoring path (health -> freeze -> H / V stages -> judge -> accept -> merge) on a mock chain."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from rse import config as C  # noqa: F401
from rse.rchain import config as K
from rse.rchain import gate as GT


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("RSE_RCHAIN_") or k in ("RSE_I2_MOCK_SKILL",):
            monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------- layout
def test_layout_and_seed_plan():
    top = ["CA_t01", "CA_t04", "CA_t06"]
    rnd = {c: c.replace("CA_", "CAR_") for c in top}
    lay = GT.layout(top, rnd)
    assert lay["H"]["zT"] == [2, 3, 4, 5] and lay["H"]["zC"] == [6, 7, 8, 9]
    assert lay["H"]["CA_t01"] == lay["H"]["CAR_t01"] == [2, 3, 4, 5]
    assert lay["H"]["CA_t04"] == lay["H"]["CAR_t04"] == [6, 7, 8, 9]
    assert lay["H"]["CA_t06"] == [2, 3, 4, 5]
    assert all(b == [2, 3] for b in lay["V"].values()) and set(lay["V"]) == set(top) | set(rnd.values()) | {"zV"}
    rows = {n: {"name": n, "path": "x", "art_digest": n, "status": "ok", "paired_with": None} for n in top}
    rows.update({rnd[c]: {"name": rnd[c], "path": "y", "art_digest": rnd[c], "status": "ok", "paired_with": c}
                 for c in top})
    assert GT.check_layout(top, rnd, rows) == lay
    with pytest.raises(SystemExit):
        GT.layout(top + ["CA_t07"], dict(rnd, CA_t07="CAR_t07"))
    with pytest.raises(SystemExit, match="matched random"):
        GT.layout(["CA_t01"], {})
    from rse.i2 import score as SC2
    with pytest.raises(SystemExit, match="selection"):         # a layout touching the selection blocks is refused
        SC2.check_seed_plan([{"name": "a", "kind": "candidate", "samples": 2, "blocks": [1]}],
                            {"seed": 42, "blocks": [0, 1], "block_n": 2})


# ---------------------------------------------------------------- synthetic Records
def rec(stage, model, ids, p, n, first_j, seed=42):
    """Records with n samples per item from sample index first_j; item k correct in round(p_k * n) of them (p a
    float or a list); finished samples only (no truncation) unless p_k < 0 (all truncated)."""
    from rse.i2 import outcomes as O
    r = O.Records(stage, model, seed=seed, block_n=2)
    for k, i in enumerate(ids):
        pk = p[k] if isinstance(p, (list, tuple)) else p
        nc = int(round(max(pk, 0) * n))
        ss = []
        for t in range(n):
            if pk < 0:
                ss.append({"j": first_j + t, "n_tok": 40000, "finish": "length", "correct": None})
            else:
                ss.append({"j": first_j + t, "n_tok": 1000, "finish": "stop", "correct": 1 if t < nc else 0})
        r.add(i, ss, model)
    return r


H = [f"h{k}" for k in range(60)]
V = [f"v{k}" for k in range(40)]


def base(n_boot=400):
    from rse.i2 import outcomes as O
    sel_H = rec("health", "zero", H, 0.5, 4, 0)
    sel_V = rec("health", "zero", V, 1.0, 4, 0)
    ref = rec("gH", "zT", H, 0.5, 8, 4).merged(rec("gH", "zC", H, 0.5, 8, 12), "ref")
    zV = rec("gV", "zV", V, 1.0, 4, 4)
    return dict(ref_H=ref, zero_V=zV, H=H, V=V, sel_H=sel_H, sel_V=sel_V,
                idx_H=O.item_index(len(H), n_boot, seed=1), idx_V=O.item_index(len(V), n_boot, seed=2))


def cand(name, pH, pV=1.0, rand_pH=0.5, rand_pV=1.0, rel=0.05, usable_H=True, usable_V=True, rand_usable=True):
    return {"name": name, "random": name + "R", "rel_total": rel,
            "cand_H": rec("gH", name, H, pH, 8, 4) if usable_H else None,
            "rand_H": rec("gH", name + "R", H, rand_pH, 8, 4) if rand_usable else None,
            "cand_V": rec("gV", name, V, pV, 4, 4) if usable_V else None,
            "rand_V": rec("gV", name + "R", V, rand_pV, 4, 4) if rand_usable else None}


def test_accept_best():
    d = GT.decide_records([cand("A", 0.75), cand("B", 0.625), cand("C", 0.5)], **base())
    assert d["best_candidate"] == "A" and d["accepted"] == "A"
    c = d["candidates"]["A"]["criteria"]
    assert c["point_gt_0"] and c["lo80_gt_0"] and c["v_ok"] and c["accept"]
    assert d["candidates"]["A"]["readout_H"]["level"] == "one-sided 80%"
    assert d["candidates"]["A"]["guard_V"]["level"] == "one-sided 90%"
    assert d["random_would_accept"] is False and d["best_cand_minus_best_random_dC_H"] == pytest.approx(25.0)


def test_point_not_positive_rejects():
    d = GT.decide_records([cand("A", 0.5), cand("B", 0.375)], **base())
    assert d["best_candidate"] == "A" and d["accepted"] is None
    assert not d["candidates"]["A"]["criteria"]["point_gt_0"]


def test_lower_bound_not_positive_rejects():
    p = [0.5] * 60
    p[0] = 0.625                                  # +1/8 on one item of 60: point > 0, 80% lower bound = 0
    d = GT.decide_records([cand("A", p)], **base())
    c = d["candidates"]["A"]["criteria"]
    assert d["candidates"]["A"]["readout_H"]["dC"]["point"] > 0 and c["point_gt_0"] and not c["lo80_gt_0"]
    assert d["accepted"] is None


def test_V_failing_rejects_and_V_empty_is_vacuous():
    d = GT.decide_records([cand("A", 0.75, pV=0.75)], **base())
    assert d["candidates"]["A"]["criteria"]["v_ok"] is False and d["accepted"] is None
    b = base()
    b.update(V=[], zero_V=None, sel_V=None, idx_V=None)
    c = cand("A", 0.75)
    c["cand_V"] = c["rand_V"] = None
    d = GT.decide_records([c], **b)
    assert d["accepted"] == "A" and d["candidates"]["A"]["criteria"]["v_ok"] is True
    assert d["candidates"]["A"]["guard_V"] is None


def test_unusable_on_H_or_V():
    d = GT.decide_records([cand("A", 0.75, usable_H=False), cand("B", 0.625)], **base())
    assert d["candidates"]["A"]["readout_H"]["dC"]["point"] == 0.0 and d["best_candidate"] == "B"
    assert d["accepted"] == "B"
    d = GT.decide_records([cand("A", 0.75, usable_V=False)], **base())
    c = d["candidates"]["A"]["criteria"]
    assert c["usable_H"] and c["lo80_gt_0"] and c["v_ok"] is False and d["accepted"] is None
    d = GT.decide_records([cand("A", 0.75, usable_H=False, usable_V=False)], **base())
    assert d["accepted"] is None and not d["candidates"]["A"]["criteria"]["usable_H"]


def test_ties_smaller_rel_total_then_name():
    d = GT.decide_records([cand("B", 0.75, rel=0.08), cand("A", 0.75, rel=0.09), cand("C", 0.75, rel=0.08)], **base())
    assert d["best_candidate"] == "B"
    d = GT.decide_records([cand("B", 0.75, rel=0.08), cand("A", 0.75, rel=0.08)], **base())
    assert d["best_candidate"] == "A"


def test_random_would_accept():
    d = GT.decide_records([cand("A", 0.75, rand_pH=0.75), cand("B", 0.625)], **base())
    assert d["accepted"] == "A" and d["random_would_accept"] is True and d["best_random"] == "AR"
    assert d["best_cand_minus_best_random_dC_H"] == pytest.approx(0.0)
    assert d["randoms"]["AR"]["paired_with"] == "A"
    d = GT.decide_records([cand("A", 0.75, rand_usable=False)], **base())
    assert d["randoms"]["AR"]["criteria"]["usable_H"] is False and d["random_would_accept"] is False


def test_reference_of_another_stage_refused():
    b = base()
    c = cand("A", 0.75)
    c["cand_H"] = rec("other", "A", H, 0.75, 8, 4)
    with pytest.raises(SystemExit):
        GT.decide_records([c], **b)


# ---------------------------------------------------------------- the mock path on a chain
def fabricate_candidates(gp, n=3, skills=None, statuses=None):
    """collect/candidates.json with n editor rows (MockLoRA artifacts) + their matched randoms, in rse.collect's row
    format (arm 'attr', names CA_tNN / CAR_tNN)."""
    from lora_code.mock import MockLoRA
    d = gp.collect / "art"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in range(n):
        name, rname = f"CA_t{t:02d}", f"CAR_t{t:02d}"
        lo = MockLoRA({f"layers.{10 + t}.mlp.down_proj": {"rank": 8, "rel": 0.05}}, gain=0.1, damage=0.0)
        lr = MockLoRA({f"layers.{10 + t}.mlp.down_proj": {"rank": 8, "rel": 0.0495}}, gain=0.0, damage=0.0)
        p, pr = d / f"{name}.json", d / f"{rname}.json"
        p.write_text(json.dumps(lo.to_json()))
        pr.write_text(json.dumps(lr.to_json()))
        edit = {"modules": list(lo.modules_), "n_modules": 1, "rel_total": 0.05 + 0.001 * t, "rel_max": 0.05,
                "type": "rank1"}
        st = (statuses or {}).get(name, "ok")
        rows.append({"name": name, "arm": "attr", "kind": "editor", "thread": t, "status": st, "path": str(p),
                     "art_digest": lo.digest(), "edit": edit, "random_partner": rname,
                     "mock_skill": (skills or {}).get(name, 0.1), "generation": gp.g})
        rows.append({"name": rname, "arm": "random-attr", "kind": "random", "thread": t, "paired_with": name,
                     "status": "ok" if st == "ok" else "source_" + st, "path": str(pr), "art_digest": lr.digest(),
                     "edit": dict(edit, type="random_like (matched)"), "mock_skill": 0.0, "generation": gp.g})
    gp.candidates.write_text(json.dumps({"stage": "rchain", "eval_set": f"rchain_g{gp.g:02d}", "mock": True,
                                         "rows": rows}, indent=1))
    return rows


def write_filter(gp, top, randoms, psr=None):
    from rse import runlock as RL
    from rse.b32 import common as CM
    rec_ = CM.sealed({"generation": gp.g, "ranked": [], "top": list(top), "randoms": dict(randoms), "rule": "test",
                      "probe_selected_random": psr})
    CM.dump(gp.filter, rec_)
    RL.add(gp.root, "rchain_filter", {"record_sha256": rec_["record_sha256"]})
    return rec_


def chain_until_freeze(tmp_path, monkeypatch, g=1):
    from rse.tests.test_rchain_core import make_chain
    from rse.rchain import driver as D
    cp = make_chain(tmp_path, monkeypatch)
    D.run_generation(cp, g, gpus=[0, 1, 2], mock=True, until="freeze")
    return cp, cp.gen(g)


def test_gate_skipped_without_candidates(tmp_path, monkeypatch):
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    fabricate_candidates(gp)
    write_filter(gp, [], {})
    r = GT.run(cp, gp, [0, 1, 2], True, n_boot=200)
    assert r["record"]["skipped"] and r["record"]["accepted"] is None and not gp.gate_H.exists()
    a = GT.decide(gp)
    assert a["accepted"] is False and "no eligible" in a["reason"]


def test_gate_mock_accept_then_merge(tmp_path, monkeypatch):
    from rse.rchain import merge as MG
    from rse.rchain import record as RC
    monkeypatch.setenv("RSE_RCHAIN_MOCK_PLAN", '{"1": "accept"}')
    monkeypatch.setenv("RSE_RCHAIN_GATE_RANDOMS", "on")
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    fabricate_candidates(gp)
    top = ["CA_t01", "CA_t00", "CA_t02"]
    rnd = {c: c.replace("CA_", "CAR_") for c in top}
    write_filter(gp, top, rnd)
    r = GT.run(cp, gp, [0, 1, 2], True, n_boot=200)
    g = r["record"]
    assert not g["skipped"] and g["accepted"] == "CA_t01" and g["best_candidate"] == "CA_t01"
    assert g["n_H"] + g["n_V"] == 300 and g["counts"] == {"ref": 16, "cand": 8, "random": 8, "guard": 4}
    spec = json.loads((gp.gate_H / "stage.json").read_text())["spec"]
    assert spec["label"] == "rchain_g01_H" and spec["role"] == "rchain_math:G_1"
    assert {a["name"]: a["blocks"] for a in spec["adapters"]} == GT.layout(top, rnd, baseline=True)["H"]
    assert spec["base_model_fingerprint"] == "mock:mock:qwen3.5-9b"
    assert g["randoms_of"] == rnd and isinstance(g["random_would_accept"], bool)
    assert GT.run(cp, gp, [0, 1, 2], True, n_boot=200).get("skipped_existing")
    a = GT.decide(gp)
    assert a["accepted"] and a["name"] == "CA_t01" and a["random_name"] == "CAR_t01"
    m = MG.run(cp, gp, [0], True)
    assert m["source"] == "merged" and m["path"].endswith("qwen3.5-9b_rchain_math_g01")
    body = json.loads((gp.model_dir / "model.json").read_text())
    assert body["merge_from"] == "M_0" and body["edits"] == [{"generation": 1, "art_digest": a["art_digest"]}]
    assert m["merge_from"] == "M_0" and m["parts"] == [[1, a["art_digest"]]]
    e = RC.generation(cp, 1)
    assert e["accepted"]["name"] == "CA_t01" and (cp.root / e["accepted"]["edit_file"]).exists()
    assert (cp.root / e["accepted"]["random_file"]).name == "g01_CA_t01__random.json"
    assert [x[0] for x in MG.accepted_edits(cp)] == [1]


def test_gate_mock_empty_plan_rejects(tmp_path, monkeypatch):
    from rse.rchain import merge as MG
    monkeypatch.setenv("RSE_RCHAIN_MOCK_PLAN", '{"1": "empty"}')
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    fabricate_candidates(gp)
    top = ["CA_t00", "CA_t01"]
    write_filter(gp, top, {c: c.replace("CA_", "CAR_") for c in top})
    g = GT.run(cp, gp, [0, 1, 2], True, n_boot=200)["record"]
    assert g["accepted"] is None
    assert all(not d["criteria"]["accept"] for d in g["candidates"].values())
    a = GT.decide(gp)
    assert a["accepted"] is False
    m = MG.run(cp, gp, [0], True)
    assert m["source"] == "carried" and m["path"] == json.loads(gp.lock.read_text())["core"]["model_path"]


def test_gate_refuses_edited_filter(tmp_path, monkeypatch):
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    fabricate_candidates(gp)
    write_filter(gp, ["CA_t00"], {"CA_t00": "CAR_t00"})
    d = json.loads(gp.filter.read_text())
    d["top"] = ["CA_t01"]
    gp.filter.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited"):
        GT.run(cp, gp, [0, 1, 2], True, n_boot=200)


def test_gate_randoms_off_aa_noise_and_probe_selected_random(tmp_path, monkeypatch):
    """Switch gate_randoms=off (default): the randoms are not served / scored, the rule still accepts on dC_H vs the
    pooled zero reference, R_sel's part is the filter's probe-selected random, and the A/A noise readout (zT vs zC)
    is recorded with its 'would accept' flag; the cards ledger carries it."""
    from rse.rchain import merge as MG
    from rse.rchain import record as RC
    monkeypatch.setenv("RSE_RCHAIN_MOCK_PLAN", '{"1": "accept"}')
    monkeypatch.delenv("RSE_RCHAIN_GATE_RANDOMS", raising=False)
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    rows = fabricate_candidates(gp)
    top = ["CA_t01", "CA_t00", "CA_t02"]
    rnd = {c: c.replace("CA_", "CAR_") for c in top}
    by = {r["name"]: r for r in SD_rows(gp)}
    psr = {"best": {"name": "CAR_t00", "paired_with": "CA_t00", "dC": 0.5, "pid": "s_CAR_t00",
                    "art_digest": by["CAR_t00"]["art_digest"], "path": by["CAR_t00"]["path"]}, "probes": {}}
    write_filter(gp, top, rnd, psr)
    g = GT.run(cp, gp, [0, 1, 2], True, n_boot=200)["record"]
    spec = json.loads((gp.gate_H / "stage.json").read_text())["spec"]
    assert not any(a["name"].startswith("CAR_") for a in spec["adapters"])
    assert {a["name"]: a["blocks"] for a in spec["adapters"]} == GT.layout(top, rnd, baseline=True, with_randoms=False)["H"]
    assert g["randoms_scored"] is False and g["randoms_note"] == "randoms not scored at this gate"
    assert g["randoms"] == {} and g["accepted"] == "CA_t01"
    assert g["best_random_row"]["name"] == "CAR_t00" and g["best_random_row"]["construction"] == GT.K.SEL_RANDOM_PROBE
    aa = g["aa_noise"]
    assert set(aa) >= {"zT_vs_zC", "zC_vs_zT", "zero_vs_zero_would_accept"} and isinstance(
        aa["zero_vs_zero_would_accept"], bool)
    assert "A/A noise" in gp.gate_report.read_text() and "randoms not scored" in gp.gate_report.read_text()
    a = GT.decide(gp)
    assert a["sel_random_name"] == "CAR_t00" and a["sel_random_construction"] == GT.K.SEL_RANDOM_PROBE
    MG.run(cp, gp, [0], True)
    e = RC.generation(cp, 1)["accepted"]
    assert e["sel_random_construction"] == GT.K.SEL_RANDOM_PROBE and (cp.root / e["sel_random_file"]).exists()


def SD_rows(gp):
    from rse.rchain import seeds as SD
    return SD.all_rows(gp)


def test_merge_from_m0_rebuild_and_prune(tmp_path, monkeypatch):
    """A later generation's checkpoint is bf16(W_0 + all accepted deltas) from M_0 (prior_parts from the record + the
    new edit), not a merge on M_g; rebuild regenerates a deleted checkpoint with the same fingerprint; prune lists the
    superseded one and deletes it only with apply (logged)."""
    import shutil as SH
    from pathlib import Path
    from rse.b32 import common as CM
    from rse.rchain import merge as MG
    from rse.rchain import record as RC
    monkeypatch.setenv("RSE_RCHAIN_MOCK_PLAN", '{"1": "accept"}')
    cp, gp = chain_until_freeze(tmp_path, monkeypatch)
    fabricate_candidates(gp)
    write_filter(gp, ["CA_t01"], {"CA_t01": "CAR_t01"})
    GT.run(cp, gp, [0, 1, 2], True, n_boot=200)
    a1 = GT.decide(gp)
    m1 = MG.run(cp, gp, [0], True)
    assert m1["parts"] == [[1, a1["art_digest"]]] and m1["base_model"] == MG.base_model(cp)
    # a second accepted generation, recorded as the merge step would (edit copied into R/edits)
    pp = MG.prior_parts(cp, 2, True)
    assert [(k, d) for k, _, d in pp] == [(1, a1["art_digest"])]
    src = Path(cp.root) / RC.generation(cp, 1)["accepted"]["edit_file"]
    e2 = cp.edits / "g02_CA_t00.json"
    SH.copy2(src, e2)                                # any fixed delta: summing on W_0 is exact
    g2 = cp.gen(2)
    rep, fp2 = MG.merge_from_base(cp, pp + [(2, pp[0][1], a1["art_digest"])], g2.model_dir, [0], True)
    body = json.loads((g2.model_dir / "model.json").read_text())
    assert body["merge_from"] == "M_0" and body["parent"] == MG.base_model(cp) and len(body["edits"]) == 2
    rec2 = {"path": str(g2.model_dir), "fingerprint": fp2, "source": "merged", "merge_from": "M_0",
            "parts": [[1, a1["art_digest"]], [2, a1["art_digest"]]]}
    CM.dump(g2.model_record, rec2)
    RC.update_generation(cp, 2, {"status": "accepted", "model_out": str(g2.model_dir), "accepted": dict(
        RC.generation(cp, 1)["accepted"], edit_file=str(e2.relative_to(cp.root)))})
    assert MG.superseded(cp) == [(1, m1["path"])]
    pr = MG.prune(cp)
    assert not pr["applied"] and Path(m1["path"]).exists() and pr["superseded"][0]["generation"] == 1
    pr = MG.prune(cp, apply=True)
    assert pr["applied"] and not Path(m1["path"]).exists()
    assert "prune" in (cp.root / "logs" / "prune.jsonl").read_text()
    r = MG.rebuild(cp, 1, [0], True)
    assert r["rebuilt"] and r["fingerprint_ok"] and Path(m1["path"]).exists()
    assert MG.rebuild(cp, 1, [0], True)["rebuilt"] is False
