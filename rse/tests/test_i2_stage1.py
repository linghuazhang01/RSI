"""iter-2 stage 1: gate G1, frozen records, candidate data selection, the mock pipeline (scripts/rse/i2_mock_e2e.sh)
and the T1 / C1 GPU code on a tiny random Qwen3.5 (CPU; skipped without torch / transformers / safetensors)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.i2 import config as K  # noqa: E402
from rse.i2 import stage1 as S1  # noqa: E402


def _rd(L_lo, vr_lo, dT_hi, dC_hi):
    b = lambda lo=0.0, hi=0.0: {"point": 0.0, "lo": lo, "hi": hi}  # noqa: E731
    return {"L": b(lo=L_lo), "vs_random_dC": b(lo=vr_lo), "dT": b(hi=dT_hi), "dC": b(hi=dC_hi)}


@pytest.mark.parametrize("args,verdict", [
    ((0.5, 0.5, 1.0, 9.0), "pass"),
    ((0.5, 0.5, 1.0, 4.0), "pass"),            # pass is checked first (plan table order); flagged in overlap_note
    ((-0.1, 0.5, 1.0, 4.0), "reject"),
    ((0.5, -0.1, 1.0, 9.0), "unresolved"),
    ((0.5, 0.5, 3.5, 9.0), "unresolved"),      # truncation not non-inferior
    ((0.5, 0.5, 3.5, 4.9), "reject"),
])
def test_g1(args, verdict):
    g = S1.g1(_rd(*args), 3.0)
    assert g["verdict"] == verdict
    assert (g["overlap_note"] is not None) == (verdict == "pass" and args[3] < K.REJECT_UPPER_POINTS)


def test_sealed_record_detects_edit(tmp_path):
    p = tmp_path / "r.json"
    S1._dump(p, S1._sealed({"finalist": "T1", "x": 1}))
    assert S1._load_sealed(p, "t")["finalist"] == "T1"
    d = json.loads(p.read_text())
    d["finalist"] = "C1"
    p.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="edited after it was written"):
        S1._load_sealed(p, "t")


def test_candidate_data_selection():
    from rse.i2 import build as B
    rows = [{"id": "a", "finish_reason": ["stop", "stop", "length", "stop"], "sample_scores": ["1.0", "0.0", "1.0", "1.0"],
             "reasoning": ["r0", "r1", "r2", "r3"], "raw_output": ["o0", "o1", "o2", "o3"]},
            {"id": "b", "finish_reason": ["length"] * 4, "sample_scores": ["1.0"] * 4, "reasoning": [""] * 4,
             "raw_output": [""] * 4},
            {"id": "c", "finish_reason": ["stop"] * 4, "sample_scores": ["0.0"] * 4, "reasoning": [""] * 4,
             "raw_output": [""] * 4}]
    assert B.sample_outcomes(rows[0]) == ["C", "W", "T", "C"]
    t = B.t1_training_set(rows)
    assert [x["id"] for x in t] == ["a"] and t[0]["sample"] in (0, 3)       # a capped 'correct' sample never trains
    assert t == B.t1_training_set(rows)                                       # seeded
    assert B.c1_pairs(rows) == [{"id": "a", "C": [0, 3], "W": [1]}]
    assert B.c1_check_items(rows, {"a"}, 5, "s") == []


def test_real_s_baseline_counts():
    """The iter-1 S baseline (if this checkout has the released data): 471 items with >= 1 strict C, 28 mixed."""
    from rse.i2 import build as B
    p = Path(os.environ.get("RSE_I2_S_BASELINE_TEST", REPO.parent / "RSIModelEdit" / "experiment_records" /
             "rse_iter1_hf" / "x" / "artifacts" / "qwen35-9b" / B.S_BASELINE_REL))
    if not p.exists():
        pytest.skip("iter-1 S baseline not present")
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    assert len(B.t1_training_set(rows)) == 471
    assert len(B.c1_pairs(rows)) == K.C1["n_construction"] == 28


def test_f1_refuses_without_iter1_run(tmp_path):
    from rse.i2 import build as B
    with pytest.raises(SystemExit, match="RSE_I2_ITER1_RUN"):
        B.build_f1(tmp_path, mock=False, iter1_run=None)
    with pytest.raises(SystemExit, match="cannot be rebuilt"):
        B.build_f1(tmp_path, mock=False, iter1_run=str(tmp_path / "no_run"))


def test_mock_pipeline_all_scenarios(tmp_path):
    env = dict(os.environ, RSE_OUT_BASE=str(tmp_path), RSE_N_BOOT="200")
    for k in ("FW01_MODEL", "RSE_I2_OUT", "RSE_I2_MOCK_SKILL", "RSE_I2_CONF", "RSE_TOKENIZER", "RSE_TOKENIZER_SHA",
              "RSE_DRY_RUN", "RSI_DATA_VIEW"):
        env.pop(k, None)
    r = subprocess.run(["bash", str(REPO / "scripts" / "rse" / "i2_mock_e2e.sh"), "all"], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for scen, v in (("pass", "pass"), ("reject", "reject"), ("unresolved", "unresolved"), ("no-finalist", "no_finalist")):
        g = json.loads((tmp_path / scen / "analysis" / "gate.json").read_text())
        assert g["verdict"] == v
    assert "all refusals behaved as expected" in r.stdout
    g = json.loads((tmp_path / "pass" / "analysis" / "gate.json").read_text())
    assert g["counts"]["ni_margin_points"] == 3.0 and g["readout_120k"]["cap"] == K.CAP_120K
    from rse.i2 import sets2 as S2
    sc = json.loads((tmp_path / "pass" / "screen" / "stage.json").read_text())["spec"]
    assert sc["cap"] == K.CAP_64K and sc["n_items"] == len(S2.load_hdev()["ids"])
    fin = json.loads((tmp_path / "pass" / "finalist.json").read_text())
    assert fin["finalist"] == "T1" and not Path(fin["adapter"]["path"]).is_absolute()
    # seeds (impl-audit B2): no stage reuses a selection block; zero adapters disjoint; candidate = random = z0 / c0
    bl = {a["name"]: a["blocks"] for a in sc["adapters"]}
    assert bl["T1"] == bl["R-T1"] == bl["z0"] == [1, 2] and bl["z3"] == [7, 8] and sc["bf_caps"] == []
    cf = json.loads((tmp_path / "pass" / "confirm" / "stage.json").read_text())["spec"]
    cb = {a["name"]: a["blocks"] for a in cf["adapters"]}
    assert cb["T1"] == cb["R-T1"] == cb["c0"] == [1, 2, 3, 4] and cb["c1"] == [5, 6, 7, 8] and cf["bf_caps"] == []
    hz = json.loads((tmp_path / "pass" / "hconf" / "frozen.json").read_text())
    assert hz["selection"]["stage_dir"] == "hconf/screen" and hz["selection"]["blocks"] == [0]
    assert hz["selection"]["sample_seeds"] == [42, 43] and hz["finalist_record_sha256"] == fin["record_sha256"]
    # no finalist: i2_02 and i2_03 were clean no-ops
    assert not (tmp_path / "no-finalist" / "hconf").exists() and not (tmp_path / "no-finalist" / "confirm").exists()
    scr = json.loads((tmp_path / "pass" / "screen" / "screening.json").read_text())
    assert scr["candidates"]["F1"]["readout_E_b_only"]["n_items"] > 0


# ---------------------------------------------------------------- GPU code on a tiny model (CPU)
MISSING = [m for m in ("torch", "transformers", "safetensors") if importlib.util.find_spec(m) is None]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    if MISSING:
        pytest.skip(f"missing {MISSING}")
    import torch
    try:
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    except ImportError:
        pytest.skip("this transformers has no Qwen3.5")
    tc = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16,
              linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=512)
    vc = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=2,
              spatial_merge_size=1, temporal_patch_size=1)
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=tc, vision_config=vc))
    d = tmp_path_factory.mktemp("tiny_qwen35_i2")
    model.save_pretrained(d)
    from lora_code.primitives.weights import WeightStore
    store = WeightStore(d)
    model.eval()
    return model, store


def _examples(n=6, L=40, seed=1):
    import random
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        ids = [rnd.randrange(3, 250) for _ in range(L)]
        out.append({"ids": ids, "labels": [-100] * 10 + ids[10:], "answer_start": 30})
    return out


def test_chunked_loss_equals_full(tiny):
    import torch
    import torch.nn.functional as F
    from rse.i2 import train as TR
    model, store = tiny
    e = _examples(1)[0]
    ids = torch.tensor([e["ids"]])
    lab = torch.tensor(e["labels"])
    h = TR._hidden(model, ids, TR.final_norm(model, store.prefix))
    tot, n = TR.chunked_ce(h, model.get_output_embeddings(), lab, chunk=7)
    full = F.cross_entropy(model(input_ids=ids).logits[0, :-1].float(), lab[1:], ignore_index=-100, reduction="sum")
    assert n == int((lab[1:] != -100).sum()) and abs(float(tot) - float(full)) < 1e-3 * max(1.0, float(full))


def test_train_lora_lowers_loss_and_caps(tiny):
    from rse.i2 import train as TR
    model, store = tiny
    ex = _examples(4, L=24)
    cfg = dict(K.T1, lr=5e-3, batch_seqs=2, epochs=8, warmup_steps=1, loss_chunk_tokens=8)
    mods = [m for m in store.modules() if m.startswith("layers.") and m.endswith(("down_proj", "o_proj"))]
    lo, info = TR.train_lora(model, store, ex, cfg, mods)
    assert info["losses"][-1] < info["losses"][0]
    assert sorted(lo.modules()) == sorted(mods) and all(lo.rank(m) == cfg["rank"] for m in mods)
    rep = TR.project_cap(lo, store, 0.001)
    assert all(after <= 0.001 + 1e-9 for _, after in rep.values())
    # hooks removed: the base model is unchanged afterwards
    assert all(not m._forward_hooks for m in model.modules())


def test_c1_activation_direction_and_nll(tiny):
    import torch
    from lora_code.primitives.construct import from_direction
    from lora_code.primitives.lora import LoRA
    from rse.i2 import train as TR
    model, store = tiny
    mods = ["layers.1.mlp.down_proj", "layers.2.mlp.down_proj"]
    ex = _examples(3)
    acts = TR.region_acts(model, store, ex, mods)
    assert len(acts) == 3 and acts[0][mods[0]][1].shape[0] == store.shape(mods[0])[0]
    base = TR.region_nll(model, store, ex)
    lo = LoRA()
    for m in mods:
        d = torch.stack([a[m][1] for a in acts]).mean(0)
        k = torch.stack([a[m][0] for a in acts]).mean(0)
        from_direction(lo, m, d, k, 0.5, shape=store.shape(m))
    assert abs(TR.region_nll(model, store, ex, lora=LoRA()) - base) < 1e-6
    assert TR.region_nll(model, store, ex, lora=lo) != base
