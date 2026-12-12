"""The rchain mock pipeline end to end (scripts/rse/rchain_mock_e2e.sh): chain3 (accept a scripted seed in generation
1 with a length-increase editor filtered, empty, accept an editor; die after
the sessions step of generation 2 and resume; stop max_gens; exit 8; final evaluation fail and pass), twoempty (stop
two_empty after 2) and code1 (code domain with mock manifests, one generation to done) and fork3 (a 3-arm fork after generation 1, arm F continues).

Every generation of chain3 and twoempty runs the real lora_code mock session launch on the current (mock merged)
model (the whole run takes ~1 minute on a laptop, so the synthetic backend is not needed there); code1 uses the
synthetic session backend (RSE_RCHAIN_MOCK_SESSIONS=synthetic, Part B)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts" / "rse"
NEEDED_SCRIPTS = [SCRIPTS / f"rchain_{s}.sh" for s in ("common", "00_prepare", "gen", "loop", "mock_e2e", "final")]
NEEDED_MODULES = ("experience", "sessions", "filter", "probe", "hooks", "cards", "notes", "views", "final",
                  "taco_folds")


def _missing():
    miss = [str(p.name) for p in NEEDED_SCRIPTS if not p.exists()]
    miss += [m for m in NEEDED_MODULES if not (REPO / "rse" / "rchain" / f"{m}.py").exists()]
    return miss


def _run(tmp_path, scenario, timeout):
    env = dict(os.environ, RSE_OUT_BASE=str(tmp_path), RSE_N_BOOT="200")
    for k in [k for k in env if k.startswith(("RSE_RCHAIN_", "RSE_B32_", "RSE_I2_MOCK_", "RSE_LCB_MOCK_"))
              or k in ("RSE_DRY_RUN", "RSI_DATA_VIEW", "RSE_TOKENIZER", "RSE_TOKENIZER_SHA", "FW01_MODEL")]:
        env.pop(k)
    r = subprocess.run(["bash", str(SCRIPTS / "rchain_mock_e2e.sh"), scenario], env=env, capture_output=True,
                       text=True, timeout=timeout)
    assert r.returncode == 0, r.stdout[-6000:] + r.stderr[-3000:]
    return r


pytestmark = [pytest.mark.skipif(not (REPO / "eval" / ".venv" / "bin" / "python").exists(), reason="eval venv missing"),
              pytest.mark.skipif(bool(_missing()), reason=f"rchain parts missing: {_missing()}")]


def test_chain3(tmp_path):
    _run(tmp_path, "chain3", 1800)
    r = tmp_path / "chain3"
    ch = json.loads((r / "chain.json").read_text())
    assert {k: v["status"] for k, v in ch["generations"].items()} == {"1": "accepted", "2": "empty", "3": "accepted"}
    assert ch["stop"]["reason"] == "max_gens"
    assert json.loads((r / "final" / "final.json").read_text())["verdict"] == "pass"
    assert json.loads((r / "final_failplan" / "final.json").read_text())["verdict"] != "pass"
    st = json.loads((r / "gens" / "g02" / "state.json").read_text())["steps"]
    assert "done" in st
    tsv = (r / "gpu_hours.tsv").read_text()
    assert "g01_steps" in tsv
    # generation 1: a scripted seed accepted (labelled), a length-increase editor filtered, an editor in the top
    a1 = json.loads((r / "gens" / "g01" / "accept.json").read_text())
    assert a1["accepted"] and a1["kind"] == "seed" and a1["name"].startswith("SD_t")
    f1 = json.loads((r / "gens" / "g01" / "filter.json").read_text())
    assert any(x["reject_reason"] == "length_increase" for x in f1["ranked"])
    assert "editor" in f1["top_kinds"].values()
    assert ch["generations"]["3"]["accepted"]["kind"] == "editor"
    fin = json.loads((r / "final" / "final.json").read_text())
    assert fin["composition"] == {"model_written": [3], "seed_like": [], "scripted_seed": [1]}


def test_twoempty(tmp_path):
    _run(tmp_path, "twoempty", 1200)
    ch = json.loads((tmp_path / "twoempty" / "chain.json").read_text())
    assert ch["stop"]["reason"] == "two_empty" and ch["stop"]["n_done"] == 2


def test_fork3(tmp_path):
    """Default switches + the recipe baseline; generation 2 forked into B / P / F with one joint gate and the readout;
    F continues; final with R_sel strict and R_final path-matched; a rerun of the final keeps final.json; the bench."""
    _run(tmp_path, "fork3", 1800)
    r = tmp_path / "fork3"
    ro = json.loads((r / "gens" / "g02" / "fork_readout.json").read_text())
    assert set(ro["arms"]) == {"B", "P", "F"} and ro["continue"] == "F"
    fin = json.loads((r / "final" / "final.json").read_text())
    assert fin["verdict"] == "pass" and fin["judge"]["strict_control"] == "R_sel"


def test_code1(tmp_path):
    _run(tmp_path, "code1", 1200)
    st = json.loads((tmp_path / "code1" / "gens" / "g01" / "state.json").read_text())["steps"]
    assert "done" in st
