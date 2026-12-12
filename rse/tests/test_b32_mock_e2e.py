"""The b32 mock pipeline end to end (scripts/rse/b32_mock_e2e.sh pass both): b32_00 .. b32_05 for code and math in
mock mode (fw01.gen mock generation, mock guard and adapters, real lock / build / gate code), RSE_N_BOOT=200."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts" / "rse"
NEEDED = [SCRIPTS / f"{s}.sh" for s in ("b32_common", "b32_00_prepare", "b32_01_health", "b32_02_build", "b32_03_eval",
                                         "b32_04_gate", "b32_05_followup", "b32_mock_e2e")]


@pytest.mark.skipif(not (REPO / "eval" / ".venv" / "bin" / "python").exists(), reason="eval venv missing")
@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="a b32 script is missing")
def test_b32_mock_e2e_pass_both(tmp_path):
    env = dict(os.environ, RSE_OUT_BASE=str(tmp_path), RSE_N_BOOT="200")
    for k in [k for k in env if k.startswith("RSE_B32_") or k in ("RSE_DRY_RUN", "RSE_LCB_MOCK_BUILD_FAIL")]:
        env.pop(k)
    r = subprocess.run(["bash", str(SCRIPTS / "b32_mock_e2e.sh"), "pass", "both"], env=env, capture_output=True,
                       text=True, timeout=3600)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-3000:]
    for dom in ("code", "math"):
        run = tmp_path / dom / "pass"
        g = json.loads((run / "analysis" / "gate.json").read_text())
        assert g["domain"] == dom and g["verdict"] == "pass" and g["passed"] == ["T1"]
        assert g["candidates"]["C1"]["verdict"] != "pass" and g["cap"] == 32768
        lk = json.loads((run / "run_lock.json").read_text())
        assert lk["core"]["domain"] == dom and lk["b32_eval_counts"]["guard_samples"] == 8
        f = json.loads((run / "analysis" / "followup.json").read_text())
        assert list(f["candidates"]) == ["T1"]
        assert (run / "calibration" / "calibration.md").exists()
    # code: construction role T_S (TACO source, its own stage health_s), evaluation role L_E (stage health)
    run = tmp_path / "code" / "pass"
    assert json.loads((run / "health_s" / "stage.json").read_text())["spec"]["dataset"] == "taco_verified"
    assert json.loads((run / "health" / "stage.json").read_text())["spec"]["dataset"] == "lcb_v6"
    core = json.loads((run / "run_lock.json").read_text())["core"]
    assert core["sets"]["S"]["role"] == "T_S" and core["sets"]["E"]["role"] == "L_E"
    assert core["lcb_unused_roles"] == ["L_S", "L_T"] and set(core["lcb_split_sha256"]) == {"L_E"}
    h = json.loads((run / "analysis" / "health.json").read_text())
    assert h["testtype_mix"]["T_S"]["stdin_pct"] > 95 and h["limitations"]
    assert json.loads((run / "build" / "candidates.json").read_text())["material"]["health_stage"] == "health_s"
