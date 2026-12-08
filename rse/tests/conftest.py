"""The ONE healthy mock run (scripts/rse/mock_e2e.sh healthy) shared by every test module of this session; tests
work on copies of it."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def healthy(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e")
    env = dict(os.environ, RSE_OUT_BASE=str(base), RSE_N_BOOT="100")
    for k in ("FW01_MODEL", "RSE_OUT", "RSE_MOCK_GUARD_REJECT", "RSE_MOCK_DRIFT_SKILL", "RSE_TOKENIZER",
              "RSE_TOKENIZER_SHA", "RSI_DATA_VIEW"):
        env.pop(k, None)
    r = subprocess.run(["bash", str(REPO / "scripts" / "rse" / "mock_e2e.sh"), "healthy"], env=env,
                       capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return base
