"""Laptop-only switches of rchain (refused unless RSE_MOCK=1) and the mock quality plan.

    RSE_RCHAIN_MOCK_PLAN            JSON {"1": "accept", "2": "empty", ...}: drives the gate (mock_skill_env)
    RSE_RCHAIN_MOCK_FINAL           'pass' | 'fail': the final evaluation's mock M_final quality
    RSE_RCHAIN_MOCK_MAX_GENS        int <= 5: max_gens of a mock chain (locked at prepare)
    RSE_RCHAIN_MOCK_DIE_AFTER       step name: the generation driver exits 1 right after that step is marked done
    RSE_RCHAIN_MOCK_SESSIONS        'lora' (default: lora_code --mock launch) | 'synthetic' (Part B)
    RSE_RCHAIN_MOCK_FOLDS_MANIFEST  code: a synthetic fold manifest (rse.rchain.roles)
    RSE_RCHAIN_MOCK_LENGTH          JSON {"<g>": {"tNN" | "<candidate name>": x}}: the probe's mock length multiplier - 1
                                    of an editor thread / a candidate (rse.rchain.probe.mock_length_of; e.g. 0.6 makes
                                    a length-increase candidate that the filter rejects)

Mock quality: fw01.gen's mock generation reads a per-adapter accuracy offset from RSE_I2_MOCK_SKILL
('{"<stage label>": {"<adapter>": skill}}', rse.i2.score._mock_skill). mock_skill_env sets it for one stage label:
    gate (g given)  plan 'accept': top[0] +0.25, every other candidate and every random 0.0
                    plan 'empty' : every candidate -0.05, randoms 0.0
                    no plan entry: unchanged (rows keep their MockLoRA gain - damage)
    final (g None)  names [M_final, R_final]: 'pass' -> M_final +0.25, R_final 0.0; 'fail' -> both 0.0
"""
from __future__ import annotations

import contextlib
import json
import os

from rse.rchain import config as K

PREFIX = "RSE_RCHAIN_MOCK_"
PLAN_ENV = "RSE_RCHAIN_MOCK_PLAN"
FINAL_ENV = "RSE_RCHAIN_MOCK_FINAL"
MAX_GENS_ENV = "RSE_RCHAIN_MOCK_MAX_GENS"
DIE_AFTER_ENV = "RSE_RCHAIN_MOCK_DIE_AFTER"
SESSIONS_ENV = "RSE_RCHAIN_MOCK_SESSIONS"
SKILL_ENV = "RSE_I2_MOCK_SKILL"
ACCEPT_SKILL = 0.25
EMPTY_SKILL = -0.05


def is_mock() -> bool:
    return os.environ.get("RSE_MOCK") == "1"


def refuse_outside_mock(env: dict | None = None) -> None:
    env = os.environ if env is None else env
    if env.get("RSE_MOCK") == "1":
        return
    bad = sorted(k for k in env if k.startswith(PREFIX) and env.get(k) not in (None, ""))
    if bad:
        raise SystemExit(f"rse.rchain: {bad} set but RSE_MOCK is not 1: laptop-only switch(es) (unset them)")


def _get(name: str):
    v = os.environ.get(name)
    if v in (None, ""):
        return None
    if not is_mock():
        raise SystemExit(f"rse.rchain: {name} is a laptop-only switch (RSE_MOCK=1)")
    return v


def plan() -> dict:
    v = _get(PLAN_ENV)
    if v is None:
        return {}
    d = json.loads(v)
    bad = {k: x for k, x in d.items() if x not in ("accept", "empty")}
    if bad:
        raise SystemExit(f"rse.rchain: {PLAN_ENV} values must be 'accept' or 'empty' ({bad})")
    return {int(k): x for k, x in d.items()}


def final_mode() -> str | None:
    v = _get(FINAL_ENV)
    if v is not None and v not in ("pass", "fail"):
        raise SystemExit(f"rse.rchain: {FINAL_ENV}={v!r} must be 'pass' or 'fail'")
    return v


def max_gens(mock: bool) -> int:
    v = _get(MAX_GENS_ENV)
    if v is None:
        return K.MAX_GENS
    n = int(v)
    if not 1 <= n <= K.MAX_GENS:
        raise SystemExit(f"rse.rchain: {MAX_GENS_ENV}={v} must be in 1..{K.MAX_GENS}")
    return n


def die_after() -> str | None:
    return _get(DIE_AFTER_ENV)


def sessions_backend() -> str:
    v = _get(SESSIONS_ENV) or "lora"
    if v not in ("lora", "synthetic"):
        raise SystemExit(f"rse.rchain: {SESSIONS_ENV}={v!r} must be 'lora' or 'synthetic'")
    return v


def gate_skills(names, g: int) -> dict | None:
    """{adapter: skill} of a gate stage from the plan (None: no plan entry for g). names: the candidates in rank
    order (list), or {'candidates': [...], 'randoms': [...]}."""
    p = plan().get(int(g))
    if p is None:
        return None
    if isinstance(names, dict):
        cands, rands = list(names.get("candidates") or []), list(names.get("randoms") or [])
    else:
        cands, rands = list(names), []
    out = {r: 0.0 for r in rands}
    for n, c in enumerate(cands):
        out[c] = (ACCEPT_SKILL if n == 0 else 0.0) if p == "accept" else EMPTY_SKILL
    return out


def final_skills(names) -> dict | None:
    m = final_mode()
    if m is None:
        return None
    names = list(names)
    out = {n: 0.0 for n in names}
    if m == "pass" and names:
        out[names[0]] = ACCEPT_SKILL
    return out


@contextlib.contextmanager
def mock_skill_env(label: str, names, g: int | None = None):
    """Set RSE_I2_MOCK_SKILL[label] for the duration of one scoring stage (mock runs only; real runs: no-op)."""
    if not is_mock():
        yield None
        return
    skills = gate_skills(names, g) if g is not None else final_skills(names)
    if skills is None:
        yield None
        return
    old = os.environ.get(SKILL_ENV)
    d = json.loads(old) if old else {}
    d[label] = dict(d.get(label) or {}, **skills)
    os.environ[SKILL_ENV] = json.dumps(d)
    try:
        yield skills
    finally:
        if old is None:
            os.environ.pop(SKILL_ENV, None)
        else:
            os.environ[SKILL_ENV] = old
