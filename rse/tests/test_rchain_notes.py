"""rchain notes (rse/rchain/notes.py) and the optional arguments added to rse.notes.write_notes: the defaults are
the iter-1 behaviour (PROMPT, problem_items(mock), unchanged meta keys), a prompt override reaches the writer, caller
leak items are enforced by the validator, the mock write of a generation, and the GPU fail-fast of a real run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse import notes as NO  # noqa: E402
from rse.rchain import cards as CA  # noqa: E402
from rse.rchain import notes as NT  # noqa: E402
from rse.tests.test_rchain_cards import H_IDS, V_IDS, FakeDom, make_gen  # noqa: E402

ITER1_META_KEYS = {"attempts", "violation_rate_per_attempt", "tokens", "rules", "final_ok", "leak_roles_in_loop",
                   "tokenizer"}


@pytest.fixture
def gen(tmp_path, monkeypatch):
    from rse.i2 import score as SC2
    monkeypatch.setattr(SC2, "verify_complete", lambda out: {"usable": {"CA_t01": True, "CAR_t01": True}})
    cp, gp = make_gen(tmp_path / "R")
    CA.build(cp, gp, n_boot=200, mock=True, dom=FakeDom(gp))
    return cp, gp


def _mock(gp):
    led = json.loads((gp.cards / "ledger.json").read_text())
    seen = []

    def writer(msgs, attempt):
        seen.append(msgs)
        return NO.mock_writer((gp.cards / "cards.md").read_text(), led, attempt)
    writer.wants_attempt = True
    return writer, seen


def test_write_notes_defaults_unchanged(gen, monkeypatch):
    cp, gp = gen
    calls = []

    def fake_items(mock, roles=("E_a", "P", "S")):
        calls.append((mock, roles))
        return {"dapo/x": {"prompt": "", "reference": ""}}
    monkeypatch.setattr(NO, "problem_items", fake_items)
    writer, seen = _mock(gp)
    meta = NO.write_notes(gp.cards, writer, True)
    assert calls == [(True, ("E_a", "P", "S"))]
    cards = json.loads((gp.cards / "cards.json").read_text())
    want = NO.PROMPT.format(n_ed=sum(c["kind"] == "editor" for c in cards),
                            n_rnd=sum(c["kind"] == "random" for c in cards), max_tok=NO.C.EXP_NOTES_MAX_TOKENS,
                            cards=(gp.cards / "cards.md").read_text(), ledger=(gp.cards / "ledger.md").read_text())
    assert seen[0] == [{"role": "user", "content": want}]
    assert set(meta) == ITER1_META_KEYS and meta["leak_roles_in_loop"] == ["E_a", "P", "S"]
    assert json.loads((gp.cards / "notes_meta.json").read_text()) == meta


def test_prompt_override_and_leak_items(gen, monkeypatch):
    cp, gp = gen
    monkeypatch.setattr(NO, "problem_items", lambda *a, **k: pytest.fail("problem_items must not be read"))
    writer, seen = _mock(gp)
    meta = NO.write_notes(gp.cards, writer, True, prompt_template=NT.RCHAIN_NOTES_PROMPT,
                          leak_items={i: {"prompt": "", "reference": ""} for i in H_IDS})
    assert seen[0][0]["content"].startswith("You are the model whose weights are being edited")
    assert "48 screen problems" in seen[0][0]["content"]
    assert meta["leak_roles_in_loop"] == "caller-supplied problems" and meta["leak_items_n"] == len(H_IDS)
    assert "prompt_template_sha256" in meta
    # a note that names a leak item's id fails the leak rule on every attempt
    good = NO.mock_writer((gp.cards / "cards.md").read_text(), json.loads((gp.cards / "ledger.json").read_text()), 0)
    leaky = good + "\n- [流程类] 看 " + V_IDS[0].split("/", 1)[1] + " → 无 → 证据 +1.00 [+0.50, +1.50]（依据 E1；n=2）→ 方向: 尝试，x"
    with pytest.raises(SystemExit, match="failed the check"):
        NO.write_notes(gp.cards, lambda msgs: leaky, True, retries=1,
                       leak_items={i: {"prompt": "", "reference": ""} for i in V_IDS})
    att = json.loads((gp.cards / "notes_attempts.json").read_text())
    assert len(att) == 2 and all(a["validation"]["leak"] for a in att)


def test_rchain_write_mock(gen):
    cp, gp = gen
    meta = NT.write(cp, gp, writer_model_path="mock:qwen3.5-9b_rchain_math_g01", gpu=0, mock=True,
                    dom=None)
    assert meta["final_ok"] and meta["generation"] == 1 and meta["writer"] == "mock_writer"
    assert meta["leak_scan"] == "screen role + gate fold G_g"
    notes = (gp.cards / "notes.md").read_text()
    assert notes.strip().startswith("#") and "[编辑类]" in notes and "[流程类]" in notes
    stored = json.loads((gp.cards / "notes_meta.json").read_text())
    assert stored["writer_model_path"].endswith("_g01") and stored["leak_items_n"] > 0


def test_leak_items_mock_fallback(gen, tmp_path):
    cp, gp = gen
    li = NT.leak_items(cp, gp, True)
    assert set(H_IDS) <= set(li) and set(V_IDS) <= set(li)
    assert all(v == {"prompt": "", "reference": ""} for v in li.values())


def test_real_without_gpu_exits_9(gen, monkeypatch):
    cp, gp = gen
    import shutil
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(NT, "leak_items", lambda *a, **k: {})
    with pytest.raises(SystemExit) as e:
        NT.write(cp, gp, writer_model_path="/nonexistent/model", gpu=0, mock=False)
    assert e.value.code == 9
    with pytest.raises(SystemExit, match="writer model"):
        NT.write(cp, gp, writer_model_path=None, gpu=0, mock=False)
