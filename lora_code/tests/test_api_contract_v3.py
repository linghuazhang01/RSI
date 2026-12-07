import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from test_api_contract_v2 import ws, GOOD
from test_editor_loop import FakeServer, FakeTools
from rsicore.editor import Editor, EditorReplyError
from lora_code.tools import program_dry_check


def dry3(ws, code, cid='v3'):
    return program_dry_check(ws, code, cid, timeout_s=30, mem_gb=4, workdir=ws.out_dir/'work3', require_nonempty=True)

@pytest.mark.parametrize('ret', ["{'lora': None}", "api.new_lora()"])
def test_empty_rejected(ws, ret):
    assert 'do not modify' in dry3(ws, 'def main(api):\n    return '+ret+'\n')

def test_discarded_handle(ws):
    code = GOOD.replace("    lo = api.rank1", "    api.rank1").replace(")[\'lora\']\n    return", ")\n    return")
    assert 'do not modify' in dry3(ws, code)
    assert dry3(ws, GOOD) is None

@pytest.mark.parametrize('idx,factors,match', [('0','[0.7,0.7,0.7]','same length'), ('[999]','[0.8]','0..'), ("['0']",'[0.8]','integer')])
def test_indices(ws, idx, factors, match):
    code = "def main(api):\n    m=api.modules()[0]['module']\n    s=api.svd(m,2)\n    l=api.new_lora()\n    return api.scale_singular(l,m,s['handle'],"+idx+','+factors+")\n"
    assert match in dry3(ws, code)

def test_scalar_index(ws):
    code = "def main(api):\n    m=api.modules()[0]['module']\n    s=api.svd(m,2)\n    l=api.new_lora()\n    return api.scale_singular(l,m,s['handle'],0,0.8)\n"
    assert dry3(ws, code) is None

def test_zero_norm(ws):
    code = "def main(api):\n    m=api.modules()[0]['module']\n    s=api.svd(m,2)\n    return api.scale_singular(api.new_lora(),m,s['handle'],0,1.0)\n"
    assert 'zero-norm' in dry3(ws, code)

def test_none_return(ws):
    assert 'do not modify' in dry3(ws, 'def main(api):\n    return None\n')

def test_modules_error(ws):
    err = dry3(ws, "def main(api):\n    return api.modules(layer_type='mlp', leaf=True)\n")
    assert 'layer_type' in err and 'layer=None, leaf=None, group=None' in err

@pytest.mark.parametrize('version', ['V1', 'V2'])
@pytest.mark.parametrize('tag', range(8))
def test_historical_replay_and_repair(ws, tmp_path, monkeypatch, version, tag):
    root = os.environ.get('RSI_CONTRACT_REPLAY_PROGRAMS' if version == 'V1' else 'RSI_CONTRACT_V2_REPLAY_PROGRAMS')
    if not root:
        pytest.skip('no v2 replay path')
    code = (Path(root)/f'g00_t{tag}_s00.py').read_text()
    assert dry3(ws, code, f'hist{tag}')
    monkeypatch.setenv('RSI_API_CONTRACT_V3', '1')
    srv = FakeServer([{'content': f'```python\n{code}\n```'}, {'content': f'```python\n{GOOD}\n```'}])
    try:
        ed = Editor(srv.endpoint, 'm', system_prompt='test', seed=1, transcript=tmp_path/'repair.jsonl',
                    tools=FakeTools(), tool_rounds=4, max_runtime_repairs=4,
                    program_validator=lambda c, ctx: dry3(ws, c, ctx['cid']))
        out = ed.propose('Submit a program', ctx={'cid': 'repair'})
        assert ed.last_stats['runtime_repairs'] == 1 and dry3(ws, out) is None
    finally:
        srv.close()

def test_exhausted_never_submits(ws, tmp_path, monkeypatch):
    monkeypatch.setenv('RSI_API_CONTRACT_V3', '1')
    bad = "def main(api):\n    return {'lora': None}\n"
    srv = FakeServer([{'content': f'```python\n{bad}\n```'}] * 5)
    try:
        ed = Editor(srv.endpoint, 'm', system_prompt='test', seed=1, transcript=tmp_path/'exhausted.jsonl',
                    tools=FakeTools(), tool_rounds=4, max_runtime_repairs=4,
                    program_validator=lambda c, ctx: dry3(ws, c, ctx['cid']))
        with pytest.raises(EditorReplyError, match='repair limit'):
            ed.propose('Submit a program', ctx={'cid': 'exhausted'})
    finally:
        srv.close()

def test_token_limit_cannot_submit_unvalidated(ws, tmp_path, monkeypatch):
    monkeypatch.setenv('RSI_API_CONTRACT_V3', '1')
    srv = FakeServer([{'content': f'```python\n{GOOD}\n```'}])
    calls = []
    try:
        ed = Editor(srv.endpoint, 'm', system_prompt='test', seed=1, transcript=tmp_path/'tokens.jsonl',
                    tools=FakeTools(), tool_rounds=4, proposal_tokens=1, max_runtime_repairs=4,
                    program_validator=lambda c, ctx: calls.append(c) or None)
        with pytest.raises(EditorReplyError, match='not runtime validated'):
            ed.propose('Submit a program', ctx={'cid': 'tokens'})
        assert not calls
    finally:
        srv.close()


def test_v3_strict_gate():
    from run_api_contract_v3 import gate
    smoke = {'pass': True, 'E0_sessions': 8, 'E0_usable': 3, 'other_arms': {
        'a': {'arm': 'script', 'buildable': True, 'usable': True},
        'b': {'arm': 'shorten', 'buildable': True, 'usable': True}}}
    assert gate(smoke)
    assert not gate(dict(smoke, E0_usable=2))
    assert not gate(dict(smoke, **{'pass': False}))
    smoke['other_arms']['b']['usable'] = False
    assert not gate(smoke)


def test_v3_stage_scripts_and_gate(tmp_path, monkeypatch):
    import json
    import run_api_contract_v3 as pipeline
    out = tmp_path / 'out'
    (out / 's0_editor').mkdir(parents=True)
    smoke = {'pass': True, 'E0_sessions': 8, 'E0_usable': 3, 'other_arms': {
        'a': {'arm': 'script', 'buildable': True, 'usable': True},
        'b': {'arm': 'shorten', 'buildable': True, 'usable': True}}}
    (out/'s0_editor/editor_smoke.json').write_text(json.dumps(smoke))
    calls = []
    monkeypatch.setattr(pipeline, 'OUT', out)
    monkeypatch.setattr(pipeline, 'state', lambda *a, **k: None)
    monkeypatch.setattr(pipeline.subprocess, 'call', lambda args: calls.append(args) or 0)
    assert pipeline.stages() == 0
    assert calls == [['bash', 'scripts/fw01/lite_s0_contract_v3.sh'], ['bash', 'scripts/fw01/lite_s1_contract_v3.sh']]
    smoke['E0_usable'] = 2
    (out/'s0_editor/editor_smoke.json').write_text(json.dumps(smoke))
    calls.clear()
    assert pipeline.stages() == 2 and len(calls) == 1
