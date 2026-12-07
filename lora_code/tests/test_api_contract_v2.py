"""CPU/mock regressions; historical programs are supplied explicitly by the replay job."""
import copy
import json
import os
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval'), str(ROOT / 'eval/tests/rsicore'), str(Path(__file__).parent)]
from test_editor_loop import FakeServer, FakeTools, tool_turn
from test_paper_tools import _ws
from rsicore.editor import Editor
from lora_code.tools import program_dry_check, program_build

GOOD = '''def main(api):
    m = api.modules()[0]['module']
    a = api.acts(m, ids=api.train_ids(2), k=1)
    s = api.svd(m, 2)
    lo = api.new_lora()['lora']
    lo = api.rank1(lo, m, s['handle']+'.u0', s['handle']+'.v0', 0.001)['lora']
    return {'lora': lo}
'''

@pytest.fixture
def ws(tmp_path):
    w = _ws(tmp_path / 'ws', cfg={'fw01': {'sessions_only': True}})
    ds = next(iter(w.screen['records']))
    recs = w.screen['records'][ds]
    items = w.screen['items'][ds]
    expanded, expanded_items = [], {}
    for i in range(128):
        src = recs[0 if i < 64 else 1]
        rec = copy.deepcopy(src)
        old = src['id']; rec['id'] = f's/{i}'
        expanded.append(rec); expanded_items[rec['id']] = copy.deepcopy(items[old])
    w.screen = {'records': {ds: expanded}, 'items': {ds: expanded_items}}
    return w

def dry(ws, code, cid='candidate'):
    return program_dry_check(ws, code, cid, timeout_s=30, mem_gb=4, workdir=ws.out_dir / 'work')

def repaired(ws, tmp_path, bad, *, final=False):
    responses = ([tool_turn()] if final else []) + [
        {'content': f'```python\n{bad}\n```'}, {'content': f'```python\n{GOOD}\n```'}]
    srv = FakeServer(responses)
    try:
        ed = Editor(srv.endpoint, 'm', system_prompt='API contract test', seed=1,
                    transcript=tmp_path / 'transcript.jsonl', tools=FakeTools(), tool_rounds=1 if final else 4,
                    program_validator=lambda c, ctx: dry(ws, c, ctx['cid']))
        code = ed.propose('Submit a program', ctx={'cid': 'repair'})
        assert ed.last_stats['runtime_repairs'] == 1
        assert dry(ws, code, 'repair') is None
        lines = [json.loads(x) for x in ed.transcript.read_text().splitlines()]
        assert any(x.get('kind') == 'runtime_check' for x in lines)
        if final:
            assert srv.requests[-1]['tool_choice'] == 'none'
    finally:
        srv.close()

@pytest.mark.parametrize('body,match', [
    ("a=api.acts(api.modules()[0]['module']); return a['A.out_mean']", 'A.out_mean'),
    ("x=None; return x['cut']", 'NoneType'),
    ("return {'wrong': 1}", 'bad return value'),
    ("return api.svd(module='mlp.down_proj')", 'bad return value'),
    ("return api.modules(layer_type='full_attention')", 'layer_type'),
])
def test_error_and_repair(ws, tmp_path, body, match):
    bad = 'def main(api):\n    ' + body + '\n'
    assert match in dry(ws, bad)
    repaired(ws, tmp_path, bad)

def test_forced_final_runtime_repair(ws, tmp_path):
    repaired(ws, tmp_path, "def main(api):\n    return {'bad': 1}\n", final=True)

@pytest.mark.parametrize('tag', ['t3', 't7'])
def test_positional_mapping(ws, tag):
    assert dry(ws, GOOD, tag) is None
    assert any('svd' in x for x in ws.tool_log.values())
    assert not any('~drycheck' in owner for owner in ws._owner.values())

def test_saved_restoration_and_build_ledger(ws):
    ws.begin_program('account~x0')
    ws.t_save_edit(ws.t_new_lora()['lora'], 'prior')
    ws.end_program('account~x0')
    saved = ws.out_dir / 'saved/account'
    before = {p.name: p.read_bytes() for p in saved.iterdir()}
    code = GOOD.replace("    return {'lora': lo}", "    api.load_edit('prior')\n    api.drop_edit('prior')\n    api.save_edit(lo, 'temp')\n    return {'lora': lo}")
    for body in (code, code.replace("return {'lora': lo}", 'return 1/0')):
        dry(ws, body, 'account')
        assert {p.name: p.read_bytes() for p in saved.iterdir()} == before
    rec = ws.session_record('account')
    assert rec['build_gpu_s'] > 0 and rec['explore_gpu_s'] == 0
    assert set(ws._sbudgets) == {'account'} and not ws._xbudgets
    charged = rec['build_gpu_s']
    art, err = program_build(ws, GOOD, 'account', timeout_s=30, mem_gb=4, workdir=ws.out_dir / 'build')
    assert art and err is None and ws.session_record('account')['build_gpu_s'] > charged
    assert not any('~drycheck' in owner for owner in ws._owner.values())
    assert dry(ws, code.replace("api.load_edit('prior')", 'api.new_lora()').replace("api.drop_edit('prior')", 'api.new_lora()'), 'fresh') is None
    assert not (ws.out_dir / 'saved/fresh').exists()

@pytest.mark.parametrize('tag', list(range(8)))
def test_historical_program_replay(ws, tmp_path, tag):
    d = os.environ.get('RSI_CONTRACT_REPLAY_PROGRAMS')
    if not d:
        pytest.skip('set RSI_CONTRACT_REPLAY_PROGRAMS to the archived v1 programs')
    bad = (Path(d) / f'g00_t{tag}_s00.py').read_text()
    err = dry(ws, bad, f't{tag}')
    assert err, f't{tag} unexpectedly passed with the mock geometry'
    assert 'pass arguments by keyword' not in err
    print(f't{tag}: {err.splitlines()[0]}')
    repaired(ws, tmp_path, bad)

@pytest.mark.parametrize('name', ['g00_t100_script_P1.py', 'g00_t110_shorten_0.py'])
def test_historical_controls(ws, name):
    d = os.environ.get('RSI_CONTRACT_REPLAY_PROGRAMS')
    if not d:
        pytest.skip('set RSI_CONTRACT_REPLAY_PROGRAMS to the archived v1 programs')
    code = (Path(d) / name).read_text()
    assert dry(ws, code, name[:-3]) is None
    art, err = program_build(ws, code, name[:-3], timeout_s=30, mem_gb=4, workdir=ws.out_dir / 'control')
    assert err is None and art['modules'] > 0

def test_s0_gate():
    from run_api_contract_v2 import gate
    good = dict(pass_=True, E0_sessions=8, E0_usable=3,
                other_arms={'a': {'arm': 'script', 'buildable': True, 'usable': True},
                            'b': {'arm': 'shorten', 'buildable': True, 'usable': True}})
    good['pass'] = good.pop('pass_')
    assert gate(good)
    for changes in ({'pass': False}, {'E0_usable': 2}, {'E0_sessions': 7}, {'other_arms': {}}):
        assert not gate(dict(good, **changes))
    bad = copy.deepcopy(good);bad['other_arms']['a']['usable'] = False
    assert not gate(bad)


def test_dry_check_full_build_api_and_check_failure(ws):
    from lora_code.mock import MockLoRA
    ws.raw = MockLoRA();ws._h['RAW'] = ws.raw
    ws.api.register('raw_lora', ws._wrap('raw_lora', ws.t_raw_lora))
    assert dry(ws, "def main(api):\n    return api.raw_lora()\n") is None
    original = ws.check
    try:
        ws.check = lambda lo: (False, {'errors': ['norm cap test']})
        assert 'sandbox checks failed: norm cap test' == dry(ws, GOOD)
    finally:
        ws.check = original
