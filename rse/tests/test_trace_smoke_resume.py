"""Stage-00 regressions: final programs extend/merge saved exploration edits."""
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'eval')]

import pytest

from rse import trace as T
from rse import smoke as SM


MODS = [{"module": f"layers.{i}.mlp.down_proj", "layer": i, "leaf": "down_proj",
         "group": "mlp", "out": 8, "in": 8} for i in range(3)]


def calls(*codes):
    return [{"idx": i, "r": i + 1, "code": code, "ok": True, "error": "", "counts": {},
             "restarted": False, "content": "", "ts": None, "truncated": False}
            for i, code in enumerate(codes)]


def saved_code(name, i):
    return (f"h = api.new_lora()\ns = api.svd('{MODS[i]['module']}', k=1)\n"
            f"h = api.scale_singular(h, '{MODS[i]['module']}', s['handle'], [0], [1.1])\n"
            f"api.save_edit(h, '{name}')")


def test_mixed_multiload_replays_returned_handle_and_full_static_trace(monkeypatch):
    program = ("def main(api):\n"
               "    a = api.load_edit('first')\n    b = api.load_edit('second')\n"
               "    return api.combine([a, b], weights=[0.5, 1.0])\n")
    rec = T.recover(calls(saved_code('first', 0), saved_code('second', 1)), program)
    assert rec['cls'] == 'mixed' and rec['recovered'], rec['notes']
    assert rec['program_loads'] == ['first', 'second']
    assert [s['r'] for s in rec['slice']] == sorted(s['r'] for s in rec['slice'])
    assert '# --- final program\ndef main(api):' in rec['code']
    assert [c['op'] for c in T.slice_calls(rec)[0]] == [
        'new_lora', 'scale_singular', 'new_lora', 'scale_singular', 'combine']
    assert T.slice_calls(rec)[1] is True
    lin = []
    for i, name in enumerate(['first', 'second']):
        lin.append({'h': f'L{10+i}', 'op': 'load_edit', 'args': {'name': name},
                    'loaded': {'version': name, 'lineage': [
                        {'h': f'L{1+3*i}', 'op': 'new_lora', 'args': {}},
                        {'h': f'L{2+3*i}', 'op': 'scale_singular', 'args': {
                            'lora': f'L{1+3*i}', 'module': MODS[i]['module'],
                            'idx': [0], 'factors': [1.1]}}]}})
    lin.append({'h': 'L12', 'op': 'combine', 'args': {'loras': ['L10', {'lora': 'L11'}],
                                                                'weights': [0.5, 1.0]}})
    assert T.static_compare(rec, lin)[0], T.static_compare(rec, lin)[1]
    loaded = []
    original = T.MockAPI.load_edit
    def load_once(self, name):
        loaded.append(name)
        return original(self, name)
    monkeypatch.setattr(T.MockAPI, 'load_edit', load_once)
    rep = T.replay(rec, MODS)
    assert loaded == ['first', 'second']
    assert rep is not None and rep['saved'] == {m['module']: 1 for m in MODS[:2]}, rep
    chk = T.three_way(rec, lin, {'modules': [m['module'] for m in MODS[:2]],
                                'rank_of': {m['module']: 1 for m in MODS[:2]}}, rep)
    assert chk['pass'] and chk['flag'] == T.FLAG_OK, chk
    tr = {'needs_trace': True, 'check': chk, 'slice_code': rec['code'], 'lineage_text': 'op log'}
    assert T.display(program, tr).count('def main(api):') == 1
    assert T.trace_text({'program_stripped': program, 'trace': tr}).count('def main(api):') == 1
    # A true disagreement must still fail rather than being waived for a mixed program.
    assert not T.three_way(rec, lin, {'modules': [MODS[0]['module']]}, rep)['pass']


def test_multiload_only_replays_final_selection_not_first_saved_edit():
    program = "def main(api):\n    api.load_edit('first')\n    return api.load_edit('second')\n"
    rec = T.recover(calls(saved_code('first', 0), saved_code('second', 1)), program)
    assert rec['cls'] == 'load_only' and rec['recovered']
    assert T.replay(rec, MODS)['saved'] == {MODS[1]['module']: 1}


def test_second_load_missing_or_aliased_dependency_does_not_pass():
    program = "def main(api):\n    a = api.load_edit('first')\n    return api.combine([a, api.load_edit('second')])\n"
    assert not T.recover(calls(saved_code('first', 0)), program)['recovered']
    rec = T.recover(calls(saved_code('first', 0), "cfg = {'v': 0.9}\nh = api.new_lora()",
                         "alias = cfg\nalias['v'] = 0.7",
                         "h = api.scale(h, cfg['v'])\napi.save_edit(h, 'second')"), program)
    assert not rec['recovered'] and rec['degraded']


@pytest.mark.parametrize('op', ['combine', 'ties', 'interpolate'])
@pytest.mark.parametrize('encoding', ['list', 'repr', 'json'])
def test_lineage_merge_normalizes_legacy_and_wrapped_handles(op, encoding):
    hs = ['L1', {'lora': 'L2'}]
    raw = hs if encoding == 'list' else repr(hs) if encoding == 'repr' else json.dumps(hs)
    lin = [{'h': 'L0', 'op': 'new_lora', 'args': {}},
           *[{'h': f'L{i+1}', 'op': 'scale_singular', 'args': {
               'lora': 'L0', 'module': MODS[i]['module'], 'factors': [1.1]}} for i in range(2)],
           {'h': 'L3', 'op': op, 'args': {'loras': raw, 'a': hs[0], 'b': hs[1], 'lam': 0.5}}]
    assert T.simulate(lin) == {m['module']: 1 for m in MODS[:2]}
    if op != 'interpolate':
        lin[-1]['args']['loras'] = "__import__('os').abort()"
        assert '_unknown' in T.simulate(lin)
        lin[-1]['args']['loras'] = {'first': hs, 'n': 10000}
        assert '_unknown' in T.simulate(lin)


def test_lineage_writer_preserves_wrapped_lora_list():
    from lora_code.tools import Workspace
    ws = Workspace.__new__(Workspace)
    raw = ['L1', {'lora': 'L2'}]
    assert ws._lin_arg('loras', raw) == raw
    assert json.loads(json.dumps(ws._lin_arg('loras', raw))) == raw


def test_single_load_saved_sidecar_does_not_invent_a_final_load_node():
    rec = T.recover(calls(saved_code('first', 0)),
                    "def main(api):\n    return api.load_edit('first')\n")
    rec['lineage_from_saved'] = True
    lin = [{'h': 'L1', 'op': 'new_lora', 'args': {}},
           {'h': 'L2', 'op': 'scale_singular', 'args': {'lora': 'L1',
            'module': MODS[0]['module'], 'idx': [0], 'factors': [1.1]}}]
    assert T.static_compare(rec, lin)[0]
    rec['include_final'] = True
    assert T.static_compare(rec, lin)[0] is None


def test_card_trace_preview_keeps_final_program_within_line_cap():
    from rse.cards import trace_excerpt
    text = '\n'.join(['# exploration'] * 80 + ['# --- final program', 'def main(api):',
                      "    return api.combine([a, b])", '# sandbox op log'] + ['# op'] * 80)
    lines = trace_excerpt(text)
    assert len(lines) <= 60 and '# --- final program' in lines
    assert '    return api.combine([a, b])' in lines


def test_binding_hashes_remain_strings_through_yaml_overrides(tmp_path,monkeypatch,capsys):
    import yaml
    from types import SimpleNamespace
    from rse import cli,runlock,degen,publish
    numeric = '1972092807705391'
    leading_zero = '0012345678901234'
    monkeypatch.setattr(runlock,'verify',lambda *a,**kw:{'core_sha':numeric})
    monkeypatch.setattr(degen,'load_calibration',lambda *a:{'hash':leading_zero})
    monkeypatch.setattr(publish,'verify',lambda *a:numeric)
    (tmp_path/'reference').mkdir()
    (tmp_path/'reference/reference_manifest.json').write_text(json.dumps({'sha256':leading_zero}))
    args=SimpleNamespace(run_dir=tmp_path,guard_calib=tmp_path/'cal.json',reference=tmp_path,experience=tmp_path)
    assert cli.cmd_binding(args)==0
    got={k:yaml.safe_load(v) for k,v in (line.split('=',1) for line in capsys.readouterr().out.splitlines())}
    assert got == {'rse.binding.run_lock':numeric,'rse.binding.guard_calibration':leading_zero,
                   'rse.binding.reference':leading_zero,'rse.binding.experience':numeric}
    assert all(isinstance(v,str) for v in got.values())


def test_trace_smoke_counts_built_candidates_and_lists_unbuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(SM, 'trace_probe', lambda *a, **k: {'pass': True})
    rows = [{'kind': 'editor', 'name': 'built', 'path': '/built', 'status': 'degenerate', 'status_collect': 'ok',
             'trace': {'needs_trace': True, 'lineage_source': 'lin', 'check': {'pass': True, 'flag': T.FLAG_OK}}},
            {'kind': 'editor', 'name': 'unbuilt', 'path': None, 'status': 'failed',
             'trace': {'needs_trace': True, 'check': {'pass': False, 'flag': T.FLAG_UNVERIFIED}}}]
    (tmp_path / 'candidates.json').write_text(json.dumps({'rows': rows}))
    chk = SM.check_trace([tmp_path])
    assert chk['pass'] and chk['three_way_pass_rate'] == 1 and chk['load_edit_candidates'] == 1
    assert chk['built_with_lineage'] == '1/1'
    assert chk['unbuilt_load_edit_candidates'][0]['name'] == 'unbuilt'
