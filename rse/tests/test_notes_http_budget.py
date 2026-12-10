"""Transport truncation must not become an empty/partial notes proposal."""
import copy
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'eval')]

import httpx
import pytest
from rse import config as C
from rse import notes as N


def fake_http(monkeypatch, replies):
    calls = []
    def post(url, **kwargs):
        calls.append(copy.deepcopy({'url': url, **kwargs}))
        return httpx.Response(200, json=replies[len(calls)-1], request=httpx.Request('POST', url))
    monkeypatch.setattr(httpx, 'post', post)
    monkeypatch.setattr(C, 'max_model_len', lambda: 131072)
    return calls


def reply(reason, content='', prompt=8000):
    return {'choices': [{'finish_reason': reason, 'message': {'content': content}}],
            'usage': {'prompt_tokens': prompt, 'completion_tokens': 16384}}


@pytest.mark.parametrize('partial', ['', '- [编辑类] incomplete'])
def test_truncated_request_extends_budget_preserving_prompt_and_decoding(monkeypatch, tmp_path, partial):
    calls = fake_http(monkeypatch, [reply('length', partial), reply('stop', 'finished notes')])
    path = tmp_path / 'notes_http.json'
    messages = [{'role': 'user', 'content': 'unchanged original notes prompt'}]
    original = copy.deepcopy(messages)
    writer = N.http_writer('http://localhost/v1', 'm0', request_log=path)
    assert writer(messages) == 'finished notes'
    assert [c['json']['max_tokens'] for c in calls] == [16384, 32768]
    assert messages == original
    before, after = [dict(c['json']) for c in calls]
    before.pop('max_tokens'); after.pop('max_tokens')
    assert before == after
    assert before['thinking_token_budget'] == 14336
    assert before['chat_template_kwargs']['enable_thinking'] is True
    assert all(c['trust_env'] is False for c in calls)
    assert C.EXP_NOTES_MAX_TOKENS == 1500 and C.EXP_NOTES_RETRIES == 3
    logged = json.loads(path.read_text())
    assert [r['note_attempt'] for r in logged] == [0, 0]
    assert logged[0]['prompt_sha256'] == logged[1]['prompt_sha256']
    assert [r['finish_reason'] for r in logged] == ['length', 'stop']
    assert all(r['thinking_token_budget'] == 14336 for r in logged)


def test_exhausted_budget_fails_closed_without_notes(monkeypatch, tmp_path):
    calls = fake_http(monkeypatch, [reply('length', 'partial')] * 3)
    path = tmp_path / 'notes_http.json'
    with pytest.raises(RuntimeError, match='bounded budget'):
        N.http_writer('http://localhost/v1', 'm0', request_log=path)([])
    assert [c['json']['max_tokens'] for c in calls] == [16384, 32768, 65536]
    assert len(json.loads(path.read_text())) == 3


def test_extension_respects_context_capacity(monkeypatch):
    calls = fake_http(monkeypatch, [reply('length', prompt=111072), reply('length', prompt=111072)])
    with pytest.raises(RuntimeError, match='bounded budget'):
        N.http_writer('http://localhost/v1', 'm0')([])
    assert [c['json']['max_tokens'] for c in calls] == [16384, 20000]


@pytest.mark.parametrize('prompt', [None, -1, '8000', True])
def test_missing_or_invalid_usage_does_not_guess_context_capacity(monkeypatch, prompt):
    calls = fake_http(monkeypatch, [reply('length', prompt=prompt)])
    with pytest.raises(RuntimeError, match='prompt-token count'):
        N.http_writer('http://localhost/v1', 'm0')([])
    assert len(calls) == 1


@pytest.mark.parametrize('reason', ['error', 'abort', None])
def test_abnormal_finish_never_becomes_accepted_notes(monkeypatch, reason):
    fake_http(monkeypatch, [reply(reason, 'looks like complete notes')])
    with pytest.raises(RuntimeError, match='did not finish normally'):
        N.http_writer('http://localhost/v1', 'm0')([])


def test_real_invalid_complete_proposal_still_reaches_unchanged_validator(monkeypatch):
    fake_http(monkeypatch, [reply('stop', '- [编辑类] 失败')])
    text = N.http_writer('http://localhost/v1', 'm0')([])
    assert not N.validate(text, set(), None)['ok']


def test_count_feedback_separates_observation_from_requirement():
    edit='- [编辑类] 条件 → 结论 → 证据 +0 [+0, +0]（依据 E1；n=1）证据不足 → 方向: 尝试 action'
    process=edit.replace('[编辑类]','[流程类]')
    bad=N.validate('\n'.join([edit]*6+[process]*2),{0,1},None)
    problem=next(p for p in bad['format'] if p.startswith('observed'))
    assert '6 [编辑类], 2 [流程类]' in problem
    assert 'required: both present, counts differ by at most 1' in problem
    assert problem in N.feedback(bad)
    assert N.validate(edit+'\n'+process,{0,1},None)['ok']
    assert N.validate(edit+'\n'+edit+'\n'+process,{0,1},None)['ok']


def test_completed_proposal_survives_a_later_transport_failure(monkeypatch,tmp_path):
    for name,text in {'cards.md':'','ledger.md':'','cards.json':'[]','ledger.json':'{}'}.items():
        (tmp_path/name).write_text(text)
    monkeypatch.setattr(N,'problem_items',lambda mock:{})
    count=0
    def writer(messages):
        nonlocal count
        count+=1
        if count==1:return 'invalid first proposal'
        raise RuntimeError('transport interrupted')
    with pytest.raises(RuntimeError,match='transport interrupted'):
        N.write_notes(tmp_path,writer,mock=True)
    log=json.loads((tmp_path/'notes_attempts.json').read_text())
    assert len(log)==1 and log[0]['text']=='invalid first proposal'
    assert not log[0]['validation']['ok']
    assert not (tmp_path/'notes.md').exists()
