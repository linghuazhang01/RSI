"""Job._repair_tokens is skipped only for a job with nothing left to do (efficiency, iter-1): no (item, block) to
generate and no BF to run. A job with work left is repaired exactly as before (test_fw01 /
test_audit02_e0e1 cover the repair itself).

  python3 -I -m pytest -q fw01/tests/test_repair_skip.py
"""
import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fw01 import gen as G  # noqa: E402
from fw01 import ladder as LD  # noqa: E402


def smp(j, n_tok, finish, think_end, correct):
    return {"j": j, "n_tok": n_tok, "finish": finish, "think_end": think_end, "correct": correct, "orig": {}, "bf": {}}


SPEC = {"model": "m", "ids": ["a", "b"], "cap": LD.K64, "blocks": [0], "bf": [LD.K64],
        "runtime": {"vllm": "test", "args": []}}


def _damaged_token_file(out: Path) -> bytes:
    (out / "tokens").mkdir(parents=True, exist_ok=True)
    good = [{"id": "a", "j": j, "prompt": [1] if j == 0 else None, "completion": [5, 6]} for j in range(4)]
    p = out / "tokens" / "block0.jsonl.gz"
    with gzip.open(p, "wt") as f:
        f.writelines(json.dumps(x) + "\n" for x in good)
    raw = gzip.compress(b"".join((json.dumps({"id": "b", "j": j, "completion": [7]}) + "\n").encode() for j in range(4)))
    with open(p, "ab") as f:
        f.write(raw[: len(raw) // 2])                       # a member cut by a kill
    return p.read_bytes()


def test_complete_job_skips_token_repair(tmp_path, monkeypatch):
    out = tmp_path / "j"
    spec = dict(SPEC, out=str(out))
    G.Job(spec, {"a": {}, "b": {}})
    before = _damaged_token_file(out)
    # every sample finished (stop) -> no BF trigger; every block complete -> nothing to generate
    recs = [{"id": i, "samples": [smp(j, 900, "stop", 800, 1) for j in range(G.BLOCK_N)]} for i in ("a", "b")]
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    opened = []
    real = gzip.open
    monkeypatch.setattr(G.gzip, "open", lambda *a, **k: (opened.append(str(a[0])), real(*a, **k))[1])
    job = G.Job(spec, {"a": {}, "b": {}})
    assert job.todo() == [] and job.bf_todo() == []
    assert opened == [] and (out / "tokens" / "block0.jsonl.gz").read_bytes() == before
    assert G.load_tokens(job).keys() >= {("a", j) for j in range(4)}     # readers keep the readable prefix


def test_job_with_work_left_is_still_repaired(tmp_path):
    out = tmp_path / "j"
    spec = dict(SPEC, out=str(out))
    G.Job(spec, {"a": {}, "b": {}})
    before = _damaged_token_file(out)
    # item a complete without BF; item b has no samples -> its block is still to do: the file must be repaired
    recs = [{"id": "a", "samples": [smp(j, 900, "stop", 800, 1) for j in range(G.BLOCK_N)]}]
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    job = G.Job(spec, {"a": {}, "b": {}})
    assert job.todo() == [("b", 0)] and job.bf_todo() == []
    after = (out / "tokens" / "block0.jsonl.gz").read_bytes()
    assert after != before
    with gzip.open(out / "tokens" / "block0.jsonl.gz", "rt") as f:
        assert [json.loads(x)["id"] for x in f] == ["a"] * 4         # clean again, appends stay readable
