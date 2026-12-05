"""FW-01 lite (02_experiment_plan_lite.md): model profiles, layer mapping, the shorten control program, the
calibration rule and the known-answer test."""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _py(code: str, **env) -> str:
    e = dict(os.environ, **env)
    e.pop("FW01_BUDGET", None) if "FW01_BUDGET" not in env else None
    return subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(REPO)!r}); " + code],
                          capture_output=True, text=True, env=e, check=True).stdout.strip()


def test_27b_profile_unchanged():
    out = json.loads(_py("from fw01 import ladder as L, score as S, arms as A; import json; "
                         "print(json.dumps([L.K16, L.K32, L.K64, S.BMAX, S.SERVER_ARGS, A.TUPLES['P1'], A.grid_hash()]))",
                         FW01_MODEL="qwen3.8-27b"))
    assert out[:4] == [16384, 32768, 65536, 122880]
    assert out[4][5] == "131072"
    assert out[5] == [[47, 51, 55], 0.3]


def test_small_profiles_and_budget(tmp_path):
    for m in ("qwen3-8b", "qwen3-4b"):
        out = json.loads(_py("from fw01 import profile as P, arms as A; import json; "
                             "print(json.dumps([P.K16, P.K64, P.BMAX, P.SERVER_ARGS[5], A.TUPLES['P8'][0]]))",
                             FW01_MODEL=m))
        assert out == [4096, 16384, 32768, "40960", [31, 33, 35]]
    b = tmp_path / "budget.json"
    b.write_text(json.dumps({"model": "qwen3-8b", "tight": 6144, "mid": 12288, "wide": 24576, "verify": 32768}))
    out = json.loads(_py("from fw01 import ladder as L; import json; print(json.dumps([L.K16, L.K32, L.K64]))",
                         FW01_MODEL="qwen3-8b", FW01_BUDGET=str(b)))
    assert out == [6144, 12288, 24576]
    sets = _py("from fw01 import profile as P; print('|'.join(P.session_sets()))", FW01_MODEL="qwen3-8b",
               FW01_BUDGET=str(b)).split("|")
    assert "decoding.screen.max_tokens=6144" in sets and "editor.context_tokens=40960" in sets
    # a budget calibrated for another model is refused
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(REPO)!r}); import fw01.profile"],
                       capture_output=True, text=True, env=dict(os.environ, FW01_MODEL="qwen3-4b", FW01_BUDGET=str(b)))
    assert r.returncode != 0


class FakeApi:
    """Minimal sandbox api for the shorten program: 100 screen rows, 20 cut while thinking."""
    def __init__(self):
        self.rows = []
        for i in range(100):
            cut = "thinking" if i < 20 else None
            self.rows.append({"id": f"q{i}", "scores": [1.0] * 4, "lengths": [5000 + 100 * (100 - i)] * 4,
                              "cut": [cut] * 4, "finish": ["length" if cut else "stop"] * 4})
        self.calls = []

    def screen_results(self, filter="all", limit=50, offset=0, ids=None):
        return self.rows[offset:offset + limit]

    def new_lora(self):
        return {"lora": "L0"}

    def output_matrices(self, layer):
        return [{"module": f"layers.{layer}.mlp.down_proj", "kind": "down_proj"},
                {"module": f"layers.{layer}.self_attn.o_proj", "kind": "o_proj"}]

    def acts(self, module, ids, source, sample):
        self.calls.append(("acts", module, tuple(ids)))
        return {"handle": f"h{len(self.calls)}"}

    def direction(self, a, b):
        return {"vector": "d"}

    def unit(self, ref):
        return {"vector": "u"}

    def project_out(self, target, module, u, alpha):
        self.calls.append(("project_out", module, alpha))
        return {"lora": target + "+"}

    def inspect(self, lora):
        return {"top_rel_norm": [{"rel_norm": 0.05}]}


def test_shorten_program_groups():
    sys.path.insert(0, str(REPO))
    from fw01 import arms as A
    ns = {}
    exec(A.shorten_program(0, 1.0), ns)
    api = FakeApi()
    res = ns["main"](api)
    acts = [c for c in api.calls if c[0] == "acts"]
    verbose, concise = set(acts[0][2]), set(acts[1][2])
    assert {f"q{i}" for i in range(20)} <= verbose          # every cut-while-thinking item is verbose
    assert not verbose & concise
    assert all(int(x[1:]) >= 20 for x in concise)            # concise = finished items only
    assert "verbose 64, of them cut 20" not in res["note"]  # 20 cut >= 16: no fill
    assert "of them cut 20" in res["note"]
    assert sum(1 for c in api.calls if c[0] == "project_out") == 2 * len(A.shorten_layers()) * 2


def test_known_answer_pure_release():
    sys.path.insert(0, str(REPO))
    import numpy as np
    from fw01 import lite as LT
    from fw01 import ladder as LD
    rng = np.random.default_rng(0)
    recs = {}
    for i in range(300):
        ss = []
        for j in range(8):
            n = int(rng.lognormal(8.3, 0.5))
            fin = n <= 32768
            ss.append({"j": j, "n_tok": min(n, 32768), "finish": "stop" if fin else "length",
                       "think_end": int(n * .9) if n * .9 <= 32768 else None,
                       "correct": int(rng.random() < .6) if fin else None, "orig": {}, "bf": {}})
        recs[f"q{i}"] = ss
    b0, b1 = LT._block(recs, 0), LT._block(recs, 1)
    cand = LT.pure_release(b1, 4096, 32768)
    ids = sorted(recs)
    t = (LD.matrix(cand, ids, 4096, "strict") - LD.matrix(b0, ids, 4096, "strict")).mean()
    w = (LD.matrix(cand, ids, 16384, "strict") - LD.matrix(b0, ids, 16384, "strict")).mean()
    assert t > 0.05 and abs(w) < t
