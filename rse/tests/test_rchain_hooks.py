"""rse.rchain.hooks (Part B) and the lora_code/rse_bridge.py dispatch: config_checks failures, the access guard
(screen allowed; folds, final role, other roles, sealed hashes refused; code id patterns), the self-check, the system
text (rchain wording in, iter-1 scoring text out), per-generation seeds, allocation names, api.probe registered on the
exploration api only, the mock policy's probe calls. CPU only."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from rse import config as C
from rse.rchain import config as RC
from rse.rchain import hooks as HK


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("RSE_RCHAIN_") or k in ("RSE_I2_MOCK_SKILL", "RSE_MOCK_GUARD_REJECT", "RSI_DATA_VIEW"):
            monkeypatch.delenv(k, raising=False)


def launch_cfg(cp, gp, arm="attr", **over):
    from rse.rchain import sessions as SS
    bind = SS.binding(cp, gp, True)
    exp = gp.experience
    cfg = {"fw01": {"interface": "rp", "sessions_only": True, "screen_ids_file": str(cp.screen_ids)},
           "decoding": {"screen": {"max_tokens": RC.CAP}, "gate": {"max_tokens": RC.CAP}},
           "rse": {"stage": "rchain", "generation": gp.g, "chain_dir": str(cp.root), "mock": True, "arms": [arm],
                   "history_dir": {arm: str(exp / arm)}, "experience": {arm: str(exp / f"{arm}.txt")},
                   "probe_dir": str(gp.probe), "binding": bind}}
    for k, v in over.items():
        cfg[k] = v
    return cfg


@pytest.fixture
def gen(tmp_path, monkeypatch):
    from rse.tests.test_rchain_sessions import make_experience, make_gen
    cp, gp = make_gen(tmp_path, monkeypatch)
    make_experience(cp, gp)
    gp.probe.mkdir(parents=True, exist_ok=True)
    (gp.probe / "ready").write_text("now")
    monkeypatch.setenv("RSI_DATA_VIEW", str(cp.view))
    return cp, gp


# ---------------------------------------------------------------- bridge
def test_bridge_dispatch():
    from lora_code import rse_bridge as B
    from rse import hooks as RH
    assert B.hooks({}) is None and B.hooks(None) is None and B.hooks({"rse": {}}) is None
    assert B.hooks({"rse": {"stage": "history"}}) is RH
    assert B.hooks({"rse": {"stage": "main", "arms": ["attr"]}}) is RH
    assert B.hooks({"rse": {"stage": "rchain"}}) is HK


def test_config_additions():
    assert C.cand_name("rchain", "attr", 3) == "CA_t03" and C.cand_name("rchain", "raw-native", 0) == "CR_t00"
    assert C.random_name("CA_t03") == "CAR_t03" and C.random_name("CR_t07") == "CRR_t07"
    assert C.RANDOM_ARM["CA"] == "random-attr" and C.RANDOM_ARM["CR"] == "random-raw"
    assert C.EDITOR_SEED_OFFSET["rchain"] == 600000 and C.BINDING_KEYS["rchain"] == ("run_lock", "guard_calibration")
    # iter-1 entries unchanged
    assert C.cand_name("main", "attr", 1) == "AT_t01" and C.random_name("AT_t01") == "RA_t01"
    assert C.EDITOR_SEED_OFFSET["main"] == 200000


# ---------------------------------------------------------------- config checks
def test_config_checks_pass_and_failures(gen, monkeypatch):
    cp, gp = gen
    cfg = launch_cfg(cp, gp)
    assert HK.config_checks(cfg) == []

    def probs(c):
        return " | ".join(HK.config_checks(c))
    c = launch_cfg(cp, gp)
    c["decoding"]["gate"]["max_tokens"] = 65536
    assert "decoding.gate.max_tokens 32768" in probs(c)
    c = launch_cfg(cp, gp, fw01={"interface": "rp", "screen_ids_file": str(cp.screen_ids)})
    assert "sessions_only" in probs(c)
    c = launch_cfg(cp, gp)
    c["rse"]["arms"] = ["raw-native"]
    assert "generation's experience arm" in probs(c)
    c = launch_cfg(cp, gp)
    c["rse"]["arms"] = ["attr", "raw-native"]
    assert "exactly one" in probs(c)
    c = launch_cfg(cp, gp)
    c["rse"]["binding"]["gen_core_sha"] = "0" * 16
    assert "rse.binding.gen_core_sha" in probs(c)
    c = launch_cfg(cp, gp)
    del c["rse"]["binding"]["guard_calibration"]
    assert "rse.binding.guard_calibration missing" in probs(c)
    c = launch_cfg(cp, gp)
    c["rse"]["mock"] = False
    assert "rchain locks" in probs(c)
    c = launch_cfg(cp, gp)
    c["fw01"]["screen_ids_file"] = str(C.ROLES_DIR / "S.json")
    assert "fw01.screen_ids_file" in probs(c)
    monkeypatch.delenv("RSI_DATA_VIEW")
    assert "RSI_DATA_VIEW is not set" in probs(launch_cfg(cp, gp))
    monkeypatch.setenv("RSI_DATA_VIEW", str(cp.root / "nope"))
    assert "RSI_DATA_VIEW" in probs(launch_cfg(cp, gp))
    monkeypatch.setenv("RSI_DATA_VIEW", str(cp.view))
    (gp.probe / "ready").unlink()
    # parallel warm-up (item 12a): a started but not yet ready service passes (the barrier waits); never started fails
    assert "was not started" in probs(launch_cfg(cp, gp))
    (gp.probe / "service.pid").write_text('{"pid": 1}')
    assert "probe service" not in probs(launch_cfg(cp, gp))
    (gp.probe / "service.pid").unlink()
    (gp.probe / "ready").write_text("now")
    c = launch_cfg(cp, gp)
    c["rse"]["probe_dir"] = str(cp.root)
    assert "probe_dir" in probs(c)
    # experience edited after inputs.json
    t = gp.experience / "attr.txt"
    t.write_text(t.read_text() + "\nextra\n")
    assert "changed after" in probs(launch_cfg(cp, gp))
    c = launch_cfg(cp, gp)
    c["rse"]["generation"] = 0
    assert "generation" in probs(c)


# ---------------------------------------------------------------- guard
def test_guard_math(gen):
    from rse.rchain import roles as RR
    cp, gp = gen
    cfg = launch_cfg(cp, gp)
    g = HK.guard_for(cfg)
    screen = json.loads(cp.screen_ids.read_text())
    assert all(g.role_of(i) is None for i in screen)                       # the screen is allowed
    assert g.role_of(RR.fold("math", 1)["ids"][0]) == "fold:G_1"
    assert g.role_of(RR.fold("math", 5)["ids"][-1]) == "fold:G_5"
    assert g.role_of(RR.final("math")["ids"][0]) in ("E_b", "final")
    man = json.loads(C.MANIFEST.read_text())
    defective = sorted(set(man["roles"]["E_a"]) - set(screen))
    assert defective and g.role_of(defective[0]) == "E_a"                  # E_a's defective items stay forbidden
    assert g.role_of(man["roles"]["S"][0]) == "S_v1" and g.role_of(man["roles"]["P"][0]) == "P"
    i2 = json.loads((C.DATA / "sets_i2.json").read_text())
    assert g.role_of(i2["ids"][0]) in ("Hc_pool",) or g.role_of(i2["ids"][0]).startswith("fold:")
    mem = HK.sealed_membership(g, "math")
    assert mem["ok"] and mem["n_hashes"] == 1000
    fid = RR.fold("math", 2)["ids"][0]
    assert g.scan(f"look at {fid.split('/', 1)[1]} please") == ["fold:G_2"]
    with pytest.raises(PermissionError):
        g.check_ids([screen[0], fid], "acts")
    g.check_ids(screen[:3], "acts")


def test_guard_code_patterns():
    g = HK.RchainGuard.from_ids({"fold:G_1": ["taco/codeforces/123456"], "L_E": ["lcb/1873_A"]})
    g = HK.RchainGuard(g.by_hash and {"fold:G_1": {HK._h("taco/codeforces/123456")}, "L_E": {HK._h("lcb/1873_A")}},
                       patterns=(HK.TACO_ID, HK.LCB_ID))
    assert g.scan("problem taco/codeforces/123456 is hard") == ["fold:G_1"]
    assert g.scan({"x": "see lcb/1873_A"}) == ["L_E"]
    assert g.scan("taco/codeforces/999 and lcb/1899_B") == []
    plain = HK.RchainGuard({"L_E": {HK._h("lcb/1873_A")}})
    assert plain.scan("see lcb/1873_A") == []                             # math guard: UUIDs only


class _GuardWS:
    """A workspace with one id tool (train_example) and a store, for rse.guard.selfcheck."""

    def __init__(self, allowed):
        self.allowed = set(allowed)

        class _St:
            def modules(self):
                return ["layers.0.mlp.down_proj"]
        self.store = _St()

    def t_train_example(self, id):  # noqa: A002
        if id not in self.allowed:
            raise PermissionError("not one of the training items")
        return {"id": id}


def test_guard_selfcheck(gen, monkeypatch, tmp_path):
    from rse import items as IT
    from rse.guard import install_workspace_guard
    monkeypatch.setattr(IT, "canary_path", lambda d=None: tmp_path / "no_canary.txt")   # mock: isolation skipped
    cp, gp = gen
    cfg = launch_cfg(cp, gp)
    g = HK.guard_for(cfg)
    screen = json.loads(cp.screen_ids.read_text())
    ws = _GuardWS(screen)
    install_workspace_guard(ws, g)
    gd = gp.root / "gd"
    gd.mkdir()
    rep = HK.guard_selfcheck(ws, {}, g, gd, cfg)
    assert rep["pass"] and rep["positive_control"]["ok"] and rep["sealed_hash_membership"]["ok"]
    roles = {r["role"] for r in rep["rows"]}
    assert roles == {"fold:G_1", "final", "synthetic"}
    assert json.loads((gd / "rse_guard_check.json").read_text())["pass"]
    assert rep["isolation"]["pass"] is None and "mock" in rep["isolation"]["skipped"]
    cfg_real = json.loads(json.dumps(cfg))
    cfg_real["rse"]["mock"] = False
    with pytest.raises(RuntimeError, match="canary"):                        # a real launch needs the canary
        HK.guard_selfcheck(ws, {}, g, gd, cfg_real)


# ---------------------------------------------------------------- prompts
def _sysmsg(cfg):
    from rsicore.config import stage_decoding

    from lora_code.fw01_hooks import RP_BUDGET, RP_SCORING, RP_WHO
    gd = stage_decoding(cfg, "gate") or {}
    return ("You are " + RP_WHO + ".\n\n" + RP_BUDGET.format(unit="program") + "\n\n" +
            RP_SCORING.format(n=int(gd.get("n") or 1), max_tokens=int(gd.get("max_tokens") or 16384)) + "\n\nTools: ...")


def test_system_text(gen):
    from lora_code.fw01_hooks import RP_SCORING
    from rse import hooks as RH
    cp, gp = gen
    cfg = launch_cfg(cp, gp)
    txt = HK.system_for(_sysmsg(cfg), cfg, "attr")
    for s in ("api.probe(lora)", "48 of your screen problems", "300 fresh held-out problems", "merged into the weights",
              "the merged model writes the next generation", "80% lower bound", "90% lower bound", "-3 points",
              "32,768", "truncated answer is a failure", "CONSTRUCTION_NOTE", "## The probe tool",
              "## Objective", "best three are gated", "generation 1"):
        assert s in txt, s
    assert RH.RSE_SCORING.split(":", 1)[1][:80] not in txt                 # the iter-1 scoring text is gone
    assert "no candidate is kept" not in txt and RP_SCORING[:60] not in txt
    assert "the best-screened usable candidate is kept" not in txt
    assert "no score of any candidate during your session" not in txt
    with pytest.raises(ValueError):
        HK.rewrite_system("unrelated prompt", cfg)


def test_seeds_and_allocation(gen, tmp_path):
    cp, gp = gen
    cfg = launch_cfg(cp, gp)
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["rse"]["generation"] = 2
    s1 = {HK.editor_seed(cfg, 42, th) for th in range(8)}
    s2 = {HK.editor_seed(cfg2, 42, th) for th in range(8)}
    assert not (s1 & s2) and HK.editor_seed(cfg, 42, 3) == 42 + 600000 + 1000 + 3
    assign = HK.assign_arms(cfg, 8, 4)
    assert assign == {th: "attr" for th in range(8)}
    a = HK.write_allocation(tmp_path / "gd", cfg, assign, 42)
    assert a["threads"]["3"]["name"] == "CA_t03" and a["threads"]["3"]["random_partner"] == "CAR_t03"
    assert a["pairs"] == {f"CA_t{k:02d}": f"CAR_t{k:02d}" for k in range(8)}
    assert a["iteration"] == "rchain" and a["generation"] == 1
    from rse import collect as CL
    assert CL.allocation(tmp_path)["sha256"] == a["sha256"] if (tmp_path / "gen_00").exists() else True
    HK.write_allocation(tmp_path / "gd", cfg, assign, 42)                  # a resume reproduces it
    with pytest.raises(RuntimeError):
        HK.write_allocation(tmp_path / "gd", cfg2, assign, 42)
    raw = json.loads(json.dumps(cfg))
    raw["rse"]["arms"] = ["raw-native"]
    b = HK.allocation(raw, HK.assign_arms(raw, 8, 4), 42)
    assert b["threads"]["0"]["name"] == "CR_t00" and b["pairs"]["CR_t00"] == "CRR_t00"


# ---------------------------------------------------------------- tools
class _ToolWS:
    """Just enough of a lora_code Workspace for chat_tools_for's factory."""

    def __init__(self, cfg):
        from rsicore.sandbox import ToolAPI
        self.mode, self.cfg, self.tc = "scratch", cfg, {}
        self.api = ToolAPI({})                      # the final program api: must stay without probe
        self.api.register("new_lora", lambda: {"lora": "L1"}, doc="new_lora()")
        self.made = []
        self.mock = True
        self._lock = threading.RLock()
        self._local = threading.local()

    def explore_api(self, tag, gpu_tools=False, gpu_seconds=300.0, persistent=False):
        from rsicore.sandbox import ToolAPI
        api = ToolAPI({})
        api.register("new_lora", lambda: {"lora": "L1"}, doc="new_lora()")
        self.made.append(api)
        return (api, lambda: None, lambda t=None: None) if persistent else (api, lambda: None)

    def begin_attempt(self, cid):
        pass


def test_probe_tool_registered_on_exploration_api_only(gen, monkeypatch):
    cp, gp = gen
    cfg = launch_cfg(cp, gp)
    cfg["editor"] = {"tool_rounds": 30, "explore": {"gpu_tools": True, "gpu_seconds": 300, "timeout_s": 2700}}
    ws = _ToolWS(cfg)
    g = HK.guard_for(cfg)
    ct = HK.chat_tools_for(ws, cfg, "attr", g, default_tools=object())
    api, *_ = ct.inner.factory("g00_t03_s0~x01_0", {"cid": "g00_t03_s0"})
    assert "probe" in api.names() and "probe" not in ws.api.names()
    assert "api.probe(lora)" in ct.inner.run_python_doc
    assert HK.chat_tools_for(ws, cfg, "attr", g, default_tools=None) is None
    api2 = ws.explore_api("x")[0]
    assert HK.register_probe(api2, ws, cfg, "no-thread-here", None) is None and "probe" not in api2.names()


def test_mock_policy_probes():
    def policy(messages):
        return "```python\ndef main(api):\n    return {'lora': api.new_lora()['lora']}\n```"
    for th in (0, 1, 3, 4, 7):
        w = HK.mock_policy(policy, th, "attr")
        outs = [w([{"role": "user", "content": "go"}]) for _ in range(6)]
        calls = [o for o in outs if isinstance(o, dict)]
        n_probe = sum(1 for o in calls if "api.probe" in o["tool_calls"][0]["arguments"]["code"])
        assert n_probe == th % 4, (th, n_probe)
        progs = [o for o in outs if isinstance(o, str) and "def main" in o]
        assert progs
        if n_probe:
            last = [o for o in calls if "api.probe" in o["tool_calls"][0]["arguments"]["code"]][-1]
            assert "lo = base if True" in last["tool_calls"][0]["arguments"]["code"]
    assert HK.mock_policy(None, 1, "attr") is None


def test_write_session_and_adopt(gen, tmp_path):
    cp, gp = gen
    cfg = launch_cfg(cp, gp)
    gd = tmp_path / "gd2"
    gd.mkdir()
    HK.write_session(gd, cfg, {0: "attr", 1: "attr"}, {0: 5, 1: 6}, {0: 0, 1: 1})
    rec = json.loads((gd / "rse_session.json").read_text())
    assert rec["stage"] == "rchain" and rec["generation"] == 1 and rec["threads"]["1"] == {"arm": "attr", "seed": 6,
                                                                                         "replica": 1}
    assert HK.adopt_baseline(object()) is False
    assert Path(rec["probe_dir"]) == gp.probe
