"""b32 command line (rse/b32/cli.py): every command of every importable module is registered, a module that cannot
be imported is skipped (its commands absent, the rest working), --domain comes from $RSE_B32_DOMAIN, a SystemExit
with a message becomes exit 1, and `python3 -I rse/b32/cli.py` runs from the script path."""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from rse.b32 import cli  # noqa: E402

COMMANDS = {
    "health": {"plan", "check-items", "prepare", "guard", "health", "health-report", "health-gate",
               "health-gate-override", "headroom-freeze", "health-state", "estimate-health"},
    "build": {"s-extra", "build", "build-state", "estimate-build", "estimate-s-extra"},
    "evaluate": {"eval", "solved", "followup", "estimate-eval", "estimate-solved", "estimate-followup"},
    "gate": {"gate", "report", "followup-report", "gate-state"},
    "calibrate": {"calibrate"},
}


def _choices(ap) -> dict:
    act = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    return act.choices


def _importable(m: str) -> bool:
    try:
        importlib.import_module(f"rse.b32.{m}")
        return True
    except ImportError:
        return False


def test_every_command_of_every_importable_module_is_registered(monkeypatch):
    monkeypatch.setenv("RSE_B32_DOMAIN", "code")
    ch = set(_choices(cli.build_parser()))
    assert _importable("build") and COMMANDS["build"] <= ch
    for m, cmds in COMMANDS.items():
        if _importable(m):
            assert cmds <= ch, (m, sorted(cmds - ch))
            assert m not in cli.SKIPPED
        else:
            assert m in cli.SKIPPED and not cmds & ch
    assert set(cli.MODULES) == set(COMMANDS)


def test_missing_module_is_tolerated(monkeypatch, capsys):
    real = importlib.import_module

    def fake(name, *a, **kw):
        if name in ("rse.b32.evaluate", "rse.b32.calibrate"):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real(name, *a, **kw)
    monkeypatch.setattr(cli.importlib, "import_module", fake)
    monkeypatch.setenv("RSE_B32_DOMAIN", "math")
    ch = set(_choices(cli.build_parser()))
    assert not ch & (COMMANDS["evaluate"] | COMMANDS["calibrate"]) and COMMANDS["build"] <= ch
    assert set(cli.SKIPPED) == {"evaluate", "calibrate"}
    assert "rse.b32.evaluate not importable" in capsys.readouterr().err


def test_domain_from_env_and_required_without_it(monkeypatch, tmp_path):
    monkeypatch.setenv("RSE_B32_DOMAIN", "math")
    a = cli.build_parser().parse_args(["build-state", "--run-dir", str(tmp_path)])
    assert a.domain == "math" and a.run_dir == str(tmp_path) and not a.mock
    a = cli.build_parser().parse_args(["build", "--run-dir", str(tmp_path), "--domain", "code", "--gpus", "0,1",
                                       "--ids-file", "f.json", "--mock"])
    assert a.domain == "code" and a.gpus == "0,1" and a.ids_file == "f.json" and a.mock
    a = cli.build_parser().parse_args(["s-extra", "--run-dir", "r"])
    assert a.samples == 4
    monkeypatch.delenv("RSE_B32_DOMAIN")
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["build", "--run-dir", str(tmp_path)])
    monkeypatch.setenv("RSE_B32_DOMAIN", "chess")
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["build", "--run-dir", str(tmp_path)])


def test_main_exit_codes(monkeypatch, tmp_path, capsys):
    from rse.b32 import build as BB

    def refuse(a):
        raise SystemExit("rse.b32: refused for a test")
    monkeypatch.setattr(BB, "cmd_build_state", refuse)
    assert cli.main(["build-state", "--domain", "code", "--run-dir", str(tmp_path)]) == 1
    assert "refused for a test" in capsys.readouterr().err
    monkeypatch.setattr(BB, "cmd_build_state", lambda a: 2)
    assert cli.main(["build-state", "--domain", "code", "--run-dir", str(tmp_path)]) == 2

    def code5(a):
        raise SystemExit(5)
    monkeypatch.setattr(BB, "cmd_build_state", code5)
    with pytest.raises(SystemExit) as e:
        cli.main(["build-state", "--domain", "code", "--run-dir", str(tmp_path)])
    assert e.value.code == 5


def test_estimate_build_prints_the_estimate_line(tmp_path, capsys):
    assert cli.main(["estimate-build", "--domain", "math", "--run-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.startswith("[b32] estimated cost of build: ? GPU-h")


def test_script_path_invocation():
    r = subprocess.run([sys.executable, "-I", str(REPO / "rse" / "b32" / "cli.py"), "--help"], capture_output=True,
                       text=True, timeout=120, cwd=str(REPO / "rse" / "b32"))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "build-state" in r.stdout and "s-extra" in r.stdout


# ---------------------------------------------------------------- scripts (audit b32 #1, #6, #7, #8)
SCRIPTS = REPO / "scripts" / "rse"
FAKE_COMMON = r'''
OUT="$TEST_OUT"; mkdir -p "$OUT/logs" "$OUT/done"
B32=(bash "$FAKE_B32"); BARGS=(--domain stub)
require_done() { :; }
step() { shift; "$@"; }
timed() { shift; "$@"; }
gpu_point() { if [ "${RSE_DRY_RUN:-0}" = 1 ]; then echo "DRY_STOP $1"; exit 0; fi; }
lcb_gpu_preflight() { echo "PREFLIGHT $1"; }
'''
FAKE_B32 = r'''case "$1" in
  build-state) [ "${FAKE_BUILD_STATE_RC:-0}" = 0 ] || exit "$FAKE_BUILD_STATE_RC"; echo candidates ;;
  estimate-*) echo "ESTIMATE $1" ;;
  *) echo "RUN $1" ;;
esac
'''


def _script_tree(tmp_path, name):
    """The real script `name` next to a stub b32_common.sh (the stage logic only: which preflight / estimate runs)."""
    d = tmp_path / "scripts"
    d.mkdir(exist_ok=True)
    (d / name).write_text((SCRIPTS / name).read_text())
    (d / "b32_common.sh").write_text(FAKE_COMMON)
    (d / "fake_b32.sh").write_text(FAKE_B32)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return d, out


def _run(d, out, name, **env):
    e = {"PATH": "/usr/bin:/bin", "HOME": str(d), "TEST_OUT": str(out), "FAKE_B32": str(d / "fake_b32.sh")}
    e.update(env)
    return subprocess.run(["bash", str(d / name)], env=e, capture_output=True, text=True, timeout=60)


def test_b32_03_eval_skips_preflight_on_empty_V(tmp_path):
    """Audit b32 #6: solved/empty.json (V empty) counts as a finished solved stage when deciding on the preflight."""
    d, out = _script_tree(tmp_path, "b32_03_eval.sh")
    (out / "eval").mkdir()
    (out / "eval" / "score_complete.json").write_text("{}")
    r = _run(d, out, "b32_03_eval.sh")
    assert r.returncode == 0 and "PREFLIGHT the evaluation" in r.stdout, r.stderr      # solved not finished
    (out / "solved").mkdir()
    (out / "solved" / "empty.json").write_text("{}")
    r = _run(d, out, "b32_03_eval.sh")
    assert r.returncode == 0 and "PREFLIGHT" not in r.stdout and "GPU preflight skipped" in r.stdout, r.stderr
    (out / "solved" / "empty.json").unlink()
    (out / "solved" / "score_complete.json").write_text("{}")
    assert "PREFLIGHT" not in _run(d, out, "b32_03_eval.sh").stdout


def test_b32_02_build_estimate_before_dry_stop_and_complete_build_skips_preflight(tmp_path):
    """Audit b32 #8: RSE_DRY_RUN=1 RSE_B32_S_EXTRA=1 prints the build estimate before stopping; a complete (verified)
    build skips both GPU preflights."""
    d, out = _script_tree(tmp_path, "b32_02_build.sh")
    r = _run(d, out, "b32_02_build.sh", RSE_DRY_RUN="1", RSE_B32_S_EXTRA="1")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert "ESTIMATE estimate-s-extra" in lines and "ESTIMATE estimate-build" in lines
    assert lines.index("ESTIMATE estimate-build") < lines.index("DRY_STOP the extra S sampling")
    assert "PREFLIGHT the extra S sampling" in lines                    # nothing built yet: preflight runs
    r = _run(d, out, "b32_02_build.sh")
    assert r.returncode == 0 and "PREFLIGHT the candidate builds" in r.stdout and "RUN build" in r.stdout, r.stderr
    (out / "build").mkdir()
    (out / "build" / "candidates.json").write_text("{}")
    r = _run(d, out, "b32_02_build.sh", RSE_B32_S_EXTRA="1")
    assert r.returncode == 0 and "PREFLIGHT" not in r.stdout and "GPU preflight skipped" in r.stdout, r.stderr
    r = _run(d, out, "b32_02_build.sh", FAKE_BUILD_STATE_RC="1")      # present but not verifying: preflight runs
    assert "PREFLIGHT the candidate builds" in r.stdout


def _common_tree(tmp_path, split_rc=1):
    """scripts/rse/{b32_common.sh, lcb_common.sh} (real) over a stub i2_common.sh and a fake python that logs its
    arguments (the LCB split verification fails with split_rc)."""
    root = tmp_path / "root"
    d = root / "scripts" / "rse"
    d.mkdir(parents=True)
    for n in ("b32_common.sh", "lcb_common.sh"):
        (d / n).write_text((SCRIPTS / n).read_text())
    (d / "i2_common.sh").write_text('OUT="$RSE_I2_OUT"; mkdir -p "$OUT/logs" "$OUT/done"; PY="$FAKE_PY"; MFLAG=()\n'
                                    'GPUS="$RSE_GPUS"; step() { shift; "$@" > /dev/null 2>&1; }\n')
    log = tmp_path / "py.log"
    fake = tmp_path / "fake_py.sh"
    fake.write_text(f'#!/bin/sh\necho "$*" >> {log}\ncase "$*" in *"split --verify"*) exit {split_rc};; esac\nexit 0\n')
    fake.chmod(0o755)
    (d / "probe.sh").write_text('source "$(dirname "$0")/b32_common.sh"\necho COMMON_OK\n')
    (d / "probe_lcb.sh").write_text('source "$(dirname "$0")/lcb_common.sh"\necho LCB_OK\n')
    return d, log, fake


def _run_common(d, fake, probe, **env):
    e = {"PATH": "/usr/bin:/bin", "HOME": str(d), "FAKE_PY": str(fake), "RSE_B32_OUT": str(d / "out")}
    e.update(env)
    return subprocess.run(["bash", str(d / probe)], env=e, capture_output=True, text=True, timeout=60)


def test_math_run_not_coupled_to_lcb_checks(tmp_path):
    """Audit b32 #7: a real math run neither warns about RSE_LCB_GRADE_PROCS nor verifies the LCB split; a code run
    and the lcb scripts (lcb_common.sh alone) still do both."""
    d, log, fake = _common_tree(tmp_path)
    r = _run_common(d, fake, "probe.sh", RSE_B32_DOMAIN="math")
    assert r.returncode == 0 and "COMMON_OK" in r.stdout, r.stdout + r.stderr
    assert "RSE_LCB_GRADE_PROCS" not in r.stderr and "split --verify" not in log.read_text()
    assert "fw01/grader_check.py" in log.read_text()                    # math's own grader preflight still runs
    r = _run_common(d, fake, "probe.sh", RSE_B32_DOMAIN="code")
    assert r.returncode == 3 and "RSE_LCB_GRADE_PROCS is not set" in r.stderr and "sets_lcb.json does not verify" in r.stderr
    r = _run_common(d, fake, "probe_lcb.sh", RSE_LCB_OUT=str(d / "lcb_out"))
    assert r.returncode == 3 and "RSE_LCB_GRADE_PROCS is not set" in r.stderr and "sets_lcb.json does not verify" in r.stderr
    d2, log2, fake2 = _common_tree(tmp_path / "ok", split_rc=0)
    r = _run_common(d2, fake2, "probe_lcb.sh", RSE_LCB_OUT=str(d2 / "lcb_out"), RSE_LCB_GRADE_PROCS="24")
    assert r.returncode == 0 and "LCB_OK" in r.stdout and "split --verify" in log2.read_text(), r.stderr


def test_b32_00_prepare_resolves_the_taco_manifest_through_config():
    """Audit b32 #8: the T_S manifest path comes from rse.taco.config.MANIFEST, not a hardcoded path."""
    code = [ln for ln in (SCRIPTS / "b32_00_prepare.sh").read_text().splitlines() if not ln.lstrip().startswith("#")]
    body = "\n".join(code)
    assert "print(T.MANIFEST)" in body and '[ -f "$_taco_manifest" ]' in body
    assert "[ -f rse/data/sets_taco.json ]" not in body


def test_manual_commands_use_the_gpu_venv_python():
    """Audit b32 #1: every printed / documented manual rse/b32 command uses ${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python}
    -I (a bare `python -I` / `python3 -I` is not the run's interpreter)."""
    import re
    files = [SCRIPTS / "RUNBOOK_b32.md", *sorted(SCRIPTS.glob("b32_*.sh")), *sorted((REPO / "rse" / "b32").glob("*.py"))]
    bad = [(f.name, m.group(0)) for f in files for m in re.finditer(r"(?<![\w}/])python3? -I rse/b32/\S+",
                                                                   f.read_text())]
    assert not bad, bad
    from rse.b32 import health as H
    assert "${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py health-gate-override" in Path(H.__file__).read_text()
    assert "\\${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py" in (SCRIPTS / "b32_01_health.sh").read_text()
