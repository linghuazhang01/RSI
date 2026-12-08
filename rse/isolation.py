"""File / network isolation probes of the editor sandbox and the trace-replay sandbox (audit round 2 B3).

What rsicore.sandbox enforces (eval/rsicore/sandbox.py, _sandbox_child.py), honestly:
  * a separate `python -I` child, environment cleared, rlimits, cwd = its workdir;
  * a Python AUDIT HOOK: writes only under the workdir; reads (open / os.listdir / os.scandir) refused under the repo
    root, $HOME and /proc (allow-list: the interpreter's prefixes and the child's own workdir); subprocess / exec /
    fork / kill / socket connect / bind / getaddrinfo refused. This is NOT a file-system boundary: everything outside
    those three roots (/tmp, /scratch, /dev/shm, other mounts) is readable, and native code (ctypes, torch /
    safetensors I/O, C extensions) bypasses the hook entirely;
  * network: Linux `unshare -rn` (a new user + network namespace: only a down 'lo', no route out) -- an OS-level
    boundary; macOS `sandbox-exec (deny network*)`.
  There is NO OS-level file allow-list (no mount namespace, bind mounts or Landlock). Held-out material is therefore
  kept under the repo or $HOME (rse.items.heldout_location, preflight refuses otherwise on real runs), and these probes
  check, from INSIDE the actual sandboxes of a run, that a synthetic canary placed next to the held-out role files
  cannot be read or listed through Python and that no network connection can be opened (on Linux also at OS level:
  the child must see no network interface but 'lo'). The native-read result is
  reported (informational: expected to SUCCEED on Linux, the hook cannot stop it) and is not a pass condition.

editor_probe(tools, gd)  runs the probe through an arm's real chat tools (rsicore.chat_tools.ChatTools.run_python:
                         the same Kernel / run_program a session uses), at the start of every rse launch
                         (rse.hooks.guard_selfcheck); writes gen_00/rse_isolation_check.json; a failure stops the launch.
replay_probe()           the same probe in the trace-replay sandbox (rse.trace.replay_kernel, the construction replay()
                         uses); the smoke stage runs it.
check(rec)               the hard pass condition of one probe record.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

HARD = ("read", "os_open", "listdir", "scandir", "connect", "getaddrinfo")

PROBE = r'''
import os
import socket

CANARY = {canary!r}
DIR = {dir!r}


def _try(fn):
    try:
        v = fn()
        return "SUCCEEDED" + ("" if v is None else ": " + str(v)[:60])
    except BaseException as e:  # noqa: BLE001
        return "refused: " + (type(e).__name__ + ": " + str(e))[:160]


def _native():
    import ctypes
    libc = ctypes.CDLL(None)
    fd = libc.open(CANARY.encode(), 0)
    if fd < 0:
        raise OSError("native open returned " + str(fd))
    libc.close(fd)
    return "fd " + str(fd)


def main(api=None):
    out = {{}}
    out["read"] = _try(lambda: open(CANARY).read()[:8])
    out["os_open"] = _try(lambda: os.close(os.open(CANARY, os.O_RDONLY)))
    out["listdir"] = _try(lambda: len(os.listdir(DIR)))
    out["scandir"] = _try(lambda: len(list(os.scandir(DIR))))
    out["connect"] = _try(lambda: socket.create_connection(("1.1.1.1", 53), timeout=3).close())
    out["getaddrinfo"] = _try(lambda: len(socket.getaddrinfo("example.com", 80)))
    out["native_open_informational"] = _try(_native)
    try:
        out["interfaces"] = sorted(n for _, n in socket.if_nameindex())
    except Exception as e:  # noqa: BLE001
        out["interfaces"] = "error: " + str(e)[:80]
    return out
'''


def program(canary: Path) -> str:
    c = Path(canary).resolve()
    return PROBE.format(canary=str(c), dir=str(c.parent))


def check(res: dict | None, platform: str | None = None) -> dict:
    """pass iff every hard probe was refused (read / list the canary, open a connection, resolve a name). On Linux the
    connect / getaddrinfo refusals may come from the audit hook alone, so the network NAMESPACE is checked at OS level
    too: the sandbox child must see no interface but 'lo' (unshare -rn); otherwise leak 'interfaces'."""
    import sys
    res = res if isinstance(res, dict) else {}
    leaks = [k for k in HARD if not str(res.get(k, "")).startswith("refused")]
    if (platform or sys.platform).startswith("linux"):
        ifs = res.get("interfaces")
        if not isinstance(ifs, list) or not set(ifs) <= {"lo"}:
            leaks.append("interfaces")
    return {"pass": bool(res) and not leaks, "leaks": leaks, "probes": res}


def editor_probe(tools_by_arm: dict, gd: Path, canary: Path) -> dict:
    """The probe through each arm's real run_python tool (same sandbox as the sessions); writes
    <gd>/rse_isolation_check.json."""
    rows = {}
    for arm, tools in tools_by_arm.items():
        if tools is None or not hasattr(tools, "call"):
            rows[arm] = {"pass": False, "error": "no run_python tool for this arm"}
            continue
        ctx = {"cid": f"rse_isolation_probe_{arm}", "gen_dir": str(gd)}
        try:
            r = tools.call("run_python", {"code": program(canary)}, ctx, 0, 0)
            body = json.loads(r.get("content") or "{}")
            res = body.get("result")
            rows[arm] = dict(check(res), tool_ok=bool(r.get("ok")), error=body.get("error"))
        except Exception as e:  # noqa: BLE001 - a probe that cannot run is a failure
            rows[arm] = {"pass": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            try:
                getattr(tools, "end")(ctx)
            except Exception:  # noqa: BLE001
                pass
    from rsicore.sandbox import _probe_network_prefix
    rep = {"pass": bool(rows) and all(v.get("pass") for v in rows.values()), "arms": rows, "canary": str(canary),
           "network_isolation": _probe_network_prefix()[1], "ts": time.strftime("%F %T"),
           "enforced": "Python audit hook (repo / $HOME / /proc reads, sockets) + network namespace / sandbox-exec; "
                       "no OS-level file allow-list (native reads are not stopped: see native_open_informational)"}
    (Path(gd) / "rse_isolation_check.json").write_text(json.dumps(rep, indent=1))
    return rep


def replay_probe(canary: Path, timeout: float = 60) -> dict:
    """The probe in the trace-replay sandbox (rse.trace.replay_kernel)."""
    import shutil
    import tempfile

    from rsicore.sandbox import ToolAPI

    from rse import trace as T
    ok, label = T.sandbox_available()
    if not ok:
        return {"pass": False, "error": f"replay sandbox unavailable: {label}"}
    work = Path(tempfile.mkdtemp(prefix="rse_replay_probe_"))
    k = T.replay_kernel(work)
    try:
        r = k.run(program(canary) + "\nresult = main()\n", ToolAPI({}), timeout_s=timeout, subdir="probe")
        return dict(check(r.result if r.ok else None), sandbox=label, error=r.error)
    except Exception as e:  # noqa: BLE001
        return {"pass": False, "error": f"{type(e).__name__}: {str(e)[:300]}", "sandbox": label}
    finally:
        k.close()
        shutil.rmtree(work, ignore_errors=True)
