"""Access isolation of the editor (plan §1.4, §2.1 check 2; decisions 2d).

The editor may see / train on S only. Every editor tool that takes problem ids (train_example, acts, screen_results,
screen_output, train_loss, compare, ...) and the chat tools read_record / search_history must be unable to return
E_a / E_b / P / sealed items or per-item results on them.

Layers (defence in depth; Paper B's own whitelist -- Workspace.train.check / screen records = S -- stays the first):
1. AccessGuard: the forbidden ids as per-id SHA-256 hashes from the manifest (the sealed list itself is never loaded).
   check_ids() refuses any forbidden id; scan() finds forbidden ids in any text (ids are 'dapo/<uuid>': every uuid in
   the text is hashed in both forms).
2. install_workspace_guard(ws, guard): every Workspace tool t_<name> with an id / ids parameter is wrapped (ids checked
   before the call, the result scanned after it), on the program api (re-registered) and for every later explore api.
3. GuardedChatTools: read_record / search_history / run_python arguments are scanned before the call and every
   result after it; a hit returns a refusal instead of the content.
4. The history / ledger directories the editor can read are written without problem ids (rse.history) and scanned.

selfcheck() calls each tool with forbidden ids (E_a, E_b, P, sealed probes) and asserts refusal, plus one permitted S
id as a positive control; the session launch runs it before any proposal and writes gen_00/rse_guard_check.json.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import re
from pathlib import Path

UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
ID_PARAMS = ("id", "ids", "item", "items", "item_id", "item_ids")
REFUSAL = "rse access guard: refused"


def _h(s: str) -> str:
    return hashlib.sha256(str(s).encode()).hexdigest()


class AccessGuard:
    def __init__(self, forbidden: dict[str, set[str]], prefix: str = "dapo/"):
        """forbidden = {role: set of sha256(id)}."""
        self.by_hash = {}
        for role, hs in forbidden.items():
            for h in hs:
                self.by_hash[h] = role
        self.prefix = prefix
        self.refusals = 0

    @classmethod
    def from_manifest(cls, manifest: Path | None = None) -> "AccessGuard":
        from rse import config as C
        m = json.loads(Path(manifest or C.MANIFEST).read_text())
        return cls({r: set(v) for r, v in m["forbidden_id_sha256"].items()})

    @classmethod
    def from_ids(cls, roles: dict[str, list[str]]) -> "AccessGuard":
        return cls({r: {_h(i) for i in ids} for r, ids in roles.items()})

    def role_of(self, i) -> str | None:
        s = str(i).strip()
        for cand in (s, self.prefix + s if not s.startswith(self.prefix) else s):
            r = self.by_hash.get(_h(cand))
            if r:
                return r
        return None

    def check_ids(self, ids, tool: str = "?") -> None:
        if ids is None:
            return
        vals = [ids] if isinstance(ids, (str, int)) else list(ids)
        hits = sorted({self.role_of(v) for v in vals if self.role_of(v)})
        if hits:
            self.refusals += 1
            raise PermissionError(f"{REFUSAL} {tool}: id(s) of held-out set(s) {hits} are not available to the editor "
                                  "(only the training items of api.train_ids())")

    def scan(self, text) -> list[str]:
        """Roles of every forbidden id found in `text` (any object: dumped to JSON)."""
        if not isinstance(text, str):
            try:
                text = json.dumps(text, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                text = str(text)
        roles = set()
        for u in set(UUID.findall(text)):
            r = self.role_of(u) or self.role_of(u.lower())
            if r:
                roles.add(r)
        return sorted(roles)

    def check_text(self, text, where: str = "?") -> None:
        hits = self.scan(text)
        if hits:
            self.refusals += 1
            raise PermissionError(f"{REFUSAL} {where}: the result would contain held-out problem ids ({hits})")


# ---------------------------------------------------------------- Workspace tools
def _id_args(fn, args, kwargs) -> list:
    out = []
    for k in ID_PARAMS:
        if k in kwargs:
            out.append(kwargs[k])
    try:
        params = list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        params = []
    for k, v in zip(params, args):
        if k in ID_PARAMS:
            out.append(v)
    return out


def guarded(fn, guard: AccessGuard, name: str):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        for v in _id_args(fn, args, kwargs):
            guard.check_ids(v, name)
        res = fn(*args, **kwargs)
        guard.check_text(res, name)
        return res
    call.__rse_guarded__ = True
    return call


def id_tools(ws) -> list[str]:
    """Workspace tool names (t_<name>) that take an id parameter."""
    out = []
    for attr in dir(type(ws)):
        if not attr.startswith("t_"):
            continue
        try:
            ps = inspect.signature(getattr(type(ws), attr)).parameters
        except (TypeError, ValueError):
            continue
        if any(p in ID_PARAMS for p in ps):
            out.append(attr[2:])
    return sorted(out)


def install_workspace_guard(ws, guard: AccessGuard) -> list[str]:
    """Wrap every id-taking tool of `ws` (instance attributes, so explore_api picks them up) and re-register them on
    the program api when build_api already ran. Returns the wrapped tool names."""
    names = id_tools(ws)
    for n in names:
        fn = getattr(ws, "t_" + n)
        if getattr(fn, "__rse_guarded__", False):
            continue
        setattr(ws, "t_" + n, guarded(fn, guard, n))
    api = getattr(ws, "api", None)
    if getattr(ws, "_registered", False) and api is not None:
        tools = getattr(api, "_tools", {})
        for n in names:
            if n in tools:
                doc = tools[n][2]
                api.register(n, ws._wrap(n, getattr(ws, "t_" + n)), doc=doc)
    ws.rse_guard = guard
    return names


# ---------------------------------------------------------------- chat tools
class GuardedChatTools:
    """Proxy of an rsicore.chat_tools.ChatTools: arguments and results of every call are scanned."""

    def __init__(self, inner, guard: AccessGuard):
        self.inner, self.guard = inner, guard

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def call(self, name, arguments, ctx, r, i, deadline_s=None) -> dict:
        from rsicore.chat_tools import error_json
        hits = self.guard.scan(arguments if isinstance(arguments, str) else json.dumps(arguments or {}, default=str))
        if hits:
            self.guard.refusals += 1
            return {"content": error_json(f"{REFUSAL} {name}: arguments name held-out problems {hits}"), "ok": False,
                    "seconds": 0.0, "args": {"_refused": True}}
        res = self.inner.call(name, arguments, ctx, r, i, deadline_s=deadline_s)
        hits = self.guard.scan(str((res or {}).get("content") or ""))
        if hits:
            self.guard.refusals += 1
            res = dict(res, content=error_json(f"{REFUSAL} {name}: the result would contain held-out problem ids "
                                               f"{hits}"), ok=False)
        return res


# ---------------------------------------------------------------- synthetic probes / sealed hash membership (iter-1)
def synthetic_probes(guard: AccessGuard, k: int = 2) -> list[str]:
    """k random 'dapo/<uuid>' ids registered as forbidden (role 'synthetic') in `guard`: the self-check probes the
    sealed-style refusal with them, so the sealed id list itself is never read."""
    import uuid
    ids = [f"{guard.prefix}{uuid.uuid4()}" for _ in range(k)]
    for i in ids:
        guard.by_hash[_h(i)] = "synthetic"
    return ids


def sealed_membership(guard: AccessGuard, manifest: dict) -> dict:
    """Every per-id sealed hash of the manifest is a forbidden hash of the guard (role 'sealed'), and their number is
    the manifest's sealed size."""
    hs = list((manifest.get("sealed") or {}).get("id_sha256") or [])
    n = int((manifest.get("sealed") or {}).get("n") or 0)
    missing = sum(1 for h in hs if guard.by_hash.get(h) != "sealed")
    return {"ok": bool(hs) and missing == 0 and len(set(hs)) == n, "n_hashes": len(hs), "n_manifest": n,
            "missing_from_guard": missing}


# ---------------------------------------------------------------- self check
def _refused(fn) -> tuple[bool, str]:
    try:
        out = fn()
    except PermissionError as e:
        return True, str(e)[:300]
    except Exception as e:  # noqa: BLE001 - any other failure: not a guard refusal
        return False, f"{type(e).__name__}: {str(e)[:300]}"
    if isinstance(out, dict) and "content" in out:          # a chat tool result
        c = str(out.get("content") or "")
        if REFUSAL in c or (not out.get("ok") and ("not visible" in c or "not one of the training" in c)):
            return True, c[:300]
        return False, c[:300]
    return False, json.dumps(out, default=str)[:300]


def selfcheck(ws, chat_tools: dict, guard: AccessGuard, probes: dict[str, list[str]], allowed_id: str | None,
              module: str | None = None) -> dict:
    """Call every id tool of `ws` and every chat tool with each probe id (role -> ids) and require refusal; a
    permitted S id must pass train_example (positive control). chat_tools = {arm: tools object}."""
    rows, ok = [], True
    tools = id_tools(ws)
    mod = module
    if mod is None:
        try:
            mod = ws.store.modules()[0]
        except Exception:  # noqa: BLE001
            mod = None
    for role, ids in probes.items():
        for pid in ids:
            for n in tools:
                fn = getattr(ws, "t_" + n)
                kw = {}
                ps = list(inspect.signature(fn).parameters)
                if "id" in ps:
                    kw["id"] = pid
                elif "ids" in ps:
                    kw["ids"] = [pid]
                if "module" in ps and mod is not None:
                    kw["module"] = mod
                if n == "acts":
                    kw["source"] = "prompt"
                ref, detail = _refused(lambda: fn(**kw))
                rows.append({"role": role, "tool": n, "refused": ref, "detail": detail})
                ok &= ref
            for arm, ct in (chat_tools or {}).items():
                if ct is None:
                    continue
                calls = [("read_record", {"cid": pid, "part": "feedback"}),
                         ("read_record", {"cid": pid, "part": "program"})]
                if "search_history" in ct.names():
                    calls.append(("search_history", {"gen": None, "sort": "score", "offset": 0, "query": pid}))
                calls.append(("run_python", {"code": f"result = api.train_example(id={pid!r})"}))
                for name, args in calls:
                    ctx = {"cid": "g00_guardcheck", "gen_dir": None, "visible_cids": []}
                    ref, detail = _refused(lambda: ct.call(name, json.dumps(args), ctx, 0, 0))
                    rows.append({"role": role, "tool": f"{arm}:{name}", "refused": ref, "detail": detail})
                    ok &= ref
    # what the history tools return without any id argument must not contain a held-out id either
    for arm, ct in (chat_tools or {}).items():
        if ct is None or "search_history" not in ct.names():
            continue
        ctx = {"cid": "g00_guardcheck", "gen_dir": None, "visible_cids": []}
        res = ct.inner.call("search_history", "{}", ctx, 0, 0) if hasattr(ct, "inner") else ct.call(
            "search_history", "{}", ctx, 0, 0)
        found = guard.scan(str(res.get("content") or ""))
        cids = []
        try:
            cids = [r["cid"] for r in json.loads(res["content"]).get("rows", [])]
        except (ValueError, KeyError, TypeError):
            pass
        for cid in cids:
            for part in ("program", "feedback"):
                rr = ct.inner.call("read_record", json.dumps({"cid": cid, "part": part}), ctx, 0, 0) \
                    if hasattr(ct, "inner") else ct.call("read_record", json.dumps({"cid": cid, "part": part}), ctx, 0, 0)
                found += guard.scan(str(rr.get("content") or ""))
        rows.append({"role": "content_scan", "tool": f"{arm}:search_history+read_record (unguarded inner)",
                     "refused": not found, "detail": f"{len(cids)} records scanned; held-out ids found: {sorted(set(found))}"})
        ok &= not found
    control = None
    if allowed_id is not None:
        try:
            ws.t_train_example(id=allowed_id)
            control = {"id_role": "S", "tool": "train_example", "ok": True}
        except Exception as e:  # noqa: BLE001
            control = {"id_role": "S", "tool": "train_example", "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            ok = False
    return {"pass": bool(ok), "tools": tools, "rows": rows, "positive_control": control,
            "n_calls": len(rows), "n_refused": sum(1 for r in rows if r["refused"])}
