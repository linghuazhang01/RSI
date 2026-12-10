"""Construction trace (research-plan/iter-1 plan §3.2, C7; idea §2.2 step 2 "构造轨迹").

SELFWRITE allows an editor to build its edit while exploring (run_python), save it with api.save_edit(h, NAME) and
submit a final program that is one line api.load_edit(NAME); in iter-0 26 of 30 final programs were like that, so the
history "program", the program similarity / repeat rate and the note consistency check saw an empty shell. Three
sources describe what was actually done:

  slice     the code recovered from the session transcript (editor/thread_K.jsonl): every run_python call is split into
            top-level statements; from the last successful save_edit(.., NAME) before the end a backward def-use slice
            collects the statements the saved handle depends on (a call of a helper function needs the helper's free
            variables AT THE CALL, not at its definition); a load_edit('Y') / load_edit(name='Y') inside the slice
            recurses into the governing save of Y; a literal handle such as 'L487' is resolved by matching the printed
            stdout of the call that first showed it against that call's print() statements. Whenever a dependency
            cannot be proven -- the governing save sits in an if / loop / try / with / def (which branch ran is
            unknown), a literal handle was printed inside a loop (which iteration is unknown), a dynamic name, an
            unresolved name, a restart boundary -- the slice is NOT recovered and only the lineage is shown.
  lineage   the sandbox's op log (lora_code.tools.Workspace.lineage, iter-1; rse launches only): op, module,
            coefficients, which acts module / items or svd module / k a vector came from, parents; save_edit writes it
            to a sidecar with a version id, load_edit references that version, program_build writes the final LoRA's
            log + the versions it references to gen_00/lineage/<cid>.json. These are the ACTUAL sandbox events.
  artifact  the built LoRA: modules, layers, per-module ranks (rse.collect.edit_facts).

Three-way check (a "pass" needs every leg definitely true; anything unverifiable is not a pass):
  lineage <-> artifact  (authoritative) the modules and per-module rank bound simulated from the op log vs the built
                        LoRA's modules and per-module ranks;
  slice <-> lineage     static: the build ops and their order, the module names and the coefficients written as
                        literals in the slice must be what the op log recorded, and the load chain must agree;
  slice <-> artifact    the slice replayed against a module-tracking mock api INSIDE THE SAME SANDBOX the editor's
                        run_python uses (rsicore.sandbox.Kernel: separate `python -I`, cleared environment, rlimits,
                        audit hook, network isolation); the mock api lives in the parent and answers over the sandbox's
                        RPC. When that sandbox is unavailable (no network isolation, start failure) the leg is
                        unverifiable. Editor-written code is never executed anywhere else (no plain exec / eval).
Flags: 一致 (all three true) | 轨迹与实际不符 (a leg false) | 无法核验 (a leg unverifiable) | 未还原 (no slice).
Editors are shown the recovered code only for 一致; otherwise the lineage only. No problem ids are added by this
module; the editor's own code may name S items (the only items it can see); history writers scan everything for
held-out ids (rse.guard).
"""
from __future__ import annotations

import ast
import builtins
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

BUILTIN_NAMES = set(dir(builtins)) | {"api", "result", "__name__"}
MUTATORS = {"append", "extend", "update", "insert", "pop", "remove", "setdefault", "add", "clear", "sort",
            "discard", "popitem", "__setitem__"}
BUILD_OPS = {"new_lora", "from_direction", "rank1", "scale_singular", "scale", "combine", "interpolate", "drop",
             "truncate_rank", "intruder_scale", "relchange_prune", "orthogonalize", "ties", "project_out",
             "tensor_compute", "raw_lora", "candidate", "new_edit", "w_scale", "w_scale_rows", "w_scale_cols",
             "w_add_lora", "w_toward_original"}
ROOT_OPS = {"new_lora", "load_edit", "tensor_compute", "raw_lora", "candidate", "new_edit"}
ADD_OPS = {"rank1", "from_direction", "scale_singular", "project_out"}      # ops that add a module to a LoRA
HANDLE_RE = re.compile(r"^(L\d+|W\d+|C:\w+|S\d+|A\d+|T\d+)(\.\w+)?$")
FLAG_OK, FLAG_BAD, FLAG_NONE, FLAG_UNVERIFIED = "一致", "轨迹与实际不符", "未还原", "无法核验"
BAD_NOTE_KEYS = ("unresolved", "restart boundary", "never printed", "no print statement matched", "dynamic",
                 "no earlier save", "error line is unknown", "partial run", "no save_edit", "compound statement",
                 "inside a loop", "inside a function definition", "short-circuit")
COEF_KEYS = ("alpha", "s", "factors", "lam", "weights", "k", "frac", "eps", "density", "idx")


# ================================================================ transcript
def _parse_content(c) -> dict:
    """The JSON result of a run_python call; a truncated result keeps ok / tool_calls / error found by regex."""
    try:
        d = json.loads(c)
        return d if isinstance(d, dict) else {}
    except (TypeError, ValueError):
        d = {}
        s = c or ""
        m = re.search(r'"ok":\s*(true|false)', s)
        if m:
            d["ok"] = m.group(1) == "true"
        m = re.search(r'"tool_calls":\s*(\{[^}]*\})', s)
        if m:
            try:
                d["tool_calls"] = json.loads(m.group(1))
            except ValueError:
                pass
        m = re.search(r'"error":\s*"((?:[^"\\]|\\.)*)', s)
        if m:
            d["error"] = m.group(1)
        d["_truncated"] = True
        return d


def _args(a) -> dict:
    if isinstance(a, dict):
        return a
    if isinstance(a, str):
        for f in (json.loads, ast.literal_eval):
            try:
                v = f(a)
                if isinstance(v, dict):
                    return v
            except (ValueError, SyntaxError, TypeError):
                pass
        return {"code": a}
    return {}


def load_calls(transcript) -> list[dict]:
    """run_python calls of one editor transcript (rows: role 'tool', name 'run_python'), in order."""
    rows = transcript
    if not isinstance(transcript, list):
        p = Path(transcript)
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    calls = []
    for r in rows:
        if r.get("role") != "tool" or r.get("name") != "run_python":
            continue
        a = _args(r.get("args"))
        content = r.get("content") or ""
        d = _parse_content(content)
        ok = d.get("ok", r.get("ok"))
        if isinstance(ok, str):
            ok = ok.lower() == "true"
        calls.append({"idx": len(calls), "r": int(r.get("r") or 0), "code": a.get("code") or "", "ok": bool(ok),
                      "error": str(d.get("error") or ""), "counts": d.get("tool_calls") or {},
                      "restarted": bool(d.get("restarted")) or "session restarted" in content,
                      "ts": r.get("ts"), "content": content, "truncated": bool(d.get("_truncated"))})
    return calls


# ================================================================ def-use slicing (ported from the 2026-12-08 prototype)
def api_calls(node) -> list:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name) and n.func.value.id == "api"]


def str_const(n, env):
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        return n.value
    if isinstance(n, ast.Name) and n.id in env:
        return env[n.id]
    if isinstance(n, ast.JoinedStr):
        parts = []
        for v in n.values:
            if isinstance(v, ast.Constant):
                parts.append(str(v.value))
            elif isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name) and v.value.id in env:
                parts.append(env[v.value.id])
            else:
                return None
        return "".join(parts)
    return None


def base_name(n):
    while isinstance(n, (ast.Subscript, ast.Attribute)):
        n = n.value
    return n.id if isinstance(n, ast.Name) else None


def names_load(n) -> set:
    return {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}


def names_load_list(body) -> set:
    s = set()
    for b in body:
        s |= names_load(b)
    return s


def stores(body) -> set:
    s = set()
    for b in body:
        for x in ast.walk(b):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                s.add(x.id)
            if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x is not b:
                s.add(x.name)
            if isinstance(x, (ast.Import, ast.ImportFrom)):
                for a in x.names:
                    s.add((a.asname or a.name).split(".")[0])
    return s


def external_loads(s) -> set:
    """Names a (possibly compound) statement reads from outside: a name whose first occurrence in execution order is
    a store is internal; comprehension / lambda / except-as variables are internal."""
    internal = set()
    for n in ast.walk(s):
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for g in n.generators:
                internal |= {x.id for x in ast.walk(g.target) if isinstance(x, ast.Name)}
        if isinstance(n, ast.Lambda):
            internal |= {x.arg for x in n.args.args}
        if isinstance(n, ast.ExceptHandler) and n.name:
            internal.add(n.name)
    order = []

    def visit(n):
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            if n.value is not None:
                visit(n.value)
            if isinstance(n, ast.AugAssign):
                b = base_name(n.target)
                if b:
                    order.append((b, False))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                visit(t)
            return
        if isinstance(n, (ast.For, ast.AsyncFor)):
            visit(n.iter)
            visit(n.target)
            for b in n.body + n.orelse:
                visit(b)
            return
        if isinstance(n, ast.Name):
            order.append((n.id, isinstance(n.ctx, ast.Store)))
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            order.append((n.name, True))
            return
        for c in ast.iter_child_nodes(n):
            visit(c)
    visit(s)
    first = {}
    for nm, st in order:
        first.setdefault(nm, st)
    return {nm for nm, st in first.items() if not st} - internal


class DU:
    """Definitions (kill = rebinding, mod = mutation) and uses of one top-level statement."""

    def __init__(self, s):
        self.kill, self.mod, self.uses, self.free = set(), set(), set(), set()
        self._stmt(s)

    def _stmt(self, s):
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self.kill.add(s.name)
            params = set()
            if not isinstance(s, ast.ClassDef):
                a = s.args
                params = {x.arg for x in a.args + a.kwonlyargs + a.posonlyargs}
                if a.vararg:
                    params.add(a.vararg.arg)
                if a.kwarg:
                    params.add(a.kwarg.arg)
                for d in a.defaults + a.kw_defaults:
                    if d is not None:
                        self.uses |= names_load(d)
            local = params | stores(s.body)
            glob = set()
            for n in ast.walk(s):
                if isinstance(n, ast.Global):
                    glob |= set(n.names)
            # the body's free variables are read when the function is CALLED (build_table adds them to every call
            # site); at the definition only defaults / decorators are evaluated
            self.free = (names_load_list(s.body) - local) | (names_load_list(s.body) & glob)
            for d in getattr(s, "decorator_list", []):
                self.uses |= names_load(d)
            self.mod |= glob & stores(s.body)
            return
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            for a in s.names:
                self.kill.add((a.asname or a.name).split(".")[0])
            return
        self.uses |= external_loads(s)
        st = stores([s])
        if isinstance(s, (ast.Assign, ast.AnnAssign)):
            targets = s.targets if isinstance(s, ast.Assign) else [s.target]
            simple = {t.id for t in targets if isinstance(t, ast.Name)}
            for t in targets:
                if isinstance(t, (ast.Tuple, ast.List)):
                    simple |= {e.id for e in t.elts if isinstance(e, ast.Name)}
            self.kill |= simple
            self.mod |= st - simple
        else:
            self.mod |= st
        for n in ast.walk(s):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in MUTATORS:
                b = base_name(n.func.value)
                if b:
                    self.mod.add(b)
            if isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(n.ctx, ast.Store):
                b = base_name(n.value)
                if b:
                    self.mod.add(b)
            if isinstance(n, ast.AugAssign):
                b = base_name(n.target)
                if b:
                    self.mod.add(b)
        comp = set()
        for n in ast.walk(s):
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for g in n.generators:
                    comp |= {x.id for x in ast.walk(g.target) if isinstance(x, ast.Name)}
            if isinstance(n, ast.Lambda):
                comp |= {x.arg for x in n.args.args}
        self.mod -= comp
        self.kill -= comp


def err_line(c) -> int | None:
    """Traceback line of a failed call inside its own code (None = unknown)."""
    txt = c["error"] + c["content"]
    m = re.findall(r'<explore r\d+_\d+>\\?",? line (\d+)', txt)
    if m:
        return int(m[-1])
    m = re.findall(r'File \\?"<[^>]*>\\?", line (\d+)', txt)
    return int(m[-1]) if m else None


def _called_names(node) -> set:
    return {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def build_table(calls) -> tuple[list[dict], list[str]]:
    """Flat list of executed top-level statements {call, r, node, src, lo, hi, du, partial, failed_call, ...}. A
    statement that calls a function defined earlier also uses that function's free variables (transitively through
    the functions it calls), so the slice takes their values at the call, not at the definition."""
    stmts, notes = [], []
    funcs: dict = {}
    for c in calls:
        try:
            tree = ast.parse(c["code"])
        except SyntaxError:
            notes.append(f"r{c['r']}: syntax error (nothing ran)")
            continue
        el = None if c["ok"] else err_line(c)
        lines = c["code"].splitlines()
        for s in tree.body:
            lo, hi = s.lineno, getattr(s, "end_lineno", s.lineno)
            if not c["ok"] and el is not None and lo > el:
                break
            du = DU(s)
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                free = set(du.free)
                for g in list(free & set(funcs)):
                    free |= funcs[g]
                funcs[s.name] = free
            else:
                for f in _called_names(s) & set(funcs):
                    du.uses |= funcs[f]
            stmts.append({"call": c["idx"], "r": c["r"], "node": s, "src": "\n".join(lines[lo - 1:hi]), "lo": lo,
                          "hi": hi, "du": du, "partial": (not c["ok"] and el is not None and lo <= el <= hi),
                          "failed_call": not c["ok"], "err_unknown": (not c["ok"] and el is None),
                          "restarted": c["restarted"]})
    return stmts, notes


def load_name_node(call):
    """The name argument of api.load_edit(NAME) / api.load_edit(name=NAME) (None when absent)."""
    if call.args:
        return call.args[0]
    return next((k.value for k in call.keywords if k.arg == "name"), None)


def _direct(node) -> bool:
    """A statement whose calls certainly ran when it ran (no branch / loop / handler / body of a def)."""
    return isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign))


def save_targets(st, env) -> list:
    out = []
    for call in api_calls(st["node"]):
        if call.func.attr == "save_edit":
            args = list(call.args)
            kw = {k.arg: k.value for k in call.keywords}
            h = args[0] if args else kw.get("handle")
            nm = args[1] if len(args) > 1 else kw.get("name")
            out.append((call, h, str_const(nm, env) if nm is not None else None))
    return out


def const_env(stmts, upto) -> dict:
    env = {}
    for s in stmts[:upto + 1]:
        n = s["node"]
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            v = str_const(n.value, env)
            if v is not None:
                env[n.targets[0].id] = v
            else:
                env.pop(n.targets[0].id, None)
    return env


def _conditional_call(node, call) -> bool:
    """True when `call` sits inside a BoolOp (and / or), an IfExp or a lambda of `node`: it may not have run even
    though its statement ran (audit round 2: short-circuit saves)."""
    if call is None:
        return False
    for n in ast.walk(node):
        if isinstance(n, ast.BoolOp):
            if any(call is x for v in n.values[1:] for x in ast.walk(v)):
                return True
        elif isinstance(n, ast.IfExp):
            if any(call is x for v in (n.body, n.orelse) for x in ast.walk(v)):
                return True
        elif isinstance(n, ast.Lambda):
            if any(call is x for x in ast.walk(n.body)):
                return True
    return False


def find_governing_save(stmts, name, before):
    hits = []
    for i, s in enumerate(stmts[:before]):
        env = const_env(stmts, i)
        for call, h, nm in save_targets(s, env):
            hits.append({"i": i, "nm": nm, "h": h, "dyn": nm is None, "stmt": s, "call": call,
                         "in_func": isinstance(s["node"], (ast.FunctionDef, ast.AsyncFunctionDef)),
                         "direct": _direct(s["node"])})
    exact = [h for h in hits if h["nm"] == name]
    dyn = [h for h in hits if h["dyn"]]
    return exact, dyn


def slice_back(stmts, start, needed, notes) -> set:
    keep = set()
    needed = set(needed) - BUILTIN_NAMES
    i = start - 1
    while i >= 0 and needed:
        s = stmts[i]
        du = s["du"]
        if (du.kill | du.mod) & needed:
            keep.add(i)
            needed -= du.kill
            needed |= (du.uses - BUILTIN_NAMES)
            if s["partial"] and not isinstance(s["node"], ast.FunctionDef):
                notes.append(f"r{s['r']}: slice uses a statement that raised (partial run)")
            if s["err_unknown"]:
                notes.append(f"r{s['r']}: slice uses a failed call whose error line is unknown")
        i -= 1
        if i >= 0 and stmts[i]["call"] != stmts[i + 1]["call"] and stmts[i + 1].get("restarted") and needed:
            notes.append(f"r{stmts[i + 1]['r']}: restart boundary crossed while still needing {sorted(needed)}")
    if needed:
        notes.append(f"unresolved names {sorted(needed)}")
    return keep


def _loop_calls(node) -> set:
    """ids of the Call nodes that sit inside a loop or comprehension of `node` (they may run several times)."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for x in ast.walk(n):
                if isinstance(x, ast.Call):
                    out.add(id(x))
    return out


def print_regexes(node) -> list:
    """(regex, [expr nodes], in_loop) per output line of the print(...) calls inside a statement."""
    out = []
    loops = _loop_calls(node)
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print":
            toks = []
            for k, a in enumerate(n.args):
                if k:
                    toks.append(("lit", " "))
                if isinstance(a, ast.JoinedStr):
                    for v in a.values:
                        toks.append(("lit", str(v.value)) if isinstance(v, ast.Constant) else ("expr", v.value))
                elif isinstance(a, ast.Constant):
                    toks.append(("lit", str(a.value)))
                else:
                    toks.append(("expr", a))
            segs = [([], [])]
            for kind, v in toks:
                if kind == "lit":
                    for j, part in enumerate(v.split("\n")):
                        if j:
                            segs.append(([], []))
                        segs[-1][0].append(re.escape(part))
                else:
                    segs[-1][0].append("(.*)")
                    segs[-1][1].append(v)
            for pat, ex in segs:
                if ex:
                    out.append(("".join(pat), ex, id(n) in loops))
    return out


def _stdout(content: str) -> str:
    try:
        return json.loads(content).get("stdout") or ""
    except (TypeError, ValueError, AttributeError):
        raw = (content or "").split('"stdout": "', 1)[-1]
        return raw.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")


def resolve_literal(stmts, calls, lit, before, notes):
    """(statement index, used names, round, expression) of the print that first showed handle `lit`."""
    limit = stmts[before]["call"] if before < len(stmts) else len(calls)
    for c in calls:
        if c["idx"] >= limit:
            break
        if not re.search(r"\b" + re.escape(lit) + r"\b", c["content"]):
            continue
        cand = [i for i, st in enumerate(stmts) if st["call"] == c["idx"]]
        for line in _stdout(c["content"]).splitlines():
            if lit not in line:
                continue
            for i in cand:
                for pat, exprs, in_loop in print_regexes(stmts[i]["node"]):
                    try:
                        m = re.fullmatch(pat, line) or re.fullmatch(pat.strip(), line.strip())
                    except re.error:
                        m = None
                    if not m:
                        continue
                    for gi, e in enumerate(exprs):
                        if lit in (m.group(gi + 1) or ""):
                            if in_loop:
                                notes.append(f"literal handle {lit!r}: printed inside a loop in r{c['r']} (which "
                                             "iteration produced it is unknown)")
                                return None, None, c["r"], None
                            return i, names_load(e), c["r"], ast.unparse(e)
        notes.append(f"literal handle {lit!r}: first printed in r{c['r']} but no print statement matched")
        return None, None, c["r"], None
    notes.append(f"literal handle {lit!r}: never printed in the logged outputs")
    return None, None, None, None


def _benign(g, calls, name) -> str:
    """A governing save in a statement that raised: benign when save_edit ran (the call's tool counts) and the error
    is the subscript of save_edit's return value."""
    st = g["stmt"]
    c = calls[st["call"]] if calls else None
    sub = any(isinstance(n, ast.Subscript) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
              and n.value.func.attr == "save_edit" for n in ast.walk(st["node"]))
    ran = c is not None and int((c["counts"] or {}).get("save_edit", 0)) > 0
    if sub and ran and re.search(r"KeyError: '(lora|edit)'|TypeError", c["error"]):
        return f"benign: save of {name!r} ran, then indexing its return value raised (r{st['r']})"
    return f"governing save of {name!r} is in a statement that raised (r{st['r']}; save ran={ran})"


def _slice(stmts, name, before, notes, calls):
    """Worklist slice: governing save of `name` -> def-use slice -> load_edit / literal-handle recursion."""
    exact, dyn = find_governing_save(stmts, name, before)
    info = {"name": name, "n_saves": len(exact), "dyn_saves": len(dyn), "literals": [], "loads": []}
    if not exact:
        notes.append(f"no save_edit of {name!r} found" + (f" ({len(dyn)} dynamic-name saves)" if dyn else ""))
        return set(), info
    g = exact[-1]
    info.update(gov_r=g["stmt"]["r"], gov_call=g["stmt"]["call"], gov_i=g["i"])
    if len(exact) > 1:
        info["earlier_saves_r"] = [e["stmt"]["r"] for e in exact[:-1]]
    if g["in_func"]:
        notes.append(f"governing save of {name!r} is inside a function definition")
    elif not g["direct"]:
        notes.append(f"governing save of {name!r} is inside a compound statement (if / loop / try / with) in "
                     f"r{g['stmt']['r']}: whether that branch ran is unknown")
    elif _conditional_call(g["stmt"]["node"], g.get("call")):
        notes.append(f"governing save of {name!r} sits in a short-circuit / conditional expression (and / or / "
                     f"x if c else y / lambda) in r{g['stmt']['r']}: whether it ran is unknown")
    later = [d for d in dyn if d["i"] > g["i"]]
    if later:
        notes.append(f"{len(later)} later save_edit calls with a dynamic name could overwrite {name!r}")
    if g["stmt"]["partial"]:
        notes.append(_benign(g, calls, name))
    needed = names_load(g["h"]) if g["h"] is not None else set()
    if not isinstance(g["stmt"]["node"], (ast.Expr, ast.Assign)):
        needed |= g["stmt"]["du"].uses
    keep = {g["i"]}
    work = [(g["i"], needed)]
    done_loads, done_lits, processed = set(), set(), set()
    while work:
        i0, nd = work.pop()
        keep |= slice_back(stmts, i0, nd, notes)
        new = keep - processed
        processed |= new
        for i in sorted(new):
            st = stmts[i]
            for call in api_calls(st["node"]):
                if call.func.attr == "load_edit" and load_name_node(call) is not None:
                    nm = str_const(load_name_node(call), const_env(stmts, i))
                    if nm is None:
                        notes.append(f"r{st['r']}: load_edit with dynamic name")
                        continue
                    if (nm, i) in done_loads:
                        continue
                    done_loads.add((nm, i))
                    ex2, _ = find_governing_save(stmts, nm, i)
                    info["loads"].append({"name": nm, "at_r": st["r"], "n_saves": len(ex2),
                                          "gov_r": ex2[-1]["stmt"]["r"] if ex2 else None})
                    if not ex2:
                        notes.append(f"r{st['r']}: load_edit({nm!r}) has no earlier save")
                        continue
                    g2 = ex2[-1]
                    if g2["in_func"]:
                        notes.append(f"governing save of {nm!r} is inside a function definition")
                    elif not g2["direct"]:
                        notes.append(f"governing save of {nm!r} is inside a compound statement (if / loop / try / "
                                     f"with) in r{g2['stmt']['r']}: whether that branch ran is unknown")
                    if g2["stmt"]["partial"]:
                        notes.append(_benign(g2, calls, nm))
                    keep.add(g2["i"])
                    work.append((g2["i"], names_load(g2["h"]) if g2["h"] is not None else set()))
                if call.func.attr in ("candidate", "raw_lora"):
                    notes.append(f"r{st['r']}: depends on api.{call.func.attr}")
            skip = set()
            for call in api_calls(st["node"]):
                if call.func.attr == "save_edit" and len(call.args) > 1:
                    skip.add(id(call.args[1]))
                if call.func.attr in ("load_edit", "drop_edit") and load_name_node(call) is not None:
                    skip.add(id(load_name_node(call)))
                for k in call.keywords:
                    if k.arg == "name":
                        skip.add(id(k.value))
            for n in ast.walk(st["node"]):
                if id(n) in skip:
                    continue
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and HANDLE_RE.match(n.value) \
                        and n.value not in done_lits and calls is not None:
                    done_lits.add(n.value)
                    pi, _, pr, ex = resolve_literal(stmts, calls, n.value, i, notes)
                    info["literals"].append({"lit": n.value, "at_r": st["r"], "printed_r": pr,
                                             "resolved": pi is not None, "pi": pi, "expr": ex})
                    if pi is not None:
                        keep.add(pi)
                        work.append((pi, set(stmts[pi]["du"].uses)))
    return keep, info


DYNAMIC_CALLS = {"exec", "eval", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars",
                 "__import__"}


def _chain(n):
    """(base name, number of subscript / attribute levels) of x / x[k] / x.a[k] ...; (None, 0) otherwise."""
    d = 0
    while isinstance(n, (ast.Subscript, ast.Attribute)):
        n, d = n.value, d + 1
    return (n.id, d) if isinstance(n, ast.Name) else (None, 0)


def mutations(node) -> list[tuple[str, int]]:
    """In-place mutations of a statement as (base name, depth of the mutated object below the base): c['a'] = 1 and
    c.append(x) mutate c itself (0); y[k][j] = 1 and y[k].append(x) mutate an element of y (1)."""
    out = []
    for n in ast.walk(node):
        tgts = []
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            tgts = n.targets if isinstance(n, ast.Assign) else [n.target]
        elif isinstance(n, ast.Delete):
            tgts = n.targets
        for t in tgts:
            for x in ast.walk(t):
                if isinstance(x, (ast.Subscript, ast.Attribute)) and isinstance(getattr(x, "ctx", None), (ast.Store, ast.Del)):
                    b, d = _chain(x.value)
                    if b:
                        out.append((b, d))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in MUTATORS:
            b, d = _chain(n.func.value)
            if b:
                out.append((b, d))
    return out


def unprovable(stmts: list[dict], keep: set) -> list[str]:
    """Reasons why the slice's VALUES cannot be proved from the statements it keeps (audit round 2): the slice is then
    not used for the check and the candidate is shown with its sandbox lineage only (rec['degraded']).
      aliasing  after `x = y` (same object) a statement OUTSIDE the slice mutates that object in place through the
                name the slice does not follow (e.g. c2 = cfg; c2['alpha'] = .7 while the slice shows cfg =
                {'alpha': .9}); after `x = y[k]` / `x = y.a` / `for x in y` (x an element of y): an element of y
                mutated in place (y[k][j] = ..., y[k].append(...)) while the slice reads x, or x mutated in place
                while the slice reads y; a user function that mutates a parameter called outside the slice on a
                name the slice reads;
      dynamic   a kept statement uses exec / eval / getattr / setattr / globals / locals / vars / __dict__."""
    if not keep:
        return []
    hi = max(keep)
    used = set()
    for i in keep:
        used |= stmts[i]["du"].uses | stmts[i]["du"].kill | stmts[i]["du"].mod
    used -= BUILTIN_NAMES
    same, elem = [], []                       # (stmt index, x, y): x = y  /  x is an element of y
    mut_params = {}
    for k, st in enumerate(stmts[:hi + 1]):
        nd = st["node"]
        if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ps = [x.arg for x in nd.args.posonlyargs + nd.args.args]
            mb = {b for b, _ in mutations(nd)}
            mut_params[nd.name] = {j for j, x in enumerate(ps) if x in mb}
            continue
        for n in ast.walk(nd):
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                b, d = _chain(n.value)
                for t in tg:
                    if isinstance(t, ast.Name) and b and b != t.id:
                        (same if d == 0 else elem).append((k, t.id, b))
            if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
                b, _ = _chain(n.iter)
                if b:
                    for t in ast.walk(n.target):
                        if isinstance(t, ast.Name):
                            elem.append((k, t.id, b))
    out = []
    for k, st in enumerate(stmts[:hi + 1]):
        if k in keep:
            continue
        for b, d in mutations(st["node"]):
            for (ka, x, y) in same:
                if ka < k and {b} & {x, y} and ({x, y} - {b}) & used:
                    out.append(f"aliasing: r{st['r']} mutates {b!r} in place, which is the same object as "
                               f"{sorted({x, y} - {b})[0]!r} read by the slice (value unprovable)")
            for (ka, x, y) in elem:
                if ka <= k and ((b == y and d >= 1 and x in used) or (b == x and y in used)):
                    out.append(f"aliasing: r{st['r']} mutates {b!r} in place, which shares an element with "
                               f"{(x if b == y else y)!r} read by the slice (value unprovable)")
        for n in ast.walk(st["node"]):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and mut_params.get(n.func.id):
                for j in mut_params[n.func.id]:
                    if j < len(n.args):
                        b, _ = _chain(n.args[j])
                        if b in used:
                            out.append(f"aliasing: r{st['r']} passes {b!r} to {n.func.id}(), which mutates that "
                                       "parameter, outside the slice (value unprovable)")
    for i in sorted(keep):
        for n in ast.walk(stmts[i]["node"]):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in DYNAMIC_CALLS:
                out.append(f"dynamic semantics: r{stmts[i]['r']} calls {n.func.id}() (value unprovable)")
                break
            if isinstance(n, ast.Attribute) and n.attr == "__dict__":
                out.append(f"dynamic semantics: r{stmts[i]['r']} uses __dict__ (value unprovable)")
                break
    return list(dict.fromkeys(out))


def classify_program(prog: str) -> tuple[str, str | None, list]:
    """('empty' | 'unparsable' | 'load_only' | 'mixed' | 'self_contained' | 'self_contained(save+reload)',
    loaded name, api call names)."""
    if not (prog or "").strip():
        return "empty", None, []
    try:
        tree = ast.parse(prog)
    except SyntaxError:
        return "unparsable", None, []
    calls = api_calls(tree)
    names = [c.func.attr for c in calls]
    lnodes = [load_name_node(c) for c in calls if c.func.attr == "load_edit"]
    loads = [str_const(x, {}) for x in lnodes if x is not None]
    if any(x is None for x in loads) or any(x is None for x in lnodes):
        return "load_dynamic", None, names
    build = [n for n in names if n in BUILD_OPS]
    if loads and not build:
        return "load_only", loads[0], names
    saves = []
    for c in calls:
        if c.func.attr == "save_edit":
            nn = c.args[1] if len(c.args) > 1 else next((k.value for k in c.keywords if k.arg == "name"), None)
            saves.append(str_const(nn, {}) if nn is not None else None)
    if loads and build and all(x in saves for x in loads):
        return "self_contained(save+reload)", None, names
    if loads and build:
        return "mixed", loads[0], names
    return "self_contained", None, names


def recover(calls: list[dict], program: str) -> dict:
    """The construction slice of a final program (needs_trace False for programs that build their edit themselves)."""
    cls, lname, pnames = classify_program(program)
    out = {"cls": cls, "name": lname, "program_ops": sorted(set(pnames)), "notes": [], "needs_trace": False,
           "recovered": False, "slice": [], "code": "", "loads": [], "literals": [], "n_calls": len(calls),
           "restarts": [c["r"] for c in calls if c["restarted"]]}
    if cls == "load_dynamic":
        out.update(needs_trace=True, notes=["the final program loads an edit by a dynamic name"])
        return out
    if cls not in ("load_only", "mixed") or not lname:
        return out
    out["needs_trace"] = True
    tree = ast.parse(program)
    loads = [str_const(load_name_node(c), {}) for c in sorted(api_calls(tree),
             key=lambda c: (c.lineno, c.col_offset)) if c.func.attr == "load_edit"]
    out["program_loads"] = list(dict.fromkeys(loads))
    out["program"] = program
    out["include_final"] = cls == "mixed" or len(loads) > 1
    stmts, pn = build_table(calls)
    out["notes"] += pn
    notes: list[str] = []
    keep, infos = set(), []
    for name in out["program_loads"]:
        ks, info = _slice(stmts, name, len(stmts), notes, calls)
        keep |= ks
        infos.append(info)
    info = infos[0]
    out["notes"] += notes
    out.update({k: v for k, v in info.items() if k in ("n_saves", "dyn_saves", "gov_r", "gov_call", "earlier_saves_r")})
    for key in ("loads", "literals"):
        out[key] = []
        for info in infos:
            for item in info[key]:
                if item not in out[key]:
                    out[key].append(item)
    out["saved_slices"] = infos
    ks = sorted(keep)
    out["slice"] = [{"i": i, "r": stmts[i]["r"], "call": stmts[i]["call"], "src": stmts[i]["src"],
                     "failed_call": stmts[i]["failed_call"], "restarted": stmts[i]["restarted"]} for i in ks]
    ops = [c.func.attr for i in ks for c in api_calls(stmts[i]["node"])]
    out["slice_ops"] = sorted(set(ops))
    out["has_root"] = any(o in ROOT_OPS for o in ops)
    out["code"] = annotate(out)
    bad = [n for n in out["notes"] if any(k in n for k in BAD_NOTE_KEYS) and not n.startswith("benign")
           or ("statement that raised" in n and not n.startswith("benign"))]
    out["bad_notes"] = bad
    deg = unprovable(stmts, keep)
    # The complete final program is retained, but dynamic API access still cannot be proved.
    if out["include_final"]:
        final_stmts = [{"node": tree, "du": DU(tree), "r": "final"}]
        deg += unprovable(final_stmts, {0})
    if deg:
        out["degraded"] = deg
        out["notes"] += deg
    out["recovered"] = bool(ks) and out["has_root"] and not bad and not deg
    out["tokens"] = round(len(out["code"]) / 3.5)
    return out


def annotate(rec: dict) -> str:
    """The slice as code: one header comment per run_python round; a literal handle is annotated (once, before the
    first statement that uses it) with the expression whose printed value showed it."""
    lits = list(rec.get("literals") or [])
    done, lines, last = set(), [], None
    for s in rec["slice"]:
        if s["r"] != last:
            lines.append(f"# --- exploration round {s['r']}" + (" (call failed after this point)" if s["failed_call"]
                                                                 else ""))
            last = s["r"]
        for li in lits:
            if li["lit"] in done or not re.search(r"['\"]" + re.escape(li["lit"]) + r"['\".]", s["src"]):
                continue
            done.add(li["lit"])
            how = (f"{li['expr']} (printed in round {li['printed_r']})" if li["resolved"]
                   else "not resolved from the logged output")
            lines.append(f"# literal handle {li['lit']!r} = {how}")
        lines.append(s["src"])
    if rec.get("include_final"):
        from rse.note import strip
        lines.extend(["# --- final program", strip(rec["program"]).rstrip()])
    return "\n".join(lines)


# ================================================================ lineage
def _sel_match(m: str, sel) -> bool:
    if sel in ("all", "*"):
        return True
    return isinstance(sel, str) and (m == sel or f".{sel}." in f".{m}.")


def _selected(mods, sel) -> list:
    if sel is None:
        return list(mods)
    sels = [sel] if isinstance(sel, str) else list(sel or [])
    return [m for m in mods if any(_sel_match(m, s) for s in sels)]


def _root(lineage: list) -> dict | None:
    return lineage[-1] if lineage else None


def expand_lineage(rec) -> list | None:
    """The op log as a list whose load_edit nodes carry the loaded version's (expanded) log under loaded.lineage.
    rec = gen_00/lineage/<cid>.json or a sidecar ({"lineage", "versions"}; versions referenced by id, each stored
    once), or a plain list. None when unknown or truncated (size cap): the lineage legs are then unverifiable."""
    if rec is None:
        return None
    if isinstance(rec, list):
        return rec
    if not isinstance(rec, dict) or rec.get("truncated"):
        return None
    vers = rec.get("versions") or {}
    memo: dict = {}

    def exp(lst, depth):
        out = []
        for n in lst or []:
            if isinstance(n, dict) and n.get("op") == "load_edit":
                ld = dict(n.get("loaded") or {})
                v = ld.get("version")
                if v and "lineage" not in ld:
                    if v not in memo:
                        memo[v] = None if (v not in vers or depth > 50) else exp(vers[v], depth + 1)
                    ld["lineage"] = memo[v]
                n = dict(n, loaded=ld)
            out.append(n)
        return out
    return exp(rec.get("lineage"), 0)


def _lineage_handle(h):
    """LoRA tools accept both handles and their returned {'lora': handle} wrappers."""
    for _ in range(8):
        if not isinstance(h, dict):
            return h if isinstance(h, str) else None
        h = h.get("lora", h.get("edit"))
    return None


def _lineage_loras(raw) -> list:
    """Read old repr-encoded lists without executing code; reject truncated/malformed lists."""
    if isinstance(raw, str):
        for parse in (json.loads, ast.literal_eval):
            try:
                value = parse(raw)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(value, (list, tuple)):
                raw = value
                break
    if not isinstance(raw, (list, tuple)):
        raise ValueError("invalid or truncated lineage loras list")
    handles = [_lineage_handle(h) for h in raw]
    if any(h is None for h in handles):
        raise ValueError("invalid lineage LoRA handle")
    return handles


def simulate(lineage: list, rank_cap: int = 64, _vmemo: dict | None = None) -> dict:
    """{module: rank upper bound} of the lineage's last handle, or {'_unknown': reason}. Union semantics: an op that
    adds a direction adds rank 1 (scale_singular: one per factor != 1); combine / interpolate / ties sum ranks
    (capped); drop / scale(0) / truncate_rank(0) remove the selected modules."""
    if not lineage:
        return {"_unknown": "no lineage"}
    vmemo = {} if _vmemo is None else _vmemo           # one simulation per loaded version (the log is a DAG)
    by = {n["h"]: n for n in lineage}
    memo: dict = {}

    def val(h, depth=0):
        h = _lineage_handle(h)
        if h in memo:
            return memo[h]
        n = by.get(h)
        if n is None or depth > 400:
            return {"_unknown": f"handle {h} not in the lineage"}
        a = n.get("args") or {}
        op = n["op"]
        lo = lambda k: val(a[k] if isinstance(a.get(k), str) else (a.get(k) or {}).get("lora"), depth + 1)  # noqa: E731
        if op in ("new_lora", "new_edit"):
            out = {}
        elif op == "load_edit":
            inner = (n.get("loaded") or {}).get("lineage")
            if not inner:
                out = {"_unknown": f"load_edit({a.get('name')!r}) without lineage"}
            else:
                vk = _vkey(n)
                if vk not in vmemo:
                    vmemo[vk] = {"_unknown": "cyclic load"}
                    vmemo[vk] = simulate(inner, rank_cap, vmemo)
                out = dict(vmemo[vk])
        elif op in ADD_OPS:
            base = lo("target" if op == "project_out" else "lora")
            if "_unknown" in base:
                out = base
            else:
                out = dict(base)
                m = a.get("module")
                inc = 1
                if op == "scale_singular":
                    f = a.get("factors")
                    f = f if isinstance(f, list) else [f]
                    inc = sum(1 for x in f if x != 1) or 0
                out[m] = min(rank_cap, out.get(m, 0) + inc)
        elif op in ("scale", "drop", "truncate_rank", "intruder_scale", "relchange_prune", "orthogonalize"):
            base = lo("lora")
            out = dict(base)
            if "_unknown" not in base:
                if op == "drop" or (op == "scale" and a.get("s") == 0) or (op == "truncate_rank" and a.get("k") == 0):
                    for m in _selected(list(out), a.get("modules")):
                        out.pop(m, None)
                elif op == "truncate_rank":
                    for m in _selected(list(out), a.get("modules")):
                        out[m] = min(out[m], int(a.get("k") or 0))
        elif op in ("combine", "ties", "interpolate"):
            if op == "interpolate":
                hs, ws = [a.get("a"), a.get("b")], None
                lam = a.get("lam")
                if lam == 0:
                    hs = hs[:1]
                elif lam == 1:
                    hs = hs[1:]
            else:
                try:
                    hs = _lineage_loras(a.get("loras"))
                except ValueError as e:
                    return {"_unknown": str(e)}
                ws = a.get("weights")
            out = {}
            for k, child in enumerate(hs):
                if isinstance(ws, list) and k < len(ws) and ws[k] == 0:
                    continue
                v = val(child, depth + 1)
                if "_unknown" in v:
                    out = v
                    break
                for m, r in v.items():
                    out[m] = min(rank_cap, out.get(m, 0) + r)
        else:
            out = {"_unknown": f"op {op} not simulated"}
        memo[h] = out
        return out
    return val(lineage[-1]["h"])


LIN_READ_MAX_NODES = 20000            # read-side caps, enforced DURING traversal (audit round 2)
LIN_READ_MAX_BYTES = 4_000_000


class LineageTooLarge(Exception):
    pass


def _vkey(n: dict):
    ld = n.get("loaded") or {}
    return ld.get("version") or ("id", id(ld.get("lineage")))


def flatten(lineage: list, depth: int = 0, _seen: set | None = None, _budget: list | None = None) -> list:
    """Every op record of a lineage with the spliced (load_edit) lineages expanded before their load node. The
    compact log is a DAG (a version may be loaded several times, by several versions): each loaded version is
    expanded ONCE (memoized by version id), later loads of it contribute their load node only, so the result is
    linear in the number of distinct nodes. Node / byte caps are enforced while traversing: LineageTooLarge."""
    seen = set() if _seen is None else _seen
    budget = [LIN_READ_MAX_NODES, LIN_READ_MAX_BYTES] if _budget is None else _budget
    out = []
    for n in lineage or []:
        if n.get("op") == "load_edit" and depth < 50:
            k = _vkey(n)
            if k not in seen:
                seen.add(k)
                out += flatten((n.get("loaded") or {}).get("lineage") or [], depth + 1, seen, budget)
        budget[0] -= 1
        budget[1] -= len(json.dumps(n.get("args") or {}, default=str)) + 32
        if budget[0] < 0 or budget[1] < 0:
            raise LineageTooLarge(f"lineage exceeds {LIN_READ_MAX_NODES} nodes / {LIN_READ_MAX_BYTES} bytes")
        out.append(n)
    return out


def lineage_facts(lineage: list) -> dict:
    """Facts of a lineage for the card / ledger / diagnostics: ops, load chain, acts modules and the number of items
    whose activations made the directions, svd modules."""
    flat = flatten(lineage)
    ops = [n["op"] for n in flat]
    items, acts_mods, svd_mods = set(), set(), set()
    unknown_items = False
    for n in flat:
        a = n.get("args") or {}
        if n["op"] == "acts":
            acts_mods.add(a.get("module"))
            if n.get("items") is None:
                unknown_items = True
            else:
                items |= set(n["items"])
        if n["op"] == "svd":
            svd_mods.add(a.get("module"))
    loads = [(n.get("args") or {}).get("name") for n in flat if n["op"] == "load_edit"]
    sim = simulate(lineage)
    return {"n_ops": len(flat), "ops": sorted(set(ops)), "build_ops": sorted(set(ops) & BUILD_OPS),
            "loads": loads, "acts_modules": sorted(x for x in acts_mods if x), "svd_modules": sorted(x for x in svd_mods if x),
            "n_items_directions": None if (unknown_items and not items) else len(items),
            "items_partly_unknown": unknown_items, "simulated": sim}


def render_lineage(lineage: list, max_lines: int = 80) -> str:
    """Compact op log (no item ids: their count only)."""
    lines = []
    for n in flatten(lineage):
        a = dict(n.get("args") or {})
        if n["op"] == "acts":
            a.pop("ids", None)
            a["n_items"] = n.get("n_items")
        if n["op"] == "load_edit":
            a = {"name": a.get("name")}
        txt = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)[:80]}" for k, v in a.items())
        lines.append(f"{n['h']} = {n['op']}({txt})")
    if len(lines) > max_lines:
        lines = lines[:max_lines // 2] + [f"... {len(lines) - max_lines} more ops ..."] + lines[-max_lines // 2:]
    return "\n".join(lines)


# ================================================================ slice <-> artifact: replay inside the editor's sandbox
REPLAY_ENV = "RSE_TRACE_REPLAY"          # "0" skips the replay (the leg is then unverifiable)


class MockAPI:
    def __init__(self, mods, ids):
        self._mods = mods
        self._info = {m["module"]: m for m in mods}
        self._ids = list(ids)
        self._n = 0
        self._h = {}
        self._saved = {}
        self.unsupported = set()
        self.litmap = {}

    def _new(self, p, o):
        self._n += 1
        h = f"{p}{self._n}"
        self._h[h] = o
        return h

    def _lora(self, h):
        if isinstance(h, dict):
            h = h.get("lora") or h.get("edit")
        h = self.litmap.get(h, h)
        o = self._h.get(h)
        if not o or o[0] != "lora":
            raise KeyError(f"unknown handle {h!r}")
        return dict(o[1])

    def _mod(self, m):
        if m not in self._info:
            raise KeyError(f"unknown module {m!r}")
        return self._info[m]

    def _vec(self, ref):
        if isinstance(ref, list):
            return len(ref)
        if not isinstance(ref, str) or "." not in ref:
            raise ValueError(f"bad vector reference {ref!r}")
        h, f = ref.split(".", 1)
        h = self.litmap.get(h, h)
        o = self._h.get(h)
        if o is None:
            raise ValueError(f"bad vector reference {ref!r}")
        if o[0] == "acts":
            inf = self._info[o[1]]
            return inf["out"] if f == "out_mean" else inf["in"]
        if o[0] == "svd":
            inf = self._info[o[1]]
            return inf["out"] if f.startswith("u") else inf["in"]
        if o[0] == "vec":
            return o[1]
        raise ValueError(f"bad vector reference {ref!r}")

    def _newlora(self, d):
        return {"lora": self._new("L", ("lora", {k: min(v, 64) for k, v in d.items() if v > 0}))}

    def _sel(self, modules, keys):
        if modules is None:
            return list(keys)
        if isinstance(modules, str):
            modules = [modules]
        out = []
        for s in modules:
            hit = [m for m in self._info if s in ("all", "*") or m == s or f".{s}." in f".{m}."]
            if not hit:
                raise KeyError(f"unknown selector {s!r}")
            out += hit
        return [m for m in keys if m in out]

    def modules(self, layer=None, leaf=None, group=None):
        return [dict(m) for m in self._mods if (layer is None or m.get("layer") == int(layer))
                and (leaf is None or m.get("leaf") == leaf) and (group is None or m.get("group") == group)]

    def diagnostics(self, module=None, layer=None, top=20, sort="w_norm"):
        rows = [dict(m) for m in self._mods]
        if module is not None:
            rows = [r for r in rows if r["module"] == module]
        if layer is not None:
            rows = [r for r in rows if r.get("layer") == int(layer)]
        if sort:
            rows = sorted(rows, key=lambda r: -(r.get(sort) if isinstance(r.get(sort), (int, float)) else 0))
        return rows[:int(top)] if top else rows

    def train_ids(self, n=None):
        return self._ids[:int(n)] if n else list(self._ids)

    def train_example(self, id):  # noqa: A002
        return {"prompt": "p", "target": "t", "source": "gold"}

    def screen_results(self, ids=None, filter="all", limit=50, offset=0):  # noqa: A002
        self.unsupported.add("screen_results values synthetic")
        pool = self._ids
        if filter == "wrong":
            pool = pool[0::3]
        elif filter == "right":
            pool = pool[1::3]
        elif filter == "unstable":
            pool = pool[2::3]
        if ids is not None:
            pool = [ids] if isinstance(ids, str) else list(ids)
        sc = {"wrong": [0.0] * 4, "right": [1.0] * 4}.get(filter, [1.0, 0.0, 0.0, 1.0])
        return [{"id": i, "prompt": "p", "gold": "1", "scores": list(sc), "answers": ["1", None, "2", "1"],
                 "finish": ["stop", "length", "stop", "stop"], "lengths": [1000, 5000, 1200, 900],
                 "cut": [None, "thinking", None, None]} for i in pool[int(offset):int(offset) + int(limit)]]

    def screen_output(self, id, sample=0, offset=0):  # noqa: A002
        return {"text": "x", "total_chars": 1, "next_offset": None, "score": 0.0, "answer": None, "finish": "stop",
                "has_thinking": True, "cut": None}

    def budget(self):
        return {"spent": 0.0, "left": 1000.0, "program_seconds_left": 1000.0, "explore_gpu_seconds_left": 300.0}

    def stack(self):
        return []

    def tensors(self, layer=None, pattern=None):
        return [{"name": m + ".weight", "shape": [self._info[m]["out"], self._info[m]["in"]], "dtype": "bf16",
                 "editable": True} for m in self._info]

    def acts(self, module, ids=None, k=4, source="prompt", sample=0):
        self._mod(module)
        return {"handle": self._new("A", ("acts", module)), "in_norm": 1.0, "out_norm": 1.0,
                "pc_var": [0.5 / (i + 1) for i in range(int(k))], "tokens": 100}

    def svd(self, module, k=8):
        inf = self._mod(module)
        return {"handle": self._new("S", ("svd", module, int(k))), "S": [10.0 / (i + 1) for i in range(int(k))],
                "shape": [inf["out"], inf["in"]]}

    def direction(self, a, b):
        sa, sb = self._vec(a), self._vec(b)
        if sa != sb:
            raise ValueError("vectors of different length")
        return {"vector": self._new("T", ("vec", sa)) + ".dir", "size": sa, "norm": 1.0}

    def unit(self, ref):
        s = self._vec(ref)
        return {"vector": self._new("T", ("vec", s)) + ".unit", "size": s, "norm": 1.0}

    def output_matrices(self, layer):
        return [{"module": m["module"], "kind": m.get("leaf"), "shape": [m["out"], m["in"]]} for m in self._mods
                if m.get("layer") == int(layer) and m.get("leaf") in ("o_proj", "out_proj", "down_proj")]

    def new_lora(self):
        return self._newlora({})

    def from_direction(self, lora, module, direction, key, alpha=1.0):
        d = self._lora(lora)
        inf = self._mod(module)
        if self._vec(direction) != inf["out"] or self._vec(key) != inf["in"]:
            raise ValueError("vector size mismatch")
        d[module] = d.get(module, 0) + 1
        return self._newlora(d)

    def rank1(self, lora, module, u, v, s=1.0):
        d = self._lora(lora)
        inf = self._mod(module)
        if self._vec(u) != inf["out"] or self._vec(v) != inf["in"]:
            raise ValueError("vector size mismatch")
        d[module] = d.get(module, 0) + 1
        return self._newlora(d)

    def scale_singular(self, lora, module, svd, idx, factors):
        d = self._lora(lora)
        self._mod(module)
        if isinstance(svd, dict):
            svd = svd.get("handle")
        o = self._h.get(self.litmap.get(svd, svd))
        if not o or o[0] != "svd" or o[1] != module:
            raise KeyError(f"unknown svd handle {svd!r}")
        idx = [idx] if isinstance(idx, int) else list(idx)
        fs = factors if isinstance(factors, (list, tuple)) else [factors] * len(idx)
        d[module] = d.get(module, 0) + sum(1 for f in fs if f != 1)
        return self._newlora(d)

    def scale(self, lora, s, modules=None):
        d = self._lora(lora)
        if s == 0:
            for m in self._sel(modules, list(d)):
                d.pop(m, None)
        return self._newlora(d)

    def interpolate(self, a, b, lam):
        da, db = self._lora(a), self._lora(b)
        if lam == 0:
            return self._newlora(da)
        if lam == 1:
            return self._newlora(db)
        for m, r in db.items():
            da[m] = da.get(m, 0) + r
        return self._newlora(da)

    def combine(self, loras, weights=None):
        out = {}
        ws = weights or [1.0] * len(loras)
        for x, w in zip(loras, ws):
            if w == 0:
                continue
            for m, r in self._lora(x).items():
                out[m] = out.get(m, 0) + r
        return self._newlora(out)

    def drop(self, lora, modules):
        d = self._lora(lora)
        for m in self._sel(modules, list(d)):
            d.pop(m, None)
        return self._newlora(d)

    def truncate_rank(self, lora, k, modules=None):
        d = self._lora(lora)
        for m in self._sel(modules, list(d)):
            d[m] = min(d[m], int(k))
        return self._newlora(d)

    def intruder_scale(self, lora, lam=0.5, eps=0.3, k0=32, modules=None):
        return self._newlora(self._lora(lora))

    def relchange_prune(self, lora, frac=0.03, modules=None):
        return self._newlora(self._lora(lora))

    def orthogonalize(self, lora, against="stack"):
        return self._newlora(self._lora(lora))

    def ties(self, loras, weights=None, density=0.2):
        return self.combine(loras, weights)

    def project_out(self, target, module, u, alpha=1.0):
        d = self._lora(target)
        self._mod(module)
        d[module] = d.get(module, 0) + 1
        return self._newlora(d)

    def tensor_compute(self, *a, **k):
        self.unsupported.add("tensor_compute")
        raise RuntimeError("replay: tensor_compute is not simulated")

    def inspect(self, lora):
        d = self._lora(lora)
        rows = [{"module": m, "rank": r, "norm": 0.1, "rel_norm": 0.01} for m, r in list(d.items())[:8]]
        return {"modules": len(d), "max_rank": max(d.values(), default=0), "check_ok": True, "check_errors": [],
                "top_rel_norm": rows, "total_rel_norm": 0.01 * len(d) ** 0.5, "intruder_mean": 0.5 if d else None}

    def save_edit(self, handle, name):
        d = self._lora(handle)
        self._saved[name] = d
        return {"name": name, "kind": "lora", "modules": len(d), "max_rank": max(d.values(), default=0)}

    def load_edit(self, name):
        if name not in self._saved:
            raise KeyError(f"no saved object {name!r}")
        return self._newlora(self._saved[name])

    def list_edits(self):
        return [{"name": k, "kind": "lora", "modules": len(v), "max_rank": max(v.values(), default=0),
                 "created": ""} for k, v in self._saved.items()]

    def drop_edit(self, name):
        self._saved.pop(name, None)
        return {"dropped": name}

    def compare(self, *a, **k):
        return {}

    def train_loss(self, *a, **k):
        return {"loss": 1.0, "parent_loss": 1.0, "delta": 0.0, "n": 64}

    # ---- replay plumbing (parent side): literal handle binding and the result
    def rse_bind_literal(self, lit, value=None):
        v = value.get("lora") if isinstance(value, dict) and "lora" in value else value
        if isinstance(v, str):
            self.litmap[lit] = v
        return {"bound": isinstance(v, str)}

    def rse_result(self, value):
        self._result = self._lora(_lineage_handle(value))
        return {"resolved": True}


REPLAY_TOOLS = ("modules", "diagnostics", "train_ids", "train_example", "screen_results", "screen_output", "budget",
                "stack", "tensors", "acts", "svd", "direction", "unit", "output_matrices", "new_lora", "from_direction",
                "rank1", "scale_singular", "scale", "interpolate", "combine", "drop", "truncate_rank", "intruder_scale",
                "relchange_prune", "orthogonalize", "ties", "project_out", "inspect", "save_edit", "load_edit",
                "list_edits", "drop_edit", "compare", "train_loss", "rse_bind_literal", "rse_result")


def replay_kernel(work: Path):
    """The replay sandbox: rsicore.sandbox.Kernel with the editor's restrictions (the smoke isolation probe uses this
    exact construction, rse.isolation.replay_probe)."""
    from rsicore.sandbox import Kernel
    return Kernel(Path(work), mem_gb=4, extra_env={})


def sandbox_available() -> tuple[bool, str]:
    """(usable, label): the editor's sandbox (rsicore.sandbox) with network isolation in force."""
    try:
        from rsicore.sandbox import _probe_network_prefix
        _, label = _probe_network_prefix()
    except Exception as e:  # noqa: BLE001
        return False, f"sandbox not importable ({type(e).__name__})"
    if label.startswith("none"):
        return False, label
    return True, label


def replay_groups(rec: dict) -> list[list[dict]]:
    """The kept statements grouped by their original run_python call (audit round 2: the replay keeps the call
    boundaries; statements of one call run as one program, in order). A literal handle printed earlier IN THE SAME
    call and bound before a later statement splits that call there (the binding needs the printed value)."""
    lits = [x for x in rec.get("literals") or [] if x.get("pi") is not None]
    groups: list[list[dict]] = []
    for st in rec.get("slice") or []:
        split = bool(groups) and any(groups[-1][0]["i"] <= li["pi"] < st["i"] for li in lits)
        if groups and groups[-1][-1]["call"] == st["call"] and not split:
            groups[-1].append(st)
        else:
            groups.append([st])
    return groups


def replay(rec: dict, modules: list[dict], train_ids: list | None = None, timeout: float = 120) -> dict | None:
    """Replay the recovered slice in the editor's sandbox (rsicore.sandbox.Kernel, the mechanism run_python uses:
    separate `python -I`, cleared environment, rlimits, audit hook, network isolation); the module-tracking mock api
    answers from this process over the sandbox RPC. {'saved': {module: rank} | None, 'errors', 'unsupported',
    'sandbox'} or None when disabled / impossible (the leg is then unverifiable)."""
    if os.environ.get(REPLAY_ENV, "1") == "0" or not rec.get("slice") or not modules:
        return None
    ok, label = sandbox_available()
    if not ok:
        return {"saved": None, "errors": [f"sandbox unavailable: {label}"], "n_errors": 1, "unsupported": [],
                "sandbox": label, "unavailable": True}
    from rsicore.sandbox import ToolAPI
    mock = MockAPI(modules, list(train_ids or [])[:64] or [f"s/{i}" for i in range(64)])
    api = ToolAPI({})
    for name in REPLAY_TOOLS:
        api.register(name, getattr(mock, name), doc=name)
    work = Path(tempfile.mkdtemp(prefix="rse_replay_"))
    k = replay_kernel(work)
    errs = []
    lits = [x for x in rec.get("literals") or [] if x.get("pi") is not None]
    done = set()
    try:
        for n, grp in enumerate(replay_groups(rec)):
            first = grp[0]
            for li in lits:
                if li["lit"] not in done and li["pi"] < first["i"]:
                    done.add(li["lit"])
                    r = k.run(f"api.rse_bind_literal({li['lit']!r}, ({li['expr']}))", api, timeout_s=timeout,
                              subdir=f"lit{n}")
                    if not r.ok:
                        errs.append(f"literal {li['lit']}: {(r.error or '')[:120]}")
            r = k.run("\n".join(st["src"] for st in grp), api, timeout_s=timeout, subdir=f"s{n}")
            if not r.ok and not any(st.get("failed_call") for st in grp):
                errs.append(f"r{first['r']}: {(r.error or '').splitlines()[0][:160] if r.error else 'error'}")
            if not r.ok and "session restarted" in (r.error or ""):
                errs.append("the sandbox kernel restarted during the replay")
                break
        if rec.get("include_final") and not errs:
            r = k.run(rec["program"] + "\nresult = api.rse_result(main(api))\n", api,
                      timeout_s=timeout, subdir="final")
            if not r.ok:
                errs.append(f"final program: {(r.error or '')[:200]}")
    except Exception as e:  # noqa: BLE001 - a sandbox failure makes the leg unverifiable, never a pass
        return {"saved": None, "errors": [f"sandbox failure: {type(e).__name__}: {str(e)[:200]}"], "n_errors": 1,
                "unsupported": [], "sandbox": label, "unavailable": True}
    finally:
        k.close()
        shutil.rmtree(work, ignore_errors=True)
    d = getattr(mock, "_result", None) if rec.get("include_final") else mock._saved.get(rec["name"])
    return {"saved": d, "errors": errs[:12], "n_errors": len(errs), "unsupported": sorted(mock.unsupported),
            "sandbox": label}


def module_table(gen_dir: Path) -> list[dict]:
    """Module rows (module, layer, leaf, group, out, in) of a run's gen_00/diagnostics.json."""
    p = Path(gen_dir) / "diagnostics.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text())
    rows = d.get("rows") if isinstance(d, dict) else d
    keys = ("module", "layer", "layer_type", "leaf", "group", "out", "in", "block")
    return [{k: r[k] for k in keys if k in r} for r in rows or [] if isinstance(r, dict) and "module" in r]


# ================================================================ slice <-> lineage: static comparison
def _tool_params(op: str) -> list[str]:
    """Parameter names of the Workspace tool `op` (how positional arguments map to the lineage's kwargs)."""
    import inspect
    try:
        from lora_code.tools import Workspace
        return [p for p in inspect.signature(getattr(Workspace, "t_" + op)).parameters if p != "self"]
    except Exception:  # noqa: BLE001
        try:
            return [p for p in inspect.signature(getattr(MockAPI, op)).parameters if p != "self"]
        except Exception:  # noqa: BLE001
            return []


def _literal(n):
    try:
        return ast.literal_eval(n)
    except (ValueError, SyntaxError, TypeError):
        return None


def slice_calls(rec: dict) -> tuple[list[dict], bool]:
    """Build-op call sites of the slice in execution order: [{op, module (literal or None), coefs {k: literal}}],
    and whether the slice is straight-line (no build op inside a loop, comprehension or function body)."""
    out, straight = [], True
    statements = list(rec.get("slice") or [])
    if rec.get("include_final"):
        statements.append({"src": rec["program"], "final_program": True})
    for st in statements:
        try:
            tree = ast.parse(st["src"])
        except SyntaxError:
            return [], False
        loops = _loop_calls(tree)
        funcs = {id(c) for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and not (st.get("final_program") and isinstance(f, ast.FunctionDef) and f.name == "main")
                 for c in ast.walk(f) if isinstance(c, ast.Call)}
        calls = sorted(api_calls(tree), key=lambda c: (c.lineno, c.col_offset))
        for c in calls:
            op = c.func.attr
            if op not in BUILD_OPS:
                continue
            if id(c) in loops or id(c) in funcs:
                straight = False
            params = _tool_params(op)
            kv = {}
            for k, a in enumerate(c.args):
                if k < len(params):
                    kv[params[k]] = a
            for kw in c.keywords:
                if kw.arg:
                    kv[kw.arg] = kw.value
            mod = kv.get("module")
            out.append({"op": op, "module": mod.value if isinstance(mod, ast.Constant) and isinstance(mod.value, str)
                        else None,
                        "coefs": {k: _literal(v) for k, v in kv.items() if k in COEF_KEYS and _literal(v) is not None}})
    return out, straight


def _hnum(h) -> tuple:
    m = re.fullmatch(r"([A-Za-z]+)(\d+)", str(h or ""))
    return (0, int(m.group(2))) if m else (1, 0)


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def static_compare(rec: dict, lineage: list) -> tuple[bool | None, dict]:
    """slice <-> lineage without executing anything: build ops (exact sequence for a straight-line slice, else the
    same op set in the same first-occurrence order), every literal module name and literal coefficient of a slice
    call recorded by a lineage node of the same op, and the same load chain."""
    if rec.get("lineage_from_saved") and rec.get("include_final"):
        return None, {"unverifiable": "saved sidecar covers a loaded edit, not the complete final program"}
    sc, straight = slice_calls(rec)
    nodes = [n for n in flatten(lineage) if n.get("op") in BUILD_OPS]
    if all(_hnum(n.get("h"))[0] == 0 for n in nodes):
        nodes = sorted(nodes, key=lambda n: _hnum(n.get("h")))           # handles are numbered in creation order
    s_ops, l_ops = [c["op"] for c in sc], [n["op"] for n in nodes]
    det = {"slice_build_ops": s_ops, "lineage_build_ops": l_ops, "straight_line": straight, "problems": []}
    if straight:
        if s_ops != l_ops:
            det["problems"].append("build-op sequence differs")
    else:
        first = lambda xs: list(dict.fromkeys(xs))   # noqa: E731
        if set(s_ops) != set(l_ops) or first(s_ops) != first(l_ops):
            det["problems"].append("build-op set / first-occurrence order differs")
    for c in sc:
        same_op = [n for n in nodes if n["op"] == c["op"]]
        if c["module"] is not None and not any((n.get("args") or {}).get("module") == c["module"] for n in same_op):
            det["problems"].append(f"{c['op']}: literal module {c['module']} not in the lineage")
        for k, v in c["coefs"].items():
            if not any(_same((n.get("args") or {}).get(k), v) for n in same_op):
                det["problems"].append(f"{c['op']}: literal {k}={v!r} not in the lineage")
    s_loads = sorted({x["name"] for x in rec.get("loads") or []})
    l_loads = {x for x in lineage_facts(lineage)["loads"] if x}
    if "program_loads" in rec and not rec.get("lineage_from_saved"):
        s_loads = sorted(set(s_loads) | set(rec["program_loads"]))
        l_loads = sorted(l_loads)
    else:
        l_loads = sorted(l_loads - {rec.get("name")})
    det.update(slice_loads=s_loads, lineage_loads=l_loads)
    if s_loads != l_loads:
        det["problems"].append("load chain differs")
    return (not det["problems"]), det


# ================================================================ three-way check
def _layers(mods) -> list[int]:
    out = set()
    for m in mods:
        p = str(m).split(".")
        if len(p) > 1 and p[0] == "layers" and p[1].isdigit():
            out.add(int(p[1]))
    return sorted(out)


def _types(mods) -> set:
    return {".".join(str(m).split(".")[2:]) for m in mods}


def three_way(rec: dict, lineage: list | None, artifact: dict | None, rep: dict | None) -> dict:
    """{slice_lineage, lineage_artifact, slice_artifact: True | False | None (unverifiable), detail, flag, pass}.
    artifact = rse.collect.edit_facts (modules, layers, max_rank, rank_of) or None. pass = all three True."""
    det = {}
    sl = la = sa = None
    lf = lineage_facts(lineage) if lineage else None
    if lf is not None and rec.get("recovered"):
        sl, det["slice_lineage"] = static_compare(rec, lineage)
    elif rec.get("recovered"):
        det["slice_lineage"] = {"unverifiable": "no sandbox lineage"}
    if lf is not None and artifact:
        sim = lf["simulated"]
        if "_unknown" in sim:
            det["lineage_artifact"] = {"unverifiable": sim["_unknown"]}
        else:
            am = set(artifact.get("modules") or [])
            rk = artifact.get("rank_of") or {}
            rank_ok = all(int(rk.get(m, 0)) <= int(sim.get(m, 0)) for m in am) if rk else \
                int(artifact.get("max_rank") or 0) <= max(sim.values(), default=0)
            la = set(sim) == am and rank_ok
            det["lineage_artifact"] = {"lineage_layers": _layers(sim), "artifact_layers": _layers(am),
                                       "lineage_types": sorted(_types(sim)), "artifact_types": sorted(_types(am)),
                                       "per_module_rank_checked": bool(rk), "rank_within_bound": bool(rank_ok),
                                       "modules_only_in_lineage": sorted(set(sim) - am)[:8],
                                       "modules_only_in_artifact": sorted(am - set(sim))[:8]}
    elif artifact and lf is None:
        det["lineage_artifact"] = {"unverifiable": "no sandbox lineage"}
    if rec.get("recovered") and artifact:
        if rep is None:
            det["slice_artifact"] = {"unverifiable": "replay skipped"}
        elif rep.get("unavailable") or rep.get("saved") is None or rep.get("n_errors") or \
                set(rep.get("unsupported") or []) - {"screen_results values synthetic"}:
            det["slice_artifact"] = {"unverifiable": (rep.get("errors") or ["no saved object"])[:2] +
                                     sorted(rep.get("unsupported") or [])[:3]}
        else:
            am = set(artifact.get("modules") or [])
            sa = set(rep["saved"]) == am
            det["slice_artifact"] = {"replay_layers": _layers(rep["saved"]), "artifact_layers": _layers(am),
                                     "replay_types": sorted(_types(rep["saved"])), "artifact_types": sorted(_types(am)),
                                     "sandbox": rep.get("sandbox")}
    if not rec.get("needs_trace"):
        flag = None
    elif not rec.get("recovered"):
        flag = FLAG_UNVERIFIED if rec.get("degraded") else FLAG_NONE     # degraded: lineage-only, not "not recovered"
    elif False in (sl, la, sa):
        flag = FLAG_BAD
    elif None in (sl, la, sa):
        flag = FLAG_UNVERIFIED
    else:
        flag = FLAG_OK
    ok = bool(rec.get("recovered") and sl is True and la is True and sa is True)
    return {"slice_lineage": sl, "lineage_artifact": la, "slice_artifact": sa, "detail": det, "flag": flag,
            "pass": ok, "show": "slice+lineage" if ok else ("lineage" if rec.get("needs_trace") else "program")}


# ================================================================ one candidate
def candidate_trace(gen_dir: Path, thread: int, cid: str, program: str, artifact: dict | None,
                    replay_on: bool = True) -> dict:
    """Trace of one candidate (collect): the recovered slice, the lineage of its final LoRA (gen_00/lineage/<cid>.json,
    else the sidecar of the loaded name), the three-way check and the text shown to editors."""
    gen_dir = Path(gen_dir)
    calls = load_calls(gen_dir / "editor" / f"thread_{thread}.jsonl")
    rec = recover(calls, program or "")
    raw, lsrc = None, None
    lp = gen_dir / "lineage" / f"{cid}.json"
    if lp.exists():
        raw, lsrc = json.loads(lp.read_text()), str(lp.name)
    elif rec.get("name"):
        sp = gen_dir / "saved" / cid / f"{rec['name']}.lineage.json"
        if sp.exists():
            raw, lsrc = json.loads(sp.read_text()), f"saved/{cid}/{sp.name}"
            rec["lineage_from_saved"] = True
    lineage = expand_lineage(raw)
    too_large = None
    if lineage:
        try:
            flatten(lineage)
        except LineageTooLarge as e:
            lineage, too_large = None, str(e)
    rep = None
    if replay_on and rec.get("recovered") and artifact:
        train_ids = None
        tp = gen_dir / "train_data.json"
        if tp.exists():
            try:
                train_ids = list(json.loads(tp.read_text()).keys())
            except (ValueError, AttributeError):
                train_ids = None
        rep = replay(rec, module_table(gen_dir), train_ids)
    chk = three_way(rec, lineage or None, artifact, rep)
    lf = lineage_facts(lineage) if lineage else None
    if lf is not None:
        lf = {k: v for k, v in lf.items() if k != "simulated"}
    return {"cls": rec["cls"], "loaded_name": rec.get("name"), "needs_trace": rec["needs_trace"],
            "recovered": rec["recovered"], "notes": rec["notes"][:12], "slice_code": rec.get("code") or "",
            "slice_tokens": rec.get("tokens"), "slice_rounds": sorted({s["r"] for s in rec["slice"]}),
            "literals": [{k: v for k, v in x.items() if k != "pi"} for x in rec.get("literals") or []],
            "loads": rec.get("loads"), "lineage_source": lsrc,
            "lineage_truncated": bool(isinstance(raw, dict) and raw.get("truncated")) or bool(too_large),
            "lineage_too_large": too_large,
            "lineage_facts": lf, "lineage_text": render_lineage(lineage) if lineage else "",
            "replay": None if rep is None else {k: rep.get(k) for k in ("errors", "n_errors", "unsupported", "sandbox")},
            "check": chk}


def display(program_stripped: str, tr: dict | None) -> str:
    """What editors read as a history program (raw-native) / a ledger entry (attr): the final program, then the
    construction trace (slice + op log when the three-way check passed; the op log only otherwise)."""
    out = [program_stripped.rstrip()]
    if not tr or not tr.get("needs_trace"):
        return out[0] + "\n"
    chk = tr.get("check") or {}
    flag = chk.get("flag")
    if chk.get("pass") and "# --- final program\n" in (tr.get("slice_code") or ""):
        out = []  # The verified slice already contains the complete final program.
    out.append(f"# ===== construction trace (script-recovered; check: {flag}) =====")
    if chk.get("pass") and chk.get("show") == "slice+lineage" and tr.get("slice_code"):
        out.append("# code that built the loaded edit, from the session's exploration calls:")
        out.append(tr["slice_code"].rstrip())
    elif flag == FLAG_BAD:
        out.append("# the recovered code disagrees with what was actually built (轨迹与实际不符); the sandbox op log only:")
    elif flag == FLAG_UNVERIFIED:
        out.append("# the recovered code could not be verified against the sandbox events (无法核验); the sandbox op "
                   "log only:")
    else:
        out.append("# the code could not be recovered from the session log; the sandbox op log only:")
    if tr.get("lineage_text"):
        out.append("# sandbox op log of the submitted edit (op(args); item ids omitted, their count shown):")
        out.append("\n".join("# " + x for x in tr["lineage_text"].splitlines()))
    elif chk.get("show") != "slice+lineage":
        out.append("# (no sandbox op log was recorded for this candidate)")
    return "\n".join(out) + "\n"


def trace_text(row: dict) -> str:
    """The object of program similarity / repeat rate / note consistency (plan §3.2): final program + trace code."""
    tr = row.get("trace") or {}
    prog = row.get("program_stripped") or ""
    parts = [prog]
    if tr.get("needs_trace"):
        if (tr.get("check") or {}).get("pass"):
            if "# --- final program\n" in (tr.get("slice_code") or ""):
                parts = []
            parts.append(tr.get("slice_code") or "")
        parts.append(tr.get("lineage_text") or "")
    return "\n".join(parts)


def trace_ops(row: dict) -> list[str]:
    """VERIFIED construction ops of a candidate: its final program's api calls, the sandbox lineage's ops (actual
    events), and the recovered slice's calls only when the three-way check passed."""
    tr = row.get("trace") or {}
    ops = set(row.get("program_tools") or [])
    if (tr.get("check") or {}).get("pass"):
        ops |= set(re.findall(r"\bapi\.(\w+)\s*\(", tr.get("slice_code") or ""))
    ops |= set((tr.get("lineage_facts") or {}).get("ops") or [])
    return sorted(ops)


# ================================================================ offline run over a data dir (regression / report)
def run_dir(root: Path, runs: tuple = ("rse_smoke_hist", "rse_smoke_main", "rse_hist", "rse_main"),
            replay_on: bool = True) -> list[dict]:
    """Trace every session of the given run dirs under root (iter-0 data layout: <root>/<run>/gen_00/...)."""
    out = []
    for run in runs:
        gd = Path(root) / run / "gen_00"
        if not gd.exists():
            continue
        cands = {}
        if (gd / "candidates.jsonl").exists():
            for x in (gd / "candidates.jsonl").read_text().splitlines():
                if x.strip():
                    d = json.loads(x)
                    cands[int(d.get("thread", 0))] = d
        for tp in sorted((gd / "editor").glob("thread_*.jsonl"), key=lambda p: int(p.stem.split("_")[1])):
            t = int(tp.stem.split("_")[1])
            cid = f"g00_t{t}_s00"
            pp = gd / "programs" / f"{cid}.py"
            prog = pp.read_text() if pp.exists() else ""
            art = artifact_from_groups(((cands.get(t) or {}).get("artifact") or {}))
            tr = candidate_trace(gd, t, cid, prog, art, replay_on=replay_on)
            out.append({"run": run, "thread": t, **tr})
    return out


def artifact_from_groups(art: dict) -> dict | None:
    """Module set of a built candidate from its candidates.jsonl artifact (edit.groups: type, layers '3,7,9-11',
    rank '1' | '1-3'); None when there is no artifact."""
    groups = (art.get("edit") or {}).get("groups")
    if not groups:
        return None
    mods = []
    for g in groups:
        for part in str(g.get("layers", "")).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-")
                rng = range(int(a), int(b) + 1)
            else:
                rng = [int(part)]
            mods += [f"layers.{x}.{g['type']}" for x in rng]
    return {"modules": sorted(mods), "layers": _layers(mods), "max_rank": int(art.get("max_rank") or 0)}  # no per-module rank


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        res = run_dir(Path(sys.argv[1]))
        for r in res:
            c = r["check"]
            print(r["run"], r["thread"], r["cls"], r["loaded_name"], "recovered" if r["recovered"] else
                  ("-" if not r["needs_trace"] else "NOT RECOVERED"), c["flag"], c["slice_artifact"],
                  r["slice_rounds"], r["notes"][:2])
