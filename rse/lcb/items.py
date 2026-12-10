"""LiveCodeBench item files (plan v3.1 §1 "visibility"): L_S and L_E rows for fw01.gen, never a hidden test.

    python -I rse/lcb/cli.py export-items        # ONCE, an explicit CPU step (reads data/processed/lcb_v6.jsonl)
    python -I rse/lcb/cli.py export-items --sync # lcb_00_prepare.sh: verify; (re-)export only after an interrupted
                                                 # export or the recorded one-time rebalance (sync())

Layout of the items dir ($RSE_LCB_ITEMS_DIR, default <repo>/experiment_records/rse_lcb_items):
    manifest.json        SHA-256 of every file + each role's id hash (rse/data/sets_lcb.json) + the tests index hash
                         + the prompt format version
    L_S.jsonl            construction role (the only one candidate construction / an editor may read)
    heldout/L_E.jsonl    evaluation role (scoring processes only)
The sealed role L_T has no item file until the final test step exports it with an unseal record
(export_test_items / load('L_T', unseal=...)); the default path cannot read it.

Row: {id, prompt, messages, reference, metadata}. messages = the official LiveCodeBench generation prompt for chat
models (lcb_runner/prompts/code_generation.py, LMStyle.OpenAIChat: system SYSTEM_MESSAGE_GENERIC + the generic
question template, stdin form or functional form with the starter code), thinking on through the chat template
(fw01.gen sends enable_thinking from the decoding, as in the math setup). reference = the item id: the grader
(rse.lcb.grade) resolves it through the tests index (file, line, offset, sha256 of the raw line), so no test text, public
or hidden, is in `reference`. metadata = platform, difficulty, contest_id, contest_date, starter_code, public_tests,
question_title, fn_name, testtype, errata (LCB ERRATA.md category or null). Hidden tests are never read here (the normalised file does not hold them).

Unseal (L_T): a JSON gate record written by the final gate step, sealed with record_sha256 (sha256 of the body, the
rse.i2.stage1 convention), holding "unseal_test": true and "sealed_sha256" = the manifest's L_T hash, AND the
environment variable RSE_LCB_UNSEAL_TEST=1. check_unseal() verifies both.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from rse import config as C
from rse.lcb import config as L

PROMPT_VERSION = "lcb-oaichat-generic-v1"
ID_RE = re.compile(r'"id"\s*:\s*"([^"]+)"')

# verbatim from eval/third_party/LiveCodeBench/lcb_runner/prompts/code_generation.py (pinned commit 28fef95e);
# rse/tests/test_lcb_data.py checks these strings against the pinned file when it is present
SYSTEM_MESSAGE_GENERIC = ("You are an expert Python programmer. You will be given a question (problem specification) "
                          "and will generate a correct Python program that matches the specification and passes all "
                          "tests.")
FORMATTING_MESSAGE_WITH_STARTER_CODE = ("You will use the following starter code to write the solution to the problem "
                                        "and enclose your code within delimiters.")
FORMATTING_WITHOUT_STARTER_CODE = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not "
                                   "directly test on the sample inputs). Enclose your code within delimiters as follows."
                                   " Ensure that when the python program runs, it reads the inputs, runs the algorithm "
                                   "and writes output to STDOUT.")


def user_prompt(question_content: str, starter_code: str) -> str:
    """lcb_runner get_generic_question_template_answer."""
    prompt = f"### Question:\n{question_content}\n\n"
    if starter_code:
        prompt += f"### Format: {FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


def messages(question_content: str, starter_code: str) -> list:
    return [{"role": "system", "content": SYSTEM_MESSAGE_GENERIC},
            {"role": "user", "content": user_prompt(question_content, starter_code)}]


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def inside_data_tree(p: Path) -> bool:
    from rse import items as IT
    return IT.inside_data_tree(p)


def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


def role_path(role: str, d: Path | None = None) -> Path:
    d = Path(d) if d is not None else L.items_dir()
    if role == "L_S":
        return d / "L_S.jsonl"
    if role == "L_E":
        return d / "heldout" / "L_E.jsonl"
    if role == L.TEST_ROLE:
        return d / "sealed" / "L_T.jsonl"
    raise PermissionError(f"rse.lcb.items: role {role!r} has no item file")


def row_of(r: dict) -> dict:
    """An item row from a normalised lcb_v6 row (public metadata only)."""
    m = r["metadata"]
    meta = {"platform": m["platform"], "difficulty": m["difficulty"], "contest_id": m["contest_id"],
            "contest_date": m["contest_date"], "starter_code": m["starter_code"] or "",
            "public_tests": m["public_tests"], "question_title": m["question_title"], "fn_name": m.get("fn_name"),
            "testtype": m.get("testtype"), "errata": m.get("errata")}
    return {"id": r["id"], "dataset": L.DATASET, "prompt": r["prompt"],
            "messages": messages(r["prompt"], meta["starter_code"]), "reference": r["id"], "metadata": meta}


def _stream(want: dict, src: Path) -> dict:
    """{role: {id: row}} of the wanted ids; lines of other ids (L_T included) are never parsed."""
    rows = {r: {} for r in set(want.values())}
    with open(src) as f:
        for line in f:
            mm = ID_RE.search(line)
            if not mm or mm.group(1) not in want:
                continue
            r = json.loads(line)
            if r["id"] != mm.group(1):
                raise SystemExit(f"rse.lcb.items: the id regex disagrees with the parsed row ({mm.group(1)})")
            rows[want[r["id"]]][r["id"]] = row_of(r)
    return rows


def export(items_dir: Path | None = None, src: Path | None = None, manifest_path: Path | None = None) -> dict:
    """The explicit CPU step: L_S and L_E rows (module doc). Refuses to write inside data/."""
    from rse.lcb import sets as SE
    d = Path(items_dir) if items_dir is not None else L.items_dir()
    if inside_data_tree(d):
        raise SystemExit(f"rse.lcb.items: refusing to write {d} inside data/ (set {L.ITEMS_ENV} elsewhere)")
    m = SE.manifest(manifest_path)
    src = Path(src) if src is not None else L.processed_dir() / L.NORMALISED
    if _sha_file(src) != m["source"]["normalised"]["sha256"]:
        raise SystemExit(f"rse.lcb.items: {src} is not the normalised file the split was made from")
    want = {i: r for r in L.ROLES for i in m["roles"][r]}
    rows = _stream(want, src)
    man = {"version": PROMPT_VERSION, "source": str(src), "source_sha256": m["source"]["normalised"]["sha256"],
           "tests_index_sha256": m["source"]["tests_index"]["sha256"], "roles": {}}
    for r in L.ROLES:
        miss = [i for i in m["roles"][r] if i not in rows.get(r, {})]
        if miss:
            raise SystemExit(f"rse.lcb.items: {len(miss)} {r} ids not in {src}")
    old = d / "manifest.json"
    if old.exists():                      # invalidate first: a killed export leaves no manifest -> verify fails
        old.unlink()
    for r in L.ROLES:
        p = role_path(r, d)
        _write(p, "".join(json.dumps(rows[r][i], ensure_ascii=False) + "\n" for i in sorted(rows[r])))
        man["roles"][r] = {"file": str(p.relative_to(d)), "sha256": _sha_file(p), "ids_sha256": m["sha256"][r],
                           "n": len(rows[r])}
    _write(d / "manifest.json", json.dumps(man, indent=1))
    return man


def verify(items_dir: Path | None = None, roles=L.ROLES, manifest_path: Path | None = None) -> dict:
    """Hash check only: each role file against manifest.json and the split manifest."""
    from rse.lcb import sets as SE
    d = Path(items_dir) if items_dir is not None else L.items_dir()
    m = SE.manifest(manifest_path)
    mp = d / "manifest.json"
    if not mp.exists():
        raise SystemExit(f"rse.lcb.items: {mp} missing (python -I rse/lcb/cli.py export-items, a CPU step)")
    man = json.loads(mp.read_text())
    if man.get("version") != PROMPT_VERSION:
        raise SystemExit(f"rse.lcb.items: {mp} is of prompt format {man.get('version')}, this code {PROMPT_VERSION}")
    if man.get("tests_index_sha256") != m["source"]["tests_index"]["sha256"]:
        raise SystemExit(f"rse.lcb.items: {mp} was exported against another tests index")
    for r in roles:
        e = (man.get("roles") or {}).get(r)
        p = role_path(r, d)
        want = m["sha256"][r] if r in m["roles"] else m["sealed"]["sha256"]
        if not e or not p.exists() or _sha_file(p) != e["sha256"] or e.get("ids_sha256") != want:
            raise SystemExit(f"rse.lcb.items: {p} missing, changed, or not of role {r} of "
                             f"{Path(manifest_path or L.MANIFEST).name}")
    return man


def sync(items_dir: Path | None = None, manifest_path: Path | None = None) -> dict:
    """lcb_00_prepare's item step: verify; export when there is no items manifest (first export, or an export that
    was interrupted: export removes the manifest before it rewrites any file); re-export when the files are stale
    ONLY because of the split manifest's recorded rebalance (every role file unchanged since its export, and each
    stale role's recorded ids hash = the rebalance's 'before' hash of that role). Anything else still fails."""
    from rse.lcb import sets as SE
    d = Path(items_dir) if items_dir is not None else L.items_dir()
    mp = d / "manifest.json"
    if not mp.exists():
        return {"action": "exported", "manifest": export(d, manifest_path=manifest_path)}
    try:
        return {"action": "verified", "manifest": verify(d, L.ROLES, manifest_path)}
    except SystemExit as e:
        m = SE.manifest(manifest_path)
        man = json.loads(mp.read_text())
        rb = m.get("rebalance") or {}
        roles = man.get("roles") or {}
        stale = [r for r in L.ROLES if (roles.get(r) or {}).get("ids_sha256") != m["sha256"][r]]
        ok = bool(rb) and bool(stale) and man.get("version") == PROMPT_VERSION and all(
            role_path(r, d).exists() and _sha_file(role_path(r, d)) == roles[r]["sha256"] for r in L.ROLES
            if r in roles) and all(roles.get(r, {}).get("ids_sha256") == rb["before"].get(r) for r in stale)
        if not ok:
            raise SystemExit(f"{e} (not a stale export of the recorded rebalance: not re-exported)") from None
        return {"action": "re-exported after the recorded rebalance", "stale_roles": stale,
                "manifest": export(d, manifest_path=manifest_path)}


def check_unseal(record_path, manifest_path: Path | None = None) -> dict:
    """The unseal record of the final test step (module doc) -> the verified record; raises PermissionError otherwise."""
    from rse.lcb import sets as SE
    if record_path is None:
        raise PermissionError("rse.lcb.items: L_T is sealed (no unseal record given)")
    if os.environ.get(L.UNSEAL_ENV) != "1":
        raise PermissionError(f"rse.lcb.items: L_T needs {L.UNSEAL_ENV}=1 in addition to the gate record")
    p = Path(record_path)
    if not p.exists():
        raise PermissionError(f"rse.lcb.items: unseal record {p} missing")
    d = json.loads(p.read_text())
    body = {k: v for k, v in d.items() if k != "record_sha256"}
    if _sha(body) != d.get("record_sha256"):
        raise PermissionError(f"rse.lcb.items: {p} is not a sealed record (record_sha256 mismatch)")
    m = SE.manifest(manifest_path)
    if d.get("unseal_test") is not True or d.get("sealed_sha256") != m["sealed"]["sha256"]:
        raise PermissionError(f"rse.lcb.items: {p} does not unseal this L_T (unseal_test / sealed_sha256)")
    return dict(body, _verified=True, _path=str(p))


def export_test_items(unseal, items_dir: Path | None = None, src: Path | None = None,
                      manifest_path: Path | None = None) -> dict:
    """Final test step only: write sealed/L_T.jsonl and add it to manifest.json."""
    from rse.lcb import sets as SE
    rec = check_unseal(unseal, manifest_path)
    t = SE.load_test(rec, manifest_path)
    d = Path(items_dir) if items_dir is not None else L.items_dir()
    man = verify(d, L.ROLES, manifest_path)
    src = Path(src) if src is not None else L.processed_dir() / L.NORMALISED
    rows = _stream({i: L.TEST_ROLE for i in t["ids"]}, src)[L.TEST_ROLE]
    if sorted(rows) != t["ids"]:
        raise SystemExit("rse.lcb.items: L_T rows missing in the normalised file")
    p = role_path(L.TEST_ROLE, d)
    _write(p, "".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in sorted(rows)))
    man["roles"][L.TEST_ROLE] = {"file": str(p.relative_to(d)), "sha256": _sha_file(p), "ids_sha256": t["sha256"],
                                 "n": len(rows), "unsealed_by": rec["_path"]}
    _write(d / "manifest.json", json.dumps(man, indent=1))
    return man["roles"][L.TEST_ROLE]


def load(role: str, items_dir: Path | None = None, unseal=None, manifest_path: Path | None = None) -> dict:
    """{id: row} of L_S or L_E (hash-verified; exactly the role's ids). L_T: only with unseal = the path of a sealed
    gate record (check_unseal) and RSE_LCB_UNSEAL_TEST=1; refused otherwise."""
    from rse.lcb import sets as SE
    d = Path(items_dir) if items_dir is not None else L.items_dir()
    if role == L.TEST_ROLE:
        rec = check_unseal(unseal, manifest_path)
        want = SE.load_test(rec, manifest_path)["ids"]
        verify(d, (L.TEST_ROLE,), manifest_path)
    elif role in L.ROLES:
        want = SE.load(role, manifest_path)["ids"]
        verify(d, (role,), manifest_path)
    else:
        raise PermissionError(f"rse.lcb.items: role {role!r} has no item file (roles {L.ROLES})")
    got = {}
    for x in role_path(role, d).read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            got[r["id"]] = r
    if sorted(got) != sorted(want):
        raise SystemExit(f"rse.lcb.items: the {role} file does not hold exactly the role's ids")
    return got


def tests_index_path() -> Path:
    return L.processed_dir() / L.TESTS_INDEX


def load_tests_index(path: Path | None = None, want_sha: str | None = None) -> dict:
    """{id: {file, line, offset, length, sha256}} (grader only); want_sha: the manifest's tests-index hash."""
    p = Path(path) if path is not None else tests_index_path()
    if want_sha is not None and _sha_file(p) != want_sha:
        raise SystemExit(f"rse.lcb.items: {p} is not the tests index of the split manifest")
    return json.loads(p.read_text())["tests"]


__all__ = ["load", "export", "verify", "sync", "check_unseal", "export_test_items", "messages", "user_prompt", "row_of",
           "load_tests_index", "role_path", "C"]
