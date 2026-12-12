"""The session data view of an rchain chain (spec section 11): R/view/ is the RSI_DATA_VIEW of every editor session
launch, so the sessions' baseline, training examples and in-launch screen read exactly the screen role and nothing
else (rse.items s_view layout; evallib / rsicore.draws / lora_code take their data root from RSI_DATA_VIEW).

    view/processed/<dataset>.jsonl          screen rows only (split_pool 'pool')
    view/processed/<eval|test>.jsonl        empty (the launch's draw excludes nothing else)
    view/splits/<dataset>/pool.json         the sorted screen ids
    view/splits/<eval|test>/pool.json       []
    view/splits/MANIFEST.json               {rchain_view: true, ids_sha256}
    view/manifest.json                      {dataset, domain, ids_sha256, n, files {rel: sha256}, sha256, mock, source}

math  dataset simple_math_pool; rows = the verified E_a role file of rse.items (raw rows as exported, never the pool)
      restricted to the screen ids (E_a minus the known-defective items). Mock: the mock items dir when its E_a file
      verifies, else synthetic rows.
code  dataset simple_code_pool (evallib task taco_verified, grader 'apps'); rows converted from the b32 T_S rows (rse.taco
      items, the LCB prompt): {id, dataset, category, split_pool, prompt, metadata {starter_code, fn_name, testtype,
      platform, difficulty, taco_label}, reference (the first reference solution, else '')}. build() REFUSES unless for
      every id evallib's CodeTask('apps').units(row)[0][1]['messages'] equals the T_S scoring row's messages, so the
      editor's own-sample activations see the exact scoring prompt. Mock: synthetic T_S rows (rse.lcb.items.messages).

code_sandbox_preflight(): the in-launch code screen is graded by evallib's Docker sandbox ('apps' task), which finds
the tests of an id in data/processed/aux/*_tests.jsonl; it refuses unless Docker and the sandbox image are available
and every screen id has a tests line there (ids streamed with a regex, nothing else parsed).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

DATASETS = {"math": ("simple_math_pool", ("simple_math_eval", "simple_math_test")),
            "code": ("simple_code_pool", ("simple_code_eval", "simple_code_test"))}
ID_RE = re.compile(r'"id"\s*:\s*"([^"]+)"')
VERSION = "rchain-view-v1"


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    return _sha_bytes(Path(p).read_bytes())


def _sha_ids(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


# ---------------------------------------------------------------- math rows
def _synthetic_math(ids: list) -> dict:
    return {i: {"id": i, "dataset": "simple_math_pool", "category": "math",
                "prompt": f"Synthetic mock problem {k}: compute {k} + 1.", "reference": str(k + 1), "metadata": {}}
            for k, i in enumerate(sorted(ids))}


def math_rows(ids: list, mock: bool) -> tuple[dict, str]:
    """{id: raw row} of the screen ids from the verified E_a role file (rse.items), -> (rows, source)."""
    from rse import items as IT
    try:
        IT.verify(roles=("E_a",))
        rows = {}
        want = set(ids)
        for line in IT.role_path("E_a").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["id"] in want:
                    rows[r["id"]] = r
        miss = sorted(want - set(rows))
        if miss:
            raise SystemExit(f"rse.rchain.views: {len(miss)} screen ids are not in the E_a role file (e.g. {miss[0]})")
        return rows, "rse.items E_a role file"
    except SystemExit:
        if not mock:
            raise
    return _synthetic_math(ids), "synthetic (mock)"


# ---------------------------------------------------------------- code rows
def evallib_messages(row: dict) -> list:
    """The messages evallib's 'apps' CodeTask sends for a view row (eval/configs/tasks.yaml templates)."""
    import yaml

    from evallib import common as EC  # noqa: F401  (eval/ on sys.path)
    from evallib import tasks as ET
    cfg = yaml.safe_load((Path(EC.EVAL_DIR) / "configs" / "tasks.yaml").read_text())
    if not ET.TEMPLATES or "lcb_system" not in ET.TEMPLATES:
        ET.TEMPLATES.update(cfg["templates"])
    task_cfg = dict(cfg["tasks"]["taco_verified"], dataset="simple_code_pool")
    if task_cfg.get("grader") != "apps":
        raise SystemExit(f"rse.rchain.views: evallib task taco_verified grades with {task_cfg.get('grader')!r}, not "
                         "'apps': the view's prompt equality cannot be established")
    t = ET.CodeTask("simple_code_pool", task_cfg)
    return t.units(row)[0][1]["messages"]


def code_view_row(ts_row: dict, reference: str = "") -> dict:
    """A b32 T_S scoring row (rse.taco.items format) -> an evallib simple_code_pool row."""
    m = ts_row.get("metadata") or {}
    return {"id": ts_row["id"], "dataset": "simple_code_pool", "category": "code", "split_pool": "pool",
            "prompt": ts_row["prompt"],
            "metadata": {"starter_code": m.get("starter_code") or "", "fn_name": m.get("fn_name"),
                         "testtype": m.get("testtype"), "platform": m.get("platform"),
                         "difficulty": m.get("difficulty"), "taco_label": (m.get("taco") or {}).get("label")},
            "reference": reference or ""}


def check_code_rows(view_rows: dict, ts_rows: dict) -> list:
    """Ids whose evallib messages differ from the T_S scoring messages (empty = every prompt equal)."""
    return sorted(i for i, r in view_rows.items() if evallib_messages(r) != ts_rows[i]["messages"])


def _mock_ts_rows(ids: list) -> dict:
    from rse.lcb import items as LI
    out = {}
    for k, i in enumerate(sorted(ids)):
        sc = "class Solution:\n    def solve(self, x):\n        pass\n" if k % 40 == 0 else ""
        prompt = f"Synthetic mock problem {k}. Read n and print n + 1."
        out[i] = {"id": i, "dataset": "taco_verified", "prompt": prompt, "messages": LI.messages(prompt, sc),
                  "reference": i, "metadata": {"starter_code": sc, "fn_name": "solve" if sc else None,
                                               "testtype": "functional" if sc else "stdin",
                                               "platform": i.split("/")[1] if i.count("/") >= 2 else None,
                                               "difficulty": "medium", "taco": {"label": "MEDIUM"}}}
    return out


def _references(ids: list) -> dict:
    """{id: first reference solution} from data/processed/taco/taco_refs.jsonl when present (ids by regex)."""
    from rse.taco import config as TC
    p = TC.processed_dir() / TC.REFS
    if not p.exists():
        return {}
    from rse.taco import sets as TS
    return {i: (v[0] if v else "") for i, v in TS._stream_refs(set(ids), p).items()}


def code_rows(ids: list, mock: bool) -> tuple[dict, str]:
    """{id: view row} of the T_S screen ids, every prompt checked against the T_S scoring messages."""
    ts, src = None, "rse.taco.items T_S (b32)"
    try:
        from rse.b32 import domain as BD
        BD.taco_manifest()
        ts = BD.TacoSource(BD.taco_manifest_path()).load_items("T_S")
    except SystemExit:
        if not mock:
            raise
    if ts is None:
        ts, src = _mock_ts_rows(ids), "synthetic T_S rows (mock)"
    miss = [i for i in ids if i not in ts]
    if miss:
        raise SystemExit(f"rse.rchain.views: {len(miss)} screen ids have no T_S row (e.g. {miss[0]})")
    refs = {} if src.startswith("synthetic") else _references(ids)
    rows = {i: code_view_row(ts[i], refs.get(i, "")) for i in ids}
    bad = check_code_rows(rows, ts)
    if bad:
        raise SystemExit(f"rse.rchain.views: {len(bad)} view rows would render another prompt than the T_S scoring "
                         f"row (e.g. {bad[0]}): refused (the editor's acts must see the exact scoring prompt)")
    return rows, src


# ---------------------------------------------------------------- build / verify
def _files(domain: str, rows: dict, ids: list) -> dict:
    ds, empty = DATASETS[domain]
    body = []
    for i in sorted(ids):
        r = dict(rows[i])
        r["split_pool"] = "pool"
        body.append(json.dumps(r, ensure_ascii=False) + "\n")
    files = {f"processed/{ds}.jsonl": "".join(body), f"splits/{ds}/pool.json": json.dumps(sorted(ids)),
             "splits/MANIFEST.json": json.dumps({"rchain_view": True, "ids_sha256": _sha_ids(ids)})}
    for e in empty:
        files[f"processed/{e}.jsonl"] = ""
        files[f"splits/{e}/pool.json"] = "[]"
    return files


def build(chain_root, domain: str, screen: dict, mock: bool) -> dict:
    """Write R/view/ for the screen role (module doc) -> manifest. An existing view must hold this screen list
    (verified and returned unchanged)."""
    if domain not in DATASETS:
        raise SystemExit(f"rse.rchain.views: unknown domain {domain!r}")
    ids = sorted(screen["ids"])
    if _sha_ids(ids) != screen.get("sha256", _sha_ids(ids)):
        raise SystemExit("rse.rchain.views: the screen ids do not match their sha256")
    v = Path(chain_root) / "view"
    mp = v / "manifest.json"
    if mp.exists():
        man = verify(v)
        if man["ids_sha256"] != _sha_ids(ids) or man["domain"] != domain:
            raise SystemExit(f"rse.rchain.views: {v} holds the view of another screen list / domain: refused")
        return man
    from rse.items import inside_data_tree
    if inside_data_tree(v):
        raise SystemExit(f"rse.rchain.views: refusing to write {v} inside data/")
    rows, src = math_rows(ids, mock) if domain == "math" else code_rows(ids, mock)
    files = _files(domain, rows, ids)
    for rel, text in files.items():
        _write(v / rel, text)
    fs = {rel: _sha_file(v / rel) for rel in sorted(files)}
    man = {"version": VERSION, "dataset": DATASETS[domain][0], "domain": domain, "ids_sha256": _sha_ids(ids),
           "n": len(ids), "files": fs, "sha256": hashlib.sha256(json.dumps(fs, sort_keys=True).encode()).hexdigest(),
           "mock": bool(mock), "source": src, "screen_role": screen.get("role")}
    _write(mp, json.dumps(man, indent=1) + "\n")
    return man


def verify(view_dir) -> dict:
    """The view holds exactly the files its manifest records, unchanged (no row can have been added)."""
    v = Path(view_dir).resolve()
    mp = v / "manifest.json"
    if not mp.exists():
        raise SystemExit(f"rse.rchain.views: {v} is not an rchain view (no manifest.json)")
    man = json.loads(mp.read_text())
    have = {str(p.relative_to(v)): _sha_file(p) for p in sorted(v.rglob("*"))
            if p.is_file() and p.name != "manifest.json"}
    if have != man.get("files"):
        diff = sorted(set(have.items()) ^ set((man.get("files") or {}).items()))[:4]
        raise SystemExit(f"rse.rchain.views: {v} differs from its manifest ({diff})")
    if hashlib.sha256(json.dumps(man["files"], sort_keys=True).encode()).hexdigest() != man.get("sha256"):
        raise SystemExit(f"rse.rchain.views: {mp} was edited (sha256 mismatch)")
    ds = man["dataset"]
    pool = json.loads((v / "splits" / ds / "pool.json").read_text())
    if _sha_ids(pool) != man["ids_sha256"]:
        raise SystemExit(f"rse.rchain.views: {v} pool ids do not match ids_sha256")
    rows = [json.loads(x)["id"] for x in (v / "processed" / f"{ds}.jsonl").read_text().splitlines() if x.strip()]
    if sorted(rows) != sorted(pool) or len(set(rows)) != len(rows):
        raise SystemExit(f"rse.rchain.views: {v} rows are not exactly the pool ids")
    return man


# ---------------------------------------------------------------- code sandbox preflight
def aux_test_ids(aux_dir=None) -> set:
    """Ids with a tests line in data/processed/aux/*_tests.jsonl (the 'apps' sandbox's tests; ids by regex only)."""
    from evallib import common as EC
    d = Path(aux_dir) if aux_dir is not None else Path(EC.ROOT) / "data" / "processed" / "aux"
    out = set()
    for p in sorted(d.glob("*_tests.jsonl")):
        with open(p) as f:
            for line in f:
                m = ID_RE.search(line[:400])
                if m:
                    out.add(m.group(1))
    return out


def code_sandbox_preflight(screen_ids: list, mock: bool, aux_dir=None, docker_check=None) -> dict:
    """Refuse code sessions unless evallib's Docker sandbox and its image are available and every screen id has a
    tests line where the sandbox looks for it (module doc). Mock: nothing checked."""
    if mock:
        return {"mock": True, "checked": False}
    import subprocess
    from evallib.graders import code as EG
    if docker_check is None:
        if not EG.docker_available():
            raise SystemExit("rse.rchain.views: evallib's code sandbox (Docker) is not available on this node: code "
                             "sessions refused (the math chain has no such dependency)")
        if subprocess.run(["docker", "image", "inspect", EG.IMAGE], capture_output=True).returncode != 0:
            raise SystemExit(f"rse.rchain.views: the sandbox image {EG.IMAGE} is not built ({' '.join(EG.build_cmd())})")
    elif not docker_check():
        raise SystemExit("rse.rchain.views: evallib's code sandbox is not available: code sessions refused")
    have = aux_test_ids(aux_dir)
    miss = sorted(set(screen_ids) - have)
    if miss:
        raise SystemExit(f"rse.rchain.views: {len(miss)} of {len(screen_ids)} screen ids have no tests line in "
                         "data/processed/aux/*_tests.jsonl, where evallib's 'apps' sandbox grades the in-launch screen "
                         "(the T_S ids are 'taco/<source>/<id>', the older taco_verified tests are keyed 'taco/<id>'): "
                         "the in-launch screen of a code session could not grade them; refused")
    return {"docker": True, "image": EG.IMAGE, "n_screen": len(screen_ids), "tests_found": len(screen_ids)}
