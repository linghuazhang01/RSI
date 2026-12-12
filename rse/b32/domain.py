"""The two b32 domains behind one small interface.

    code  construction S = T_S: 600 TACO-Verified problems (rse/data/sets_taco.json, rse.taco; produced on the server
          by scripts/rse/taco_00_prepare.sh), items rse.taco.items, graded by the LCB grader code with the TACO tests
          index and tests dir (rse.taco.items.make_grader). Evaluation E = L_E (282) of LiveCodeBench v6
          (rse/data/sets_lcb.json unchanged), items rse.lcb.items, the LCB tests index. LiveCodeBench v6 is reserved
          for evaluation: L_S is NOT used by generation 1 (never scored, never built from; it stays a fresh evaluation
          set for later generations) and L_T stays sealed (only its hash enters the run lock). One LcbGrader mounts one
          tests dir, so the code health check is two scoring stages: <run>/health (L_E, the selection stage of H / V)
          and <run>/health_s (T_S, construction material). A stage never mixes T_S and L_E.
    math  the DAPO pool of the earlier iterations (rse/data/sets_v1.json): S = E_a, E = E_b, minus the items already
          known to have defective gold answers (rse/i2/data/h_dev_v1.json 'excluded' + the reviewed list
          rse/i2/data/exclusions_v1.json with an exclude judgement; both loaders verify their hashes): today 36 ids
          (21 in E_a, 15 in E_b), so S = 279 and E = 285. Items rse.items (math template), strict grader rse.grading
          (inside rse.i2.score.run). One health stage <run>/health on S u E. The sealed math test list and Hc_pool
          are not used.

Every role's id list is sorted; its sha256 is rse.b32.common.sha_ids (= rse.sets.sha / rse.lcb.sets.sha /
rse.taco.sets.sha). Domain.score refuses any id outside the stage's role (mock runs included).

Mock (laptop) code runs: rse/data/sets_taco.json exists only on the server, so RSE_B32_MOCK_TACO_MANIFEST may name a
synthetic manifest (write_mock_taco_manifest); honoured only with RSE_MOCK=1, and a manifest marked mock is refused
otherwise.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from rse.b32 import common as CM
from rse.b32 import config as K

ROLE_KEYS = ("S", "E")
MOCK_TACO_MANIFEST_ENV = "RSE_B32_MOCK_TACO_MANIFEST"


def _role_key(role: str) -> str:
    if role not in ROLE_KEYS:
        raise SystemExit(f"rse.b32: unknown role {role!r} (roles {ROLE_KEYS})")
    return role


class Domain:
    """Interface (CodeDomain / MathDomain implement every member)."""
    name: str = ""
    dataset: str = ""
    role_names: dict = {}
    prompt_tokens: int = 0

    # ---- ids / items
    def _source_ids(self, role_name: str) -> list:
        raise NotImplementedError

    def _excluded(self) -> set:
        return set()

    def ids(self, role: str) -> dict:
        """{"role", "ids" (sorted), "sha256", "n", "n_source", "excluded" (sorted, of this role), "excluded_sha256"}."""
        rn = self.role_names[_role_key(role)]
        src = sorted(self._source_ids(rn))
        ex = self._excluded()
        exr = sorted(i for i in src if i in ex)
        ids = [i for i in src if i not in ex]
        return {"role": rn, "ids": ids, "sha256": CM.sha_ids(ids), "n": len(ids), "n_source": len(src),
                "excluded": exr, "excluded_sha256": CM.sha_ids(exr) if self._excludes() else None}

    def _excludes(self) -> bool:
        return False

    def score_role(self, role: str) -> str:
        parts = role.split("+")
        if not parts or any(p not in ROLE_KEYS for p in parts) or len(set(parts)) != len(parts):
            raise SystemExit(f"rse.b32: unknown role {role!r} (S, E or S+E)")
        return "+".join(self.role_names[p] for p in parts)

    def _load_items(self, score_role: str) -> dict:
        raise NotImplementedError

    def items(self, role: str) -> dict:
        """{id: row with 'messages'} of 'S', 'E' or 'S+E', restricted to self.ids (excluded math ids dropped). Real
        runs only (mock generation reads no item file)."""
        want = []
        for p in role.split("+"):
            want += self.ids(_role_key(p))["ids"]
        rows = self._load_items(self.score_role(role))
        miss = [i for i in want if i not in rows]
        if miss:
            raise SystemExit(f"rse.b32 {self.name}: {len(miss)} ids of role {role} have no item row (e.g. {miss[0]})")
        return {i: rows[i] for i in want}

    def meta(self, ids: list, mock: bool = False) -> dict:
        return {}

    # ---- health / selection stages
    def health_stages(self) -> list:
        """[(stage dir name, role)] of the health check, the selection stage of E first. Every role in exactly one."""
        return [("health", "S+E")]

    def health_stage(self, role: str) -> str:
        """The health stage dir name that holds role 'S' or 'E'."""
        _role_key(role)
        for st, r in self.health_stages():
            if role in r.split("+"):
                return st
        raise SystemExit(f"rse.b32 {self.name}: no health stage holds role {role}")

    def check_stage_ids(self, role: str, ids: list) -> None:
        """Every id of a scoring stage of `role` ('S', 'E' or 'S+E') belongs to that role (no E id reaches an S
        stage, no S id an E stage; mock runs included)."""
        allowed = set()
        for p in role.split("+"):
            allowed |= set(self.ids(_role_key(p))["ids"])
        bad = sorted(set(ids) - allowed)
        if bad:
            raise SystemExit(f"rse.b32 {self.name}: {len(bad)} id(s) outside role {role} in a stage of that role "
                             f"(e.g. {bad[0]}): refused")

    def check_construction_ids(self, ids: list, s_ids: list, what: str) -> None:
        """Every id that reaches construction is an S id (rse.lcb.build.require_ids_in raises LeakRefused)."""
        from rse.lcb import build as LB
        LB.require_ids_in(ids, s_ids, what)

    def stage_dataset(self, role: str) -> str | None:
        """The dataset tag a scoring stage of `role` records in its stage.json (None: not checked)."""
        return None

    def check_stage_spec(self, spec: dict, role: str, where) -> None:
        """A scoring stage's stage.json spec is of `role` (its scored role name and, where known, its dataset): a
        stage of another role or item source is refused before its samples are read."""
        want = self.score_role(role)
        if spec.get("role") != want:
            raise SystemExit(f"rse.b32 {self.name}: {where} scored role {spec.get('role')!r}, not {want!r}: refused")
        ds = self.stage_dataset(role)
        if ds is not None and spec.get("dataset") != ds:
            raise SystemExit(f"rse.b32 {self.name}: {where} is of dataset {spec.get('dataset')!r}, not {ds!r} (role "
                             f"{want}): refused")

    # ---- run lock / item files
    def lock_core(self, mock: bool, live: bool) -> dict:
        raise NotImplementedError

    def sets_core(self) -> dict:
        out = {}
        for r in ROLE_KEYS:
            d = self.ids(r)
            out[r] = {"role": d["role"], "n": d["n"], "sha256": d["sha256"], "excluded_sha256": d["excluded_sha256"]}
        return out

    def check_items(self, mock: bool) -> dict | None:
        raise NotImplementedError

    def heldout_dir(self) -> Path:
        raise NotImplementedError

    # ---- scoring
    def score(self, stage_dir: Path, *, run_dir: Path, label: str, role: str, ids: list, adapters: list, blocks: dict,
              selection: dict | None, keep_tokens: bool, gpus: list, mock: bool, cap: int, concurrency: int) -> dict:
        raise NotImplementedError

    def records(self, stage_dir: Path, adapter: str):
        from rse.i2 import score as SC2
        return SC2.records(Path(stage_dir), adapter)

    def grading_summary(self, stage_dir: Path) -> dict:
        raise NotImplementedError

    def _fault_counts(self, stage_dir: Path) -> tuple[int, int]:
        """(distinct fault units in grading_faults.jsonl, unresolved units now)."""
        from rse import grading as GR
        d = Path(stage_dir)
        p = d / GR.FAULTS
        units = set()
        if p.exists():
            for r in GR._log(p):
                if r["type"] == "fault":
                    units.add(GR.unit_key(r.get("unit")))
        un = len(GR.unresolved(d)) if p.exists() else 0
        return len(units), un


def _with_blocks(adapters: list, blocks: dict) -> list:
    out = []
    for a in adapters:
        a = dict(a)
        if a["name"] not in blocks:
            raise SystemExit(f"rse.b32: adapter {a['name']} has no seed blocks")
        a["blocks"] = [int(b) for b in blocks[a["name"]]]
        a["samples"] = len(a["blocks"]) * K.BLOCK_N
        out.append(a)
    return out


def taco_manifest_path():
    """The T_S manifest: rse/data/sets_taco.json, or (RSE_MOCK=1 only) $RSE_B32_MOCK_TACO_MANIFEST."""
    v = os.environ.get(MOCK_TACO_MANIFEST_ENV)
    if v:
        if os.environ.get("RSE_MOCK") != "1":
            raise SystemExit(f"rse.b32: {MOCK_TACO_MANIFEST_ENV} is a laptop-only switch (RSE_MOCK=1)")
        return Path(v)
    return None


def taco_manifest() -> dict:
    """rse.taco.sets.manifest (checked), refusing a mock manifest outside RSE_MOCK=1."""
    from rse.taco import sets as TS
    m = TS.manifest(taco_manifest_path())
    if m.get("mock") and os.environ.get("RSE_MOCK") != "1":
        raise SystemExit("rse.b32: the T_S manifest is a synthetic mock manifest: refused outside RSE_MOCK=1")
    return m


MOCK_TACO_DIFFICULTIES = ("medium", "medium_hard", "hard")
MOCK_TACO_FUNCTIONAL_EVERY = 40             # mock: every 40th T_S problem is a functional (codewars) one, the rest stdin


def _mock_taco_row(k: int) -> tuple:
    """(id, metadata) of the k-th synthetic T_S problem: atcoder / codeforces stdin, every
    MOCK_TACO_FUNCTIONAL_EVERY-th a codewars functional problem; TACO difficulty labels cycle."""
    if k % MOCK_TACO_FUNCTIONAL_EVERY == 0:
        plat, tt = "codewars", "functional"
    else:
        plat, tt = ("atcoder", "codeforces")[k % 2], "stdin"
    d = MOCK_TACO_DIFFICULTIES[(k // 2) % len(MOCK_TACO_DIFFICULTIES)]
    return f"taco/{plat}/{100000 + k}", {"difficulty": d, "platform": plat, "testtype": tt, "taco_label": d.upper()}


def write_mock_taco_manifest(path, n: int = 600) -> dict:
    """A synthetic T_S manifest for laptop mock runs (ids taco/<platform>/<k>; no item file, no tests, synthetic
    per-id metadata under 'mock_meta' standing in for rse.taco.items.problems_meta): passes rse.taco.sets.manifest's
    checks and is marked mock (refused outside RSE_MOCK=1)."""
    import hashlib
    from collections import Counter
    from rse.taco import config as TC
    from rse.taco import sets as TS
    rows = dict(_mock_taco_row(k) for k in range(int(n)))
    ids = sorted(rows)
    fake = hashlib.sha256(b"b32 mock taco").hexdigest()
    m = {"version": "mock", "mock": True, "dataset": TC.DATASET, "role": TC.ROLE, "n": len(ids),
         "config_digest": TC.config_digest(), "constants": TC.policy(),
         "source": {"normalised": {"sha256": fake}, "tests_index": {"sha256": fake}, "tests_file": {"sha256": fake}},
         "roles": {TC.ROLE: ids}, "sha256": {TC.ROLE: TS.sha(ids)},
         "id_sha256": {TC.ROLE: sorted(TS.id_hash(i) for i in ids)},
         "hashes": {i: {"stmt": fake, "tests": fake} for i in ids}, "leak_excluded_taco_id_sha256": [],
         "counts": {"testtype": dict(sorted(Counter(r["testtype"] for r in rows.values()).items()))},
         "mock_meta": {i: rows[i] for i in ids}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(m, indent=1) + "\n")
    return m


class TacoSource:
    """The T_S item source of rse.lcb.score.run (source=): TACO items, the LCB grader with the TACO tests index and
    tests dir, TACO metadata. Only role T_S."""
    dataset = "taco_verified"

    def __init__(self, manifest_path=None):
        self.manifest_path = manifest_path

    def _role(self, role: str) -> str:
        if role != "T_S":
            raise SystemExit(f"rse.b32: the TACO source holds only T_S, not {role!r}")
        return role

    def load_items(self, role: str) -> dict:
        from rse.taco import items as TI
        return TI.load(self._role(role), manifest_path=self.manifest_path)

    def make_grader(self, out):
        from rse.taco import items as TI
        return TI.make_grader(False, out, manifest_path=self.manifest_path)

    def meta(self, ids: list, mock: bool = False) -> dict:
        """{id: {difficulty (TACO label, lowercase), platform, testtype, taco_label}} (rse.taco.items.problems_meta;
        rse.lcb.score's cost prior reads difficulty x platform: 'medium_hard' and the TACO-only platforms get its
        neutral prior). Mock: the synthetic manifest's 'mock_meta', else {} when there is no item file."""
        from rse.taco import items as TI
        from rse.taco import sets as TS
        if mock:
            mm = TS.manifest(self.manifest_path).get("mock_meta")
            if mm is not None:
                return {i: dict(mm[i]) for i in ids if i in mm}
        try:
            m = TI.problems_meta(ids, manifest_path=self.manifest_path)
        except SystemExit:
            if mock:
                return {}
            raise
        return {i: {k: r.get(k) for k in ("difficulty", "platform", "testtype", "taco_label")} for i, r in m.items()}


class CodeDomain(Domain):
    name = "code"
    dataset = "lcb_v6"                       # the evaluation dataset; construction: taco_verified (T_S)
    construction_dataset = "taco_verified"
    role_names = {"S": "T_S", "E": "L_E"}
    prompt_tokens = K.PROMPT_TOKENS["code"]

    def _source_ids(self, role_name: str) -> list:
        if role_name == "T_S":
            ids = sorted(taco_manifest()["roles"]["T_S"])
            bad = [i for i in ids if not str(i).startswith("taco/")]
            if bad:
                raise SystemExit(f"rse.b32 code: the T_S manifest holds {len(bad)} id(s) outside the taco/ namespace "
                                 f"(e.g. {bad[0]}): refused")
            return ids
        if role_name == "L_E":
            from rse.lcb import sets as SE
            return list(SE.load(role_name)["ids"])
        raise SystemExit(f"rse.b32 code: role {role_name!r} is not used (S = T_S, E = L_E)")

    def health_stages(self) -> list:
        return [("health", "E"), ("health_s", "S")]

    def score_role(self, role: str) -> str:
        r = super().score_role(role)
        if "+" in r:
            raise SystemExit(f"rse.b32 code: role {role} mixes T_S and L_E (two tests indexes): one stage per role")
        return r

    def stage_dataset(self, role: str) -> str | None:
        """T_S stages are taco_verified (TACO tests index), L_E stages lcb_v6 (LCB tests index)."""
        return TacoSource.dataset if self.score_role(role) == "T_S" else self.dataset

    def _load_items(self, score_role: str) -> dict:
        if score_role == "T_S":
            taco_manifest()
            return TacoSource(taco_manifest_path()).load_items("T_S")
        if score_role == "L_E":
            from rse.lcb import score as LS
            return LS.load_items("L_E")
        raise SystemExit(f"rse.b32 code: no items for role {score_role!r}")

    def meta(self, ids: list, mock: bool = False) -> dict:
        from rse.lcb import sets as SE
        taco = [i for i in ids if str(i).startswith("taco/")]
        lcb = [i for i in ids if not str(i).startswith("taco/")]
        out = {}
        if taco:
            out.update(TacoSource(taco_manifest_path()).meta(taco, mock))
        if lcb:
            try:
                m = SE.problems_meta(lcb)
            except SystemExit:
                if not mock:
                    raise
                m = {}
            out.update({i: {"difficulty": r.get("difficulty"), "platform": r.get("platform"),
                            "testtype": r.get("testtype")} for i, r in m.items()})
        return out

    def check_construction_ids(self, ids: list, s_ids: list, what: str) -> None:
        """Construction material comes from T_S only: a LiveCodeBench id (L_E, the evaluation role, or L_S, kept
        unused as a fresh evaluation set for later generations; L_T is sealed and never loaded) is refused by name,
        then any other id outside S (rse.lcb.build.require_ids_in)."""
        from rse.lcb import build as LB
        from rse.lcb import sets as SE
        ids = [str(i) for i in ids]
        for r in ("L_E", "L_S"):
            hit = sorted(set(ids) & set(SE.load(r)["ids"]))
            if hit:
                raise LB.LeakRefused(f"rse.b32 code: {len(hit)} LiveCodeBench {r} id(s) reached {what} (e.g. "
                                     f"{hit[0]}): construction material comes from T_S (TACO-Verified) only; refused")
        super().check_construction_ids(ids, s_ids, what)

    def _taco_items_sha(self, mock: bool):
        """The T_S item file hash of the TACO items manifest (verified); None in mock runs without an item file."""
        from rse.taco import config as TC
        from rse.taco import items as TI
        if mock and not (TC.items_dir() / "manifest.json").exists():
            return None
        man = TI.verify(manifest_path=taco_manifest_path())
        return man["roles"]["T_S"]["sha256"]

    def lock_core(self, mock: bool, live: bool) -> dict:
        from rse.lcb import grade as LG
        from rse.lcb import health as LH
        from rse.lcb import items as IT
        from rse.lcb import sets as SE
        from rse.taco import config as TC
        from rse.taco import items as TI
        m = SE.manifest()
        tm = taco_manifest()
        lcb_norm = m["source"]["normalised"]["sha256"]
        leak_src = (tm.get("source") or {}).get("lcb_normalised_sha256")
        if not tm.get("mock") and leak_src != lcb_norm:
            raise SystemExit("rse.b32 code: the T_S leak check was made against another LiveCodeBench file "
                             f"(T_S manifest lcb_normalised_sha256 {str(leak_src)[:12]}, rse/data/sets_lcb.json "
                             f"normalised {lcb_norm[:12]}): refused (rerun scripts/rse/taco_00_prepare.sh)")
        tip = TI.tests_index_path()
        if tip.exists():
            tip_sha = CM.sha_file(tip)
        elif mock:
            tip_sha = None
        else:
            raise SystemExit(f"rse.b32 code: the T_S tests index {tip} is missing (scripts/rse/taco_00_prepare.sh)")
        if not tm.get("mock") and tip_sha != tm["source"]["tests_index"]["sha256"]:
            raise SystemExit(f"rse.b32 code: {tip} is not the tests index of the T_S manifest: refused")
        backend = LG.backend_default(mock)
        out = {"dataset": self.dataset, "construction_dataset": self.construction_dataset,
               "lcb_split_sha256": {"L_E": m["sha256"]["L_E"]},
               "lcb_unused_roles": ["L_S", "L_T"],
               "lcb_test_sha256": m["sealed"]["sha256"],
               "lcb_tests_index_sha256": m["source"]["tests_index"]["sha256"],
               "lcb_prompt_version": IT.PROMPT_VERSION,
               "taco": {"T_S_sha256": tm["sha256"]["T_S"], "n": len(tm["roles"]["T_S"]),
                        "manifest_sha256": CM.sha_file(taco_manifest_path() or TC.MANIFEST),
                        "tests_index_file_sha256": tip_sha,
                        "tests_index_sha256": tm["source"]["tests_index"]["sha256"],
                        "leak_check_lcb_normalised_sha256": leak_src,
                        "normalised_sha256": tm["source"]["normalised"]["sha256"],
                        "config_digest": tm.get("config_digest"), "prompt_version": TI.PROMPT_VERSION,
                        "items_sha256": self._taco_items_sha(mock), "mock_manifest": bool(tm.get("mock"))},
               "lcb_grader": LH.grader_identity(backend, False)}
        if live:
            out["lcb_grader_image_id"] = LH.grader_identity(backend, True).get("image_id")
        return out

    def check_items(self, mock: bool) -> dict | None:
        from rse.lcb import config as L
        from rse.lcb import items as IT
        from rse.taco import config as TC
        from rse.taco import items as TI
        from rse.taco import sets as TS
        have_lcb = (L.items_dir() / "manifest.json").exists()
        have_taco = (TC.items_dir() / "manifest.json").exists()
        if mock and not (have_lcb or have_taco):
            return None
        out = {}
        if have_lcb or not mock:
            man = IT.verify()
            out["lcb"] = {"items_dir": str(L.items_dir()), "version": man.get("version"),
                          "roles": {"L_E": (man.get("roles") or {}).get("L_E", {}).get("ids_sha256")}}
        if have_taco or not mock:
            tm = taco_manifest()
            man = TI.verify(manifest_path=taco_manifest_path())
            out["taco"] = {"items_dir": str(TC.items_dir()), "version": man.get("version"),
                           "T_S_sha256": man["roles"]["T_S"]["sha256"]}
            if not mock:                     # the tests index and the selected tests lines (hash only)
                tip = TI.tests_index_path()
                if CM.sha_file(tip) != tm["source"]["tests_index"]["sha256"]:
                    raise SystemExit(f"rse.b32 code: {tip} is not the tests index of the T_S manifest")
                probs = TS.check_tests_lines(tm)
                if probs:
                    raise SystemExit(f"rse.b32 code: T_S tests lines do not verify: {probs[:3]}")
        return out

    def heldout_dir(self) -> Path:
        from rse.lcb import items as IT
        return IT.role_path("L_E").parent

    def score(self, stage_dir: Path, *, run_dir: Path, label: str, role: str, ids: list, adapters: list, blocks: dict,
              selection: dict | None, keep_tokens: bool, gpus: list, mock: bool, cap: int, concurrency: int) -> dict:
        from rse.b32 import lock as LK
        from rse.lcb import score as LS
        srole = self.score_role(role)               # one role per stage (T_S or L_E)
        self.check_stage_ids(role, ids)
        src = TacoSource(taco_manifest_path()) if srole == "T_S" else None
        if src is not None:
            taco_manifest()
        return LS.run(Path(stage_dir), label=label, role=srole, ids=list(ids), adapters=list(adapters),
                      cap=int(cap), blocks_by_adapter=blocks, mock=mock, keep_tokens=keep_tokens, gpus=list(gpus),
                      selection=selection, run_dir=Path(run_dir), concurrency=int(concurrency),
                      lock_fn=lambda rd, m: LK.lock(rd, self, m), concurrency_fn=lambda lk, lab: int(concurrency),
                      source=src)

    def grading_summary(self, stage_dir: Path) -> dict:
        from rse.lcb import grade as LG
        fu, un = self._fault_counts(stage_dir)
        return {"fault_units": fu, "unresolved": un, "parser_exceptions": None,
                "timeout_reruns": LG.retry_report(Path(stage_dir) / LG.LOG_NAME)}


def math_exclusions() -> tuple[set, dict]:
    """(excluded ids, provenance): h_dev_v1.json 'excluded' + reviewed items with an exclude judgement (both loaders
    verify their hashes)."""
    from rse.i2 import exclusions as X
    from rse.i2 import sets2 as S2
    h = S2.load_hdev()
    r = X.load_reviewed()
    ids = {e["id"] for e in h["excluded"]} | {it["id"] for it in r["items"] if it["judgement"] in X.EXCLUDE_JUDGEMENTS}
    return ids, {"h_dev_sha256": CM.sha_file(S2.HDEV_FILE), "reviewed_sha256": CM.sha_file(X.REVIEWED),
                 "ids_sha256": CM.sha_ids(ids)}


class MathDomain(Domain):
    name = "math"
    dataset = "simple_math_pool"
    role_names = {"S": "E_a", "E": "E_b"}
    prompt_tokens = K.PROMPT_TOKENS["math"]

    def __init__(self):
        self._ex = None

    def _excluded(self) -> set:
        if self._ex is None:
            self._ex = math_exclusions()
        return self._ex[0]

    def _excludes(self) -> bool:
        return True

    def _source_ids(self, role_name: str) -> list:
        from rse import sets as SE
        return SE.role(role_name)

    def _load_items(self, score_role: str) -> dict:
        from rse.i2 import sets2 as S2
        return S2.load_items(score_role)

    def lock_core(self, mock: bool, live: bool) -> dict:
        from fw01.gen import math_template
        from rse import grading as GR
        from rse import sets as SE
        self._excluded()
        return {"dataset": self.dataset, "sets_v1_sha256": SE.load()["sha256"], "exclusions": dict(self._ex[1]),
                "prompt_version": CM.sha(math_template())[:16],
                "grader": {"name": "rse.grading.strict_grade", "timeout_s": GR.TIMEOUT_S}}

    def check_items(self, mock: bool) -> dict | None:
        from rse import items as IT
        if mock and not (IT.items_dir() / "manifest.json").exists():
            return None
        IT.verify(roles=("E_a", "E_b"))
        return {"items_dir": str(IT.items_dir()), "roles": ["E_a", "E_b"]}

    def heldout_dir(self) -> Path:
        from rse import items as IT
        return IT.heldout_dir()

    def score(self, stage_dir: Path, *, run_dir: Path, label: str, role: str, ids: list, adapters: list, blocks: dict,
              selection: dict | None, keep_tokens: bool, gpus: list, mock: bool, cap: int, concurrency: int) -> dict:
        from rse.b32 import lock as LK
        from rse.i2 import score as SC2
        LK.lock(Path(run_dir), self, mock)            # rse.i2.score.run checks only the generic core fields
        self.check_stage_ids(role, ids)
        return SC2.run(Path(stage_dir), label=label, role=self.score_role(role), ids=list(ids), cap=int(cap),
                       adapters=_with_blocks(adapters, blocks), gpus=list(gpus), mock=mock,
                       guard_calib=Path(run_dir) / "guard" / "calibration_v3.json", run_dir=Path(run_dir),
                       orig_caps=[], bf_caps=[], selection=selection, keep_tokens=keep_tokens,
                       concurrency=int(concurrency))

    def grading_summary(self, stage_dir: Path) -> dict:
        from rse import grading as GR
        fu, un = self._fault_counts(stage_dir)
        return {"fault_units": fu, "unresolved": un, "parser_exceptions": GR.parser_exceptions(Path(stage_dir)),
                "timeout_reruns": None}


_DOMAINS = {"code": CodeDomain, "math": MathDomain}


def get(name: str) -> Domain:
    if name not in _DOMAINS:
        raise SystemExit(f"rse.b32: unknown domain {name!r} (domains {K.DOMAINS})")
    return _DOMAINS[name]()
