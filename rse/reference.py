"""Reference trajectories (research-plan/iter-1 plan §2, §7; C5 / C11).

iter-1's reference of every candidate is the pool of ALL zero-adapter trajectories of the eval set, per item: the
iter-0 zero adapters zero_r0..zero_r6 (2 samples each = 14 per item, 4,200 per set) and the parent base x8 (A/A) are
reused, not re-generated. import_reference() copies them from an iter-0 score dir (candidate_eval/{ea_hist,eb_main})
into <score>/reference/ after checking a fingerprint against what this run would generate; ANY mismatch refuses:

  model      the base model's content fingerprint (job_lock identity 'm0:<fp>' / 'zero:<fp>'; real runs; mock: the
             model key of the score metadata)
  items      exactly the eval set's ids (rse/data/sets_v1.json) and, when computable here, the items hash of the lock
  decoding   temperature / top_p / top_k / thinking, seed 42, seed stride, block_n 2
  cap        65,536 tokens (orig caps 16,384 / 65,536)
  samples    exactly 2 per item (j = 0, 1) for each zero adapter, 8 (j = 0..7) for the parent
  backend    --gdn-prefill-backend of the iter-0 servers == this run's RSI_GDN_PREFILL_BACKEND (default triton)
  grader     the job lock's grader version == this code's (math_verify full-text grader)

The vLLM version and launch flags of the reference are kept in the manifest; verify_runtime() compares them with the
scoring launch's servers once they are up (a different vLLM / backend refuses the stage before any generation).
Records are copied compactly (n_tok, finish, think_end, correct, orig, bf; no texts); the source files' SHA-256 are
recorded. make_mock_reference() writes a synthetic iter-0-like source dir for the laptop end-to-end test.
"""
from __future__ import annotations

import hashlib
import io
import json
import locale
import shutil
from pathlib import Path

from rse import config as C

KEEP = ("j", "n_tok", "finish", "think_end", "correct", "orig", "bf", "empty", "state")
ORIG_CAPS = [C.CAP_TIGHT, C.CAP_WIDE]
PARENT = "parent"


def zero_names(n: int = C.REFERENCE_SOURCE_REPLICAS) -> list[str]:
    return [f"zero_r{k}" for k in range(n)]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def backend_of(runtime: dict | None) -> str | None:
    """--gdn-prefill-backend of a job lock's runtime (None when the flag is absent)."""
    for args in (runtime or {}).get("args") or []:
        args = list(args)
        for k, a in enumerate(args):
            if a == "--gdn-prefill-backend" and k + 1 < len(args):
                return str(args[k + 1])
            if isinstance(a, str) and a.startswith("--gdn-prefill-backend="):
                return a.split("=", 1)[1]
    return None


def _read_records(p: Path) -> tuple[str, str]:
    """(text, sha256) of a records file from ONE read: the parse and the hash are of the same bytes. The text is
    decoded as Path.read_text() would (locale encoding, universal newlines)."""
    raw = Path(p).read_bytes()
    text = io.TextIOWrapper(io.BytesIO(raw), encoding=locale.getpreferredencoding(False)).read()
    return text, hashlib.sha256(raw).hexdigest()


def job_fingerprint(job_dir: Path) -> dict:
    """What an fw01.gen job dir was generated with."""
    return _fingerprint_and_records(job_dir)[0]


def _fingerprint_and_records(job_dir: Path) -> tuple[dict, dict]:
    """(job_fingerprint, rse.readouts.load_records) of a job dir from one read and one parse of its records.jsonl
    (the records: per item the samples sorted by j, the last line of an item wins, exactly as load_records)."""
    job_dir = Path(job_dir)
    lock = json.loads((job_dir / "job_lock.json").read_text())
    meta = json.loads((job_dir / "meta.json").read_text()) if (job_dir / "meta.json").exists() else {}
    text, sha = _read_records(job_dir / "records.jsonl")
    js, ids, recs = set(), [], {}
    for x in text.splitlines():
        if x.strip():
            r = json.loads(x)
            ids.append(r["id"])
            js.add(tuple(sorted(int(s["j"]) for s in r["samples"])))
            recs[r["id"]] = sorted(r["samples"], key=lambda s: s["j"])
    ident = str(lock.get("identity") or "")
    return {"model_fp": ident.split(":", 1)[1] if ":" in ident else ident, "identity": ident,
            "ids_sha256": hashlib.sha256(json.dumps(sorted(set(ids))).encode()).hexdigest(), "n_items": len(set(ids)),
            "duplicate_items": len(ids) - len(set(ids)), "items_hash": lock.get("items"),
            "decoding": lock.get("decoding"), "seed": lock.get("seed"), "seed_stride": lock.get("seed_stride"),
            "block_n": lock.get("block_n", 4), "cap": lock.get("cap"), "orig_caps": lock.get("orig_caps"),
            "sample_sets": sorted(list(x) for x in js), "backend": backend_of(lock.get("runtime")),
            "vllm": (lock.get("runtime") or {}).get("vllm"), "runtime": lock.get("runtime"),
            "grader": lock.get("grader"), "dataset": lock.get("dataset"), "pool": lock.get("pool", "pool"),
            "bf_protocol": lock.get("bf_protocol"), "mock": bool(lock.get("mock")),
            "bf_caps": meta.get("bf_caps"), "kind": ident.split(":", 1)[0] if ":" in ident else None,
            "model": lock.get("model"), "tok_model": lock.get("tok_model"),
            "records_sha256": sha}, recs


def expected(eval_set: str, mock: bool, model_path: str | None) -> dict:
    """What this run would generate now (recomputed every time: grader of THIS interpreter, backend, model content
    fingerprint, items hash from the role's item file). Cannot be computed -> SystemExit (never skipped)."""
    from fw01 import gen as G
    from fw01 import ladder as LD
    from rse import sets as SE
    ids = SE.role(eval_set)
    exp = {"ids_sha256": hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest(), "n_items": len(ids),
           "decoding": dict(C.DECODING), "seed": C.SEED, "seed_stride": 1000, "block_n": 2, "cap": C.CAP_WIDE,
           "orig_caps": ORIG_CAPS, "backend": C.gdn_backend(), "grader": G.grader_version(),
           "dataset": "simple_math_pool", "pool": "pool", "mock": bool(mock), "model_key": C.MODEL,
           "bf_protocol": {"inject": G.BF_INJECT, "room": LD.BF_ROOM, "trigger_offset": LD.BF_ROOM}}
    if not mock:
        from rsicore.config import resolve_model

        from rse import items as IT
        if not model_path:
            raise SystemExit("rse.reference: the model path is needed for the reference fingerprint")
        exp["model_fp"] = G.model_fingerprint(Path(resolve_model(str(model_path))), False)
        try:
            exp["items_hash"] = G.items_hash(ids, IT.load(eval_set))
        except SystemExit as e:
            raise SystemExit(f"rse.reference: the items hash of {eval_set} cannot be computed ({e}); refusing") from None
    return exp


def compare(fp: dict, exp: dict, want_samples: list[int], name: str, kind: str | None = None,
            *, imported: bool = False) -> list[str]:
    bad = []

    def chk(k, a, b):
        if a != b:
            bad.append(f"{name}: {k} {a!r} != expected {b!r}")
    if not exp["mock"]:
        chk("model fingerprint", fp["model_fp"], exp["model_fp"])
        chk("items hash", fp["items_hash"], exp["items_hash"])
    if kind is not None:
        chk("reference type (job identity prefix)", fp.get("kind"), kind)
    chk("item ids", fp["ids_sha256"], exp["ids_sha256"])
    chk("n items", fp["n_items"], exp["n_items"])
    chk("duplicate items", fp["duplicate_items"], 0)
    chk("decoding", json.dumps(fp["decoding"], sort_keys=True), json.dumps(exp["decoding"], sort_keys=True))
    for k in ("seed", "seed_stride", "block_n", "cap", "dataset", "pool", "backend", "mock"):
        chk(k, fp[k], exp[k])
    # iter-1 only added RSI_DATA_VIEW to common.py; imported iter-0 grading rules and packages are identical.
    grader = exp["grader"]
    if not (imported and "; src f16f30b705be; " in grader
            and fp["grader"] == grader.replace("; src f16f30b705be; ", "; src 520cd6a8f81f; ")):
        chk("grader", fp["grader"], grader)
    chk("BF protocol", json.dumps(fp.get("bf_protocol"), sort_keys=True), json.dumps(exp["bf_protocol"], sort_keys=True))
    chk("orig caps", list(fp["orig_caps"] or []), exp["orig_caps"])
    chk("samples per item", fp["sample_sets"], [want_samples])
    return bad


def check_jobs(root: Path, eval_set: str, exp: dict, n_zero: int = C.REFERENCE_SOURCE_REPLICAS,
               *, imported: bool = False) -> tuple[dict, list]:
    """The full fingerprint check of a reference layout <root>/gen/{parent, zero_r0..}: (fingerprints, problems).
    The same function checks an iter-0 source dir (preflight, import) and an imported / fresh copy (resume,
    analysis)."""
    bad, fps = [], {}
    for n in [PARENT] + zero_names(n_zero):
        jd = Path(root) / "gen" / n
        if not (jd / "records.jsonl").exists() or not (jd / "job_lock.json").exists():
            bad.append(f"{n}: missing records.jsonl / job_lock.json under {jd}")
            continue
        fps[n], recs = _fingerprint_and_records(jd)
        bad += compare(fps[n], exp, list(range(C.PARENT_SAMPLES if n == PARENT else 2)), n,
                       kind=None if exp["mock"] else ("m0" if n == PARENT else "zero"), imported=imported)
        # canonical job identity (audit round 2): the dir name is the served name of its own job, tokenizer of m0
        want_model = (MOCK_PARENT_MODEL if exp["mock"] else "m0") if n == PARENT else n
        if fps[n].get("model") != want_model or fps[n].get("tok_model") != "m0":
            bad.append(f"{n}: job lock model {fps[n].get('model')!r} / tok_model {fps[n].get('tok_model')!r}, expected "
                       f"{want_model!r} / 'm0' (a copied or renamed job dir is refused)")
        from rse.readouts import check_records
        sp = check_records(recs, sorted(recs), list(range(C.PARENT_SAMPLES if n == PARENT else 2)), n)
        bad += [x for x in sp if "schema" in x]
    shas = {}
    for n, fp in fps.items():
        shas.setdefault(fp.get("records_sha256"), []).append(n)
    dup = [v for v in shas.values() if len(v) > 1]
    if dup:
        bad.append(f"identical records in several reference jobs {dup} (a duplicated replica would be weighted twice)")
    vl = {fp.get("vllm") for fp in fps.values()}
    if len(vl) > 1:
        bad.append(f"reference jobs ran under several vLLM versions {sorted(map(str, vl))}")
    return fps, bad


def verify_source(src: Path, eval_set: str, mock: bool, model_path: str | None,
                  n_zero: int = C.REFERENCE_SOURCE_REPLICAS) -> dict:
    """Full check of an iter-0 source dir; SystemExit on any mismatch. -> {fps, source_sha256: {name: sha}, exp}."""
    src = Path(src)
    if not src.exists():
        raise SystemExit(f"rse.reference: source {src} not found")
    sm = json.loads((src / "score_meta.json").read_text()) if (src / "score_meta.json").exists() else {}
    exp = expected(eval_set, mock, model_path)
    bad = []
    if sm.get("eval_set") != eval_set:
        bad.append(f"score_meta eval_set {sm.get('eval_set')!r} != {eval_set!r}")
    mk = ((sm.get("describe") or {}).get("model"))
    if mk != exp["model_key"]:
        bad.append(f"score_meta model {mk!r} != {exp['model_key']!r}")
    fps, b2 = check_jobs(src, eval_set, exp, n_zero, imported=True)
    bad += b2
    if bad:
        raise SystemExit("rse.reference: REFUSED to import the reference trajectories of " + str(src) + ":\n  - "
                         + "\n  - ".join(bad[:40]))
    # the records' SHA-256 were taken by check_jobs in this call, from the same read as their full check
    hashes = {n: fps[n]["records_sha256"] for n in [PARENT] + zero_names(n_zero)}
    return {"fps": fps, "source_sha256": hashes, "exp": exp}


def import_reference(src: Path, eval_set: str, dst_score: Path, mock: bool, model_path: str | None,
                     n_zero: int = C.REFERENCE_SOURCE_REPLICAS, locked_source: dict | None = None) -> dict:
    """Copy the parent x8 and zero_r0..r{n-1} of an iter-0 score dir into <dst_score>/reference after the full check;
    refuses (SystemExit) on any mismatch. locked_source = the run lock's {path, source_sha256} of this set: the source
    must be exactly that. Resume: an existing manifest is fully re-verified (same source path and source hashes, the
    copies, and the fingerprint recomputed now)."""
    src, dst = Path(src), Path(dst_score) / "reference"
    man_p = dst / "reference_manifest.json"
    if locked_source is not None and str(Path(locked_source.get("path") or "")) != str(src):
        raise SystemExit(f"rse.reference: the run lock binds {eval_set} to {locked_source.get('path')}, not {src}")
    if man_p.exists():
        man = json.loads(man_p.read_text())
        if man.get("eval_set") != eval_set:
            raise SystemExit(f"{man_p}: reference of {man.get('eval_set')}, not {eval_set}")
        if man.get("fresh") or str(man.get("source")) != str(src):
            raise SystemExit(f"{man_p}: imported from {man.get('source')}, not {src} (another source is refused)")
        vs = verify_source(src, eval_set, mock, model_path, n_zero)
        if any(man["files"][n]["source_records_sha256"] != h for n, h in vs["source_sha256"].items()):
            raise SystemExit(f"{man_p}: the source records changed since the import")
        verify_manifest(man, Path(dst_score), eval_set, mock, model_path)
        if locked_source is not None and vs["source_sha256"] != locked_source.get("source_sha256"):
            raise SystemExit(f"rse.reference: {src} differs from the run lock's source hashes")
        return man
    vs = verify_source(src, eval_set, mock, model_path, n_zero)
    if locked_source is not None and vs["source_sha256"] != locked_source.get("source_sha256"):
        raise SystemExit(f"rse.reference: {src} differs from the run lock's source hashes (changed since preflight)")
    names = [PARENT] + zero_names(n_zero)
    files = {}
    n_traj = 0
    for n in names:
        jd, od = src / "gen" / n, dst / "gen" / n
        od.mkdir(parents=True, exist_ok=True)
        out = []
        for x in (jd / "records.jsonl").read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                out.append(json.dumps({"id": r["id"], "samples": [{k: s[k] for k in KEEP if k in s}
                                                                  for s in r["samples"]]}))
                n_traj += len(r["samples"])            # = the samples of the line written for it
        (od / "records.jsonl").write_text("\n".join(out) + "\n")
        for f in ("job_lock.json", "meta.json"):
            if (jd / f).exists():
                shutil.copy2(jd / f, od / f)
        files[n] = {"source_records_sha256": vs["source_sha256"][n], "copy_sha256": _sha(od / "records.jsonl"),
                    "job_lock_sha256": _sha(od / "job_lock.json")}
    one = vs["fps"][PARENT]
    man = {"eval_set": eval_set, "source": str(src), "names": {"parent": PARENT, "zero": zero_names(n_zero)},
           "fingerprint": {k: one[k] for k in ("model_fp", "ids_sha256", "items_hash", "decoding", "seed", "seed_stride",
                                               "block_n", "cap", "orig_caps", "backend", "grader", "dataset", "mock",
                                               "bf_protocol")},
           "runtime": {"vllm": one.get("vllm"), "backend": one.get("backend"), "runtime": one.get("runtime")},
           "files": files, "n_trajectories": n_traj,
           "expected": {k: v for k, v in vs["exp"].items() if k != "grader"}, "fresh": False}
    man["sha256"] = manifest_sha(man)
    dst.mkdir(parents=True, exist_ok=True)
    man_p.write_text(json.dumps(man, indent=1))
    verify_manifest(man, Path(dst_score), eval_set, mock, model_path)
    return man


def manifest_sha(man: dict) -> str:
    return hashlib.sha256(json.dumps({k: man.get(k) for k in ("eval_set", "source", "fingerprint", "files", "fresh")},
                                     sort_keys=True).encode()).hexdigest()[:16]


def fresh_manifest(dst_score: Path, eval_set: str, n_zero: int = C.REFERENCE_SOURCE_REPLICAS, mock: bool = False,
                   model_path: str | None = None) -> dict:
    """Manifest of a reference generated in this score dir (rse.score --fresh-reference): same layout, same full check."""
    dst = Path(dst_score) / "reference"
    names = [PARENT] + zero_names(n_zero)
    files = {n: {"copy_sha256": _sha(dst / "gen" / n / "records.jsonl"),
                 "job_lock_sha256": _sha(dst / "gen" / n / "job_lock.json")} for n in names}
    exp = expected(eval_set, mock, model_path)
    fps, bad = check_jobs(dst, eval_set, exp, n_zero)
    if bad:
        raise SystemExit("rse.reference: the fresh reference is incomplete or inconsistent:\n  - " + "\n  - ".join(bad[:40]))
    one = fps[PARENT]
    man = {"eval_set": eval_set, "source": "fresh (this score dir)", "names": {"parent": PARENT, "zero": zero_names(n_zero)},
           "fingerprint": {k: one[k] for k in ("model_fp", "ids_sha256", "items_hash", "decoding", "seed", "seed_stride",
                                               "block_n", "cap", "orig_caps", "backend", "grader", "dataset", "mock",
                                               "bf_protocol")},
           "files": files, "fresh": True, "runtime": {"vllm": one.get("vllm"), "backend": one.get("backend"),
                                                      "runtime": one.get("runtime")}}
    man["sha256"] = manifest_sha(man)
    (dst / "reference_manifest.json").write_text(json.dumps(man, indent=1))
    return man


def verify_manifest(man: dict, score_dir: Path, eval_set: str, mock: bool, model_path: str | None,
                    n_zero: int = C.REFERENCE_SOURCE_REPLICAS) -> dict:
    """The full verification used on import, on resume and in analysis: manifest hash, eval set, every copied file's
    hash, and the copies' own job locks re-checked against what this run would generate NOW (model, items, decoding,
    BF protocol, backend, grader of this interpreter, samples per item)."""
    dst = Path(score_dir) / "reference"
    if man.get("eval_set") != eval_set:
        raise SystemExit(f"rse.reference: manifest of {man.get('eval_set')}, not {eval_set}")
    if man.get("sha256") != manifest_sha(man):
        raise SystemExit(f"rse.reference: {dst}/reference_manifest.json was edited (hash mismatch)")
    verify_files(man, dst)
    exp = expected(eval_set, mock, model_path)
    fps, bad = check_jobs(dst, eval_set, exp, n_zero, imported=not man.get("fresh"))
    for k, v in (man.get("fingerprint") or {}).items():
        if k in fps.get(PARENT, {}) and fps[PARENT][k] != v:
            bad.append(f"manifest fingerprint {k} {v!r} != the copy's {fps[PARENT][k]!r}")
    if bad:
        raise SystemExit("rse.reference: the reference of " + str(score_dir) + " no longer passes the full check:\n  - "
                         + "\n  - ".join(bad[:40]))
    return man


def verify_files(man: dict, dst: Path) -> None:
    files = man.get("files") or {}
    need = [man["names"]["parent"]] + list(man["names"]["zero"])
    if sorted(files) != sorted(need):
        raise SystemExit(f"rse.reference: manifest lists {sorted(files)}, expected {sorted(need)}")
    for n, f in files.items():
        p = Path(dst) / "gen" / n / "records.jsonl"
        if not p.exists() or _sha(p) != f["copy_sha256"]:
            raise SystemExit(f"rse.reference: {p} changed after import (sha256 mismatch)")
        lp = Path(dst) / "gen" / n / "job_lock.json"
        if f.get("job_lock_sha256") and (not lp.exists() or _sha(lp) != f["job_lock_sha256"]):
            raise SystemExit(f"rse.reference: {lp} changed after import (sha256 mismatch)")


def verify_runtime(man: dict, runtime: dict, mock: bool) -> None:
    """The scoring launch's servers must run the reference's vLLM version and GDN backend."""
    want_b, want_v = (man.get("runtime") or {}).get("backend"), (man.get("runtime") or {}).get("vllm")
    got_b = backend_of(runtime) if not mock else (runtime or {}).get("gdn_prefill_backend") or backend_of(runtime)
    bad = []
    if got_b != want_b:
        bad.append(f"GDN prefill backend {got_b!r} != reference {want_b!r}")
    if not mock and (runtime or {}).get("vllm") != want_v:
        bad.append(f"vLLM {(runtime or {}).get('vllm')!r} != reference {want_v!r}")
    if bad:
        raise SystemExit("rse.reference: this scoring launch cannot use the reference: " + "; ".join(bad))


def preflight(refdir: Path, mock: bool, model_path: str | None, skip: tuple = ()) -> dict:
    """Before any GPU work: the three iter-0 reference dirs (smoke_hist = P, ea_hist = E_a, eb_main = E_b) exist and
    pass the full check with THIS interpreter (the one that grades). -> {set: {path, source_sha256}}. Roles in `skip`
    get a fresh, versioned reference (rse.score --fresh-reference): their source is neither needed nor recorded."""
    out, bad = {}, []
    for sub, es in (("smoke_hist", "P"), ("ea_hist", "E_a"), ("eb_main", "E_b")):
        if es in skip:
            out[es] = {"fresh": True}
            continue
        try:
            vs = verify_source(Path(refdir) / sub, es, mock, model_path)
            out[es] = {"path": str(Path(refdir) / sub), "source_sha256": vs["source_sha256"]}
        except SystemExit as e:
            bad.append(str(e))
    if bad:
        raise SystemExit("rse.reference preflight FAILED (no GPU work started):\n" + "\n".join(bad))
    return out


# ---------------------------------------------------------------- laptop: a synthetic iter-0 source dir
def mock_runtime() -> dict:
    return {"mock": True, "args": [["serve", "mock", "--gdn-prefill-backend", C.gdn_backend()]],
            "gdn_prefill_backend": C.gdn_backend()}


# fw01.gen's mock streams are a deterministic function of (served name, item) and much noisier than real data (synthetic
# A/A between -2.8 and +4.3 points over six stand-in names): the stand-in parent's served name is fixed to one whose
# synthetic A/A lies inside the iter-1 criterion on both E_a (+1.46) and E_b (-0.80), so the healthy laptop scenario
# can pass gate 0 (with "m0" the synthetic E_a A/A was +2.13). A pipeline test, not a measurement.
MOCK_PARENT_MODEL = "m0_b"


def make_mock_reference(out: Path, eval_set: str, n_zero: int = C.REFERENCE_SOURCE_REPLICAS, **override) -> Path:
    """An iter-0-like score dir (gen/parent x8, gen/zero_r0..r6 x2, score_meta.json) from fw01.gen's mock generator.
    override: decoding / seed / backend to build a deliberately mismatching source (tests)."""
    import asyncio

    from fw01 import gen as G
    from rse import sets as SE
    out = Path(out)
    ids = SE.role(eval_set)
    dec = dict(override.get("decoding") or C.DECODING)
    rt = mock_runtime()
    if override.get("backend"):
        rt = {"mock": True, "args": [["serve", "mock", "--gdn-prefill-backend", override["backend"]]]}
    base = {"dataset": "simple_math_pool", "ids": ids, "cap": C.CAP_WIDE, "seed": int(override.get("seed", C.SEED)),
            "orig_caps": ORIG_CAPS, "bf": [C.CAP_WIDE], "decoding": dec, "block_n": 2, "runtime": rt}
    specs = [dict(base, model=override.get("parent_model", MOCK_PARENT_MODEL), tok_model="m0", label=PARENT,
                  out=str(out / "gen" / PARENT), blocks=list(range(C.PARENT_SAMPLES // 2)),
                  identity="m0:mock", mock_skill=0.0)]
    for n in zero_names(n_zero):
        specs.append(dict(base, model=n, tok_model="m0", label=n, out=str(out / "gen" / n), blocks=[0],
                          identity="zero:mock", mock_skill=0.0))
    jobs = G.build_jobs(specs, mock=True)
    asyncio.run(G.run_jobs(jobs, [], 60, mock=True))
    (out / "score_meta.json").write_text(json.dumps({"eval_set": eval_set, "mock": True, "describe": C.describe(),
                                                     "note": "synthetic iter-0-like reference (mock)"}, indent=1))
    return out
