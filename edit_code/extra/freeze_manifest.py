"""Freeze before unblinding (2026-12-11): a manifest of everything the final comparison will judge, written BEFORE any
report-set scoring, and checked by run_final.sh before it scores anything. CPU only; no report-set file is read.

    python -I edit_code/extra/freeze_manifest.py freeze --run-dir $R --method-runs n1=DIR n2=DIR n3=DIR \
        [--e4b-run D] [--e4c-run D] [--tag fix1] [--no-b5a] [--acc-n "1 2 3"] [--acc-baselines all] [--repeats 3] \
        [--utc 2026-12-11T08:00:00Z] \
        [--allow-dirty] [--no-accuracy] [--force]     -> $R/extra/freeze_<tag>.json (no tag: freeze_registered.json)
    python -I edit_code/extra/freeze_manifest.py verify <the same arguments>
        -> exit 0 when everything recomputes to the frozen values; else exit 1 with a readable diff
    python -I edit_code/extra/freeze_manifest.py verify --run-dir $R [--tag fix1] --acc-n "$ACC_N" --accuracy-step \
        --acc-baselines "$ACC_BASELINES" --acc-runs n1=DIR [...] --acc-configs b4c_best=FILE [...]
        -> run_accuracy.sh final: the method runs, E4b / E4c, NO_B5A and REPEATS are read from the manifest itself
           (run_final.sh verified them against its own inputs); fails as well when the manifest pins no accuracy
           inputs (frozen with --no-accuracy, or without the margins). (2026-12-12, review) --acc-runs / --acc-configs:
           the run directories and config files run_accuracy.sh is about to evaluate; each must be the frozen one
           (the same resolved directory as inputs.method_runs, the same config hash as the frozen candidate)
    (2026-12-12, review) W3 (run_w3_final.sh, run_accuracy.sh w3; STEPS=w3freeze run_fix1_round.sh):
    python -I edit_code/extra/freeze_manifest.py freeze --w3 --run-dir <W3-1> --w3-runs w3n1=DIR w3n2=DIR [w3n3=DIR] \
        --w3-ver fix1|registered --acc-dir $R/extra [--repeats 3] [--allow-dirty] [--force]   -> <W3-1>/extra/freeze_w3.json
    python -I edit_code/extra/freeze_manifest.py verify --w3 <the same arguments>                (run_w3_final.sh)
    python -I edit_code/extra/freeze_manifest.py verify --w3 --run-dir <W3-1> --w3-ver V --acc-dir $R/extra \
        --accuracy-step --acc-runs w3n1=DIR [...] --acc-configs b4c_best=FILE                     (run_accuracy.sh w3)

The manifest records
  code        (2026-12-12, review; manifest_version 3) a content digest of the working-tree files under the watched
              paths edit_code/, eval/rsicore/ (the KL code of every final number: rsicore.kl.token_kl_streamed, the
              servers, the export), eval/run_eval.py, eval/evallib/ and eval/configs/ (the accuracy step: grading,
              answer parsing, task definitions; eval_tasks.sh runs eval/run_eval.py), plan/prereg/ and plan/configs/:
              the files are those of `git ls-files -co --exclude-standard -- <watched paths>` (tracked + untracked,
              git-ignored ones left out; __pycache__/ and *.pyc skipped; a tracked file deleted from the working tree
              is left out), each pinned as its relative path and the sha256 of its bytes (code.files), and one sha256
              over the sorted list (code.content_sha256). A watched path is a file (exact match) or a directory
              (prefix + '/'). Only the bytes on disk count: staging or committing the identical bytes after a freeze
              with --allow-dirty, or a commit that changes nothing under the watched paths, does not break verify.
              HEAD (git_head), the tracked changes under the watched paths (git_tracked_changes) and the full
              `git status --porcelain` list are informational. freeze refuses when a tracked file under a watched path
              is modified, unless --allow-dirty. The blind rule (report_kl / report_sets) never filters a code file:
              in the git listings it matches whole path segments only (edit_code/report_kl.py is code and is pinned).
              A manifest of an older version (git tree hashes, version 2) is refused by verify with a message.
  candidates  every pick final_compare.picks() makes with these arguments (the very function `final_compare.py picks`
              runs, so the manifest and the scored set cannot drift apart): name, role, source path and the config
              hash (edit_code.common.config_hash, the repo's one config hash: run_accuracy.sh's hash_of uses it too).
              This covers the three method runs' generation-5 incumbents, Q_0, B4(c) and the other blind configs, the
              distilled recipe, the B5 / B6 seeds, the post hoc Solver-TPE and archive-search seeds that are present,
              E4b / E4c and the original-prompt run (generations 5 and 10); the registered names that are absent and the
              roles without any pick are listed.
  accuracy    accuracy_tasks.txt (its content), the sha256 of accuracy_margins.json, ACC_N (default "1 2 3" since
              2026-12-12), ACC_BASELINES (2026-12-12: which search-baseline seeds get descriptive accuracy, a rule
              fixed before unblinding: all / none / best / best-per-kind / top:K; run_accuracy.sh applies it
              mechanically from the report-set KL; verify --accuracy-step refuses another mode or another NO_B5A
              (version.NO_B5A), refuses an evaluated config that is not the frozen candidate's, and (audit)
              recomputes the baseline selection itself from the frozen mode / NO_B5A and the heldout_math scores of
              exactly the frozen repeats, requiring the picked config of every frozen baseline candidate and the same
              set as the step evaluates: check_selection). (2026-12-11, review) freeze
              refuses when accuracy_tasks.txt or accuracy_margins.json is missing, unless --no-accuracy (recorded:
              run_accuracy.sh final then refuses, since nothing about the accuracy step was pinned before unblinding);
              run_accuracy.sh final runs `verify --accuracy-step` with its ACC_N before any evaluation.
  scoring     (2026-12-11, review) REPEATS (--repeats, run_final.sh's): load_scores averages every repeat directory
              it finds, so the count is pinned, and verify fails when a report-set scoring directory of a repeat above
              it exists (repeats added after unblinding would move every number).
  prereg      delta from plan/prereg/paper_a.json and the sha256 of paper_a.json and paper_a_fix1.md
  version     VER (--tag), NO_B5A, the resolved input arguments, the UTC time of the freeze (--utc or now)
freeze refuses when report-set scoring outputs of this version (final[_<tag>]_<report set>_r*/) already exist (only
their names are listed, nothing in them is opened) and when the manifest exists (--force replaces it, still only before
any report-set scoring). verify additionally fails when a report-set scoring output is older than the freeze.
Everything except the UTC time, git_head and the informational status lists must match exactly. (2026-12-12, review)
A report-set output counts as written before the freeze when its mtime is older than both the freeze time and the
manifest file's own mtime (the same filesystem clock: no false failure when the storage clock lags the node's) by more
than MTIME_SKEW_S seconds. A repeat directory with an index below 1 or above the frozen REPEATS fails verify.
W3 (--w3, 2026-12-12, review): candidates = every pick final_compare.picks_w3() makes (W3 Q_0, the W3 method runs'
generation-5 incumbents, the blind configs with B4(c), the B6 seeds present), plus the config hashes of the W3
knapsack grid cells (configs/b4c_grid/*.json) and the sha256 of b4c_grid/scores.json (selection set); the same code
digest; REPEATS; W3_VER (which editor settings the W3 runs used); the main run's accuracy_tasks.txt (--acc-dir; the W3
margins are written by run_accuracy.sh w3 from W3 Q_0 before any W3 method accuracy, so none is pinned). Report-set
outputs: final_w3_<set>_r*/ of the W3-1 run.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from edit_code.common import config_hash  # noqa: E402
from edit_code.extra import final_compare as FC  # noqa: E402

BLIND_PARTS = ("report_kl", "report_sets")          # never read anything whose path contains these
REPORT_SETS = [s for s in FC.SETS if s != "selection"]
PREREG = ROOT / "plan" / "prereg" / "paper_a.json"
PREREG_FIX1 = ROOT / "plan" / "prereg" / "paper_a_fix1.md"
TS_FMT = "%Y-%m-%dT%H:%M:%SZ"
INFO_KEYS = ("frozen_at_utc", "git_status_porcelain", "pick_notes", "replaces_sha256", "manifest_version",
             "git_head", "git_tracked_changes")
# (2026-12-11, review) the code the final numbers depend on: edit_code (all of it), eval/rsicore (KL, servers,
# export), the pre-registration and the run configs. (2026-12-12, review) + the accuracy code: eval/run_eval.py (a
# file: exact match), eval/evallib and eval/configs (directories: prefix match)
WATCHED_PATHS = ("edit_code", "eval/rsicore", "eval/run_eval.py", "eval/evallib", "eval/configs", "plan/prereg",
                 "plan/configs")
MANIFEST_VERSION = 3                 # 2026-12-12 (review): code = working-tree content digest (2: git tree hashes)
MTIME_SKEW_S = 2.0                   # 2026-12-12 (review): mtime granularity / clock tolerance of the report outputs
W3_TAG = "w3"                        # run_w3_final.sh scores with final_compare.py score --tag w3


def guard(p) -> Path:
    """Refuse a path into the report sets (the blind rule: this module reads selection-side files only)."""
    if any(b in str(p) for b in BLIND_PARTS):
        raise SystemExit(f"[freeze] refusing to read {p}: report-set path (blind rule)")
    return Path(p)


def under_watched(path: str) -> bool:
    """(2026-12-12, review) a repository-relative path under a watched path: equal to a watched file, or inside a
    watched directory (prefix + '/'), so eval/run_eval.py matches and eval/run_eval.py.bak does not."""
    return any(path == w or path.startswith(w + "/") for w in WATCHED_PATHS)


def blind_segment(path: str) -> bool:
    """(2026-12-12, review) the blind rule for git listings: a path SEGMENT equal to report_kl or report_sets (a
    report-set directory). A file name that merely contains the words (edit_code/report_kl.py, the code that writes
    them) is not blind. Never applied to the watched code (see code_digest)."""
    return any(seg in BLIND_PARTS for seg in path.strip('"').split("/"))


def sha256_file(p: Path) -> str | None:
    p = guard(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def manifest_path(run: Path, tag: str) -> Path:
    return run / "extra" / f"freeze_{tag or 'registered'}.json"


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True).stdout


def _porcelain_path(line: str) -> str:
    p = line[3:]
    return p.split(" -> ", 1)[-1].strip('"')


def code_digest() -> dict:
    """(2026-12-12, review) the content of the watched code as it is on disk: every file of `git ls-files -co
    --exclude-standard -- <watched paths>` (tracked and untracked, git-ignored ones left out) except __pycache__/ and
    *.pyc, and except a tracked file missing from the working tree; per file the sha256 of its bytes, and one sha256
    over the sorted 'path\0sha256\n' lines. No blind filtering here: every watched path is code (CalledProcessError /
    OSError: git unavailable, raised to git_state)."""
    out = _git("ls-files", "-z", "-co", "--exclude-standard", "--", *WATCHED_PATHS).decode("utf-8", "surrogateescape")
    rels = sorted({x for x in out.split("\0") if x and under_watched(x)})
    files = {}
    for rel in rels:
        if "__pycache__" in rel.split("/") or rel.endswith(".pyc"):
            continue
        f = ROOT / rel
        if not f.is_file():                   # deleted in the working tree (still in the index): not content
            continue
        files[rel] = hashlib.sha256(f.read_bytes()).hexdigest()
    h = hashlib.sha256()
    for rel, d in files.items():              # rels sorted: dict order is the sorted order
        h.update(rel.encode("utf-8", "surrogateescape") + b"\0" + d.encode() + b"\n")
    return {"content_sha256": h.hexdigest(), "n_files": len(files), "files": files}


def git_state() -> dict:
    """The content digest of the watched code (code_digest, pinned); HEAD, the tracked changes under the watched paths
    and the porcelain list for information (and for freeze's dirty-tree refusal). None when git is unavailable."""
    try:
        head = _git("rev-parse", "HEAD").decode().strip()
        porcelain = [x for x in _git("status", "--porcelain").decode().splitlines()
                     if x.strip() and not blind_segment(_porcelain_path(x))]   # report-set dirs: not even named
        lines = [x for x in _git("status", "--porcelain", "-uall", "--", *WATCHED_PATHS).decode().splitlines()
                 if x.strip()]
    except (OSError, subprocess.CalledProcessError):
        return None
    dig = code_digest()   # 2026-12-12 (audit): outside the try, an unreadable watched file is an error, not "no git"
    tracked = sorted(x for x in lines if not x.startswith(("??", "!!")) and under_watched(_porcelain_path(x)))
    return {"head": head, "tracked_changes": tracked, "porcelain": porcelain, **dig}


def resolve_label_dirs(items: list[str]) -> list[str]:
    out = []
    for i, d in enumerate(items, 1):
        label, d = d.split("=", 1) if "=" in d else (f"n{i}", d)
        out.append(f"{label}={guard(guard(Path(d)).resolve())}")    # 2026-12-12 (review): checked after resolve too
    return out


def repeat_of(p: Path) -> int | None:
    """The repeat index of a final[_<tag>]_<set>_r<i> directory name (None if it does not parse)."""
    try:
        return int(p.name.rsplit("_r", 1)[-1])
    except ValueError:
        return None


def report_scoring_outputs(run: Path, tag: str) -> list[Path]:
    """The report-set scoring directories of this version (names only; nothing inside is opened)."""
    X = run / "extra"
    P = FC.prefix(tag)
    return sorted(p for s in REPORT_SETS for p in X.glob(f"{P}_{s}_r*"))


def expected_names(no_b5a: bool) -> list[str]:
    """Every name the registered design (plus the post hoc seeds) would pick; the absent ones are listed."""
    names = ["q0", "n1", "n2", "n3", "orig_gen05", "orig_gen10", "b4c_best", "d2_recipe", "e4b", "e4c"]
    for k in ("b5b", "b6") + (() if no_b5a else ("b5a",)) + ("tpe2", "arch"):
        names += [f"{k}_s{s}" for s in FC.SEEDS]
    return names


ALL_ROLES = ("q0", "method", "orig", "b4c", "blind", "distilled", "b5a", "b5b", "b6", "e4b", "e4c", "posthoc_tpe",
             "posthoc_archive")
W3_EXPECTED = ("q0", "w3n1", "w3n2", "b4c_best", "b6_s0")     # 2026-12-12 (review): the registered W3 picks
W3_ROLES = ("q0", "w3_method", "b4c", "blind", "b6")
W3_ACC_RUNS = "w3n1 w3n2"                                     # run_accuracy.sh w3 evaluates W3-1 and W3-2


def snapshot(run: Path, method_runs: list[str], e4b: str | None, e4c: str | None, tag: str, no_b5a: bool,
             acc_n: str, repeats: int = 3, acc_baselines: str = "all") -> dict:
    """Everything the manifest pins, recomputed from the files (verify compares two snapshots)."""
    run = guard(guard(run).resolve())
    X = run / "extra"
    mr = resolve_label_dirs(method_runs)
    e4b = str(guard(guard(Path(e4b)).resolve())) if e4b else None
    e4c = str(guard(guard(Path(e4c)).resolve())) if e4c else None
    buf = io.StringIO()
    with redirect_stdout(buf):               # picks() prints its 'not found' lines; kept as notes
        ps = FC.picks(run, mr, e4b, e4c, no_b5a=no_b5a)
    cands = {}
    for p in ps:
        guard(p["src"])
        cands[p["name"]] = {"role": p["role"], "src": p["src"], "config_hash": config_hash(p["config"])}
    roles = {c["role"] for c in cands.values()}
    tasks_f = X / "accuracy_tasks.txt"
    tasks = guard(tasks_f).read_text() if tasks_f.is_file() else None
    pre = json.loads(PREREG.read_text()) if PREREG.is_file() else {}
    return {
        "manifest_version": MANIFEST_VERSION,   # 3 (2026-12-12, review): code = content digest
        "run_dir": str(run),
        "version": {"VER": tag or None, "NO_B5A": bool(no_b5a)},
        "inputs": {"method_runs": mr, "e4b_run": e4b, "e4c_run": e4c},
        "candidates": cands,
        "absent_names": [n for n in expected_names(no_b5a) if n not in cands],
        "absent_roles": [r for r in ALL_ROLES if r not in roles and not (r == "b5a" and no_b5a)],
        "pick_notes": [x for x in buf.getvalue().splitlines() if x.strip()],
        "accuracy": {"tasks_txt": tasks, "tasks_used": tasks.splitlines()[0] if tasks else None,
                     "margins_sha256": sha256_file(X / "accuracy_margins.json"),
                     "acc_n": " ".join(str(acc_n or "1 2 3").split()),
                     "acc_baselines": acc_baselines},
        "scoring": {"repeats": int(repeats)},
        "prereg": {"delta": (pre.get("criteria") or {}).get("delta"), "paper_a_json_sha256": sha256_file(PREREG),
                   "paper_a_fix1_md_sha256": sha256_file(PREREG_FIX1)},
    }


def snapshot_w3(run: Path, w3_runs: list[str], w3_ver: str, acc_dir: str | None, repeats: int = 3) -> dict:
    """(2026-12-12, review) the W3 judgment's manifest content (see the header), recomputed from the files."""
    run = guard(guard(run).resolve())
    X = run / "extra"
    wr = resolve_label_dirs(w3_runs)
    buf = io.StringIO()
    with redirect_stdout(buf):
        ps = FC.picks_w3(run, wr)
    cands = {}
    for p in ps:
        guard(p["src"])
        cands[p["name"]] = {"role": p["role"], "src": p["src"], "config_hash": config_hash(p["config"])}
    roles = {c["role"] for c in cands.values()}
    grid = {}
    for p in sorted((X / "configs" / "b4c_grid").glob("*.json")):
        grid[p.stem] = config_hash(json.loads(guard(p).read_text()))
    ad = guard(guard(Path(acc_dir)).resolve()) if acc_dir else None
    tasks_f = ad / "accuracy_tasks.txt" if ad else None
    tasks = guard(tasks_f).read_text() if tasks_f is not None and tasks_f.is_file() else None
    pre = json.loads(PREREG.read_text()) if PREREG.is_file() else {}
    return {
        "manifest_version": MANIFEST_VERSION,
        "kind": "w3",
        "run_dir": str(run),
        "version": {"VER": W3_TAG, "W3_VER": w3_ver or None},
        "inputs": {"w3_runs": wr, "acc_dir": str(ad) if ad else None},
        "candidates": cands,
        "absent_names": [n for n in W3_EXPECTED if n not in cands],
        "absent_roles": [r for r in W3_ROLES if r not in roles],
        "pick_notes": [x for x in buf.getvalue().splitlines() if x.strip()],
        "knapsack_grid": {"cells": grid, "scores_sha256": sha256_file(X / "b4c_grid" / "scores.json")},
        "accuracy": {"tasks_txt": tasks, "tasks_used": tasks.splitlines()[0] if tasks else None,
                     "acc_runs": W3_ACC_RUNS,
                     "margins": "written by run_accuracy.sh w3 from W3 Q_0 before any W3 method accuracy"},
        "scoring": {"repeats": int(repeats)},
        "prereg": {"delta": (pre.get("criteria") or {}).get("delta"), "paper_a_json_sha256": sha256_file(PREREG),
                   "paper_a_fix1_md_sha256": sha256_file(PREREG_FIX1)},
    }


def code_part(g: dict | None) -> dict | None:
    """What is pinned of the code: the working-tree content digest only (HEAD, the tracked-change list and the
    porcelain list are informational: git_head, git_tracked_changes, git_status_porcelain)."""
    return None if g is None else {k: g[k] for k in ("content_sha256", "n_files", "files")}


def diff(a, b, path: str = "") -> list[str]:
    """Readable differences between the frozen (a) and the recomputed (b) values."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if path == "" and k in INFO_KEYS:
                continue
            p = f"{path}.{k}" if path else k
            if k not in a:
                out.append(f"  + {p}: new now ({json.dumps(b[k], default=str)[:200]})")
            elif k not in b:
                out.append(f"  - {p}: frozen ({json.dumps(a[k], default=str)[:200]}), gone now")
            else:
                out += diff(a[k], b[k], p)
        return out
    if a != b:
        return [f"  ~ {path}: frozen {json.dumps(a, default=str)[:300]} -> now {json.dumps(b, default=str)[:300]}"]
    return []


def parse_utc(s: str) -> datetime:
    try:
        return datetime.strptime(s, TS_FMT).replace(tzinfo=timezone.utc)
    except ValueError:
        raise SystemExit(f"[freeze] --utc {s!r}: expected YYYY-MM-DDTHH:MM:SSZ") from None


def tag_of(a) -> str:
    """The output tag: W3_TAG under --w3 (run_w3_final.sh's final_w3_*), else --tag."""
    if getattr(a, "w3", False):
        if a.tag and a.tag != W3_TAG:
            raise SystemExit(f"[freeze] --w3 uses the tag {W3_TAG!r} (final_compare.py score --tag w3), not {a.tag!r}")
        return W3_TAG
    return a.tag or ""


def take_snapshot(a, *, method_runs=None, e4b=None, e4c=None, no_b5a=None, repeats=None, w3_runs=None) -> dict:
    """snapshot() or snapshot_w3() for the arguments (the keyword values override them: verify --accuracy-step)."""
    reps = a.repeats if repeats is None else repeats
    if getattr(a, "w3", False):
        return snapshot_w3(Path(a.run_dir), a.w3_runs if w3_runs is None else w3_runs, a.w3_ver, a.acc_dir, reps)
    return snapshot(Path(a.run_dir), a.method_runs if method_runs is None else method_runs,
                    a.e4b_run if method_runs is None else e4b, a.e4c_run if method_runs is None else e4c,
                    tag_of(a), a.no_b5a if no_b5a is None else no_b5a, a.acc_n, reps, a.acc_baselines)


def freeze(a) -> int:
    run = guard(guard(Path(a.run_dir)).resolve())
    tag = tag_of(a)
    if a.w3 and not a.w3_ver:
        raise SystemExit("[freeze] --w3 needs --w3-ver fix1|registered (which editor settings the W3 runs used)")
    if a.w3 and not a.acc_dir:
        raise SystemExit("[freeze] --w3 needs --acc-dir (the main run's extra/, where accuracy_tasks.txt is)")
    out = manifest_path(run, tag)
    scored = report_scoring_outputs(run, tag)
    if scored:
        raise SystemExit(f"[freeze] report-set scoring outputs of this version exist already ({', '.join(p.name for p in scored[:4])}"
                         f"{' ...' if len(scored) > 4 else ''}): a freeze now would not be 'before unblinding'; not written")
    if out.exists() and not a.force:
        raise SystemExit(f"[freeze] {out} exists: run `verify`, or pass --force to replace it (only before any "
                         "report-set scoring)")
    if a.repeats < 1:
        raise SystemExit(f"[freeze] --repeats {a.repeats}: at least 1")
    X = guard(Path(a.acc_dir)).resolve() if a.w3 else run / "extra"   # (2026-12-11, review) the accuracy inputs
    need = ("accuracy_tasks.txt",) if a.w3 else ("accuracy_tasks.txt", "accuracy_margins.json")   # must exist
    miss = [f for f in need if not (X / f).is_file()
            or (f.endswith(".txt") and not guard(X / f).read_text().strip())]
    if miss and not a.no_accuracy:
        raise SystemExit(f"[freeze] {', '.join(miss)} missing in {X}: the accuracy step's counts and margins must be "
                         "fixed before unblinding (run_accuracy.sh noise, then write accuracy_tasks.txt); pass "
                         "--no-accuracy to freeze without them (run_accuracy.sh final / w3 then refuses)")
    g = git_state()
    if g is None and not a.allow_dirty:
        raise SystemExit("[freeze] git unavailable: the code state cannot be recorded (--allow-dirty records none)")
    if g and g["tracked_changes"] and not a.allow_dirty:
        raise SystemExit(f"[freeze] tracked files under {', '.join(WATCHED_PATHS)} are modified:\n  "
                         + "\n  ".join(g["tracked_changes"][:20])
                         + "\ncommit them first, or pass --allow-dirty (the manifest pins the working-tree content either way)")
    snap = take_snapshot(a)
    utc = a.utc or datetime.now(timezone.utc).strftime(TS_FMT)
    parse_utc(utc)
    man = {"frozen_at_utc": utc, **snap, "code": code_part(g), "allow_dirty": bool(a.allow_dirty),
           "no_accuracy": bool(a.no_accuracy), "git_head": (g or {}).get("head"),
           "git_tracked_changes": (g or {}).get("tracked_changes"),
           "git_status_porcelain": (g or {}).get("porcelain")}
    if out.exists():
        man["replaces_sha256"] = sha256_file(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    if miss:
        print(f"[freeze] WARNING (--no-accuracy): {', '.join(miss)} not written; the accuracy step is not pinned and "
              "run_accuracy.sh final will refuse", file=sys.stderr)
    print(f"[freeze] {len(snap['candidates'])} candidates, absent: {', '.join(snap['absent_names']) or '-'}; "
          f"{a.repeats} repeats; code {(g or {}).get('head', 'unknown')}"
          f"{' (dirty: working-tree content pinned)' if g and g['tracked_changes'] else ''}, "
          f"{(g or {}).get('n_files', 0)} code files -> {out} (sha256 {sha256_file(out)})")
    return 0


def label_map(items: list[str]) -> dict:
    out = {}
    for x in items or []:
        if "=" not in x:
            raise SystemExit(f"[freeze] {x!r}: expected LABEL=PATH")
        k, v = x.split("=", 1)
        out[k] = v
    return out


def check_evaluated(man: dict, acc_runs: list[str], acc_configs: list[str], w3: bool) -> list[str]:
    """(2026-12-12, review) run_accuracy.sh's evaluated inputs against the manifest: each LABEL=DIR of acc_runs must be
    a frozen method run (the same resolved directory) whose generation-5 incumbent has the frozen config hash; each
    NAME=FILE of acc_configs must have the frozen candidate's config hash."""
    probs = []
    cands = man.get("candidates") or {}
    frozen_runs = label_map((man.get("inputs") or {}).get("w3_runs" if w3 else "method_runs") or [])
    for label, d in label_map(acc_runs).items():
        rd = guard(guard(Path(d)).resolve())
        if label not in frozen_runs:
            probs.append(f"  ! accuracy run {label}={rd}: not a frozen run (frozen: {', '.join(frozen_runs) or '-'})")
            continue
        if str(rd) != frozen_runs[label]:
            probs.append(f"  ! accuracy run {label}: evaluates {rd}, the manifest froze {frozen_runs[label]}")
        inc = rd / "gen_05" / "incumbent.json"
        cfg = (json.loads(guard(inc).read_text()) if inc.is_file() else {}).get("config")
        h = config_hash(cfg) if cfg else None
        if h != (cands.get(label) or {}).get("config_hash"):
            probs.append(f"  ! accuracy run {label}: incumbent config hash {h} != frozen "
                         f"{(cands.get(label) or {}).get('config_hash')} ({inc})")
    for name, f in label_map(acc_configs).items():
        fp = guard(guard(Path(f)).resolve())
        d = json.loads(guard(fp).read_text()) if fp.is_file() else None
        h = config_hash(d["config"] if isinstance(d, dict) and "config" in d else d) if d else None
        if name not in cands:
            probs.append(f"  ! accuracy config {name}: not a frozen candidate ({fp})")
        elif h != cands[name].get("config_hash"):
            probs.append(f"  ! accuracy config {name}: config hash {h} != frozen {cands[name].get('config_hash')} ({fp})")
    return probs


BASELINE_KINDS = ("b6", "b5b", "b5a", "tpe2", "arch")     # 2026-12-12: acc_queue.KINDS (search baselines with accuracy)


def is_baseline(name: str) -> bool:
    return any(name.startswith(k + "_s") for k in BASELINE_KINDS)


def check_selection(man: dict, a, run: Path, tag: str) -> list[str]:
    """(2026-12-12, audit) run_accuracy.sh final's baseline set, recomputed here from the frozen inputs and compared
    with what it is about to evaluate (--acc-configs): NO_B5A must be the frozen one; --acc-configs must be given;
    the heldout_math report-set scoring directories must be exactly <prefix>_heldout_math_r1..r<frozen REPEATS>, each
    with scores.json; every frozen baseline candidate (kinds b6 / b5b / b5a / tpe2 / arch) must have its picked
    config configs/<prefix>/<name>.json with the frozen hash and, when the frozen ACC_BASELINES ranks it (best: b6 and
    b5a unless NO_B5A; best-per-kind / top:K: every kind; all / none: none; audit 2), a KL row in every repeat; then acc_queue.select() with the frozen mode and NO_B5A must give exactly the baseline names of
    --acc-configs. This reads the heldout_math scores.json files (written by run_final.sh after the freeze; the
    accuracy step runs after it), never anything under report_kl/ or report_sets/."""
    from edit_code.extra import acc_queue as AQ
    probs = []
    frozen_nb = bool((man.get("version") or {}).get("NO_B5A"))
    if bool(a.no_b5a) != frozen_nb:
        probs.append(f"  ! accuracy: NO_B5A={'1' if a.no_b5a else 'unset'} now, frozen "
                     f"{'1' if frozen_nb else 'unset'}")
    if not a.acc_configs:
        probs.append("  ! accuracy: no --acc-configs (run_accuracy.sh final passes every config it evaluates)")
        return probs
    mode = (man.get("accuracy") or {}).get("acc_baselines") or "all"
    X = run / "extra"
    P = FC.prefix(tag)
    reps = int((man.get("scoring") or {}).get("repeats") or 0)
    want = [f"{P}_heldout_math_r{i}" for i in range(1, reps + 1)]
    have = sorted(p.name for p in X.glob(f"{P}_heldout_math_r*"))
    if have != sorted(want):
        probs.append(f"  ! accuracy: heldout_math scoring directories {have or 'none'} != exactly {want} (frozen "
                     f"REPEATS {reps}): the baseline selection needs every frozen repeat and nothing else")
        return probs
    rows = {}
    for w in want:
        f = X / w / "scores.json"
        if not f.is_file():
            probs.append(f"  ! accuracy: {f.relative_to(run)} missing")
            continue
        for r in json.loads(guard(f).read_text()).get("rows", []):
            if r.get("kl") is not None:
                rows.setdefault(r["cid"], set()).add(w)
    if probs:
        return probs
    cands = man.get("candidates") or {}

    def ranked(n):    # (audit 2) the candidates the frozen mode ranks by KL: best = the old rule's b6_ (+ b5a_ unless
        if mode in ("all", "none"):                     # NO_B5A); best-per-kind / top:K = every kind; all / none: none
            return False
        if mode == "best":
            return n.startswith(("b6_",) if frozen_nb else ("b5a_", "b6_"))
        return True
    for n in sorted(c for c in cands if is_baseline(c)):
        cf = X / "configs" / P / f"{n}.json"
        if not cf.is_file():
            probs.append(f"  ! accuracy: frozen baseline candidate {n} has no picked config {cf.relative_to(run)}")
            continue
        d = json.loads(guard(cf).read_text())
        if config_hash(d) != cands[n].get("config_hash"):
            probs.append(f"  ! accuracy: {cf.relative_to(run)} config hash != the frozen candidate's")
        if ranked(n) and rows.get(n, set()) != set(want):
            probs.append(f"  ! accuracy: frozen baseline candidate {n} lacks a heldout_math KL row in "
                         f"{sorted(set(want) - rows.get(n, set()))} (ACC_BASELINES={mode} ranks by it)")
    if probs:
        return probs
    buf = io.StringIO()
    with redirect_stdout(buf):
        sel = AQ.select(X, P, mode, frozen_nb)
    chosen = {r["name"] for r in sel if r["status"] == "evaluate"}
    ev = {n for n in label_map(a.acc_configs) if is_baseline(n)}
    if chosen != ev:
        probs.append(f"  ! accuracy: ACC_BASELINES={mode} selects {sorted(chosen)}, the step evaluates "
                     f"{sorted(ev)}")
    return probs


def valid_acc_baselines(mode: str) -> bool:
    """acc_queue.valid_mode (top:K: K >= 1 without leading zeros)."""
    import re
    return mode in ("all", "none", "best", "best-per-kind") or bool(re.fullmatch(r"top:[1-9][0-9]*", mode or ""))


def verify(a) -> int:
    run = guard(guard(Path(a.run_dir)).resolve())
    tag = tag_of(a)
    mp = manifest_path(run, tag)
    if not mp.exists():
        if a.w3:
            print(f"[freeze] no W3 manifest {mp}: freeze the W3 inputs BEFORE any W3 report-set scoring:\n"
                  f"  python -I edit_code/extra/freeze_manifest.py freeze --w3 --run-dir {a.run_dir} --w3-runs "
                  f"{' '.join(a.w3_runs)} --w3-ver {a.w3_ver} --acc-dir {a.acc_dir} --repeats {a.repeats}\n"
                  f"  (or: W3_VER={a.w3_ver or '<fix1|registered>'} STEPS=w3freeze edit_code/extra/run_fix1_round.sh)",
                  file=sys.stderr)
            return 1
        print(f"[freeze] no manifest {mp}: freeze the inputs BEFORE any report-set scoring, with the same arguments:\n"
              f"  python -I edit_code/extra/freeze_manifest.py freeze --run-dir {a.run_dir} --method-runs "
              f"{' '.join(a.method_runs)}{' --e4b-run ' + a.e4b_run if a.e4b_run else ''}"
              f"{' --e4c-run ' + a.e4c_run if a.e4c_run else ''}{' --tag ' + tag if tag else ''}"
              f"{' --no-b5a' if a.no_b5a else ''} --acc-n '{a.acc_n}' --repeats {a.repeats}\n"
              f"  (or: STEPS=freeze edit_code/extra/run_fix1_round.sh for VER=fix1)", file=sys.stderr)
        return 1
    man = json.loads(mp.read_text())
    mv = man.get("manifest_version")
    if mv != MANIFEST_VERSION:                # (2026-12-12, review) older manifests pin the code differently
        print(f"[freeze] {mp} has manifest_version {mv}, this freeze_manifest.py writes and checks version "
              f"{MANIFEST_VERSION} (code pinned by a working-tree content digest; version 2 pinned git tree hashes "
              "and diffs). It cannot be verified with this code. If no report-set scoring has happened yet, freeze "
              "again with --force; otherwise verify it with the freeze_manifest.py that wrote it and report the "
              "change. Nothing was scored.", file=sys.stderr)
        return 1
    if bool(a.w3) != (man.get("kind") == "w3"):
        print(f"[freeze] {mp} is {'a W3' if man.get('kind') == 'w3' else 'a W4'} manifest; this call "
              f"{'has' if a.w3 else 'lacks'} --w3. Nothing was scored.", file=sys.stderr)
        return 1
    probs = []
    if a.accuracy_step:                       # (2026-12-11, review) run_accuracy.sh: inputs from the manifest
        inp = man.get("inputs") or {}
        repeats = int((man.get("scoring") or {}).get("repeats") or 0)
        acc = man.get("accuracy") or {}
        if man.get("no_accuracy") or not acc.get("tasks_txt"):
            probs.append("  ! accuracy: the manifest pins no accuracy inputs (frozen with --no-accuracy or without "
                         "accuracy_tasks.txt): the accuracy step was not fixed before unblinding")
        elif not a.w3 and not acc.get("margins_sha256"):    # 2026-12-12 (review): the margins must be pinned too
            probs.append("  ! accuracy: the manifest pins no accuracy_margins.json (margins_sha256 missing): the "
                         "accuracy step was not fixed before unblinding")
        if a.w3:
            snap = take_snapshot(a, w3_runs=inp.get("w3_runs") or [], repeats=repeats)
        else:
            snap = take_snapshot(a, method_runs=inp.get("method_runs") or [], e4b=inp.get("e4b_run"),
                                 e4c=inp.get("e4c_run"), no_b5a=bool((man.get("version") or {}).get("NO_B5A")),
                                 repeats=repeats)
        probs += check_evaluated(man, a.acc_runs, a.acc_configs, a.w3)
    else:
        snap = take_snapshot(a)
    now = {**snap, "code": code_part(git_state()) if man.get("code") is not None else None,
           "allow_dirty": man.get("allow_dirty"), "no_accuracy": man.get("no_accuracy")}
    if a.accuracy_step and not a.w3:          # 2026-12-12 (audit): the baseline set, recomputed from frozen inputs
        probs += check_selection(man, a, run, tag)
    probs += diff({k: v for k, v in man.items()}, now)
    # 2026-12-12 (review): the manifest file's mtime is on the same filesystem clock as the outputs beside it
    t0 = min(parse_utc(man["frozen_at_utc"]).timestamp(), mp.stat().st_mtime) - MTIME_SKEW_S
    frozen_reps = (man.get("scoring") or {}).get("repeats")
    for p in report_scoring_outputs(run, tag):
        r = repeat_of(p)
        if frozen_reps is not None and (r is None or r < 1 or r > int(frozen_reps)):
            probs.append(f"  ! {p.relative_to(run)}: repeat {r} outside the frozen 1..{frozen_reps} repeats")
        for q in [p] + sorted(p.glob("*.json")):
            if q.stat().st_mtime < t0:
                probs.append(f"  ! {q.relative_to(run)}: written before the freeze ({man['frozen_at_utc']})")
                break
    if probs:
        print(f"[freeze] {mp} does NOT match the current inputs ({len(probs)} difference(s)):", file=sys.stderr)
        print("\n".join(probs), file=sys.stderr)
        print("Nothing was scored. If no report-set scoring has happened yet, freeze again (--force); otherwise the "
              "change happened after unblinding and must be reported.", file=sys.stderr)
        return 1
    print(f"[freeze] ok: {mp} matches ({len(man['candidates'])} candidates, frozen {man['frozen_at_utc']}, "
          f"sha256 {sha256_file(mp)})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["freeze", "verify"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--method-runs", nargs="*", default=[], help="LABEL=DIR, as final_compare.py picks")
    ap.add_argument("--e4b-run", default=None)
    ap.add_argument("--e4c-run", default=None)
    ap.add_argument("--tag", default="", help="VER (final_<tag>*); empty = the registered outputs")
    ap.add_argument("--no-b5a", action="store_true")
    ap.add_argument("--acc-n", default="1 2 3", help="run_accuracy.sh's ACC_N (which method runs get accuracy; "
                    "default '1 2 3' since 2026-12-12)")
    ap.add_argument("--acc-baselines", default="all", help="(2026-12-12) run_accuracy.sh's ACC_BASELINES: all, none, "
                    "best, best-per-kind or top:K (which search-baseline seeds get descriptive accuracy; pinned)")
    ap.add_argument("--utc", default=None, help="freeze time, YYYY-MM-DDTHH:MM:SSZ (default: now)")
    ap.add_argument("--repeats", type=int, default=3, help="run_final.sh's REPEATS (pinned; 2026-12-11)")
    ap.add_argument("--no-accuracy", action="store_true",
                    help="freeze without accuracy_tasks.txt / accuracy_margins.json (run_accuracy.sh final refuses)")
    ap.add_argument("--accuracy-step", action="store_true",
                    help="verify for run_accuracy.sh final: inputs, NO_B5A and REPEATS from the manifest")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="freeze with modified tracked code (the working-tree content is pinned)")
    # 2026-12-12 (review)
    ap.add_argument("--acc-runs", nargs="*", default=[],
                    help="--accuracy-step: LABEL=DIR of every run directory run_accuracy.sh evaluates")
    ap.add_argument("--acc-configs", nargs="*", default=[],
                    help="--accuracy-step: NAME=FILE of every config file run_accuracy.sh evaluates")
    ap.add_argument("--w3", action="store_true", help="the W3 judgment's manifest (run_w3_final.sh, run_accuracy.sh w3)")
    ap.add_argument("--w3-runs", nargs="*", default=[], help="--w3: w3n1=DIR w3n2=DIR [w3n3=DIR], as w3-picks")
    ap.add_argument("--w3-ver", default=None, help="--w3: W3_VER, fix1 or registered (recorded and checked)")
    ap.add_argument("--acc-dir", default=None, help="--w3: the main run's extra/ (accuracy_tasks.txt)")
    ap.add_argument("--force", action="store_true", help="replace an existing manifest (before any report scoring)")
    a = ap.parse_args(argv)
    if not valid_acc_baselines(a.acc_baselines):
        raise SystemExit(f"[freeze] --acc-baselines {a.acc_baselines!r}: all, none, best, best-per-kind or top:K")
    return freeze(a) if a.cmd == "freeze" else verify(a)


if __name__ == "__main__":
    sys.exit(main())
