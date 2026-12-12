"""The small bundle to send back after a generation (`cli.py pack --g N [--full]`): locks, frozen / diagnosis
records, probe service / results / ledger, filter, gate, accept, model.json, cards and notes metadata, state,
gpu_hours.tsv, the session launch's allocation / session / notes / candidates records and the logs (incl. server
memory lines). --full adds the editor transcripts and the scoring stage records. Never a checkpoint or an adapter.
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

SMALL = ("run_lock.json", "frozen.json", "diagnosis.json", "probe/service.json", "probe/ledger.jsonl",
         "probe/service.log", "filter.json", "gate/gate.json", "gate/report.md", "accept.json", "model.json",
         "model/merge_report.json", "cards/cards.md", "cards/ledger.md", "cards/notes.md", "cards/notes_meta.json",
         "state.json", "sessions/phase.json", "guard/guard_stability.json", "experience/inputs.json",
         "experience/prior_evidence_N0.md", "seeds/seeds.json", "diagnosis_delta.json", "decision.json", "fork.json",
         "fork_readout.json", "fork_report.md")
SMALL_GLOBS = ("probe/results/*.json", "steps/*.json", "logs/*", "sessions/rchain_g*/gen_00/rse_allocation.json",
               "sessions/rchain_g*/gen_00/rse_session.json", "sessions/rchain_g*/gen_00/rse_notes.jsonl",
               "sessions/rchain_g*/gen_00/candidates.jsonl", "*/servers/*.log", "*/score_meta.json",
               "*/throughput.jsonl", "gate/*/score_meta.json", "gate/*/throughput.jsonl", "gate/*/servers/*.log",
               "arms/*/run_lock.json", "arms/*/filter.json", "arms/*/state.json", "arms/*/experience/inputs.json",
               "arms/*/sessions/phase.json", "arms/*/seeds/seeds.json", "arms/*/probe/results/*.json",
               "arms/*/collect/candidates.json", "arms/*/logs/*", "fork_gate/*/score_meta.json",
               "fork_gate/*/throughput.jsonl", "fork_gate/*/servers/*.log")
FULL_GLOBS = ("sessions/rchain_g*/gen_00/editor/*.jsonl", "*/stage.json", "*/score_complete.json",
              "gate/*/stage.json", "gate/*/score_complete.json", "*/gen/*/records.jsonl", "gate/*/gen/*/records.jsonl")
NEVER_SUFFIX = (".safetensors", ".bin", ".pt", ".gz")
MAX_FILE = 50 * 1024 * 1024


def files(cp, g: int, full: bool = False) -> list:
    gp = cp.gen(g)
    out = []
    for rel in SMALL:
        p = gp.root / rel
        if p.is_file():
            out.append(p)
    for pat in SMALL_GLOBS + (FULL_GLOBS if full else ()):
        out += [p for p in gp.root.glob(pat) if p.is_file()]
    for p in (cp.lock, cp.record, cp.gpu_hours, cp.roles_record):
        if p.is_file():
            out.append(p)
    seen, keep = set(), []
    for p in out:
        if p in seen or p.suffix in NEVER_SUFFIX or "/model/" in str(p.relative_to(cp.root)) and p.name != \
                "merge_report.json" or p.stat().st_size > MAX_FILE:
            continue
        seen.add(p)
        keep.append(p)
    return sorted(keep)


def pack(cp, g: int, out: Path | None = None, full: bool = False) -> dict:
    out = Path(out) if out else cp.root / f"pack_g{int(g):02d}{'_full' if full else ''}.tar.gz"
    fs = files(cp, g, full)
    with tarfile.open(out, "w:gz") as t:
        for p in fs:
            t.add(p, arcname=str(p.relative_to(cp.root.parent)))
    return {"file": str(out), "n_files": len(fs), "bytes": out.stat().st_size, "full": bool(full)}


def _cmd_pack(a) -> int:
    from rse.rchain import cli as CL
    print(json.dumps(pack(CL.chain_paths(a), a.g, a.out, a.full)))
    return 0


def register(sub) -> None:
    from rse.rchain import cli as CL
    p = sub.add_parser("pack", help="small bundle of one generation to send back")
    CL.add_common(p)
    p.add_argument("--g", type=int, required=True)
    p.add_argument("--full", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_pack)
