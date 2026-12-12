"""The sealed chain record R/chain.json (rse.b32.common.sealed / load_sealed).

    {version, domain, chain_core_sha, created, generations: {"<g>": entry}, stop: {...} | None, updated}
    entry = {g, status ('in_progress' | 'accepted' | 'empty'), model_in, model_in_fingerprint, model_out,
             model_out_fingerprint, fold 'G_g', accepted {name, art_digest, edit_file, random_name, random_file,
             random_digest, max_realised_rel_err} | None, gate_sha256, notes_sha256}
Every update re-seals the whole record; a hand-edited record is refused on the next load.
"""
from __future__ import annotations

import time

from rse.b32 import common as CM

VERSION = "rchain-chain-v1"


def init(cp, domain: str, chain_core_sha: str) -> dict:
    """Create chain.json once (an existing record must be of this chain)."""
    if cp.record.exists():
        d = load(cp)
        if d.get("chain_core_sha") != chain_core_sha or d.get("domain") != domain:
            raise SystemExit(f"rse.rchain: {cp.record} belongs to another chain (core / domain differ)")
        return d
    d = CM.sealed({"version": VERSION, "domain": domain, "chain_core_sha": chain_core_sha,
                   "created": time.strftime("%FT%TZ", time.gmtime()), "generations": {}, "stop": None})
    CM.dump(cp.record, d)
    return d


def load(cp) -> dict:
    return CM.load_sealed(cp.record, "the chain record (rchain_00_prepare.sh creates it)")


def _write(cp, d: dict) -> dict:
    d = dict(d, updated=time.strftime("%FT%TZ", time.gmtime()))
    d = CM.sealed(d)
    CM.dump(cp.record, d)
    return d


def update_generation(cp, g: int, entry: dict) -> dict:
    """Merge `entry` into generations[g] (created when missing)."""
    d = load(cp)
    gens = dict(d.get("generations") or {})
    cur = dict(gens.get(str(int(g))) or {"g": int(g)})
    cur.update(entry)
    cur["g"] = int(g)
    gens[str(int(g))] = cur
    d["generations"] = gens
    return _write(cp, d)


def generation(cp, g: int) -> dict | None:
    return (load(cp).get("generations") or {}).get(str(int(g)))


def set_stop(cp, state: dict) -> dict:
    d = load(cp)
    want = {k: state.get(k) for k in ("stopped", "reason", "n_done", "consecutive_empty")}
    if d.get("stop") == want:
        return d
    d["stop"] = want
    return _write(cp, d)
