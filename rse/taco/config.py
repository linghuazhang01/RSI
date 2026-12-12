"""Constants of the TACO-Verified construction set T_S (code construction role of the 32k-budget experiment).

LiveCodeBench release_v6 (all 1,055 problems: L_S, L_E and the sealed L_T) is reserved for evaluation, so the code
construction material comes from likaixin/TACO-verified (MIT; derived from the BAAI/TACO train split). The shared
names below are also module constants of data/scripts/normalize_taco.py (Engineer A); rse/tests/test_taco_sets.py
asserts they are equal whenever that script exists.

Locations (environment first, then the default):
    raw        $RSE_TACO_RAW_DIR        data/raw/taco_verified/
    processed  $RSE_TACO_PROCESSED_DIR  data/processed/taco/   (NORMALISED, TESTS_INDEX, REFS, REPORT; a subdirectory
                                        because data/processed/taco_verified.jsonl belongs to the older pipeline)
    tests      $RSE_TACO_TESTS_DIR      <processed>/taco_tests/   (TESTS_FILE only; the grader's raw_dir)
    items      $RSE_TACO_ITEMS_DIR      experiment_records/rse_taco_items/   (manifest.json, T_S.jsonl)
    manifests (committed): rse/data/sets_taco.json (MANIFEST), rse/data/taco_refcheck.json (REFCHECK)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from rse import config as C

# ---- shared with data/scripts/normalize_taco.py (Engineer A)
DATASET = "taco_verified"
ROLE = "T_S"
ROLES = (ROLE,)
NORMALISED = "taco_verified.jsonl"
TESTS_FILE = "taco_tests.jsonl"
TESTS_INDEX = "taco_tests_index.json"
REFS = "taco_refs.jsonl"
REPORT = "taco_report.json"
TESTS_VERSION = "taco_tests-1"
REF_K = 3                                  # reference solutions per problem kept in REFS and run by the refcheck
SHARED = ("DATASET", "ROLE", "NORMALISED", "TESTS_FILE", "TESTS_INDEX", "REFS", "REPORT", "TESTS_VERSION", "REF_K")

# ---- selection policy (rse.taco.sets)
SEED = 42
TACO_S_SIZE = 600
DIFFICULTIES = ("MEDIUM", "MEDIUM_HARD", "HARD")      # TACO labels; pass-1 order of the cascade
QUOTA = 200                                           # per difficulty in pass 1 (3 x 200 = TACO_S_SIZE)
SHORTFALL_ORDER = ("MEDIUM_HARD", "MEDIUM", "HARD")   # pass 2: who absorbs the pass-1 shortfall, in this order
PLATFORM_ORDER = ("atcoder", "codeforces", "leetcode")                # LiveCodeBench's platforms first
OTHER_ORDER = ("codechef", "hackerrank", "codewars", "hackerearth", "aizu", "geeksforgeeks")
MIN_TESTS = 5
MAX_TESTS = 400
MAX_TEST_BYTES = 1_048_576                 # sum of UTF-8 bytes of all kept inputs + outputs (tests never truncated)
MIN_STATEMENT_CHARS = 200

# ---- leakage control against every LiveCodeBench release_v6 problem (rse.taco.sets.lcb_keys / leak_reason)
DATE_CUTOFF = "2023-05-01"                 # LiveCodeBench v6 starts 2023-05-07
# conservative stand-ins for a missing date: contests at or after these numbers are excluded
CONTEST_PROXY = {"codeforces": 1800, "abc": 300, "arc": 159, "agc": 62}
# Shingles: 8-token windows, containment >= 0.3 either way. Measured on the 1,055 lcb_v6 statements (counts only):
# with random replacement of 5% / 10% / 20% of body tokens, 8/0.3 still flags 1035 / 858 / 110 of them, while the
# scout's 13/0.5 flagged only 554 / 89 / 1; 8/0.3 matches 70 lcb rows to another lcb row (mostly true near-twins and
# leetcode boilerplate), so its false-positive cost is a few percent of the TACO pool. Exact reformatting (headers,
# LaTeX, whitespace) is caught by the stmt key for 1050 / 1055 rows.
SHINGLE_N = 8
SHINGLE_THRESHOLD = 0.3
HEAD_TOKENS = 64
MIN_STMT_TOKENS = 20                       # a body with fewer tokens has no stmt key (too generic to match on)
MIN_TITLE_CHARS = 3                        # a normalised title shorter than this has no title key
REFCHECK_OVERSAMPLE = 1.5
REFCHECK_MAX_FAULTS = 2                    # an id whose grading faulted this often is recorded as failed (grading_fault)

# ---- locations
SOURCES = C.REPO / "data" / "scripts" / "taco_sources.json"
MANIFEST = C.DATA / "sets_taco.json"
REFCHECK = C.DATA / "taco_refcheck.json"
DEFAULT_ITEMS_DIR = C.REPO / "experiment_records" / "rse_taco_items"
RAW_ENV, PROCESSED_ENV, TESTS_ENV, ITEMS_ENV = ("RSE_TACO_RAW_DIR", "RSE_TACO_PROCESSED_DIR", "RSE_TACO_TESTS_DIR",
                                                "RSE_TACO_ITEMS_DIR")


def processed_dir() -> Path:
    return Path(os.environ.get(PROCESSED_ENV) or (C.REPO / "data" / "processed" / "taco"))


def tests_dir() -> Path:
    v = os.environ.get(TESTS_ENV)
    return Path(v) if v else processed_dir() / "taco_tests"


def raw_dir() -> Path:
    return Path(os.environ.get(RAW_ENV) or (C.REPO / "data" / "raw" / "taco_verified"))


def items_dir() -> Path:
    v = os.environ.get(ITEMS_ENV)
    return Path(v).resolve() if v else DEFAULT_ITEMS_DIR


def lcb_normalised_path() -> Path:
    """data/processed/lcb_v6.jsonl (all 1,055 LiveCodeBench rows, L_T included; read only as hashed keys)."""
    from rse.lcb import config as L
    return L.processed_dir() / L.NORMALISED


def lcb_manifest_path() -> Path:
    """rse/data/sets_lcb.json: only its source.normalised.sha256 is used here (never its roles or the sealed file)."""
    from rse.lcb import config as L
    return L.MANIFEST


def policy() -> dict:
    """Every constant the selection depends on (recorded in the manifest; part of config_digest)."""
    return {"seed": SEED, "size": TACO_S_SIZE, "difficulties": list(DIFFICULTIES), "quota": QUOTA,
            "shortfall_order": list(SHORTFALL_ORDER), "platform_order": list(PLATFORM_ORDER),
            "other_order": list(OTHER_ORDER), "min_tests": MIN_TESTS, "max_tests": MAX_TESTS,
            "max_test_bytes": MAX_TEST_BYTES, "min_statement_chars": MIN_STATEMENT_CHARS,
            "date_cutoff": DATE_CUTOFF, "contest_proxy": dict(CONTEST_PROXY), "shingle_n": SHINGLE_N,
            "shingle_threshold": SHINGLE_THRESHOLD, "head_tokens": HEAD_TOKENS, "min_stmt_tokens": MIN_STMT_TOKENS,
            "min_title_chars": MIN_TITLE_CHARS, "refcheck_oversample": REFCHECK_OVERSAMPLE,
            "refcheck_max_faults": REFCHECK_MAX_FAULTS, "ref_k": REF_K}


def config_digest() -> str:
    return hashlib.sha256(json.dumps(policy(), sort_keys=True).encode()).hexdigest()[:16]
