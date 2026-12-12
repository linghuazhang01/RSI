#!/usr/bin/env bash
# Download TACO-Verified (likaixin/TACO-verified at the pinned revision of data/scripts/taco_sources.json: one file,
# taco_verified.json, 1,925,884,524 B, a pretty-printed JSON array) into data/raw/taco_verified/ and verify its size
# and SHA-256 against that file. Resumable (curl -C -), HTTP/1.1, retries. Server only: the laptop has no room.
#
#   bash data/scripts/fetch_taco.sh            # download what is missing, then verify
#   bash data/scripts/fetch_taco.sh --verify   # verify only (exit 1 on a mismatch or a missing file)
#
# Exit codes: 0 verified, 1 mismatch / missing file, 2 download failed.
# Raw dir: $TACO_RAW_DIR, else $RSE_TACO_RAW_DIR, else data/raw/taco_verified. Python: $RSI_PYTHON_CPU, else python3.
# Disk: about 1.9 GB raw, plus up to about 1.5 GB of derived tests written later by normalize_taco.py.
#
# The file is untrusted data: this script only downloads and hashes it (python -I, json / hashlib). Nothing in it is
# executed; reference solutions run only inside the grader sandbox (rse/lcb/grade.py).
# Writes <raw>/_provenance_taco.json (repo, revision, files, verified_utc) after a successful verification.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SRC="$ROOT/data/scripts/taco_sources.json"
RAW="${TACO_RAW_DIR:-${RSE_TACO_RAW_DIR:-$ROOT/data/raw/taco_verified}}"
PY="${RSI_PYTHON_CPU:-python3}"
mkdir -p "$RAW"
files() { "$PY" -I -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["files"]))' "$SRC"; }
field() { "$PY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["files"][sys.argv[2]][sys.argv[3]] if len(sys.argv) > 3 else d[sys.argv[2]])' "$SRC" "$@"; }
if [ "${1:-}" != "--verify" ]; then
  url_t="$(field url)"
  rev="$(field revision)"
  url_t="${url_t/\{revision\}/$rev}"
  for f in $(files); do
    want_b="$(field "$f" bytes)"
    if [ -f "$RAW/$f" ] && [ "$(wc -c < "$RAW/$f" | tr -d ' ')" = "$want_b" ]; then echo "[fetch_taco] $f present"; continue; fi
    url="${url_t/\{file\}/$f}"
    ok=0
    for i in 1 2 3 4 5 6 7 8; do
      if curl -L --fail --http1.1 -C - --retry 5 --retry-delay 5 -sS -o "$RAW/$f.part" "$url"; then ok=1; break; fi
      echo "[fetch_taco] $f: attempt $i failed, retrying" >&2; sleep 5
    done
    [ "$ok" = 1 ] || { echo "[fetch_taco] $f: download failed" >&2; exit 2; }
    mv "$RAW/$f.part" "$RAW/$f"
    echo "[fetch_taco] $f downloaded"
  done
fi
"$PY" -I - "$SRC" "$RAW" <<'EOF'
import hashlib, json, sys, time
from pathlib import Path
src, raw = json.load(open(sys.argv[1])), Path(sys.argv[2])
bad, got = [], {}
for f, want in src["files"].items():
    p = raw / f
    if not p.exists():
        bad.append(f"{f}: missing"); continue
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    got[f] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
    if got[f] != {"bytes": want["bytes"], "sha256": want["sha256"]}:
        bad.append(f"{f}: got {got[f]}, want {want}")
    print(f"[fetch_taco] {f} {got[f]['sha256']} {'OK' if got[f]['sha256'] == want['sha256'] else 'MISMATCH'}")
if bad:
    print("[fetch_taco] verification FAILED:\n  - " + "\n  - ".join(bad), file=sys.stderr); sys.exit(1)
(raw / "_provenance_taco.json").write_text(json.dumps({"repo": src["repo"], "revision": src["revision"],
    "files": got, "verified_utc": time.strftime("%FT%TZ", time.gmtime())}, indent=1))
print("[fetch_taco] all files verified")
EOF
