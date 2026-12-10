#!/usr/bin/env bash
# Download LiveCodeBench release_v6 (livecodebench/code_generation_lite at the pinned revision of
# data/scripts/lcb_v6_sources.json: test.jsonl, test2..test6.jsonl, ~4.49 GB) into data/raw/livecodebench/ and verify
# every file's size and SHA-256 against that file. Resumable (curl -C -), HTTP/1.1, retries.
#
#   bash data/scripts/fetch_lcb.sh            # download what is missing, then verify all six files
#   bash data/scripts/fetch_lcb.sh --verify   # verify only (exit 1 on any mismatch or missing file)
#
# The files are untrusted data: this script only downloads and hashes them (python -I, json / hashlib). Nothing in
# them is executed; the private tests are decoded only inside the grader sandbox (rse/lcb/grade.py).
# Writes data/raw/livecodebench/_provenance_lcb_v6.json (the existing _provenance.json of test6.jsonl is untouched).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SRC="$ROOT/data/scripts/lcb_v6_sources.json"
RAW="${LCB_RAW_DIR:-$ROOT/data/raw/livecodebench}"
PY="${RSI_PYTHON_CPU:-python3}"
mkdir -p "$RAW"
files() { "$PY" -I -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["files"]))' "$SRC"; }
field() { "$PY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["files"][sys.argv[2]][sys.argv[3]] if len(sys.argv) > 3 else d[sys.argv[2]])' "$SRC" "$@"; }
if [ "${1:-}" != "--verify" ]; then
  url_t="$(field url)"
  for f in $(files); do
    want_b="$(field "$f" bytes)"
    if [ -f "$RAW/$f" ] && [ "$(wc -c < "$RAW/$f" | tr -d ' ')" = "$want_b" ]; then echo "[fetch_lcb] $f present"; continue; fi
    url="${url_t/\{file\}/$f}"
    ok=0
    for i in 1 2 3 4 5 6 7 8; do
      if curl -L --fail --http1.1 -C - --retry 5 --retry-delay 5 -sS -o "$RAW/$f.part" "$url"; then ok=1; break; fi
      echo "[fetch_lcb] $f: attempt $i failed, retrying" >&2; sleep 5
    done
    [ "$ok" = 1 ] || { echo "[fetch_lcb] $f: download failed" >&2; exit 2; }
    mv "$RAW/$f.part" "$RAW/$f"
    echo "[fetch_lcb] $f downloaded"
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
    print(f"[fetch_lcb] {f} {got[f]['sha256']} {'OK' if got[f]['sha256'] == want['sha256'] else 'MISMATCH'}")
if bad:
    print("[fetch_lcb] verification FAILED:\n  - " + "\n  - ".join(bad), file=sys.stderr); sys.exit(1)
(raw / "_provenance_lcb_v6.json").write_text(json.dumps({"repo": src["repo"], "revision": src["revision"],
    "release": src["release"], "files": got, "verified_utc": time.strftime("%FT%TZ", time.gmtime())}, indent=1))
print("[fetch_lcb] all six files verified")
EOF
