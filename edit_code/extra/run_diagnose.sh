#!/usr/bin/env bash
# iter-01 diagnostics D1-D4 (2026-12-04, experiment_method/paper-a__FW-01-selfquant/iterations/iter-01/
# diagnostic_runs.md) on the main run $R and the method runs N1-N3 that finished generation 5. CPU only, no model.
# Reads the SELECTION set, configs, editor transcripts and the measurement cache; never report_kl/ or report_sets/.
#   edit_code/extra/run_diagnose.sh
# Run it BEFORE any GPU script: run_blind.sh (full_table.py) rewrites extra/tables/hessian_full.json and the shared
# prep/diagnostics/herr_cache.json, whose timestamps D4 compares with the method runs' generation 1.
# -> $R/extra/diagnose/iter01/: analysis_<run>.md (D1), levers.md + levers.json (D2), b4c_pick.md + scores (D3),
#    d4_cache.md (D4; a rerun keeps the first and adds d4_cache_<time>.md). Send back that folder only.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_run
OUT="$X/diagnose/iter01"
mkdir -p "$OUT"

gen5_done() { "$PY" -I -c "import json,sys; sys.exit(0 if 'gen05/done' in json.load(open('$1/state.json')) else 1)" \
  2> /dev/null; }
LEVER_RUNS=(--run "main=$R"); D4_RUNS=("main=$R"); NRUNS=()
for k in 1 2 3; do
  d="$(method_run "$k")"
  [ -f "$d/state.json" ] && D4_RUNS+=("N$k=$d")
  if [ -f "$d/state.json" ] && gen5_done "$d"; then LEVER_RUNS+=(--run "N$k=$d"); NRUNS+=("N$k=$d")
  else say "N$k ($d) has not finished generation 5: left out of D1/D2"; fi
done
[ "${#NRUNS[@]}" -gt 0 ] || die "no method run has finished generation 5"

say "D1 analyze_run (CPU, a few minutes per run)"
[ -f "$X/analysis/report.md" ] || "$PY" -I edit_code/extra/analyze_run.py --run-dir "$R" > "$OUT/d1_main.log" 2>&1 || \
  die "analyze_run failed on $R (see $OUT/d1_main.log)"
cp "$X/analysis/report.md" "$OUT/analysis_main.md"
for nr in "${NRUNS[@]}"; do
  lab="${nr%%=*}"; d="${nr#*=}"
  "$PY" -I edit_code/extra/analyze_run.py --run-dir "$d" > "$OUT/d1_$lab.log" 2>&1 || \
    die "analyze_run failed on $d (see $OUT/d1_$lab.log)"
  cp "$d/extra/analysis/report.md" "$OUT/analysis_$lab.md"
done

say "D2 diagnose_levers"
EXTRA=()
for s in blind b4c_grid diag_mask; do      # diag_mask: the iter-03 mask-swap batch M1-M3 (2026-12-05), when scored
  [ -f "$X/$s/scores.json" ] && EXTRA+=(--configs "$X/configs/$s" --scores "$X/$s/scores.json") && \
    cp "$X/$s/scores.json" "$OUT/scores_$s.json"
done
"$PY" -I edit_code/extra/diagnose_levers.py "${LEVER_RUNS[@]}" --max-gen 5 ${EXTRA[@]+"${EXTRA[@]}"} --out "$OUT" \
  > "$OUT/d2.log" 2>&1 || die "diagnose_levers failed (see $OUT/d2.log)"

say "D3 B4(c)"
if [ -f "$X/b4c_pick.md" ]; then cp "$X/b4c_pick.md" "$OUT/b4c_pick.md"
elif [ -f "$X/b4c_grid/scores.json" ]; then
  "$PY" -I edit_code/extra/make_blind.py pick-b4c --run-dir "$R" > "$OUT/b4c_pick.md"
else echo "B4(c) grid not scored yet: run edit_code/extra/run_blind.sh (after this script)" > "$OUT/b4c_pick.md"; fi

say "D4 measurement-cache timeline"
D4="$OUT/d4_cache.md"   # the first one is kept: later reruns come after run_blind.sh has rewritten the timestamps
[ -f "$D4" ] && D4="$OUT/d4_cache_$(date +%Y%m%d_%H%M).md"
"$PY" -I - "$R" "${D4_RUNS[@]}" > "$D4" <<'PYEOF'
import collections, json, os, re, sys
from datetime import datetime
from pathlib import Path

R = Path(sys.argv[1])
runs = [(s.partition("=")[0], Path(s.partition("=")[2])) for s in sys.argv[2:]]


def ts(t):
    return datetime.fromtimestamp(t).isoformat(sep=" ", timespec="seconds") if t else "missing"


def mtime(p):
    return p.stat().st_mtime if p.exists() else None


def span(d):
    """(earliest, latest) mtime of the files under d: when the generation started writing and last wrote."""
    ts_ = [p.stat().st_mtime for p in d.rglob("*") if p.is_file()] if d.exists() else []
    return (min(ts_), max(ts_)) if ts_ else (None, None)


print("# D4: measurement cache vs method runs (selection-side files only)\n")
print("## editor.explore.gpu_tools\n")
for lab, d in runs:
    m = re.findall(r"gpu_tools:\s*(\S+)", (d / "run_config.yaml").read_text()) if (d / "run_config.yaml").exists() else []
    print(f"- {lab}: {m or 'not set'}")

print("\n## Timeline (local time of the server)\n")
rows = [("full table written (extra/tables/hessian_full.json)", mtime(R / "extra/tables/hessian_full.json")),
        ("herr_cache.json last written", mtime(R / "prep/diagnostics/herr_cache.json")),
        ("full_table.log last written", mtime(R / "extra/logs/full_table.log")),
        ("blind scores (extra/blind/scores.json)", mtime(R / "extra/blind/scores.json")),
        ("B4(c) grid scores (extra/b4c_grid/scores.json)", mtime(R / "extra/b4c_grid/scores.json"))]
for lab, d in runs:
    for g in (1, 5):
        a, b = span(d / f"gen_{g:02d}")
        rows += [(f"{lab} gen_{g:02d} first file", a), (f"{lab} gen_{g:02d} last file", b)]
print("| event | time |\n|---|---|")
for name, t in sorted(rows, key=lambda r: (r[1] is None, r[1] or 0)):
    print(f"| {name} | {ts(t)} |")
log = R / "extra/logs/full_table.log"
if log.exists():
    lines = [x for x in log.read_text(errors="replace").splitlines() if x.strip()]
    keep = lines if len(lines) <= 6 else lines[:3] + ["..."] + lines[-3:]
    print("\nfull_table.log, first and last lines:\n\n```\n" + "\n".join(keep) + "\n```")

print("\n## herr_cache.json entries by setting (quantizer|bits|group size)\n")
hc = R / "prep/diagnostics/herr_cache.json"
if hc.exists():
    c = collections.Counter("|".join(k.split("|")[1:4]) + ("|sbf16" if k.endswith("|sbf16") else "")
                            for k in json.loads(hc.read_text()))
    print("| setting | entries |\n|---|---|")
    for k, v in sorted(c.items()):
        print(f"| {k} | {v} |")
else:
    print("missing")

print("\n## Editor transcripts per generation\n")
print("'group_error' counts every mention (the tool list in each thread's prompt included), so compare runs, not "
      "absolute numbers; 'uncached setting' is only the exploration refusal.\n")
print("| run | gen | threads | 'group_error' | 'uncached setting' |\n|---|---|---|---|---|")
for lab, d in runs:
    for g in range(1, 6):
        fs = sorted((d / f"gen_{g:02d}" / "editor").glob("thread_*.jsonl"))
        if not fs:
            continue
        txt = "".join(f.read_text(errors="replace") for f in fs)
        print(f"| {lab} | {g} | {len(fs)} | {txt.count('group_error')} | {txt.count('uncached setting')} |")
PYEOF

say "done: send back $OUT/ (selection set only; nothing from report_kl/)"
ls -l "$OUT"
