#!/usr/bin/env bash
# Laptop end-to-end test of the rchain scripts in mock mode: no GPU, no model, no item file. Real manifests and ids
# (rse/data/sets_v1.json, the math exclusions, rse/data/sets_rchain_math.json), synthetic code manifests (mock T_S and
# mock code folds), fw01.gen mock generation, the mock guard, MockLoRA artifacts, mock merged model dirs, the mock notes
# writer, and the real lock / driver / probe / filter / gate / merge / final code.
#   bash scripts/rse/rchain_mock_e2e.sh [chain3|twoempty|code1|fork3|fork3r|all]      (default all)
#   RSE_OUT_BASE   output base dir (default a fresh mktemp -d; delete it afterwards)
#   RCHAIN_E2E_LATER_SESSIONS  session backend of generations 2-3 of chain3 and of twoempty (default lora: the
#                  lora_code mock launch in every generation; the whole 'all' run takes ~1 minute on a laptop, far
#                  under the 8-minute budget that would switch them to 'synthetic')
# Scenarios:
#   chain3    math, RSE_RCHAIN_MOCK_PLAN {1 accept, 2 empty, 3 accept}, RSE_RCHAIN_MOCK_MAX_GENS=3, seeds in generation 1
#             (default RSE_RCHAIN_SEEDS=gen1): the scripted seed SD_t02 tops the probe and is ACCEPTED in generation 1
#             (kind 'seed' in filter / gate / accept / chain / final records), the top 3 keep an editor candidate,
#             and editor thread 5 lengthens its outputs (RSE_RCHAIN_MOCK_LENGTH) and is filtered as 'length_increase';
#             generation 3 accepts an editor candidate (no seeds after generation 1). Every generation
#             runs the real lora_code mock session launch on the current (mock merged) model; generation 2 dies right after its sessions step
#             (RSE_RCHAIN_MOCK_DIE_AFTER=sessions) and is rerun: no second allocation, probe results reused, it
#             completes; generation 3; then the stop reason is max_gens and the next rchain_gen.sh exits 8. Final
#             evaluation: RSE_RCHAIN_MOCK_FINAL=fail first (verdict not pass; its final/ dir is moved aside), then
#             pass (verdict pass).
#   twoempty  math, plan {1 empty, 2 empty}: rchain_loop.sh stops with 'two_empty' after 2 generations.
#   code1     code, mock T_S + mock fold manifests, synthetic sessions, one generation to 'done' (max_gens 1).
#   fork3     math, default switches (seeds off, prior off, length filter off) + the recipe baseline on: generation 1
#             (accept), then generation 2 FORKED into arms B (probe off + raw), P (probe on + raw), F (probe on + notes)
#             with one joint gate and the readout, arm F continues (accept), generation 3 (empty), final (pass) with
#             R_sel, the path-matched R_final and the baseline; then the AIME bench (mock items).
#   chain3 sets RSE_RCHAIN_SEEDS=gen1 RSE_RCHAIN_LENGTH_FILTER=on RSE_RCHAIN_PRIOR=on (the non-default switches).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$(cd "$here/../.." && pwd -P)"
mode="${1:-all}"
base="${RSE_OUT_BASE:-$(mktemp -d)}"; mkdir -p "$base"; base="$(cd "$base" && pwd -P)"
PY="${RSI_PYTHON:-$root/eval/.venv/bin/python}"
LATER="${RCHAIN_E2E_LATER_SESSIONS:-lora}"
export RSE_MOCK=1 RSE_N_BOOT="${RSE_N_BOOT:-200}" RSE_GPUS="${RSE_GPUS:-0,1,2}"
export RSE_ITEMS_DIR="$base/items"            # mock: no item file is read (the views build synthetic rows)
for v in $(compgen -e | grep -E '^(RSE_RCHAIN_|RSE_B32_|RSE_I2_MOCK_|RSE_LCB_MOCK_)' || true); do unset "$v"; done
unset RSE_DRY_RUN RSI_DATA_VIEW RSE_TOKENIZER RSE_TOKENIZER_SHA 2> /dev/null || true

fail() { echo "[e2e/$1] $2"; [ -n "${3:-}" ] && [ -f "$3" ] && tail -40 "$3"; exit 1; }
run() {   # run TAG SCRIPT WANT_RC
  local tag="$1" script="$2" want="$3" rc=0
  echo "== [$tag] $script (want exit $want)"
  bash "$here/$script.sh" > "$base/$tag.log" 2>&1 || rc=$?
  [ "$rc" = "$want" ] || fail "$tag" "$script exited $rc, wanted $want: $base/$tag.log" "$base/$tag.log"
}
pyc() { (cd "$root" && "$PY" -I -c "import sys; sys.path[:0] = ['.', 'eval']
$1" "${@:2}"); }

snapshot() {   # snapshot GEN_DIR -> sha of the allocation + every probe result (name, sha, mtime)
  pyc 'import hashlib, json, os, sys
from pathlib import Path
g = Path(sys.argv[1]); out = {}
for p in sorted(g.glob("sessions/rchain_g*/gen_00/rse_allocation.json")) + sorted(g.glob("probe/results/*.json")):
    out[str(p.relative_to(g))] = [hashlib.sha256(p.read_bytes()).hexdigest(), os.stat(p).st_mtime_ns]
print(json.dumps(out, sort_keys=True))' "$1"
}

chain3() {
  export RSE_RCHAIN_DOMAIN=math RSE_RCHAIN_OUT="$base/chain3"
  export RSE_RCHAIN_MOCK_PLAN='{"1": "accept", "2": "empty", "3": "accept"}' RSE_RCHAIN_MOCK_MAX_GENS=3
  export RSE_RCHAIN_SEEDS=gen1 RSE_RCHAIN_LENGTH_FILTER=on RSE_RCHAIN_PRIOR=on
  unset RSE_RCHAIN_MOCK_SESSIONS RSE_RCHAIN_MOCK_FINAL RSE_RCHAIN_MOCK_DIE_AFTER 2> /dev/null || true
  rm -rf "$RSE_RCHAIN_OUT"
  run chain3_prepare rchain_00_prepare 0
  RSE_RCHAIN_MOCK_LENGTH='{"1": {"t05": 0.6, "CA_t05": 0.6}}' run chain3_g1 rchain_gen 0
  pyc 'import json, sys
r = sys.argv[1] + "/gens/g01"
sd = json.load(open(r + "/seeds/seeds.json"))
assert sd["enabled"] and sd["mode"] == "gen1" and [x["name"] for x in sd["rows"] if x["kind"] == "seed"] == \
    ["SD_t01", "SD_t02", "SD_t03", "SD_t04", "SD_t05"], sd["rows"]
f = json.load(open(r + "/filter.json"))
by = {x["name"]: x for x in f["ranked"]}
assert by["CA_t05"]["reject_reason"] == "length_increase" and not by["CA_t05"]["eligible"], by["CA_t05"]
assert by["CA_t05"]["dLen"] > 1500, by["CA_t05"]["dLen"]
assert all(by[n]["kind"] == "seed" and by[n]["origin"].startswith("scripted") for n in by if n.startswith("SD_"))
assert f["top"][0] == "SD_t02" and "editor" in f["top_kinds"].values(), (f["top"], f["top_kinds"])
g = json.load(open(r + "/gate/gate.json"))
assert g["accepted"] == "SD_t02" and g["accepted_kind"] == "seed", (g["accepted"], g.get("accepted_kind"))
a = json.load(open(r + "/accept.json"))
assert a["kind"] == "seed" and a["origin"] == "scripted seed" and a["random_name"] == "SDR_t02", a
c = {x["card"]: x for x in json.load(open(r + "/cards/cards.json"))}
assert c["SD_t02"]["kind"] == "seed" and c["SD_t02"]["origin"].startswith("scripted") and c["SD_t02"]["gate"]["accepted"]
assert "SDR_t02" in c and "dLen" in c["SD_t02"]["probes"][0]
assert "prior evidence from iter-1 (script-written)" in open(r + "/experience/attr.txt").read()
assert json.load(open(r + "/experience/inputs.json"))["prior_evidence"]["label"] == "prior evidence from iter-1 (script-written)"
nm = json.load(open(r + "/cards/notes_meta.json"))
assert nm["n_seed_cards"] == 5 and nm["prior_evidence_in_prompt"] and nm["notes_origin"] == "model-written"
print("[e2e/chain3] generation 1: seed SD_t02 accepted; CA_t05 filtered (length_increase, dLen %+.0f); top %s"
      % (by["CA_t05"]["dLen"], f["top"]))' "$RSE_RCHAIN_OUT" || fail chain3 "generation-1 seed / length checks failed"
  export RSE_RCHAIN_MOCK_SESSIONS="$LATER"
  RSE_RCHAIN_MOCK_DIE_AFTER=sessions run chain3_g2_die rchain_gen 1
  local s1 s2
  s1="$(snapshot "$RSE_RCHAIN_OUT/gens/g02")"
  pyc 'import json, sys
st = json.load(open(sys.argv[1] + "/gens/g02/state.json"))["steps"]
assert list(st)[-1] == "sessions" and "filter" not in st, list(st)' "$RSE_RCHAIN_OUT" \
    || fail chain3 "generation 2 did not stop right after its sessions step"
  run chain3_g2_resume rchain_gen 0
  s2="$(snapshot "$RSE_RCHAIN_OUT/gens/g02")"
  pyc 'import json, sys
a, b = json.loads(sys.argv[1]), json.loads(sys.argv[2])
alloc = [k for k in a if k.endswith("rse_allocation.json")]
assert alloc, "no allocation file in generation 2"
for k in a:
    assert b.get(k) == a[k], ("changed on resume", k)
print("[e2e/chain3] resume: allocation and %d probe result(s) unchanged" % (len(a) - len(alloc)))' "$s1" "$s2" \
    || fail chain3 "the resume of generation 2 re-allocated or recomputed probes"
  run chain3_g3 rchain_gen 0
  run chain3_g4 rchain_gen 8
  pyc 'import json, sys
r = sys.argv[1]
ch = json.load(open(r + "/chain.json"))
st = {k: v["status"] for k, v in ch["generations"].items()}
assert st == {"1": "accepted", "2": "empty", "3": "accepted"}, st
assert ch["stop"]["reason"] == "max_gens" and ch["stop"]["n_done"] == 3, ch["stop"]
lk = lambda g: json.load(open(r + "/gens/g%02d/run_lock.json" % g))["core"]
m1 = json.load(open(r + "/gens/g01/model.json")); m2 = json.load(open(r + "/gens/g02/model.json"))
m3 = json.load(open(r + "/gens/g03/model.json"))
assert m1["source"] == "merged" and m2["source"] == "carried" and m2["path"] == m1["path"] and m3["source"] == "merged"
assert lk(2)["model_path"] == m1["path"] and lk(3)["model_path"] == m1["path"], (lk(2)["model_path"], lk(3)["model_path"])
assert lk(1)["model_path"] == json.load(open(r + "/run_lock.json"))["core"]["model_path"]
for g in (1, 2, 3):
    gj = json.load(open(r + "/gens/g%02d/gate/gate.json" % g))
    assert "random_would_accept" in gj or gj.get("skipped"), g
    assert (json.load(open(r + "/gens/g%02d/accept.json" % g))["accepted"]) == (g != 2), g
import os
assert len([f for f in os.listdir(r + "/edits") if "__random" in f]) == 2
acc = {k: (v.get("accepted") or {}).get("kind") for k, v in ch["generations"].items()}
assert acc == {"1": "seed", "2": None, "3": "editor"}, acc
assert not json.load(open(r + "/gens/g03/seeds/seeds.json"))["enabled"]
print("[e2e/chain3] statuses", st, "stop", ch["stop"]["reason"])' "$RSE_RCHAIN_OUT" || fail chain3 "chain record checks failed"
  if [ -f "$here/rchain_final.sh" ]; then
    RSE_RCHAIN_MOCK_FINAL=fail run chain3_final_fail rchain_final 0
    pyc 'import json, sys
f = json.load(open(sys.argv[1] + "/final/final.json"))
assert f["verdict"] != "pass", f["verdict"]
print("[e2e/chain3] final (fail plan): verdict", f["verdict"])' "$RSE_RCHAIN_OUT" || fail chain3 "final (fail) checks failed"
    mv "$RSE_RCHAIN_OUT/final" "$RSE_RCHAIN_OUT/final_failplan"
    RSE_RCHAIN_MOCK_FINAL=pass run chain3_final_pass rchain_final 0
    pyc 'import json, sys
f = json.load(open(sys.argv[1] + "/final/final.json"))
assert f["verdict"] == "pass", f["verdict"]
assert f["composition"] == {"model_written": [3], "seed_like": [], "scripted_seed": [1]}, f["composition"]
assert f["seeds_mode"] == "gen1" and f["prior_evidence_present"]["1"] and f["controls"]["path_matched"] == "R_final"
assert f["judge"]["strict_control"] == "R_sel" and "R_sel" in f["stacked"]
assert "scripted seeds in generations [1]" in open(sys.argv[1] + "/final/report.md").read()
print("[e2e/chain3] final (pass plan): verdict pass")' "$RSE_RCHAIN_OUT" || fail chain3 "final (pass) checks failed"
    unset RSE_RCHAIN_SEEDS RSE_RCHAIN_LENGTH_FILTER RSE_RCHAIN_PRIOR
  else
    echo "[e2e/chain3] scripts/rse/rchain_final.sh missing: final evaluation not exercised"
  fi
}

twoempty() {
  export RSE_RCHAIN_DOMAIN=math RSE_RCHAIN_OUT="$base/twoempty"
  export RSE_RCHAIN_MOCK_PLAN='{"1": "empty", "2": "empty"}' RSE_RCHAIN_MOCK_SESSIONS="$LATER"
  unset RSE_RCHAIN_MOCK_MAX_GENS RSE_RCHAIN_MOCK_FINAL RSE_RCHAIN_MOCK_DIE_AFTER 2> /dev/null || true
  rm -rf "$RSE_RCHAIN_OUT"
  run twoempty_prepare rchain_00_prepare 0
  run twoempty_loop rchain_loop 0
  pyc 'import json, os, sys
r = sys.argv[1]
ch = json.load(open(r + "/chain.json"))
assert ch["stop"]["reason"] == "two_empty" and ch["stop"]["n_done"] == 2, ch["stop"]
assert not os.path.exists(r + "/gens/g03"), "a third generation was started"
print("[e2e/twoempty] stop", ch["stop"])' "$RSE_RCHAIN_OUT" || fail twoempty "stop rule checks failed"
}

code1() {
  export RSE_RCHAIN_DOMAIN=code RSE_RCHAIN_OUT="$base/code1"
  export RSE_RCHAIN_MOCK_PLAN='{"1": "accept"}' RSE_RCHAIN_MOCK_SESSIONS=synthetic RSE_RCHAIN_MOCK_MAX_GENS=1
  unset RSE_RCHAIN_MOCK_FINAL RSE_RCHAIN_MOCK_DIE_AFTER 2> /dev/null || true
  export RSE_B32_MOCK_TACO_MANIFEST="$base/mock_sets_taco.json" RSE_RCHAIN_MOCK_FOLDS_MANIFEST="$base/mock_sets_rchain_code.json"
  pyc 'import sys
from rse.b32 import domain as DM
from rse.rchain import taco_folds as TF
DM.write_mock_taco_manifest(sys.argv[1])
TF.write_mock_folds_manifest(sys.argv[2], n_folds=5)' "$RSE_B32_MOCK_TACO_MANIFEST" "$RSE_RCHAIN_MOCK_FOLDS_MANIFEST" \
    || fail code1 "could not write the mock code manifests"
  rm -rf "$RSE_RCHAIN_OUT"
  run code1_prepare rchain_00_prepare 0
  run code1_g1 rchain_gen 0
  run code1_g2 rchain_gen 8
  pyc 'import json, sys
r = sys.argv[1]
st = json.load(open(r + "/gens/g01/state.json"))["steps"]
assert "done" in st, list(st)
h = json.load(open(r + "/gens/g01/health/stage.json"))["spec"]; hs = json.load(open(r + "/gens/g01/health_s/stage.json"))["spec"]
assert h["role"] == "rchain_code:G_1" and h["dataset"] == "taco_verified" and hs["role"] == "T_S", (h["role"], hs["role"])
ch = json.load(open(r + "/chain.json"))
assert ch["generations"]["1"]["status"] in ("accepted", "empty") and ch["stop"]["reason"] == "max_gens"
print("[e2e/code1] generation 1:", ch["generations"]["1"]["status"])' "$RSE_RCHAIN_OUT" || fail code1 "code checks failed"
  unset RSE_B32_MOCK_TACO_MANIFEST RSE_RCHAIN_MOCK_FOLDS_MANIFEST
}

fork3() {
  export RSE_RCHAIN_DOMAIN=math RSE_RCHAIN_OUT="$base/fork3"
  export RSE_RCHAIN_MOCK_PLAN='{"1": "accept", "2": "accept", "3": "empty"}' RSE_RCHAIN_MOCK_MAX_GENS=3
  export RSE_RCHAIN_BASELINE=on RSE_RCHAIN_MOCK_SESSIONS="$LATER"
  unset RSE_RCHAIN_SEEDS RSE_RCHAIN_LENGTH_FILTER RSE_RCHAIN_PRIOR RSE_RCHAIN_MOCK_FINAL RSE_RCHAIN_MOCK_DIE_AFTER 2> /dev/null || true
  rm -rf "$RSE_RCHAIN_OUT"
  run fork3_prepare rchain_00_prepare 0
  run fork3_g1 rchain_gen 0
  pyc 'import json, sys
r = sys.argv[1] + "/gens/g01"
lk = json.load(open(sys.argv[1] + "/run_lock.json"))["core"]
assert lk["switches"] == {"probe": "on", "experience": "notes", "length_filter": "off", "seeds": "off", "prior": "off",
                          "baseline": "on", "gate_randoms": "off", "gate_all": "auto"}, lk["switches"]
sd = json.load(open(r + "/seeds/seeds.json"))
assert not sd["enabled"] and sd["mode"] == "off"
f = json.load(open(r + "/filter.json"))
assert f["length_filter"] == "off" and all("would_reject_length" in x for x in f["ranked"]) and f["n_seed"] == 0
assert json.load(open(r + "/experience/inputs.json"))["prior_evidence"] is None
g = json.load(open(r + "/gate/gate.json"))
assert g["baseline"]["name"] == "BL_SD_t02" and g["switches"]["baseline"] == "on" and g["accepted"] != "BL_SD_t02"
ga = g["gate_all"]
assert ga and len(ga["scored"]) > len(g["top"]) and set(g["candidates"]) == set(g["top"]), "gate_all at g1"
assert g["accepted"] in g["top"] and "probe_gate_spearman" in ga
cards = json.load(open(r + "/cards/cards.json"))
leak = [c["card"] for c in cards if c["card"] not in g["top"] and any(k.startswith("gate_") for k in (c.get("numbers") or {}))]
assert not leak, ("gate numbers outside the top-K reached the cards", leak)
print("[e2e/fork3] generation 1: default switches, baseline gated, all", len(ga["scored"]), "scored, accepted",
      g["accepted"])' "$RSE_RCHAIN_OUT"     || fail fork3 "generation-1 switch checks failed"
  pyc 'import sys
from rse.rchain import decide as DE, paths as P
r = DE.decide(P.ChainPaths(sys.argv[1], "math"), 1)
assert r["decision"] == "FORK AS PLANNED", r
print("[e2e/fork3] decide --g 1:", r["decision"])' "$RSE_RCHAIN_OUT" || fail fork3 "decide failed"
  run fork3_g2_fork rchain_fork 0
  pyc 'import json, sys
from pathlib import Path
R = Path(sys.argv[1]); r = R / "gens" / "g02"
fk = json.load(open(r / "fork.json"))
assert [a["arm"] for a in fk["arms"]] == ["B", "P", "F"] and fk["continue"] == "F"
for a, (probe, exp) in {"B": ("off", "raw"), "P": ("on", "raw"), "F": ("on", "notes")}.items():
    al = json.load(open(r / "arms" / a / "run_lock.json"))["core"]
    assert al["switches"]["probe"] == probe and al["switches"]["experience"] == exp, (a, al["switches"])
    fl = json.load(open(r / "arms" / a / "filter.json"))
    assert fl["switches"]["probe"] == probe and fl["fork_arm"] == a
    inp = json.load(open(r / "arms" / a / "experience" / "inputs.json"))
    txt = open(inp["text_file"]).read()
    assert "## Objective of this generation" in txt and "iter-1" not in txt
    assert ("## The probe tool" in txt) == (probe == "on") and ("## No readout during the session" in txt) == (probe == "off")
    if exp == "raw":
        assert "raw practice history" in txt and inp["arm"] == "raw-native"
    ph = json.load(open(r / "arms" / a / "sessions" / "phase.json"))
    if probe == "off":
        assert all(x["probe_kind"] == "script" for x in fl["ranked"] if x.get("probe_kind")), a
        assert not list((r / "arms" / a / "probe" / "results").glob("t*.json")), "editor probes in a probe-off arm"
ro = json.load(open(r / "fork_readout.json"))
assert set(ro["arms"]) == {"B", "P", "F"} and set(ro["paired_differences"]) == {"B-P", "B-F", "P-F"}
for a, x in ro["arms"].items():
    assert x["n_allocated"] == 8 and x["mean_dC_H_per_allocated"] is not None, (a, x)
assert ro["arms"]["B"]["probes_used_total"] == 0 and ro["arms"]["F"]["probes_used_total"] > 0
assert set(ro["two_level"]) >= {"P-B", "F-P"} and ro["two_level"]["F-P"]["preregistered"]
assert ro["two_level"]["F-P"]["dC_all"]["n_items"] == ro["n_H"] + ro["n_V"]
assert ro["session_pairing"]["seeds_equal_across_arms"] is True, ro["session_pairing"]
for a, m in ro["module3"].items():
    assert m["n_triples"] == 56 and len(ro["arms"][a]["session_points"]["dC_all"]) == 8, (a, m)
lay = json.load(open(r / "run_lock.json"))["rchain_fork_gate_layout"]
assert set(lay["filters"]) == {"B", "P", "F"} and lay["served"] > 9
g = json.load(open(r / "gate" / "gate.json"))
assert g["fork"]["arm"] == "F" and g["accepted"] and g["accepted"] in json.load(open(r / "arms/F/filter.json"))["top"]
ch = json.load(open(R / "chain.json"))
assert ch["generations"]["2"]["status"] == "accepted" and ch["generations"]["2"]["fork"]["continue"] == "F"
assert ch["generations"]["2"]["accepted"]["fork_arm"] == "F" and ch["generations"]["2"]["accepted"]["sel_random_file"]
assert (r / "cards" / "notes.md").exists() and json.load(open(r / "model.json"))["source"] == "merged"
# gate randoms off (default): candidates only, the readout says "not measured", R_sel part = probe-selected random
assert g["randoms_scored"] is False and g["best_random_row"]["construction"].startswith("probe-selected")
assert isinstance(g["aa_noise"]["zero_vs_zero_would_accept"], bool) and ro["aa_noise"] is not None
assert all(str(x["beats_random_share"]).startswith("not measured") for x in ro["arms"].values())
assert not any(a.startswith(("B_CAR", "P_CAR", "F_CAR")) for a in lay["layout"]["H"])
# diagnosis delta (generation >= 2), shared by the arms, in every arm experience
dd = json.load(open(r / "diagnosis_delta.json"))
assert dd["vs_previous"]["generation_before"] == 1 and dd["vs_M0"]["totals"]["items"] > 0
for a in ("B", "P", "F"):
    assert "## Diagnosis delta" in open(json.load(open(r / "arms" / a / "experience" / "inputs.json"))["text_file"]).read()
# the merge of generation 2 is from M_0 with both accepted deltas
m = json.load(open(r / "model.json"))
assert m["merge_from"] == "M_0" and [p[0] for p in m["parts"]] == [1, 2], m["parts"]
print("[e2e/fork3] fork readout", {a: (x["mean_dC_H_per_allocated"], x["probes_used_total"]) for a, x in ro["arms"].items()},
      "pairs", {k: v["point"] for k, v in ro["paired_differences"].items()})' "$RSE_RCHAIN_OUT"     || fail fork3 "fork checks failed"
  run fork3_g3 rchain_gen 0
  run fork3_g4 rchain_gen 8
  RSE_RCHAIN_MOCK_FINAL=pass run fork3_final rchain_final 0
  pyc 'import json, sys
R = sys.argv[1]
f = json.load(open(R + "/final/final.json"))
assert f["verdict"] == "pass" and f["accepted_generations"] == [1, 2], (f["verdict"], f["accepted_generations"])
assert f["judge"]["strict_control"] == "R_sel" and f["judge"]["path_matched"]["control"] == "R_final"
assert f["judge"]["baseline"]["name"] == "BL_SD_t02" and set(f["stacked"]) == {"M_final", "R_final", "R_sel", "BL_SD_t02"}
assert f["fork_arms"] == {"2": "F"} and f["final_role"]["role"] == "rchain_math:G_final" and f["final_role"]["n"] == 300
assert "stacked adapters on M_0" in open(R + "/final/report.md").read()
mc = f["merged_check"]
assert mc["n_items"] == 48 and mc["merged_generation"] == 2 and "Merged-vs-stacked" in open(R + "/final/report.md").read()
assert f["judge"]["primary"]["n_items"] == 300 and "M_final_vs_R_sel" in f["judge"]["primary"]
before = open(R + "/final/final.json").read()
print("[e2e/fork3] final: pass with R_sel strict, R_final path-matched, baseline reported")' "$RSE_RCHAIN_OUT"     || fail fork3 "final checks failed"
  local h1 h2
  h1="$(shasum "$RSE_RCHAIN_OUT/final/final.json")"
  RSE_RCHAIN_MOCK_FINAL=pass run fork3_final_again rchain_final 0
  h2="$(shasum "$RSE_RCHAIN_OUT/final/final.json")"
  [ "$h1" = "$h2" ] || fail fork3 "a rerun of the final rewrote final.json"
  if [ -f "$here/rchain_bench.sh" ]; then
    pyc 'import json, sys
from pathlib import Path
R = Path(sys.argv[1])
for a in ("P", "F"):                       # item 12a: pre-warmed arms passed the barrier after their probe service
    ph = json.load(open(R / "gens/g02/arms" / a / "sessions/phase.json"))["attempts"][-1]
    assert ph["parallel_warmup"] and ph["barrier"]["proposals_start"], ph
for st, reused in (("gens/g01/gate/V", True), ("gens/g02/fork_gate/V", True), ("final/H", True), ("final/V", True),
                   ("final/merged_check/run/stage", False)):
    m = json.load(open(R / st / "score_meta.json"))
    assert m["servers"]["reused"] is reused, (st, m["servers"])
assert json.load(open(R / "gens/g02/fork_gate/H/stage.json"))["spec"]["order_policy"]["policy"] == "longest_expected_first"
assert "concurrency" in json.load(open(R / "gens/g01/run_lock.json"))["rchain_gate_layout"]
print("[e2e/fork3] barrier, server reuse, order policy, frozen concurrency")' "$RSE_RCHAIN_OUT" \
      || fail fork3 "throughput checks failed"
    RSE_RCHAIN_BENCH_GENS=on run fork3_bench rchain_bench 0
    pyc 'import json, sys
b = json.load(open(sys.argv[1] + "/bench/bench.json"))
assert set(b["benchmarks"]) == {"aime24", "aime25"} and b["samples_per_problem"] == 16
for k in ("aime24", "aime25", "pooled"):
    m = b["readouts"][k]
    assert {"M_0", "M_final", "R_sel", "R_final"} <= set(m["models"]), m["models"].keys()
    assert "avg@16" in m["models"]["M_0"] and "pass@16" in m["models"]["M_0"]
assert b["reporting_only"] and "300-item final fold" in open(sys.argv[1] + "/bench/report.md").read()
assert json.load(open(sys.argv[1] + "/run_lock.json"))["rchain_bench"]["reporting_only"] is True
assert b["n_problems"] == {"aime24": 30, "aime25": 30} and b["with_generations"] is True and "M_g01" in b["models"]
assert "M_final - R_sel" in b["readouts"]["pooled"]["diffs"] and "M_final - M_0" in b["readouts"]["pooled"]["diffs"]
print("[e2e/fork3] bench:", {k: b["readouts"][k]["models"]["M_final"]["avg@16"] for k in ("aime24", "aime25")})'       "$RSE_RCHAIN_OUT" || fail fork3 "bench checks failed"
  fi
  unset RSE_RCHAIN_BASELINE
}

smoke() {
  # the H800 smoke in its own chain dir, before prepare (review round 2, item 10); estimate reads its throughput
  export RSE_RCHAIN_DOMAIN=math RSE_RCHAIN_OUT="$base/smoke"
  export RSE_RCHAIN_MOCK_SESSIONS=synthetic
  unset RSE_RCHAIN_MOCK_PLAN RSE_RCHAIN_GATE_RANDOMS RSE_RCHAIN_SEEDS 2> /dev/null || true
  rm -rf "$RSE_RCHAIN_OUT" "${RSE_RCHAIN_OUT}_smoke"
  run smoke_smoke rchain_smoke 0
  run smoke_prepare rchain_00_prepare 0
  pyc 'import json, sys
s = json.load(open(sys.argv[1] + "_smoke/smoke.json"))
assert s["passed"] and s["steps"]["multi"]["n_adapters"] == 24 and s["steps"]["multi"]["served_loras_per_replica"] == 26
assert s["steps"]["probe"]["ok"] and s["steps"]["multi"]["n_items"] == 20
assert json.load(open(sys.argv[1] + "/smoke.json"))["measured"]["tokens_per_s_per_replica_multi_lora"] > 0
sw = s["steps"]["multi"]["sweep"]
assert [x["concurrency"] for x in sw] == [24, 28, 32, 36, 40], sw
assert all(x["replay"]["comparable"] and x["servers"]["reused"] for x in sw[1:]), sw
assert all(x["new_samples"] == 20 * 2 * 25 for x in sw)
import os
os.environ["RSE_MOCK"] = "1"
from rse.rchain import fork as FK
assert FK.fork_concurrency(40, 26, env={"RSE_RCHAIN_FORK_CONCURRENCY": "measured"}, chain_root=sys.argv[1]) [0] == \
    s["measured"]["recommended_fork_concurrency"]
assert FK.fork_concurrency(40, 26, env={}, chain_root=sys.argv[1])[1].startswith("chain x 0.75")
print("[e2e/smoke] smoke passed; measured", s["measured"])' "$RSE_RCHAIN_OUT" || fail smoke "smoke checks failed"
  grep -q "smoke passed" "$base/smoke_smoke.log" || fail smoke "no pass line"
  rm -rf "${RSE_RCHAIN_OUT}_smoke"
  echo "[e2e/smoke] passed"
}

fork3r() {
  # regression (review round 2, item 2): a fork with gate randoms ON -> the continuing arm judged with its randoms,
  # gate-best R_sel parts, final pass; generation 3 (after the fork) uses the chain's locked switches
  export RSE_RCHAIN_DOMAIN=math RSE_RCHAIN_OUT="$base/fork3r"
  export RSE_RCHAIN_MOCK_PLAN='{"1": "accept", "2": "accept", "3": "empty"}' RSE_RCHAIN_MOCK_MAX_GENS=3
  export RSE_RCHAIN_GATE_RANDOMS=on RSE_RCHAIN_MOCK_SESSIONS="$LATER"
  unset RSE_RCHAIN_SEEDS RSE_RCHAIN_LENGTH_FILTER RSE_RCHAIN_PRIOR RSE_RCHAIN_MOCK_FINAL RSE_RCHAIN_MOCK_DIE_AFTER 2> /dev/null || true
  rm -rf "$RSE_RCHAIN_OUT"
  run fork3r_prepare rchain_00_prepare 0
  run fork3r_g1 rchain_gen 0
  RSE_RCHAIN_FORK_ARMS=P,F run fork3r_g2_fork rchain_fork 0
  run fork3r_g3 rchain_gen 0
  run fork3r_g4 rchain_gen 8
  RSE_RCHAIN_MOCK_FINAL=pass run fork3r_final rchain_final 0
  pyc 'import json, sys
from pathlib import Path
R = Path(sys.argv[1]); r = R / "gens" / "g02"
g = json.load(open(r / "gate" / "gate.json"))
assert g["randoms_scored"] is True and g["fork"]["randoms_scored"] is True and g["randoms"], g.get("fork")
assert g["best_random_row"]["construction"].startswith("gate-best")
ro = json.load(open(r / "fork_readout.json"))
assert all(not isinstance(x["beats_random_share"], str) for x in ro["arms"].values())
chain_sw = json.load(open(R / "run_lock.json"))["core"]["switches"]
g3 = json.load(open(R / "gens" / "g03" / "experience" / "inputs.json"))
assert g3["switches"] == chain_sw and g3["fork_arm"] is None, (g3["switches"], chain_sw)
f = json.load(open(R / "final" / "final.json"))
assert f["verdict"] == "pass" and f["accepted_generations"] == [1, 2], (f["verdict"], f["judge"]["criteria"])
assert f["judge"]["strict_control"] == "R_sel" and f["sel_random_construction"] == [
    "gate-best random (gate-scored matched randoms)"], f["sel_random_construction"]
print("[e2e/fork3r] fork with gate randoms on -> final pass vs gate-best R_sel; g3 uses the chain switches")' \
    "$RSE_RCHAIN_OUT" || fail fork3r "checks failed"
  unset RSE_RCHAIN_GATE_RANDOMS
}

t0=$(date +%s)
case "$mode" in
  chain3) chain3 ;;
  twoempty) twoempty ;;
  code1) code1 ;;
  fork3) fork3 ;;
  fork3r) fork3r ;;
  smoke) smoke ;;
  all) smoke; chain3; twoempty; code1; fork3; fork3r ;;
  *) echo "usage: $0 [smoke|chain3|twoempty|code1|fork3|fork3r|all]"; exit 2 ;;
esac
echo "[e2e] $mode passed in $(( $(date +%s) - t0 )) s (base $base)"
