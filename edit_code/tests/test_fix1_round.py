"""CPU tests of the 2026-12-09 fix1-round code (plan/prereg/paper_a_fix1.md), on fake score files and run directories:

  tag       final_compare --tag fix1 writes configs/final_fix1/, final_fix1_*, final_summary_fix1.json and never reads
            or touches the registered final_* files
  no-b5a    S1-A / S1-S read 'not tested as registered (B5(a) not run)'; every other verdict equals a run with B5(a)
  tpe       Solver-TPE rows (posthoc_tpe) appear in the descriptive section; their scores change no criterion
  w3        the W3 judgment: holds / fails / pending
  shell     bash -n of every touched script; run_final.sh / run_w3_final.sh call final_compare with the right tags
            (a fake $PY records the calls)

Run:  python -m pytest -q edit_code/tests/test_fix1_round.py
"""
from __future__ import annotations

import io
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from edit_code.common import config_hash  # noqa: E402
from edit_code.extra import aime_compare as AC  # noqa: E402
from edit_code.extra import final_compare as FC  # noqa: E402

W4 = {"default": {"bits": 4, "group_size": 128, "quantizer": "gptq"}, "embed": "bf16", "lm_head": "bf16"}
SETS = {"heldout_math": 40, "ood_code": 30, "ood_instruction_following": 30}
NAMES = {"q0": ("q0", 1.0), "n1": ("method", 0.88), "n2": ("method", 0.87), "n3": ("method", 0.86),
         "b4c_best": ("b4c", 0.966), "b1a_hawq_g128": ("blind", 1.0), "b3_depth_k12": ("blind", 0.857),
         "orig_gen05": ("orig", 0.89), "e4b": ("e4b", 1.0),
         **{f"{k}_s{s}": (k, 0.98) for k in ("b5a", "b6", "b5b") for s in (0, 1, 2)}}
TPE = {"tpe2_s0": ("posthoc_tpe", 0.9), "tpe2_s1": ("posthoc_tpe", 0.91), "tpe2_s2": ("posthoc_tpe", 0.92),
       "tpe_s2": ("posthoc_tpe", 0.95)}


def wj(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def make_scores(run: Path, names: dict, tag: str = "", seed: int = 0, sets=SETS, drop_repeat=None, drop=()) -> None:
    """Fake final scores: per set and repeat a scores.json with per-trace records (KL = base x factor x noise)."""
    P = FC.prefix(tag)
    for s, n in sets.items():
        if not (run / "report_sets" / s / "traces.json").exists():
            wj(run / "report_sets" / s / "traces.json", {"items": [{"ds": s, "id": i} for i in range(n)]})
    base = {s: [0.003 * (0.5 + random.Random(f"b{s}{i}").random()) for i in range(n)] for s, n in sets.items()}
    names = {k: v for k, v in names.items() if k not in drop}
    wj(run / "extra/configs" / f"{P}_index.json", [{"name": k, "role": v[0], "src": "-"} for k, v in names.items()])
    for s, n in sets.items():
        for r in (1, 2, 3):
            rows = []
            for cid, (_, f) in names.items():
                if drop_repeat == (cid, r):
                    continue
                rng = random.Random(f"{seed}:{cid}:{s}:{r}")         # a row's noise does not depend on the others
                recs = [{"ds": s, "id": i, "kl": base[s][i] * f * (1 + 0.01 * (rng.random() - 0.5))} for i in range(n)]
                p = run / f"extra/{P}_{s}_r{r}/evals/{cid}/kl.jsonl"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("\n".join(json.dumps(x) for x in recs))
                rows.append({"cid": cid, "kl": sum(x["kl"] for x in recs) / len(recs), "records": str(p)})
            wj(run / f"extra/{P}_{s}_r{r}/scores.json", {"rows": rows})


def summ(run: Path, **kw) -> tuple[str, dict]:
    with redirect_stdout(io.StringIO()):
        md = FC.summary(run, **kw)
    tag = kw.get("tag") or ""
    return md, json.loads((run / "extra" / (f"final_summary_{tag}.json" if tag else "final_summary.json")).read_text())


# ------------------------------------------------------------------------------------------------------------- tag
class TestVersionTag(unittest.TestCase):
    def test_tagged_and_untagged_do_not_collide(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "R"
            make_scores(run, NAMES)                                     # registered
            fix = dict(NAMES, n1=("method", 1.2), n2=("method", 1.2), n3=("method", 1.2))
            make_scores(run, fix, tag="fix1", seed=1)                   # fix1: method worse than Q_0
            md0, r0 = summ(run)
            before = (run / "extra/final_summary.json").read_bytes()
            md1, r1 = summ(run, tag="fix1")
            self.assertEqual((run / "extra/final_summary.json").read_bytes(), before)
            self.assertTrue((run / "extra/final_summary_fix1.json").exists())
            self.assertEqual(r0["status"]["S1-B"], "holds")
            self.assertEqual(r1["status"]["S1-B"], "fails")             # read its own scores only
            self.assertIn("Version `fix1`", md1)
            self.assertNotIn("Version", md0)
            self.assertNotIn("tag", r0)                                  # untagged json keeps its keys
            # the registered summary is unchanged by the existence of the fix1 files
            md0b, _ = summ(run)
            self.assertEqual(md0, md0b)

    def test_tagged_picks_keep_the_registered_picks(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run = d / "R"
            wj(run / "baseline/q0/record.json", {"config": W4})
            wj(d / "N1/gen_05/incumbent.json", {"config": dict(W4, note="reg")})
            wj(d / "N1f/gen_05/incumbent.json", {"config": dict(W4, note="fix1")})
            with redirect_stdout(io.StringIO()):
                FC.main(["picks", "--run-dir", str(run), "--method-runs", f"n1={d / 'N1'}"])
                FC.main(["picks", "--run-dir", str(run), "--method-runs", f"n1={d / 'N1f'}", "--tag", "fix1"])
            X = run / "extra/configs"
            self.assertEqual(json.loads((X / "final/n1.json").read_text())["note"], "reg")
            self.assertEqual(json.loads((X / "final_fix1/n1.json").read_text())["note"], "fix1")
            self.assertTrue((X / "final_index.json").exists() and (X / "final_fix1_index.json").exists())
            self.assertEqual(FC.prefix(""), "final")
            self.assertEqual(FC.prefix("fix1"), "final_fix1")


# ---------------------------------------------------------------------------------------------------------- no-b5a
class TestNoB5A(unittest.TestCase):
    def test_not_tested_exactly_where_b5a_is_needed(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "R"
            make_scores(run, NAMES)
            _, full = summ(run)
            md, nb = summ(run, no_b5a=True)
            self.assertEqual(set(FC.NEEDS_B5A), {"S1-A", "S1-S"})
            for k, v in full["status"].items():
                if k in FC.NEEDS_B5A:
                    self.assertEqual(nb["status"][k], FC.NOT_TESTED)
                    self.assertIsNone(nb["criteria"][k])
                else:
                    self.assertEqual(nb["status"][k], v, k)
                    self.assertEqual(nb["criteria"][k], full["criteria"][k], k)
            self.assertIn(FC.NOT_TESTED, md)

    def test_b5a_absent_others_identical(self):
        """The realistic case: no b5a_s* scores at all. Verdicts other than S1-A / S1-S equal the full run's."""
        with tempfile.TemporaryDirectory() as d:
            full_run, run = Path(d) / "F", Path(d) / "R"
            make_scores(full_run, NAMES)
            make_scores(run, NAMES, drop=("b5a_s0", "b5a_s1", "b5a_s2"))
            _, full = summ(full_run)
            _, nb = summ(run, no_b5a=True)
            _, plain = summ(run)                                     # without the switch: not judgeable, as before
            for k in full["status"]:
                if k in FC.NEEDS_B5A:
                    self.assertEqual(nb["status"][k], FC.NOT_TESTED)
                    self.assertEqual(plain["status"][k], "not judgeable")
                else:
                    self.assertEqual(nb["status"][k], full["status"][k], k)
                    self.assertEqual(plain["status"][k], full["status"][k], k)
            self.assertNotIn("holds", [nb["status"][k] for k in FC.NEEDS_B5A])

    def test_picks_skip_b5a_only_with_the_switch(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "R"
            X = run / "extra"
            wj(run / "baseline/q0/record.json", {"config": W4})
            wj(X / "b5a_s0/best_full40.json", {"config": W4})
            wj(X / "b5b_s0/best_gpuh.json", {"config": W4})
            with redirect_stdout(io.StringIO()):
                a = {p["name"] for p in FC.picks(run, [], None, None)}
                b = {p["name"] for p in FC.picks(run, [], None, None, no_b5a=True)}
            self.assertIn("b5a_s0", a)
            self.assertNotIn("b5a_s0", b)
            self.assertEqual(a - {"b5a_s0"}, b)


# ------------------------------------------------------------------------------------------------------------- tpe
class TestPosthocTPE(unittest.TestCase):
    def test_picks(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "R"
            X = run / "extra"
            wj(run / "baseline/q0/record.json", {"config": W4})
            for s in (0, 1, 2):
                wj(X / f"tpe2_s{s}/best_gen05.json", {"config": dict(W4, note=f"tpe2 {s}")})
            wj(X / "tpe_s0/best_gen02.json", {"config": W4})          # first version, stopped after 2 generations
            wj(X / "tpe_s0/best.json", {"config": W4})
            wj(X / "tpe_s2/best_gen05.json", {"config": dict(W4, note="tpe 2")})
            with redirect_stdout(io.StringIO()):
                ps = {p["name"]: p for p in FC.picks(run, [], None, None)}
            for n in ("tpe2_s0", "tpe2_s1", "tpe2_s2", "tpe_s2"):
                self.assertEqual(ps[n]["role"], "posthoc_tpe")
            self.assertNotIn("tpe_s0", ps)
            self.assertEqual(ps["tpe2_s1"]["config"]["note"], "tpe2 1")

    def test_descriptive_section_and_no_influence(self):
        with tempfile.TemporaryDirectory() as d:
            ref, good, bad = Path(d) / "A", Path(d) / "B", Path(d) / "C"
            make_scores(ref, NAMES)
            make_scores(good, {**NAMES, **{k: (r, 0.5) for k, (r, _) in TPE.items()}})    # TPE far below everything
            make_scores(bad, {**NAMES, **{k: (r, 2.0) for k, (r, _) in TPE.items()}})
            _, r0 = summ(ref)
            md1, r1 = summ(good)
            md2, r2 = summ(bad)
            for r in (r1, r2):
                self.assertEqual(r["status"], r0["status"])
                self.assertEqual(r["criteria"], r0["criteria"])
                self.assertEqual(json.dumps(r["s1_rows"]), json.dumps(r0["s1_rows"]))
            self.assertIn("Post hoc: Solver-TPE", md1)
            self.assertIn("after the method's results had been seen", md1)
            self.assertIn("dedupe v2", md1)
            self.assertNotIn("Post hoc", summ(ref)[0])
            pt = r1["posthoc_tpe"]
            self.assertEqual(pt["seed_mean"]["seeds"], ["tpe2_s0", "tpe2_s1", "tpe2_s2"])     # tpe_s2 not pooled
            self.assertEqual(set(pt["method_vs_seed_mean"]), {"n1", "n2", "n3"})
            self.assertGreater(pt["method_vs_seed_mean"]["n1"][1], 0)                 # N above TPE at 0.5
            self.assertLess(r2["posthoc_tpe"]["method_vs_seed_mean"]["n1"][2], 0)


# -------------------------------------------------------------------------------------------------------------- w3
class TestW3Judgment(unittest.TestCase):
    BASE = {"q0": ("q0", 1.0), "b4c_best": ("b4c", 0.90), "w3n1": ("w3_method", 0.88), "w3n2": ("w3_method", 0.88),
            "b6_s0": ("b6", 0.95)}

    def run_w3(self, names, **kw) -> dict:
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "W3"
            make_scores(run, names, tag="w3", sets={"heldout_math": 60}, **kw)
            with redirect_stdout(io.StringIO()):
                md = FC.summary_w3(run)
            self.assertIn("W3 joint criterion", md)
            self.assertFalse((run / "extra/final_summary.json").exists())    # the W4 summary is not written
            return json.loads((run / "extra/final_summary_w3.json").read_text())

    def test_pass(self):
        r = self.run_w3(self.BASE)
        self.assertEqual(r["joint"], "holds")
        self.assertTrue(r["runs"]["w3n1"]["c1"] and r["runs"]["w3n1"]["c2"])

    def test_fail_on_b4c(self):
        r = self.run_w3(dict(self.BASE, w3n2=("w3_method", 0.96)))        # below Q_0, ~6.7% above B4(c)
        self.assertEqual(r["runs"]["w3n2"]["status"], "fails")
        self.assertTrue(r["runs"]["w3n2"]["c1"])
        self.assertFalse(r["runs"]["w3n2"]["c2"])
        self.assertEqual(r["joint"], "fails")

    def test_fail_on_q0(self):
        r = self.run_w3(dict(self.BASE, b4c_best=("b4c", 1.0), w3n1=("w3_method", 1.0)))
        self.assertFalse(r["runs"]["w3n1"]["c1"])
        self.assertEqual(r["joint"], "fails")

    def test_pending_missing_run(self):
        r = self.run_w3(self.BASE, drop=("w3n2",))
        self.assertEqual(r["runs"]["w3n2"]["status"], "pending")
        self.assertEqual(r["runs"]["w3n1"]["status"], "holds")
        self.assertEqual(r["joint"], "pending")

    def test_pending_missing_repeat(self):
        r = self.run_w3(self.BASE, drop_repeat=("b4c_best", 3))
        self.assertEqual(r["joint"], "pending")

    def test_complete_failure_beats_missing(self):
        r = self.run_w3(dict(self.BASE, w3n1=("w3_method", 0.97)), drop=("w3n2",))
        self.assertEqual(r["joint"], "fails")

    def test_exploratory_third_run_not_in_joint(self):
        r = self.run_w3(dict(self.BASE, w3n3=("w3_explore", 1.2)))
        self.assertEqual(r["runs"]["w3n3"]["status"], "fails")
        self.assertFalse(r["runs"]["w3n3"]["registered"])
        self.assertEqual(r["joint"], "holds")

    def test_boot_abs_matches_rel_sign(self):
        a = {i: 1.0 + 0.1 * (i % 3) for i in range(30)}
        b = {i: 1.1 + 0.1 * (i % 3) for i in range(30)}
        e, lo, hi = FC.boot_abs(a, b)
        self.assertAlmostEqual(e, -0.1)
        self.assertLess(hi, 0)

    def test_w3_picks(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run = d / "W1"
            X = run / "extra"
            wj(run / "baseline/q0/record.json", {"config": dict(W4, note="w3 q0")})
            wj(run / "gen_05/incumbent.json", {"config": dict(W4, note="w3n1")})
            wj(d / "W3/gen_05/incumbent.json", {"config": dict(W4, note="w3n3")})
            wj(X / "configs/blind/b4c_best.json", dict(W4, note="b4c"))
            wj(X / "b6_s0/best_gen05.json", {"config": W4})
            wj(X / "b5a_s0/best_full40.json", {"config": W4})
            with redirect_stdout(io.StringIO()):
                FC.main(["w3-picks", "--run-dir", str(run), "--w3-runs", f"w3n1={run}", f"w3n3={d / 'W3'}"])
            idx = {p["name"]: p["role"] for p in json.loads((X / "configs/final_w3_index.json").read_text())}
            self.assertEqual(idx, {"q0": "q0", "w3n1": "w3_method", "w3n3": "w3_explore", "b4c_best": "b4c",
                                   "b6_s0": "b6"})
            self.assertFalse((X / "configs/final").exists())


# ---------------------------------------------------------------------------------------------------- preview / acc
class TestPreviewAndAccuracy(unittest.TestCase):
    def test_preview_reads_selection_only(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run = d / "R"

            def recs(p, f):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("\n".join(json.dumps({"ds": "m", "id": i, "kl": 0.003 * f * (1 + 0.1 * (i % 5))})
                                       for i in range(50)))
                return str(p)
            wj(run / "baseline/q0/record.json", {"config": W4, "kl": 0.0033, "kl_records": recs(d / "q0.jsonl", 1.0)})
            wj(run / "extra/b4c_grid/scores.json", {"rows": [{"cid": "c1", "kl": 0.0031,
                                                               "records": recs(d / "b4.jsonl", 0.95)},
                                                              {"cid": "c2", "kl": None}]})
            n1 = d / "N1f"
            for g in range(1, 6):
                wj(n1 / f"gen_{g:02d}/incumbent.json", {"kl": 0.00297 if g == 5 else 0.0031, "accepted": g % 2 == 1,
                                                         "kl_records": recs(d / f"n1g{g}.jsonl", 0.9)})
            wj(n1 / "summary.json", {"gens": {str(g): {"candidate_kl": {"a": 0.003, "b": None},
                                                      "candidates": {"n": 2}} for g in range(1, 6)}})
            wj(n1 / "report_kl/summary.json", {"poison": "REPORT"})
            with redirect_stdout(io.StringIO()):
                FC.main(["preview", "--run-dir", str(run), "--method-runs", f"n1_fix1={n1}", "--out",
                         str(d / "p.md")])
            md = (d / "p.md").read_text()
            self.assertIn("n1_fix1", md)
            self.assertIn("1/2", md)
            self.assertNotIn("REPORT", md)
            self.assertIn("-10.00%", md)                     # gen 5 vs Q_0 (0.9 x)

    def test_preview_with_reference_runs_and_ablation(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run = d / "R"
            wj(run / "baseline/q0/record.json", {"config": W4, "kl": 0.004})
            for name, kl in (("N1f", 0.0036), ("N1", 0.0038)):
                wj(d / name / "gen_05/incumbent.json", {"kl": kl, "accepted": True})
                wj(d / name / "summary.json", {"gens": {"5": {"candidate_kl": {"a": kl}, "candidates": {"n": 1}}}})
            e4b = d / "E4b"
            wj(e4b / "gen_01/incumbent.json", {"kl": 0.0039})
            wj(e4b / "summary.json", {"gens": {"1": {"candidate_kl": {f"c{i}": (0.004 if i < 33 else None)
                                                                      for i in range(40)}, "candidates": {"n": 40}}}})
            with redirect_stdout(io.StringIO()):
                FC.main(["preview", "--run-dir", str(run), "--method-runs", f"n1_fix1={d / 'N1f'}",
                         "--ref-runs", f"n1={d / 'N1'}", "--e4b-run", str(e4b), "--out", str(d / "p.md")])
            md = (d / "p.md").read_text()
            self.assertIn("| n1 (reference) |", md)
            self.assertIn("-10.00%", md)                   # fix1 N1 vs Q_0
            self.assertIn("-5.00%", md)                    # registered N1 vs Q_0
            self.assertIn("33 of 40 candidates", md)
            self.assertIn("incumbent KL 0.0039", md)


class TestSuperiority(unittest.TestCase):
    def write(self, d: Path, name: str, acc: dict, rng) -> Path:
        out = d / name
        out.mkdir()
        for t, (k, p) in acc.items():
            out.joinpath(f"{t}.jsonl").write_text("\n".join(json.dumps(
                {"id": i, "sample_scores": [1 if rng.random() < p else 0 for _ in range(16)]}) for i in range(k)))
        return out

    def run_ac(self, args) -> str:
        with redirect_stdout(io.StringIO()) as buf:
            AC.main(args)
        return buf.getvalue()

    def test_improved_and_not(self):
        rng = random.Random(0)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            base = {"aime24": (30, 0.3), "aime25": (30, 0.3), "math500": (300, 0.7)}
            q0 = self.write(d, "q0", base, rng)
            up = self.write(d, "up", {"aime24": (30, 0.7), "aime25": (30, 0.7), "math500": (300, 0.9)}, rng)
            eq = self.write(d, "eq", base, rng)
            half = self.write(d, "half", {"aime24": (30, 0.7), "aime25": (30, 0.7), "math500": (300, 0.7)}, rng)
            out = self.run_ac(["--tasks", "aime24,aime25,math500", "--boot", "300", "--superiority", "aime,math500",
                               "--ref", f"q0={q0}", f"up={up}", f"eq={eq}", f"half={half}"])
            self.assertRegex(out, r"up\s+improved \(aime: lower bound > 0, p=\S+ Holm-rejected; math500: lower bound "
                                  r"> 0, p=\S+ Holm-rejected\)")
            self.assertRegex(out, r"eq\s+not shown")
            self.assertRegex(out, r"half\s+not shown.*aime: lower bound > 0.*math500: lower bound <= 0")  # one family
            out = self.run_ac(["--tasks", "aime24,aime25,math500", "--boot", "300", "--superiority",
                               "aime,gpqa_diamond", "--ref", f"q0={q0}", f"up={up}"])
            self.assertRegex(out, r"up\s+n/a \(missing gpqa_diamond\)")

    def test_unadjusted_passes_but_holm_does_not(self):
        rng = random.Random(1)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            acc = {"aime24": (30, 0.5), "aime25": (30, 0.5), "math500": (50, 0.5), "ifeval": (50, 0.5)}
            q0, m = self.write(d, "q0", acc, rng), self.write(d, "m", acc, rng)

            def marginal(dm, dr, keys, rng_, n):      # 2% of the draws <= 0: lower bound > 0, one-sided p = 0.02
                k = int(0.02 * n)
                return [-1.0] * k + [1.0] * (n - k)
            with mock.patch.object(AC, "boot_diff", marginal):
                out = self.run_ac(["--tasks", "aime24,aime25,math500,ifeval", "--boot", "1000", "--superiority",
                                   "aime,math500", "--ref", f"q0={q0}", f"m={m}"])
            self.assertRegex(out, r"m\s+not shown")
            self.assertIn("aime: lower bound > 0, p=0.0200 not rejected after Holm", out)

            def clear(dm, dr, keys, rng_, n):
                return [1.0] * n
            with mock.patch.object(AC, "boot_diff", clear):
                out = self.run_ac(["--tasks", "aime24,aime25,math500,ifeval", "--boot", "1000", "--superiority",
                                   "aime,math500", "--ref", f"q0={q0}", f"m={m}"])
            self.assertRegex(out, r"m\s+improved")


# -------------------------------------------------------------------------------------------- w3 (explicit traces)
class TestW3Explicit(unittest.TestCase):
    N = 40

    def make(self, run: Path, data: dict) -> None:
        """data: cid -> {repeat: [KL per trace, None = trace missing]}"""
        wj(run / "report_sets/heldout_math/traces.json", {"items": [{"ds": "m", "id": i} for i in range(self.N)]})
        role = {"q0": "q0", "b4c_best": "b4c", "w3n1": "w3_method", "w3n2": "w3_method"}
        wj(run / "extra/configs/final_w3_index.json", [{"name": c, "role": role[c], "src": "-"} for c in data])
        for r in (1, 2, 3):
            rows = []
            for cid, reps in data.items():
                if r not in reps:
                    continue
                recs = [{"ds": "m", "id": i, "kl": v} for i, v in enumerate(reps[r]) if v is not None]
                p = run / f"extra/final_w3_heldout_math_r{r}/evals/{cid}/kl.jsonl"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("\n".join(json.dumps(x) for x in recs))
                rows.append({"cid": cid, "kl": sum(x["kl"] for x in recs) / len(recs), "records": str(p)})
            wj(run / f"extra/final_w3_heldout_math_r{r}/scores.json", {"rows": rows})

    def flat(self, v):
        return {r: [v] * self.N for r in (1, 2, 3)}

    def judge(self, data) -> tuple[str, dict]:
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "W"
            self.make(run, data)
            with redirect_stdout(io.StringIO()):
                md = FC.summary_w3(run)
            return md, json.loads((run / "extra/final_summary_w3.json").read_text())

    def test_repeats_averaged_per_trace_before_bootstrap(self):
        n = self.N
        prof = {1: [0.7 if i % 2 == 0 else 1.0 for i in range(n)], 2: [1.0 if i % 2 == 0 else 0.7 for i in range(n)],
                3: [0.85] * n}                         # every trace averages to 0.85
        _, r = self.judge({"q0": self.flat(1.0), "b4c_best": self.flat(0.9), "w3n1": prof, "w3n2": prof})
        e, lo, hi = r["runs"]["w3n1"]["vs_q0_rel"]
        self.assertAlmostEqual(e, -0.15)
        self.assertLess(hi - lo, 1e-9)                  # per-trace averages are all equal: a degenerate interval
        self.assertEqual(r["joint"], "holds")

    def test_trace_missing_in_one_repeat(self):
        miss = dict(self.flat(0.85))
        miss[2] = [None] + [0.85] * (self.N - 1)
        _, r = self.judge({"q0": self.flat(1.0), "b4c_best": self.flat(0.9), "w3n1": miss, "w3n2": self.flat(0.85)})
        self.assertEqual(r["runs"]["w3n1"]["status"], "pending")
        self.assertEqual(r["joint"], "pending")

    def test_missing_q0_or_b4c(self):
        for gone in ("q0", "b4c_best"):
            data = {"q0": self.flat(1.0), "b4c_best": self.flat(0.9), "w3n1": self.flat(0.85),
                    "w3n2": self.flat(0.85)}
            del data[gone]
            _, r = self.judge(data)
            self.assertEqual(r["joint"], "pending", gone)
            self.assertTrue(any(gone in m for m in r["runs"]["w3n1"]["missing"]), gone)

    def test_boundaries(self):
        data = {"q0": self.flat(1.0), "b4c_best": self.flat(0.9), "w3n1": self.flat(0.85), "w3n2": self.flat(0.85)}
        with mock.patch.object(FC, "boot_abs", lambda a, b: (-0.1, -0.2, 0.0)), \
                mock.patch.object(FC, "boot_rel", lambda a, b: (0.0, -0.01, 0.03)):
            _, r = self.judge(data)
        self.assertFalse(r["runs"]["w3n1"]["c1"])       # upper bound exactly 0: condition 1 fails
        self.assertTrue(r["runs"]["w3n1"]["c2"])        # upper bound exactly 3%: condition 2 holds
        self.assertEqual(r["joint"], "fails")
        with mock.patch.object(FC, "boot_abs", lambda a, b: (-0.1, -0.2, -1e-12)), \
                mock.patch.object(FC, "boot_rel", lambda a, b: (0.0, -0.01, 0.03)):
            _, r = self.judge(data)
        self.assertEqual(r["joint"], "holds")

    def test_fails_with_pending_is_explicit(self):
        md, r = self.judge({"q0": self.flat(1.0), "b4c_best": self.flat(0.9), "w3n1": self.flat(1.1)})
        self.assertEqual(r["joint"], "fails")
        self.assertIn("One run fails, the other is pending", md)
        self.assertIn("任一次缺少完整数据时", md)

    def test_empty_tag_refused_by_cli(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                FC.main(["w3-summary", "--run-dir", d, "--tag", ""])


# ----------------------------------------------------------------------------------------------------------- shell
TOUCHED = ["_common.sh", "run_final.sh", "run_w3_final.sh", "run_accuracy.sh", "run_fix1_round.sh", "run_w3.sh"]

FAKE_PY = r"""#!/usr/bin/env bash
echo "$*" >> __LOG__
if [ "$1" = "-I" ] && [ "$2" = "-c" ]; then exec __REAL__ "$@"; fi
case "${2:-}" in
  *score_configs.py)
    ed=""; cfgs=(); shift 2
    while [ $# -gt 0 ]; do
      case "$1" in
        --export-dir) ed="$2"; shift 2 ;;
        --configs) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do cfgs+=("$1"); shift; done ;;
        *) shift ;;
      esac
    done
    if [ -n "$ed" ]; then
      for c in "${cfgs[@]}"; do s="$(basename "$c" .json)"; mkdir -p "$ed/$s"; echo '{}' > "$ed/$s/fake_quant.json"; done
    fi ;;
esac
exit 0
"""
FAKE_EVAL = r"""#!/usr/bin/env bash
echo "$2 $1" >> __LOG__
mkdir -p "$ACC_RESULTS/acc_$2"; echo '{}' > "$ACC_RESULTS/acc_$2/summary.json"
"""
PFX = "A_math_s42_single_simple_"
NEUTRAL = ("kl_8x1_g5_neutral", "kl_8x1_g5_neutral_s2", "kl_8x1_g5_neutral_s3")


def finished(d: Path, gen: int, inc: dict | None = None) -> Path:
    wj(d / f"gen_{gen:02d}/incumbent.json", inc or {})
    wj(d / "state.json", {f"gen{gen:02d}/done": {}})
    return d


class ShellBase(unittest.TestCase):
    def fake(self, d: Path):
        """A fake run tree, a fake $PY (records its arguments; `-I -c` snippets run for real; score_configs.py
        --export-dir writes a marker) and a fake eval_tasks.sh."""
        runs = d / "runs"
        R = runs / "main"
        for f in ("state.json", "baseline/budget.json", "baseline/kl_gate/traces.json", "baseline/kl_gate/ref.jsonl",
                  "prep/spec.json"):
            wj(R / f, {})
        wj(R / "run_config.yaml", {"model_path": "/fake/bf16"})
        wj(R / "baseline/q0/record.json", {"config": W4, "config_hash": "q0hash000000", "model_dir": "/fake/q0"})
        for s in SETS:
            wj(R / "report_sets" / s / "traces.json", {})
            wj(R / "report_sets" / s / "ref.jsonl", {})
        log, elog = d / "py.log", d / "eval.log"
        log.write_text("")
        elog.write_text("")
        py = d / "py"
        py.write_text(FAKE_PY.replace("__LOG__", str(log)).replace("__REAL__", sys.executable))
        py.chmod(0o755)
        ev = d / "eval_tasks.sh"
        ev.write_text(FAKE_EVAL.replace("__LOG__", str(elog)))
        ev.chmod(0o755)
        env = dict(os.environ, PY=str(py), R=str(R), RSI_RUNS_DIR=str(runs), NO_GPU_CHECK="1", EVAL_TASKS=str(ev),
                   ACC_RESULTS=str(d / "results"), EXPORT=str(d / "export"))
        env.pop("VER", None)
        env.pop("W3_VER", None)
        return runs, R, log, elog, env

    def sh(self, name, env, *args):
        return subprocess.run(["bash", str(REPO / "edit_code/extra" / name), *args], env=env, capture_output=True,
                              text=True)

    def method(self, runs: Path, suf: str, done: bool = True):
        for t in NEUTRAL:
            d = runs / f"{PFX}{t}{suf}"
            finished(d, 5) if done else wj(d / "gen_05/incumbent.json", {})
        finished(runs / f"{PFX}kl_40x1_g1_noiter{suf}", 1)


class TestShell(ShellBase):
    def test_bash_n(self):
        for s in TOUCHED:
            r = subprocess.run(["bash", "-n", str(REPO / "edit_code/extra" / s)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{s}: {r.stderr}")

    def test_run_final_fix1_no_b5a(self):
        with tempfile.TemporaryDirectory() as d:
            runs, R, log, _, env = self.fake(Path(d))
            self.method(runs, "")
            self.method(runs, "_fix1")
            for s in (0, 1, 2):
                wj(R / f"extra/b6_s{s}/best_gen05.json", {})
                wj(R / f"extra/b5b_s{s}/best_gpuh.json", {})
            r = self.sh("run_final.sh", env)
            self.assertNotEqual(r.returncode, 0)                     # b5a_s*/best_full40.json missing, as before
            self.assertIn("b5a_s0/best_full40.json", r.stderr)
            r = self.sh("run_final.sh", dict(env, VER="fix1", NO_B5A="1"))
            self.assertEqual(r.returncode, 0, r.stderr)
            calls = log.read_text().splitlines()
            pk = next(c for c in calls if " picks " in c)
            self.assertIn("--tag fix1", pk)
            self.assertIn("--no-b5a", pk)
            self.assertIn("neutral_fix1", pk)
            self.assertIn("kl_40x1_g1_noiter_fix1", pk)
            self.assertIn("--tag fix1", next(c for c in calls if " score " in c))
            sm = next(c for c in calls if " summary " in c)
            self.assertIn("--tag fix1", sm)
            self.assertIn("--no-b5a", sm)
            md = (R / "extra/final_summary_fix1.md").read_text()
            self.assertIn("S1-G note", md)
            self.assertIn("ratio must be stated", md)                # gpu_hours.py measured nothing here
            self.assertFalse((R / "extra/final_summary.md").exists())
            log.write_text("")
            r = self.sh("run_final.sh", dict(env, NO_B5A="1"))
            self.assertEqual(r.returncode, 0, r.stderr)
            calls = log.read_text().splitlines()
            pk = next(c for c in calls if " picks " in c)
            self.assertNotIn("--tag", pk)
            self.assertNotIn("_fix1", pk)
            self.assertNotIn("S1-G note", (R / "extra/final_summary.md").read_text())

    def test_partial_runs_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            runs, R, log, _, env = self.fake(Path(d))
            self.method(runs, "_fix1", done=False)                 # incumbent.json, no gen05/done
            for s in (0, 1, 2):
                wj(R / f"extra/b6_s{s}/best_gen05.json", {})
                wj(R / f"extra/b5b_s{s}/best_gpuh.json", {})
            r = self.sh("run_final.sh", dict(env, VER="fix1", NO_B5A="1"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("N1 (", r.stderr)
            w1 = runs / f"{PFX}kl_8x1_g5_w3_n1_fix1"
            wj(w1 / "gen_05/incumbent.json", {})
            wj(w1 / "extra/configs/blind/b4c_best.json", {})
            r = self.sh("run_w3_final.sh", dict(env, VER="fix1"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("has not finished generation 5", r.stderr)

    def test_run_w3_final(self):
        with tempfile.TemporaryDirectory() as d:
            runs, R, log, _, env = self.fake(Path(d))
            w1 = finished(runs / f"{PFX}kl_8x1_g5_w3_n1_fix1", 5)
            wj(runs / f"{PFX}kl_8x1_g5_w3_n2_fix1/gen_05/incumbent.json", {})     # W3-2 still running
            wj(w1 / "extra/configs/blind/b4c_best.json", {})
            for s in SETS:
                wj(w1 / "report_sets" / s / "traces.json", {})
                wj(w1 / "report_sets" / s / "ref.jsonl", {})
            r = self.sh("run_w3_final.sh", dict(env, VER="fix1"))
            self.assertEqual(r.returncode, 0, r.stderr)
            calls = log.read_text().splitlines()
            pk = next(c for c in calls if "w3-picks" in c)
            self.assertIn(f"w3n1={w1}", pk)
            self.assertNotIn("w3n2=", pk)
            self.assertIn("--tag w3", next(c for c in calls if " score " in c))
            self.assertTrue((w1 / "extra/final_summary_w3.md").exists())


class TestQueue(ShellBase):
    def fake_scripts(self, d: Path, body: str) -> Path:
        s = d / "scripts"
        s.mkdir()
        for n in ("run_method.sh", "run_ablation.sh", "run_w3.sh", "run_blind.sh"):
            (s / n).write_text("#!/usr/bin/env bash\n" + body.replace("__N__", n))
        return s

    def test_requires_w3_ver(self):
        with tempfile.TemporaryDirectory() as d:
            runs, R, log, _, env = self.fake(Path(d))
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="w3"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("W3_VER", r.stderr)
            r = self.sh("run_fix1_round.sh", dict(env, VER="other"))
            self.assertNotEqual(r.returncode, 0)

    def test_partial_run_is_not_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, log, _, env = self.fake(d)
            ran = d / "ran.txt"
            env = dict(env, SCRIPTS=str(self.fake_scripts(d, f'echo "__N__ $*" >> {ran}\n')))
            wj(runs / f"{PFX}{NEUTRAL[0]}_fix1/gen_05/incumbent.json", {})      # gate written, not done
            finished(runs / f"{PFX}{NEUTRAL[1]}_fix1", 5)
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="n1 n2"))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(ran.read_text().split("\n")[0], "run_method.sh 1")
            self.assertNotIn("run_method.sh 2", ran.read_text())
            self.assertIn("N2 fix1 already finished generation 5: skipped", r.stdout)

    def test_blind_tail_drops_report_lines(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, log, _, env = self.fake(d)
            body = ('echo "12:00:01 [gen 5] new incumbent g05_c03: KL 0.0029"\n'
                    'echo "12:00:02 [report] gen 5 incumbent g05_c03: heldout_math 0.0123, ood_code 0.0456"\n'
                    'echo "report_kl/summary.json 0.0789"\necho "Traceback: something broke"\nexit 1\n')
            env = dict(env, SCRIPTS=str(self.fake_scripts(d, body)))
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="n1"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("something broke", r.stderr)
            self.assertIn("new incumbent", r.stderr)
            for bad in ("0.0123", "0.0456", "0.0789", "[report]"):
                self.assertNotIn(bad, r.stderr + r.stdout)

    def test_wait_idle(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, log, _, env = self.fake(d)
            env.pop("NO_GPU_CHECK")
            ran = d / "ran.txt"
            env["SCRIPTS"] = str(self.fake_scripts(d, f'echo "__N__" >> {ran}\n'))
            b = d / "bin"
            b.mkdir()
            (b / "nvidia-smi").write_text("#!/usr/bin/env bash\nexit 1\n")
            (b / "nvidia-smi").chmod(0o755)
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="n1", IDLE_TRIES="2", IDLE_SLEEP="0",
                                                  PATH=f"{b}:{env['PATH']}"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not idle, or nvidia-smi failing", r.stderr)
            self.assertFalse(ran.exists())
            (b / "nvidia-smi").write_text("#!/usr/bin/env bash\nexit 0\n")      # idle
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="n1", IDLE_TRIES="2", IDLE_SLEEP="0",
                                                  PATH=f"{b}:{env['PATH']}"))
            self.assertEqual(r.returncode, 0, r.stderr)
            if shutil.which("nvidia-smi") is None:
                r = self.sh("run_fix1_round.sh", dict(env, STEPS="n1"))
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("nvidia-smi not found", r.stderr)

    def pack(self, env, d: Path) -> tuple[list[str], str, str]:
        runs = Path(env["RSI_RUNS_DIR"])
        before = set(runs.glob("paper-a-fix1-round-*.tar.gz"))
        r = self.sh("run_fix1_round.sh", dict(env, STEPS="pack"))
        self.assertEqual(r.returncode, 0, r.stderr)
        new = set(runs.glob("paper-a-fix1-round-*.tar.gz")) - before
        tf = tarfile.open(sorted(new or before)[-1])
        names = tf.getnames()
        readme = next(tf.extractfile(m).read().decode() for m in tf.getmembers() if m.name.endswith("README.txt"))
        for f in new:
            f.unlink()
        return names, readme, r.stdout

    def test_pack(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, log, _, env = self.fake(d)
            X = R / "extra"
            self.method(runs, "_fix1")
            wj(X / "fix1_round/preview_fix1.md", {})
            wj(X / "diagnose/e4b_fix1/ok.json", {})
            wj(X / "diagnose/e4b_fix1/report_kl/x.json", {"kl": 1})
            wj(X / "diagnose/e4b_fix1/logs/a.log", {})
            wj(X / "diagnose/e4b_fix1/b.log", {})
            w1 = finished(runs / f"{PFX}kl_8x1_g5_w3_n1_fix1", 5)
            wj(w1 / "extra/b4c_pick.md", {})
            wj(w1 / "extra/configs/blind/b4c_best.json", {})
            wj(w1 / "extra/configs/blind/report_sets/y.json", {})
            wj(w1 / "report_kl/summary.json", {})
            names, readme, out = self.pack(env, d)
            self.assertIn("W3_VER=unset", readme)
            self.assertIn("VER=fix1", readme)
            self.assertIn("every W3 output (W3_VER not set)", readme)
            self.assertFalse(any("w3_n1" in n for n in names))
            self.assertTrue(any(n.endswith("diagnose/e4b_fix1/ok.json") for n in names))
            names, readme, out = self.pack(dict(env, W3_VER="fix1"), d)
            self.assertIn("W3_VER=fix1", readme)
            self.assertTrue(any(n.endswith("w3_n1_fix1/extra/b4c_pick.md") for n in names))
            self.assertTrue(any(n.endswith("blind/b4c_best.json") for n in names))
            self.assertIn("included", out)
            for n in names:
                for bad in ("report_kl", "report_sets", "/logs/"):
                    self.assertNotIn(bad, n)
                self.assertFalse(n.endswith(".log"), n)


class TestAccuracyScript(ShellBase):
    CFG_A = dict(W4, note="cell A")
    CFG_B = dict(W4, default={"bits": 3, "group_size": 64, "quantizer": "gptq"}, note="cell B")

    def base(self, d: Path):
        runs, R, log, elog, env = self.fake(d)
        X = R / "extra"
        wj(X / "accuracy_margins.json", {"margins": {}})
        (X / "accuracy_tasks.txt").write_text("aime24:1 math500:1\n")
        for suf in ("", "_fix1"):
            finished(runs / f"{PFX}{NEUTRAL[0]}{suf}", 5, {"model_dir": f"/fake/n1{suf}", "config_hash": f"n1{suf}"})
            wj(X / f"final_summary{suf}.json", {})
        return runs, R, X, log, elog, env

    def evals(self, elog: Path) -> list[str]:
        return [x.split()[0] for x in elog.read_text().splitlines()]

    def test_final_versions_share_only_identical_baselines(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, X, log, elog, env = self.base(d)
            wj(X / "configs/final/b4c_best.json", self.CFG_A)
            wj(X / "configs/final_fix1/b4c_best.json", self.CFG_A)
            r = self.sh("run_accuracy.sh", env, "final")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(self.evals(elog), ["q0", "n1", "b4c_best"])
            ha = config_hash(self.CFG_A)
            self.assertTrue((d / f"export/b4c_{ha}/fake_quant.json").exists())
            self.assertEqual(json.loads((d / "results/acc_b4c_best/provenance.json").read_text())["config_hash"], ha)
            elog.write_text("")
            r = self.sh("run_accuracy.sh", dict(env, VER="fix1"), "final")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(self.evals(elog), ["n1_fix1"])          # q0 and B4(c): same config, reused
            cmp_ = [c for c in log.read_text().splitlines() if "aime_compare.py" in c][-1]
            self.assertIn(f"b4c_best={d}/results/acc_b4c_best", cmp_)
            # fix1 with ANOTHER B4(c): its own name and export directory, the registered result untouched
            elog.write_text("")
            wj(X / "configs/final_fix1/b4c_best.json", self.CFG_B)
            hb = config_hash(self.CFG_B)
            r = self.sh("run_accuracy.sh", dict(env, VER="fix1"), "final")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"b4c_best_{hb[:8]}", self.evals(elog))
            self.assertTrue((d / f"export/b4c_best_{hb[:8]}_{hb}/fake_quant.json").exists())
            self.assertEqual(json.loads((d / "results/acc_b4c_best/provenance.json").read_text())["config_hash"], ha)

    def test_stale_export_and_foreign_results_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, X, log, elog, env = self.base(d)
            wj(X / "configs/final/b4c_best.json", self.CFG_A)
            ha = config_hash(self.CFG_A)
            (d / f"export/b4c_{ha}").mkdir(parents=True)              # an export of unknown provenance
            r = self.sh("run_accuracy.sh", env, "final")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("exists without the record of its config", r.stderr)
            (d / f"export/b4c_{ha}").rmdir()
            wj(d / "results/acc_b4c_best/provenance.json", {"config_hash": "someoneelse", "tasks": "x"})
            r = self.sh("run_accuracy.sh", env, "final")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("holds another config's results", r.stderr)
            self.assertNotIn("b4c_best", self.evals(elog))

    def test_w3_versions_get_their_own_exports_and_names(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, X, log, elog, env = self.base(d)
            for suf, cfg in (("", self.CFG_A), ("_fix1", self.CFG_B)):
                w1 = finished(runs / f"{PFX}kl_8x1_g5_w3_n1{suf}", 5, {"model_dir": f"/fake/w3n1{suf}",
                                                                      "config_hash": f"w3n1{suf}"})
                wj(w1 / "baseline/q0/record.json", {"config": W4, "config_hash": "w3q0hash0000",
                                                     "model_dir": f"/fake/w3q0{suf}"})
                wj(w1 / "extra/configs/final_w3/b4c_best.json", cfg)
                wj(w1 / "extra/final_summary_w3.json", {})
            r = self.sh("run_accuracy.sh", env, "w3")
            self.assertEqual(r.returncode, 0, r.stderr)
            r = self.sh("run_accuracy.sh", dict(env, VER="fix1"), "w3")
            self.assertEqual(r.returncode, 0, r.stderr)
            ha, hb = config_hash(self.CFG_A), config_hash(self.CFG_B)
            ev = self.evals(elog)
            self.assertIn(f"w3_b4c_best_{ha[:8]}", ev)
            self.assertIn(f"w3_b4c_best_fix1_{hb[:8]}", ev)
            self.assertIn("w3_q0_w3q0hash", ev)
            self.assertIn("w3_q0_fix1_w3q0hash", ev)
            self.assertIn("w3n1_fix1", ev)
            self.assertTrue((d / f"export/w3/w3_b4c_best_{ha[:8]}_{ha}").is_dir())
            self.assertTrue((d / f"export/w3_fix1/w3_b4c_best_fix1_{hb[:8]}_{hb}").is_dir())
            cmp_ = [c for c in log.read_text().splitlines() if "--superiority" in c]
            self.assertEqual(len(cmp_), 2)


if __name__ == "__main__":
    unittest.main()
