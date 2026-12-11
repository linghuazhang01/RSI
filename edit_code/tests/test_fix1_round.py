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
TOUCHED = ["_common.sh", "run_final.sh", "run_w3_final.sh", "run_accuracy.sh", "run_fix1_round.sh", "run_w3.sh",
           "eval_tasks.sh"]                                                    # 2026-12-12: + eval_tasks.sh

FAKE_PY = r"""#!/usr/bin/env bash
echo "$*" >> __LOG__
if [ "$1" = "-I" ] && [ "$2" = "-c" ]; then exec __REAL__ "$@"; fi
case "${2:-}" in
  *acc_queue.py) exec __REAL__ "$@" ;;          # 2026-12-12: the accuracy queue / selection run for real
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
D="$ACC_RESULTS/acc_$2"; mkdir -p "$D"
# 2026-12-12 (audit): a complete result = every task of TASKS in summary.json with its sample count and no generation
# error, and its <task>.jsonl (acc_queue.py checks it)
s=""; for t in $TASKS; do s="$s\"${t%%:*}\": {\"decoding\": {\"n\": ${t##*:}}, \"n_generation_errors\": 0}, "; : > "$D/${t%%:*}.jsonl"; done
printf '{%s}' "${s%, }" > "$D/summary.json"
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
                   ACC_RESULTS=str(d / "results"), EXPORT=str(d / "export"), ACC_STAGGER="0", ACC_POLL="0.05",
                   ACC_EXPORT_MIN_GIB="0")
        for k in ("VER", "ACC_N", "ACC_BASELINES", "ACC_GPUS_PER_MODEL", "NO_B5A"):
            env.pop(k, None)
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
        return runs, R, X, log, elog, dict(env, ACC_N="1")

    def evals(self, elog: Path) -> list[str]:
        return sorted(x.split()[0] for x in elog.read_text().splitlines())   # 2026-12-12: the queue runs them at once

    def test_final_versions_share_only_identical_baselines(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, X, log, elog, env = self.base(d)
            wj(X / "configs/final/b4c_best.json", self.CFG_A)
            wj(X / "configs/final_fix1/b4c_best.json", self.CFG_A)
            r = self.sh("run_accuracy.sh", env, "final")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(self.evals(elog), ["b4c_best", "n1", "q0"])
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
            self.assertTrue((d / f"export/b4c_{hb}/fake_quant.json").exists())   # (audit) <name>_<hash>, one copy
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
            self.assertTrue((d / f"export/w3/w3_b4c_{ha}").is_dir())                # (audit) <name>_<hash>
            self.assertTrue((d / f"export/w3_fix1/w3_b4c_best_fix1_{hb}").is_dir())
            cmp_ = [c for c in log.read_text().splitlines() if "--superiority" in c]
            self.assertEqual(len(cmp_), 2)



# ------------------------------------------------------------------------------- accuracy queue / baselines (2026-12-12)
from edit_code.extra import acc_queue as AQ  # noqa: E402

QTASKS = "aime24:2 math500:1"
QUEUE_EVAL = r"""#!/usr/bin/env bash
# fake eval_tasks.sh: <model> <name> <gpus> <port>; records start / end, the provenance status seen at start
st="$(__PY__ -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$ACC_RESULTS/acc_$2/provenance.json" 2>/dev/null || echo none)"
echo "start $2 $3 $4 $EPOCHREALTIME $st $ACC_DP_RPC_PORT $ACC_CONFIG_HASH" >> __LOG__
sleep "${FAKE_SLEEP:-0.4}"
case "$2" in bad*) echo "end $2 $3 $4 $EPOCHREALTIME" >> __LOG__; exit 3 ;; esac
case "$2" in half*) mkdir -p "$ACC_RESULTS/acc_$2"; echo '{"aime24": {}}' > "$ACC_RESULTS/acc_$2/summary.json"
  echo "end $2 $3 $4 $EPOCHREALTIME" >> __LOG__; exit 0 ;; esac
D="$ACC_RESULTS/acc_$2"; mkdir -p "$D"
s=""; for t in $TASKS; do s="$s\"${t%%:*}\": {\"decoding\": {\"n\": ${t##*:}}, \"n_generation_errors\": ${FAKE_ERRORS:-0}}, "; : > "$D/${t%%:*}.jsonl"; done
printf '{%s}' "${s%, }" > "$D/summary.json"
echo '{"data_parallel_size": 2, "tasks_parallel": true, "max_inflight_seqs": 512, "vllm_args": ["--max-num-seqs", "256"]}' > "$ACC_RESULTS/acc_$2/layout.json"
echo "end $2 $3 $4 $EPOCHREALTIME" >> __LOG__
"""


def run_queue(d: Path, jobs: list, gpus="0,1,2,3,4,5,6,7", per_model=2, widen=0, env=None, **kw) -> tuple:
    log = d / "q.log"
    ev = d / "fake_eval.sh"
    ev.write_text(QUEUE_EVAL.replace("__LOG__", str(log)).replace("__PY__", sys.executable))
    ev.chmod(0o755)
    jf = d / "jobs.tsv"
    jf.write_text("".join(f"{n}\t/models/{n}\t{h}\n" for n, h in jobs))
    cmd = [sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "run", "--jobs", str(jf), "--results",
           str(d / "results"), "--tasks", QTASKS, "--gpus", gpus, "--per-model", str(per_model), "--eval-cmd", str(ev),
           "--widen", str(widen), "--stagger", "0", "--poll", "0.05", "--kill-grace", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, NO_GPU_CHECK="1", **(env or {})),
                       **kw)
    ev_ = []
    if log.exists():
        for ln in log.read_text().splitlines():
            f = ln.split()
            ev_.append({"what": f[0], "name": f[1], "gpus": f[2], "port": f[3], "t": float(f[4]),
                        "status": f[5] if f[0] == "start" else None, "rpc": f[6] if f[0] == "start" else None})
    return r, ev_


def intervals(ev: list) -> dict:
    out = {}
    for e in ev:
        out.setdefault(e["name"], {})[e["what"]] = e
    return out


class TestAccQueue(unittest.TestCase):
    def test_parallel_disjoint_resume_and_failure(self):
        """at most 8 / 2 = 4 models at once, disjoint GPUs / ports / RPC ports among overlapping ones, provenance
        'running' at start and 'done' / 'failed' at the end with the layout; a failing model does not lose the
        finished ones, the queue exits 1; a rerun skips the complete ones and redoes the failed / incomplete."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            jobs = [(f"m{i}", f"h{i}") for i in range(6)] + [("bad1", "hb"), ("half1", "hh")]
            r, ev = run_queue(d, jobs)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("2 failed", r.stdout)
            iv = intervals(ev)
            self.assertEqual(set(iv), {n for n, _ in jobs})
            names = sorted(iv)
            for a in names:
                self.assertEqual(iv[a]["start"]["status"], "running")          # provenance written at START
                over = [b for b in names if iv[b]["start"]["t"] < iv[a]["end"]["t"] and iv[a]["start"]["t"] <
                        iv[b]["end"]["t"]]
                self.assertLessEqual(len(over), 4)                             # a itself included
                for b in over:
                    if b != a:
                        self.assertFalse(set(iv[a]["start"]["gpus"].split(",")) & set(iv[b]["start"]["gpus"].split(",")))
                        self.assertNotEqual(iv[a]["start"]["port"], iv[b]["start"]["port"])
                        self.assertNotEqual(iv[a]["start"]["rpc"], iv[b]["start"]["rpc"])
                self.assertEqual(len(iv[a]["start"]["gpus"].split(",")), 2)
            self.assertGreaterEqual(max(len([b for b in names if iv[b]["start"]["t"] <= iv[a]["start"]["t"] <
                                             iv[b]["end"]["t"]]) for a in names), 2)   # really in parallel
            P = lambda n: json.loads((d / f"results/acc_{n}/provenance.json").read_text())  # noqa: E731
            self.assertEqual(P("m0")["status"], "done")
            self.assertEqual(P("m0")["config_hash"], "h0")
            self.assertEqual(P("m0")["tasks"], QTASKS)
            self.assertEqual(P("m0")["layout"]["queue"]["gpus_per_model"], 2)
            self.assertEqual(P("m0")["layout"]["eval"]["data_parallel_size"], 2)
            self.assertIn("wall_seconds", P("m0"))
            self.assertEqual(P("bad1")["status"], "failed")
            self.assertEqual(P("half1")["status"], "failed")                   # summary.json lacks math500
            self.assertEqual(AQ.prov_status(d / "results/acc_m0", "h0", QTASKS), 0)
            self.assertEqual(AQ.prov_status(d / "results/acc_bad1", "hb", QTASKS), 1)
            self.assertEqual(AQ.prov_status(d / "results/acc_m0", "other", QTASKS), 2)
            self.assertEqual(AQ.prov_status(d / "results/acc_m0", "h0", "aime24:4"), 1)
            # resume: the complete ones are skipped, the failed / incomplete redone
            (d / "q.log").unlink()
            r, ev = run_queue(d, [(n, h) for n, h in jobs if n != "bad1"])
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)            # half1 is incomplete again
            self.assertEqual(sorted({e["name"] for e in ev}), ["half1"])     # only the incomplete one redone
            for k in range(6):
                self.assertIn(f"skip m{k}", r.stdout)

    def test_resume_redoes_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r, _ = run_queue(d, [("half1", "hh")])
            self.assertEqual(r.returncode, 1)
            AQ.write_json_atomic(d / "results/acc_half1/summary.json", {"aime24": {}})
            (d / "q.log").unlink()
            # the same name now completes (a fake eval that writes every task): redone, not skipped
            r, ev = run_queue(d, [("half1", "hh")], env={"FAKE_SLEEP": "0"})
            self.assertEqual([e["name"] for e in ev if e["what"] == "start"], ["half1"])

    def test_another_config_refused_before_start(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            AQ.write_json_atomic(d / "results/acc_m1/provenance.json", {"config_hash": "zzz", "status": "running"})
            r, ev = run_queue(d, [("m0", "h0"), ("m1", "h1")])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("another config's results", r.stderr)
            self.assertEqual(ev, [])                                           # nothing started

    def test_widened_first_wave_and_old_layout(self):
        self.assertEqual(AQ.first_wave_widths(17, 8, 2), [8])
        self.assertEqual(AQ.first_wave_widths(16, 8, 2), [])
        self.assertEqual(AQ.first_wave_widths(3, 8, 2), [4, 2, 2])
        self.assertEqual(AQ.first_wave_widths(6, 8, 2), [4, 4])
        self.assertEqual(AQ.first_wave_widths(5, 8, 8), [])
        self.assertEqual(AQ.first_wave_widths(17, 8, 2, widen=False), [])
        one = lambda w: 8.0 / w                                               # noqa: E731
        self.assertEqual(AQ.simulate([one] * 17, 8, 2, True), 17.0)
        self.assertEqual(AQ.simulate([one] * 17, 8, 2, False), 20.0)
        self.assertEqual(AQ.simulate([one] * 17, 8, 8, True), 17.0)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r, ev = run_queue(d, [("m0", "h0"), ("m1", "h1"), ("m2", "h2"), ("m3", "h3"), ("m4", "h4")], widen=1,
                              env={"FAKE_SLEEP": "0.3"})
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            starts = [e for e in ev if e["what"] == "start"]
            self.assertEqual(starts[0]["name"], "m0")
            self.assertEqual(starts[0]["gpus"], "0,1,2,3,4,5,6,7")                # 5 mod 4 = 1: m0 alone on all
            self.assertTrue(all(len(e["gpus"].split(",")) == 2 for e in starts[1:]))
            iv = intervals(ev)
            self.assertTrue(all(iv[n]["start"]["t"] >= iv["m0"]["end"]["t"] for n in ("m1", "m2", "m3", "m4")))
            (d / "q.log").unlink()
            shutil.rmtree(d / "results")
            r, ev = run_queue(d, [("m0", "h0"), ("m1", "h1")], per_model=8, env={"FAKE_SLEEP": "0.1"})
            iv = intervals(ev)
            self.assertEqual(iv["m0"]["start"]["gpus"], "0,1,2,3,4,5,6,7")    # the old layout: one at a time
            self.assertGreaterEqual(iv["m1"]["start"]["t"], iv["m0"]["end"]["t"])

    def test_signal_stops_children(self):
        import signal as S
        import time as TM
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            log = d / "q.log"
            ev = d / "fake_eval.sh"
            ev.write_text(QUEUE_EVAL.replace("__LOG__", str(log)).replace("__PY__", sys.executable))
            ev.chmod(0o755)
            (d / "jobs.tsv").write_text("m0\t/x\th0\nm1\t/x\th1\n")
            p = subprocess.Popen([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "run", "--jobs",
                                  str(d / "jobs.tsv"), "--results", str(d / "results"), "--tasks", QTASKS, "--gpus",
                                  "0,1,2,3", "--eval-cmd", str(ev), "--widen", "0", "--stagger", "0", "--poll", "0.05",
                                  "--kill-grace", "2"], env=dict(os.environ, FAKE_SLEEP="30", NO_GPU_CHECK="1"),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for _ in range(100):
                if log.exists() and log.read_text().count("start") == 2:
                    break
                TM.sleep(0.05)
            p.send_signal(S.SIGTERM)
            out, err = p.communicate(timeout=20)
            self.assertEqual(p.returncode, 130, out + err)
            for n in ("m0", "m1"):
                self.assertEqual(json.loads((d / f"results/acc_{n}/provenance.json").read_text())["status"], "failed")


def write_kl(X: Path, prefix: str, kls: dict, repeats=(1, 2, 3)) -> None:
    for r in repeats:
        wj(X / f"{prefix}_heldout_math_r{r}/scores.json",
           {"rows": [{"cid": c, "kl": (None if k is None else k * (1 + 0.01 * r))} for c, k in kls.items()]})


def baseline_tree(X: Path, prefix: str = "final", kinds=("b6", "b5b", "tpe2", "arch"), seeds=(0, 1, 2)):
    for k in kinds:
        for s in seeds:
            wj(X / f"{k}_s{s}/best.json", {})
            wj(X / "configs" / prefix / f"{k}_s{s}.json", dict(W4, note=f"{k}{s}"))


KLS = {"b6_s0": 0.010, "b6_s1": 0.008, "b6_s2": 0.012, "b5b_s0": 0.009, "b5b_s1": 0.009, "b5b_s2": 0.020,
       "tpe2_s0": 0.007, "tpe2_s1": 0.011, "tpe2_s2": None, "arch_s0": 0.006, "arch_s1": 0.015, "arch_s2": 0.013,
       "q0": 0.001, "n1": 0.002}


class TestBaselineSelection(unittest.TestCase):
    def sel(self, X, mode, **kw):
        return AQ.select(X, "final", mode, **kw)

    def test_order_and_modes(self):
        with tempfile.TemporaryDirectory() as d:
            X = Path(d)
            baseline_tree(X)
            write_kl(X, "final", KLS)
            rows = self.sel(X, "all")
            seeds = [r for r in rows if r["status"] != "not_run"]
            # KL ascending, ties by name (b5b_s0 = b5b_s1), no KL last
            self.assertEqual([r["name"] for r in seeds],
                             ["arch_s0", "tpe2_s0", "b6_s1", "b5b_s0", "b5b_s1", "b6_s0", "tpe2_s1", "b6_s2",
                              "arch_s2", "arch_s1", "b5b_s2", "tpe2_s2"])
            self.assertTrue(all(r["status"] == "evaluate" for r in seeds))
            self.assertEqual([r["name"] for r in rows if r["status"] == "not_run"], ["b5a"])    # no b5a_s* dir
            ev = lambda m: [r["name"] for r in self.sel(X, m) if r["status"] == "evaluate"]  # noqa: E731
            self.assertEqual(ev("none"), [])
            self.assertEqual(ev("best"), ["b6_s1"])                       # the old rule: lowest b5a_ / b6_ KL
            self.assertEqual(ev("best-per-kind"), ["arch_s0", "tpe2_s0", "b6_s1", "b5b_s0"])
            self.assertEqual(ev("top:3"), ["arch_s0", "tpe2_s0", "b6_s1"])
            self.assertEqual(ev("top:50"), [r["name"] for r in seeds if r["kl"] is not None])
            st = {r["name"]: r["status"] for r in self.sel(X, "top:3")}
            self.assertEqual(st["b5b_s0"], "excluded")
            self.assertEqual(st["b5a"], "not_run")
            with self.assertRaises(SystemExit):
                self.sel(X, "top:0")
            with self.assertRaises(SystemExit):
                self.sel(X, "some")
            # the old BEST rule of run_accuracy.sh, recomputed: same seed
            self.assertEqual(AQ.old_best(X, "final"), "b6_s1")

    def test_absent_dirs_and_no_pick(self):
        with tempfile.TemporaryDirectory() as d:
            X = Path(d)
            baseline_tree(X, kinds=("b6",), seeds=(0, 1))
            wj(X / "b5b_s0/best_gpuh.json", {})                          # a seed dir without a picked config
            wj(X / "b5a_s0/best_full40.json", {})
            wj(X / "configs/final/b5a_s0.json", W4)
            rows = {r["name"]: r for r in self.sel(X, "all")}
            self.assertEqual(rows["b5b_s0"]["status"], "no_pick")
            self.assertEqual(rows["tpe2"]["status"], "not_run")
            self.assertEqual(rows["arch"]["status"], "not_run")
            self.assertEqual(rows["b5a_s0"]["status"], "evaluate")
            rows = {r["name"]: r for r in self.sel(X, "all", no_b5a=True)}
            self.assertEqual(rows["b5a"]["status"], "not_run")
            self.assertNotIn("b5a_s0", rows)
            self.assertEqual(rows["b6_s0"]["status"], "evaluate")          # no KL yet: 'all' still evaluates it
            self.assertEqual([r["name"] for r in self.sel(X, "top:2") if r["status"] == "evaluate"], [])

    def test_report_paths_refused(self):
        with tempfile.TemporaryDirectory() as d:
            X = Path(d) / "report_sets"
            write_kl(X, "final", {"b6_s0": 0.1})
            with self.assertRaises(SystemExit):
                AQ.heldout_kl(X, "final")


class TestAccuracyBaselinesShell(ShellBase):
    """run_accuracy.sh final with the baselines: selection per ACC_BASELINES, queue order (registered first, then
    KL ascending), the aime_compare call (registered refs unchanged, descriptive block, status file)."""

    def base(self, d: Path, suf=""):
        runs, R, log, elog, env = self.fake(d)
        X = R / "extra"
        wj(X / "accuracy_margins.json", {"margins": {}})
        (X / "accuracy_tasks.txt").write_text("aime24:1 math500:1\n")
        for k, t in enumerate(NEUTRAL, 1):
            finished(runs / f"{PFX}{t}{suf}", 5, {"model_dir": f"/fake/n{k}{suf}", "config_hash": f"n{k}{suf}"})
        wj(X / f"final_summary{suf}.json", {})
        P = "final" + suf
        wj(X / f"configs/{P}/b4c_best.json", dict(W4, note="b4c"))
        baseline_tree(X, P)
        write_kl(X, P, KLS)
        return runs, R, X, log, elog, dict(env, ACC_GPUS_PER_MODEL="8")      # one at a time: deterministic order

    def order(self, elog: Path) -> list:
        return [x.split()[0] for x in elog.read_text().splitlines()]

    def test_modes_and_order(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, X, log, elog, env = self.base(d)
            r = self.sh("run_accuracy.sh", env, "final")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(self.order(elog),
                             ["q0", "n1", "n2", "n3", "b4c_best", "arch_s0", "tpe2_s0", "b6_s1", "b5b_s0", "b5b_s1",
                              "b6_s0", "tpe2_s1", "b6_s2", "arch_s2", "arch_s1", "b5b_s2", "tpe2_s2"])
            vf = [c for c in log.read_text().splitlines() if "freeze_manifest.py verify" in c][-1]
            self.assertIn("--acc-baselines all", vf)
            self.assertIn("--acc-n 1 2 3", vf)
            self.assertIn(f"b5b_s0={X}/configs/final/b5b_s0.json", vf)       # the report-set pick's file
            self.assertIn(f"arch_s2={X}/configs/final/arch_s2.json", vf)
            cmp_ = [c for c in log.read_text().splitlines() if "aime_compare.py" in c][-1]
            reg = cmp_.split("--ref ", 1)[1].split(" --desc-status")[0]
            self.assertEqual(reg.split(), [f"q0={d}/results/acc_q0", f"n1={d}/results/acc_n1", f"n2={d}/results/acc_n2",
                                           f"n3={d}/results/acc_n3", f"b4c_best={d}/results/acc_b4c_best",
                                           f"b6_s1={d}/results/acc_b6_s1", f"bf16={d}/results/acc_bf16"])
            self.assertIn("--desc-method n1 n2 n3", cmp_)
            self.assertIn("--desc-mode all", cmp_)
            self.assertIn(f"--desc-status {X}/accuracy_baselines.tsv", cmp_)
            self.assertIn(f"tpe2_s2={d}/results/acc_tpe2_s2", cmp_)
            # a rerun: everything complete, nothing evaluated; top:2 then evaluates nothing new, lists the rest
            elog.write_text("")
            r = self.sh("run_accuracy.sh", dict(env, ACC_BASELINES="top:2"), "final")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(self.order(elog), [])
            self.assertIn("baseline b6_s0: not evaluated (ACC_BASELINES=top:2", r.stdout)
            self.assertIn("baseline kind b5a: not run", r.stdout)
            cmp_ = [c for c in log.read_text().splitlines() if "aime_compare.py" in c][-1]
            self.assertIn("arch_s0=", cmp_)
            self.assertNotIn("b6_s1=", cmp_)                                  # old best row not evaluated
            self.assertIn("old best-seed row (b6_s1) is not in the registered block", r.stdout)
            st = (X / "accuracy_baselines.tsv").read_text()
            self.assertIn("b6_s0\tb6\t", st)
            self.assertIn("\texcluded\t", st)

    def test_modes_evaluated_sets(self):
        for mode, want in (("none", []), ("best", ["b6_s1"]), ("best-per-kind", ["arch_s0", "tpe2_s0", "b6_s1", "b5b_s0"]),
                           ("top:3", ["arch_s0", "tpe2_s0", "b6_s1"])):
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                runs, R, X, log, elog, env = self.base(d)
                r = self.sh("run_accuracy.sh", dict(env, ACC_BASELINES=mode, ACC_N="1"), "final")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.order(elog), ["q0", "n1", "b4c_best"] + want, mode)

    def test_fix1_shared_names(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, X, log, elog, env = self.base(d, "_fix1")
            r = self.sh("run_accuracy.sh", dict(env, VER="fix1", ACC_BASELINES="top:1", ACC_N="1"), "final")
            self.assertEqual(r.returncode, 0, r.stderr)
            h = config_hash(dict(W4, note="arch0"))
            self.assertEqual(self.order(elog)[-1], f"arch_s0_{h[:8]}")
            self.assertTrue((d / f"export/arch_s0_{h}/fake_quant.json").exists())

    def test_failing_model_stops_the_step(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, X, log, elog, env = self.base(d)
            ev = Path(env["EVAL_TASKS"])
            ev.write_text(ev.read_text().replace('mkdir -p', 'case "$2" in b6_s1) exit 4 ;; esac\nmkdir -p', 1))
            r = self.sh("run_accuracy.sh", dict(env, ACC_BASELINES="top:3", ACC_N="1"), "final")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("did not finish every model", r.stderr)
            self.assertFalse(any("aime_compare.py" in c for c in log.read_text().splitlines()))
            self.assertEqual(json.loads((d / "results/acc_arch_s0/provenance.json").read_text())["status"], "done")
            self.assertEqual(json.loads((d / "results/acc_b6_s1/provenance.json").read_text())["status"], "failed")

    def test_estimate(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, X, log, elog, env = self.base(d)
            res = d / "results"
            for name, gs in (("bf16", 1800.0), ("q0", 2200.0)):
                for t, units, n in (("aime24", 30, 1), ("math500", 500, 1)):
                    AQ.write_json_atomic(res / f"acc_{name}/summary.json",
                                         {**(AQ.read_json(res / f"acc_{name}/summary.json") or {}),
                                          t: {"generation_seconds": gs, "n_units": units, "decoding": {"n": n},
                                              "client_stats": {"requests": units, "cache_hits": 0}}})
                    (res / f"acc_{name}/{t}.jsonl").write_text(
                        "\n".join(json.dumps({"raw_output": "x" * 3600, "reasoning": None}) for _ in range(units)))
                (res / f"acc_{name}/vllm.log").write_text("INFO 12-05 10:00:00 [x] start\n"
                                                          "INFO 12-05 10:05:00 [x] Application startup complete.\n")
            r = self.sh("run_accuracy.sh", dict(env, ACC_GPUS_PER_MODEL="2"), "estimate")
            self.assertEqual(r.returncode, 0, r.stderr)
            out = r.stdout
            self.assertIn("ACC_BASELINES", out)
            for m in ("all", "best-per-kind", "top:3", "none"):
                self.assertIn(m, out)
            self.assertIn("vLLM start-up: 300 s", out)
            self.assertIn("chars/3.6", out)
            self.assertIn("UNVERIFIED", out)
            # per model: aime24 (1800+2200)/2 x 1 = 2000 s, math500 2000 s -> 4000 s + 300 s; 'none' = 5 models
            row = next(x for x in out.splitlines() if x.strip().startswith("none"))
            self.assertEqual(row.split()[1], "5")
            self.assertAlmostEqual(float(row.split()[2]), 5 * 4300 / 3600, places=1)
            row = next(x for x in out.splitlines() if x.strip().startswith("all") and "(current)" in x)
            self.assertEqual(row.split()[2], "17")                         # 5 registered + 12 seeds
            self.assertNotIn("KL", out)                                     # (audit) no report-set KL read or shown
            self.assertNotIn("heldout", out)
            # (audit) fewer GPUs than measured: the old layout scales with them; per_model > GPUs refused
            r4 = self.sh("run_accuracy.sh", dict(env, GPUS="0,1,2,3", ACC_EST_MEASURED_GPUS="8", ACC_GPUS_PER_MODEL="2"), "estimate")
            self.assertEqual(r4.returncode, 0, r4.stderr)
            row4 = next(x for x in r4.stdout.splitlines() if x.strip().startswith("none"))
            self.assertAlmostEqual(float(row4.split()[2]), 5 * (4000 * 8 / 4 + 300) / 3600, places=1)
            r1 = self.sh("run_accuracy.sh", dict(env, GPUS="0", ACC_GPUS_PER_MODEL="2"), "estimate")
            self.assertNotEqual(r1.returncode, 0)
            self.assertIn("between 1 and the 1 GPU", r1.stderr)


class TestAimeCompareDescriptive(unittest.TestCase):
    TS = {"aime24": (30, 4), "aime25": (30, 4), "math500": (60, 2), "gpqa_diamond": (40, 2), "ifeval": (30, 1)}

    def make(self, d: Path, names: dict) -> None:
        for m, p in names.items():
            for t, (n, k) in self.TS.items():
                rng = random.Random(m + t)
                (d / m).mkdir(parents=True, exist_ok=True)
                (d / m / f"{t}.jsonl").write_text("\n".join(json.dumps(
                    {"id": f"{t}{i}", "sample_scores": [float(rng.random() < p) for _ in range(k)]}) for i in range(n)))

    def run_cmp(self, src: Path, args: list) -> str:
        r = subprocess.run([sys.executable, "-I", str(src), *args], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_registered_block_byte_identical_and_descriptive_after(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.make(d, {"q0": .5, "n1": .52, "n2": .5, "n3": .49, "b4c": .48, "bf16": .55, "b6_s0": .45,
                          "b6_s1": .47, "tpe2_s0": .5})
            (d / "m.json").write_text(json.dumps({"margins": {"aime": 2.0, "math500": 1.0, "gpqa_diamond": None,
                                                              "ifeval": 1.5}}))
            (d / "sel.tsv").write_text("b6_s0\tb6\t0.001\tevaluate\tx\t-\nb6_s1\tb6\t0.002\tevaluate\tx\t-\n"
                                       "tpe2_s0\ttpe2\t0.0015\tevaluate\tx\t-\ntpe2_s1\ttpe2\t0.003\texcluded\tx\t-\n"
                                       "b5b_s0\tb5b\t-\tno_pick\t-\tno configs/final/b5b_s0.json\n"
                                       "arch\tarch\t-\tnot_run\t-\tno arch_s* directory\n")
            try:
                old_src = subprocess.run(["git", "-C", str(REPO), "show", "bf8e48e:edit_code/extra/aime_compare.py"],
                                         capture_output=True, text=True, check=True).stdout
            except (OSError, subprocess.CalledProcessError):
                self.skipTest("git history unavailable")
            (d / "old.py").write_text(old_src)
            reg = ["--tasks", "aime24,aime25,math500,gpqa_diamond,ifeval", "--margins", str(d / "m.json"),
                   "--boot", "300", "--ref", *[f"{n}={d / n}" for n in ("q0", "n1", "n2", "n3")],
                   f"b4c_best={d / 'b4c'}", f"b6_s0={d / 'b6_s0'}", f"bf16={d / 'bf16'}"]
            old = self.run_cmp(d / "old.py", reg)
            new = self.run_cmp(REPO / "edit_code/extra/aime_compare.py",
                               reg + ["--desc-boot", "100", "--descriptive", f"b6_s0={d / 'b6_s0'}",
                                      f"b6_s1={d / 'b6_s1'}", f"tpe2_s0={d / 'tpe2_s0'}", "--desc-method", "n1", "n2",
                                      "n3", "--desc-status", str(d / "sel.tsv"), "--desc-mode", "top:3"])
            self.assertTrue(new.startswith(old))                              # the registered block, byte for byte
            self.assertEqual(self.run_cmp(REPO / "edit_code/extra/aime_compare.py", reg), old)
            tail = new[len(old):]
            self.assertIn("DESCRIPTIVE, POST HOC", tail)
            self.assertIn("NOT part of the registered S4 test", tail)
            self.assertNotIn("p=", tail)
            self.assertNotIn("Holm:", tail)
            for x in ("b6_s0 ", "b6_s1 ", "tpe2_s0 ", "b6 (mean of 2)", "tpe2 (mean of 1)", "method mean (3)"):
                self.assertIn(x, tail)
            self.assertIn("tpe2_s1                not evaluated (ACC_BASELINES=top:3); report-set heldout_math KL 0.003",
                          tail)
            self.assertIn("b5b_s0                 no accuracy (no picked config", tail)
            self.assertIn("arch                   not run (no arch_s* directory)", tail)
            self.assertNotIn("WARNING", new)                                    # no layout recorded anywhere
            # only the 'not evaluated' rows (ACC_BASELINES=none): the block still lists them
            nn = self.run_cmp(REPO / "edit_code/extra/aime_compare.py",
                              reg + ["--desc-status", str(d / "sel.tsv"), "--desc-mode", "none"])
            self.assertTrue(nn.startswith(old))
            self.assertIn("not evaluated (ACC_BASELINES=none)", nn)

    def test_layout_warning(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.make(d, {"q0": .5, "n1": .5, "bf16": .55})
            lay = {"data_parallel_size": 2, "tasks_parallel": True, "max_inflight_seqs": 512,
                   "vllm_args": ["serve", "/m", "--port", "8101", "--max-num-seqs", "256"]}
            wj(d / "n1/provenance.json", {"config_hash": "h", "layout": {"queue": {}, "eval": lay}})
            args = ["--tasks", "aime24,math500", "--boot", "50", "--ref", f"q0={d / 'q0'}", f"n1={d / 'n1'}",
                    f"bf16={d / 'bf16'}"]
            r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/aime_compare.py"), *args],
                               capture_output=True, text=True)
            self.assertIn("WARNING (2026-12-12): the compared results were produced under different", r.stdout)
            self.assertIn("q0, bf16: unrecorded", r.stdout)
            self.assertIn("n1: data_parallel_size=2, tasks_parallel=True", r.stdout)
            self.assertIn("WARNING", r.stderr)
            # same layout everywhere (another port is not a layout difference): no warning
            for n in ("q0", "bf16"):
                wj(d / n / "layout.json", dict(lay, vllm_args=["serve", "/x", "--port", "8105", "--max-num-seqs",
                                                               "256"]))
            r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/aime_compare.py"), *args],
                               capture_output=True, text=True)
            self.assertNotIn("WARNING", r.stdout + r.stderr)


class TestEvalClientAndSummary(unittest.TestCase):
    """eval/evallib: the sequence cap, the summary lock, the cache owner, and run_eval.py's parallel path writing
    the same per-task outputs as the sequential one (oracle server, no GPU)."""

    @classmethod
    def setUpClass(cls):
        try:
            import httpx  # noqa: F401
            import yaml  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("httpx / yaml not installed")
        sys.path.insert(0, str(REPO / "eval"))

    def test_seq_limiter(self):
        import asyncio
        from evallib.client import SeqLimiter
        peak = {"now": 0, "max": 0}

        async def one(lim, w):
            g = await lim.acquire(w)
            peak["now"] += g
            peak["max"] = max(peak["max"], peak["now"])
            await asyncio.sleep(0.01)
            peak["now"] -= g
            await lim.release(g)

        async def main():
            lim = SeqLimiter(20)
            await asyncio.gather(*[one(lim, w) for w in [16, 16, 4, 8, 1, 30, 4] * 5])
        asyncio.run(main())
        self.assertLessEqual(peak["max"], 20)
        self.assertGreater(peak["max"], 16)

    def test_summary_lock_concurrent_writers(self):
        with tempfile.TemporaryDirectory() as d:
            code = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
                    "from evallib.summary import update_summary\n"
                    "for i in range(40): update_summary(Path(sys.argv[2]), sys.argv[3] + str(i), {'x': i})")
            ps = [subprocess.Popen([sys.executable, "-c", code, str(REPO / "eval"), d, f"t{k}_"]) for k in range(4)]
            for p in ps:
                p.wait()
            s = json.loads((Path(d) / "summary.json").read_text())
            self.assertEqual(len(s), 160)

    def test_cache_owner(self):
        """(audit) an owner-tagged run never shares the untagged cache unless adopting it explicitly."""
        from evallib.client import cache_key, owner_tag
        self.assertEqual(owner_tag("h1"), "|cfg=h1")
        self.assertEqual(owner_tag("h1", adopt=True), "")
        self.assertEqual(owner_tag(None), "")
        p = {"model": "q0", "messages": [], "n": 4}
        self.assertNotEqual(cache_key(p, owner_tag("h1")), cache_key(p, ""))
        self.assertNotEqual(cache_key(p, owner_tag("h1")), cache_key(p, owner_tag("h2")))

    def test_parallel_equals_sequential(self):
        data = REPO / "data/processed"
        if not (data / "math.jsonl").exists() or not (data / "gpqa_diamond.jsonl").exists():
            self.skipTest("eval data not present")
        import socket
        import time as TM
        import urllib.request
        epy = REPO / "eval/.venv/bin/python"          # the eval environment (math-verify etc.)
        if not epy.exists() or subprocess.run([str(epy), "-c", "import math_verify, httpx, yaml, tqdm"]).returncode:
            self.skipTest("eval/.venv with math-verify not available")
        with socket.socket() as so:
            so.bind(("127.0.0.1", 0))
            port = so.getsockname()[1]
        srv = subprocess.Popen([str(epy), "-I", str(REPO / "eval/tests/oracle_server.py"), "--tasks",
                                "math500,gpqa_diamond", "--mode", "gold", "--port", str(port)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(300):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1)
                    break
                except Exception:
                    TM.sleep(0.2)
            with tempfile.TemporaryDirectory() as d:
                base = [str(epy), "-I", str(REPO / "eval/run_eval.py"), "--pool", "test", "--endpoint",
                        f"http://127.0.0.1:{port}/v1", "--model", "oracle", "--temperature", "0.6", "--top-p", "0.95",
                        "--top-k", "20", "--max-tokens", "32768", "--thinking", "on", "--seed", "42", "--no-cache",
                        "--quiet", "--limit", "12", "--max-inflight-seqs", "8"]
                for t, n in (("math500", 4), ("gpqa_diamond", 2)):
                    r = subprocess.run(base + ["--task", t, "--n", str(n), "--out", f"{d}/seq"], capture_output=True,
                                       text=True)
                    self.assertEqual(r.returncode, 0, r.stderr)
                r = subprocess.run(base + ["--task", "math500:4,gpqa_diamond:2", "--tasks-parallel", "--out",
                                           f"{d}/par"], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                for t in ("math500", "gpqa_diamond"):
                    self.assertEqual((Path(d) / f"seq/{t}.jsonl").read_bytes(), (Path(d) / f"par/{t}.jsonl").read_bytes())
                ss = json.loads((Path(d) / "seq/summary.json").read_text())
                sp = json.loads((Path(d) / "par/summary.json").read_text())
                for t in ("math500", "gpqa_diamond"):
                    self.assertEqual(ss[t]["decoding"], sp[t]["decoding"])
                    self.assertEqual(ss[t]["accuracy"], sp[t]["accuracy"])
                    self.assertEqual(sp[t]["usage"]["sequences"], 12 * (4 if t == "math500" else 2))
                    self.assertTrue(sp[t]["usage"]["tasks_parallel"])
                    self.assertFalse(ss[t]["usage"]["tasks_parallel"])
                self.assertEqual(sp["math500"]["accuracy"], 1.0)
        finally:
            srv.terminate()
            srv.wait()



# ---------------------------------------------------------------------------------- audit round 1 (2026-12-12)
LINGER_EVAL = r"""#!/usr/bin/env bash
# fake eval_tasks.sh leaving a background process in its process group (as vLLM's EngineCore outlives the leader)
sleep 60 &
echo $! >> __PIDS__
D="$ACC_RESULTS/acc_$2"; mkdir -p "$D"
s=""; for t in $TASKS; do s="$s\"${t%%:*}\": {\"decoding\": {\"n\": ${t##*:}}, \"n_generation_errors\": 0}, "; : > "$D/${t%%:*}.jsonl"; done
printf '{%s}' "${s%, }" > "$D/summary.json"
sleep "${FAKE_SLEEP:-0.2}"
exit 0
"""
FAKE_SMI = r"""#!/usr/bin/env bash
# fake nvidia-smi: GPUs 0..7; a compute process on the GPUs listed in __BUSY__ (one id per line)
case "$1" in
  --query-gpu=*) for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-$i"; done ;;
  --query-compute-apps=*) [ -f __BUSY__ ] && while read -r g; do [ -n "$g" ] && echo "GPU-$g, 4242"; done < __BUSY__ ;;
esac
exit 0
"""


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie counts as gone
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(r.stdout.strip()) and not r.stdout.strip().startswith("Z")


class TestAuditGenerationErrors(unittest.TestCase):
    """BLOCKER 1: a failed generation never makes a result complete; run_eval --fail-on-errors; aime_compare refuses
    generation_failed records; the CPU check counts them."""

    def test_incomplete_reasons(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            T = "aime24:16 math500:4"
            ok = {"aime24": {"decoding": {"n": 16}, "n_generation_errors": 0},
                  "math500": {"decoding": {"n": 4}, "n_generation_errors": 0}}
            wj(d / "summary.json", ok)
            (d / "aime24.jsonl").write_text("")
            self.assertEqual(AQ.incomplete_reasons(d, T), ["math500: no math500.jsonl"])
            (d / "math500.jsonl").write_text("")
            self.assertEqual(AQ.incomplete_reasons(d, T), [])
            wj(d / "summary.json", dict(ok, math500={"decoding": {"n": 4}, "n_generation_errors": 3}))
            self.assertEqual(AQ.incomplete_reasons(d, T), ["math500: 3 generation error(s)"])
            wj(d / "summary.json", dict(ok, aime24={"decoding": {"n": 8}, "n_generation_errors": 0}))
            self.assertIn("aime24: decoding.n 8 != 16", AQ.incomplete_reasons(d, T))
            wj(d / "provenance.json", {"config_hash": "h", "tasks": T, "status": "done"})
            self.assertEqual(AQ.prov_status(d, "h", T), 1)              # 'done' but stale n: redone
            wj(d / "summary.json", ok)
            self.assertEqual(AQ.prov_status(d, "h", T), 0)

    def test_queue_marks_errors_failed(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r, ev = run_queue(d, [("m0", "h0")], env={"FAKE_ERRORS": "2", "FAKE_SLEEP": "0"})
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            pv = json.loads((d / "results/acc_m0/provenance.json").read_text())
            self.assertEqual(pv["status"], "failed")
            self.assertIn("aime24: 2 generation error(s)", pv["incomplete"])
            self.assertIn("generation error", r.stdout)

    def test_aime_compare_refuses_failed_and_errors_check(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for m in ("q0", "n1"):
                wj(d / f"acc_{m}/summary.json", {"aime24": {"decoding": {"n": 2}, "n_generation_errors": 1 if m == "n1"
                                                            else 0}})
                recs = [{"id": f"a{i}", "sample_scores": [1.0, 0.0], "status": "ok"} for i in range(5)]
                if m == "n1":
                    recs[2] = {"id": "a2", "sample_scores": [], "score": 0.0, "status": "generation_failed"}
                (d / f"acc_{m}/aime24.jsonl").write_text("\n".join(json.dumps(x) for x in recs))
            args = [sys.executable, "-I", str(REPO / "edit_code/extra/aime_compare.py"), "--tasks", "aime24",
                    "--boot", "20", "--ref", f"q0={d / 'acc_q0'}", f"n1={d / 'acc_n1'}"]
            r = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("failed generation", r.stderr)
            r = subprocess.run(args + ["--allow-failed-generations"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            # (audit 2) the counts are stated before the table, at its end and on stderr
            self.assertTrue(r.stdout.startswith("!! WARNING --allow-failed-generations"), r.stdout[:200])
            self.assertEqual(r.stdout.count("n1               aime24        1 problem(s)"), 2)
            self.assertIn("n1               aime24        1 problem(s)", r.stderr)
            self.assertNotIn("q0               aime24", r.stdout)
            r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "errors",
                                "--results", str(d), "--names", "q0", "n1"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1)
            self.assertIn("total records with a failed generation (scored 0 by the graders): 1", r.stdout)

    def test_run_eval_fail_on_errors(self):
        epy = REPO / "eval/.venv/bin/python"
        if not epy.exists() or subprocess.run([str(epy), "-c", "import math_verify, httpx, yaml, tqdm"]).returncode:
            self.skipTest("eval/.venv with math-verify not available")
        if not (REPO / "data/processed/math.jsonl").exists():
            self.skipTest("eval data not present")
        import socket
        with socket.socket() as so:
            so.bind(("127.0.0.1", 0))
            port = so.getsockname()[1]                          # nothing listens there: every request fails
        with tempfile.TemporaryDirectory() as d:
            base = [str(epy), "-I", str(REPO / "eval/run_eval.py"), "--task", "math500:2", "--pool", "test",
                    "--endpoint", f"http://127.0.0.1:{port}/v1", "--model", "x", "--temperature", "0.6", "--seed",
                    "42", "--no-cache", "--quiet", "--limit", "3", "--retries", "0", "--out", d]
            r = subprocess.run(base, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)                 # the old behaviour without the flag
            s = json.loads((Path(d) / "summary.json").read_text())["math500"]
            self.assertEqual(s["n_generation_errors"], 3)
            self.assertEqual(s["usage"]["requests_failed"], 3)
            r = subprocess.run(base + ["--fail-on-errors"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 3)
            self.assertIn("failed after retries", r.stderr)


class TestAuditProcessGroups(unittest.TestCase):
    """BLOCKER 2: a job's whole process group is ended; GPUs return to the pool only when nvidia-smi shows them
    free (else quarantined, exit 1, the others go on); SIGHUP handled (ignored under nohup); run_accuracy.sh
    forwards TERM to the queue."""

    def write(self, d: Path, body: str, name: str) -> Path:
        f = d / name
        f.write_text(body)
        f.chmod(0o755)
        return f

    def test_lingering_group_member_killed(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pids = d / "pids"
            ev = self.write(d, LINGER_EVAL.replace("__PIDS__", str(pids)), "ev.sh")
            (d / "jobs.tsv").write_text("m0\t/x\th0\nm1\t/x\th1\n")
            r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "run", "--jobs",
                                str(d / "jobs.tsv"), "--results", str(d / "results"), "--tasks", QTASKS, "--gpus",
                                "0,1", "--per-model", "2", "--eval-cmd", str(ev), "--stagger", "0", "--poll", "0.05",
                                "--kill-grace", "2", "--release-timeout", "2"],
                               capture_output=True, text=True, env=dict(os.environ, NO_GPU_CHECK="1"), timeout=60)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            ps = [int(x) for x in pids.read_text().split()]
            self.assertEqual(len(ps), 2)
            for p in ps:
                self.assertFalse(alive(p), f"background process {p} of a finished job still alive")

    def test_busy_gpus_quarantined(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            busy = d / "busy"
            smi = self.write(d, FAKE_SMI.replace("__BUSY__", str(busy)), "nvidia-smi")
            log = d / "q.log"
            ev = self.write(d, QUEUE_EVAL.replace("__LOG__", str(log)).replace("__PY__", sys.executable), "ev.sh")
            # GPU 1 stays busy after m0 (its server did not let go). (audit 2) The queue halts: m1 (running) finishes,
            # m2 / m3 never start, exit 1 naming the GPU and the models not started.
            ev.write_text(ev.read_text().replace('sleep "${FAKE_SLEEP:-0.4}"', 'sleep "${FAKE_SLEEP:-0.4}"\n'
                                                 'if [ "$2" = m0 ]; then echo 1 >> ' + str(busy) + '; fi\n'
                                                 'if [ "$2" = m1 ]; then sleep 1.5; fi', 1))
            (d / "jobs.tsv").write_text("".join(f"m{i}\t/x\th{i}\n" for i in range(4)))
            r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "run", "--jobs",
                                str(d / "jobs.tsv"), "--results", str(d / "results"), "--tasks", QTASKS, "--gpus",
                                "0,1,2,3", "--per-model", "2", "--eval-cmd", str(ev), "--stagger", "0", "--poll",
                                "0.05", "--kill-grace", "1", "--release-timeout", "0.5", "--widen", "0"],
                               capture_output=True, text=True, timeout=60,
                               env=dict(os.environ, ACC_NVIDIA_SMI=str(smi), FAKE_SLEEP="0.2", NO_GPU_CHECK="0"))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("RELEASE NOT CONFIRMED after m0 (GPUs 0,1): nvidia-smi still lists compute processes on "
                          "GPU(s) 1", r.stdout)
            self.assertIn("HALTED", r.stdout)
            self.assertIn("Not started: m2, m3", r.stdout)
            starts = [ln.split() for ln in log.read_text().splitlines() if ln.startswith("start")]
            self.assertEqual(sorted(x[1] for x in starts), ["m0", "m1"])
            for i in range(2):
                self.assertEqual(json.loads((d / f"results/acc_m{i}/provenance.json").read_text())["status"], "done")
            for i in (2, 3):
                self.assertFalse((d / f"results/acc_m{i}/provenance.json").exists())
            # the rerun (GPU free again) skips m0 / m1 and runs the rest
            busy.unlink()
            r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "run", "--jobs",
                                str(d / "jobs.tsv"), "--results", str(d / "results"), "--tasks", QTASKS, "--gpus",
                                "0,1,2,3", "--per-model", "2", "--eval-cmd", str(ev), "--stagger", "0", "--poll",
                                "0.05", "--kill-grace", "1", "--release-timeout", "0.5", "--widen", "0"],
                               capture_output=True, text=True, timeout=60,
                               env=dict(os.environ, ACC_NVIDIA_SMI=str(smi), FAKE_SLEEP="0.2", NO_GPU_CHECK="0"))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("skip m0", r.stdout)
            # nvidia-smi missing without NO_GPU_CHECK: refused before anything starts
            r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "run", "--jobs",
                                str(d / "jobs.tsv"), "--results", str(d / "r2"), "--tasks", QTASKS, "--gpus", "0,1",
                                "--eval-cmd", str(ev)], capture_output=True, text=True,
                               env=dict(os.environ, ACC_NVIDIA_SMI=str(d / "none"), NO_GPU_CHECK="0"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("nvidia-smi failed", r.stderr)

    def queue_proc(self, d: Path, preexec=None):
        log = d / "q.log"
        ev = self.write(d, QUEUE_EVAL.replace("__LOG__", str(log)).replace("__PY__", sys.executable), "ev.sh")
        (d / "jobs.tsv").write_text("m0\t/x\th0\nm1\t/x\th1\n")
        p = subprocess.Popen([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "run", "--jobs",
                              str(d / "jobs.tsv"), "--results", str(d / "results"), "--tasks", QTASKS, "--gpus",
                              "0,1,2,3", "--eval-cmd", str(ev), "--widen", "0", "--stagger", "0", "--poll", "0.05",
                              "--kill-grace", "2", "--release-timeout", "2"],
                             env=dict(os.environ, FAKE_SLEEP="30", NO_GPU_CHECK="1"), preexec_fn=preexec,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        import time as TM
        for _ in range(200):
            if log.exists() and log.read_text().count("start") == 2:
                break
            TM.sleep(0.05)
        return p

    def test_sighup_and_nohup(self):
        import signal as S
        import time as TM
        with tempfile.TemporaryDirectory() as d:
            p = self.queue_proc(Path(d))
            p.send_signal(S.SIGHUP)
            out, err = p.communicate(timeout=30)
            self.assertEqual(p.returncode, 130, out + err)
        with tempfile.TemporaryDirectory() as d:                     # under nohup SIGHUP stays ignored
            p = self.queue_proc(Path(d), preexec=lambda: S.signal(S.SIGHUP, S.SIG_IGN))
            p.send_signal(S.SIGHUP)
            TM.sleep(0.5)
            self.assertIsNone(p.poll())
            p.send_signal(S.SIGTERM)
            out, err = p.communicate(timeout=30)
            self.assertEqual(p.returncode, 130, out + err)

    def test_run_accuracy_forwards_term(self):
        import signal as S
        import time as TM
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            sh = TestAccuracyBaselinesShell()
            runs, R, X, log, elog, env = sh.base(d)
            pids = d / "pids"
            slow = self.write(d, "#!/usr/bin/env bash\nsleep 60 &\necho $! >> " + str(pids) + "\nwait\n", "slow.sh")
            p = subprocess.Popen(["bash", str(REPO / "edit_code/extra/run_accuracy.sh"), "final"],
                                 env=dict(env, EVAL_TASKS=str(slow), ACC_BASELINES="none", ACC_N="1",
                                          ACC_GPUS_PER_MODEL="2"),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for _ in range(400):
                if pids.exists() and len(pids.read_text().split()) >= 3:
                    break
                TM.sleep(0.05)
            p.send_signal(S.SIGTERM)
            out, err = p.communicate(timeout=60)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("stopped by a signal", err)
            for x in pids.read_text().split():
                self.assertFalse(alive(int(x)))
            st = {json.loads(f.read_text())["status"] for f in (d / "results").glob("acc_*/provenance.json")}
            self.assertEqual(st, {"failed"})


class TestAuditSelectionAndClient(unittest.TestCase):
    """MAJOR 4 (best / NO_B5A), 7 (FIFO limiter, slots released during backoff, read-timeout retries capped), 6
    (parallel-aware estimate), MINOR (GPU list, top:K, stopped archive seeds, empty keys)."""

    def test_best_respects_no_b5a_and_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            X = Path(d)
            baseline_tree(X, kinds=("b6",))
            write_kl(X, "final", {"b5a_s0": 0.001, "b6_s0": 0.01, "b6_s1": 0.005})   # a stale b5a_ row
            self.assertEqual(AQ.old_best(X, "final", no_b5a=True), "b6_s1")
            ev = [r["name"] for r in AQ.select(X, "final", "best", no_b5a=True) if r["status"] == "evaluate"]
            self.assertEqual(ev, ["b6_s1"])
            with self.assertRaises(SystemExit) as e:                    # without NO_B5A: b5a_s0 wins, no pick
                AQ.select(X, "final", "best")
            self.assertIn("has no picked config", str(e.exception))

    def test_minor_validations(self):
        self.assertEqual(AQ.parse_gpus(" 0, 1 ,2"), ["0", "1", "2"])
        with self.assertRaises(SystemExit):
            AQ.parse_gpus("0,0,1")
        self.assertFalse(AQ.valid_mode("top:03"))
        self.assertTrue(AQ.valid_mode("top:3"))
        import math
        self.assertTrue(math.isnan(AC.group_mean([{}], [])))
        with tempfile.TemporaryDirectory() as d:
            X = Path(d)
            baseline_tree(X, kinds=("arch",), seeds=(0, 1))
            wj(X / "arch_s0/best_gen05.json", {})                       # arch_s1: best.json only (stopped)
            rows = {r["name"]: r for r in AQ.select(X, "final", "all")}
            self.assertIn("stopped before generation 5", rows["arch_s1"]["note"])
            self.assertEqual(rows["arch_s0"]["note"], "")

    def test_stopped_arch_not_in_kind_mean(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            mk = TestAimeCompareDescriptive()
            mk.TS = {"aime24": (20, 2)}
            mk.make(d, {"q0": .5, "n1": .5, "arch_s0": .4, "arch_s1": .6})
            (d / "sel.tsv").write_text("arch_s0\tarch\t0.1\tevaluate\tx\t-\narch_s1\tarch\t0.2\tevaluate\tx\t"
                                       "stopped before generation 5 (picked from best.json; not in the kind mean)\n")
            r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/aime_compare.py"), "--tasks",
                                "aime24", "--boot", "20", "--desc-boot", "20", "--ref", f"q0={d / 'q0'}",
                                f"n1={d / 'n1'}", "--descriptive", f"arch_s0={d / 'arch_s0'}",
                                f"arch_s1={d / 'arch_s1'}", "--desc-method", "n1", "--desc-status",
                                str(d / "sel.tsv")], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("arch (mean of 1)", r.stdout)
            self.assertIn("(arch_s1: stopped before generation 5", r.stdout)

    def test_estimate_parallel_measurement(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for t, units in (("aime24", 30), ("math500", 500)):
                AQ.write_json_atomic(d / "acc_q0/summary.json", {
                    **(AQ.read_json(d / "acc_q0/summary.json") or {}),
                    t: {"generation_seconds": 3600.0, "n_units": units, "decoding": {"n": 1},
                        "usage": {"tasks_parallel": True, "parallel_wall_seconds": 3600.0, "completion_tokens": 1000,
                                  "requests_fresh": units, "requests_cached": 0}}})
            wj(d / "acc_q0/layout.json", {"n_gpus": 2})
            r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "estimate",
                                "--results", str(d), "--refs", "q0", "--tasks", "aime24:1 math500:1", "--gpus",
                                "0,1", "--per-model", "2", "--models", "1", "--extra", str(d), "--modes", "none",
                                "--startup-s", "0"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            row = next(x for x in r.stdout.splitlines() if x.strip().startswith("none"))
            # wall 1 h on 2 GPUs (not 2 x 1 h: the tasks overlapped): new layout on the same 2 GPUs = 1 h
            self.assertAlmostEqual(float(row.split()[3]), 1.0, places=2)
            self.assertIn("measured on 2 GPU(s) (layout.json)", r.stdout)

    def test_limiter_fifo(self):
        sys.path.insert(0, str(REPO / "eval"))
        try:
            from evallib.client import SeqLimiter
        except ImportError:
            self.skipTest("httpx not installed")
        import asyncio
        order = []

        async def main():
            lim = SeqLimiter(10)
            await lim.acquire(8)

            async def want(w, tag):
                g = await lim.acquire(w)
                order.append(tag)
                await asyncio.sleep(0.01)
                await lim.release(g)
            big = asyncio.ensure_future(want(10, "big"))
            await asyncio.sleep(0)
            small = asyncio.ensure_future(want(1, "small"))      # fits now (8 + 1 <= 10) but must not overtake
            await asyncio.sleep(0.02)
            self.assertEqual(order, [])
            await lim.release(8)
            await asyncio.gather(big, small)
        asyncio.run(main())
        self.assertEqual(order, ["big", "small"])

    def test_retry_releases_slots_and_timeout_cap(self):
        sys.path.insert(0, str(REPO / "eval"))
        try:
            import httpx
            from evallib.client import ChatClient, SeqLimiter
        except ImportError:
            self.skipTest("httpx not installed")
        import asyncio
        calls = []

        def handler(req):
            body = json.loads(req.content)
            tag = body["messages"][0]["content"]
            calls.append(tag)
            if tag == "A" and calls.count("A") == 1:
                return httpx.Response(503, text="busy")
            if tag == "T":
                raise httpx.ReadTimeout("slow", request=req)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        async def main():
            c = ChatClient("http://x/v1", concurrency=1, retries=6, use_cache=False, max_inflight_seqs=4,
                           timeout_retries=1)
            c.sem, c.seqs = asyncio.Semaphore(1), SeqLimiter(4)
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as cl:
                pa = {"model": "m", "messages": [{"role": "user", "content": "A"}], "n": 4}
                pb = {"model": "m", "messages": [{"role": "user", "content": "B"}], "n": 4}
                ra, rb = await asyncio.gather(c.chat(cl, pa), c.chat(cl, pb))
                self.assertNotIn("_error", ra)
                self.assertNotIn("_error", rb)
                pt = {"model": "m", "messages": [{"role": "user", "content": "T"}], "n": 1}
                rt = await c.chat(cl, pt)
                self.assertIn("ReadTimeout", rt["_error"])
        asyncio.run(main())
        self.assertEqual(calls[:3], ["A", "B", "A"])         # B ran while A slept between its attempts
        self.assertEqual(calls.count("T"), 2)                 # 1 + timeout_retries, not 1 + retries


class TestAuditNoiseAndSelectionFile(ShellBase):
    """MAJOR 5: the noise steps pass a config hash (owner-tagged cache)."""

    def test_noise_passes_config_hash(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, log, elog, env = self.fake(d)
            (R / "extra").mkdir(parents=True, exist_ok=True)
            ev = Path(env["EVAL_TASKS"])
            ev.write_text(ev.read_text().replace('echo "$2 $1"', 'echo "$2 $1 ${ACC_CONFIG_HASH:-NONE}"', 1))
            r = self.sh("run_accuracy.sh", env, "noise")
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = elog.read_text().splitlines()
            self.assertTrue(lines[0].startswith("bf16 /fake/bf16 bf16_"))
            self.assertEqual(lines[1], "q0 /fake/q0 q0hash000000".replace("/fake/q0", str(R / "baseline/q0/model")))


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------------- audit round 2 (2026-12-12)
PORT_EVAL = r"""#!/usr/bin/env bash
# fake eval_tasks.sh whose server leaves its HTTP port bound by a process OUTSIDE the job's process group (detached)
D="$ACC_RESULTS/acc_$2"; mkdir -p "$D"
s=""; for t in $TASKS; do s="$s\"${t%%:*}\": {\"decoding\": {\"n\": ${t##*:}}, \"n_generation_errors\": 0}, "; : > "$D/${t%%:*}.jsonl"; done
printf '{%s}' "${s%, }" > "$D/summary.json"
echo "start $2" >> __LOG__
__PY__ -I -c "
import os, socket, subprocess, sys
subprocess.Popen([sys.executable, '-I', '-c', 'import socket,time; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((\"127.0.0.1\", $4)); s.listen(1); open(\"__PIDS__\", \"a\").write(str(__import__(\"os\").getpid()) + chr(10)); time.sleep(20)'], start_new_session=True)
"
sleep "${FAKE_SLEEP:-0.5}"
"""


def free_port_base(n: int = 4) -> int:
    import socket
    for base in range(20000, 60000, 97):
        ok = True
        for i in range(n):
            with socket.socket() as so:
                try:
                    so.bind(("127.0.0.1", base + i))
                except OSError:
                    ok = False
                    break
        if ok:
            return base
    raise RuntimeError("no free port range")


def qargs(d: Path, ev: Path, **kw):
    import argparse
    a = dict(jobs=str(d / "jobs.tsv"), results=str(d / "results"), tasks=QTASKS, gpus="0,1", per_model=1,
             eval_cmd=str(ev), version="registered", port_base=free_port_base(), rpc_base=free_port_base() + 50,
             widen=0, stagger=0.0, poll=0.05, kill_grace=2.0, release_timeout=1.0)
    a.update(kw)
    return argparse.Namespace(**a)


class TestAudit2Queue(unittest.TestCase):
    """Audit round 2: BLOCKER 1 (port quarantine emptied free_ports -> IndexError, running servers orphaned), MAJOR 2
    (zombies counted alive), MAJOR 3 (eval_tasks.sh stop_server: 60 s on a zombie leader, stale PIDs), MAJOR 4
    (kill_all waited for the release of every job), MINOR busy_gpus with UUIDs."""

    def write(self, d: Path, body: str, name: str) -> Path:
        f = d / name
        f.write_text(body)
        f.chmod(0o755)
        return f

    def kill_pids(self, f: Path):
        if f.exists():
            for x in f.read_text().split():
                try:
                    os.kill(int(x), 9)
                except OSError:
                    pass

    def test_port_not_released_halts_without_crash(self):
        """1 GPU, 1 per model: the port of m0 stays bound (by a detached process) -> old code: free_ports empty,
        IndexError at the next launch; now: halt, m1 not started, exit 1, clear message."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            log, pids = d / "q.log", d / "pids"
            ev = self.write(d, PORT_EVAL.replace("__LOG__", str(log)).replace("__PY__", sys.executable)
                            .replace("__PIDS__", str(pids)), "ev.sh")
            (d / "jobs.tsv").write_text("m0\t/x\th0\nm1\t/x\th1\n")
            base = free_port_base()
            try:
                r = subprocess.run([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "run", "--jobs",
                                    str(d / "jobs.tsv"), "--results", str(d / "results"), "--tasks", QTASKS, "--gpus",
                                    "0", "--per-model", "1", "--eval-cmd", str(ev), "--stagger", "0", "--poll", "0.05",
                                    "--kill-grace", "1", "--release-timeout", "0.5", "--port-base", str(base),
                                    "--rpc-base", str(base + 50)],
                                   capture_output=True, text=True, timeout=60, env=dict(os.environ, NO_GPU_CHECK="1"))
            finally:
                self.kill_pids(pids)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertIn(f"port {base} / {base + 50} still bound", r.stdout)
            self.assertIn("Not started: m1", r.stdout)
            self.assertEqual(log.read_text().split(), ["start", "m0"])

    def test_error_in_run_kills_running_jobs(self):
        """Any exception inside Queue.run(): the running jobs' process groups are ended before it propagates."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pids = d / "pids"
            ev = self.write(d, LINGER_EVAL.replace("__PIDS__", str(pids)), "ev.sh")
            (d / "jobs.tsv").write_text("m0\t/x\th0\nm1\t/x\th1\n")
            with mock.patch.dict(os.environ, {"NO_GPU_CHECK": "1"}):
                q = AQ.Queue(qargs(d, ev))
            real, calls = q.launch, []

            def launch(job, width, widened):
                calls.append(job[0])
                if len(calls) == 2:
                    import time as TM
                    for _ in range(200):                       # m0's background process has started
                        if pids.exists() and pids.read_text().strip():
                            break
                        TM.sleep(0.05)
                    raise RuntimeError("boom")
                real(job, width, widened)
            q.launch = launch
            with mock.patch.dict(os.environ, {"FAKE_SLEEP": "30", "NO_GPU_CHECK": "1"}), redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    q.run()
            self.assertEqual(q.running, {})
            for p in [int(x) for x in pids.read_text().split()]:
                self.assertFalse(alive(p), "a running job's process survived a queue error")
            pv = json.loads((d / "results/acc_m0/provenance.json").read_text())
            self.assertEqual(pv["status"], "failed")

    def test_launch_never_pops_an_empty_port_list(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with mock.patch.dict(os.environ, {"NO_GPU_CHECK": "1"}):
                q = AQ.Queue(qargs(d, d / "none"))
            q.free_ports = []
            self.assertFalse(q.can_launch(1))
            with self.assertRaises(RuntimeError):
                q.launch(("m0", "/x", "h0"), 1, False)

    def test_zombie_group_counts_as_dead(self):
        import time as TM
        p = subprocess.Popen(["true"], start_new_session=True)        # never waited for: stays a zombie
        try:
            for _ in range(100):
                st = subprocess.run(["ps", "-o", "stat=", "-p", str(p.pid)], capture_output=True, text=True).stdout
                if st.strip().startswith("Z"):
                    break
                TM.sleep(0.05)
            self.assertTrue(st.strip().startswith("Z"), st)
            self.assertFalse(AQ.group_alive(p.pid))                    # killpg(pgid, 0) alone says alive
            t0 = TM.time()
            self.assertTrue(AQ.reap_group(p.pid, 60))
            self.assertLess(TM.time() - t0, 5)
        finally:
            p.wait()
        q = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            self.assertTrue(AQ.group_alive(q.pid))
            self.assertTrue(AQ.reap_group(q.pid, 5, q))
            self.assertFalse(AQ.group_alive(q.pid, q))
        finally:
            q.kill()
            q.wait()

    def test_signal_does_not_wait_for_release(self):
        """m0 ends but its GPUs stay busy (release would wait 600 s); a SIGTERM then stops the queue at once: the
        release wait breaks off, m1 is killed, no per-job 600 s wait (old: release() inside kill_all, sequential)."""
        import signal as S
        import time as TM
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            busy = d / "busy"
            busy.write_text("0\n1\n2\n3\n")                            # every GPU busy all the time
            smi = self.write(d, FAKE_SMI.replace("__BUSY__", str(busy)), "nvidia-smi")
            log = d / "q.log"
            ev = self.write(d, QUEUE_EVAL.replace("__LOG__", str(log)).replace("__PY__", sys.executable), "ev.sh")
            ev.write_text(ev.read_text().replace('sleep "${FAKE_SLEEP:-0.4}"',
                                                 'if [ "$2" = m0 ]; then sleep 0.2; else sleep 60; fi', 1))
            (d / "jobs.tsv").write_text("m0\t/x\th0\nm1\t/x\th1\n")
            p = subprocess.Popen([sys.executable, "-I", str(REPO / "edit_code/extra/acc_queue.py"), "run", "--jobs",
                                  str(d / "jobs.tsv"), "--results", str(d / "results"), "--tasks", QTASKS, "--gpus",
                                  "0,1,2,3", "--per-model", "2", "--eval-cmd", str(ev), "--widen", "0", "--stagger",
                                  "0", "--poll", "0.05", "--kill-grace", "1", "--release-timeout", "600"],
                                 env=dict(os.environ, ACC_NVIDIA_SMI=str(smi), NO_GPU_CHECK="0"),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for _ in range(200):
                if log.exists() and "end m0" in log.read_text():
                    break
                TM.sleep(0.05)
            TM.sleep(1.0)                                              # m0's release is now waiting
            t0 = TM.time()
            p.send_signal(S.SIGTERM)
            out, err = p.communicate(timeout=60)
            self.assertEqual(p.returncode, 130, out + err)
            self.assertLess(TM.time() - t0, 15)
            self.assertIn("m1: stopped (signal SIGTERM)", out)
            self.assertEqual(json.loads((d / "results/acc_m1/provenance.json").read_text())["status"], "failed")

    def test_busy_gpus_by_uuid(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            busy = d / "busy"
            busy.write_text("3\n")
            smi = self.write(d, FAKE_SMI.replace("__BUSY__", str(busy)), "nvidia-smi")
            self.assertEqual(AQ.busy_gpus(["2", "3"], str(smi)), ["3"])
            self.assertEqual(AQ.busy_gpus(["GPU-2", "GPU-3"], str(smi)), ["GPU-3"])


FAKE_VPY = r"""#!/usr/bin/env bash
# fake vLLM python: `-I -c ...` (server_args) prints nothing; `-m vllm... serve` = a server with two workers
if [ "$1" = "-I" ]; then exit 0; fi
D="$(dirname "$0")"
sleep 300 & echo $! >> "$D/workers"                                   # honours TERM
if [ "${FAKE_STUBBORN:-0}" = 1 ]; then (trap '' TERM; exec sleep 300) & echo $! >> "$D/workers"; fi
echo $$ > "$D/leader"
touch "$D/ready"
trap 'exit 0' TERM
sleep 300 & wait
"""
FAKE_CURL = r"""#!/usr/bin/env bash
D="$(dirname "$0")"
[ -f "$D/ready" ] || exit 7
echo '{"data": [{"id": "m0"}]}'
"""
FAKE_EPY = r"""#!/usr/bin/env bash
for x in "$@"; do case "$x" in *run_eval.py) sleep 1; exit 0 ;; esac; done
exec __PY__ "$@"
"""


class TestAudit2EvalTasksStop(unittest.TestCase):
    """MAJOR 3: eval_tasks.sh's stop_server ends the leader and its workers (TERM first, KILL after the grace), does
    not sit out the 60 s grace on a zombie leader, and only signals PIDs still alive in its own process group."""

    def run_eval_tasks(self, d: Path, env: dict) -> tuple:
        import time as TM
        b = d / "bin"
        b.mkdir()
        for n, body in (("vpy", FAKE_VPY), ("curl", FAKE_CURL), ("epy", FAKE_EPY.replace("__PY__", sys.executable))):
            (b / n).write_text(body)
            (b / n).chmod(0o755)
        e = dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", RSI_VLLM_PYTHON=str(b / "vpy"),
                 RSI_EVAL_PYTHON=str(b / "epy"), ACC_RESULTS=str(d / "results"), TASKS="aime24:1", **env)
        t0 = TM.time()
        # the ready loop polls every 10 s: the first curl (port check) fails, the server is ready before the next
        r = subprocess.run(["bash", str(REPO / "edit_code/extra/eval_tasks.sh"), "/models/m0", "m0", "0", "18123"],
                           capture_output=True, text=True, env=e, timeout=120, start_new_session=True)
        return r, TM.time() - t0, b

    def check_gone(self, b: Path):
        ps = [int(x) for x in ((b / "workers").read_text().split() + (b / "leader").read_text().split())]
        self.assertGreaterEqual(len(ps), 2)
        for p in ps:
            self.assertFalse(alive(p), f"server process {p} still alive")

    def test_stop_is_fast_and_complete(self):
        with tempfile.TemporaryDirectory() as d:
            r, dt, b = self.run_eval_tasks(Path(d), {})
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.check_gone(b)
            self.assertLess(dt, 40, "stop_server sat out the 60 s grace")        # 10 s ready poll + 1 s eval

    def test_stubborn_worker_killed_after_grace(self):
        with tempfile.TemporaryDirectory() as d:
            r, dt, b = self.run_eval_tasks(Path(d), {"FAKE_STUBBORN": "1", "ACC_STOP_GRACE": "2"})
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.check_gone(b)
            self.assertLess(dt, 40)

    def test_stale_pid_outside_the_group_not_signalled(self):
        """live_own(): a PID of another process group (a reused PID) is never returned, a zombie neither."""
        other = subprocess.Popen(["sleep", "30"], start_new_session=True)
        z = subprocess.Popen(["true"])
        try:
            import time as TM
            TM.sleep(0.3)
            src = (REPO / "edit_code/extra/eval_tasks.sh").read_text()
            fn = src[src.index("live_own() {"):src.index("stop_server() {")]
            mine = subprocess.Popen(["sleep", "30"])
            script = fn + f'MYPG="$(ps -o pgid= -p $$ | tr -d " ")"; live_own {other.pid} {z.pid} {mine.pid} 999999\n'
            r = subprocess.run(["bash", "-c", "set -euo pipefail\n" + script], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.split(), [str(mine.pid)])
            mine.kill()
            mine.wait()
        finally:
            other.kill()
            other.wait()
            z.wait()


class TestAudit2AllowFailedShell(ShellBase):
    """MINOR 6: ACC_ALLOW_FAILED=1 is the documented last resort: the table is made with --allow-failed-generations
    only when generation errors are the sole defect left; without it the step stops; a missing result still stops."""
    base = TestAccuracyBaselinesShell.base

    def test_allow_failed(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, X, log, elog, env = self.base(d)
            ev = Path(env["EVAL_TASKS"])
            ev.write_text(ev.read_text().replace('\\"n_generation_errors\\": 0', '\\"n_generation_errors\\": $E')
                          .replace('D="$ACC_RESULTS', 'E=0; [ "$2" = n1 ] && E=2; [ "$2" = "${FAKE_NOSUM:-}" ] && exit 3\n'
                                   'D="$ACC_RESULTS', 1) + '[ "$E" = 0 ] || exit 3\n')
            env = dict(env, ACC_BASELINES="none", ACC_N="1")
            r = self.sh("run_accuracy.sh", env, "final")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("did not finish every model", r.stderr)
            self.assertFalse([c for c in log.read_text().splitlines() if "aime_compare.py" in c])
            r = self.sh("run_accuracy.sh", dict(env, ACC_ALLOW_FAILED="1"), "final")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("WARNING ACC_ALLOW_FAILED=1", r.stdout + r.stderr)
            cmp_ = [c for c in log.read_text().splitlines() if "aime_compare.py" in c][-1]
            self.assertIn("--allow-failed-generations", cmp_)
            # another model without any result: ACC_ALLOW_FAILED does not cover it
            shutil.rmtree(d / "results/acc_b4c_best")
            r = self.sh("run_accuracy.sh", dict(env, ACC_ALLOW_FAILED="1", FAKE_NOSUM="b4c_best", ACC_N="2"), "final")
            self.assertNotEqual(r.returncode, 0, r.stdout)
            self.assertIn("b4c_best: incomplete", r.stdout + r.stderr)
