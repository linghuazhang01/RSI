"""CPU tests of the 2026-12-11 freeze-before-unblinding manifest, the selection-set proposal curves and the post hoc
archive-search role, on synthetic run directories only (no real run directory is read):

  manifest  freeze / verify round trip; verify fails (readable diff) after a candidate's config changes, a new seed
            directory appears or accuracy_tasks.txt changes; freeze refuses a dirty tree without --allow-dirty and
            refuses once report-set scoring outputs exist
  shell     run_final.sh refuses to pick or score without a matching manifest; run_fix1_round.sh STEPS=freeze writes
            one that run_final.sh accepts
  2026-12-12 (review) the content digest on a throwaway git repo (eval/run_eval.py, eval/evallib, eval/configs watched;
            staging / committing identical bytes keeps verify passing; edit_code/report_kl.py is code), the manifest
            version check, run_accuracy.sh's evaluated runs / configs, the W3 manifest and its gates (run_w3_final.sh,
            run_accuracy.sh w3, STEPS=w3freeze), run_search.sh arch without a default GPU-hour cap
  archive   final_compare without arch_s* directories is byte-identical to commit f3dd9fc (summary markdown and json,
            picks); with them, the posthoc_archive section appears and changes no criterion
  curves    per-generation candidate statistics, best-so-far vs evaluations / GPU-hours, the 'not reached' case, the
            evals fallback reader and the report-path refusal

Run:  python -m pytest -q edit_code/tests/test_freeze_curves.py
"""
from __future__ import annotations

import io
import json
import os
import random
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from edit_code.extra import final_compare as FC  # noqa: E402
from edit_code.extra import freeze_manifest as FM  # noqa: E402
from edit_code.extra import proposal_curves as PC  # noqa: E402

W4 = {"default": {"bits": 4, "group_size": 128, "quantizer": "gptq"}, "embed": "bf16", "lm_head": "bf16"}
W3 = {"default": {"bits": 3, "group_size": 64, "quantizer": "gptq"}, "embed": "bf16", "lm_head": "bf16"}
SETS = {"heldout_math": 40, "ood_code": 30, "ood_instruction_following": 30}
NAMES = {"q0": ("q0", 1.0), "n1": ("method", 0.88), "n2": ("method", 0.87), "n3": ("method", 0.86),
         "b4c_best": ("b4c", 0.966), "b1a_hawq_g128": ("blind", 1.0), "orig_gen05": ("orig", 0.89), "e4b": ("e4b", 1.0),
         **{f"{k}_s{s}": (k, 0.98) for k in ("b5a", "b6", "b5b") for s in (0, 1, 2)},
         "tpe2_s0": ("posthoc_tpe", 0.9), "tpe2_s1": ("posthoc_tpe", 0.91), "tpe2_s2": ("posthoc_tpe", 0.92)}
ARCH = {"arch_s0": ("posthoc_archive", 0.85), "arch_s1": ("posthoc_archive", 0.84)}
# 2026-12-12 (review): manifest_version 3 pins the working-tree content digest of the watched code
CLEAN_GIT = {"head": "f" * 40, "tracked_changes": [], "porcelain": [], "content_sha256": "0" * 64, "n_files": 2,
             "files": {"edit_code/a.py": "a" * 64, "eval/run_eval.py": "b" * 64}}
REF_COMMIT = "f3dd9fc"


def wj(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def make_scores(run: Path, names: dict, seed: int = 0) -> None:
    """Synthetic final scores (per set and repeat a scores.json with per-trace records), as test_fix1_round.py."""
    for s, n in SETS.items():
        wj(run / "report_sets" / s / "traces.json", {"items": [{"ds": s, "id": i} for i in range(n)]})
    base = {s: [0.003 * (0.5 + random.Random(f"b{s}{i}").random()) for i in range(n)] for s, n in SETS.items()}
    wj(run / "extra/configs/final_index.json", [{"name": k, "role": v[0], "src": "-"} for k, v in names.items()])
    for s, n in SETS.items():
        for r in (1, 2, 3):
            rows = []
            for cid, (_, f) in names.items():
                rng = random.Random(f"{seed}:{cid}:{s}:{r}")
                recs = [{"ds": s, "id": i, "kl": base[s][i] * f * (1 + 0.01 * (rng.random() - 0.5))} for i in range(n)]
                p = run / f"extra/final_{s}_r{r}/evals/{cid}/kl.jsonl"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("\n".join(json.dumps(x) for x in recs))
                rows.append({"cid": cid, "kl": sum(x["kl"] for x in recs) / len(recs), "records": str(p)})
            wj(run / f"extra/final_{s}_r{r}/scores.json", {"rows": rows})


def summ(mod, run: Path) -> tuple[str, bytes]:
    with redirect_stdout(io.StringIO()):
        md = mod.summary(run)
    return md, (run / "extra/final_summary.json").read_bytes()


def reference_module():
    """final_compare.py as of commit f3dd9fc (before the posthoc_archive role), loaded under its real path."""
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{REF_COMMIT}:edit_code/extra/final_compare.py"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    m = types.ModuleType("final_compare_ref")
    m.__file__ = str(REPO / "edit_code/extra/final_compare.py")
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


# --------------------------------------------------------------------------------------------------------- archive
class TestPosthocArchive(unittest.TestCase):
    def test_byte_identical_without_arch_dirs(self):
        ref = reference_module()
        if ref is None:
            self.skipTest(f"git show {REF_COMMIT} unavailable")
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "R"
            make_scores(run, NAMES)
            md_new, js_new = summ(FC, run)
            md_ref, js_ref = summ(ref, run)
            self.assertEqual(md_new, md_ref)
            self.assertEqual(js_new, js_ref)
            # picks: same list and the same printed lines
            X = run / "extra"
            wj(run / "baseline/q0/record.json", {"config": W4})
            wj(Path(d) / "N1/gen_05/incumbent.json", {"config": W3})
            wj(X / "configs/blind/b4c_best.json", W4)
            wj(X / "b6_s0/best_gen05.json", {"config": W3})
            wj(X / "tpe2_s0/best_gen05.json", {"config": W3})
            wj(X / "tpe2_s1/best.json", {"config": W3})
            outs = []
            for mod in (FC, ref):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    ps = mod.picks(run, [f"n1={Path(d) / 'N1'}"], None, None, no_b5a=True)
                outs.append((json.dumps(ps), buf.getvalue()))
            self.assertEqual(outs[0], outs[1])

    def test_section_with_arch_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "A", Path(d) / "B"
            make_scores(a, NAMES)
            make_scores(b, {**NAMES, **ARCH})
            for s, gh in ((0, 50.5), (1, 61.0)):
                wj(b / f"extra/arch_s{s}/search.json", {"trajectory": [{"gen": 0, "gpu_hours": 0.0},
                                                                       {"gen": 5, "gpu_hours": gh}]})
            md0, j0 = summ(FC, a)
            md1, j1 = summ(FC, b)
            r0, r1 = json.loads(j0), json.loads(j1)
            for k in ("status", "criteria", "s1_rows", "posthoc_tpe", "s3"):
                self.assertEqual(json.dumps(r0[k]), json.dumps(r1[k]), k)
            self.assertNotIn("archive", md0)
            self.assertIn("## Post hoc: archive-evolution search (descriptive; not part of any pre-registered "
                          "criterion)", md1)
            self.assertIn("after the method's results had been seen", md1)
            self.assertIn("arch_s2: not run", md1)
            pa = r1["posthoc_archive"]
            self.assertEqual(pa["not_run"], ["arch_s2"])
            self.assertEqual(pa["seed_mean"]["seeds"], ["arch_s0", "arch_s1"])
            self.assertEqual(set(pa["method_vs_seed_mean"]), {"n1", "n2", "n3"})
            self.assertGreater(pa["method_vs_seed_mean"]["n1"][1], 0)          # N (0.88) above arch (~0.845)
            self.assertLess(pa["seeds"]["arch_s0"]["vs_q0"][2], 0)
            self.assertLess(pa["seeds"]["arch_s1"]["vs_b4c_best"][2], 0)
            self.assertEqual(pa["seeds"]["arch_s0"]["gpu_hours_gen05"], 50.5)
            self.assertIsNone(pa["seeds"]["arch_s0"]["gpu_hour_ratio_vs_method_mean"])   # method hours unmeasured
            self.assertIn("50.50 GPU-h charged after generation 5", md1)
            self.assertIn("not measured here", md1)

    def test_picks_role(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "R"
            X = run / "extra"
            wj(X / "arch_s0/best_gen05.json", {"config": W3})
            wj(X / "arch_s1/best.json", {"config": W4, "gen": 4})             # stopped before generation 5
            wj(X / "arch_s2/best_gen03.json", {"config": W3, "gen": 3})       # crashed / running: no best.json
            buf = io.StringIO()
            with redirect_stdout(buf):
                ps = {p["name"]: p for p in FC.picks(run, [], None, None)}
            self.assertEqual(ps["arch_s0"]["role"], "posthoc_archive")
            # 2026-12-11 (review): a seed that ended before generation 5 is picked from best.json, labelled
            self.assertEqual(ps["arch_s1"]["role"], "posthoc_archive")
            self.assertEqual(ps["arch_s1"]["config"], W4)
            self.assertTrue(ps["arch_s1"]["src"].endswith("arch_s1/best.json"))
            self.assertIn("arch_s1: no best_gen05.json; picked best.json (search stopped after generation 4",
                          buf.getvalue())
            self.assertNotIn("arch_s2", ps)
            self.assertIn("arch_s2: no best_gen05.json nor best.json", buf.getvalue())

    def test_section_stopped_and_crashed_seeds(self):
        """(2026-12-11, review) a seed stopped by the GPU-hour cap (picked from best.json) is labelled with its
        generation and GPU-hours and kept out of the seed mean; a seed directory without a pick is 'stopped before
        generation 5', not 'not run'; 'not run' only without a directory."""
        with tempfile.TemporaryDirectory() as d:
            b = Path(d) / "B"
            make_scores(b, {**NAMES, **ARCH})
            X = b / "extra"
            idx = json.loads((X / "configs/final_index.json").read_text())
            for e in idx:
                if e["name"] == "arch_s0":
                    e["src"] = str(X / "arch_s0/best_gen05.json")
                if e["name"] == "arch_s1":
                    e["src"] = str(X / "arch_s1/best.json")
            wj(X / "configs/final_index.json", idx)
            wj(X / "arch_s0/search.json", {"trajectory": [{"gen": g, "gpu_hours": 10.0 * g} for g in range(1, 6)]})
            wj(X / "arch_s1/search.json", {"trajectory": [{"gen": g, "gpu_hours": 12.5 * g} for g in range(1, 5)]})
            wj(X / "arch_s1/best.json", {"config": W3, "gen": 4})
            wj(X / "arch_s2/search.json", {"trajectory": [{"gen": 1, "gpu_hours": 9.0}, {"gen": 2, "gpu_hours": 18.0}]})
            md, js = summ(FC, b)
            pa = json.loads(js)["posthoc_archive"]
            self.assertEqual(pa["not_run"], [])
            self.assertEqual(pa["not_picked"], {"arch_s2": 2})
            self.assertIn("arch_s2: stopped before generation 5 without best_gen05.json or best.json", md)
            self.assertIn("last generation in search.json: 2", md)
            self.assertNotIn("not run", md)
            self.assertEqual(pa["stopped"], {"arch_s1": 4})
            self.assertEqual(pa["seeds"]["arch_s1"]["stopped_after_gen"], 4)
            self.assertEqual(pa["seeds"]["arch_s1"]["gpu_hours_at_stop"], 50.0)
            self.assertIsNone(pa["seeds"]["arch_s1"]["gpu_hours_gen05"])
            self.assertIn("arch_s1: heldout_math KL", md)
            self.assertIn("search stopped after generation 4, before generation 5", md)
            self.assertIn("50.00 GPU-h charged after generation 4", md)
            self.assertEqual(pa["seeds"]["arch_s0"]["gpu_hours_gen05"], 50.0)
            self.assertEqual(pa["seed_mean"]["seeds"], ["arch_s0"])          # the stopped seed is not in the mean
            self.assertIn("40 evaluations", md)
            self.assertNotIn("41", md.split("## Post hoc: archive")[1])


    def test_section_when_every_seed_crashed(self):
        """(2026-12-12, review) arch_s* directories exist but none is pickable: the section is printed and says so;
        the criteria are unchanged. Without a --pause the GPU-hour line says manual stops are counted."""
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "A", Path(d) / "B"
            make_scores(a, NAMES)
            make_scores(b, NAMES)
            wj(b / "extra/arch_s0/search.json", {"trajectory": [{"gen": 1, "gpu_hours": 9.0}]})
            md0, j0 = summ(FC, a)
            md1, j1 = summ(FC, b)
            r0, r1 = json.loads(j0), json.loads(j1)
            for k in ("status", "criteria", "s1_rows", "posthoc_tpe", "s3"):
                self.assertEqual(json.dumps(r0[k]), json.dumps(r1[k]), k)
            self.assertIn("## Post hoc: archive-evolution search", md1)
            self.assertIn("all seeds crashed or still running", md1)
            self.assertEqual(r1["posthoc_archive"]["not_picked"], {"arch_s0": 1})
            self.assertEqual(r1["posthoc_archive"]["not_run"], ["arch_s1", "arch_s2"])
            self.assertIn("No --pause interval given", md1)
            with redirect_stdout(io.StringIO()):
                md2 = FC.summary(b, pauses=[(0.0, 1.0)])
            self.assertIn("Pauses not counted: 1 interval(s)", md2)


# -------------------------------------------------------------------------------------------------------- manifest
def fake_run(d: Path) -> tuple[Path, list[str]]:
    run = d / "R"
    X = run / "extra"
    wj(run / "baseline/q0/record.json", {"config": W4})
    mr = []
    for k in (1, 2, 3):
        wj(d / f"N{k}/gen_05/incumbent.json", {"config": dict(W3, note=f"n{k}")})
        mr.append(f"n{k}={d / f'N{k}'}")
    wj(X / "configs/blind/b4c_best.json", W4)
    for s in (0, 1, 2):
        wj(X / f"b6_s{s}/best_gen05.json", {"config": dict(W3, note=f"b6 {s}")})
    wj(X / "tpe2_s0/best_gen05.json", {"config": dict(W3, note="tpe2 0")})
    wj(X / "accuracy_margins.json", {"margins": {"aime": 0.05}})
    (X / "accuracy_tasks.txt").write_text("aime24:32 aime25:32 math500:4\n")
    return run, mr


FAKE_BASELINES = {"b6_s0": dict(W3, note="b6 0"), "b6_s1": dict(W3, note="b6 1"), "b6_s2": dict(W3, note="b6 2"),
                  "tpe2_s0": dict(W3, note="tpe2 0")}


def acc_ready(run: Path, kls: dict | None = None, reps=(1, 2, 3), prefix="final_fix1") -> list[str]:
    """(2026-12-12, audit) the state run_accuracy.sh final sees after run_final.sh on fake_run: the picked configs of
    B4(c) and every baseline candidate, heldout_math scores of every repeat; returns the --acc-configs arguments of
    ACC_BASELINES=all (with --no-b5a, as fake_run is frozen)."""
    X = run / "extra"
    wj(X / f"configs/{prefix}/b4c_best.json", W4)
    for n, c in FAKE_BASELINES.items():
        wj(X / f"configs/{prefix}/{n}.json", c)
    kls = kls or {"b6_s0": 0.03, "b6_s1": 0.01, "b6_s2": 0.02, "tpe2_s0": 0.015}
    for r in reps:
        wj(X / f"{prefix}_heldout_math_r{r}/scores.json", {"rows": [{"cid": k, "kl": v} for k, v in kls.items()]})
    return ["--no-b5a", "--acc-configs", f"b4c_best={X / f'configs/{prefix}/b4c_best.json'}",
            *[f"{n}={X / f'configs/{prefix}/{n}.json'}" for n in FAKE_BASELINES]]


class TestManifest(unittest.TestCase):
    def call(self, *args) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), mock.patch.object(FM, "git_state", lambda: dict(CLEAN_GIT)):
            try:
                rc = FM.main(list(args))
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 2
                err.write(str(e.code))
        return rc, out.getvalue(), err.getvalue()

    def args(self, run, mr, *extra):
        return ["--run-dir", str(run), "--method-runs", *mr, "--tag", "fix1", "--no-b5a", "--acc-n", "1", *extra]

    def test_round_trip_and_changes(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run, mr = fake_run(d)
            rc, out, err = self.call("freeze", *self.args(run, mr, "--utc", "2026-12-11T08:00:00Z"))
            self.assertEqual(rc, 0, err)
            man = json.loads((run / "extra/freeze_fix1.json").read_text())
            self.assertEqual(man["frozen_at_utc"], "2026-12-11T08:00:00Z")
            self.assertEqual(man["version"], {"VER": "fix1", "NO_B5A": True})
            self.assertEqual(man["candidates"]["n1"]["role"], "method")
            from edit_code.common import config_hash
            self.assertEqual(man["candidates"]["n1"]["config_hash"], config_hash(dict(W3, note="n1")))
            self.assertIn("arch_s0", man["absent_names"])
            self.assertIn("e4b", man["absent_names"])
            self.assertNotIn("b5a_s0", man["absent_names"])                   # --no-b5a: not expected
            self.assertIn("posthoc_archive", man["absent_roles"])
            self.assertEqual(man["accuracy"]["tasks_used"], "aime24:32 aime25:32 math500:4")
            self.assertEqual(man["accuracy"]["acc_n"], "1")
            self.assertEqual(man["prereg"]["delta"], 0.03)
            self.assertEqual(man["prereg"]["paper_a_json_sha256"], FM.sha256_file(FM.PREREG))
            self.assertEqual(man["git_head"], "f" * 40)                      # informational (2026-12-11, review)
            self.assertNotIn("head", man["code"])
            self.assertEqual(man["manifest_version"], FM.MANIFEST_VERSION)
            self.assertEqual(man["code"], {k: CLEAN_GIT[k] for k in ("content_sha256", "n_files", "files")})
            self.assertEqual(man["scoring"], {"repeats": 3})
            self.assertFalse(man["no_accuracy"])
            rc, out, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 0, err)
            self.assertIn("matches", out)
            # a candidate's config changes
            wj(d / "N2/gen_05/incumbent.json", {"config": dict(W4, note="changed")})
            rc, out, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 1)
            self.assertIn("candidates.n2.config_hash", err)
            self.assertIn("Nothing was scored", err)
            wj(d / "N2/gen_05/incumbent.json", {"config": dict(W3, note="n2")})
            self.assertEqual(self.call("verify", *self.args(run, mr))[0], 0)
            # a new seed directory appears
            wj(run / "extra/arch_s0/best_gen05.json", {"config": W3})
            rc, out, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 1)
            self.assertIn("+ candidates.arch_s0", err)
            self.assertIn("absent_names", err)
            (run / "extra/arch_s0/best_gen05.json").unlink()
            # the accuracy counts change; ACC_N changes; other arguments
            (run / "extra/accuracy_tasks.txt").write_text("aime24:16\n")
            rc, _, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 1)
            self.assertIn("accuracy.tasks_used", err)
            (run / "extra/accuracy_tasks.txt").write_text("aime24:32 aime25:32 math500:4\n")
            rc, _, err = self.call("verify", "--run-dir", str(run), "--method-runs", *mr, "--tag", "fix1",
                                   "--no-b5a", "--acc-n", "1 2 3")
            self.assertEqual(rc, 1)
            self.assertIn("accuracy.acc_n", err)
            rc, _, err = self.call("verify", "--run-dir", str(run), "--method-runs", *mr[:2], "--tag", "fix1",
                                   "--no-b5a")
            self.assertEqual(rc, 1)
            self.assertIn("inputs.method_runs", err)
            # the code changes: a watched file's bytes fail (readable per file); another HEAD or other (informational)
            # tracked changes with the same content pass (2026-12-12, review)
            files = dict(CLEAN_GIT["files"], **{"eval/run_eval.py": "c" * 64})
            with mock.patch.object(FM, "git_state", lambda: dict(CLEAN_GIT, files=files, content_sha256="1" * 64)):
                with redirect_stderr(io.StringIO()) as e2, redirect_stdout(io.StringIO()):
                    self.assertEqual(FM.main(["verify", *self.args(run, mr)]), 1)
            self.assertIn("code.files.eval/run_eval.py", e2.getvalue())
            self.assertIn("code.content_sha256", e2.getvalue())
            with mock.patch.object(FM, "git_state", lambda: dict(CLEAN_GIT, head="e" * 40,
                                                                 tracked_changes=["M  edit_code/a.py"])):
                with redirect_stderr(io.StringIO()) as e2, redirect_stdout(io.StringIO()):
                    self.assertEqual(FM.main(["verify", *self.args(run, mr)]), 0, e2.getvalue())

    def test_repeats_pinned(self):
        """(2026-12-11, review) REPEATS is pinned: another --repeats fails, and so does a report-set directory of a
        repeat above the frozen count (load_scores would average it in)."""
        with tempfile.TemporaryDirectory() as d:
            run, mr = fake_run(Path(d))
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--utc", "2026-12-11T08:00:00Z"))[0], 0)
            rc, _, err = self.call("verify", *self.args(run, mr, "--repeats", "5"))
            self.assertEqual(rc, 1)
            self.assertIn("scoring.repeats", err)
            for r in (1, 2, 3):
                (run / f"extra/final_fix1_heldout_math_r{r}").mkdir(parents=True)
            self.assertEqual(self.call("verify", *self.args(run, mr))[0], 0)
            (run / "extra/final_fix1_heldout_math_r4").mkdir(parents=True)
            rc, _, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 1)
            self.assertIn("repeat 4 outside the frozen 1..3 repeats", err)

    def test_accuracy_inputs_required_and_accuracy_step(self):
        """(2026-12-11, review) freeze refuses without accuracy_tasks.txt / accuracy_margins.json unless --no-accuracy;
        verify --accuracy-step reads the inputs from the manifest, checks ACC_N / counts / margins, and refuses a
        manifest frozen without the accuracy inputs."""
        with tempfile.TemporaryDirectory() as d:
            run, mr = fake_run(Path(d))
            X = run / "extra"
            (X / "accuracy_tasks.txt").unlink()
            rc, _, err = self.call("freeze", *self.args(run, mr))
            self.assertNotEqual(rc, 0)
            self.assertIn("accuracy_tasks.txt", err)
            self.assertIn("--no-accuracy", err)
            self.assertFalse((X / "freeze_fix1.json").exists())
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--no-accuracy"))[0], 0)
            self.assertTrue(json.loads((X / "freeze_fix1.json").read_text())["no_accuracy"])
            self.assertEqual(self.call("verify", *self.args(run, mr))[0], 0)       # run_final.sh: fine
            acc = ["verify", "--run-dir", str(run), "--tag", "fix1", "--acc-n", "1", "--accuracy-step"]
            rc, _, err = self.call(*acc)
            self.assertEqual(rc, 1)
            self.assertIn("pins no accuracy inputs", err)
            # with the accuracy inputs frozen
            (X / "accuracy_tasks.txt").write_text("aime24:32 aime25:32 math500:4\n")
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--force"))[0], 0)
            acc += acc_ready(run)                         # 2026-12-12 (audit): after run_final.sh's scoring
            rc, out, err = self.call(*acc)
            self.assertEqual(rc, 0, err)
            rc, _, err = self.call("verify", "--run-dir", str(run), "--tag", "fix1", "--acc-n", "1 2 3",
                                   "--accuracy-step", *acc_ready(run))
            self.assertEqual(rc, 1)
            self.assertIn("accuracy.acc_n", err)
            wj(X / "accuracy_margins.json", {"margins": {"aime": 0.01}})
            rc, _, err = self.call(*acc)
            self.assertEqual(rc, 1)
            self.assertIn("accuracy.margins_sha256", err)

    def test_missing_manifest_message(self):
        with tempfile.TemporaryDirectory() as d:
            run, mr = fake_run(Path(d))
            rc, _, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 1)
            self.assertIn("freeze_manifest.py freeze", err)
            self.assertIn("STEPS=freeze", err)

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            run, mr = fake_run(Path(d))
            dirty = dict(CLEAN_GIT, tracked_changes=[" M edit_code/extra/final_compare.py"])
            with mock.patch.object(FM, "git_state", lambda: dirty), redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    FM.main(["freeze", *self.args(run, mr)])
                self.assertIn("--allow-dirty", str(e.exception.code))
                self.assertEqual(FM.main(["freeze", *self.args(run, mr, "--allow-dirty")]), 0)
            man = json.loads((run / "extra/freeze_fix1.json").read_text())
            self.assertTrue(man["allow_dirty"])
            self.assertEqual(man["git_tracked_changes"], dirty["tracked_changes"])   # informational (2026-12-12)
            rc, _, err = self.call("freeze", *self.args(run, mr))
            self.assertNotEqual(rc, 0)
            self.assertIn("exists", err)                                     # no silent overwrite
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--force"))[0], 0)
            # once report-set scoring outputs exist, no (re)freeze; verify flags outputs older than the freeze
            (run / "extra/final_fix1_heldout_math_r1").mkdir(parents=True)
            rc, _, err = self.call("freeze", *self.args(run, mr, "--force"))
            self.assertNotEqual(rc, 0)
            self.assertIn("before unblinding", err)
            old = datetime(2026, 1, 1).timestamp()
            os.utime(run / "extra/final_fix1_heldout_math_r1", (old, old))
            rc, _, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 1)
            self.assertIn("written before the freeze", err)
            # 2026-12-12 (review): a repeat index below 1 is refused (load_scores would average it in)
            os.utime(run / "extra/final_fix1_heldout_math_r1", None)
            (run / "extra/final_fix1_heldout_math_r0").mkdir(parents=True)
            rc, _, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 1)
            self.assertIn("repeat 0 outside the frozen 1..3 repeats", err)

    def test_mtime_against_the_manifest_clock(self):
        """(2026-12-12, review) an output written after the freeze on storage whose clock lags the node's (mtime
        before frozen_at_utc but after the manifest file's own mtime) is not 'written before the freeze'."""
        with tempfile.TemporaryDirectory() as d:
            run, mr = fake_run(Path(d))
            utc = datetime.utcnow().strftime(FM.TS_FMT)
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--utc", utc))[0], 0)
            t0 = datetime.strptime(utc, FM.TS_FMT).replace(tzinfo=FM.timezone.utc).timestamp()
            mp = run / "extra/freeze_fix1.json"
            os.utime(mp, (t0 - 600, t0 - 600))                                 # the storage clock: 10 min behind
            q = run / "extra/final_fix1_heldout_math_r1"
            q.mkdir(parents=True)
            os.utime(q, (t0 - 300, t0 - 300))                                  # written after the manifest
            rc, _, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 0, err)
            os.utime(q, (t0 - 900, t0 - 900))                                  # older than the manifest file too
            rc, _, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 1)
            self.assertIn("written before the freeze", err)

    def test_old_manifest_version_refused(self):
        """(2026-12-12, review) a version-2 manifest (git tree hashes) gets a clear message, not a diff."""
        with tempfile.TemporaryDirectory() as d:
            run, mr = fake_run(Path(d))
            self.assertEqual(self.call("freeze", *self.args(run, mr))[0], 0)
            mp = run / "extra/freeze_fix1.json"
            man = json.loads(mp.read_text())
            man["manifest_version"] = 2
            man["code"] = {"trees": {}, "tracked_changes": [], "untracked_code": [], "diff_sha256": "0" * 64}
            mp.write_text(json.dumps(man))
            rc, _, err = self.call("verify", *self.args(run, mr))
            self.assertEqual(rc, 1)
            self.assertIn("manifest_version 2", err)
            self.assertIn("freeze again with --force", err)
            self.assertNotIn("does NOT match", err)

    def test_accuracy_step_checks_the_evaluated_runs_and_configs(self):
        """(2026-12-12, review) verify --accuracy-step --acc-runs / --acc-configs: the run directory run_accuracy.sh
        evaluates must be the frozen one (another RSI_RUNS_DIR with a copy fails), its incumbent the frozen config,
        and each evaluated config file the frozen candidate's config; a manifest without margins_sha256 fails."""
        import shutil
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run, mr = fake_run(d)
            X = run / "extra"
            # 2026-12-12: ACC_BASELINES=none here (no baseline config evaluated; 'all' is tested below)
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--acc-baselines", "none"))[0], 0)
            acc_ready(run)
            acc = ["verify", "--run-dir", str(run), "--tag", "fix1", "--acc-n", "1", "--accuracy-step",
                   "--acc-baselines", "none", "--no-b5a"]
            rc, _, err = self.call(*acc, "--acc-runs", f"n1={d / 'N1'}", "--acc-configs",
                                   f"b4c_best={X / 'configs/final_fix1/b4c_best.json'}")
            self.assertEqual(rc, 0, err)
            shutil.copytree(d / "N1", d / "other_runs/N1")                    # same bytes, another RSI_RUNS_DIR
            rc, _, err = self.call(*acc, "--acc-runs", f"n1={d / 'other_runs/N1'}")
            self.assertEqual(rc, 1)
            self.assertIn("accuracy run n1: evaluates", err)
            self.assertIn("the manifest froze", err)
            wj(d / "other_runs/N1/gen_05/incumbent.json", {"config": W4})
            rc, _, err = self.call(*acc, "--acc-runs", f"n1={d / 'other_runs/N1'}")
            self.assertIn("incumbent config hash", err)
            rc, _, err = self.call(*acc, "--acc-runs", f"n4={d / 'N1'}")
            self.assertEqual(rc, 1)
            self.assertIn("not a frozen run", err)
            wj(X / "configs/final_fix1/b4c_best.json", W3)                    # not the frozen B4(c)
            rc, _, err = self.call(*acc, "--acc-configs", f"b4c_best={X / 'configs/final_fix1/b4c_best.json'}")
            self.assertEqual(rc, 1)
            self.assertIn("accuracy config b4c_best: config hash", err)
            rc, _, err = self.call(*acc, "--acc-configs", f"b5a_s0={X / 'configs/final_fix1/b4c_best.json'}")
            self.assertIn("not a frozen candidate", err)
            mp = X / "freeze_fix1.json"
            man = json.loads(mp.read_text())
            man["accuracy"]["margins_sha256"] = None
            mp.write_text(json.dumps(man))
            rc, _, err = self.call(*acc)
            self.assertEqual(rc, 1)
            self.assertIn("margins_sha256 missing", err)

    def test_best_mode_ignores_kl_rows_of_unranked_kinds(self):
        """(2026-12-12, audit 2, MAJOR 5) ACC_BASELINES=best ranks only b6_ (NO_B5A frozen): a tpe2_ seed without a
        heldout_math KL row does not block the step; a b6_ seed without one still does; top:K needs every kind."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run, mr = fake_run(d)
            X = run / "extra"
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--acc-baselines", "best"))[0], 0)
            acc_ready(run, kls={"b6_s0": 0.03, "b6_s1": 0.01, "b6_s2": 0.02, "tpe2_s0": None})
            C = lambda n: f"{n}={X / 'configs/final_fix1' / (n + '.json')}"           # noqa: E731
            acc = ["verify", "--run-dir", str(run), "--tag", "fix1", "--acc-n", "1", "--accuracy-step", "--no-b5a",
                   "--acc-baselines", "best", "--acc-configs", C("b4c_best")]
            rc, _, err = self.call(*acc, C("b6_s1"))
            self.assertEqual(rc, 0, err)
            acc_ready(run, kls={"b6_s0": None, "b6_s1": 0.01, "b6_s2": 0.02, "tpe2_s0": 0.015})
            rc, _, err = self.call(*acc, C("b6_s1"))
            self.assertEqual(rc, 1)
            self.assertIn("frozen baseline candidate b6_s0 lacks a heldout_math KL row", err)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run, mr = fake_run(d)
            X = run / "extra"
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--acc-baselines", "top:2"))[0], 0)
            acc_ready(run, kls={"b6_s0": 0.03, "b6_s1": 0.01, "b6_s2": 0.02, "tpe2_s0": None})
            C = lambda n: f"{n}={X / 'configs/final_fix1' / (n + '.json')}"           # noqa: E731
            rc, _, err = self.call("verify", "--run-dir", str(run), "--tag", "fix1", "--acc-n", "1", "--accuracy-step",
                                   "--no-b5a", "--acc-baselines", "top:2", "--acc-configs", C("b4c_best"),
                                   C("b6_s1"), C("b6_s2"))
            self.assertEqual(rc, 1)
            self.assertIn("frozen baseline candidate tpe2_s0 lacks a heldout_math KL row", err)

    def test_acc_baselines_pinned_and_evaluated_baselines_checked(self):
        """(2026-12-12) ACC_BASELINES is pinned (another mode refused by verify, also by run_final.sh's verify), an
        evaluated baseline config must be the frozen candidate's; (audit) verify recomputes the selection itself:
        another NO_B5A, a missing / extra repeat, a deleted picked config, a missing KL row, an empty --acc-configs
        or a set other than the mode's selection are refused; an invalid mode is refused."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run, mr = fake_run(d)
            X = run / "extra"
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--acc-baselines", "top:2"))[0], 0)
            man = json.loads((X / "freeze_fix1.json").read_text())
            self.assertEqual(man["accuracy"]["acc_baselines"], "top:2")
            rc, _, err = self.call("verify", *self.args(run, mr))                     # default 'all'
            self.assertEqual(rc, 1)
            self.assertIn("accuracy.acc_baselines", err)
            self.assertEqual(self.call("verify", *self.args(run, mr, "--acc-baselines", "top:2"))[0], 0)
            acc_ready(run)                                     # KL: b6_s1 0.01 < tpe2_s0 0.015 < b6_s2 < b6_s0
            C = lambda n: f"{n}={X / 'configs/final_fix1' / (n + '.json')}"           # noqa: E731
            acc = ["verify", "--run-dir", str(run), "--tag", "fix1", "--acc-n", "1", "--accuracy-step", "--no-b5a",
                   "--acc-baselines", "top:2", "--acc-configs", C("b4c_best")]
            self.assertEqual(self.call(*acc, C("b6_s1"), C("tpe2_s0"))[0], 0)
            rc, _, err = self.call(*acc, C("b6_s1"))                                  # a subset: refused now
            self.assertEqual(rc, 1)
            self.assertIn("ACC_BASELINES=top:2 selects ['b6_s1', 'tpe2_s0'], the step evaluates ['b6_s1']", err)
            rc, _, err = self.call(*acc, C("b6_s1"), C("b6_s2"))                      # another set
            self.assertEqual(rc, 1)
            rc, _, err = self.call(*[x for x in acc if x != "--no-b5a"], C("b6_s1"), C("tpe2_s0"))
            self.assertEqual(rc, 1)
            self.assertIn("NO_B5A=unset now, frozen 1", err)
            rc, _, err = self.call(*acc[:-2])                                         # no --acc-configs at all
            self.assertEqual(rc, 1)
            self.assertIn("no --acc-configs", err)
            rc, _, err = self.call(*acc[:-2], "--acc-baselines", "best", "--acc-configs", C("b4c_best"), C("b6_s1"))
            self.assertEqual(rc, 1)
            self.assertIn("accuracy.acc_baselines", err)                              # mode changed after freeze
            # a missing repeat; an extra (non-canonical) repeat directory
            (X / "final_fix1_heldout_math_r3/scores.json").rename(X / "r3.json")
            rc, _, err = self.call(*acc, C("b6_s1"), C("tpe2_s0"))
            self.assertIn("final_fix1_heldout_math_r3/scores.json missing", err)
            (X / "r3.json").rename(X / "final_fix1_heldout_math_r3/scores.json")
            (X / "final_fix1_heldout_math_r01").mkdir()
            rc, _, err = self.call(*acc, C("b6_s1"), C("tpe2_s0"))
            self.assertIn("heldout_math scoring directories", err)
            (X / "final_fix1_heldout_math_r01").rmdir()
            # a KL row missing in one repeat (top:K ranks by it)
            wj(X / "final_fix1_heldout_math_r2/scores.json", {"rows": [{"cid": "b6_s1", "kl": 0.01},
                                                                       {"cid": "tpe2_s0", "kl": 0.015},
                                                                       {"cid": "b6_s2", "kl": None}]})
            rc, _, err = self.call(*acc, C("b6_s1"), C("tpe2_s0"))
            self.assertIn("frozen baseline candidate b6_s0 lacks a heldout_math KL row", err)
            acc_ready(run)
            # a deleted picked config of a frozen candidate (would let another seed move up)
            (X / "configs/final_fix1/b6_s1.json").unlink()
            rc, _, err = self.call(*acc, C("tpe2_s0"), C("b6_s2"))
            self.assertEqual(rc, 1)
            self.assertIn("frozen baseline candidate b6_s1 has no picked config", err)
            acc_ready(run)
            wj(X / "configs/final_fix1/b6_s1.json", dict(W3, note="changed after the freeze"))
            rc, _, err = self.call(*acc, C("b6_s1"), C("tpe2_s0"))
            self.assertEqual(rc, 1)
            self.assertIn("accuracy config b6_s1: config hash", err)
            acc_ready(run)
            # 'all': every frozen baseline candidate must be evaluated
            for f in X.glob("final_fix1_heldout_math_r*"):
                import shutil
                shutil.rmtree(f)
            self.assertEqual(self.call("freeze", *self.args(run, mr, "--force"))[0], 0)
            allargs = acc_ready(run)
            base = ["verify", "--run-dir", str(run), "--tag", "fix1", "--acc-n", "1", "--accuracy-step"]
            self.assertEqual(self.call(*base, *allargs)[0], 0)
            rc, _, err = self.call(*base, *allargs[:-1])
            self.assertEqual(rc, 1)
            self.assertIn("ACC_BASELINES=all selects", err)
            rc, _, err = self.call("verify", *self.args(run, mr, "--acc-baselines", "top:0"))
            self.assertNotEqual(rc, 0)
            self.assertIn("--acc-baselines", err)
            rc, _, err = self.call("verify", *self.args(run, mr, "--acc-baselines", "top:03"))
            self.assertNotEqual(rc, 0)

    def test_report_paths_refused(self):
        with tempfile.TemporaryDirectory() as d:
            run, mr = fake_run(Path(d))
            rc, _, err = self.call("freeze", "--run-dir", str(run), "--method-runs",
                                   f"n1={Path(d) / 'report_kl' / 'N1'}", "--tag", "fix1")
            self.assertNotEqual(rc, 0)
            self.assertIn("blind rule", err)
            self.assertFalse((run / "extra/freeze_fix1.json").exists())

    def test_real_git_state_shape(self):
        g = FM.git_state()
        if g is None:
            self.skipTest("git unavailable")
        self.assertEqual(len(g["head"]), 40)
        self.assertEqual(len(g["content_sha256"]), 64)
        self.assertEqual(g["n_files"], len(g["files"]))
        # 2026-12-12 (review): the accuracy code is watched; edit_code/report_kl.py is code, not a blind path
        for f in ("eval/run_eval.py", "edit_code/report_kl.py", "eval/rsicore/kl.py",
                  "edit_code/extra/freeze_manifest.py"):
            if (REPO / f).is_file():
                self.assertIn(f, g["files"])
        if (REPO / "eval/evallib").is_dir():
            self.assertTrue(any(f.startswith("eval/evallib/") for f in g["files"]))
        if (REPO / "eval/configs").is_dir():
            self.assertTrue(any(f.startswith("eval/configs/") for f in g["files"]))
        for f in g["files"]:
            self.assertTrue(FM.under_watched(f), f)
            self.assertNotIn("__pycache__", f)
            self.assertFalse(f.endswith(".pyc"), f)
        for x in g["tracked_changes"]:
            self.assertTrue(FM.under_watched(x[3:].split(" -> ", 1)[-1].strip('"')), x)
        for x in g["porcelain"]:
            self.assertFalse(FM.blind_segment(x[3:]), x)


# ------------------------------------------------------------------------------- code digest on a real git repo
def git(repo: Path, *args) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                           "commit.gpgsign=false", *args], capture_output=True, text=True, check=True).stdout


class TestCodeDigest(unittest.TestCase):
    """(2026-12-12, review) freeze_manifest.py on a throwaway git repository (FM.ROOT patched): the watched paths
    (files and directories), the content digest's independence of staging / committing, the blind rule on code."""

    def repo(self, d: Path) -> Path:
        r = d / "repo"
        files = {"edit_code/a.py": "a = 1\n", "edit_code/report_kl.py": "# writes report_kl/\n",
                 "eval/rsicore/kl.py": "kl = 0\n", "eval/run_eval.py": "grade = 1\n",
                 "eval/evallib/tasks.py": "T = []\n", "eval/configs/tasks.yaml": "aime24: 1\n",
                 "eval/run_eval.py.bak": "not watched\n", "eval/other.py": "not watched\n",
                 "plan/prereg/p.json": "{}\n", "plan/configs/c.yaml": "x: 1\n", "paper/notes.md": "n\n",
                 ".gitignore": "*.pyc\n__pycache__/\nignored_*\n"}
        for k, v in files.items():
            (r / k).parent.mkdir(parents=True, exist_ok=True)
            (r / k).write_text(v)
        git(r.parent, "init", "-q", str(r))
        git(r, "add", "-A")
        git(r, "commit", "-q", "-m", "init")
        return r

    def setUp(self):
        try:
            subprocess.run(["git", "--version"], capture_output=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("git unavailable")

    def test_watched_paths_exact_file_and_dir_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.repo(Path(d))
            with mock.patch.object(FM, "ROOT", r):
                g = FM.git_state()
            self.assertEqual(set(g["files"]), {"edit_code/a.py", "edit_code/report_kl.py", "eval/rsicore/kl.py",
                                               "eval/run_eval.py", "eval/evallib/tasks.py", "eval/configs/tasks.yaml",
                                               "plan/prereg/p.json", "plan/configs/c.yaml"})
            self.assertTrue(FM.under_watched("eval/run_eval.py"))
            self.assertFalse(FM.under_watched("eval/run_eval.py.bak"))
            self.assertFalse(FM.under_watched("eval/evallibx/a.py"))

    def test_staging_or_committing_identical_bytes_keeps_the_digest(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.repo(Path(d))
            with mock.patch.object(FM, "ROOT", r):
                (r / "eval/evallib/tasks.py").write_text("T = [1]\n")           # a dirty change ...
                (r / "edit_code/new.py").write_text("n = 1\n")                   # ... and an untracked file
                (r / "edit_code/__pycache__").mkdir()
                (r / "edit_code/__pycache__/a.cpython-310.pyc").write_bytes(b"x")
                (r / "edit_code/ignored_cache.txt").write_text("ignored")
                g0 = FM.git_state()
                self.assertIn(" M eval/evallib/tasks.py", g0["tracked_changes"])
                self.assertIn("edit_code/new.py", g0["files"])
                self.assertNotIn("edit_code/ignored_cache.txt", g0["files"])
                self.assertFalse(any("__pycache__" in f for f in g0["files"]))
                git(r, "add", "-A")
                g1 = FM.git_state()
                self.assertEqual(FM.code_part(g1), FM.code_part(g0))          # staged: same content
                self.assertNotEqual(g1["tracked_changes"], g0["tracked_changes"])
                git(r, "commit", "-q", "-m", "same bytes")
                g2 = FM.git_state()
                self.assertEqual(FM.code_part(g2), FM.code_part(g0))          # committed: same content
                self.assertNotEqual(g2["head"], g0["head"])
                (r / "paper/notes.md").write_text("changed\n")                   # outside the watched paths
                self.assertEqual(FM.code_part(FM.git_state()), FM.code_part(g0))
                (r / "eval/run_eval.py").write_text("grade = 2\n")               # the accuracy code: pinned
                g3 = FM.git_state()
                self.assertNotEqual(g3["content_sha256"], g0["content_sha256"])
                self.assertNotEqual(g3["files"]["eval/run_eval.py"], g0["files"]["eval/run_eval.py"])

    def test_freeze_allow_dirty_then_commit_still_verifies(self):
        """The failing scenario of the review: freeze --allow-dirty, commit the identical bytes, verify passes; a
        byte change under eval/evallib fails."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r = self.repo(d)
            run, mr = fake_run(d / "runs")
            args = ["--run-dir", str(run), "--method-runs", *mr, "--tag", "fix1", "--no-b5a"]
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(FM, "ROOT", r), redirect_stdout(out), redirect_stderr(err):
                (r / "edit_code/a.py").write_text("a = 2\n")
                with self.assertRaises(SystemExit) as e:
                    FM.main(["freeze", *args])
                self.assertIn("--allow-dirty", str(e.exception.code))
                self.assertEqual(FM.main(["freeze", *args, "--allow-dirty"]), 0)
                git(r, "add", "-A")
                self.assertEqual(FM.main(["verify", *args]), 0, err.getvalue())
                git(r, "commit", "-q", "-m", "commit the frozen bytes")
                self.assertEqual(FM.main(["verify", *args]), 0, err.getvalue())
                (r / "eval/evallib/tasks.py").write_text("T = ['changed']\n")
                self.assertEqual(FM.main(["verify", *args]), 1)
            self.assertIn("code.files.eval/evallib/tasks.py", err.getvalue())

    def test_report_kl_py_is_code_not_a_blind_path(self):
        """(2026-12-12, review) edit_code/report_kl.py modified: listed as a tracked change (freeze refuses without
        --allow-dirty) and pinned in the digest; the blind rule matches whole path segments only."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r = self.repo(d)
            run, mr = fake_run(d / "runs")
            args = ["--run-dir", str(run), "--method-runs", *mr, "--tag", "fix1", "--no-b5a"]
            with mock.patch.object(FM, "ROOT", r):
                g0 = FM.git_state()
                (r / "edit_code/report_kl.py").write_text("# changed\n")
                g = FM.git_state()
                self.assertIn(" M edit_code/report_kl.py", g["tracked_changes"])
                self.assertNotEqual(g["files"]["edit_code/report_kl.py"], g0["files"]["edit_code/report_kl.py"])
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as e:
                        FM.main(["freeze", *args])
                self.assertIn("edit_code/report_kl.py", str(e.exception.code))
            self.assertFalse(FM.blind_segment("edit_code/report_kl.py"))
            self.assertTrue(FM.blind_segment("experiment_records/R/report_kl/summary.json"))
            self.assertTrue(FM.blind_segment("R/report_sets/heldout_math/traces.json"))
            self.assertFalse(FM.blind_segment("plan/configs/run/A_report_sets.yaml"))


# ------------------------------------------------------------------------------------------------------- W3 manifest
def fake_w3(d: Path) -> tuple[Path, list[str], Path]:
    """A W3-1 run directory (its Q_0, blind configs with B4(c), the knapsack grid, one B6 seed), W3-1 / W3-2 runs, and
    the main run's extra/ with accuracy_tasks.txt."""
    w1 = d / "W1"
    X = w1 / "extra"
    wj(w1 / "baseline/q0/record.json", {"config": W3})
    wr = []
    for k in (1, 2):
        wd = w1 if k == 1 else d / f"W{k}"
        wj(wd / "gen_05/incumbent.json", {"config": dict(W3, note=f"w3n{k}")})
        wr.append(f"w3n{k}={wd}")
    wj(X / "configs/blind/b4c_best.json", dict(W3, note="b4c"))
    for c in ("cell_a", "cell_b"):
        wj(X / f"configs/b4c_grid/{c}.json", dict(W3, note=c))
    wj(X / "b4c_grid/scores.json", {"rows": [{"cid": "cell_a", "kl": 0.1}]})
    wj(X / "b6_s0/best_gen05.json", {"config": dict(W3, note="b6")})
    main_x = d / "main/extra"
    main_x.mkdir(parents=True)
    (main_x / "accuracy_tasks.txt").write_text("aime24:32 math500:4\n")
    return w1, wr, main_x


class TestW3Manifest(unittest.TestCase):
    call = TestManifest.call

    def args(self, w1, wr, ax, *extra):
        return ["--w3", "--run-dir", str(w1), "--w3-runs", *wr, "--w3-ver", "fix1", "--acc-dir", str(ax), *extra]

    def test_round_trip_and_changes(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            w1, wr, ax = fake_w3(d)
            rc, out, err = self.call("freeze", *self.args(w1, wr, ax))
            self.assertEqual(rc, 0, err)
            man = json.loads((w1 / "extra/freeze_w3.json").read_text())
            self.assertEqual(man["kind"], "w3")
            self.assertEqual(man["version"], {"VER": "w3", "W3_VER": "fix1"})
            self.assertEqual(set(man["candidates"]), {"q0", "w3n1", "w3n2", "b4c_best", "b6_s0"})
            self.assertEqual(man["candidates"]["w3n1"]["role"], "w3_method")
            self.assertEqual(set(man["knapsack_grid"]["cells"]), {"cell_a", "cell_b"})
            self.assertIsNotNone(man["knapsack_grid"]["scores_sha256"])
            self.assertEqual(man["accuracy"]["tasks_used"], "aime24:32 math500:4")
            self.assertEqual(man["code"]["content_sha256"], CLEAN_GIT["content_sha256"])
            self.assertEqual(man["absent_names"], [])
            self.assertEqual(self.call("verify", *self.args(w1, wr, ax))[0], 0)
            # a grid cell changes; another W3_VER; a W3 run missing; another REPEATS
            wj(w1 / "extra/configs/b4c_grid/cell_b.json", dict(W3, note="changed"))
            rc, _, err = self.call("verify", *self.args(w1, wr, ax))
            self.assertEqual(rc, 1)
            self.assertIn("knapsack_grid.cells.cell_b", err)
            wj(w1 / "extra/configs/b4c_grid/cell_b.json", dict(W3, note="cell_b"))
            rc, _, err = self.call("verify", "--w3", "--run-dir", str(w1), "--w3-runs", *wr, "--w3-ver",
                                   "registered", "--acc-dir", str(ax))
            self.assertEqual(rc, 1)
            self.assertIn("version.W3_VER", err)
            rc, _, err = self.call("verify", *self.args(w1, wr[:1], ax))
            self.assertEqual(rc, 1)
            self.assertIn("candidates.w3n2", err)
            rc, _, err = self.call("verify", *self.args(w1, wr, ax, "--repeats", "5"))
            self.assertIn("scoring.repeats", err)
            # a W4 verify of the W3 manifest (same file name only under --tag w3) is refused with a message
            rc, _, err = self.call("verify", "--run-dir", str(w1), "--tag", "w3")
            self.assertEqual(rc, 1)
            self.assertIn("is a W3 manifest", err)
            # W3 report-set outputs: repeat 0 and refreeze after scoring refused
            (w1 / "extra/final_w3_heldout_math_r0").mkdir(parents=True)
            rc, _, err = self.call("verify", *self.args(w1, wr, ax))
            self.assertIn("repeat 0 outside", err)
            rc, _, err = self.call("freeze", *self.args(w1, wr, ax, "--force"))
            self.assertNotEqual(rc, 0)
            self.assertIn("before unblinding", err)

    def test_accuracy_step_and_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            w1, wr, ax = fake_w3(d)
            rc, _, err = self.call("verify", *self.args(w1, wr, ax))
            self.assertEqual(rc, 1)
            self.assertIn("no W3 manifest", err)
            self.assertIn("STEPS=w3freeze", err)
            rc, _, err = self.call("freeze", "--w3", "--run-dir", str(w1), "--w3-runs", *wr, "--acc-dir", str(ax))
            self.assertIn("--w3-ver", err)
            (ax / "accuracy_tasks.txt").unlink()
            rc, _, err = self.call("freeze", *self.args(w1, wr, ax))
            self.assertIn("accuracy_tasks.txt", err)
            (ax / "accuracy_tasks.txt").write_text("aime24:32 math500:4\n")
            self.assertEqual(self.call("freeze", *self.args(w1, wr, ax))[0], 0)
            wj(w1 / "extra/configs/final_w3/b4c_best.json", dict(W3, note="b4c"))
            acc = ["verify", "--w3", "--run-dir", str(w1), "--w3-ver", "fix1", "--acc-dir", str(ax), "--accuracy-step"]
            rc, _, err = self.call(*acc, "--acc-runs", *wr, "--acc-configs",
                                   f"b4c_best={w1 / 'extra/configs/final_w3/b4c_best.json'}")
            self.assertEqual(rc, 0, err)
            wj(d / "elsewhere/gen_05/incumbent.json", {"config": dict(W3, note="w3n2")})
            rc, _, err = self.call(*acc, "--acc-runs", f"w3n2={d / 'elsewhere'}")
            self.assertEqual(rc, 1)
            self.assertIn("accuracy run w3n2: evaluates", err)
            (ax / "accuracy_tasks.txt").write_text("aime24:64\n")
            rc, _, err = self.call(*acc)
            self.assertIn("accuracy.tasks_used", err)


# ----------------------------------------------------------------------------------------------------------- shell
FAKE_PY = r"""#!/usr/bin/env bash
echo "$*" >> __LOG__
if [ "$1" = "-I" ] && [ "$2" = "-c" ]; then exec __REAL__ "$@"; fi
case "${2:-}" in *freeze_manifest.py|*acc_queue.py) exec __REAL__ "$@" ;; esac
exit 0
"""
PFX = "A_math_s42_single_simple_"
NEUTRAL = ("kl_8x1_g5_neutral", "kl_8x1_g5_neutral_s2", "kl_8x1_g5_neutral_s3")


class TestShellFreeze(unittest.TestCase):
    def fake(self, d: Path):
        runs = d / "runs"
        R = runs / "main"
        for f in ("state.json", "baseline/budget.json", "baseline/kl_gate/traces.json", "baseline/kl_gate/ref.jsonl",
                  "prep/spec.json"):
            wj(R / f, {})
        wj(R / "run_config.yaml", {"model_path": "/fake/bf16"})
        wj(R / "baseline/q0/record.json", {"config": W4})
        for s in SETS:
            wj(R / "report_sets" / s / "traces.json", {})
            wj(R / "report_sets" / s / "ref.jsonl", {})
        wj(R / "extra/accuracy_margins.json", {"margins": {}})              # 2026-12-11: freeze needs both
        wj(R / "extra/configs/blind/b4c_best.json", W4)                      # 2026-12-12: a frozen B4(c)
        (R / "extra/accuracy_tasks.txt").write_text("aime24:1 math500:1\n")
        for s in (0, 1, 2):
            wj(R / f"extra/b6_s{s}/best_gen05.json", {"config": W3})
            wj(R / f"extra/b5b_s{s}/best_gpuh.json", {"config": W3})
        for t in NEUTRAL:
            wj(runs / f"{PFX}{t}_fix1/gen_05/incumbent.json", {"config": dict(W3, note=t)})
            wj(runs / f"{PFX}{t}_fix1/state.json", {"gen05/done": {}})
        log = d / "py.log"
        log.write_text("")
        py = d / "py"
        py.write_text(FAKE_PY.replace("__LOG__", str(log)).replace("__REAL__", sys.executable))
        py.chmod(0o755)
        env = dict(os.environ, PY=str(py), R=str(R), RSI_RUNS_DIR=str(runs), NO_GPU_CHECK="1", VER="fix1",
                   NO_B5A="1", ACC_STAGGER="0", ACC_POLL="0.05",
                   ACC_EXPORT_MIN_GIB="0")
        for k in ("W3_VER", "ACC_N", "ACC_BASELINES", "ACC_GPUS_PER_MODEL"):
            env.pop(k, None)
        return runs, R, log, env

    def sh(self, name, env, *args):
        return subprocess.run(["bash", str(REPO / "edit_code/extra" / name), *args], env=env, capture_output=True,
                              text=True)

    def scored(self, R: Path, reps=(1, 2, 3)):
        """(2026-12-12, audit) run_final.sh's heldout_math scores of every frozen repeat (after the freeze)."""
        for r in reps:
            wj(R / f"extra/final_fix1_heldout_math_r{r}/scores.json",
               {"rows": [{"cid": f"{k}_s{s}", "kl": 0.01 * (s + 1) + (0.001 if k == "b5b" else 0)}
                         for k in ("b6", "b5b") for s in (0, 1, 2)]})

    def test_run_final_needs_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            runs, R, log, env = self.fake(Path(d))
            r = self.sh("run_final.sh", env)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("no matching freeze manifest", r.stderr)
            self.assertIn("STEPS=freeze", r.stderr)
            calls = log.read_text().splitlines()
            self.assertTrue(any("freeze_manifest.py verify" in c for c in calls))
            for step in (" picks ", " score ", " summary "):
                self.assertFalse(any("final_compare.py" in c and step in c for c in calls), step)
            # the queue's freeze step, then run_final.sh goes on to picks / score / summary
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="freeze", FREEZE_ARGS="--allow-dirty"))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((R / "extra/freeze_fix1.json").exists())
            log.write_text("")
            r = self.sh("run_final.sh", env)
            self.assertEqual(r.returncode, 0, r.stderr)
            calls = log.read_text().splitlines()
            self.assertTrue(any("final_compare.py picks" in c for c in calls))
            # a seed finishing after the freeze: refused again before anything is picked
            wj(R / "extra/arch_s0/best_gen05.json", {"config": W3})
            log.write_text("")
            r = self.sh("run_final.sh", env)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("candidates.arch_s0", r.stderr)
            self.assertFalse(any("final_compare.py picks" in c for c in log.read_text().splitlines()))
            (R / "extra/arch_s0/best_gen05.json").unlink()
            # 2026-12-11 (review): REPEATS is pinned: another REPEATS is refused before anything is scored
            log.write_text("")
            r = self.sh("run_final.sh", dict(env, REPEATS="5"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("scoring.repeats", r.stderr)
            self.assertFalse(any("final_compare.py score" in c for c in log.read_text().splitlines()))

    def test_run_accuracy_final_verifies_the_freeze(self):
        """(2026-12-11, review) run_accuracy.sh final checks the manifest (ACC_N, counts, margins) before any
        evaluation."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, log, env = self.fake(d)
            wj(R / "extra/final_summary_fix1.json", {})
            ev = d / "eval_tasks.sh"
            ev.write_text("#!/usr/bin/env bash\necho \"$2\" >> " + str(d / "eval.log") + "\nexit 1\n")
            ev.chmod(0o755)
            env = dict(env, EVAL_TASKS=str(ev), ACC_RESULTS=str(d / "results"), EXPORT=str(d / "export"))
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="freeze", FREEZE_ARGS="--allow-dirty"))
            self.assertEqual(r.returncode, 0, r.stderr)
            wj(R / "extra/configs/final_fix1/b4c_best.json", W4)               # what run_final.sh's picks wrote
            for s in (0, 1, 2):                                                # 2026-12-12: the baseline picks too
                wj(R / f"extra/configs/final_fix1/b6_s{s}.json", W3)
                wj(R / f"extra/configs/final_fix1/b5b_s{s}.json", W3)
            self.scored(R)
            r = subprocess.run(["bash", str(REPO / "edit_code/extra/run_accuracy.sh"), "final"],
                               env=dict(env, ACC_N="1"), capture_output=True, text=True)    # frozen: "1 2 3"
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("accuracy.acc_n", r.stderr)
            self.assertIn("must be the ones frozen before unblinding", r.stderr)
            self.assertFalse((d / "eval.log").exists())                       # nothing evaluated
            (R / "extra/accuracy_tasks.txt").write_text("aime24:64 math500:1\n")
            r = subprocess.run(["bash", str(REPO / "edit_code/extra/run_accuracy.sh"), "final"], env=env,
                               capture_output=True, text=True)
            self.assertIn("accuracy.tasks_used", r.stderr)
            self.assertFalse((d / "eval.log").exists())
            (R / "extra/accuracy_tasks.txt").write_text("aime24:1 math500:1\n")
            r = subprocess.run(["bash", str(REPO / "edit_code/extra/run_accuracy.sh"), "final"], env=env,
                               capture_output=True, text=True)
            self.assertIn("[freeze] ok", r.stdout + r.stderr)                 # past the check (the fake eval fails)
            # 2026-12-12 (review): the run directories actually evaluated are checked: another RSI_RUNS_DIR holding
            # a copy of N1 is refused before anything is evaluated
            import shutil
            if (d / "eval.log").exists():
                (d / "eval.log").unlink()
            runs2 = d / "runs2"
            shutil.copytree(runs / f"{PFX}{NEUTRAL[0]}_fix1", runs2 / f"{PFX}{NEUTRAL[0]}_fix1")
            r = subprocess.run(["bash", str(REPO / "edit_code/extra/run_accuracy.sh"), "final"],
                               env=dict(env, RSI_RUNS_DIR=str(runs2)), capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("accuracy run n1: evaluates", r.stderr)
            self.assertIn("evaluated runs / configs must be the ones frozen", r.stderr)
            self.assertFalse((d / "eval.log").exists())
            # ... and so is a B4(c) config file that is not the frozen one
            wj(R / "extra/configs/final_fix1/b4c_best.json", W3)
            r = subprocess.run(["bash", str(REPO / "edit_code/extra/run_accuracy.sh"), "final"], env=env,
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("accuracy config b4c_best: config hash", r.stderr)
            self.assertFalse((d / "eval.log").exists())

    def test_run_accuracy_refuses_another_acc_baselines(self):
        """(2026-12-12) the freeze step records ACC_BASELINES from the environment; run_accuracy.sh final with another
        mode is refused before anything is evaluated; the frozen mode passes the check."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, log, env = self.fake(d)
            wj(R / "extra/final_summary_fix1.json", {})
            ev = d / "eval_tasks.sh"
            ev.write_text("#!/usr/bin/env bash\necho \"$2\" >> " + str(d / "eval.log") + "\nexit 1\n")
            ev.chmod(0o755)
            env = dict(env, EVAL_TASKS=str(ev), ACC_RESULTS=str(d / "results"), EXPORT=str(d / "export"))
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="freeze", FREEZE_ARGS="--allow-dirty",
                                                  ACC_BASELINES="best-per-kind"))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads((R / "extra/freeze_fix1.json").read_text())["accuracy"]["acc_baselines"],
                             "best-per-kind")
            wj(R / "extra/configs/final_fix1/b4c_best.json", W4)
            for s in (0, 1, 2):
                wj(R / f"extra/configs/final_fix1/b6_s{s}.json", W3)
                wj(R / f"extra/configs/final_fix1/b5b_s{s}.json", W3)
            self.scored(R)
            r = self.sh("run_accuracy.sh", dict(env, ACC_BASELINES="all"), "final")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("accuracy.acc_baselines", r.stderr)
            self.assertFalse((d / "eval.log").exists())
            self.assertFalse((R / "extra/accuracy_baselines_fix1.tsv").exists())    # (audit) only after verify
            r = self.sh("run_accuracy.sh", dict(env, ACC_BASELINES="best-per-kind", NO_B5A="0"), "final")
            self.assertIn("NO_B5A=unset now, frozen 1", r.stderr)                 # (audit) NO_B5A checked
            r = self.sh("run_accuracy.sh", dict(env, ACC_BASELINES="best-per-kind"), "final")
            self.assertIn("[freeze] ok", r.stdout + r.stderr)
            st = (R / "extra/accuracy_baselines_fix1.tsv").read_text()
            self.assertIn("b6_s0\tb6\t", st)
            r = self.sh("run_final.sh", dict(env, ACC_BASELINES="none"))      # run_final.sh checks it too
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("accuracy.acc_baselines", r.stderr)

    def test_run_search_arch_has_no_gpu_hour_cap_by_default(self):
        """(2026-12-12, review) run_search.sh arch compares at equal evaluations and rounds: no --gpu-hours unless
        GPU_HOURS is set explicitly."""
        with tempfile.TemporaryDirectory() as d:
            runs, R, log, env = self.fake(Path(d))
            env.pop("GPU_HOURS", None)
            r = subprocess.run(["bash", str(REPO / "edit_code/extra/run_search.sh"), "arch"],
                               env=dict(env, SEEDS="0 1"), capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            calls = [c for c in log.read_text().splitlines() if "--proposer archive_evo" in c]
            self.assertEqual(len(calls), 2)
            for c in calls:
                self.assertNotIn("--gpu-hours", c)
                self.assertIn("--gens 5 --per-gen 8", c)
                self.assertIn("--start bf16", c)
            self.assertIn("no GPU-hour cap", r.stdout)
            log.write_text("")
            r = subprocess.run(["bash", str(REPO / "edit_code/extra/run_search.sh"), "arch"],
                               env=dict(env, SEEDS="0", GPU_HOURS="93"), capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            calls = [c for c in log.read_text().splitlines() if "--proposer archive_evo" in c]
            self.assertEqual(len(calls), 1)
            self.assertIn("--gpu-hours 93", calls[0])

    def w3_tree(self, runs: Path) -> Path:
        w1 = runs / f"{PFX}kl_8x1_g5_w3_n1_fix1"
        for k in (1, 2):
            wd = runs / f"{PFX}kl_8x1_g5_w3_n{k}_fix1"
            wj(wd / "gen_05/incumbent.json", {"config": dict(W3, note=f"w3n{k}"), "model_dir": f"/fake/w3n{k}"})
            wj(wd / "state.json", {"gen05/done": {}})
        wj(w1 / "baseline/q0/record.json", {"config": W3, "model_dir": "/fake/w3q0"})
        for s in SETS:
            wj(w1 / "report_sets" / s / "traces.json", {})
            wj(w1 / "report_sets" / s / "ref.jsonl", {})
        wj(w1 / "extra/configs/blind/b4c_best.json", dict(W3, note="b4c"))
        wj(w1 / "extra/configs/b4c_grid/cell_a.json", dict(W3, note="cell_a"))
        wj(w1 / "extra/b6_s0/best_gen05.json", {"config": dict(W3, note="b6")})
        return w1

    def test_w3_freeze_gate(self):
        """(2026-12-12, review) run_w3_final.sh and run_accuracy.sh w3 refuse without a matching W3 manifest;
        STEPS=w3freeze run_fix1_round.sh writes one they accept; a changed W3 B4(c) config is refused."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            runs, R, log, env = self.fake(d)
            w1 = self.w3_tree(runs)
            r = self.sh("run_w3_final.sh", env)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("no matching W3 freeze manifest", r.stderr)
            self.assertIn("STEPS=w3freeze", r.stderr)
            self.assertFalse(any("final_compare.py w3-picks" in c or "final_compare.py score" in c
                                 for c in log.read_text().splitlines()))
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="w3freeze"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("W3_VER", r.stderr)
            r = self.sh("run_fix1_round.sh", dict(env, STEPS="w3freeze", W3_VER="fix1", FREEZE_ARGS="--allow-dirty"))
            self.assertEqual(r.returncode, 0, r.stderr)
            man = json.loads((w1 / "extra/freeze_w3.json").read_text())
            self.assertEqual(man["version"]["W3_VER"], "fix1")
            self.assertEqual(set(man["candidates"]), {"q0", "w3n1", "w3n2", "b4c_best", "b6_s0"})
            log.write_text("")
            r = self.sh("run_w3_final.sh", env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(any("final_compare.py w3-picks" in c for c in log.read_text().splitlines()))
            # run_accuracy.sh w3
            ev = d / "eval_tasks.sh"
            ev.write_text("#!/usr/bin/env bash\necho \"$2\" >> " + str(d / "eval.log") + "\nexit 1\n")
            ev.chmod(0o755)
            aenv = dict(env, EVAL_TASKS=str(ev), ACC_RESULTS=str(d / "results"), EXPORT=str(d / "export"))
            wj(w1 / "extra/final_summary_w3.json", {})
            wj(w1 / "extra/configs/final_w3/b4c_best.json", dict(W3, note="b4c"))
            r = self.sh("run_accuracy.sh", aenv, "w3")
            self.assertIn("[freeze] ok", r.stdout + r.stderr)                 # past the check (the fake eval fails)
            if (d / "eval.log").exists():
                (d / "eval.log").unlink()
            wj(w1 / "extra/configs/final_w3/b4c_best.json", dict(W3, note="another"))
            r = self.sh("run_accuracy.sh", aenv, "w3")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("accuracy config b4c_best: config hash", r.stderr)
            self.assertIn("W3 freeze manifest does not match", r.stderr)
            self.assertFalse((d / "eval.log").exists())

    def test_bash_n(self):
        for s in ("run_final.sh", "run_fix1_round.sh", "run_accuracy.sh", "run_search.sh", "run_w3_final.sh",
                  "eval_tasks.sh"):
            r = subprocess.run(["bash", "-n", str(REPO / "edit_code/extra" / s)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{s}: {r.stderr}")


# ---------------------------------------------------------------------------------------------------------- curves
T0 = datetime(2026, 12, 1, 0, 0, 0).timestamp()


def iso(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%dT%H:%M:%S")


def fake_method(d: Path, kls_by_gen: dict, inc_by_gen: dict, evals_only: tuple = ()) -> Path:
    """A method run: summary.json candidate KLs (or, for evals_only generations, candidates.jsonl + evals/<cid>/
    kl.jsonl only), incumbents, state.json done marks one hour apart, one file per generation 10 min in, 8 GPUs."""
    st = {"baseline/q0": {"t": iso(T0 - 600)}}
    gens = {}
    for g, kls in kls_by_gen.items():
        gd = d / f"gen_{g:02d}"
        wj(gd / "incumbent.json", {"kl": inc_by_gen[g], "gen": g})
        if g in evals_only:
            rows = []
            for i, k in enumerate(kls):
                cid = f"g{g:02d}_s{i}"
                rows.append(json.dumps({"cid": cid}))
                if k is not None:
                    p = gd / "evals" / cid / "kl.jsonl"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("\n".join(json.dumps({"ds": "m", "id": j, "kl": k}) for j in range(3)))
            (gd / "candidates.jsonl").write_text("\n".join(rows) + "\n")
        else:
            gens[str(g)] = {"candidate_kl": {f"g{g:02d}_s{i}": k for i, k in enumerate(kls)},
                            "candidates": {"n": len(kls)}}
        st[f"gen{g:02d}/done"] = {"t": iso(T0 + g * 3600)}
        for p in gd.rglob("*"):
            if p.is_file():
                os.utime(p, (T0 + (g - 1) * 3600 + 600,) * 2)
    wj(d / "summary.json", {"gens": gens})
    wj(d / "state.json", st)
    (d / "run_config.yaml").write_text("gpus: [0, 1, 2, 3, 4, 5, 6, 7]\n")
    return d


def search(d: Path, rows: list[dict]) -> None:
    wj(d / "search.json", {"proposer": "x", "trajectory": rows})


class TestCurves(unittest.TestCase):
    def setup_run(self, d: Path) -> tuple[Path, list[str]]:
        run = d / "R"
        X = run / "extra"
        # method: medians fall (proposals get better); gen 3 read through the evals fallback
        kls = {1: [0.0040, 0.0036, None, 0.0038], 2: [0.0035, 0.0034, 0.0039], 3: [0.0033, 0.0031, 0.0037],
               4: [0.0032, 0.0030], 5: [0.0030, 0.0029, 0.0033]}
        inc = {1: 0.0036, 2: 0.0034, 3: 0.0031, 4: 0.0030, 5: 0.0029}
        n1 = fake_method(d / "N1", kls, inc, evals_only=(3,))
        # a baseline that reaches 0.0029 in generation 3 and one that never does; an evopress-style one
        search(X / "tpe2_s0", [{"gen": 0, "candidates": {"g00_start": 0.0033}, "incumbent_kl": 0.0033, "n_evals": 1},
                               {"gen": 1, "candidates": {"a": 0.0031, "b": 0.0040}, "incumbent_kl": 0.0031,
                                "n_evals": 3, "gpu_hours": 5.0},
                               {"gen": 2, "candidates": {"a": 0.0030, "b": None}, "incumbent_kl": 0.0030, "n_evals": 5,
                                "gpu_hours": 10.0},
                               {"gen": 3, "candidates": {"a": 0.0028, "b": 0.0035}, "incumbent_kl": 0.0028,
                                "n_evals": 7, "gpu_hours": 15.0}])
        search(X / "arch_s0", [{"gen": 0, "candidates": {"g00_start": 0.0033}, "incumbent_kl": 0.0033, "n_evals": 1},
                               {"gen": 1, "candidates": {"a": 0.0032}, "incumbent_kl": 0.0032, "n_evals": 2,
                                "gpu_hours": 4.0}])
        search(X / "b5a_s0", [{"gen": 0, "incumbent_kl": 0.0033, "n_full": 1, "n_coarse": 0, "gpu_hours": 0.0},
                              {"gen": 1, "coarse": {"c0": 0.001, "c1": 0.002}, "full": {"c0": 0.0032},
                               "incumbent_kl": 0.0032, "n_full": 2, "n_coarse": 2, "gpu_hours": 3.0}])
        wj(X / "configs/blind/b4c_best.json", W4)                            # not a search: ignored
        return run, [f"n1={n1}"]

    def test_curves(self):
        with tempfile.TemporaryDirectory() as d:
            run, mr = self.setup_run(Path(d))
            out = Path(d) / "out"
            with redirect_stdout(io.StringIO()):
                PC.main(["--run-dir", str(run), "--method-runs", *mr, "--out", str(out)])
            res = json.loads((out / "curves.json").read_text())
            m = res["methods"][0]
            self.assertEqual(m["final_kl"], 0.0029)
            self.assertEqual(m["final_gen"], 5)
            g1, g3 = m["gens"][0], m["gens"][2]
            self.assertEqual((g1["n_valid"], g1["n_submitted"], g1["min"], g1["max"]), (3, 4, 0.0036, 0.0040))
            self.assertAlmostEqual(g1["median"], 0.0038)
            self.assertEqual(g3["source"], "evals")
            self.assertAlmostEqual(g3["min"], 0.0031)
            self.assertEqual([r["cum_evals"] for r in m["gens"]], [3, 6, 9, 11, 14])
            self.assertEqual(m["gens"][-1]["best_so_far"], 0.0029)
            self.assertEqual(m["gpu_note"], "gpu_hours.run_hours")
            self.assertAlmostEqual(m["gens"][-1]["cum_gpu_h"], 40.0, places=3)   # 5 gens x 1 h x 8 GPUs
            self.assertEqual({b["label"] for b in res["baselines"]}, {"tpe2_s0", "arch_s0", "b5a_s0"})
            mt = res["matches"]
            self.assertEqual(mt["tpe2_s0"]["n1"], {"reached": True, "gen": 3, "evals": 7, "gpu_h": 15.0})
            self.assertEqual(mt["arch_s0"]["n1"], {"reached": False, "evals": 2, "gpu_h": 4.0, "gen": 1})
            ev = next(b for b in res["baselines"] if b["label"] == "b5a_s0")
            self.assertEqual(ev["gens"][1]["n_coarse"], 2)
            self.assertEqual(ev["gens"][1]["min"], 0.0032)                     # coarse scores not plotted
            md = (out / "curves.md").read_text()
            self.assertIn("not reached (2 evals, 4.00 GPU-h)", md)
            self.assertIn("gen 3: 7 evals, 15.00 GPU-h", md)
            self.assertIn("- tpe2: n1 1/1", md)
            self.assertIn("- arch: n1 0/1", md)
            self.assertIn("(+2 coarse)", md)
            self.assertIn("n1: -21.05% over 5 generations", md)                 # median 0.0038 -> 0.0030
            try:
                import matplotlib  # noqa: F401
                self.assertTrue((out / "curves.png").exists())
            except ImportError:
                self.assertFalse((out / "curves.png").exists())

    def test_report_paths_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run, mr = self.setup_run(d)
            with redirect_stdout(io.StringIO()):
                for argv in (["--run-dir", str(d / "report_sets" / "R")],
                             ["--run-dir", str(run), "--method-runs", f"n1={d / 'x' / 'report_kl'}"],
                             ["--run-dir", str(run), "--method-runs", *mr, "--out", str(d / "report_kl")],
                             ["--run-dir", str(run), "--baselines", "report_sets"]):
                    with self.assertRaises(SystemExit) as e:
                        PC.main(argv)
                    self.assertIn("blind rule", str(e.exception.code))
            self.assertFalse((d / "report_kl").exists())

    def test_gpu_hours_unmeasured(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            wj(d / "N/gen_01/incumbent.json", {"kl": 0.003})
            wj(d / "N/summary.json", {"gens": {"1": {"candidate_kl": {"a": 0.003}, "candidates": {"n": 1}}}})
            s = PC.method_series("n1", d / "N", 5)
            self.assertEqual(len(s["gens"]), 1)
            self.assertIsNone(s["gens"][0]["cum_gpu_h"])
            self.assertIn("GPU-hours not measured", s["gpu_note"])
            b = {"gens": [{"gen": 0, "best_so_far": 0.004, "cum_evals": 1, "cum_gpu_h": 0.0}]}
            self.assertEqual(PC.to_match(None, b), {"reached": None})
            self.assertFalse(PC.to_match(0.003, b)["reached"])


if __name__ == "__main__":
    unittest.main()
