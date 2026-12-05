"""CPU tests of the 2026-12-05 Paper A fixes (judge-03; experiment_method/paper-a__FW-01-selfquant/iterations/iter-03/
next_experiments.md F1-F8):

  F1  final_compare: a criterion lacking an input (a seed, a repeat, a trace, a method run) is 'not judgeable';
      picks use the registered endpoints only (no best.json fallback) and LABEL=DIR names; S3 Holm
  F2  gpu_hours: done - report, the generation-0 draws skipped, a stop between generations and --pause intervals
      excluded
  F3  search_baseline.reference_start: the run's Q_0 (W4: the same config as uniform W4; W3: inside the W3 budget)
  F5  aime_compare: per-family (AIME24+25 pooled) CIs, Holm, margins from the noise step
  F7  diagnose_levers: 3-bit share by group type, deepest layer, parameter-weighted overlap
  F8  allocators.mask_rule: depth_rule(k) is mask_rule on the MLP groups of layers < k; equal-share masks

Run:  eval/.venv/bin/python -I edit_code/tests/test_paper_a_fixes.py
"""
from __future__ import annotations

import io
import json
import os
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from edit_code.allocation import _units  # noqa: E402
from edit_code.common import config_hash  # noqa: E402
from edit_code.extra import aime_compare as AC  # noqa: E402
from edit_code.extra import allocators as A  # noqa: E402
from edit_code.extra import diagnose_levers as DL  # noqa: E402
from edit_code.extra import final_compare as FC  # noqa: E402
from edit_code.extra import gpu_hours as GH  # noqa: E402
from edit_code.extra import search_baseline as SB  # noqa: E402
from edit_code.extra._ctx import BitSpace  # noqa: E402
from edit_code.quant import schema, sizes  # noqa: E402
from edit_code.quant.spec import synthetic_spec  # noqa: E402

SPACE = dict(schema.DEFAULT_ACTION_SPACE, packed=True, quantizers=["rtn", "gptq"], embed=["bf16"], lm_head=["bf16"])
W4 = {"default": {"bits": 4, "group_size": 128, "quantizer": "gptq"}, "embed": "bf16", "lm_head": "bf16"}
W3 = {"default": {"bits": 3, "group_size": 128, "quantizer": "gptq"},
      "groups": {"gdn_ba": {"bits": 4, "group_size": 128, "quantizer": "gptq"}}, "embed": "bf16", "lm_head": "bf16"}


def wj(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


class SpecMixin:
    @classmethod
    def setUpClass(cls):
        cls.spec = synthetic_spec()

    def gib(self, cfg) -> float:
        return sizes.config_bytes(schema.normalize(cfg, self.spec, SPACE), self.spec)["gib"]

    def h(self, cfg) -> str:
        return config_hash(schema.normalize(cfg, self.spec, SPACE))


# ----------------------------------------------------------------------------------------------------------- F3
class TestReferenceStart(SpecMixin, unittest.TestCase):
    def test_w4_record_is_the_old_uniform_start(self):
        bud = self.gib(W4)
        bs = BitSpace(self.spec, SPACE, bud, group_sizes=[32, 64, 128])
        with tempfile.TemporaryDirectory() as d:
            wj(Path(d) / "baseline/q0/record.json", {"config": W4})
            start, how = SB.reference_start(d, bs)
            self.assertIn("Q_0 record", how)
            self.assertEqual(self.h(start), self.h(bs.to_config(bs.uniform(4))))
            self.assertEqual(bs.from_config(start), bs.uniform(4))    # the same mutations follow (same state)

    def test_w3_record_fits_where_uniform_w4_does_not(self):
        bud = self.gib(W3)
        bs = BitSpace(self.spec, SPACE, bud, group_sizes=[32, 64, 128])
        self.assertFalse(bs.fits(bs.uniform(4)))
        with tempfile.TemporaryDirectory() as d:
            wj(Path(d) / "baseline/q0/record.json", {"config": W3})
            start, _ = SB.reference_start(d, bs)
            self.assertLessEqual(self.gib(start), bud + 1e-9)
            self.assertTrue(bs.fits(bs.from_config(start)))

    def test_no_record_falls_back_to_uniform_w4(self):
        bs = BitSpace(self.spec, SPACE, self.gib(W4), group_sizes=[128])
        with tempfile.TemporaryDirectory() as d:
            start, how = SB.reference_start(d, bs)
            self.assertIn("no baseline", how)
            self.assertEqual(self.h(start), self.h(W4))


# ----------------------------------------------------------------------------------------------------------- F8
class TestMaskRule(SpecMixin, unittest.TestCase):
    def setUp(self):
        rng = random.Random(0)
        self.sens = {k: rng.random() for k in self.spec.group_keys()}
        self.bud = self.gib(W4)
        self.par = {k: sum(m.shape[0] * m.shape[1] for m in ms) for k, ms in self.spec.groups().items()}

    def share3(self, cfg):
        norm = schema.normalize(cfg, self.spec, SPACE)
        return sum(self.par[k] for k, s in norm["groups"].items() if int(s["bits"]) == 3) / sum(self.par.values())

    def test_depth_rule_is_mask_rule(self):
        keys = set(self.spec.group_keys())
        for k in (4, 12, 16):
            three = {f"{i}.{g}" for i in range(k) for g in ("gate_up", "down")} & keys
            a = A.depth_rule(self.spec, SPACE, self.bud, self.sens, k)
            b = A.mask_rule(self.spec, SPACE, self.bud, self.sens, three, note=a["note"])
            self.assertEqual(a, b)

    def test_equal_share_masks(self):
        keys = set(self.spec.group_keys())
        k12 = self.share3(A.depth_rule(self.spec, SPACE, self.bud, self.sens, 12))
        m2 = A.mask_rule(self.spec, SPACE, self.bud, self.sens, {f"{i}.gate_up" for i in range(18)} & keys)
        m3 = A.mask_rule(self.spec, SPACE, self.bud, self.sens, {f"{i}.down" for i in range(36)} & keys)
        self.assertAlmostEqual(self.share3(m2), k12, places=9)
        self.assertAlmostEqual(self.share3(m3), k12, places=9)
        for c in (m2, m3):
            self.assertLessEqual(self.gib(c), self.bud + 1e-9)

    def test_given_mask_kept(self):
        keys = sorted(self.spec.group_keys())
        rng = random.Random(1)
        three = {k for k in keys if k.split(".", 1)[1] in ("down", "o", "gdn_out") and rng.random() < 0.3}
        c = A.mask_rule(self.spec, SPACE, self.bud, self.sens, three)
        norm = schema.normalize(c, self.spec, SPACE)
        self.assertEqual({k for k, s in norm["groups"].items() if int(s["bits"]) == 3}, three)


# ----------------------------------------------------------------------------------------------------------- F7
class TestLeversByType(SpecMixin, unittest.TestCase):
    def test_b3_k12_split_and_overlap(self):
        rng = random.Random(0)
        sens = {k: rng.random() for k in self.spec.group_keys()}
        c = A.depth_rule(self.spec, SPACE, self.gib(W4), sens, 12)
        r = DL.levers(c, self.spec, SPACE)
        par = {k: sum(m.numel for m in ms) for k, ms in self.spec.groups().items()}
        tot = sum(par.values())
        self.assertAlmostEqual(r["p3_gate_up"], sum(par[f"{i}.gate_up"] for i in range(12)) / tot, places=12)
        self.assertAlmostEqual(r["p3_down"], sum(par[f"{i}.down"] for i in range(12)) / tot, places=12)
        self.assertAlmostEqual(r["p3_gate_up"], 2 * r["p3_down"], places=9)     # gate_up = 2 down-equivalents
        self.assertEqual((r["p3_attn"], r["p3_gdn"]), (0.0, 0.0))
        self.assertEqual((r["deepest3"], r["deepest3_gate_up"], r["deepest3_down"]), (11, 11, 11))
        self.assertAlmostEqual(r["p3_gate_up"] + r["p3_down"], r["p3"], places=12)
        down = [f"{i}.down" for i in range(12)]
        self.assertAlmostEqual(DL.overlap(r["three_keys"], down, par),
                               sum(par[k] for k in down) / sum(par[k] for k in r["three_keys"]), places=12)
        self.assertIsNone(DL.overlap([], [], par))


# ----------------------------------------------------------------------------------------------------------- F2
def iso(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


class TestGpuHours(unittest.TestCase):
    def make_run(self, d: Path) -> Path:
        run = d / "N3"
        st = {"baseline/draw": {"t": "2026-11-19T19:31:00"}, "baseline/q0": {"t": "2026-11-19T20:00:00"}}
        done = {1: "2026-12-04T11:00:00", 2: "2026-12-04T12:00:00", 3: "2026-12-04T13:00:00",
                4: "2026-12-05T09:00:00", 5: "2026-12-05T12:00:00"}
        for g, t in done.items():
            st[f"gen{g:02d}/done"] = {"t": t}
            st[f"gen{g:02d}/report"] = {"t": t, "seconds": 600}
        wj(run / "state.json", st)
        (run / "run_config.yaml").write_text("gpus: [0, 1, 2, 3, 4, 5, 6, 7]\n")
        files = {1: ["2026-12-04T10:10:00", "2026-12-04T10:30:00", "2026-12-04T10:45:00"],
                 2: ["2026-12-04T11:10:00", "2026-12-04T11:40:00"],
                 3: ["2026-12-04T12:10:00", "2026-12-04T12:40:00"],
                 4: ["2026-12-05T08:10:00", "2026-12-05T08:40:00"],          # stopped after generation 3
                 5: ["2026-12-05T09:10:00", "2026-12-05T09:20:00", "2026-12-05T11:30:00"]}   # 2h10 gap inside
        for g in range(1, 6):
            draw = run / f"gen_{g:02d}" / "draw.json"                         # generation 0's draws, 2026-11-19
            draw.parent.mkdir(parents=True, exist_ok=True)
            draw.write_text("{}")
            os.utime(draw, (iso("2026-11-19T19:30:12"), iso("2026-11-19T19:30:12")))
            for j, t in enumerate(files[g]):
                p = run / f"gen_{g:02d}" / f"f{j}.json"
                p.write_text("{}")
                os.utime(p, (iso(t), iso(t)))
        return run

    def test_accounting(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.make_run(Path(d))
            h, rows = GH.run_hours(run, 5)
            walls = [r["wall_h"] for r in rows]
            # g1: 10:10 - 10 min median lag -> 10:50 (done - report); g2, g3: previous done -> done - report;
            # g4: the 19 h stop excluded (start-up lag kept); g5: the 2h10 gap is listed, not subtracted
            self.assertEqual(walls[:4], [round(50 / 60, 3)] * 4)
            self.assertAlmostEqual(walls[4], round(170 / 60, 3))
            self.assertEqual(rows[0]["start"], "2026-12-04T10:00:00")
            self.assertTrue(rows[4]["gaps_over_idle"])
            self.assertAlmostEqual(h, (4 * 50 + 170) / 60 * 8, places=2)
            h2, rows2 = GH.run_hours(run, 5, pauses=[(iso("2026-12-05T09:30:00"), iso("2026-12-05T11:20:00"))])
            self.assertAlmostEqual(rows2[4]["wall_h"], 1.0, places=3)
            self.assertAlmostEqual(h2, (4 * 50 + 60) / 60 * 8, places=2)
            h3, _ = GH.run_hours(run, 5, subtract_gaps=True)        # the whole 09:20-11:30 gap between writes
            self.assertAlmostEqual(h3, (4 * 50 + 40) / 60 * 8, places=2)
            _, rows4 = GH.run_hours(run, 5, gen1_start="2026-12-04T09:50:00")
            self.assertAlmostEqual(rows4[0]["wall_h"], 1.0, places=3)

    def test_unfinished_generation_refused(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.make_run(Path(d))
            with self.assertRaises(SystemExit):
                GH.run_hours(run, 6)


# ----------------------------------------------------------------------------------------------------------- F1
class TestFinalCompare(unittest.TestCase):
    NAMES = {"q0": ("q0", 1.0), "n1": ("method", 0.93), "n2": ("method", 0.925), "n3": ("method", 0.935),
             "b4c_best": ("b4c", 0.966), "b1a_hawq_g128": ("blind", 1.0), "b3_depth_k12": ("blind", 0.857),
             "orig_gen05": ("orig", 0.89), "e4b": ("e4b", 1.0),
             **{f"{k}_s{s}": (k, 0.98) for k in ("b5a", "b6", "b5b") for s in (0, 1, 2)}}
    SETS = {"heldout_math": 40, "ood_code": 30, "ood_instruction_following": 30}

    def make(self, d: Path, drop=(), drop_repeat=None, drop_trace=None) -> Path:
        run = d / "R"
        rng = random.Random(0)
        for s, n in self.SETS.items():
            wj(run / "report_sets" / s / "traces.json", {"items": [{"ds": s, "id": i} for i in range(n)]})
        base = {s: [0.003 * (0.5 + rng.random()) for _ in range(n)] for s, n in self.SETS.items()}
        names = {k: v for k, v in self.NAMES.items() if k not in drop}
        wj(run / "extra/configs/final_index.json", [{"name": k, "role": v[0], "src": "-"} for k, v in names.items()])
        for s, n in self.SETS.items():
            for r in (1, 2, 3):
                rows = []
                for cid, (_, f) in names.items():
                    if drop_repeat == (cid, r):
                        continue
                    recs = [{"ds": s, "id": i, "kl": base[s][i] * f * (1 + 0.01 * (rng.random() - 0.5))}
                            for i in range(n) if not (drop_trace == cid and i == 0)]
                    p = run / f"extra/final_{s}_r{r}/evals/{cid}/kl.jsonl"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("\n".join(json.dumps(x) for x in recs))
                    rows.append({"cid": cid, "kl": sum(x["kl"] for x in recs) / len(recs), "records": str(p)})
                wj(run / f"extra/final_{s}_r{r}/scores.json", {"rows": rows})
        return run

    def status(self, run: Path) -> dict:
        with redirect_stdout(io.StringIO()):
            md = FC.summary(run)
        self.assertIn("criterion", md)
        return json.loads((run / "extra/final_summary.json").read_text())["status"]

    def test_complete_inputs_are_judged(self):
        with tempfile.TemporaryDirectory() as d:
            st = self.status(self.make(Path(d)))
            self.assertTrue(all(v != "not judgeable" for v in st.values()), st)
            self.assertEqual(st["S1-B"], "holds")
            self.assertEqual(st["S1-A"], "fails")          # b3_depth_k12 beats every N, as on the selection set
            self.assertEqual(st["S1-S"], "holds")

    def test_missing_seed(self):
        with tempfile.TemporaryDirectory() as d:
            st = self.status(self.make(Path(d), drop=("b5a_s2",)))
            self.assertEqual(st["S1-S"], "not judgeable")
            self.assertEqual(st["S1-A"], "not judgeable")
            self.assertEqual(st["S1-B"], "holds")

    def test_missing_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            st = self.status(self.make(Path(d), drop_repeat=("n2", 3)))
            for k in ("S1-A", "S1-B", "S1-S", "S1-G", "S2", "S5"):
                self.assertEqual(st[k], "not judgeable", k)

    def test_missing_trace(self):
        with tempfile.TemporaryDirectory() as d:
            st = self.status(self.make(Path(d), drop_trace="n1"))
            self.assertEqual(st["S1-B"], "not judgeable")
            self.assertEqual(st["S3"], "not judgeable")

    def test_missing_method_run(self):
        with tempfile.TemporaryDirectory() as d:
            st = self.status(self.make(Path(d), drop=("n3",)))
            self.assertTrue(all(v == "not judgeable" for v in st.values()), st)

    def test_holm(self):
        self.assertEqual(FC.holm([0.03, 0.04]), [False, False])
        self.assertEqual(FC.holm([0.01, 0.04]), [True, True])
        self.assertEqual(FC.holm([0.04, 0.01]), [True, True])
        self.assertEqual(FC.holm([0.01, 0.06]), [True, False])

    def test_picks_endpoints_and_labels(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run = d / "R"
            X = run / "extra"
            wj(run / "baseline/q0/record.json", {"config": W4})
            for k in ("N1", "N3"):
                wj(d / k / "gen_05/incumbent.json", {"config": dict(W4, note=k)})
            wj(X / "b6_s0/best_gen05.json", {"config": dict(W4, note="gen5")})
            wj(X / "b6_s0/best.json", {"config": dict(W4, note="gen10 (A1)")})
            wj(X / "b6_s1/best.json", {"config": dict(W4, note="only best.json")})
            wj(X / "b5b_s0/best.json", {"config": W4})
            wj(X / "b5b_s1/best_gpuh.json", {"config": W4})
            with redirect_stdout(io.StringIO()):
                ps = {p["name"]: p for p in FC.picks(run, [f"n1={d / 'N1'}", f"n3={d / 'N3'}"], None, None)}
            self.assertEqual(ps["n3"]["config"]["note"], "N3")      # not renumbered to n2
            self.assertNotIn("n2", ps)
            self.assertEqual(ps["b6_s0"]["config"]["note"], "gen5")  # the 41-evaluation endpoint, not best.json
            self.assertNotIn("b6_s1", ps)                            # no fallback to best.json
            self.assertNotIn("b5b_s0", ps)
            self.assertIn("b5b_s1", ps)


# ----------------------------------------------------------------------------------------------------------- F5
class TestAccuracyFamilies(unittest.TestCase):
    def write(self, d: Path, name: str, acc: dict, n: int, rng: random.Random) -> Path:
        out = d / name
        out.mkdir(parents=True, exist_ok=True)
        for t, (k, p) in acc.items():
            out.joinpath(f"{t}.jsonl").write_text("\n".join(
                json.dumps({"id": i, "sample_scores": [1 if rng.random() < p else 0 for _ in range(n)]})
                for i in range(k)))
        return out

    def test_families_margins_and_holm(self):
        self.assertEqual(AC.families(["aime24", "aime25", "math500", "ifeval"]),
                         {"aime": ["aime24", "aime25"], "math500": ["math500"], "ifeval": ["ifeval"]})
        rng = random.Random(0)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            bf = self.write(d, "bf16", {"aime24": (30, 0.80), "aime25": (30, 0.75), "math500": (200, 0.95)}, 8, rng)
            q0 = self.write(d, "q0", {"aime24": (30, 0.70), "aime25": (30, 0.65), "math500": (200, 0.948)}, 8, rng)
            mf = d / "margins.json"
            with redirect_stdout(io.StringIO()) as buf:
                AC.main(["--tasks", "aime24,aime25,math500", "--boot", "300", "--write-margins", str(mf),
                         "--ref", f"bf16={bf}", f"q0={q0}"])
            self.assertIn("Per family", buf.getvalue())
            m = json.loads(mf.read_text())
            self.assertEqual(set(m["margins"]), {"aime", "math500"})
            self.assertGreater(m["margins"]["aime"], 1.0)            # ~10-point gap -> m ~ 5
            self.assertIsNone(m["margins"]["math500"])               # gap < 1 point: descriptive
            hw = m["detail"]["aime"]["halfwidth_at"]
            self.assertGreater(hw["1"], hw["32"])                    # more samples, narrower
            sq = self.write(d, "sq", {"aime24": (30, 0.70), "aime25": (30, 0.65), "math500": (200, 0.948)}, 8, rng)
            with redirect_stdout(io.StringIO()) as buf:
                AC.main(["--tasks", "aime24,aime25,math500", "--boot", "300", "--margins", str(mf),
                         "--ref", f"q0={q0}", f"sq={sq}"])
            out = buf.getvalue()
            self.assertIn("non-inferior at m=", out)
            self.assertIn("no margin (descriptive)", out)
        self.assertEqual(AC.holm([0.01, 0.015, 0.02, 0.04], 0.05), [True, True, True, True])
        self.assertEqual(AC.holm([0.01, 0.02, 0.03, 0.04], 0.05), [True, False, False, False])
        self.assertEqual(AC.holm([0.02, 0.02, 0.03, 0.04], 0.05), [False, False, False, False])


if __name__ == "__main__":
    unittest.main(verbosity=2)
