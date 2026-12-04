"""CPU tests of the blind fixed-code knapsack (edit_code/extra/allocators.allocate) after the 2026-12-04 budget fix.

The first version rounded every unit's upgrade bytes UP to 1 MiB against a capacity rounded down, so a budget that is
met by upgrading every unit (W4: the budget is Q_0's bytes) was unreachable: every allocator config came out 34-222
MiB under budget and the {3,4}-bit g128 cell could not return Q_0. These tests use the full-size Qwen3.8-27B-like
synthetic spec in the packed action space (304 units, as on the server) and a synthetic damage proxy.

  T1  bits {3,4}, g128, budget = Q_0's bytes -> exactly Q_0 (also with the old 1 MiB DP resolution: the repair alone)
  T2  every grid cell: no single unit can move to a lower-damage option that fits in the exact bytes left
  T3  W3 (budget = 3-bit g128 where it packs, 4 bit elsewhere; bits {3,4}) stays feasible and satisfies T2
  T4  fixed groups (the distilled recipe's form) are kept and the result fits

Run:  eval/.venv/bin/python -I edit_code/tests/test_allocators.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from edit_code.allocation import _units  # noqa: E402
from edit_code.extra import allocators as A  # noqa: E402
from edit_code.quant import schema, sizes  # noqa: E402
from edit_code.quant.spec import synthetic_spec  # noqa: E402

SPACE = dict(schema.DEFAULT_ACTION_SPACE, packed=True, quantizers=["rtn", "gptq"], embed=["bf16"], lm_head=["bf16"])
GRID_BITS = ([3, 4], [3, 4, 8], [2, 3, 4, 8], [2, 3, 4, 8, 16])
GRID_GS = ([128], [64, 128], [32, 64, 128])


def uniform(bits: int) -> dict:
    return {"default": {"bits": bits, "group_size": 128, "quantizer": "gptq"}, "groups": {}, "embed": "bf16",
            "lm_head": "bf16"}


class TestAllocate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = synthetic_spec()
        cls.groups = cls.spec.groups()
        cls.units = _units(cls.spec, True)

        def dmg(key, b, g):          # monotone in bits and group size, larger for deeper layers
            if b >= 16:
                return 0.0
            n = sum(m.shape[0] * m.shape[1] for m in cls.groups[key])
            return n * 2.0 ** -b * (1 + 0.5 * g / 128) * (1 + int(key.split(".")[0]) / 64)
        cls.dmg = staticmethod(dmg)

    def norm(self, cfg):
        return schema.normalize(cfg, self.spec, SPACE)

    def gib(self, cfg) -> float:
        return sizes.config_bytes(self.norm(cfg), self.spec)["gib"]

    def improving_move(self, cfg, budget_gib, bits, gss):
        """A single-unit move to a lower-damage allowed option that fits the exact bytes left, else None. Computed
        here from sizes / schema directly, not from allocators' own option lists."""
        norm = self.norm(cfg)
        slack = (budget_gib - sizes.config_bytes(norm, self.spec)["gib"]) * 2 ** 30
        opts = [(16, 0)] if 16 in bits else []
        opts += [(b, g) for b in bits if b < 16 for g in gss]
        for u in self.units:
            mods = [m for k in u for m in self.groups[k]]
            cur = norm["groups"][u[0]]
            cb, cg = int(cur["bits"]), int(cur.get("group_size") or 128)
            cur_s = {"bits": 16} if cb >= 16 else {"bits": cb, "group_size": cg, "quantizer": "gptq"}
            cur_bytes = sizes.modules_bytes(mods, cur_s, self.spec.weight_dtype_bytes)
            cur_d = sum(self.dmg(k, cb, cg) for k in u)
            for b, g in opts:
                s = {"bits": 16} if b >= 16 else {"bits": b, "group_size": g, "quantizer": "gptq"}
                if b < 16 and schema.setting_packable(mods, s):
                    continue
                d = sum(self.dmg(k, b, g) for k in u)
                extra = sizes.modules_bytes(mods, s, self.spec.weight_dtype_bytes) - cur_bytes
                if d < cur_d * (1 - 1e-12) and extra <= slack:
                    return u, (b, g), extra, slack
        return None

    def test_t1_q0_budget_returns_q0(self):
        bud = self.gib(uniform(4))
        q0 = self.norm(uniform(4))["groups"]
        for res in (1.0, 1 / 16):
            cfg = A.allocate(self.spec, SPACE, bud, self.dmg, bits=[3, 4], group_sizes=[128], res_mib=res)
            got = self.norm(cfg)["groups"]
            diff = [k for k in self.spec.group_keys() if got[k] != q0[k]]
            self.assertEqual(diff, [], f"res {res}: {len(diff)} groups differ from Q_0, e.g. {diff[:3]}")

    def test_t2_no_affordable_improving_move(self):
        bud = self.gib(uniform(4))
        for bits in GRID_BITS:
            for gss in GRID_GS:
                cfg = A.allocate(self.spec, SPACE, bud, self.dmg, bits=bits, group_sizes=gss)
                self.assertLessEqual(self.gib(cfg), bud + A.BUDGET_TOL_GIB, f"{bits} {gss}")
                self.assertIsNone(self.improving_move(cfg, bud, bits, gss), f"{bits} {gss}")

    def test_t3_w3_budget(self):
        # W3 in the packed format: 3 bit g128 wherever it packs (gdn_ba's 48 rows do not), 4 bit there
        g3 = {"bits": 3, "group_size": 128, "quantizer": "gptq"}
        w3 = uniform(3)
        for u in self.units:
            if schema.setting_packable([m for k in u for m in self.groups[k]], g3):
                w3["groups"].update({k: {"bits": 4, "group_size": 128, "quantizer": "gptq"} for k in u})
        self.assertTrue(w3["groups"])
        bud = self.gib(w3)
        cfg = A.allocate(self.spec, SPACE, bud, self.dmg, bits=[3, 4], group_sizes=[128])
        self.assertEqual(self.norm(cfg)["groups"], self.norm(w3)["groups"])   # the cheapest packable config only
        cfg = A.allocate(self.spec, SPACE, bud, self.dmg, bits=[2, 3, 4, 8], group_sizes=[64, 128])
        self.assertLessEqual(self.gib(cfg), bud + A.BUDGET_TOL_GIB)
        self.assertIsNone(self.improving_move(cfg, bud, [2, 3, 4, 8], [64, 128]))

    def test_t4_fixed_groups_kept(self):
        bud = self.gib(uniform(4))
        fixed = {f"{i}.gate_up": {"bits": 3, "group_size": 128, "quantizer": "gptq"} for i in range(16)}
        cfg = A.allocate(self.spec, SPACE, bud, self.dmg, bits=[4], group_sizes=[32, 64, 128], fixed=fixed)
        got = self.norm(cfg)["groups"]
        for k in fixed:
            self.assertEqual((got[k]["bits"], got[k]["group_size"]), (3, 128), k)
        self.assertLessEqual(self.gib(cfg), bud + A.BUDGET_TOL_GIB)
        # the bytes freed by the fixed 3-bit groups are spent: under budget by less than the cheapest g128 -> g64 step
        self.assertLess((bud - self.gib(cfg)) * 2 ** 30, 2 ** 20)

    def test_repair_exact_unit(self):
        # two units, one free byte each way: the repair takes the best drop per byte that fits
        u = [[(10.0, 5.0, "a0"), (12.0, 1.0, "a1")], [(10.0, 5.0, "b0"), (11.0, 4.0, "b1")]]
        chosen, left = A.repair_exact(u, [0, 0], 2.5)
        self.assertEqual(chosen, [1, 0])                          # 4 per 2 bytes beats 1 per byte; then 0.5 left
        self.assertAlmostEqual(left, 0.5)
        chosen, _ = A.repair_exact(u, [0, 0], 3.0)
        self.assertEqual(chosen, [1, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
