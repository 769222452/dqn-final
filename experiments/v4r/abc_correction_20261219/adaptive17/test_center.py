"""Opt-in Center17 sampler and admission checks using synthetic outcomes only."""
from collections import Counter
from math import nextafter
import os
import unittest
from unittest.mock import Mock, call

from . import space

if os.environ.get("ADAPTIVE17_PROFILE") == "center":
    from . import contract
    from .test_runner import record


CELLS = {
    "r00v00": (2225, 2250, 1400, 1450),
    "r00v01": (2225, 2250, 1450, 1500),
    "r01v00": (2250, 2275, 1400, 1450),
    "r01v01": (2250, 2275, 1450, 1500),
}
ACTOR = "a" * 64


def collect(points, actor):
    return [dict(p, teacher=dict(row=record(p, hit=i % 3 != 0)),
                 student=dict(row=record(p, actor=actor)) if actor else None)
            for i, p in enumerate(points)]


@unittest.skipUnless(os.environ.get("ADAPTIVE17_PROFILE") == "center", "set ADAPTIVE17_PROFILE=center")
class CenterTests(unittest.TestCase):
    def test_protected_grid_without_priors(self):
        self.assertTrue(space.CENTER_ONLY)
        self.assertEqual(space.BOUNDS, (2225, 2275, 1400, 1500))
        self.assertEqual(space.SHAPE, (2, 2))
        self.assertEqual(space.STEP, (25, 50))
        self.assertEqual(space.PER_CELL, 168)
        state = space.initialize()
        self.assertEqual(state["prior_sources"], {})
        self.assertEqual(state["overlaps"], [])
        self.assertEqual(set(state["cells"]), set(CELLS))
        for key, (a, b, x, y) in CELLS.items():
            cell = state["cells"][key]
            self.assertEqual(cell["bounds"], [a, b, x, y])
            self.assertTrue(cell["core"])
            self.assertEqual((cell["prior"], cell["evidence"], cell["status"]), ([], [], "UNKNOWN"))
            self.assertEqual(space.locate(a, x), key)
            # Force both uniform draws to round onto their upper endpoints.
            rng = Mock()
            rng.uniform.side_effect = [b, y]
            p = space._draw(rng, state["cells"], key, "center")
            self.assertEqual(rng.uniform.call_args_list, [call(a, b), call(x, y)])
            xy = p["range_km"], p["speed_mps"]
            self.assertEqual(xy, (nextafter(b, a), nextafter(y, x)))
            self.assertEqual(space.locate(*xy), key)
        for xy in [(2224.99, 1450), (2275, 1450), (2250, 1399.99), (2250, 1500)]:
            with self.assertRaises(ValueError):
                space.locate(*xy)

    def test_full_schedule_is_balanced_fresh_and_repeatable(self):
        self.assertEqual(contract.SPEC["round_limit"], 12)
        budgets = contract.SPEC["budgets"]
        self.assertEqual((budgets["cells"], budgets["independent_per_cell"]), (4, 168))
        self.assertEqual((budgets["fit"], budgets["hold"], budgets["admit"]), (160, 32, 192))
        self.assertEqual(budgets["refresh_per_cell"], 20)
        registry = set()

        def panel(draws, g, split, per_cell):
            self.assertEqual(Counter(p["cell"] for p in draws), dict.fromkeys(CELLS, per_cell))
            points = contract.cases(draws, g, split)
            contract.claim(points, registry)
            for p in points:
                s, v = p["range_km"], p["speed_mps"]
                a, b, x, y = CELLS[p["cell"]]
                self.assertTrue(a <= s < b and x <= v < y)
                self.assertEqual((p["anchor"], p["origin"], p["direction"]), (None, None, None))
                case = p["case"]
                self.assertEqual((case["target"]["range_km"], case["target"]["speed_mps"]), (s, v))
                self.assertEqual(case["scenario"]["level"], "L2")
                self.assertEqual(case["scenario_id"], f'L2_{case["scenario"]["seed"]}')
            return points

        sealed = space.independent()
        panel(sealed, 0, "final", 168)
        state = space.initialize()
        for g in range(13):
            with self.subTest(generation=g):
                for split, n in [("fit", 160), ("hold", 32)]:
                    draws = space.propose(state, g, n, split)
                    # Previous hits and misses must never concentrate these draws.
                    self.assertEqual(draws, space.propose(space.initialize(), g, n, split))
                    self.assertEqual({p["source"] for p in draws}, {"center"})
                    points = panel(draws, g, split, n // 4)
                    if split == "fit":
                        fit = points
                actor = ACTOR if g else None
                state = space.advance(state, g, collect(fit, actor), actor)
                focus = [p["cell"] for p in fit]
                draws = space.propose(state, g, 192, "admit", focus=focus)
                self.assertEqual(draws, space.propose(state, g, 192, "admit", focus=focus[::-1]))
                checks = panel(draws, g, "admit", 48)
                plan = contract.admission_summary(checks, state)
                self.assertEqual(plan["protected_counts"], dict.fromkeys(CELLS, 48))
                self.assertEqual(plan["cell_groups"], dict.fromkeys(CELLS, "core"))
                self.assertEqual(plan["coverage_status"], "FULL_QUOTA")
                state = space.after_admission(state, ACTOR)
                self.assertEqual(state["stop"], g == 12)
        refresh = space.confirmation(state, 20)
        self.assertEqual(refresh, space.confirmation(state, 20))
        panel(refresh, 13, "refresh", 20)
        self.assertEqual(sealed, space.independent())
        self.assertEqual(len(registry), 2 * (672 + 13 * (160 + 32 + 192) + 80))

    def test_no_search_or_external_proposal(self):
        self.assertIsNone(contract.SPEC["ars"])
        self.assertNotIn("ars_if_accepted", contract.SPEC["final_methods"])
        state = space.initialize()
        draws = space.propose(state, 0, 160, "fit")
        with self.assertRaises(ValueError):
            space.propose(state, 13, 96, "fit")
        with self.assertRaises(ValueError):
            contract.cases(draws[:96], 13, "search")
        with self.assertRaises(ValueError):
            contract.shifted({}, [0.] * 6, "no-ars")
        with self.assertRaises(ValueError):
            contract.cases([dict(draws[0], range_km=2275)] + draws[1:], 0, "fit")
        with self.assertRaises(ValueError):
            space.propose(state, 0, 192, "admit", focus=list(CELLS)[:-1])
        records = collect(contract.cases(draws, 0, "fit"), None)
        with self.assertRaises(ValueError):
            space.advance(state, 0, [dict(records[0], source="frontier")] + records[1:], None)

    def test_paired_gate_vetoes_a_loss_in_any_cell(self):
        state = space.initialize()
        fit = contract.cases(space.propose(state, 0, 160, "fit"), 0, "fit")
        state = space.advance(state, 0, collect(fit, None), None)
        points = contract.cases(space.propose(state, 0, 192, "admit", focus=list(CELLS)), 0, "admit")
        perfect = [record(p) for p in points]
        self.assertFalse(contract.gate(points, perfect, perfect, state)["accepted"])
        with self.assertRaises(ValueError):
            contract.gate(points, perfect, perfect[::-1], state)
        with self.assertRaises(ValueError):
            contract.admission_summary([dict(points[0], protected_quota=47)] + points[1:], state)
        for cell in CELLS:
            # One lost hit out of 48 exceeds two percentage points even if two others improve.
            loss = next(i for i, p in enumerate(points) if p["cell"] == cell)
            gains = [i for i, p in enumerate(points) if p["cell"] != cell][:2]
            parent = [record(p, i not in gains) for i, p in enumerate(points)]
            candidate = [record(p, i != loss) for i, p in enumerate(points)]
            self.assertTrue(contract.gate(points, parent, perfect, state)["accepted"])
            decision = contract.gate(points, parent, candidate, state)
            self.assertGreater(decision["candidate_metrics"]["mean_G"], decision["parent_metrics"]["mean_G"])
            self.assertFalse(decision["accepted"])
            self.assertIn("RETENTION_LOSS:cell_" + cell, decision["reasons"])
