"""Admission sampler and gate invariants. All records are synthetic."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase

from . import contract, space
from .test_runner import record as outcome
from .test_space import record as evidence


def admission(state, generation, focus):
    draws = space.propose(state, generation, 192, "admit", focus=focus)
    return contract.cases(draws, generation, "admit")


def compare(state, points, losses, rescues):
    previous = [outcome(p, i not in rescues) for i, p in enumerate(points)]
    candidate = [outcome(p, i not in losses) for i, p in enumerate(points)]
    return contract.gate(points, previous, candidate, state)


class AdmissionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # Reproduce the audit's all-hit collector schedule without flying.
        state = space.initialize()
        for g in range(3):
            actor = "a" * 64 if g else None
            fit = space.propose(state, g, 160, "fit")
            batch = [evidence(p, g * 1000 + i, actor, teacher=True, student=True)
                     for i, p in enumerate(fit)]
            state = space.advance(state, g, batch, actor)
        cls.state = state
        cls.focus = [p["cell"] for p in fit]
        cls.panel = admission(state, g, cls.focus)

    def test_preassigned_groups_and_quotas(self):
        before = deepcopy(self.state)
        summary = contract.admission_summary(self.panel, self.state)
        self.assertEqual(self.panel, admission(before, 2, self.focus[::-1]))
        self.assertEqual(self.state, before)
        self.assertEqual(summary["coverage_status"], "FULL_QUOTA")
        self.assertEqual(summary["insufficient_cells"], [])
        self.assertEqual(len(summary["sufficient_cells"]), 7)
        self.assertEqual(set(summary["protected_counts"].values()), {10})
        self.assertTrue(set(self.focus) <= set(summary["cell_groups"]))
        self.assertEqual(sum(summary["group_counts"].values()), 192)
        fresh = set(self.state["history"][-1]["new_discovered"])
        for p in self.panel:
            k = p["cell"]
            expected = "core" if self.state["cells"][k]["core"] else "new" if k in fresh else "existing"
            self.assertEqual(p["admission_group"], expected)
            self.assertEqual(p["protected_quota"], 10 if expected == "core" else None)
        for bad in (self.panel[:-1], self.panel[:-1] + self.panel[:1],
                    [dict(self.panel[0], admission_group="forged")] + self.panel[1:]):
            with self.assertRaises(ValueError):
                contract.admission_summary(bad, self.state)
        before["history"][-1]["new_discovered"] = []
        with self.assertRaisesRegex(ValueError, "discovery history"):
            contract.admission_summary(self.panel, before)

    def test_improvement_elsewhere_cannot_mask_new_region_loss(self):
        new = [i for i, p in enumerate(self.panel) if p["admission_group"] == "new"]
        old = [i for i, p in enumerate(self.panel) if p["admission_group"] == "existing"]
        self.assertTrue(0 < len(new) < len(old))
        decision = compare(self.state, self.panel, new, old[:len(new)+1])
        self.assertEqual(decision["candidate_metrics"]["hits"], decision["parent_metrics"]["hits"] + 1)
        self.assertEqual(decision["groups"]["new"]["candidate"]["hits"], 0)
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["reasons"], ["NEW_REGRESSION"])
        reverse = compare(self.state, self.panel, old[:1], new[:2])
        self.assertEqual(reverse["reasons"], ["EXISTING_REGRESSION"])
        self.assertTrue(compare(self.state, self.panel, [], new[:1])["accepted"])

    def test_overflow_rotates_and_vetoes_small_cell_loss(self):
        state = deepcopy(self.state)
        extra = [k for k, c in sorted(state["cells"].items()) if c["witnesses"] and not c["core"]][:15]
        for k in extra:
            state["cells"][k]["ever_mastered"] = True
        panel = admission(state, 2, self.focus)
        summary = contract.admission_summary(panel, state)
        self.assertEqual(summary["coverage_status"], "INSUFFICIENT_EVIDENCE")
        self.assertTrue(summary["insufficient_cells"])
        self.assertEqual(len(summary["protected_counts"]), 22)
        self.assertTrue(set(self.focus) <= set(summary["cell_groups"]))
        self.assertTrue(all(summary["cell_groups"][k] == "historical_mastered" for k in extra))
        small = min(summary["protected_counts"], key=summary["protected_counts"].get)
        loss = [i for i, p in enumerate(panel) if p["cell"] == small]
        gain = [i for i, p in enumerate(panel) if p["cell"] in summary["sufficient_cells"]]
        self.assertTrue(0 < len(loss) < 10)
        decision = compare(state, panel, loss, gain[:len(loss)+1])
        self.assertFalse(decision["accepted"])
        self.assertIn("RETENTION_LOSS:cell_" + small, decision["reasons"])
        self.assertEqual(decision["groups"]["cell_" + small]["candidate"]["hits"], 0)
        # For an unchanged protected set and focus, successive quotas rotate.
        enough = set()
        for g in range(3):
            counts = Counter(p["cell"] for p in space.propose(state, g, 192, "admit", focus=self.focus))
            enough.update(k for k, n in counts.items() if n >= 10)
        self.assertTrue(set(summary["protected_counts"]) <= enough)
        with self.assertRaises(ValueError):
            space.propose(state, 2, 10, "admit", focus=self.focus)

    def test_reward_search_is_not_fit_evidence(self):
        search = space.propose(self.state, 13, 96, "fit")
        panel = admission(self.state, 13, [p["cell"] for p in search])
        stats = contract.admission_summary(panel, self.state)
        self.assertEqual(stats["fit_generation"], 2)
        self.assertEqual(stats["group_counts"]["new"], 0)
        self.assertGreater(stats["group_counts"]["unwitnessed"], 0)
        self.assertGreater(stats["group_counts"]["existing"], 0)
