"""Measured-plan selection at the retained-output boundary, with no flights."""
from copy import deepcopy
from itertools import permutations
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import return_actor as actor
from .test_curriculum_return_actor import pair

np, pc = actor.np, actor.pc
lo, hi = pc.bounds(actor.c.CFG)
mid = (lo+hi)/2.


@skipUnless("mode_selection" in actor.SPEC, "Open return modes")
class MeasuredModes(TestCase):
    def setUp(self):
        self.mean = np.zeros(pc.OBS_DIM)
        self.std = np.ones(pc.OBS_DIM)
        sizes = [pc.OBS_DIM, pc.HIDDEN, pc.HIDDEN, 6]
        self.w = [np.zeros_like(x).tolist() for x in pc.init(np.random.default_rng(11), sizes)]

    def improve(self, rows, head="plan"):
        return actor.improve(head, self.w, self.mean, self.std, rows)

    def test_four_equal_axial_wins_pick_one_measured_plan(self):
        rows = [pair(j=j, change=d, advantage=1.4)
                for j, d in ((0, .06), (0, -.06), (3, .2), (3, -.2))]
        original = deepcopy(rows)
        out, info = self.improve(rows)
        modes = info["modes"]
        self.assertEqual((modes["states"], modes["multiple_positive"],
                          modes["discarded_positive"]), (1, 1, 3))
        pick, = modes["chosen"]
        self.assertEqual(pick["action"], rows[1]["action"])
        self.assertEqual(pick["top_ties"], 4)
        self.assertEqual(pick["axes"], [0, 3])
        self.assertEqual(info["positive"], 4)
        self.assertEqual(info["max_case_mass"], 1.)
        self.assertAlmostEqual(info["loss_before"], .5*(.06/(hi[0]-lo[0]))**2)
        self.assertLess(out[-1][0], 0.)
        self.assertEqual(out[-1][1:], self.w[-1][1:])
        self.assertLess(info["loss_after"], info["loss_before"])
        for order in permutations(rows):
            self.assertEqual((out, info), self.improve(iter(order)))
        self.assertEqual(rows, original)

    def test_one_joint_target_and_all_negative_guards(self):
        # The largest raw advantage wins even when capping ties the masses.
        rows = []
        for q, w, advantage in ((1, -1, 1.4), (-1, 1, 1.2), (1, 1, -.1), (-1, -1, -.2)):
            row = pair(change=q*.06, advantage=advantage)
            row["action"][3] += w*.2
            rows.append(row)
        out, info = self.improve(rows)
        pick, = info["modes"]["chosen"]
        self.assertEqual(pick["action"], rows[0]["action"])
        self.assertEqual(pick["top_ties"], 1)
        self.assertEqual(info["negative"], 2)
        shift = pc.squash(np.array(out[-1]), 0., 1.)-.5
        self.assertGreater(shift[0], 0.)
        self.assertLess(shift[3], 0.)
        for row in rows[2:]:
            direction = (np.array(row["action"])-mid)/(hi-lo)
            direction /= np.linalg.norm(direction)
            self.assertLessEqual(direction @ shift, actor.SPEC["tolerance"])

    def test_disjoint_positives_do_not_splice_axes_or_copy_imitation_drift(self):
        q, w = pair(change=.05, advantage=.7), pair(j=3, change=.15, advantage=.8)
        # A positive q step was measured but the selected w winner holds q.
        self.w[-1][0] = .08
        out, info = self.improve([q, w])
        self.assertEqual(info["modes"]["chosen"][0]["action"], w["action"])
        self.assertLess(out[-1][0], self.w[-1][0])
        self.assertGreater(out[-1][3], 0.)
        self.assertAlmostEqual(info["max_case_mass"], .75)

    def test_nearest_tied_plan_uses_clipped_correction_and_separate_indices(self):
        prev = mid.copy()
        prev[3] = .01
        self.w[-1][3] = -4.
        rows = [pair(index=i, prev=prev, base=prev, j=3, change=d)
                for i in (4, 3) for d in (.1, -.01)]
        out, info = self.improve(rows, "correction")
        self.assertEqual(out, self.w)
        self.assertEqual(info["informative_cases"], 1)
        self.assertEqual(info["modes"]["states"], 2)
        self.assertEqual([p["index"] for p in info["modes"]["chosen"]], [3, 4])
        for pick in info["modes"]["chosen"]:
            self.assertEqual(pick["action"][3], 0.)
        self.assertEqual(info["loss_before"], 0.)

    def test_guard_cannot_be_bypassed_by_alternate_winners(self):
        rows = [pair(change=.05), pair(change=.06, advantage=.2),
                pair(change=.01, advantage=-.01)]
        out, info = self.improve(rows)
        self.assertEqual(out, self.w)
        self.assertEqual(info["modes"]["multiple_positive"], 1)
        self.assertLessEqual(info["max_bad_projection"], actor.SPEC["tolerance"])

    def test_uncontested_states_reproduce_previous_weights_and_solver_trace(self):
        old = {k:v for k, v in actor.SPEC.items() if k != "mode_selection"}
        good = pair(change=.04)
        bad = pair(change=-.04, advantage=-.25)
        tie = pair(j=3, change=.1, advantage=0.)
        for rows in ([], [tie], [good], [bad], [good, bad, tie], [good, dict(bad, case_id="B")]):
            out, info = self.improve(rows)
            modes = info.pop("modes")
            self.assertEqual(modes["multiple_positive"], 0)
            with patch.dict(actor.SPEC, old, clear=True):
                self.assertEqual((out, info), self.improve(rows))
