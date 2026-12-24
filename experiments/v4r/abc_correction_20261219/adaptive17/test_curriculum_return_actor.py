"""Unit checks of the real student representation without any flight calls."""
import json
from copy import deepcopy
from unittest import TestCase

from . import return_actor as m

np, pc = m.np, m.pc
lo, hi = pc.bounds(m.c.CFG)
mid = (lo+hi)/2


def pair(case="A", index=0, j=0, change=.03, advantage=1., prev=None, base=None):
    prev = (mid.copy() if index else None) if prev is None else prev
    b = mid.copy() if base is None else base.copy()
    a = b.copy()
    a[j] += change
    obs = np.zeros(pc.OBS_DIM)
    obs[3] = index*pc.CYCLE/1200.
    obs[-6:] = pc.U0 if not index else prev
    return dict(case_id=case, index=index, obs=obs.tolist(), base=b.tolist(), action=a.tolist(),
                prev=None if not index else prev.tolist(), advantage=advantage)


class ReturnActorTests(TestCase):
    def setUp(self):
        self.mean = np.zeros(pc.OBS_DIM)
        self.std = np.ones(pc.OBS_DIM)
        self.rng = np.random.default_rng(101)
        self.params = pc.init(self.rng, [pc.OBS_DIM, pc.HIDDEN, pc.HIDDEN, 6])
        self.weights = [np.zeros_like(v).tolist() for v in self.params]

    def update(self, examples, head="plan"):
        old = deepcopy((self.weights, examples))
        out, info = m.improve(head, self.weights, self.mean, self.std, examples)
        self.assertEqual(old, (self.weights, examples))
        self.assertEqual(out[:-2], self.weights[:-2])
        self.assertEqual(m.c.digest(out), info["after_sha256"])
        self.assertEqual(out != self.weights, info["changed"])
        self.assertLessEqual(info["logit_bound"], m.SPEC["max_logit_change"]+1e-12)
        self.assertLessEqual(info["max_retained_shift"], info["logit_bound"]/4+1e-12)
        self.assertLessEqual(info["max_bad_projection"], m.SPEC["tolerance"])
        json.dumps(info, allow_nan=False)
        return out, info

    def test_sign_reversal_handles_both_heads_and_unchanged_axes(self):
        # The DAgger fit is between the two compared plans.
        for i, head in ((0, "plan"), (6, "correction")):
            b = mid.copy()
            b[0] -= .02
            for sign in (-1, 1):
                out, info = self.update([pair(index=i, base=b, change=.04, advantage=sign)], head)
                self.assertGreater(sign*out[-1][0], 0.)
                self.assertEqual(out[-1][1:], self.weights[-1][1:])
                self.assertLess(info["loss_after"], info["loss_before"])

    def test_empty_zero_and_negative_at_baseline_take_no_step(self):
        for examples in ([], [pair(advantage=0.)], [pair(advantage=-1.)]):
            out, info = self.update(examples)
            self.assertEqual(out, self.weights)
            self.assertEqual(info["parameter_l2"], 0.)
        row = pair()
        self.assertEqual(self.update([row])[0],
                         self.update([row, pair(change=-.04, advantage=0.)])[0])

    def test_correction_uses_prior_and_box_not_absolute_target(self):
        prev = mid.copy()
        prev[3] = .02
        example = pair(index=3, j=3, change=-.02, prev=prev, base=prev)
        _, _, b, a, lower, _, _ = m._pairs("correction", [example])[0]
        self.assertAlmostEqual(b[3], .5)
        self.assertAlmostEqual(a[3], .4)
        self.assertAlmostEqual(a[3], lower[3])
        out, _ = self.update([example], "correction")
        y = pc.squash(np.array(out[-1]), -pc.DELTA, pc.DELTA)
        self.assertTrue(0. < np.clip(prev+y, lo, hi)[3] < .02)
        # A raw correction well beyond the lower bound already maps to the
        # preferred intervention. Do not pull it towards a fake raw delta.
        self.weights[-1][3] = -12.
        self.assertFalse(self.update([example], "correction")[1]["changed"])

    def test_opposite_actions_at_one_state_do_not_cancel_sign_information(self):
        rows = [pair(change=.05), pair(change=-.05, advantage=-1.)]
        out, info = self.update(rows)
        self.assertGreater(out[-1][0], 0.)
        self.assertEqual((info["positive"], info["negative"]), (1, 1))
        self.assertEqual((out, info), self.update(rows[::-1]))
        # Positive farther out, harmful closer in, same direction. Do not
        # slide into the harmful action on the strength of the farther one.
        rows[1]["action"][0] = mid[0]+.01
        self.assertEqual(self.weights, self.update(rows)[0])

    def test_duplicate_guard_and_equal_case_budget(self):
        rows = [pair(change=d) for d in (.04, .05, .06, .08)]
        rows.append(pair(case="B", change=-.04))
        _, info = self.update(rows)
        self.assertEqual(info["informative_cases"], 2)
        self.assertEqual(info["max_case_mass"], .5)
        with self.assertRaises(ValueError):
            self.update(rows + [rows[0]])
        with self.assertRaises(ValueError):
            self.update([rows[0], dict(rows[1], base=(mid+.001).tolist())])

    def test_joint_intervention_is_one_evidence_unit(self):
        rows = []
        for q, w in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            row = pair(change=.06*q, advantage=1. if q == w == 1 else -1.)
            row["action"][3] += .2*w
            rows.append(row)
        out, info = self.update(rows)
        self.assertTrue(info["changed"])
        shift = pc.squash(np.array(out[-1]), 0., 1.) - .5
        self.assertTrue((shift[[0, 3]] > 0.).all())
        for row in rows:
            direction = (np.array(row["action"])-mid)/(hi-lo)
            if row["advantage"] < 0.:
                self.assertLessEqual(direction @ shift, 1e-12)
            else:
                self.assertGreater(direction @ shift, 0.)

    def test_negative_guard_rechecks_after_physical_clipping(self):
        prev = mid.copy()
        prev[3] = .001
        rows = [pair(index=2, prev=prev, base=prev, change=.06),
                pair(index=2, prev=prev, base=prev, j=3, change=-.001),
                pair(index=2, prev=prev, base=prev, change=.06, advantage=-1.)]
        rows[-1]["action"][3] += .1
        out, _ = self.update(rows, "correction")
        delta = pc.squash(np.array(out[-1]), -pc.DELTA, pc.DELTA)
        shift = (np.clip(prev+delta, lo, hi)-prev)/(2*pc.DELTA)
        bad = (np.array(rows[-1]["action"])-prev)/(2*pc.DELTA)
        self.assertLessEqual(bad @ shift, 1e-12)

    def test_nonzero_features_and_global_trust_bound(self):
        self.params[-2][:] = 0.
        self.weights = [v.tolist() for v in self.params]
        self.mean[:] = .3
        self.std[:] = .5
        rows = [pair(case="A"), pair(case="B", change=-.03)]
        rows[0]["obs"][0] = 2.
        rows[1]["obs"][0] = -2.
        out, info = self.update(rows)
        self.assertTrue(info["changed"])
        x = (np.array([r["obs"] for r in rows])-self.mean)/self.std
        new = list(map(np.asarray, out))
        z = pc.forward(new, x)[0]
        self.assertGreater(z[0, 0], 0.)
        self.assertLess(z[1, 0], 0.)
        x = self.rng.normal(0., 1e3, (128, pc.OBS_DIM))
        shifts = pc.forward(new, x)[0] - pc.forward(self.params, x)[0]
        self.assertLessEqual(np.abs(shifts).max(), info["logit_bound"]+1e-12)

    def test_return_magnitude_and_saturation(self):
        small = self.update([pair(advantage=.01)])[1]
        large = self.update([pair(advantage=1.)])[1]
        self.assertLess(small["parameter_l2"], large["parameter_l2"])
        self.assertEqual(large, self.update([pair(advantage=5.)])[1])
        self.weights[-1][0] = -1000.
        with np.errstate(over="raise"):
            _, info = self.update([pair()])
        self.assertFalse(info["changed"])
        self.assertEqual(info["max_retained_shift"], 0.)

    def test_protocol_drift_is_an_error(self):
        r = pair()
        for head, row in (
                ("other", r), ("correction", r), ("plan", pair(index=1)),
                ("plan", dict(r, prev=pc.U0.tolist())), ("plan", dict(r, split="hold")),
                ("plan", pair(change=0.)), ("plan", pair(change=1.)),
                ("plan", pair(advantage=float("nan"))), ("plan", pair(advantage=True)),
                ("correction", pair(index=25)), ("correction", pair(index=1, change=.081)),
                ("correction", dict(pair(index=1), prev=(mid+.01).tolist())),
                ("correction", dict(pair(index=2), obs=pair(index=1)["obs"]))):
            with self.subTest(head=head, row=row), self.assertRaises(ValueError):
                self.update([row], head)
        self.std[0] = 0.
        with self.assertRaises(ValueError):
            self.update([r])
