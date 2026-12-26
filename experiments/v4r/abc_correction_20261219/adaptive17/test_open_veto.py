"""OPEN fresh objectives with disjoint, constraint-only retests. No flight calls."""
from copy import deepcopy
from unittest import TestCase, skipUnless

from . import return_actor as actor, return_rescue as rescue
from .test_curriculum_return_actor import hi, lo, mid, pair

np, pc = actor.np, actor.pc


@skipUnless(actor.SPEC.get("adaptive_projection"), "requires OPEN")
class FreshVeto(TestCase):
    def setUp(self):
        self.mu = np.zeros(pc.OBS_DIM)
        self.sd = np.ones(pc.OBS_DIM)
        self.model = dict(obs_mean=self.mu.tolist(), obs_std=self.sd.tolist())
        shape = [pc.OBS_DIM, pc.HIDDEN, pc.HIDDEN, 6]
        w = pc.init(np.random.default_rng(17), shape)
        self.raw = {h: [np.zeros_like(x).tolist() for x in w] for h in rescue.HEADS}

    def test_same_direction_at_same_observation_is_blocked_for_both_heads(self):
        for head, j in (("plan", 0), ("correction", 2)):
            with self.subTest(head=head):
                good = pair("new", index=j, advantage=.6)
                bad = pair("old", index=j, advantage=-.01)
                args = head, self.raw[head], self.mu, self.sd, [good]
                free, trace = actor.improve(*args)
                self.assertGreater(free[-1][0], 0.)
                safe, proof = actor.improve(*args, veto_only=[bad])
                self.assertEqual(safe, self.raw[head])
                self.assertFalse(proof["changed"])
                self.assertEqual(proof["veto_only"], 1)
                for key in ("n", "cases", "positive", "negative", "informative_cases",
                            "max_case_mass", "modes", "loss_before"):
                    self.assertEqual(proof[key], trace[key])
                scale = (hi-lo if not j else 2*pc.DELTA)[0]
                self.assertAlmostEqual(proof["loss_after"], .6*(.03/scale)**2)
                self.assertEqual((safe, proof), actor.improve(
                    *args, veto_only=[dict(bad, advantage=-4.)]))

    def test_shared_bias_can_be_repaired_without_losing_fresh_descent(self):
        raw = self.raw["plan"]
        raw[0][0][0] = raw[2][0][0] = 1.
        fresh = pair("new")
        veto = pair("old", advantage=-1.)
        fresh["obs"][0], veto["obs"][0] = 1., -1.
        args = "plan", raw, self.mu, self.sd, [fresh]
        free, _ = actor.improve(*args)
        safe, proof = actor.improve(*args, veto_only=[veto])
        obs = np.array([fresh["obs"], veto["obs"]])

        def shift(w):
            logits = pc.forward(list(map(np.asarray, w)), obs)[0]
            return (pc.squash(logits, lo, hi)-mid)/(hi-lo)

        self.assertGreater(shift(free)[1, 0], 1.e-5)
        actual = shift(safe)
        self.assertGreater(actual[0, 0], 1.e-5)
        self.assertLessEqual(actual[1, 0], actor.SPEC["tolerance"])
        self.assertLess(proof["loss_after"], proof["loss_before"])
        self.assertAlmostEqual(proof["loss_after"], (.03/(hi[0]-lo[0])-actual[0, 0])**2)
        self.assertAlmostEqual(proof["max_bad_projection"], max(0., actual[1, 0]))

    def test_joint_veto_cannot_recruit_unexplored_correction_columns(self):
        # An unconstrained joint projection could buy a positive q step by
        # changing morph. Only the two fresh pressure axes may be adjusted.
        prev = mid.copy()
        prev[3] = .001
        raw = self.raw["correction"]
        raw[3][0] = .8
        rows = [pair(k, index=2, j=j, base=prev, prev=prev) for j, k in enumerate(("q", "other"))]
        veto = pair("old", index=2, base=prev, prev=prev, advantage=-.1)
        veto["action"][3] += .08
        safe, proof = actor.improve("correction", raw, self.mu, self.sd, rows, veto_only=[veto])
        self.assertTrue(proof["changed"])
        self.assertEqual(safe[:-2], raw[:-2])
        for i in (-2, -1):
            np.testing.assert_array_equal(np.asarray(safe[i])[..., 2:], np.asarray(raw[i])[..., 2:])
        z = pc.forward(list(map(np.asarray, safe)), np.array([veto["obs"]]))[0][0]
        delta = pc.squash(z, -pc.DELTA, pc.DELTA)
        shift = (np.clip(prev+delta, lo, hi)-prev)/(2*pc.DELTA)
        direction = (veto["action"]-prev)/(2*pc.DELTA)
        direction /= np.linalg.norm(direction)
        self.assertLessEqual(direction @ shift, actor.SPEC["tolerance"])
        self.assertGreater(shift[1], 0.)
        self.assertLess(proof["loss_after"], proof["loss_before"])

    def test_weights_use_fresh_slice_and_route_only_negative_retests(self):
        fresh = [pair("one"), pair("two", index=2)]
        negative = pair("old", index=2, advantage=-.5)
        positive = [pair("old_plan", change=-.04, advantage=4.),
                    pair("old_corr", index=2, j=3, advantage=4.)]
        examples = fresh + [negative] + positive
        before = deepcopy((self.raw, examples))
        free, _ = rescue.weights(self.raw, self.model, fresh, 2)
        safe, proof = rescue.weights(self.raw, self.model, examples, 2)
        self.assertEqual((safe, proof), rescue.weights(self.raw, self.model, fresh+[negative], 2))
        self.assertEqual(safe["plan"], free["plan"])
        self.assertNotEqual(safe["plan"], self.raw["plan"])
        self.assertNotEqual(safe["correction"], free["correction"])
        self.assertEqual(safe["correction"], self.raw["correction"])
        self.assertEqual(proof["correction"]["veto_only"], 1)
        for h in rescue.HEADS:
            self.assertEqual((proof[h]["n"], proof[h]["negative"]), (1, 0))
        self.assertEqual(before, (self.raw, examples))
        empty, stats = rescue.weights(self.raw, self.model, [negative]+positive, 0)
        self.assertEqual(empty, self.raw)
        for h in rescue.HEADS:
            self.assertEqual(stats[h]["n"], 0)
            self.assertIsNone(stats[h]["loss_before"])

    def test_reject_overlap_nonnegative_wrong_source_and_invalid_slices(self):
        fresh = pair("new")
        veto = pair("old", advantage=-1.)
        args = "plan", self.raw["plan"], self.mu, self.sd, [fresh]
        for invalid in ([dict(veto, case_id="new")], [dict(veto, advantage=0.)],
                        [dict(veto, advantage=.1)], [dict(veto, split="hold")],
                        [pair("old", index=2, advantage=-1.)], [veto, veto]):
            with self.subTest(veto=invalid), self.assertRaises(ValueError):
                actor.improve(*args, veto_only=invalid)
        for kw in (dict(retention={}), dict(joint=object())):
            with self.assertRaises(ValueError):
                actor.improve(*args, veto_only=[veto], **kw)
        for n in (-1, 3, True, 1.):
            with self.subTest(n=n), self.assertRaises(ValueError):
                rescue.weights(self.raw, self.model, [fresh, veto], n)
        with self.assertRaises(ValueError):
            rescue.weights(self.raw, self.model, [fresh, dict(veto, case_id="new")], 1)
        with self.assertRaises(ValueError):
            rescue.weights({"plan": self.raw["plan"]}, self.model, [fresh], 1)
