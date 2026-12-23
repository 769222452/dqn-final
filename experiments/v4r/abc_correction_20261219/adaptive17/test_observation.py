"""Synthetic evidence for policy-specific coverage and retest accounting."""
import json
import unittest

from . import space
from .test_space import A, B, point, record


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.cell = space.locate(2451, 1701)
        self.state = space.advance(space.initialize(), 0, [record(point(2451, 1701), 1, teacher=True)], None)

    def collect(self, actor, n, hits=0):
        g = self.state["generation"] + 1
        records = [record(point(2452+i, 1701+g), g*100+i, actor, student=i < hits) for i in range(n)]
        if not records:
            records = [record(point(2301, 1601+g), g*100, actor)]
        self.state = space.advance(self.state, g, records, actor)
        cell = self.state["cells"][self.cell]
        self.assertEqual(cell["observed_n"], n)
        self.assertEqual(cell["history"][-1]["policy_hash"], actor)
        return cell, self.state["history"][-1]

    def test_no_observation_and_small_sample_do_not_imply_loss_or_gain(self):
        self.assertIn(self.cell, self.state["history"][-1]["never_observed"])
        initial, h = self.collect(A, 10, 9)
        self.assertEqual(h["first_mastered"], [self.cell])
        self.assertNotIn(self.cell, h["never_observed"])
        _, h = self.collect(B, 0)
        self.assertIn(self.cell, h["not_retested"])
        self.assertEqual(h["lost_mastered"], [])
        small, h = self.collect(B, 4, 4)
        self.assertIn(self.cell, h["insufficient"])
        self.assertEqual(h["lost_mastered"], [])
        self.assertTrue(small["last_assessed_mastered"])
        self.assertEqual(small["last_assessment"], initial["last_assessment"])
        self.state = json.loads(json.dumps(self.state))
        recovered, h = self.collect(B, 6, 6)
        self.assertEqual((recovered["status"], recovered["student_n"]), ("MASTERED", 10))
        self.assertEqual(recovered["last_assessment"]["policy_hash"], B)
        self.assertEqual(h["new_mastered"], [])
        self.assertEqual(h["reacquired_mastered"], [])
        self.assertEqual(h["stagnant"], 3)

    def test_repeated_below_threshold_and_actor_replay_do_not_repeat_events(self):
        self.collect(A, 10, 10)
        self.collect(B, 0)
        self.collect(B, 9, 8)
        dropped, h = self.collect(B, 1)
        self.assertEqual((dropped["observation"], dropped["student_hits"]), ("BELOW_THRESHOLD", 8))
        self.assertEqual(h["lost_mastered"], [self.cell])
        _, h = self.collect(B, 2)
        self.assertEqual(h["lost_mastered"], [])
        replay, h = self.collect(A, 0)
        self.assertEqual((replay["status"], replay["observation"]), ("MASTERED", "NOT_RETESTED"))
        self.assertEqual(replay["last_assessment"]["policy_hash"], B)
        self.assertEqual(h["new_mastered"], [])
        fresh, h = self.collect(A, 1, 1)
        self.assertEqual(fresh["mastery_event"], "REACQUIRED")
        self.assertEqual(h["new_mastered"], [self.cell])
        self.assertEqual(h["reacquired_mastered"], [self.cell])
        self.assertEqual(h["first_mastered"], [])
        _, h = self.collect(A, 1, 1)
        self.assertEqual(h["new_mastered"], [])

    def test_refresh_uses_only_frozen_actor_retests(self):
        self.collect(A, 10, 10)
        self.collect(B, 0)
        panel = [dict(record(p, 9000+i, A, student=i < 9, failed=i == 9, split="refresh"), generation=13)
                 for i, p in enumerate(space.confirmation(self.state, 10))]
        with self.assertRaises(ValueError):
            space.refresh(self.state, panel, B)
        new = space.refresh(self.state, panel, A)
        c = new["cells"][self.cell]
        self.assertEqual(c["last_assessment"], dict(policy_hash=A, stage="refresh", generation=13,
                                                    mastered=False, n=10, hits=9, failed=1))
        self.assertEqual(c["observed_n"], 10)
        self.assertEqual(new["history"][-1]["lost_mastered"], [self.cell])
        self.assertEqual(c["evidence"], self.state["cells"][self.cell]["evidence"])
