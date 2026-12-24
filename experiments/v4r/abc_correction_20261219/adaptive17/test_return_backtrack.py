"""Exercise real projection, physical clipping and backtracking on a small panel."""
import os
from unittest import TestCase
from unittest.mock import patch

from . import return_actor as m
from .test_curriculum_return_actor import pair

np, pc = m.np, m.pc


class ReturnBacktrackTests(TestCase):
    def setUp(self):
        self.mean = np.zeros(pc.OBS_DIM)
        self.std = np.ones(pc.OBS_DIM)
        sizes = [pc.OBS_DIM, pc.HIDDEN, pc.HIDDEN, 6]
        self.params = [np.zeros_like(x) for x in pc.init(np.random.default_rng(17), sizes)]
        self.params[0][0, 0] = self.params[0][1, 1] = self.params[2][1, 1] = 1.
        # A and B forbid opposite q changes at distinct observations. The
        # second hidden feature gives C a way to improve without harming them.
        self.rows = [pair(case="A", change=.06, advantage=-1.),
                     pair(case="B", change=-.06, advantage=-1.),
                     pair(case="C", change=.06, advantage=1.)]
        self.rows[1]["obs"][0] = 1.
        self.rows[2]["obs"][:2] = [-1., 1.]

    def test_protocol_is_bound_at_import(self):
        enabled = os.environ.get("ADAPTIVE17_OPEN") == "1"
        self.assertEqual(m.SPEC.get("retry_zero_projection", False), enabled)
        self.assertEqual(m.SPEC["schema"], "adaptive17/return-actor/" + ("2" if enabled else "1"))

    def test_zero_at_full_scale_does_not_exclude_a_smaller_safe_update(self):
        self.params[2][0, 0] = 3.3
        w = [p.tolist() for p in self.params]
        with patch.dict(m.SPEC, retry_zero_projection=False):
            old, diag = m.improve("plan", w, self.mean, self.std, self.rows)
        self.assertEqual(old, w)
        self.assertEqual(diag["blocked_axes"], [0])
        with patch.dict(m.SPEC, retry_zero_projection=True):
            new, info = m.improve("plan", w, self.mean, self.std, self.rows)
        self.assertTrue(info["changed"])
        self.assertTrue(0. < info["step_fraction"] < 1.)
        self.assertLess(info["loss_after"], info["loss_before"])
        self.assertLessEqual(info["logit_bound"], m.SPEC["max_logit_change"])
        x = np.array([r["obs"] for r in self.rows])
        z, _ = pc.forward([np.asarray(a) for a in new], x)
        shift = pc.squash(z, 0., 1.) - .5
        eps = m.SPEC["tolerance"]
        self.assertLessEqual(shift[0, 0], eps)
        self.assertLessEqual(-shift[1, 0], eps)
        self.assertGreater(shift[2, 0], eps)
        self.assertTrue((shift[:, 1:] == 0.).all())

    def test_all_steps_blocked_preserves_original_weights(self):
        self.params[2][0, 0] = 1.
        w = [p.tolist() for p in self.params]
        with patch.dict(m.SPEC, retry_zero_projection=True), patch.object(
                m, "_protect", wraps=m._protect) as protect:
            new, info = m.improve("plan", w, self.mean, self.std, self.rows)
        self.assertEqual(protect.call_count, m.SPEC["backtracks"]+1)
        self.assertEqual(new, w)
        self.assertFalse(info["changed"])
        self.assertEqual(info["blocked_axes"], [0])
        self.assertEqual(info["before_sha256"], info["after_sha256"])

    def test_zero_proposal_does_not_retry(self):
        with patch.dict(m.SPEC, retry_zero_projection=True), patch.object(
                m, "_protect", wraps=m._protect) as protect:
            _, info = m.improve("plan", self.params, self.mean, self.std, self.rows[:2])
        self.assertEqual(protect.call_count, 1)
        self.assertFalse(info["changed"])
