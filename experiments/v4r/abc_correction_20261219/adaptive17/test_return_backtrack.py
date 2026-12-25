"""Exercise real projection, physical clipping and backtracking on a small panel."""
import json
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
        self.assertEqual(m.SPEC["schema"], "adaptive17/return-actor/" + ("3" if enabled else "1"))

    def test_zero_at_full_scale_does_not_exclude_a_smaller_safe_update(self):
        self.params[2][0, 0] = 3.3
        w = [p.tolist() for p in self.params]
        with patch.dict(m.SPEC, adaptive_projection=False, retry_zero_projection=False):
            old, diag = m.improve("plan", w, self.mean, self.std, self.rows)
        self.assertEqual(old, w)
        self.assertEqual(diag["blocked_axes"], [0])
        with patch.dict(m.SPEC, adaptive_projection=False, retry_zero_projection=True):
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
        with patch.dict(m.SPEC, adaptive_projection=False, retry_zero_projection=True), patch.object(
                m, "_protect", wraps=m._protect) as protect:
            new, info = m.improve("plan", w, self.mean, self.std, self.rows)
        self.assertEqual(protect.call_count, m.SPEC["backtracks"]+1)
        self.assertEqual(new, w)
        self.assertFalse(info["changed"])
        self.assertEqual(info["blocked_axes"], [0])
        self.assertEqual(info["before_sha256"], info["after_sha256"])

    def test_zero_proposal_does_not_retry(self):
        with patch.dict(m.SPEC, adaptive_projection=False, retry_zero_projection=True), patch.object(
                m, "_protect", wraps=m._protect) as protect:
            _, info = m.improve("plan", self.params, self.mean, self.std, self.rows[:2])
        self.assertEqual(protect.call_count, 1)
        self.assertFalse(info["changed"])


    def guarded(self, rows):
        old = [p.tolist() for p in self.params]
        with patch.dict(m.SPEC, adaptive_projection=False, retry_zero_projection=True):
            _, prev = m.improve("plan", old, self.mean, self.std, rows)
        with patch.dict(m.SPEC, adaptive_projection=True, projection_checkpoints=[32,128,512,2048]):
            out, stats = m.improve("plan", old, self.mean, self.std, rows)
            self.assertEqual((out, stats), m.improve("plan", old, self.mean, self.std, rows[::-1]))
        self.assertEqual(stats, json.loads(json.dumps(stats, allow_nan=False)))
        self.assertEqual(old, [p.tolist() for p in self.params])
        self.assertEqual(out[:-2], old[:-2])
        self.assertEqual(stats["solver"]["legacy_changed"], prev["changed"])
        self.assertLessEqual(stats["loss_after"], prev["loss_after"])
        self.assertLessEqual(stats["max_bad_projection"], m.SPEC["tolerance"])
        self.assertLessEqual(stats["logit_bound"], m.SPEC["max_logit_change"]+m.SPEC["tolerance"])
        obs = np.asarray([r["obs"] for r in rows])
        z = pc.forward([np.asarray(p) for p in out], obs)[0]
        shift = pc.squash(z, 0., 1.) - .5
        if stats["changed"]:
            self.assertLess(stats["loss_after"], stats["loss_before"])
            self.assertGreater(stats["solver"]["feasible"], 0)
            self.assertLessEqual(shift[0,0], m.SPEC["tolerance"])
            self.assertLessEqual(-shift[1,0], m.SPEC["tolerance"])
            self.assertTrue((shift[:,1:] == 0.).all())
            self.assertGreater(shift[2,0], 1e-6)
        return stats

    def without_gradient(self):
        # Isolate the projection paths even when the gradient step wins.
        return patch.object(m, "_guarded_gradient", return_value=np.zeros((pc.HIDDEN+1,6)))

    def test_extended_path_keeps_v2_incumbent_and_can_improve_it(self):
        self.params[2][0,0] = 3.3
        with self.without_gradient():
            stats = self.guarded(self.rows)
        solver = stats["solver"]
        self.assertTrue(solver["legacy_changed"])
        self.assertGreater(solver["legacy_loss"], stats["loss_after"])
        self.assertEqual(solver["method"], "projection")
        self.assertGreater(solver["chosen_sweep"], 32)

    def test_cutoff_does_not_freeze_a_useful_feature(self):
        self.params[2][0,0] = 1.
        stats = self.guarded(self.rows)
        solver = stats["solver"]
        self.assertEqual(solver["legacy_blocked_axes"], [0])
        self.assertEqual(stats["blocked_axes"], [])
        self.assertFalse(solver["legacy_changed"])
        self.assertFalse(solver["path"][0]["settled"])
        self.assertTrue(solver["path"][-1]["settled"])
        self.assertTrue(stats["changed"])

    def test_even_unsettled_path_can_use_neutral_component(self):
        self.params[2][0,0] = .08
        with self.without_gradient():
            stats = self.guarded(self.rows)
        last = stats["solver"]["path"][-1]
        self.assertEqual(last["sweep"], 2048)
        self.assertGreater(last["max_bad_projection"], m.SPEC["tolerance"])
        self.assertEqual(stats["solver"]["method"], "neutral")
        self.assertTrue(stats["changed"])

    def test_no_safe_movement_at_identical_inputs(self):
        for r in self.rows:
            r["obs"][:2] = [0., 0.]
        stats = self.guarded(self.rows)
        self.assertFalse(stats["changed"])
        self.assertEqual(stats["solver"]["status"], "no_verified_improvement")
        self.assertEqual(stats["before_sha256"], stats["after_sha256"])

    def test_fallback_cannot_bypass_guard(self):
        for r in self.rows:
            r["obs"][:2] = [0., 0.]
        unsafe = np.zeros((pc.HIDDEN+1,6))
        unsafe[-1,0] = .05
        with patch.object(m, "_neutral", return_value=unsafe):
            stats = self.guarded(self.rows)
        self.assertFalse(stats["changed"])
        self.assertEqual(stats["solver"]["feasible"], 0)

    def test_zero_signal_skips_solve(self):
        with patch.dict(m.SPEC, adaptive_projection=True):
            for rows, reason in (([], "no_informative_pairs"), (self.rows[:2], "zero_proposal")):
                _, stats = m.improve("plan", self.params, self.mean, self.std, rows)
                self.assertEqual(stats["solver"]["status"], reason)
                self.assertEqual(stats["solver"]["attempts"], 0)
                self.assertFalse(stats["changed"])


    def test_guarded_gradient_can_move_away_from_bad_actions_at_distinct_states(self):
        f = np.column_stack(([-1.,-1.,1.,1.],np.ones(4)))
        start = np.full((4,6),.5)
        z = np.zeros_like(start)
        forbidden = z.copy()
        forbidden[:,0] = [1.,0.,-1.,0.]
        preferred = start.copy()
        preferred[:,0] += [0.,-.1,0.,.1]
        # Axis 1 has conflicting preferences at identical inputs. At the
        # second observation it is already clipped at the retained lower bound.
        forbidden[0,1] = 1.
        preferred[:,1] += [0.,.1,0.,.1]
        lo = z.copy()
        lo[2:,1] = .5
        geometry = (f,z,start,lo,np.ones_like(z),forbidden)
        step = m._guarded_gradient(geometry, np.ones_like(z), preferred)
        shift = m._retain(z+f@step,lo,np.ones_like(z))-start
        self.assertTrue((shift[:,1:]==0.).all())
        self.assertLess(shift[0,0], -1e-3)
        self.assertGreater(shift[2,0], 1e-3)
        self.assertLessEqual((forbidden*shift).sum(axis=1).max(), 1e-12)
        self.assertLessEqual(np.abs(step).sum(axis=0).max(), .2+1e-12)

    def test_gradient_and_neutral_share_the_actual_output_checks(self):
        for row in self.rows:
            row["obs"][:2] = [0., 0.]
        candidate = np.zeros((pc.HIDDEN+1,6))
        candidate[-1,0] = .05
        with patch.object(m, "_guarded_gradient", return_value=candidate):
            stats = self.guarded(self.rows)
        self.assertFalse(stats["changed"])
        self.assertEqual(stats["solver"]["feasible"], 0)
