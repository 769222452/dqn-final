"""Open-only nominal initial-lift tests. No chain rollout or record files."""
import json
import math
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from . import open_initial as oi


def project(d, v, anchor, rows, levels=None):
    return oi._project(d, v, anchor, rows, levels or [row[0] for row in rows])


class OpenInitialProjectionTests(TestCase):
    def test_normalized_orthogonal_projection(self):
        rows = [(.05, 2200., 1400.), (.06, 2205., 1425.)]
        # A 5 km change and a 25 m/s change have equal weight.
        self.assertAlmostEqual(project(2200., 1425., .05, rows), .055)
        self.assertAlmostEqual(project(2200., 1400., .05, rows), .05)
        self.assertEqual(oi.SPEC, json.loads(json.dumps(oi.SPEC, allow_nan=False)))

    def test_adjacent_grid_only(self):
        rows = [(.05, 2200., 1400.), (.06, 2205., 1425.)]
        self.assertEqual(project(2202., 1410., .054, rows, (.05, .055, .06)), .05)
        with self.assertRaisesRegex(ValueError, "no valid"):
            project(2202., 1410., .03, rows)

    def test_bounded_and_clipped(self):
        rows = [(-.02, 2200., 1450.), (.13, 2300., 1450.)]
        for anchor in [-.01, .00, .03, .06, .07, .12]:
            for d in (1900., 2600.):
                cl = project(d, 1450., anchor, rows)
                self.assertGreaterEqual(cl, -.01)
                self.assertLessEqual(cl, .12)
                self.assertLessEqual(abs(cl - anchor), .005)
                self.assertAlmostEqual(cl, max(-.01, anchor-.005) if d < 2200 else min(.12, anchor+.005))
        vals = [(.05, 2200., 1400.), (.06, 2205., 1425.)]
        self.assertEqual(project(2600., 1500., .059, vals), .06)

    def test_flat_and_nonmonotonic_segments(self):
        flat = [(.05, 2200., 1400.), (.06, 2200., 1400.)]
        self.assertEqual(project(2600., 1500., .054, flat), .054)
        both = [(-.004, 2200., 1400.), (0., 2205., 1425.), (.004, 2200., 1400.)]
        self.assertEqual(project(2200., 1400., 0., both), -.004)
        self.assertEqual(project(2200., 1400., .0001, both), .004)
        for bad in [math.nan, math.inf]:
            with self.assertRaises(ValueError):
                project(2200., bad, .05, flat)


class OpenInitialHookTests(TestCase):
    def test_disabled_keeps_legacy_behavior(self):
        from .contract import ca
        from target_rl import chain
        old = ca.Flight
        with patch.dict(os.environ, ADAPTIVE17_OPEN="0"), patch.object(
                chain, "_initial_cl", return_value=.06), patch.object(oi, "nominal_reference") as table:
            oi.install()
            self.assertIs(ca.Flight, old)
            self.assertEqual(oi.initial_cl(SimpleNamespace(range_km=2200.)), .06)
            table.assert_not_called()

    def test_install_once_predict_once_only_target(self):
        from .contract import ca
        from target_rl import chain, guided
        rows = ((.05, 2200., 1400.), (.06, 2205., 1425.))

        class Base:
            def __init__(self):
                self.target = SimpleNamespace(range_km=2200., speed_mps=1425.)
                self.cl_t, self.t, self.npred = .05, 0., 0
                self.history = []
                self._predict()

            def _predict(self):
                self.history.append(self.cl_t)
                self.npred += 1

        with patch.dict(os.environ, ADAPTIVE17_OPEN="1"), patch.object(
                ca, "Flight", Base), patch.object(oi, "nominal_reference", return_value=rows), patch.object(
                chain, "_initial_cl", return_value=.05), patch.object(guided, "ABS_CL", [.05, .06]):
            oi.install()
            wrapper = ca.Flight
            oi.install()
            self.assertIs(ca.Flight, wrapper)
            env = ca.Flight()
            self.assertEqual(env.npred, 1)
            self.assertAlmostEqual(env.history[0], .055)
            self.assertEqual(env.history[0], oi.initial_cl(env.target))
            env.t, env.cl_t = 48., .07
            env._predict()
            self.assertEqual(env.history[1:], [.07])
