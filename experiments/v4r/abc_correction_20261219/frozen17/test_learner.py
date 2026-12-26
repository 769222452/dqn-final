"""Synthetic contract tests only. No simulation, fitting on archives or cloud calls."""
import json
import math
from copy import deepcopy
from unittest import TestCase

from .learner import SPEC, fit, score


def row(scene, position, dq, gain, *, dw=0., phase=0, t=0., loss=False):
    obs, delta = [0.]*30, [0.]*6
    obs[0], obs[3] = position, t
    delta[phase], delta[phase+3] = dq, dw
    return dict(scene=scene, obs=obs, delta=delta, adv=gain, loss=loss)


def run(model, method, r):
    return score(model, method, r["obs"], r["delta"])


class LearnerTests(TestCase):
    def test_same_actions_require_observation_and_shared_loss_risk(self):
        rows = [row(scene, x, a*.06, x*a, loss=x*a < 0)
                for scene, x in enumerate([-1., -1., 1., 1.])
                for a in [-1., 1.]]
        m = fit(rows)
        self.assertTrue(m["heads"]["initial"]["risk_identifiable"])
        self.assertEqual(m["n_losses"], 4)
        self.assertEqual(len(m["heads"]["initial"]["network"]), 5)
        for r in rows:
            observed = {k: run(m, k, r) for k in SPEC["methods"]}
            self.assertEqual(len({v["risk"] for v in observed.values()}), 1)
            self.assertEqual(observed["direction"]["mean"], 0.)
            for k in ["network", "ridge"]:
                self.assertGreater(observed[k]["mean"]*r["adv"], 0.)
                self.assertEqual(observed[k]["risk"] > .5, r["loss"])
                self.assertEqual(observed[k]["support"], 4)

    def test_heads_phases_and_no_losses(self):
        rows = [row(1, 0., .06, 1.), row(2, 0., .03, -1., t=.36, phase=1)]
        m = fit(rows)
        for name in SPEC["heads"]:
            self.assertFalse(m["heads"][name]["risk_identifiable"])
        q = row(7, .1, .01, 0., t=.80, phase=2)
        self.assertEqual(run(m, "direction", q),
                         dict(mean=-1., std=0., risk=0., support=1))
        self.assertEqual(run(m, "direction", rows[0])["mean"], 1.)
        unseen = row(3, .2, -.06, 0.)
        for method in SPEC["methods"]:
            self.assertEqual(run(m, method, unseen), dict(mean=0., std=0., risk=1., support=0))

    def test_scene_weight_and_support_after_clipping(self):
        rows = [row(1, 0., .06, 1.), row(1, 0., .03, 2.), row(2, 2., .06, -1.)]
        m = fit(rows)
        s = run(m, "direction", rows[0])
        self.assertEqual(s["support"], 2)
        self.assertEqual(s["mean"], .25)
        self.assertEqual(m["heads"]["initial"]["stats"]["mu"][0], 1.)
        self.assertNotEqual(run(m, "ridge", rows[0])["mean"],
                            run(m, "ridge", rows[1])["mean"])
        self.assertEqual(run(m, "direction", row(3, 0., .01, 0., dw=.2))["support"], 0)

    def test_weight_identity_and_no_id_features(self):
        rows = [row(12345000, -.2, .06, -1., loss=True), row(52345100, .1, .06, .3)]
        model = fit(rows)
        remapped = fit([dict(r, scene=r["scene"]+50) for r in rows])
        self.assertEqual(model, remapped)
        recovered = json.loads(json.dumps(model, allow_nan=False))
        self.assertEqual(model, recovered)
        self.assertEqual(run(model, "network", rows[0]), run(recovered, "network", rows[0]))
        self.assertNotEqual(model["heads"]["initial"]["network"],
                            fit(rows, 51)["heads"]["initial"]["network"])
        bad = deepcopy(model)
        bad["spec"]["ridge"] = 300
        with self.assertRaises(ValueError):
            run(bad, "ridge", rows[0])
        model["spec"]["scale"][0] = .9
        self.assertEqual(SPEC["scale"][0], .06)
        with self.assertRaises(ValueError):
            run(model, "network", rows[0])

    def test_integrity_rejections(self):
        r = row(1, 0., .06, 1.)
        for v in [[], [r, r], [dict(r, loss=1)], [dict(r, adv=math.nan)],
                  [dict(r, teacher=True)], [dict(r, obs=[1.]*29)],
                  [dict(r, delta=[0.]*6)], [dict(r, delta=[.01, .01, 0, 0, 0, 0])],
                  [row(1, 0., .061, 1.)]]:
            with self.assertRaises(ValueError):
                fit(v)

    def test_no_fabricated_head_and_one_class_loss(self):
        r = row(1, 0., .06, -1., loss=True)
        m = fit([r])
        self.assertFalse(m["heads"]["initial"]["risk_identifiable"])
        self.assertEqual(run(m, "network", r)["risk"], 1.)
        self.assertEqual(run(m, "network", row(2, 0., .06, .1, t=.04))["support"], 0)
        with self.assertRaises(ValueError):
            run(m, "unknown", r)
