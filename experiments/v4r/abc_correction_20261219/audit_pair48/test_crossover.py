"""No dynamics or policy fitting. Unit checks for 2x2 crossed-arm attribution."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from . import crossover as x


def donor(i):
    model = dict(seed=17, plan_head=[[i, i+1]], correction_head=[[i+2, i+3]],
                 certifier_q_margin=0.01, phases=[400, 800], obs_mean=[1., 2.],
                 obs_std=[3., 4.], bounds=[[0.], [1.]], fit_identity=dict(
                     generation=i, scaler_sha256="same", teacher="same", fit_seed=17,
                     arm="morph", experiment="same"))
    model["sha256"] = x.digest(model)
    return model


class CrossoverTest(TestCase):
    def test_control_and_scaling_mismatches_are_fatal(self):
        for name in ("certifier_q_margin", "obs_mean", "obs_std", "phases", "bounds", "new_unknown"):
            a, b = donor(2), donor(3)
            b[name] = "different"
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "control field"):
                x.compatible(a, b)
        for name in ("fit_seed", "geometry_lock", "teacher", "scaler_sha256"):
            a, b = donor(2), donor(3)
            b["fit_identity"][name] = "different"
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "fit contract"):
                x.compatible(a, b)

    def test_swaps_preserve_donor_weights(self):
        a, b = donor(2), donor(3)
        originals = deepcopy((a, b))
        with patch.object(x.pc, "verify_policy", side_effect=lambda p, cfg: p):
            for left, right in ((a,b), (b,a)):
                z = x.cross(left, right)
                self.assertEqual(z["plan_head"], left["plan_head"])
                self.assertEqual(z["correction_head"], right["correction_head"])
                self.assertTrue(z["fit_identity"]["diagnostic_only"])
                self.assertEqual(z["fit_identity"]["plan_from"], left["sha256"])
                self.assertEqual(z["fit_identity"]["correction_from"], right["sha256"])
                self.assertNotIn(z["sha256"], {a["sha256"], b["sha256"]})
                z["correction_head"][0][0] = -1
                z["plan_head"][0][0] = -1
        self.assertEqual((a,b), originals)

    def test_2x2_differences_and_interaction(self):
        self.assertEqual(x.contrast(dict(zip(["22","23","32","33"], [0.,1.,2.,4.]))),
                         dict(initial_at_C2=2., initial_at_C3=3., correction_at_P2=1.,
                              correction_at_P3=2., interaction=1.))
        self.assertEqual(x.contrast({"22": False, "23": True, "32": True, "33": False})["interaction"], -2)
        with self.assertRaises(KeyError):
            x.contrast({"22":0,"23":1,"32":2})
