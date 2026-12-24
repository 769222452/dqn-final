"""Exercise the deployed forward paths without constructing a flight."""
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from . import learn, space
from .contract import c, digest, np, pc
from .sequential_heads import heads
from .test_learn import EXPERIMENT, history, visit

DIAGNOSTIC = "b"*64


def _seal(policy):
    policy.pop("sha256")
    policy["sha256"] = digest(policy)
    return policy


@unittest.skipUnless(space.CENTER_ONLY, "requires ADAPTIVE17_PROFILE=center")
class HeadContrasts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = deepcopy(learn.SPEC)
        spec["bc"]["steps"] = spec["dagger"]["steps"] = 8
        spec["optimizer"].update(eval_every=2, batch=16)
        for guard in (patch.object(learn, "SPEC", spec),
                      patch.object(learn.ca, "fly", side_effect=AssertionError("unexpected flight"))):
            guard.start()
            cls.addClassCleanup(guard.stop)
        records = history()
        cls.bc = learn.fit(records, None, 0, EXPERIMENT)[0]
        for g in range(1, 13):
            records.extend((visit(6+2*g, parent=cls.bc, generation=g),
                            visit(7+2*g, "hold", parent=cls.bc, generation=g)))
        cls.old12 = learn.fit(records, cls.bc, 12, EXPERIMENT)[0]

    def test_same_input_forward_and_provenance(self):
        before = digest([self.bc, self.old12])
        variants = heads(self.bc, self.old12, DIAGNOSTIC)
        self.assertEqual(set(variants), {"bc", "old12", "plan_only", "correction_only"})
        models = json.loads(json.dumps(variants))
        controls = {key: pc.PolicyController(None, pc.verify_policy(p, cfg=c.CFG))
                    for key, p in models.items()}
        rng = np.random.default_rng(17)
        for head in learn.HEADS:
            prev = None if head == "plan" else np.mean(self.bc["bounds"], axis=0)
            for ctrl in controls.values():
                ctrl.u = prev
            different = False
            for _ in range(5):
                x = np.asarray(self.bc["obs_mean"])+rng.normal(size=pc.OBS_DIM)*self.bc["obs_std"]
                with patch.object(pc, "observe", return_value=x):
                    values = {key: ctrl.plan(None) for key, ctrl in controls.items()}
                different |= not np.array_equal(values["old12"], values["bc"])
                for changed in learn.HEADS:
                    role = changed+"_only"
                    origin = "old12" if changed == head else "bc"
                    fit = models[role]["fit_identity"]
                    self.assertTrue(fit["diagnostic_only"])
                    self.assertEqual(fit["experiment"], DIAGNOSTIC)
                    self.assertEqual(fit["source_experiment"], EXPERIMENT)
                    self.assertEqual(fit["head_sources"][head], models[origin]["sha256"])
                    np.testing.assert_array_equal(values[role], values[origin])
            self.assertTrue(different, head+" fixture needs distinct outputs")
        variants["plan_only"]["correction_head"][-1][0] += .1
        with self.assertRaises(ValueError):
            pc.verify_policy(variants["plan_only"], cfg=c.CFG)
        self.assertEqual(before, digest([self.bc, self.old12]))

    def test_reject_untrusted_lineage(self):
        for key, value in (("experiment", "c"*64), ("parent", "f"*64),
                           ("generation", 11), ("variant", "other"), ("arm", "fixed"),
                           ("learn_sha256", "0"*64), ("scaler_sha256", "0"*64),
                           ("pooled_diagnostic", True), ("teacher", "0"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                child = deepcopy(self.old12)
                child["fit_identity"][key] = value
                heads(self.bc, _seal(child), DIAGNOSTIC)
        with self.assertRaises(ValueError):
            heads(self.bc, self.old12, EXPERIMENT)
        with self.assertRaises(ValueError):
            heads(self.bc, self.old12, "invalid")

    def test_reject_mutation_even_with_valid_policy_hash(self):
        for mutation in ("history", "obs_mean", "obs_std", "plan", "correction", "training", "q"):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                p = deepcopy(self.old12)
                if mutation == "history":
                    p["fit_identity"]["plan_data"][0] = "0"*64
                elif mutation in ("obs_mean", "obs_std"):
                    p[mutation][0] += .05
                    p["fit_identity"]["scaler_sha256"] = digest([p["obs_mean"], p["obs_std"]])
                elif mutation in learn.HEADS:
                    p[mutation+"_diagnostics"]["initialized_from"] = "0"*64
                elif mutation == "training":
                    p["training"]["steps"] += 1
                else:
                    p["certifier_q_margin"] += .01
                heads(self.bc, _seal(p), DIAGNOSTIC)
        p = deepcopy(self.old12)
        p["plan_head"][-1][0] += .1
        with self.assertRaises(ValueError):
            heads(self.bc, p, DIAGNOSTIC)
