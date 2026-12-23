"""Exercise the real relay, controller and validators without advancing the plant."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import learn, refine_actor as actor
from .contract import c, ca, pc, np, prior
from .refine_design import BASE, forced, offset
from .test_evidence import fixture_row
from .test_learn import EXPERIMENT, history, visit
from early17.learning import SETTINGS, features, projection


def refusal(case, mode, policy, morph, *, student):
    """One online decision, followed by a synthetic refusal before the first commit."""
    sc, goal = case["scenario"], case["target"]
    h, v, g, s = c.core(False)["x0"]
    h, v = h + sc["dh"], v + sc["dv"]
    x0 = [h, v, g, s]
    obs = np.zeros(pc.OBS_DIM)
    obs[:6] = [(h-40000.)/1e4, (v-2400.)/800., g/.1, 0., goal["range_km"]/1000.,
               (v-goal["speed_mps"])/500.]
    obs[11:13] = goal["range_km"]/1000., goal["speed_mps"]/1000.
    obs[16], obs[18], obs[19], obs[-6:] = .6, 1., 1., pc.U0
    a = c.CFG["actions"]
    env = SimpleNamespace(morph=morph, t=0., cl_t=.06, k_rho=lambda: 1.,
                          w=dict(w_levels=a["morph_levels"], cl_levels=a["cl_levels"]))
    relay = student(env, policy)
    with patch.object(pc, "observe", return_value=obs), patch.object(
            pc, "planned_target", side_effect=lambda env, u, *_: (env.cl_t, u[3])):
        relay.action(env)
    relay.info.update(lift=[env.cl_t, env.cl_t, x0], clock=0., weight=prior.weight(relay.info["active"], 0.))
    w = relay.decision_log[0]["requested_w"]
    row = fixture_row(dict(case=case), mode, dict(models={mode: policy["sha256"]}), reason="NOT_CERTIFIED")
    row.update(h_end=h, V_end=v, range_km=0., dD=-goal["range_km"], dD_km=-goal["range_km"],
               dV=v-goal["speed_mps"], dV_mps=v-goal["speed_mps"], t_end=0., channels={}, min_margin=1e9)
    row["evidence_stats"].update(committed_steps=0, attempted_steps=1, channels={}, minimum_margins={},
                                 attempted_certificates=1, certificate_passes=0)
    step = [0., 0., *x0, env.cl_t, w, 1262, 1262, 0, 1e9, row["reason"]]
    e = dict(t=0., end=0., source=1262, target=1262, switches=0, cl_target=env.cl_t, requested_w=w,
             committed=False, certified_index=None, certified_cl=None, channel=None, reason=row["reason"])
    return ca.json_value(dict(row=row, start_index=1262, plans=[[0., relay.u]], labels=[], steps=[step],
                              execution=[e], requests=relay.decision_log, certified_cl_values=ca.runtime().cl_actions))


class RefineActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed, key = 49200000, "ref17_timing_49200000_0"
        cls.case = dict(case_id=key, target_id=key, scenario_id=f"L2_{seed}",
                        scenario=c.asdict(c.scenario("L2", seed, c.CFG)),
                        target=dict(name=key, range_km=2247., speed_mps=1448.))
        small = deepcopy(learn.SPEC)
        small["bc"]["steps"] = small["dagger"]["steps"] = 4
        small["optimizer"].update(batch=32, eval_every=2)
        with patch.object(learn, "SPEC", small):
            rows = history()
            bc = learn.fit(rows, None, 0, EXPERIMENT)[0]
            rows += [visit(6, parent=bc), visit(7, "hold", parent=bc)]
            cls.dagger = learn.fit(rows, bc, 1, EXPERIMENT)[0]
        cls.ars = offset(cls.dagger, [.1]*6, EXPERIMENT)

    def setUp(self):
        fake = patch.object(ca, "fly", side_effect=refusal)
        self.fly = fake.start()
        self.addCleanup(fake.stop)

    def test_fresh_backbone_and_unreached_clock(self):
        for p in (self.dagger, self.ars):
            b = actor.simulate(self.case, p, BASE)
            self.assertTrue(actor.validate(b, self.case, p, BASE)["failed"])
            rule = forced("a21")
            d = actor.simulate(self.case, p, rule)
            self.assertEqual(actor.validate(d, self.case, p, rule)["t_end"], 0.)
            actor.check_prefix(d, b, 912)
            actor.replay(d, b)
            d["execution"][0]["reason"] = None
            with self.assertRaisesRegex(ValueError, "prefix drift"):
                actor.check_prefix(d, b, 912)
            with self.assertRaisesRegex(ValueError, "replay drift"):
                actor.replay(d, b)

    def test_forced_vs_learned(self):
        d = actor.simulate(self.case, self.ars, forced("a04"))
        actor.validate(d, self.case, self.ars, forced("a04"))
        x = features(*d["trace"][0])
        head = projection(np.stack([x, x]), np.zeros((2, 2)))
        head.update(names=["a04"], gain=[[1.], [1.]])
        rule = dict(mode="learned", setting=SETTINGS[0], heads={str(t): dict(names=[]) for t in prior.TIMES})
        rule["heads"]["0"] = head
        y = actor.simulate(self.case, self.ars, rule)
        actor.validate(y, self.case, self.ars, rule)
        self.assertIsNotNone(y["relay"]["active"][1])
        y["row"]["wall_s"] += 1.
        actor.replay(y, d)
        with self.assertRaisesRegex(ValueError, "wrong intervention"):
            actor.validate(y, self.case, self.ars, forced("a04"))
        y["trace"][0][1][0] += .1
        with self.assertRaisesRegex(ValueError, "prefix drift trace"):
            actor.check_prefix(y, d, 0)

    def test_hook_cleanup_and_identity(self):
        original = ca.Flight
        self.fly.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            actor.simulate(self.case, self.dagger, BASE)
        self.assertIs(ca.Flight, original)
        self.assertNotIn("generate", vars(ca.runtime().db))
        with self.assertRaises(ValueError):
            actor.simulate(self.case, dict(self.dagger, sha256=prior.PARENT), BASE)
        with self.assertRaises(ValueError):
            actor.simulate(self.case, self.dagger, dict(mode="forced", name="a22"))
        self.assertEqual(self.fly.call_count, 1)

    def test_reject_corrupt_evidence(self):
        d = actor.simulate(self.case, self.ars, BASE)
        with self.assertRaises(ValueError):
            actor.validate(d, self.case, self.dagger, BASE)
        for change in (lambda z: z["trace"][0][1].__setitem__(-1, .9),
                       lambda z: z["relay"].update(touched=1, samples=[[0., 7., .1, 0, 0, 0]]),
                       lambda z: z["row"]["evidence_stats"].update(oracle_attempts=1),
                       lambda z: z["execution"][0].update(certified_cl=.1)):
            bad = deepcopy(d)
            change(bad)
            with self.assertRaises(ValueError):
                actor.validate(bad, self.case, self.ars, BASE)

    def test_eight_second_blend(self):
        steps = [dict(t=t, end=t+3, committed=True, source=1262 if t<6 else 20,
                      target=20, switches=1) for t in (0, 3, 6)]
        d = dict(start_index=1262, execution=steps)
        actor._transitions(d)
        steps[1].update(source=20, target=21, switches=2)
        with self.assertRaisesRegex(ValueError, "geometry transition"):
            actor._transitions(d)
