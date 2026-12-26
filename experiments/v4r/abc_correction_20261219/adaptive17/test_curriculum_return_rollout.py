"""Counterfactual receipts on a synthetic refusal. No simulation or dataset access."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from . import contract as t, flights, return_rollout as rr
from .contract import c, ca, digest, np, pc
from .test_evidence import fixture_row


def _obs(env, learned, prev):
    x = np.zeros(pc.OBS_DIM)
    h, v, gamma, _ = env.x
    distance, speed = env.target["range_km"], env.target["speed_mps"]
    x[:6] = (h-40000.)/1e4, (v-2400.)/800., gamma/.1, env.t/1200., distance/1000., (v-speed)/500.
    x[11:13] = distance/1000., speed/1000.
    x[15:20] = env.w_cur, env.cl_t*10., 0., 1., 1.
    x[22], x[-6:] = env.w_cur, prev
    return x


def _refusal(case, mode, p, morph, *, student):
    """Three student cycles, neutral lift update, refusal after 32 commitments."""
    x0 = c.core(False)["x0"].copy()
    x0[:2] += [case["scenario"]["dh"], case["scenario"]["dv"]]
    h, v, _, _ = x0
    a = c.CFG["actions"]
    env = SimpleNamespace(morph=morph, t=0., cl_t=.06, w_cur=0., k_rho=lambda: 1.,
                          w=dict(w_levels=a["morph_levels"], cl_levels=a["cl_levels"]),
                          x=x0, target=case["target"])
    actor = student(env, p)
    row = fixture_row(dict(case=case), mode, dict(models={mode: p["sha256"]}), reason="NOT_CERTIFIED")
    row.update(h_end=h, V_end=v, range_km=0., dD=-env.target["range_km"], dD_km=-env.target["range_km"],
               dV=v-env.target["speed_mps"], dV_mps=v-env.target["speed_mps"], t_end=96.)
    row["controller"]["cycles"] = 3
    row["channels"]["FAST_APPROXIMATE"] = 32
    row["evidence_stats"].update(committed_steps=32, attempted_steps=33, attempted_certificates=33,
                                 certificate_passes=32)
    plans, steps, execution = [], [], []
    for j in range(33):
        env.t = 3.*j
        if j % 4 == 0:
            actor.action(env)
            env.w_cur = actor.decision_log[-1]["requested_w"]
            if j % 16 == 0:
                plans.append([env.t, actor.u.tolist()])
        committed = j < 32
        end, reason = (env.t+3., None) if committed else (env.t, row["reason"])
        steps.append([env.t, end, *x0, env.cl_t, env.w_cur, 1262, 1262, 0, .2, reason])
        execution.append(dict(t=env.t, end=end, source=1262, target=1262, switches=0,
                              cl_target=env.cl_t, requested_w=env.w_cur, committed=committed,
                              certified_index=0 if committed else None, certified_cl=.06 if committed else None,
                              channel="FAST_APPROXIMATE" if committed else None, reason=reason))
    return ca.json_value(dict(row=row, start_index=1262, plans=plans, labels=[], steps=steps,
                              execution=execution, requests=actor.decision_log, certified_cl_values=[.06]))


def _reseal(record):
    record["sha256"] = digest({k: v for k, v in record.items() if k != "sha256"})


class ReturnRolloutTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = t.templates()["v15"]
        cls.h = cls.p["sha256"]
        cls.case = c.cohort(smoke=True)["fit"][0]

    def setUp(self):
        sim = SimpleNamespace(start=1262, cl_actions=[.06], db=SimpleNamespace(ids=range(2091)))
        x0 = np.asarray(c.CFG["mission"]["initial_state"])
        for mod, name, replacement in (
            # Fixed-state fixture with fake density and lift, no physical extrema.
            (flights.trajectory, "validate", lambda *args, **kw: None),
            (c, "core", lambda _: dict(x0=x0)),
            (ca, "runtime", lambda: sim),
            (ca, "fly", _refusal),
            (rr, "_initial_cl", lambda _: .06),
            (rr, "snapshot_flight", lambda env, **kw: dict(t=env.t, w_cur=env.w_cur)),
            (pc, "observe", _obs),
            (pc, "planned_target", lambda env, u, *_: (env.cl_t, u[3])),
            (flights, "model", lambda _: self.p),
            (flights, "simulate", lambda case, h, mode: ca.fly(case, mode, self.p, True)),
        ):
            self.enterContext(patch.object(mod, name, replacement))

    def pair(self, i=1):
        a = rr.simulate(self.case, self.h)
        q = a["decisions"][i]
        x = q["base"].copy()
        lo, hi = rr.bounds(q["prev"])
        x[3] = float(hi[3] if x[3] < (lo[3]+hi[3])/2 else lo[3])
        intervention = dict(index=i, action=x)
        b = rr.simulate(self.case, self.h, intervention)
        return a, b, intervention

    def test_retained_memory_and_true_zero(self):
        for index in (0, 1):
            a, b, do = self.pair(index)
            obs = b["decisions"][index+1]
            self.assertEqual(obs["prev"], do["action"])
            self.assertEqual(obs["obs"][-6:], do["action"])
            self.assertEqual(obs["base"], obs["action"])
            self.assertIsNone(a["decisions"][0]["prev"])
            result = rr.paired(a, b, self.case, self.h, do)
            self.assertTrue(result["memory_changed"])
            self.assertFalse(result["execution_changed"])
            self.assertFalse(result["trajectory_changed"])
            self.assertEqual(result["advantage"], 0.)
            self.assertEqual(b["data"]["row"]["reason"], "NOT_CERTIFIED")

    def test_never_reached_is_not_a_zero_reward_label(self):
        a = rr.simulate(self.case, self.h)
        do = dict(index=3, action=pc.U0.tolist())
        b = rr.simulate(self.case, self.h, do)
        self.assertFalse(b["reached"])
        with self.assertRaisesRegex(ValueError, "not reached"):
            rr.paired(a, b, self.case, self.h, do)

    def test_no_heldout_or_invalid_actions_and_hook_cleanup(self):
        with self.assertRaisesRegex(ValueError, "fit cases"):
            rr.simulate(dict(self.case, split="hold"), self.h)
        a, _, do = self.pair()
        with self.assertRaisesRegex(ValueError, "unchanged"):
            rr.simulate(self.case, self.h, dict(index=1, action=a["decisions"][1]["base"]))
        for invalid in (dict(index=True, action=pc.U0.tolist()), dict(index=-1, action=pc.U0.tolist()),
                        dict(index=0, action=[float("nan")]*6), dict(index=0, action=[True]*6),
                        dict(index=0, action=[.5]*5)):
            with self.assertRaises(ValueError):
                rr.simulate(self.case, self.h, invalid)
        do["action"][0] = .3 if a["decisions"][0]["action"][0] > .6 else .95
        with self.assertRaisesRegex(ValueError, "correction box"):
            rr.simulate(self.case, self.h, do)
        self.assertIs(ca.fly, _refusal)

    def test_integrity_before_and_after_intervention(self):
        a, b, do = self.pair()
        altered = deepcopy(b)
        altered["data"]["row"]["G"] = 1.
        with self.assertRaisesRegex(ValueError, "digest"):
            rr.verify(altered, self.case, self.h, do)
        for key, msg in (("state_sha256", "pre-intervention"), ("base", "network proposal"),
                         ("action", "retained action"), ("prev", "clock or memory")):
            altered = deepcopy(b)
            if key == "state_sha256":
                altered["decisions"][1][key] = "0"*64
            else:
                altered["decisions"][2][key][0] += .01
            _reseal(altered)
            with self.assertRaisesRegex(ValueError, msg):
                rr.paired(a, altered, self.case, self.h, do)
