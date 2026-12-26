"""Positive, incompatible, recurrent and stale evidence cases for OPEN retention."""
import os
from copy import deepcopy
from unittest import TestCase, skipUnless
from . import return_guard as rg, return_learning as rl
from .contract import np, pc, digest
from .test_curriculum_return_actor import pair
from .test_learn import visit


@skipUnless(os.environ.get("ADAPTIVE17_OPEN") == "1", "requires OPEN")
class RetentionTests(TestCase):
    def setUp(self):
        n = pc.OBS_DIM
        z = [np.zeros_like(a).tolist() for a in pc.init(np.random.default_rng(17), [n,48,48,6])]
        z[0][0][0] = z[2][0][0] = 1.
        self.h = {"plan":z, "correction":deepcopy(z)}
        self.actor = dict(sha256="a"*64, plan_head=z, correction_head=deepcopy(z),
                          obs_mean=[0.]*n, obs_std=[1.]*n)
        self.fit = visit(1,"fit",teacher_hit=False,parent=self.actor)
        self.fit.update(split="fit", generation=12)
        self.batch = dict(actor=self.actor["sha256"],memory=dict(rows=[]),examples=[])
        self.ctx = rg.materialize([self.fit],12,self.batch)
        self.x = self.fit["student"]["labels"][0][0]
        self.mu,self.sd = np.zeros(n),np.ones(n)

    def test_no_hold_or_stale_visits_or_failed_teacher(self):
        bad = dict(generation=12,split="hold")
        self.assertEqual(self.ctx,rg.materialize([bad,self.fit,dict(bad,generation=11,split="fit")],12,self.batch))
        self.fit["teacher"]["row"]["hit"] = False
        x = rg.materialize([self.fit],12,self.batch)
        self.assertTrue(x["visits"])
        self.assertFalse(x["labels"]["plan"] or x["labels"]["correction"])
        self.fit["student"]["row"]["controller"]["policy_sha256"] = "d"*64
        with self.assertRaises(ValueError):
            rg.materialize([self.fit],12,self.batch)

    def test_zero_advantage_hit_must_be_protected(self):
        row = dict(case=self.fit["case"],reference_hit=True,collector=self.actor["sha256"],advantage=0.)
        self.batch["memory"]["rows"].append(row)
        with self.assertRaises(ValueError):
            rg.materialize([],12,self.batch)
        row["protected_visit"] = dict(source="b"*64,observations=self.ctx["visits"][0]["obs"])
        ctx = rg.materialize([],12,self.batch)
        self.assertEqual(len(ctx["visits"]),1)
        self.assertEqual(ctx["labels"],dict(plan=[],correction=[]))
        row["protected_visit"]["observations"].pop()
        with self.assertRaises(ValueError):
            rg.materialize([],12,self.batch)

    def test_recursive_combined_drift_rejects_small_repeated_deltas(self):
        ctx = self.ctx
        ctx["visits"][0]["memory"] = True
        raw = deepcopy(self.h)
        raw["correction"][-1][0] = .0018
        # One raw sigmoid change is < .0005; the 24-step retained sum exceeds it.
        joint = rg.Joint(ctx,self.actor,self.h)
        with self.assertRaises(ValueError):
            joint.commit("correction",raw["correction"])
        joint.commit("plan",raw["plan"])
        with self.assertRaises(ValueError):
            joint.commit("correction",raw["correction"])
        fitted, proof = rg.blend(self.actor,raw,ctx)
        self.assertLess(proof["fraction"],1.)
        self.assertGreater(proof["fraction"],0.)
        self.assertLessEqual(proof["retest_drift"],rg.SPEC["blend_retest"])
        joint.commit("correction",fitted["correction"])
        self.assertEqual(digest(raw),proof["raw"])

    def test_masked_conflict_cannot_unlock_untouched_outputs(self):
        ctx = deepcopy(self.ctx)
        ctx["visits"] = []
        ctx["labels"]["plan"] = [("learn",self.x,[0.]*6)]
        joint = rg.Joint(ctx,self.actor,self.h)
        params = [np.asarray(p) for p in self.h["plan"]]
        guard = rg.Guard(ctx,"plan",params,self.mu,self.sd,joint)
        delta = np.zeros((49,6))
        delta[-1,0] = .1
        fixed = guard.restrict(delta)
        self.assertEqual(guard.record["conflict_repairs"],1)
        self.assertLessEqual(float((guard.grad*fixed).sum()),0.)
        self.assertTrue(np.array_equal(fixed[:,1:],delta[:,1:]))

    def test_same_observation_blocks_move_but_other_state_can_improve(self):
        ctx = self.ctx
        ctx["labels"]["plan"] = []
        for different in (False,True):
            x = pair()
            x["obs"] = self.x.copy()
            x["obs"][0] += float(different)
            joint = rg.Joint(ctx,self.actor,self.h)
            _,trace = rl.improve("plan",self.h["plan"],self.mu,self.sd,dict(examples=[x]),
                                 protection=ctx,joint=joint)
            self.assertEqual(trace["changed"],different)
            self.assertLessEqual(trace["retention"]["hard_logit_shift"],1.e-12)
            self.assertEqual(trace["retention"]["teacher_states"],0)

    def test_teacher_opposition_cannot_be_overridden_by_nonzero_reward(self):
        ctx = self.ctx
        ctx["visits"] = []
        x = pair()
        ctx["labels"]["plan"] = [("conflict",x["obs"],[0.]*6)]
        joint = rg.Joint(ctx,self.actor,self.h)
        after,info = rl.improve("plan",self.h["plan"],self.mu,self.sd,dict(examples=[x]),
                                protection=ctx,joint=joint)
        self.assertEqual(after,self.h["plan"])
        self.assertFalse(info["changed"])
        self.assertGreater(info["retention"]["conflict_repairs"],0)
