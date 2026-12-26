"""Paired fit selection cannot trade away an observed hit or bypass the independent screen."""
from copy import deepcopy
from unittest import TestCase, skipUnless
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import contract as t, curriculum, flights, open_design as grid, return_checkpoint as cp
from . import return_rescue as rr, return_panel as rp, space, sequential
from .test_open_checkpoint import checkpoints, SyntheticPool
from .test_runner import record


@skipUnless(curriculum.OPEN and space.CENTER_ONLY, "requires OPEN")
class FitRescue(TestCase):
    def setUp(self):
        self.cases = [v["case"] for v in grid.sample(grid.depths(),1,"fit",prior=grid.PRIOR)[:3]]
        self.key = t.digest("collector")
        self.models = {arm:t.digest(arm) for arm in rr.ARMS}
        self.points = [dict(case=case, kind="rows" if i < 2 else "sentinels", collector=self.key,
                            reference=self.ref(case,i>0)) for i,case in enumerate(self.cases)]
        self.data = dict(protected=self.marks("protected",[False,True,True]),
                         fresh=self.marks("fresh",[True,True,True]))

    def ref(self, case, hit):
        from .return_batch import OUTCOME_FIELDS
        row = dict(record(dict(case=case, **case["target"]),hit,self.key),wall_s=1.)
        return {k:row[k] for k in OUTCOME_FIELDS}

    def marks(self, arm, hits):
        return [dict(actor=self.models[arm],case_id=case["case_id"],result=self.ref(case,hit))
                for case,hit in zip(self.cases,hits,strict=True)]

    def verdict(self):
        return rr.decide(self.points,self.models,self.data,self.key,t.digest("packet"),{},t.digest("return"))

    def test_replay_and_hit_loss(self):
        event = dict(returns=dict(summary=dict(memory=dict(references=2)),evidence=t.digest("return")),
                     collector=self.key, challenge=self.verdict(),screen=dict(proposal=self.models["fresh"]))
        self.assertEqual(rr.validate(event),"fresh")
        self.assertEqual(event["challenge"]["flights"],6)
        for attack in ("rows","actor","reference","result"):
            changed = deepcopy(event)
            a = changed["challenge"]
            if attack == "rows":
                a["rows"]["fresh"].reverse()
            elif attack == "actor":
                a["fresh"] = t.digest(0)
            elif attack == "reference":
                a["points"][1]["case"]["split"] = "hold"
            else:
                a["outcomes"]["fresh"]["rescued_ids"] = []
            with self.assertRaises(ValueError):
                rr.validate(changed)
        self.data["fresh"] = self.marks("fresh",[True,False,True])
        self.assertEqual(self.verdict()["chosen"],"protected")
        self.data["protected"] = self.marks("protected",[True,True,False])
        self.assertEqual(self.verdict()["chosen"],"collector")

    def test_tie_and_no_rescue(self):
        self.data["protected"] = self.marks("protected",[True]*3)
        self.assertEqual(self.verdict()["chosen"],"protected")
        self.data["fresh"] = self.marks("fresh",[False,True,True])
        self.assertIn("NO_RESCUE",self.verdict()["outcomes"]["fresh"]["reasons"])
        self.data["fresh"][0]["result"].update(failure_category="CERTIFICATION_REJECTED",G=-4.)
        self.assertIn("CERTIFICATION_REJECTED",self.verdict()["outcomes"]["fresh"]["reasons"])

    def test_formal_gate_retains_each_parent_hit(self):
        gate = dict(accepted=True, rescued=12, lost=1, reasons=[])
        result = rp.protect_admission(gate)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reasons"],["PARENT_HIT_LOSS"])
        self.assertTrue(gate["accepted"])
        self.assertEqual(rp.protect_admission(result),result)
        self.assertTrue(rp.protect_admission(dict(gate,lost=0))["accepted"])
        refused = dict(gate,accepted=False,reasons=["NO_RETURN_GAIN"])
        self.assertEqual(rp.protect_admission(refused)["reasons"],["NO_RETURN_GAIN","PARENT_HIT_LOSS"])

    def test_unchecked_fallback_cannot_override_fit_veto(self):
        points = rp.sample(grid.depths(),1)
        models = {role:t.digest(role) for role in cp.ROLES}
        rows = {role:[record(p,True,sha) for p in points] for role,sha in models.items()}
        def decision(v):
            return cp.decision(points,rows,models,t.digest(2),t.digest(3),fit_choice=v)["choice"]
        self.assertEqual(decision("collector"),"collector")
        self.assertEqual(decision("fresh"),"proposal")
        rows["proposal"][0] = record(points[0],False,models["proposal"])
        self.assertEqual(decision(None),"imitation")
        self.assertEqual(decision("fresh"),"collector")

    def test_challenger_and_real_packet_resume(self):
        actor, model, diag = checkpoints()
        for p in self.points:
            p["collector"] = actor["sha256"]
        bank = dict(rows=self.points[:2],sentinels=self.points[2:])
        batch = dict(memory=bank,actor=actor["sha256"],examples=[],evidence=t.digest("training"),
                     summary=dict(trainable=0,memory=dict(sha256=t.digest(bank),references=2)))
        diag["raw_imitation_heads"] = diag["imitation_heads"]
        diag["retention"] = dict(raw=t.digest(diag["raw_imitation_heads"]))
        model["fit_identity"].update(retention=t.digest(diag["retention"]),generation=grid.ORIGIN+2)
        model["fit_identity"]["return_learning"].update(
            examples=t.digest([]),lineage=dict(collector=actor["sha256"]))
        del model["sha256"]
        diag["policy"] = model["sha256"] = t.digest(model)
        saved = deepcopy(model)
        pool = SyntheticPool("proposal")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(curriculum,"ROOT",root), patch.object(flights,"ROOT",root), \
                 patch.object(sequential,"ROOT",root), patch.object(flights,"check_flight"):
                def run(verify):
                    flights.model.cache_clear()
                    job = curriculum.Curriculum.__new__(curriculum.Curriculum)
                    job.pool, job.key, job.verify, job.total = pool, t.digest("trial"), verify, 0
                    job.trajectory, job.improvement, job.behavior = [],dict(batch=batch),actor
                    _,result = job.challenge(2,model,diag)
                    self.assertEqual(job.total,6)
                    self.assertEqual(result["chosen"],"protected")
                    return result
                original = run(False)
                self.assertEqual(original,run(False))
                self.assertEqual(original,run(True))
                self.assertEqual(len(pool.jobs),6)
                self.assertEqual(model,saved)
                diag["raw_imitation_heads"]["plan"][-1][0]+=.1
                with self.assertRaises(ValueError):
                    run(True)
        flights.model.cache_clear()
