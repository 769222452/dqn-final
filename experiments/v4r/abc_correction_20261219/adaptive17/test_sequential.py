"""Reduced optimizer with real policy checks, plus a synthetic 12-round schedule."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from . import sequential as s, space
from .test_learn import EXPERIMENT, history, visit


@skipUnless(space.CENTER_ONLY, "requires center")
class Sequential(TestCase):
    def test_weights(self):
        rows=[(0,"a",1,"a",False),(1,"a",2,"b",True),(2,"a",3,"c",False)]
        self.assertEqual(s.learn._weights(rows,2,True).tolist(),[1/6,1/3,1/2])
        self.assertEqual(s.learn._weights(rows,2,True,balanced=True).tolist(),[.25,.5,.25])
        for balanced in (True,False):
            self.assertEqual(s.learn._weights(rows,2,False,balanced=balanced).tolist(),[1/3]*3)

    def test_exact_first_import(self):
        spec=deepcopy(s.learn.SPEC)
        spec["bc"]["steps"]=spec["dagger"]["steps"]=8
        spec["optimizer"].update(batch=16,eval_every=4)
        with patch.object(s.learn,"SPEC",spec):
            data=history()
            bc,_=s.learn.fit(data,None,0,EXPERIMENT)
            data.extend([visit(6,parent=bc),visit(7,"hold",parent=bc)])
            first,_=s.learn.fit(data,bc,1,EXPERIMENT)
            data.extend([visit(8,parent=first,generation=2),visit(9,"hold",parent=first,generation=2)])
            key="b"*64
            pin=(EXPERIMENT,first["sha256"])
            for opts in ({},{"import_first":(EXPERIMENT,bc["sha256"])},
                         {"import_first":pin,"balanced":True}):
                with self.assertRaises(ValueError):
                    s.learn.fit(data,first,2,key,**opts)
            candidate,detail=s.learn.fit(data,first,2,key,import_first=pin)
            self.assertEqual(detail["identity"],candidate["fit_identity"])
            self.assertEqual(detail["collectors"],{"1":bc["sha256"],"2":first["sha256"]})
            self.assertEqual(candidate["fit_identity"]["plan_data"][:-1],first["fit_identity"]["plan_data"])
            with self.assertRaisesRegex(ValueError,"wrong DAgger collector"):
                s.learn.fit(data[:-1]+[visit(9,"hold",parent=bc,generation=2)],first,2,key,import_first=pin)

    def test_rejections_and_later_acceptance(self):
        def actor(i): return {"sha256":str(i)}
        def decision(i): return dict(accepted=i==5,reasons=[] if i==5 else ["NO_RETURN_GAIN"],
                                     candidate_metrics={"hits":1},parent_metrics={"hits":1})
        study=object.__new__(s.Study)
        study.training=[{"admit":[g]} for g in range(13)]
        study.history,study.trajectory=[],[]
        study.old=[{"candidate_metrics":{}} for _ in study.training]
        study.initial,study.first=decision(1),actor(1)
        study.champion=study.latest=actor(0)
        study.save=lambda *args: None
        visits=[]
        def collect(g):
            if g: visits.append(study.latest["sha256"])
        study.collect=collect
        def fit(g,balanced=False):
            if balanced:
                self.assertEqual(g,12)
                return dict(actor("ablation"),fit_identity={"plan_data":[]})
            self.assertEqual(study.latest,dict(actor(g-1),fit_identity={"plan_data":[]}) if g>2 else actor(1))
            return dict(actor(g),fit_identity={"plan_data":[]})
        study.fit=fit
        study.fly=lambda *args:None
        with patch.object(s,"paired",side_effect=lambda p,r,g:decision(g)),redirect_stdout(StringIO()):
            study.train()
        self.assertEqual(visits,list(map(str,range(12))))
        self.assertEqual(study.latest["sha256"],"12")
        self.assertEqual(study.champion["sha256"],"5")
        self.assertEqual([h["champion_before"] for h in study.history],["0"]*5+["5"]*7)
        self.assertEqual(study.balanced["sha256"],"ablation")
        with self.assertRaises(ValueError):
            s.update(actor(5),actor(6),dict(accepted=True,reasons=["NEW_PHYSICAL_EVENT"]))

    def test_seals_are_immutable(self):
        with TemporaryDirectory() as path,patch.object(s,"ROOT",Path(path)):
            s.publish("panels.json",{"a":42},False)
            s.publish("panels.json",{"a":42},True)
            for read in (True,False):
                with self.assertRaises(ValueError): s.publish("panels.json",{"a":43},read)

    def test_panel_registry_and_budget(self):
        seen=set()
        p=s.sd.new_panels(seen)
        self.assertEqual(len(seen),2*(672+192))
        with self.assertRaises(ValueError): s.sd.new_panels(seen)
        self.assertEqual(sum(4*len(a) for a in p.values())+11*(192+2*192),s.sd.BUDGET)
