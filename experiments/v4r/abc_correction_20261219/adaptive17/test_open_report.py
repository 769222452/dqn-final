"""Synthetic end-to-end records for the open curriculum. No simulator or archive access."""
import csv
from io import StringIO
from unittest import TestCase, skipUnless

from . import contract as t, open_design as plan, open_report as rep, space
from .test_curriculum_design import sample_roles
from .test_evidence import fixture_row
from .test_runner import record


def read(files, name):
    return list(csv.DictReader(StringIO(files[name+".csv"].decode())))


def build():
    latest = retained = rep.curriculum_source.MODEL
    history = []
    prior, d = plan.PRIOR, plan.depths()
    for r in range(1, plan.ROUNDS+1):
        fit = plan.sample(d,r,"fit",prior=prior)
        snap = plan.observe(d,r,fit,sample_roles(fit,actor=retained),history,retained)
        visits = [dict(cell=p["cell"], tile=p["tile"], split="fit", teacher_hit=True, student_hit=True,
                       used=0, plan=0, correction=0, raw=1) for p in fit]
        diag = dict(visits=visits, weights={k:dict(support={}) for k in ("train_plan","train_correction")})
        points = plan.sample(d,r,"admit",snap["groups"],prior=prior)
        assignment = plan.admission(snap,r,points,prior=prior)
        gate = t._paired_gate(points,[record(p,r!=5) for p in points],
                              [record(p) for p in points],assignment)
        parent = rep.return_lineage.parents(history, latest, retained)
        candidate = t.digest(["candidate",r])
        runs = 2*(plan.FIT+plan.HOLD+len(points)) + 80 + plan.FIT*int(parent["collector"]!=retained)
        returns = dict(flights=80,evidence=t.digest(["evidence",r]),updates=dict(plan={},correction={}),
                       summary=dict(references=16,branches=64,skipped=0,positive=0,negative=0,
                                    zero=64,trainable=0,rescued=0,lost=0))
        event = dict(snap, generation=r, fit_generation=plan.ORIGIN+r, gate=gate,
                     candidate=candidate, champion_before=retained, lineage=parent,
                     champion_after=candidate if gate["accepted"] else retained,
                     collector=parent["collector"], returns=returns, new_flights=runs,
                     coverage=rep.summarize(diag,r,snap),tiles=rep.tile_counts(visits),
                     collector_metrics=t.metrics([record(p) for p in fit+fit[:plan.HOLD]]))
        history.append(event)
        d,prior=snap["next_depths"],snap["fit_totals"]
        latest,retained=candidate,event["champion_after"]
    base = plan.panels()
    panel = base + plan.extension(d)
    frozen = dict(history_sha=t.digest(history),base_panel_sha=t.digest(base),panel_sha=t.digest(panel),
                  accepted=[5],depths=d,hybrid=True,return_protocol=t.digest(rep.return_learning.SPEC),
                  teacher_sha=t.c.teacher_model()["sha256"],models=dict(champion=retained),applied=retained)
    rows = [fixture_row(p,"champion",frozen,hit=i!=0) for i,p in enumerate(panel)]
    return panel,dict(champion=rows[::-1]),history,frozen


@skipUnless(space.CENTER_ONLY, "requires center")
class OpenReportChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel,cls.rows,cls.history,cls.frozen = build()

    def test_per_tile_attempts_and_distinct_panels(self):
        files = rep.render(self.panel,self.rows,self.history,self.frozen)
        center = [v for v in read(files,"coverage") if v["region"] in plan.CENTER]
        self.assertEqual(len(center),4*plan.ROUNDS)
        self.assertTrue(all(v["protected"]=="True" and v["mastery"]=="INSUFFICIENT_N" for v in center))
        counts = {(r["panel"],r["group"]):r for r in read(files,"results")}
        self.assertEqual(counts["historical","all"]["hits"],"1199")
        self.assertEqual(counts["fresh","all"]["hits"],"1200")
        self.assertEqual(counts["fresh","x0y9"]["n"],"12")
        self.assertEqual(sum(int(counts["fresh",k]["n"]) for k in rep._AREAS),1200)
        for side in plan.DIRECTIONS:
            self.assertEqual(int(counts["fresh",side]["n"]),108 if "_" in side else 144)
            self.assertIn(rep._AREAS[side],files["report_zh.md"].decode())
        self.assertEqual(counts["fresh","core"]["n"],"192")
        self.assertNotIn(("fresh","unseen"),counts)
        self.assertEqual(len(self.panel),2832)
        self.assertEqual(counts["extension","all"]["n"],str(len(self.panel)-2400))
        self.assertEqual(len(read(files,"cases")),len(self.panel))
        tiles = [x for x in read(files,"tile_totals") if x["region"]==x["tile"]]
        self.assertEqual(len(tiles),120)
        self.assertTrue(all(t["fit"]=="100" and t["labelled_tasks"]=="0" for t in tiles))
        self.assertEqual(sum(int(t["fit_through_selection"])>0 for t in tiles),24)
        self.assertEqual(sum(t["fit_through_selection"]=="25" for t in tiles),12)
        self.assertTrue(any("-" in t["tile"] for t in tiles))
        for status in ("seen","later","unseen"):
            self.assertEqual(sum(int(r["n"]) for (p,k),r in counts.items() if k==status),
                             sum(1 for r in read(files,"cases") if r["support"]==status))

    def test_reject_duplicate_or_incomplete_records(self):
        rows = self.rows["champion"]
        for invalid in [rows[1:], rows[1:]+[rows[1]]]:
            with self.assertRaises(ValueError):
                rep._evaluation(self.panel,dict(champion=invalid),self.frozen,[])

    def test_reject_bad_first_batch_and_return_counts(self):
        first = self.history[0]
        tile = first["depths"]["current"][0]
        bad = dict(first["tiles"])
        bad[tile] = dict(bad[tile],fit=24)
        for field in [dict(tiles=bad),dict(returns=dict(first["returns"],flights=79)),
                      dict(new_flights=1),dict(gate=dict(first["gate"],lost=1))]:
            events = [dict(first,**field)] + self.history[1:]
            with self.assertRaises(ValueError):
                rep.validate_history(events,dict(self.frozen,history_sha=t.digest(events)))
