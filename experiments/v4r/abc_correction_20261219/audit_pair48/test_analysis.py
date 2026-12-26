"""Safety checks for audit metrics. No new simulations."""
from copy import deepcopy
from unittest import TestCase
import numpy as np
from . import archive, diagnose, heldout, risks


def flight_fixture():
    return dict(row=dict(case_id='abc',level='L2',seed=17,target_range_km=2225,
                        target_speed_mps=1400,scenario_id='L2_17',hit=True,G=1.,
                        dD_km=1,dV_mps=1,failure_category='COMPLETED_HIT'),
                plans=[],requests=[],certified_cl_values=[.04,.05],
                steps=[[0,3,1,2,3,4,0,0,20,30,2]],
                execution=[dict(committed=True,certified_index=0,certified_cl=.04,
                                source=20,target=30,switches=2)])


def fixture(seed=1):
    return dict(case=dict(scenario={'seed':seed},case_id=str(seed),split='fit'),index=0,ref=False,
                decision=dict(index=0,obs=[seed]*30,base=[.3]*6,t=0),
                trials=[dict(seed=seed,case_id=str(seed),full=True,trial=1,G=[-1.,1.],
                             action6=[.36]+[.3]*5,hit=[False,True]),
                        dict(seed=seed,case_id=str(seed),full=True,trial=2,G=[-1.,-2.],
                             action6=[.25]+[.3]*5,hit=[False,False])])


class PairedCheck(TestCase):
    def test_cl_is_not_geometry(self):
        a=flight_fixture()
        b=deepcopy(a)
        b['execution'][0].update(certified_index=1,certified_cl=.05)
        row=archive.diff(a,b)
        self.assertEqual(row['cl'],[1,0])
        self.assertEqual(row['geometry'],[0,None])
        b['execution'][0]['certified_index']=-1
        with self.assertRaises(ValueError):
            archive.diff(a,b)

    def test_geometry_independent_of_cl(self):
        a=flight_fixture()
        b=deepcopy(a)
        b['execution'][0].update(target=31)
        with self.assertRaises(ValueError):
            archive.diff(a,b)
        b['steps'][0][9]=31
        row=archive.diff(a,b)
        self.assertEqual(row['cl'],[0,None])
        self.assertEqual(row['geometry'],[1,0])

    def test_wrong_target_same_seed_rejected(self):
        a=flight_fixture()
        b=deepcopy(a)
        b['row']['target_speed_mps']+=1
        with self.assertRaises(ValueError):
            archive.diff(a,b)

    def test_first_request_clocks(self):
        self.assertIsNone(diagnose.first([1,2],[1,2]))
        self.assertEqual(diagnose.first([1,2,3],[1,3,4]),12)
        self.assertEqual(diagnose.first([1,2,3],[5,2,3]),0)

    def test_repeated_or_unpaired_training_cases(self):
        for field, value in [('G',[0.,np.nan]),('seed',99),('case_id','bad'),
                             ('full',False),('trial',2),('hit',[True,False])]:
            x=fixture()
            x['trials'][0][field]=value
            with self.assertRaises(ValueError):
                heldout.validate([x])
        with self.assertRaises(ValueError):
            heldout.validate([fixture(),fixture()])
        x=fixture()
        x['case']['split']='admission'
        with self.assertRaises(ValueError):
            heldout.validate([x])

    def test_no_test_outcome_in_choice(self):
        q=fixture()
        before=heldout.options(q)
        train=[fixture(2),fixture(3),fixture(4)]
        scores,counts=heldout.fit_scores(train,before)
        self.assertEqual(counts,{1:3,2:3})
        self.assertTrue(all(heldout.choose(v)==1 for v in scores.values()))
        for t in q['trials']:
            t.update(G=[0.,-100.],hit=[False,False])
        q.update(group='unknown')
        after,_=heldout.fit_scores(train,heldout.options(q))
        self.assertEqual(after,scores)

    def test_sparse_or_nonpositive_keeps_reference(self):
        q=fixture(3)
        for train in ([],[fixture(1)]):
            scores,_=heldout.fit_scores(train,heldout.options(q))
            self.assertTrue(all(heldout.choose(v) is None for v in scores.values()))
        self.assertIsNone(heldout.choose({1:-.1,2:0.}))

    def test_uniform_reference(self):
        r=heldout.uniform([fixture(1),fixture(2)])
        self.assertAlmostEqual(r['mean_delta_G'],.5)
        self.assertAlmostEqual(r['expected_rescues'],1.)
        self.assertEqual(r['pmf_rescues'],[.25,.5,.25])

    def test_relative_margin(self):
        for d,v,u in [(5.,0,1.),(0.,-25.,1.),(-3.,10.,.6),(0.,0.,0.)]:
            self.assertEqual(risks.used(dict(dD_km=[d],dV_mps=[v])),u)

    def test_protection_ranking_ignores_candidate(self):
        row=lambda k,d: dict(case_id=k,hit=[True,True],dD_km=[d,1.],dV_mps=[1.,1.])
        r=dict(round='r02',train=[row('a',1.),row('b',-4.)],samples=[])
        before=list(risks.anchor_sensitivity(r))
        self.assertEqual([x['case'] for x in before],['b','a'])
        r['train'][0]['hit'][1]=False
        r['train'][0]['dD_km'][1]=100.
        self.assertEqual([x['case'] for x in risks.anchor_sensitivity(r)],['b','a'])
