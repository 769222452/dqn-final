"""Independent paired estimators and record-check tests without a simulator."""
import copy
import math
import unittest

from crosscheck71 import paired, compare, design, audit_body


def cases(vals,n):
    return [dict(seed=str(i),tile=str(i//n),A=dict(hit=int(x>0),G=float(x)),
                 B=dict(hit=int(x<0),G=0.)) for i,x in enumerate(vals)]


def flight():
    r=dict(seed=9,scenario_id='L2_9',case_id='task_9',level='L2',t_end=1200,
        target_range_km=2200.,target_speed_mps=1400.,range_km=2195.,V_end=1425.,G=1.,
        dD_km=-5.,dV_mps=25.,min_margin=.25,wall_s=11.,hit=True,reason='END',
        physical_violation=False,violated_constraints=[],failure_category='COMPLETED_HIT',
        controller=dict(morph=True,policy_sha256='weights'),
        evidence_stats=dict(oracle_attempts=0,oracle_solver_calls=dict(pre=0,post=0),
             minimum_margins=dict(dynamic_pressure=.25),quantity_extrema={'q_pa':[1000,60000]},
             committed_steps=400,actual_truth_violation_steps=0))
    v=dict(frozen_id='model',restart_s=0,labels=[],data=dict(row=r,
           steps=[[i*3,(i+1)*3,1,1425.,0.,2195000.] for i in range(400)]))
    x=dict(seed='9',task='task_9',target_range_km=2200.,target_speed_mps=1400.)
    return [x,'J',v,'model',dict(model='weights')]


class CrossCheckTests(unittest.TestCase):
    def test_exact(self):
        v=paired(cases([1]*7+[-1],4),'A','B',4)
        self.assertEqual((v['net'],v['delta'],v['p']),(6,.75,18/256))
        self.assertAlmostEqual(v['stratified_se'],.25)

    def test_identical(self):
        r=paired(cases([0]*8,4),'A','B',4)
        self.assertEqual((r['low'],r['high'],r['p']),(0,0,1))

    def test_tied(self):
        r=paired(cases([-1,1]*4,4),'A','B',4)
        self.assertEqual((r['p'],r['delta']),(1.,0.))

    def test_pairing(self):
        q=cases([0]*4,4)
        with self.assertRaises(ValueError):paired(q[:-1],'A','B',4)
        with self.assertRaises(ValueError):paired(q+q,'A','B',4)
        q[0]['A']['hit']=2
        with self.assertRaises(ValueError):paired(q,'A','B',4)

    def test_numerical(self):
        r=paired(cases([1]*6,3),'A','B',3)
        t=dict(**r,rate_difference=r['delta'],G_difference=r['delta_G'])
        compare(r,t)
        with self.assertRaises(ValueError): compare(r,dict(t,p=0))
        with self.assertRaises(ValueError): compare(r,dict(t,high=float('nan')))

    def test_tile(self):
        a=[dict(seed=str(i),task=str(i),tile='x0y0',target_range_km=2187.5+i,target_speed_mps=1325.)for i in range(2)]
        design(a,2,1)
        b=copy.deepcopy(a)
        b[1]['target_range_km']=2187.5
        with self.assertRaises(ValueError):design(b,2,1)
        a[0]['target_speed_mps']=1350.
        with self.assertRaises(ValueError):design(a,2,1)

    def test_outcomes(self):
        self.assertEqual(audit_body(*flight())['hit'],1)
        for key,val in [('hit',False),('scenario_id','L2_10'),('failure_category','COMPLETED_MISS'),
                        ('range_km',2201),('V_end',math.nan),('physical_violation',True)]:
            t=flight()
            t[2]['data']['row'][key]=val
            with self.assertRaises(ValueError):audit_body(*t)
        q=flight()
        q[2]['data']['row']['evidence_stats']['oracle_solver_calls']['post']=1
        with self.assertRaises(ValueError):audit_body(*q)
