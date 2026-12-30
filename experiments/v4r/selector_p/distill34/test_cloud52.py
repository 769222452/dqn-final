"""Bridge and queue invariants, no cloud credentials or CPU reservations needed."""
import unittest
from pathlib import Path
import sys
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parent/'cloud52'))
import design52 as m,bridge52 as b

class TestCloud52(unittest.TestCase):
    def specimen(self):
        return {'data':{'row':dict(G=1.,dD_km=0.,dV_mps=1.,min_margin=.05,t_end=1200,reason='END',
               level='L2',hit=True,physical_violation=False,n_switches=0,failure_category='COMPLETED_HIT'),
               'execution':[dict(source=1,target=2,t=0.,switches=1,committed=True)],'steps':[[2]]}}

    def test_numerical_equivalence_distinct_from_bits(self):
        z=self.specimen();w=deepcopy(z)
        w['data']['row']['dD_km']+=1.e-11
        w['data']['steps'][0][0]+=1.e-11
        out=b.diff(z,w)
        self.assertTrue(out['ok'])
        self.assertFalse(out['trajectory_equal'])
        self.assertFalse(out['exact_row'])

    def test_material_difference(self):
        z=self.specimen();w=deepcopy(z)
        w['data']['row']['dV_mps']+=1.e-4
        self.assertFalse(b.diff(z,w)['ok'])

    def test_same_endpoint_new_shape(self):
        z=self.specimen();w=deepcopy(z)
        w['data']['execution'][0]['source']=4
        self.assertFalse(b.diff(z,w)['ok'])

    def test_lost_step(self):
        z=self.specimen();w=deepcopy(z)
        w['data']['execution']=[]
        self.assertFalse(b.diff(z,w)['ok'])

    def test_duplicate_seed(self):
        s=dict(schema='p52/v1',stage='bridge',actor='physical',bridge=None,
               panels=dict(bridge52=[m.population.cases('development')[0]]*16))
        with self.assertRaisesRegex(ValueError,'duplicate'):m.check_spec(s)

    def test_cannot_use_dev_candidates_on_audit(self):
        s=dict(schema='p52/v1',stage='audit',actor='physical',bridge=dict(ok=True,n=48),panels={})
        with self.assertRaisesRegex(ValueError,'audit freeze'):m.check_spec(s)

    def test_cannot_hide_audit_in_bridge(self):
        s=dict(schema='p52/v1',stage='bridge',actor='physical',bridge=None,
               panels=dict(bridge52=m.population.cases('confirm')[:16]))
        with self.assertRaises(ValueError):m.check_spec(s)

    def test_full_pair_and_platform(self):
        s=dict(panels=dict(confirm=[dict(seed='2'),dict(seed='1')],archive=[dict(seed='4')]),
               training_binding={'system':'windows'})
        z=dict(name='confirm',policy_sha='hash')
        a=m.batches(s,z,dict(system='Linux'))
        self.assertNotEqual(m.digest(a),m.digest(m.batches(s,z,dict(system='other'))))
        for g in s['panels']:
            self.assertEqual(a['eval_confirm_'+g]['basis'],m.digest(a[g]))
            self.assertEqual(a[g]['platform'],a['eval_confirm_'+g]['platform'])
        self.assertEqual([(x['seed'],r)for _,x,r in m.order(a)],[(i,k)for i in '214' for k in 'TIJ'])
