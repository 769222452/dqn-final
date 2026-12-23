"""Local integrity tests on the sealed pilot. Does not execute a simulator step."""
import unittest
from target_rl.v4r.validation import InvalidScientificOutcome
from .search import *
from .evaluate import paired, differences, metrics, table, eval_design


class ARSTests(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(experiment(), 'a6f9d045838cd489954d71994347dc4ca8742c69d4e00ff5c08236ca893a6fc5')
        self.assertEqual(len(CASES),280)
        self.assertFalse(c.CFG['chain']['true_ocp_fallback'])
        self.assertFalse(load(OUT/'protocol.json')['lookahead'])
        self.assertEqual(ca.runtime().transition.duration,8)
        self.assertFalse(any(k.split('.')[0] in {'joint17','adjacent17'} for k in sys.modules))

    def test_zero(self):
        self.assertEqual(policy([0]*6),parent())
        self.assertEqual(policy([0]*6)['sha256'],PARENT)
        self.assertIsNot(policy([0]*6),parent())

    def test_bias_only(self):
        new=policy([.5]*6)
        self.assertNotEqual(new['sha256'],PARENT)
        self.assertEqual(new['plan_head'],parent()['plan_head'])
        self.assertEqual(new['drag_model'],parent()['drag_model'])
        self.assertEqual(new['correction_head'][:-1],parent()['correction_head'][:-1])
        np.testing.assert_allclose(np.array(new['correction_head'][-1])-parent()['correction_head'][-1],
                                   np.array(SPEC['scale'])/2,rtol=0,atol=1.e-15)
        self.assertEqual(parent()['sha256'],PARENT)
        self.assertNotIn('direct_search',parent())

    def test_modified_other_parameters(self):
        for field in ('correction_head','plan_head'):
            p=policy([.25]*6)
            orig=p.pop('sha256')
            p[field][1][0]+=.125
            p['sha256']=digest(p)
            self.assertNotEqual(orig,p['sha256'])
            with self.assertRaises(ValueError):check_model(p)
        p=policy([.25]*6)
        p['drag_model']['sha256']='f'*64
        p.pop('sha256')
        p['sha256']=digest(p)
        with self.assertRaises(ValueError):check_model(p)

    def test_invalid(self):
        for v in ([0.]*5,[float('nan')]*6,[float('inf')]*6):
            with self.assertRaises(ValueError):shifted(v,experiment())

    def test_training_isolation(self):
        for split in ('dev','hold'):
            with self.assertRaisesRegex(ValueError,'training case leakage'):
                job(('g01d1m',ids(split)[0]))
        with self.assertRaisesRegex(ValueError,'unknown scenario'):
            job(('v15',-11))

    def test_probe_direction(self):
        b=dict(number=1,z=np.eye(4,6))
        cand=roles(b,[0.]*6)
        self.assertEqual(len(cand),8)
        for j in range(1,5):
            np.testing.assert_array_equal(cand[f'g01d{j}p'],-np.array(cand[f'g01d{j}m']))
        score={code:dict(weighted_G=0.) for code in cand}
        self.assertEqual(update(b,[0.]*6,score)['theta'],[0.]*6)
        score['g01d4p']['weighted_G']=1.
        score['g01d2m']['weighted_G']=.5
        t=update(b,[0.]*6,score)
        self.assertEqual(t['elite'],[4,2])
        self.assertGreater(t['theta'][3],0.)
        self.assertLess(t['theta'][1],0.)
        t=update(b,[0,-1,0,1,0,0],score)
        self.assertEqual(t['theta'],[0,-1,0,1,0,0])

    def test_replay(self):
        hits=[]
        for f in sorted((OUT/'flights'/'zero').glob('*.json.gz')):
            k=int(f.name.split('.')[0])
            a,b=[get_data(role,k,parent())for role in ('v15','zero')]
            equivalent(a,b)
            hits.append(b['row']['hit'])
            self.assertEqual(len(a['execution']),400)
        self.assertEqual((len(hits),sum(hits)),(6,3))

    def test_fault_injection(self):
        k=45312000
        z=load(path('v15',k))
        old=z['data']['row']['hit']
        z['data']['row']['hit']=not old
        with self.assertRaises(ValueError):validate(z,'v15',k,parent())
        z['digest']=digest(z['data'])
        with self.assertRaisesRegex(InvalidScientificOutcome,"failure_category contradicts"):validate(z,'v15',k,parent())

    def test_pair_sign_and_gate(self):
        def fake(k,hit,reward,failed=False,physical=False):
            return dict(case_id=str(k),target_range_km=2250.,target_speed_mps=1450.,seed=k,
                        hit=hit,G=reward,failed=failed,physical_violation=physical)
        a=[fake(1,True,1.),fake(2,False,-1.),fake(3,False,-2.),fake(4,False,-1.)]
        b=[fake(1,False,-1.),fake(2,True,1.),fake(3,True,1.),fake(4,False,-1.)]
        r=paired(a,b,4)
        self.assertEqual((r['gained'],r['lost'],r['hit_delta'],r['mean_delta_G'],r['gate']),(2,1,.25,.75,True))
        self.assertFalse(paired(a,a,4)['gate'])
        self.assertEqual(paired(a,a,4)['mcnemar_exact_two_sided'],1.)
        b[-1]=fake(4,False,-4.,True,True)
        self.assertFalse(paired(a,b,4)['gate'])
        b[0]=a[0]
        self.assertGreater(paired(a,b,4)['mean_delta_G'],0.)
        self.assertFalse(paired(a,b,4)['gate'])
        with self.assertRaises(ValueError):paired(a,b[::-1],4)
        with self.assertRaises(ValueError):paired(a[:2]*2,b[:2]*2,4)
        with self.assertRaises(ValueError):paired(a,b[:3],4)

    def test_eval_workflow(self):
        self.assertEqual(load(OUT/'eval_design.json'),eval_design())
        keys=sorted(int(f.name.split('.')[0]) for f in (OUT/'flights'/'zero').glob('*.json.gz'))
        a=[get_data('v15',k,parent()) for k in keys]
        b=[get_data('zero',k,parent()) for k in keys]
        self.assertEqual(metrics(a)['mean_G'],metrics(b)['mean_G'])
        for x,y in zip(a,b):
            diff=differences(x,y)
            self.assertTrue(diff.pop('same_path'))
            self.assertTrue(all(v is None for v in diff.values()))

if __name__=='__main__':unittest.main(verbosity=2)
