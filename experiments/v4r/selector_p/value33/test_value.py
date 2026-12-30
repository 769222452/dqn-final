import unittest,copy
import numpy as np
from pilot import read,unpack,path,D,design,ARMS
from value import features,infer,fit_fold,fit_score,decide,MODELS,CLOCKS
from compare import resolve,validate
from diagnose import gradient,actor
class TestPilot(unittest.TestCase):
    def test_locked_inputs(self):
        p=design()
        self.assertEqual(p,read(D/'protocol.json'))
        self.assertEqual(p['arm'],'P')
        self.assertNotIn(0,ARMS.values())
        self.assertEqual(len({x['x']['tile'] for x in p['tasks']}),17)
        self.assertTrue(all(x['x']['split']=='fit' for x in p['tasks']))
    def test_boundary_and_support(self):
        o=[0.]*30
        o[3]=.04
        f={'n':6,'npos':2,'reg':{'coef':[0.]*37,'bias':.3,'scale':[1.]*37,'mu':[0.]*37}}
        def act(end):return decide('guard',f,end,1,o,[0.]*6,[.1]*6,True)['why']
        self.assertEqual(act([5,-25]),'predicted_hit')
        self.assertEqual(act([5,25.001]),'take')
        f['npos']=1
        self.assertEqual(act([-7,35]),'support')
        self.assertEqual(decide('guard',f,[],1,o,None,None,False)['why'],'no_action')
        with self.assertRaises(ValueError):features(12,o,[0.]*6)
        with self.assertRaises(ValueError):features(1,o,[np.nan]*6)
    def test_unobserved_excluded(self):
        f=fit_score([dict(observed=False)],'stage',1,0)
        self.assertEqual(f['n'],0)
        self.assertIsNone(f['reg'])
    def test_first_choice_only(self):
        seq=[dict(seed='x',tile='t',tag=tag,observed=True,before={'g':0},after={'g':i},
                  pred={'stage':{'take':True}}) for i,tag in enumerate(('Q1','Q12','Q17'),1)]
        self.assertEqual(resolve(seq,'stage')['tag'],'Q1')
        self.assertEqual(resolve(seq,'I')['tag'],'I')
        seq[0]['observed']=False
        self.assertEqual(resolve(seq,'stage')['tag'],'Q12')
        self.assertEqual(resolve(seq,'Q1')['tag'],'I')
    def test_correction_derivative(self):
        a=unpack(path('58178256','Q17'))
        r=dict(obs=a['labels'][17][0],base=a['decisions'][17]['base'],target=a['labels'][17][2])
        self.assertLess(gradient(actor(),r)[1],1e-7)
    def test_heldout_independence(self):
        labels=read(D/'labels.json')
        pool=read(D/'endpoint_pool.json')
        validate(labels,pool)
        h=labels[0]['tile']
        f=fit_fold(labels,pool,h)
        for r in labels:
            if r['tile']==h:
                r['adv']=900.
                r['lost']=False
                r['before']['d']=-999.
        for x in pool:
            if x['tile']==h:x['d']=999.
        self.assertEqual(f,fit_fold(labels,pool,h))
    def test_bad_pairs(self):
        labels=read(D/'labels.json')
        pool=read(D/'endpoint_pool.json')
        with self.assertRaises(ValueError):validate(labels[:-1],pool)
        with self.assertRaises(ValueError):validate(labels,pool+[pool[0]])
        r=next(r for r in labels if r['observed'])
        r['adv']=None
        with self.assertRaises(ValueError):validate(labels,pool)
    def test_online_matches_offline(self):
        import fresh
        plan=read(fresh.F/'frozen.json')
        prior=read(D/'fresh/frozen.json')
        self.assertEqual(dict(plan,source=prior['source']),prior)
        for r in read(D/'labels.json'):
            key=plan['models'][str(r['i'])]
            args=r['i'],r['obs'],r['base'],r['target']
            self.assertAlmostEqual(fresh.proposal(key,*args),decide('stage',key,[0,0],*args,True)['value'])
    def test_interrupted_baselines(self):
        import fresh
        tasks=sorted((D/'fresh/raw').glob('*/I.gz'))
        self.assertEqual(len(tasks),6)
        for k in tasks:
            a=unpack(k)
            b=unpack(fresh.F/'raw'/k.parent.name/k.name)
            self.assertEqual(a['decisions'],b['decisions'])
            self.assertEqual(a['data']['execution'],b['data']['execution'])
            self.assertEqual(a['data']['steps'],b['data']['steps'])
    def test_fresh_separation(self):
        import fresh
        meta=read(fresh.F/'frozen.json')
        s={x['seed'] for x in meta['cases']}
        self.assertEqual(len(s),16)
        self.assertFalse(s & {x['seed'] for x in read(D/'endpoint_pool.json')})
        self.assertEqual(read(D/'fresh/frozen.json')['models'],meta['models'])
    def test_old_p_replay(self):
        import csv
        with (D/'baseline.csv').open(encoding='utf-8-sig') as f:
            h=[r for r in csv.DictReader(f) if r['repeats']=='True']
        self.assertEqual(len(h),16)
        self.assertTrue(all(r['old_command_match']=='True' and abs(float(r['old_dD_gap']))<1e-8
                            and abs(float(r['old_dV_gap']))<1e-8 for r in h))
if __name__=='__main__':unittest.main(verbosity=2)
