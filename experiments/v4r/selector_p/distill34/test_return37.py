import unittest
from bench import *
import bank37,return37 as R, screen37 as S
from learn34 import at
from copy import deepcopy

def make(i):
    n=float(i%2)*2.-1.
    z=np.zeros(53);z[0]=n;z[1]=(i%20)*.01
    b=dict(hit=0,G=-.75,time=1200.,violation=0,d=-8.,v=2.)
    def label(hit):
        return dict(b,hit=int(hit),G=1. if hit else -1.,status='MEASURED',adv=1.75 if hit else -.25)
    return dict(seed=str(i),tile=str(i%15),base=b,teacher=dict(b,hit=int(n>0)),group='unit',
        inputs={17:z,21:z},menu={17:('joint',),21:('late_trim',)},
        trials={'joint':label(True),'late_trim':label(n>0)})

class Return(unittest.TestCase):
    def setUp(self):
        self.spec=dict(base=dict(family='35',arms=['joint','late_trim']),ramp=None)
        self.rows=[make(i)for i in range(75)]
        self.s={k:s for k,s in R.settings().items() if k in ('direct','delayed')}
    def test_untouched_outer_cohort(self):
        z=S.assess(self.spec,self.rows,self.s)
        self.assertEqual(len(z),150)
        self.assertEqual(sum(r['J'] for r in z),150)
        self.assertEqual(sum(q['choice']=='late_trim' and q['method']=='delayed' for q in z),37)
        self.assertTrue(all(q['choice']=='joint'for q in z if q['method']=='direct'))
    def test_actual_wait_not_nominal_wait(self):
        z=self.rows[1]
        self.assertEqual(R.targets(z,'joint',{'direct':{},'delayed':{'1':'late_trim'}},self.s)[-4:],[1.75,1,0.,0])
        z['trials']['joint']['status']='UNCHANGED'
        with self.assertRaises(ValueError):R.targets(z,'joint',{},self.s)
        z['trials']['joint']['status']='NOT_REACHED'
        with self.assertRaises(ValueError):R.outcome(z,'joint')
    def test_missing_does_not_fit(self):
        z=self.rows
        for q in z:q['trials']['joint']['status']='UNCHANGED'
        heads,_=R.fit(z,self.spec,self.s,export=True)
        self.assertFalse(heads['direct']['17']['arms'])
    def test_no_leakage_online(self):
        rows=self.rows
        heads,flow=R.fit(rows,self.spec,self.s,export=True)
        model=dict(heads=R.as_arrays(R.encode_heads(heads['delayed'])),setting=self.s['delayed'])
        for r in rows:
            chosen=R.first(model,r)
            self.assertEqual(chosen,flow['delayed'][r['seed']])
            modified={k:deepcopy(r[k]) for k in ('menu','inputs')}
            self.assertEqual(chosen,R.first(model,modified))
            modified['menu'][17]=()
            if chosen=='joint':self.assertNotEqual(R.first(model,modified),chosen)
    def test_shapes_and_temporal_guard(self):
        if not (D/'fit37/coast.json').exists():self.skipTest('coasting fit incomplete')
        coef=np.array(read('fit37/coast.json')['coef'])
        uid,z=verified('historical')
        k=next(k for k in z if k.endswith('_I'))
        u=unpack(uid,k,z[k]['sha'])
        p=at(u['decisions'][12]);r=at(u['decisions'][11])
        self.assertEqual(bank37.features(p,r,coef).shape,(53,))
        with self.assertRaises(ValueError):bank37.features(r,p,coef)
    def test_unknown_control(self):
        with self.assertRaises(KeyError):R.outcome(self.rows[0],'invalid')
        with self.assertRaises(ValueError):bank37.build(['confirm'])
if __name__=='__main__':unittest.main()
