from .run import *
import unittest
from unittest.mock import patch
class Checks(unittest.TestCase):
    def test_cohorts(self):
        self.assertEqual(len(CORE),4);self.assertEqual(len(PROBES),150)
        self.assertEqual(len(set(NEW)),240);self.assertFalse(set(CO)&set(NEW))
        self.assertEqual(sum(len(x[1])for x in inventory('probes').values()),600)
    def test_limits(self):
        p=dict(bounds=[[.3]*3+[0.]*3,[.95]*3+[1.]*3],phases=[400.,800.],delta=[.08,.08,.3,.1,.25,.3])
        for o in PROBES.values():
            m=memory(o);x=np.zeros(30);u=np.array([.94,.8,.7,.0,.0,.0])
            for i,t in enumerate(DENSE):
                v=control(o,t,x,u,u,p,m)
                if i:self.assertTrue(np.all(np.abs(v-u)<np.array(p['delta'])+1e-10))
                self.assertTrue((v>=p['bounds'][0]).all() and (v<=p['bounds'][1]).all())
                u=v
    def test_gate(self):
        o=ARMS['gate'];m=memory(o);u=np.zeros(6);x=np.zeros(30);x[18]=1.
        with patch('test17.design.forecast',side_effect=[[6,0]]+[[0,0]]*3):
            for t in (0,48,144,192,240,288,336):
                control(o,t,x,u,u,{},m)
                self.assertEqual(m['enabled'],192<=t<336)
                self.assertEqual(weight(o,t,m,0),.25)
                self.assertEqual(weight(o,t,m,.2),.25 if 192<=t<336 else 0)
                self.assertEqual(weight(o,t,m,.4),0)
    def test_weak(self):
        o=option(kind='energy',q=.6);m=memory(o)
        x=np.zeros(30);x[1]=-.08;x[11]=2.265;x[8]=-2.
        self.assertTrue(eligible(x,x))
        x[8]=-1.5;self.assertFalse(eligible(x,x))
        self.assertTrue(np.array_equal(control(o,0,x,np.ones(6),np.ones(6),{},m),np.ones(6)))
    def test_choice(self):
        short=['p012'];base={k:dict(hit=k not in CORE,G=0.,switches=5,failure=False,truth=False)for k in FOCUS}
        other={k:dict(r)for k,r in base.items()}
        rows={'control':base,'vp012':other}
        self.assertIsNone(freeze(short,rows)['action'])
        other[CORE[1]].update(G=1.,hit=True)
        self.assertEqual(freeze(short,rows)['selected'],'p012')
        other[PAIRS[0]]['hit']=False
        self.assertIsNone(freeze(short,rows)['action'])
        other[PAIRS[0]].update(hit=True,truth=True)
        self.assertIsNone(freeze(short,rows)['action'])
    def test_treatment(self):
        x=dict(weak=False)
        v=inventory('prior',dict(action=option(kind='energy')),{k:x for k in CO})
        self.assertEqual(v['priorenergy'][1],[])
        self.assertEqual(len(v['priorw2'][1]),240)
if __name__=='__main__':unittest.main()
