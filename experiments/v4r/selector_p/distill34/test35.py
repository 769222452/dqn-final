import unittest
from bench import *
import energy35 as e
import response35 as r
import probe35,sweep35
from student34 import choice
from learn34 import at
from population import cases
class More(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.model=dict(forecast=r.fit(('historical',)),initial=read('runs/pilot/plan.json')['aux'])
        c.uid,c.rs=verified('historical')
    def test_sources(self):
        for x in ('archive','development','confirm','focus_confirm'):
            with self.assertRaisesRegex(ValueError,'forbidden'):r.examples([x])
    def test_probe(self):
        a=probe35.subset()
        self.assertEqual(len(a),len({x['seed'] for x in a}))
        self.assertEqual(len(a),48)
        self.assertTrue(all(x in cases('historical')for x in a))
        self.assertEqual(len(self.model['forecast']['cross']),6) # original student lacks the highest tier
    def test_program_bounds(self):
        for x in cases('historical')[::10]:
            k=x['seed']+'_I';u=unpack(self.uid,k,self.rs[k]['sha'])
            for library,keys in ((probe35,probe35.PULSES),(e,e.DEFAULT)):
                for name in keys:
                    policy=library.program(name,self.model)
                    for i in (12,13,15,16,17,18,19,21,22,24):
                        q=at(u['decisions'][i]);h=at(u['decisions'][i-1])
                        action,event=choice(policy,[(h,None,None)],q)
                        if i<library.clock(name):
                            self.assertIsNone(event);self.assertEqual(q.student,action)
                        self.assertTrue(all(l<=a<=r for l,a,r in zip(q.lower,action,q.upper)))
    def test_identity(self):
        p=sweep35.signature('energy35')
        for key in ('response34','student34','energy35','options34','response35'):
            self.assertIn(key,p)
    def test_phase_deadline(self):
        a=np.zeros(30);a[1]=-1.;a[3]=1152./1200;a[4]=.069;a[12]=1.55
        d,m,t,k=e.current_demand(a,'trim')
        self.assertAlmostEqual(t,48)
        self.assertEqual(d,m)
    def test_bounds_restriction(self):
        k=next(k for k in self.rs if k.endswith('_I'))
        u=unpack(self.uid,k,self.rs[k]['sha'])
        z=at(u['decisions'][17])
        for j in range(6):
            self.assertAlmostEqual(e.band(z,j,100.),z.upper[j])
            self.assertAlmostEqual(e.band(z,j,-100.),z.lower[j])
if __name__=='__main__':unittest.main()
