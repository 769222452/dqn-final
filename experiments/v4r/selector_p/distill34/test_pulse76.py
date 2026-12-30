import unittest
from bench import *
import pulse76 as pl
from student34 import choice,Observation

class PulseTest(unittest.TestCase):
    def p(self,i,prev):
        # Same incremental box as the frozen student.
        d=np.array([.08,.08,.30,.10,.25,.30])
        lo=np.maximum([.3]*3+[0.]*3,np.asarray(prev)-d)
        hi=np.minimum([.95]*3+[1.]*3,np.asarray(prev)+d)
        o=[0.]*30
        o[3]=i*48./1200.;o[11]=2.25;o[12]=1.5;o[4]=2.25*(1-o[3]);o[1]=-.7*o[3]
        return Observation(i,tuple(o),tuple(prev),tuple(lo),tuple(hi))

    def test_guards(self):
        for i in range(25):
            p=self.p(i,[.95]*3+[.0]*3)
            y=pl.cap(p,p.student,.70)
            self.assertEqual({j for j in range(3)if y[j]!=p.student[j]},
                       {min(s//400,2) for s in range(i*48,(i+1)*48,12)})
            for j in range(6):
                self.assertTrue(p.lower[j]<=y[j]<=p.upper[j])

    def test_clocks(self):
        self.assertEqual(len(set(pl.menu())),48)
        self.assertIn(3,pl.TIMES)
        with self.assertRaises(ValueError):pl.wrap(None,0,'up')
        with self.assertRaises(ValueError):pl.wrap(None,11,'up')
        with self.assertRaises(ValueError):pl.wrap(None,3,'bogus')

    def test_prefix(self):
        model=pl.verify_parent(read(D/'freeze/confirm.json'))
        def j(h,p):
            self.assertFalse(any(m and m.startswith(pl.HISTORY_PREFIX) for _,_,m in h))
            return p.student,('foo' if p.tick>=12 else None)
        for name in pl.menu():
            h=[];prev=[.78]*3+[.2,.5,.7]
            f=pl.option(j,model,name)
            for i in range(25):
                q=self.p(i,prev)
                act,ev=choice(f,h,q)
                if i==0:self.assertEqual(act,q.student)
                if name.startswith('p') and '_' in name:
                    start=int(name.split('_')[0][1:])
                    self.assertEqual(bool(ev and ev.startswith(pl.HISTORY_PREFIX)),start<=i<start+pl.WINDOW)
                    if i>=12:self.assertEqual(ev,'foo')
                h.append((q,act,ev));prev=act

    def test_identity(self):
        b=read(D/'freeze/confirm.json')
        b['policy']['cut']=1.
        with self.assertRaises(ValueError):pl.verify_parent(b)
