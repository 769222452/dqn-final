from bench import *
import clock39 as timing, unittest
from learn34 import at

class Factorial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q=timing.design('historical')
    def test_consistency(self):
        self.assertEqual(self.q,json.loads(enc(self.q)))
        self.assertEqual(len(self.q['tasks']),13)
        self.assertEqual([timing.clock(k)for k in timing.ARMS],[12,13])
    def test_same_rule_after_624(self):
        plan=self.q
        src=timing.branch34.fetch_student('historical',plan['tasks'][0])
        c=timing.improve37.program('catch',plan['aux'])
        l=timing.improve36.program('light',timing.improve36.material())
        x=timing.program('catch_later',plan['aux'])
        y=timing.program('light_now',plan['aux'])
        for i,q in enumerate(src['decisions'][1:],1):
            p=at(q)
            a,m=timing.student34.choice(x,[],p)
            b,n=timing.student34.choice(y,[],p)
            if i<12:self.assertIsNone(m);self.assertIsNone(n)
            if i<=12:self.assertEqual(a,p.student)
            if i>=13:
                self.assertEqual(tuple(c([],p)[0]),a)
                self.assertEqual(tuple(l([],p)[0]),b)
    def test_same_denom(self):
        rows=[]
        for i in range(5):
            rows.append(dict(A=dict(hit=int(i<2),G=float(i)),B=dict(hit=int(i>=2),G=1.+i),
                I=dict(hit=int(i<2)),pair='01',cause='short'))
        q=timing.effect(rows,'A','B')
        self.assertEqual((q['gains'],q['losses'],q['dG']),(3,2,1.))
        self.assertEqual(q['n'],5)
    def test_no_eval(self):
        for k in ('confirm','focus_confirm','archive','development'):
            with self.assertRaises(ValueError):timing.design(k)
if __name__=='__main__':unittest.main()
