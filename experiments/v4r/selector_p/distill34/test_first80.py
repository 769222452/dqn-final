from bench import *
import first80 as f
from student34 import choice
from test_moments79 import point
from unittest.mock import patch
import unittest

class FirstOnly(unittest.TestCase):
    def test_rejected_does_not_rearm(self):
        p=[point(i,2380.-i*44.)for i in range(9)]
        c=f.config(f.mo.setup(.4,.5),['p4_down'])
        def fake(h,x,q):
            return {3:'p3_down',4:'p4_down'}.get(x.tick)
        hist=[]
        with patch('moments79.propose',side_effect=fake):
            for q in p:
                self.assertIsNone(f.decide_allowed(hist,q,c))
                hist.append((q,q.student,None))
    def test_first_is_not_always_144(self):
        c=f.config(f.mo.setup(.4,.5),['p4_down'])
        def fake(h,x,q):
            return {4:'p4_down',5:'p5_down'}.get(x.tick)
        hist=[]
        m=read(D/'freeze/confirm.json')['policy']
        policy=f.actor(lambda h,p:(p.student,None),m,c)
        with patch('moments79.propose',side_effect=fake):
            for i in range(9):
                p=point(i,2400.-40*i)
                y,z=choice(policy,hist,p)
                if i in (4,5):
                    self.assertEqual(z,'p76/p4_down')
                    self.assertLess(y[0],p.student[0])
                else:
                    self.assertIsNone(z)
                    self.assertEqual(y,p.student)
                hist.append((p,y,z))
    def test_deny_foreign(self):
        for names in (['p2_down'],['p5_ease'],['p3_load'],['p3_down','p3_down']):
            with self.assertRaises(ValueError):f.config(f.mo.setup(.4,.5),names)
if __name__=='__main__':unittest.main()
