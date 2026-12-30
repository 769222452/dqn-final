import unittest
from unittest.mock import patch
from dataclasses import replace
from student34 import Observation
import reserve83 as r
import moments79 as m

class Direction(unittest.TestCase):
    def setUp(self):
        self.p=Observation(3,(0.,)*7+(-3.,)+(0.,)*22,(.72,.77,.85,.3,.1,.4),(0.,)*6,(1.,)*6)
        self.z=m.Indicator(100.,55.,.45,17.,.05,1.1,.65)
        self.hist=[(replace(self.p,tick=i),self.p.student,None) for i in range(3)]
        self.cfg=r.config(early=m.setup(.42,.50),upper=.53)
    def test_uncertainty(self):
        self.assertTrue(r.burden(self.z,.65,.53))
        self.assertFalse(r.burden(self.z._replace(future=49.9),.65,.53))
        self.assertFalse(r.burden(self.z._replace(late=.49),.65,.53))
        self.assertFalse(r.burden(self.z,.74,.53))
    def test_retention(self):
        h=list(self.hist)
        f=r.trigger(self.cfg)
        with patch('moments79.propose',return_value='p3_down'),patch('moments79.indicator',return_value=self.z):
            y,k=f(h,self.p)
            self.assertEqual(k,'p76/p3_down')
            self.assertAlmostEqual(y[0],.66)
            h.append((self.p,y,k))
            a,tag=f(h,replace(self.p,tick=4))
            self.assertEqual(tag,k)
            h.append((replace(self.p,tick=4),a,tag))
            self.assertIsNone(f(h,replace(self.p,tick=5)))
    def test_no_rearming(self):
        h=self.hist+[(self.p,self.p.student,None)]
        for mode in ('first','any'):
            with patch('moments79.propose',return_value='p4_down'),patch('moments79.indicator',return_value=self.z):
                f=r.trigger(dict(self.cfg,mode=mode))
                self.assertIsNone(f(h,replace(self.p,tick=4)))
    def test_opposite(self):
        with patch('moments79.propose',return_value='p3_up'),patch('moments79.indicator',return_value=self.z._replace(future=2.,late=.7)):
            a,t=r.trigger(self.cfg)(self.hist,self.p)
            self.assertAlmostEqual(a[0],.78)
            self.assertEqual(t,'p76/p3_up')
    def test_closed_protocol(self):
        with self.assertRaises(Exception):r.config(**dict(self.cfg,unlock='all'))
        with self.assertRaises(Exception):r.config(**dict(self.cfg,mode='off'))
