import unittest
from unittest.mock import patch
from dataclasses import replace
from student34 import Observation
import select81 as q, moments79 as mo, terminal77
class Tests(unittest.TestCase):
    def setUp(self):
        self.p=Observation(13,(0.,)*30,(.7,.8,.8,.2,.4,.4),(0.,)*6,(1.,)*6)
        self.z=mo.Indicator(25.,1.,.63,18.,.056,.6,.4)
        self.cfg=q.config(mo.setup(.42,.50),.53)
    def test_memory(self):
        y=q.command(self.p,self.p.student,'catch','all',None)
        self.assertEqual(y[:4]+y[5:],self.p.student[:4]+self.p.student[5:])
        self.assertEqual(terminal77.tier(y[4]),2)
        self.assertEqual(terminal77.tier(y[4]-.25),0)
        self.assertEqual(terminal77.tier(self.p.student[4]-.25),1)
    def test_wait(self):
        p=replace(self.p,tick=12)
        self.assertEqual(q.command(p,p.student,'catch_later','all',None),p.student)
        self.assertNotEqual(q.command(p,p.student,'catch','all',None),p.student)
        for p in [replace(self.p,tick=16),replace(self.p,lower=(0.,0.,0.,0.,.36,0.))]:
            self.assertEqual(q.command(p,p.student,'catch','all',None),p.student)
    def test_demand(self):
        for v in (6.,6.01,30.):
            with patch('select81.coast37.demands',return_value=(12.,v,0.,0.)):
                y=q.command(self.p,self.p.student,'catch_later','reserve',None)
                self.assertEqual(y[4],.35 if v<=6. else .4)
    def test_hold(self):
        for k in ['pace','coast','wait1',None]:
            self.assertEqual(q.command(self.p,self.p.student,k,'all',None),self.p.student)
    def test_early_guard(self):
        for k in ('up','ease'):
            self.assertTrue(q.eligible(k,self.z,.7,.53))
            self.assertFalse(q.eligible(k,self.z,.75,.53))
            self.assertFalse(q.eligible(k,self.z._replace(late=.55),.7,.53))
            self.assertFalse(q.eligible(k,self.z._replace(future=-6.),.7,.53))
        self.assertFalse(q.eligible('down',self.z,.6,.53))
    def test_no_retrigger(self):
        p=replace(self.p,tick=4)
        h=[(replace(self.p,tick=i),self.p.student,None) for i in range(4)]
        with patch('select81.mo.propose',return_value='p3_down')as prop:
            self.assertIsNone(q.trigger(self.cfg)(h,p))
            self.assertEqual(prop.call_count,1)
            self.assertEqual(prop.call_args.args[1].tick,3)
    def test_dispatch_and_duration(self):
        # A confirmed pulse ends after two decisions even if the state changes.
        h=[(replace(self.p,tick=i),self.p.student,None) for i in range(3)]
        p=replace(self.p,tick=3,obs=(0.,)*7+(-2.,)+(0.,)*22)
        gate=q.trigger(self.cfg)
        with patch('select81.mo.propose',return_value='p3_up'), patch('select81.mo.indicator',return_value=self.z):
            y,tag=gate(h,p);self.assertEqual(tag,'p76/p3_up')
            h.append((p,y,tag))
            z,t=gate(h,replace(p,tick=4));self.assertEqual(tag,t)
            h.append((replace(p,tick=4),z,t))
            self.assertIsNone(gate(h,replace(p,tick=5)))
    def test_full_protocol(self):
        with self.assertRaises(Exception):q.config(mo.setup(.4,.5,when=[3]),.6)
        with self.assertRaises(Exception):q.config(mo.setup(.4,.5),float('nan'))
