import unittest
from bench import *
from results76 import verify_row,compare
from safety63 import evidence

class ReceiptTests(unittest.TestCase):
    def example(self):
        z=dict(hit=1,G=1,d=5,v=25,time=1200.,violation=0,reason='COMPLETED_HIT',
           margin=.01,switch=2,q_peak_kpa=79.2,q_margin=.01,certificates=400,passed=400,
           truth_violating_steps=0,violations='',final_signal='END',sim_s=10.,extra_s=.1,size=8)
        z.update({k:'a'*64 for k in ('actions','plant','sequence','sha')})
        return z
    def test_tolerances(self):
        z=self.example();verify_row(z)
        for k,x in [('d',5.0001),('v',-25.1),('G',float('nan')),('hit',0),('time',1199.),
                ('q_margin',-.001),('reason','COMPLETED_MISS'),('violation',1),('passed',401),
                ('size',0),('sequence','a'*40)]:
            with self.subTest(k=k),self.assertRaises(ValueError):verify_row(dict(z,**{k:x}))
    def test_asymmetry(self):
        z=self.example()
        u=dict(z,hit=0,time=1000.,final_signal='TRUTH_VIOLATION',violation=1,
              violations='dynamic_pressure',reason='PHYSICAL_CONSTRAINT_VIOLATION',
              q_margin=-.01,q_peak_kpa=80.8)
        verify_row(u)
        self.assertEqual((compare(z,u)['loss'],compare(z,u)['new_violation']),(1,1))
        self.assertEqual((compare(u,z)['win'],compare(u,z)['new_violation']),(1,0))
