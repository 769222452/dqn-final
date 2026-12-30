"""Only measured outcomes count as available programs."""
import unittest
from opportunity72 import classify,aggregate


class Availability(unittest.TestCase):
    def test_choices(self):
        q=dict(pattern='01',I='0',T='1',hit='0')
        self.assertEqual(classify(q,'x',dict(x=0,I=0)),'no_observed_success')
        self.assertEqual(classify(q,'x',dict(x=0,y=1,I=0)),'other_option_available')
        self.assertEqual(classify(dict(q,I='1',pattern='11'),'x',dict(x=0,I=1)),'incumbent_available')
        self.assertEqual(classify(dict(q,hit='1'),'x',dict(x=1,I=0)),'success')

    def test_unknown(self):
        q=dict(pattern='01',I='0',T='1',hit='0')
        for opts in (dict(I=0,y=1),dict(x=0,I=None),dict(x=1,I=0),dict(x=0,I=1),dict(I=0,x=0,z=None)):
            with self.assertRaises(ValueError):classify(q,'x',opts)

    def test_totals(self):
        t=dict(seed='a',I=0,T=1,J=0,observed_success=0,status='no_observed_success',
               other_diagnostic_success=1)
        u=dict(t,seed='b',I=1,J=1,observed_success=1,other_diagnostic_success=0,status='success')
        self.assertEqual(aggregate('sample',[t,u])['no_success'],1)
        for q in ([],[t,t],[t,dict(u,observed_success=0)],[t,dict(u,status='missing')]):
            with self.assertRaises(ValueError):aggregate('sample',q)
