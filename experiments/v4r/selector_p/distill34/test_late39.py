import unittest
from types import SimpleNamespace
from late39 import combine

class Routing(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        def supplement(hist,p):
            self.calls.append(p.tick)
            return (2.,),'pace'
        self.extra=supplement
        self.p=SimpleNamespace(tick=16,student=(1.,))
        self.wait=lambda h,p:(p.student,None)
        self.rule=lambda h,p:((3.,),'trim')

    def test_timing(self):
        act=combine(self.wait,self.extra,16)
        for j in range(16):
            self.p.tick=j
            self.assertEqual(act((),self.p),((1.,),None))
        self.assertEqual(self.calls,[])
        self.p.tick=16
        self.assertEqual(act((),self.p),((2.,),'pace'))
        self.assertEqual(self.calls,[16])

    def test_no_change_is_committed(self):
        self.p.tick=20
        self.assertEqual(combine(self.wait,self.extra,18)([(None,(1.,),'trim')],self.p),((1.,),None))
        self.assertFalse(self.calls)

    def test_priority_cannot_be_overridden(self):
        self.assertEqual(combine(self.rule,self.extra,16)((),self.p),((3.,),'trim'))
        self.assertFalse(self.calls)

    def test_alternative_cannot_be_reentered(self):
        self.p.tick=20
        with self.assertRaises(ValueError):
            combine(self.rule,self.extra,18)([(None,(1.,),'pace')],self.p)
        self.assertFalse(self.calls)

    def test_silent_action(self):
        with self.assertRaises(ValueError):
            combine(lambda h,p:((0.,),None),self.extra,16)((),self.p)
        with self.assertRaises(ValueError):combine(self.rule,self.extra,14)

    def test_after_last_rule(self):
        a=combine(self.wait,self.extra,18)
        for j in (16,17,18):
            self.p.tick=j
            a((),self.p)
        self.assertEqual(self.calls,[18])
