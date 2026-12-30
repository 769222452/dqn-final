import unittest
import coverage44 as c
from test_account39 import examples

class Coverage(unittest.TestCase):
    def setUp(self):
        self.input=examples()[0]
        self.arms={k:{}for k in c.ORDER}
        self.new=dict(status='MEASURED',G=1.,adv=2.,hit=1)
    def test_nested(self):
        self.arms['clock']['a']=self.new
        self.arms['phase']['b']=self.new
        r=c.summarize(self.input,self.arms)
        self.assertEqual((r['clock_added'],r['phase_added'],r['phase_independent'],r['found']),(1,0,1,1))
    def test_measurement(self):
        self.arms['phase'].update(a=dict(status='NOT_REACHED',adv=None),
                 b=dict(status='UNCHANGED',G=-1.,hit=0,adv=None),
                 c=dict(status='MEASURED',G=-1.,hit=0,adv=0.))
        r=c.summarize(self.input,self.arms)
        self.assertEqual((r['found'],r['MEASURED'],r['zero'],r['UNCHANGED'],r['NOT_REACHED']),(0,1,1,1,1))
        self.arms['phase']['a']['adv']=0.
        with self.assertRaises(ValueError):c.summarize(self.input,self.arms)
    def test_forbidden(self):
        with self.assertRaises(ValueError):c.report('development')
        with self.assertRaises(ValueError):c.report('confirm')
    def test_prior_hit(self):
        self.arms['advance']['a']=dict(self.new,adv=0.)
        r=c.summarize(examples()[7],self.arms)
        self.assertEqual((r['found'],r['advance_added'],r['positive'],r['zero']),(1,0,0,1))

if __name__=='__main__':unittest.main()
