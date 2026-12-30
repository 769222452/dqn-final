"""Pure, synthetic regressions of the two pre-registered tests."""
import unittest
from decision85 import decision
from path84 import signature_before

class Stops(unittest.TestCase):
    def setUp(self):
        self.good=dict(n=20,win=2,loss=0,shared=14,both_failed=4,new_unsafe=0,new_q=0,new_rejected=0,new_early=0,mean_G=.05)
    def test_win_without_loss(self):
        self.assertEqual(decision(self.good),[])
    def test_net_positive_but_still_rejected(self):
        self.assertEqual(decision(dict(self.good,loss=1,shared=13)),['loss'])
    def test_reject_no_increment(self):
        self.assertEqual(decision(dict(self.good,win=0,shared=16)),['no_increment'])
    def test_reject_incomplete(self):
        for x in ({'shared':13},{'n':19},{'loss':-1},{'new_unsafe':True},{'mean_G':float('nan')}):
            with self.assertRaises(ValueError):decision({**self.good,**x})
    def test_mean_required_only_for_primary(self):
        for x in (0.,-.0001):
            self.assertEqual(decision(dict(self.good,mean_G=x)),['no_return_gain'])
            self.assertEqual(decision(dict(self.good,mean_G=x),False),[])
    def test_separate_failure_events(self):
        for k in ('new_unsafe','new_q','new_rejected','new_early'):
            self.assertEqual(decision(dict(self.good,**{k:1})),[k])
    def test_full_end_and_sign(self):
        data=dict(hit=1,d=-5,v=25,time=1200,final_signal='END',reason='COMPLETED_HIT',violation=0,q_peak_kpa=75.,q_margin=.0625)
        self.assertEqual(signature_before(data),'hit')
        self.assertEqual(signature_before(dict(data,d=-5.2,v=27,hit=0)),'short_fast')
        self.assertEqual(signature_before(dict(data,d=5.2,v=-27,hit=0)),'long_slow')
        self.assertEqual(signature_before(dict(data,hit=0,final_signal='STOP',time=1024,reason='CERTIFICATION_REJECTED')),'CERTIFICATION_REJECTED')
        with self.assertRaises(ValueError):signature_before(dict(data,d=5.2))
if __name__=='__main__':unittest.main()
