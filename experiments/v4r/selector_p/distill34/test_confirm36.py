import unittest
from confirm36 import assessment,score,best

def case(n=272,gain=4,loss=0,unsafe=0):
    return dict(stats=dict(n=n,n10_lost=0,n11_lost=loss,loss_I=loss,new_unsafe_I=unsafe,new_early_I=0,
       new_reject=0,n01_gained=gain//2,I_hit=70,T_hit=71,J_hit=70+gain-loss,I_G=.5,J_G=.6))

def candidate(gain=1,loss=0,risk=0,extra=1,extra_loss=0):
    return dict(score=score(dict(development=case(272,gain,loss,risk),focus_dev=case(112,extra,extra_loss))))

class Confirm(unittest.TestCase):
    def test_leakage(self):
        for k in ('confirm','archive','focus_confirm','historical','rescue_fit','fresh_fit'):
            with self.assertRaises(ValueError):assessment('does_not_exist',k)
    def test_risk(self):
        with self.assertRaises(ValueError):best({'bad':candidate(12,0,1)})
    def test_gain(self):
        self.assertEqual(best({'later':candidate(2),'first':candidate(1)}),'later')
        self.assertEqual(best({'b':candidate(2),'a':candidate(2)}),'a')
    def test_retention(self):
        self.assertEqual(best({'better':candidate(10,1),'safe':candidate(1)}),'safe')
    def test_eligible(self):
        self.assertFalse(candidate(gain=0,extra=0)['score']['eligible'])
        self.assertFalse(candidate(gain=30,extra=0,extra_loss=1)['score']['eligible'])
        self.assertTrue(candidate(gain=2,extra=0)['score']['eligible'])
        self.assertEqual(best({'not_improved':candidate(0,0,0,0),'improved':candidate(2)}),'improved')
if __name__=='__main__':unittest.main()
