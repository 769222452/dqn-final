import unittest
from bench import *
import stats80 as v
import test_results76

def arm(name,s='1',hit=1):
    return dict(test_results76.ReceiptTests().example(),seed=s,task='a'+s,tile='dummy',method=name,hit=hit,d=5. if hit else 10.,
       reason='COMPLETED_HIT'if hit else 'COMPLETED_MISS',G=1. if hit else -.2,switch=10)
class PairedEvidence(unittest.TestCase):
    def test_equal_counts(self):
        with self.assertRaises(ValueError):v.balanced_indices(['x','y','y'])
        with self.assertRaises(ValueError):v.balanced_indices(['x','y'])
        with self.assertRaises(ValueError):v.bootstrap([[1],[math.nan]],['x','x'])
    def test_fixed_tiles(self):
        a=[[1.,.3],[1.,.3],[0.,.1],[0.,.1]]
        ci=v.bootstrap(a,['a','a','b','b'],1000)
        self.assertTrue(np.allclose(ci,[[.5,.2],[.5,.2]]))
        y=[[1.,0.],[1.,0.],[0.,0.],[0.,0.]]
        ci=v.bootstrap(y,['b','a','a','b'],1000)
        self.assertTrue(np.array_equal(ci,v.bootstrap(y,['b','a','a','b'],1000)))
        self.assertEqual(list(ci[:,1]),[0.,0.])
        self.assertTrue(ci[0,0]<.5<ci[1,0])
    def test_paired(self):
        p=arm('J');m=arm('A',hit=0)
        v.validate_endpoint(p);v.validate_endpoint(m)
        self.assertEqual(v.paired([p],[m])['loss'],1)
        self.assertEqual(v.paired([m],[p])['win'],1)
        self.assertEqual(v.paired([p],[p])['shared'],1)
        with self.assertRaises(ValueError):v.paired([p],[dict(m,seed='2')])
        with self.assertRaises(ValueError):v.arm_stats('J',[p,p])
    def test_counts(self):
        self.assertEqual(v.exact_p(0,0),1.)
        self.assertEqual(v.exact_p(3,3),1.)
        self.assertEqual(v.exact_p(6,0),.03125)
        with self.assertRaises(ValueError):v.exact_p(-1,1)
    def test_invalid(self):
        for kw in (dict(hit=True),dict(violation=True),dict(passed=399),dict(G=.42),
                   dict(switch=-2),dict(final_signal='TRUTH_VIOLATION')):
            with self.subTest(k=kw),self.assertRaises(ValueError):v.validate_endpoint(dict(arm('J'),**kw))
if __name__=='__main__':unittest.main()
