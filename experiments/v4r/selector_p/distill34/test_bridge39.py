from bench import *
import unittest, bridge39 as bridge, test_contrast39 as samples
from unittest.mock import patch
from types import SimpleNamespace

class Bridge(unittest.TestCase):
    def test_rule_never_fits(self):
        with patch.object(bridge.cv,'measure',side_effect=AssertionError('learner called')):
            self.assertIsNone(bridge.decide(None,None,['trim'],None,'rule'))
            self.assertEqual(bridge.decide(None,None,['trim'],'trim','rule'),'trim')
    def test_sparse(self):
        q=samples.toy(5)
        q['reference']={16:'pace',17:'trim'}
        self.assertEqual(bridge.offline({},q,'rule'),'pace')
        self.assertEqual(bridge.offline({},q,'increment'),'pace')
        self.assertIsNone(bridge.offline({},q,'evidence'))
        self.assertEqual(bridge.offline({},q,'veto'),'pace')
    def test_local(self):
        a=np.array([1.,2.,3.])
        self.assertTrue(np.array_equal(bridge.encode(a,'catch'),[1.,2.,3.,0.,.85]))
        self.assertTrue(np.array_equal(bridge.encode(a,None),[1.,2.,3.,0.,0.]))
        self.assertTrue(np.array_equal(bridge.encode(a,'nominal'),[1.,2.,3.,.85,0.]))
    def test_runtime_exposure(self):
        p=SimpleNamespace(tick=15,obs=(0.,)*30,student=(.6,.94,.95))
        with patch.object(bridge.improve38,'eligible',return_value=True),patch.object(bridge,'variables',return_value=(-15.,1.1,480.)):
            self.assertEqual(bridge.reference(p,None,None,'narrow'),'nominal')
            p.student=(.8,.70,.95)
            self.assertIsNone(bridge.reference(p,None,None,'narrow'))
    def test_membership(self):
        for mode in ('narrow','wide'):
            path=D/'reports'/('hist_'+mode)/'crossfit.csv'
            if not path.is_file():self.skipTest('needs historical screen')
            q=readt(path)
            self.assertEqual(len(q),148*len(bridge.settings()))
            self.assertEqual(len({(r['seed'],r['method'])for r in q}),len(q))
            flags=readt(D/'reports/eligibility_historical/initial.csv')
            elig={r['seed']:r for r in flags}
            for r in q:
                key=r['choice']
                if key in bridge.improve37.ARMS:self.assertEqual(elig[r['seed']]['ramp'],'1')
                if key in bridge.improve38.ARMS:self.assertEqual(elig[r['seed']]['memory'],'1')

if __name__=='__main__':unittest.main()
