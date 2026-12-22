from unittest import TestCase
import unittest
from .advantage import *
from .admission import compare

class TestBoundary(TestCase):
    def test_tie_and_direction(self):
        self.assertEqual(neighbor(48,.1,12),13)
        self.assertEqual(neighbor(48,.101,13),12)
        self.assertEqual(neighbor(48,.29,13),14)
        self.assertEqual(neighbor(48,.902,17),16)
    def test_clock(self):
        for t in (0,12,60,84):
            self.assertIsNone(neighbor(t,.1,0))
        for raw,a in ((0,0),(.79,4),(1,5)):
            self.assertIsNone(neighbor(96,raw,a))
    def test_invalid_input(self):
        for raw in (-.2,np.nan,1.2,.99):
            with self.assertRaises(ValueError):
                neighbor(48,raw,0)
    def test_preserve_cl(self):
        for j in range(5):
            for raw in np.linspace(.001,.999,1000):
                a=j*6+nearest_index(W,raw)
                b=neighbor(48,raw,a)
                if b is not None:
                    self.assertEqual((abs(b-a),a//6,b//6),(1,j,j))
    def test_deny_external_labels(self):
        for split in ('dev','hold'):
            with self.assertRaises(ValueError):
                simulate(keys(split)[0],branch=True)
    def test_observation_isolation(self):
        class Obs:
            def features(self,extra):
                return list(range(19))
        q=dict(action=1,continuous_w=.101,requested_w=.2,delta_cl=0.)
        self.assertEqual(len(features(Obs(),None,q,0)),len(FEATURES))
    def test_selector_reload_and_no_gain(self):
        x=np.random.default_rng(51).normal(size=(9,len(FEATURES)))
        p=fit(x,np.zeros(9))
        out=Selector(p)(x[0])
        self.assertFalse(out["apply"])
        self.assertEqual(out,Selector(json.loads(json.dumps(p)))(x[0]))
        with self.assertRaises(ValueError):
            Selector(p)(np.full(x.shape[1],np.nan))
    def test_oof_no_repeated_scenario(self):
        with self.assertRaises(ValueError):
            fold_eval(np.zeros((10,len(FEATURES))),np.ones(10),np.zeros(10))
    def test_admission(self):
        r=dict(hit=False,G=-.2,failed=False,physical_violation=False,dD_km=8,dV_mps=0,n_switches=2)
        ok=dict(r,hit=True,G=1,dD_km=0)
        self.assertTrue(compare({1:r},{1:ok},[1])['admit'])
        self.assertFalse(compare({1:r},{1:r},[1])['admit'])
        self.assertFalse(compare({1:r,2:r},{1:ok,2:dict(r,failed=True)},[1,2])['admit'])
        with self.assertRaises(ValueError):
            compare({1:r},{2:ok},[1])
    def test_real_pair_and_corruption(self):
        files=[OUT/'train'/f'{k}.json.gz'for k in keys('fit')[:3]]
        if not all(p.exists() for p in files):
            self.skipTest('Run rollout sample to exercise the full-chain fixture')
        z=next(x for x in map(unpack,files) if x['event'])
        validate_pair(z,z['k'])
        equivalence(z['flight'],z['noop'])
        for key in ('alternative','advantage'):
            bad=deepcopy(z)
            del bad[key]
            with self.assertRaises(ValueError):
                validate_pair(bad,bad['k'])
        z['advantage']+=1
        with self.assertRaises(ValueError):
            validate_pair(z,z['k'])

if __name__=='__main__':
    unittest.main(verbosity=2,exit=True)
