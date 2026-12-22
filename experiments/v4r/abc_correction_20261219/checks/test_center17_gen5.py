import sys
from pathlib import Path
import unittest
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import center17_gen5 as g
from center17_gen5 import c


class ContinueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = c.cohort(False)
        cls.visits = cls.p['fit'] + cls.p['hold']

    def test_roles(self):
        for i in range(1,g.FINAL):
            for a in c.ARMS:
                m = dict(sha256='x')
                b = c.binding('exp',a,f'round_{i:02}',self.visits,m)
                self.assertEqual((b['mode'],b['controller'],b['morph'],b['fallback']),
                                 (c.LABEL,'x',a=='morph',False))
                dev = c.binding('exp',a,f'development_v{i+1:02}',self.p['dev'],m)
                self.assertEqual(dev['mode'],c.NET)
                self.assertNotEqual(dev['sha'],b['sha'])

    def test_no_dev(self):
        self.assertRaises(ValueError,g.Visits,self.visits+self.p['dev'],'fixed')

    def test_no_repeated_scenario(self):
        self.assertRaises(ValueError,g.Visits,self.visits+self.visits[:1],'morph')

    def test_holdout_stable(self):
        z=g.Visits(self.visits,'fixed')
        self.assertEqual(len(z.held),40)
        self.assertFalse(z.held.intersection(x['case_id'][:-2] for x in self.p['fit']))

    def test_missing_version(self):
        z=g.Visits(self.visits,'morph')
        self.assertRaises(ValueError,z.collect,None,None,2,dict(sha256='bad'))
        self.assertRaises(ValueError,z.fit,None,None,2,True)

    def test_bad_collector(self):
        z=g.Visits(self.visits,'fixed')
        self.assertRaises(ValueError,z.collect,None,None,0,dict(sha256='bad'))

    def test_child_order(self):
        z=g.Visits(self.visits,'fixed')
        z.sources=[{}]
        self.assertRaises(ValueError,z.collect,None,None,1,None)

    def test_parent_disjoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d).resolve()
            self.assertRaises(ValueError,g.run,'train',p,p/'child',96,False)

if __name__=='__main__':
    unittest.main(verbosity=2)
