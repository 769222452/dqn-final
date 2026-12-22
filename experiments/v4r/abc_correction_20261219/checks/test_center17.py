import unittest
import sys
from pathlib import Path
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import center17 as m

class CenterTest(unittest.TestCase):
    def setUp(self):
        self.x=m.cohort()
    def test_fixed_design(self):
        self.assertEqual([len(self.x[a]) for a in ['fit','hold','dev']],[120,40,120])
        self.assertEqual(m.sha(m.table(self.x)),'32dcb667f30ba8432b92265ea4449dee65aac536901e23a4fc02c3b0330179be')
    def test_bad_field(self):
        self.x['fit'][0]['scenario']['k_lift']+=.1
        self.assertRaises(ValueError,m.check_cases,self.x)
    def test_target_leak(self):
        a=self.x['fit'][0]['target']; b=self.x['dev'][0]['target']
        for k in ['speed_mps','range_km']:b[k]=a[k]
        self.assertRaises(ValueError,m.check_cases,self.x)
    def test_whole_field_leak(self):
        for k in ('scenario','scenario_id'):self.x['dev'][1][k]=self.x['fit'][0][k]
        self.assertRaises(ValueError,m.check_cases,self.x)
    def test_range(self):
        self.x['dev'][0]['target']['speed_mps']=1500.
        self.assertRaises(ValueError,m.check_cases,self.x)
    def test_smoke_disjoint(self):
        y=m.cohort(True)
        for key in ('scenario_id','case_id'):
            self.assertFalse({x[key] for t in y.values() for x in t}&{x[key] for t in self.x.values() for x in t})
    def test_pair(self):
        x=m.binding('id','fixed','round_00',self.x['fit'],None)
        y=m.binding('id','morph','round_00',self.x['fit'],None)
        self.assertEqual(x['cases'],y['cases']);self.assertNotEqual(x['sha'],y['sha'])
        self.assertFalse(x['fallback'] or y['fallback'])
    def test_regime(self):
        self.assertIs(m.CFG['chain']['true_ocp_fallback'],False)
        self.assertEqual(m.CFG['hit'],dict(range_km=5,speed_mps=25))
        self.assertEqual(m.CFG['mission']['duration_s'],1200)
        self.assertEqual(m.CFG['execution']['morph']['transition_s'],8)
    def test_no_mix(self):
        self.assertRaises(ValueError,m.verify_record,dict(binding='bad',case={}),{},dict(sha='expected'))
if __name__=='__main__':unittest.main(verbosity=2)
