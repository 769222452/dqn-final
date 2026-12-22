"""Read-only sanity checks for existing pilot records. No new rollouts."""
import copy
import gzip
import json
import unittest
from inner import OUT, cases, validate
def one():
    return json.loads(gzip.decompress((OUT/'paired'/'v8'/'D'/(cases[0]['case_id']+'.json.gz')).read_bytes()))['data']
class TestControl(unittest.TestCase):
    def test_intact(self):
        for a in 'ABCD':
            r=json.loads(gzip.decompress((OUT/'paired'/'v8'/a/(cases[0]['case_id']+'.json.gz')).read_bytes()))['data']
            validate(r)
    def test_lock(self):
        r=one()
        r['trace'][1]['locked']=False
        self.assertRaises(RuntimeError,validate,r)
    def test_instantaneous_morph(self):
        r=one();r['trace'][0]['f1']=1
        self.assertRaises(RuntimeError,validate,r)
    def test_select(self):
        r=one();r['trace'][0]['picked']=r['start_index']
        self.assertRaises(RuntimeError,validate,r)
    def test_claim_proxy_is_physical(self):
        r=one();r['row']['inner']='SurrogateController'
        self.assertRaises(RuntimeError,validate,r)
    def test_solver(self):
        r=one();r['row']['evidence_stats']['oracle_solver_calls']['pre']=1
        self.assertRaises(RuntimeError,validate,r)
    def test_tag(self):
        r=one();r['row']['hit']=not r['row']['hit']
        self.assertRaises(RuntimeError,validate,r)
    def test_request(self):
        r=one();r['execution'][0]['requested_w']=.6
        self.assertRaises(RuntimeError,validate,r)
    def test_zero_level(self):
        r=one()
        self.assertTrue(any(e['requested_w']==0 and t['w'] is None and t['selection']=='MIN_CD_AT_CL' for e,t in zip(r['execution'],r['trace'])))
    def test_no_spurious_abort(self):
        r=one();r['trace'].pop()
        self.assertRaises(RuntimeError,validate,r)
if __name__=='__main__':unittest.main(verbosity=2)
