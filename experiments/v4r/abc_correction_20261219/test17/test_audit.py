"""Analysis-only tests. No rollout, project changes or sampling."""
import unittest
from .stats import *
class AuditChecks(unittest.TestCase):
    def test_empirical_intervals(self):
        lo,hi=interval([1.,-1.]*120,True)
        self.assertTrue(abs(lo)<1e-12 and abs(hi)<1e-12)
        lo,hi=interval([1.,1.,-1.,-1.]*60,True)
        self.assertTrue(lo<0<hi)
    def test_net_zero_is_not_zero_turnover(self):
        a={k:dict(hit=k%2,G=.0,dd=0,dv=0,switches=5)for k in range(240)}
        b={k:dict(r,hit=1-r['hit']) for k,r in a.items()}
        s=paired(sorted(a),b,a)
        self.assertEqual((s['rescued'],s['lost'],s['pp']),(120,120,0))
    def test_denominators(self):
        data=index('reference')['ref']
        self.assertEqual(len(data),480)
        self.assertEqual(set(data),set(CO)|set(NEW))
        rule=load(ROOT/'rule.json')
        for tag,panel in [('prior',CO),('replication',NEW)]:
            who=inventory(tag,rule,data)
            if rule['action']:
                take=who[tag+'energy'][1]
                self.assertEqual(set(take),{k for k in panel if data[k]['weak']})
            self.assertEqual(len(panel),240)
    def test_guard_and_radius(self):
        r=dict(dd=-5,dv=25,t_end=1200,failure=False,truth=False)
        self.assertEqual(radius(r),1)
        self.assertTrue(radius(dict(r,dd=-5.00001))>1)
        self.assertTrue(radius(dict(r,truth=True))>1)
        self.assertTrue(radius(dict(r,t_end=1199.9999))>1)
if __name__=='__main__':unittest.main()