"""Synthetic/manifest checks without any flight or evaluation data."""
import unittest,tempfile
from .runner import *
class Test(unittest.TestCase):
    def test_cases(self):
        self.assertEqual([len(ids(v))for v in ('fit','hold','dev','regression')],[192,160,720,3])
        self.assertEqual(digest(manifest()),'af9ac6231993e611eb66590730df61ab924b2c1615fcec1daea9b23dd4077fa9')
        for split,n,r in [('fit',192,1),('hold',80,2),('dev',360,2)]:
            x=[xyz(CASES[k])for k in ids(split)]
            self.assertEqual(len(set(x)),n);self.assertEqual(set(Counter(x).values()),{r})
            for k in ids(split):
                a,b,h,v=SPEC['bounds'][META[k]['zone']]
                m,s=xyz(CASES[k]);self.assertTrue(a<=m<=b and h<=s<=v)
    def test_native_target_scalars(self):
        for case in CASES.values():
            x,y=xyz(case)
            self.assertIs(type(x),float)
            self.assertIs(type(y),float)
            self.assertIs(type(abs(1.0-x)<=5 and abs(2.0-y)<=25),bool)
    def test_curriculum(self):
        for i,(b,a)in enumerate(zip(BATCH['course'],BATCH['mixed'])):
            self.assertEqual(b['z'],a['z']);self.assertEqual(b['ids'][:24],a['ids'][:24])
            self.assertTrue(all(i<=4*META[k]['depth']<i+1 for k in b['ids'][24:]))
            for group in [b,a]:
                self.assertEqual([sum(META[k]['zone']==z for k in group['ids'])for z in BANDS],[24,6,6,6,6])
            for z in BANDS[1:]:
                self.assertEqual(len({int(META[k]['depth']*4)for k in a['ids']if META[k]['zone']==z}),4)
    def test_model(self):
        p=parent();q=policy(p,[.5]*6,'0'*64)
        self.assertEqual(policy(p,ZERO,'0'*64),p)
        self.assertEqual(p['sha256'],PARENT)
        self.assertEqual(p['correction_head'][:-1],q['correction_head'][:-1])
        for f in set(p)-{'correction_head','sha256'}:self.assertEqual(p[f],q[f])
        self.assertNotEqual(p['sha256'],q['sha256'])
        with self.assertRaises(Exception):policy(p,[3]*6,'0'*64)
    def test_schedule(self):
        t={m:ZERO for m in METHODS}
        n=0
        for j in range(4):
            q=trials(j,t);a=updated(j,t)
            self.assertEqual(len(queue(q)),768);self.assertEqual(len(queue(a)),96)
            n+=len(queue(q))+len(queue(a))
            for r,k in queue(q)+queue(a):self.assertIn(k,ids('fit'))
        self.assertEqual(n,3456)
        n+=sum(len(queue(holdout(t,ks)))for ks in panels().values())
        self.assertEqual(n,SPEC['expected'])
    def test_flat(self):
        t={m:ZERO for m in METHODS}
        rr=queue(trials(0,t))
        rows=[dict(role=m,seed=k,hit=1,failed=0,physical=0,switches=3,G=1.)for m,k in rr]
        for v in proposals(0,t,rows).values():self.assertEqual(v['search']['theta'],ZERO)
        with self.assertRaises(Exception):proposals(0,t,rows[:-1])
    def test_plant(self):
        sim=ca.runtime()
        self.assertEqual(sim.transition.duration,8.)
        self.assertEqual(len(set(sim.db.candidates)),2091)
        self.assertEqual(c.CFG['hit'],dict(range_km=5.,speed_mps=25.))
        self.assertEqual(e.option()['lam'],.25)
    def test_grouping(self):
        self.assertEqual([len(x)for x in panels().values()],[192,160,240,120,120,120,120,3])
        self.assertTrue(set(ids('dev')).isdisjoint(ids('hold')))
if __name__=='__main__':unittest.main()