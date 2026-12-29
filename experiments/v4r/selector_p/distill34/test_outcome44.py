import unittest
from test_account39 import examples
import outcome44 as a

def example(row):
    i,t,j=[row[k]['hit']for k in 'ITJ']
    return dict(plan_s=576,request_s=576,execute_s=579,physical_s=579,
              adv=row['J']['G']-row['I']['G'],recovered=int(j>i),lost=int(i>j),new_violation=0)

class Ledger(unittest.TestCase):
    def test_eight(self):
        z=[a.classify(row,example(row))for row in examples()]
        m=a.ledger(z)
        self.assertTrue(all(m[k]==1 for k in a.PARTS))
        self.assertEqual((m['n'],m['net_I'],m['net_T']),(8,0,0))
        m=a.ledger([x for x in z if x['common_lost'] or x['recovered_T_only']])
        self.assertEqual((m['net_I'],m['net_T']),(0,-1))
        with self.assertRaises(ValueError):a.ledger(z+z[:1])
        with self.assertRaises(ValueError):a.ledger([dict(z[0],new_hit=1)])
    def test_no_change(self):
        row=examples()[0]
        d=dict(example(row),plan_s=None,request_s=None,execute_s=None,physical_s=None,adv=None)
        self.assertEqual(a.classify(row,d)['effect'],'no_plan_change')
        row['J']['d']+=1.
        with self.assertRaises(ValueError):a.classify(row,d)
    def test_stages(self):
        row=examples()[1]
        d=example(row)
        with self.assertRaises(ValueError):a.classify(row,dict(d,physical_s=573))
        with self.assertRaises(ValueError):a.classify(row,dict(d,plan_s=580))
        with self.assertRaises(ValueError):a.classify(row,dict(d,adv=0.))
        self.assertEqual(a.classify(row,dict(d,physical_s=None))['effect'],'plan_only')
    def test_thresholds(self):
        row=examples()[0]['I']
        self.assertEqual(a.tag(dict(row,d=-10.)),'short_5_10')
        self.assertEqual(a.tag(dict(row,d=-10.001)),'short_gt10')
        self.assertEqual(a.tag(dict(row,d=0.,v=20.,hit=1)),'hit_outer_fifth')
        self.assertEqual(a.tag(dict(row,d=0.,v=19.999,hit=1)),'hit_inner')
        self.assertEqual(a.tag(dict(row,d=-15.,time=1150.)),'early_or_unsafe')

if __name__=='__main__':unittest.main()
