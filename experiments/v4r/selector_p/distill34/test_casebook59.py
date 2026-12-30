import unittest
import casebook59 as c

def event(d,v,h=0):
    return dict(hit=h,d=d,v=v,G=1. if h else 0.,time=1200,violation=0,
                reason='COMPLETED_HIT' if h else 'COMPLETED_MISS')

class CasebookTest(unittest.TestCase):
    def test_inclusive_window(self):
        self.assertEqual(c.gaps(event(5,-25,1))['mode'],'hit')
        x=c.gaps(event(-6,35))
        self.assertEqual((x['km_beyond'],x['speed_beyond'],x['mode']),(1,10,'short_fast'))
        self.assertEqual(c.gaps(event(4,-26))['mode'],'slow')
        with self.assertRaises(ValueError):c.gaps(event(5,0,0))
        with self.assertRaises(ValueError):c.gaps(event(float('nan'),0,0))

    def test_no_counterfactual_failure(self):
        z=dict(event(46,-29),time=630,reason='CERTIFICATION_REJECTED')
        self.assertIsNone(c.gaps(z)['km_beyond'])

    def test_union_accounting(self):
        def make(i,t,j,k):
            r=dict(seed=k,**{z:0 for z in ('new_unsafe','new_early','new_reject')})
            r.update(lost_I=int(i>j),uncovered_T=int(t>j),J_hit=j)
            return r
        rows=[make(1,1,0,1),make(1,0,0,2),make(0,0,1,3),make(0,1,0,4)]
        q=c.rollup(rows)
        self.assertEqual((q['union_gap'],q['lost_I'],q['uncovered_T'],q['hits']),(3,2,2,1))
        self.assertFalse(q['matches_union'])
        self.assertFalse(q['passes_retention_checks'])
        self.assertTrue(c.rollup([rows[2]])['passes_retention_checks'])
        self.assertFalse(c.rollup([dict(rows[2],new_unsafe=1)])['passes_retention_checks'])
        with self.assertRaises(ValueError):c.rollup(rows*2)
