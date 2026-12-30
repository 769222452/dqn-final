import unittest
import regional57 as r

class GeographicAccounting(unittest.TestCase):
    def test_intersection(self):
        rows=[dict(seed=str(i),I=a,T=b,J=c) for i,(a,b,c) in enumerate(
            [(1,0,1),(1,1,0),(0,1,1),(0,0,1),(1,0,0)])]
        z=r.counts(rows)
        self.assertEqual(tuple(z[k] for k in ('n','I','T','J','win_T','loss_T','net_T')),(5,3,2,3,2,1,1))
        self.assertEqual((z['union'],z['missed_union'],z['both_missed_recovered']),(4,2,1))
        with self.assertRaises(ValueError):r.counts(rows+rows[:1])

    def test_grid(self):
        z,grid,meta=r.validated('development')
        cells,regions,sensitivity=r.aggregate(z,grid,2)
        self.assertEqual((len(cells),len(regions),len(sensitivity)),(136,9,9))
        self.assertEqual(sum(t['net_T'] for t in cells),meta['totals']['net_T'])
        self.assertTrue(all(s['net_T']+d['net_T']==meta['totals']['net_T'] for s,d in zip(sensitivity,regions)))
        with self.assertRaises(ValueError):r.aggregate(z[1:],grid,2)
        with self.assertRaises(ValueError):r.aggregate(z,grid,8)

    def test_signs(self):
        self.assertEqual(r.point('x-1y10'),(-1,10))
        with self.assertRaises(ValueError):r.point('x1y2a')
        self.assertEqual(r.point('x-2y-7'),(-2,-7))
