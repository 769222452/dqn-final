import unittest
from legacy50 import unique, match_task, summarize


class LegacyAudit(unittest.TestCase):
    def test_historical_pair(self):
        r = dict(seed='7', task='cv17_fit_7_0', split='fit', tile='x4y4',
                 target_range_km='2238.99', target_speed_mps='1445')
        a = dict(r,target_range_km=2238.99,target_speed_mps=1445.)
        match_task(r, a)
        for mod in [dict(seed='8'),dict(tile='x5y5'),dict(split='eval'),dict(task='cv17_fit_8_0'),
                    dict(target_range_km=2238.989999),dict(target_speed_mps=float('nan'))]:
            with self.assertRaises(ValueError):
                match_task(r,dict(a,**mod))

    def test_distinct(self):
        self.assertEqual(len(unique([dict(seed='1'),dict(seed='2')],('seed',))),2)
        for series in [[],[dict(seed='1'),dict(seed='1')]]:
            with self.assertRaises(ValueError):
                unique(series,('seed',))

    def test_reclassified_pairs(self):
        z=[dict(seed=str(i),I=i//4,T=(i//2)%2,J=i%2) for i in range(8)]
        m=summarize(z)
        self.assertEqual(m['historical_uncovered'],4)
        self.assertEqual([m['current_'+c] for c in 'ITJ'],[4,4,4])
        for pair in ['00','01','10','11']:
            self.assertEqual((m['pair_'+pair],m['J_in_'+pair]),(2,1))
        for failed in [z+z[:1],[],[dict(z[0],J=2)],[dict(z[0],I=True)]]:
            with self.assertRaises(ValueError):
                summarize(failed)


if __name__ == '__main__':unittest.main()
