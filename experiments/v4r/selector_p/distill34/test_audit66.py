import unittest
import audit66 as q


class CheckAudit(unittest.TestCase):
    def setUp(self):
        self.recs={'a':dict(key='a',sha='a1',hit=0),'b':dict(key='b',sha='b1',hit=1)}
        self.log=[dict(self.recs[k],n=n,stamp=t) for t,(k,n)in enumerate([('a',1),('b',1),('a',2)],1)]

    def test_resumed(self):
        r=q.restart(self.log,self.recs)
        self.assertEqual((r['log_rows'],r['unique'],r['repeated_rows'],r['repeated_ids']),(3,2,1,1))
        self.assertEqual([v['n']for v in r['sessions']],[1,2])

    def test_fail_closed(self):
        for broken in (self.log[:-1],[dict(self.log[0],sha='xx')]+self.log[1:],
            self.log+[dict(self.log[-1],n=3)],[dict(self.log[0],hit=1)]+self.log[1:],
            self.log[:2]+[dict(self.log[2],stamp=float('nan'))]):
            with self.assertRaises(ValueError):q.restart(broken,self.recs)

    def test_eight_outcomes(self):
        rows=[dict(seed=str(i),pair=s[:2],I_hit=s[0],T_hit=s[1],J_hit=s[2])
              for i in range(8)for s in [format(i,'03b')]]
        result=q.counts('all',rows)
        self.assertEqual([result[k] for k in ('I','T','J','lost_vs_T','gained_vs_T','net_vs_T')],[4,4,4,2,2,0])
        for k in ('kept_I_only','lost_I_only','recovered_T_only','missed_T_only','common_kept',
                  'common_lost','both_failed_rescued','all_failed'):
            self.assertEqual(result[k],1)
        for bad in (rows+rows[:1],[dict(rows[0],pair='10')],[dict(rows[0],J_hit='2')]):
            with self.assertRaises(ValueError):q.counts('all',bad)

    def test_boundaries(self):
        r={'I_hit':'0','cause':'short','I_time':'1200','I_d':'-10.0'}
        self.assertEqual(q.category(r),'short_5_to_10')
        self.assertEqual(q.category(dict(r,I_d='-10.001')),'short_over10')
        for bad in (dict(r,I_time='924'),dict(r,I_d='-5'),dict(r,I_d='nan')):
            with self.assertRaises(ValueError):q.category(bad)


if __name__=='__main__':unittest.main()
