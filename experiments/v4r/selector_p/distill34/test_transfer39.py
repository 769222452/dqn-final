from bench import *
import unittest, test_contrast39 as make, transfer39 as z

class Transfer(unittest.TestCase):
    def test_ablation(self):
        t=[make.toy(i)for i in range(30)]
        weights=z.contrast39.fit(t)
        alt=z.disable_outcome_auxiliary(weights)
        self.assertTrue(np.any(weights[13]['arms']['earlier']['alpha'][:,7:10]!=0.))
        for r in t:r['teacher']=dict(hit=0)
        other=z.contrast39.fit(t)
        for j,lev in alt.items():
            for name,arm in lev['arms'].items():
                self.assertTrue(np.allclose(other[j]['arms'][name]['alpha'],arm['alpha'],rtol=0.,atol=1.e-12))
                self.assertTrue(np.array_equal(arm['neighbors'],other[j]['arms'][name]['neighbors']))
    def test_grid(self):
        cases=[dict(**q,group='energy_'+g)for g in z.GROUPS for q in z.population.cases(g)]
        seen={i:[]for i in range(4)}
        counts=Counter()
        for i,k,tr,te in z.subsets(cases):
            self.assertTrue(set(x['tile']for x in tr).isdisjoint(x['tile']for x in te))
            seen[k].extend(x['seed']for x in te)
            counts[i,k]=len(tr)
            if k:self.assertEqual(counts[i,k]-counts[i,k-1],len({q['tile']for q in tr}))
        for k,v in seen.items():
            self.assertEqual(len(v),408);self.assertEqual(set(v),set(seen[0]))
    def test_pair(self):
        def item(s,method,h):
            return dict(seed=s,method=method,J=h,gain_G=2.*h,choice='I')
        rows=[item(s,t,int(s%2 and t=='a')) for s in range(408)for t in 'ab']
        r=z.review(rows,'a','b')
        self.assertEqual((r['A_only'],r['B_only'],r['gain_G']),(204,0,1.))
        with self.assertRaises(ValueError):z.review(rows[1:],'a','b')
        with self.assertRaises(ValueError):z.review(rows+[rows[0]],'a','b')
if __name__=='__main__':unittest.main()
