import unittest
from collections import Counter
from copy import deepcopy
import attribution56 as a


class BlindPanel(unittest.TestCase):
    def test_scenarios(self):
        tasks=a.generate()
        a.check_cohort(tasks)
        self.assertEqual(a.digest(tasks),'e49d2b6f9580652d71b8017ca1672a6e0c77ce7d24e29fdfaf6012cd1fd52949')
        a.panel54.independent(tasks,a.panel54.generate())
        for k in a.population.LEARN+a.population.DEVELOP+a.population.TEST:
            a.panel54.independent(tasks,a.population.cases(k))
        with self.assertRaises(ValueError):a.check_cohort(tasks[:-1]+[tasks[0]])
        with self.assertRaises(ValueError):a.check_cohort(tasks[:-1])

    def test_order(self):
        first=Counter()
        for r in a.generate():
            keys=a.order(r['seed'])
            self.assertEqual(set(keys),set(a.ROLES))
            first[keys[0]]+=1
        self.assertEqual(sorted(first.values()),[181,181,182])
        with self.assertRaises(ValueError):a.order(str(a.START-1))

    def data(self):
        cases=a.generate()
        changes=[]
        for i,x in enumerate(cases):
            for k,n in zip(a.ROLES,[9,1,4]):
                win=int(i<n)
                x[k]=dict(hit=win,G=float(win),reason='COMPLETED_HIT' if win else 'COMPLETED_MISS',
                    time=1200.,violation=0)
            for b,c in a.CONTRASTS:
                delta=x[b]['hit']-x[c]['hit']
                changes.append(dict(seed=x['seed'],plus=b,minus=c,recovered=int(delta>0),
                    lost=int(delta<0),delta_G=float(delta),plan_s=576,physical_s=576,
                    new_early=0,new_rejection=0,new_violation=0))
        return cases,changes

    def test_consistency(self):
        cases,changes=self.data()
        counts,paired=a.summary(cases,changes)
        self.assertEqual([x['hits'] for x in counts],[9,1,4])
        self.assertEqual(paired[0]['net'],8)
        self.assertAlmostEqual(paired[0]['p'],2/256)
        self.assertTrue(paired[0]['positive'])
        self.assertIsNone(paired[1]['p'])
        self.assertIsNone(paired[2]['positive'])

    def test_tamper(self):
        cases,changes=self.data()
        for rows in [changes[:-1],changes+[changes[0]], [dict(changes[0],delta_G=1)]+changes[1:]]:
            with self.assertRaises(ValueError):a.summary(cases,rows)
        bad=deepcopy(cases)
        bad[0]['confirm']['G']=float('nan')
        with self.assertRaises(ValueError):a.summary(bad,changes)

    def test_lock(self):
        self.assertEqual(a.identity(),dict(
            confirm='755ee8c30ffdabd757aa6ff222dd722a26fc27cea0f420be66f057226e07afb1',
            ruletime='cf179db93a03085ee257d2a415d997e231d138fdbe096596741c8f4a36c4be84',
            physical='d6cae35ad331ab9a8a3630aeeb3b4d05d517227a0c49960a053187038970f875'))
