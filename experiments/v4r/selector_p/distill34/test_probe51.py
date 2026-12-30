import unittest
from unittest.mock import patch
from copy import deepcopy
import probe51 as p,fit51 as v
from student34 import Observation


class ExtraTrainingSegment(unittest.TestCase):
    def point(self,i):
        return Observation(i,(),(.6,.7,.8,.3,.4,.5),(.52,.62,.5,.2,.15,.2),(.68,.78,.95,.4,.65,.8))

    def test_disjoint(self):
        self.assertFalse(p.allowed(dict(surplus=60.,required=.7)))
        self.assertFalse(p.allowed(dict(surplus=61.,required=.70001)))
        self.assertTrue(p.allowed(dict(surplus=60.01,required=.7)))
        with self.assertRaises(ValueError):p.features(self.point(4))

    def test_unchanged_opening_and_rate_limits(self):
        for a in p.ARMS:
            for i in range(12):
                u=self.point(i)
                y=p.first(u,a)
                self.assertEqual(len(y),6)
                for j,f in enumerate(y):
                    self.assertTrue(u.lower[j]<=f<=u.upper[j])
                    if j not in (0,3) or i<3 or i>8:
                        self.assertEqual(f,u.student[j])
            self.assertEqual(p.first(self.point(3),a)[0],.68 if a in ('pressure','early_both','late_both')else .6)
            self.assertEqual(p.first(self.point(3),a)[3],.2 if a in ('early','early_both')else .3)
            self.assertEqual(p.first(self.point(6),a)[3],.3 if a in ('pressure','wait')else .2)

    def test_identical_tail(self):
        def tail(h,o):
            return list(o.student),'combined_tail'
        with patch.object(p.phase39,'program',return_value=tail):
            for a in p.ARMS:
                actor=p.program(a,{})
                for i in (0,1,2):
                    point=self.point(i)
                    self.assertEqual(actor([],point),(point.student,None))
                for i in (12,15,24):
                    point=self.point(i)
                    self.assertEqual(actor([],point),(list(point.student),a))

    def dataset(self):
        base=dict(active=1,diff=.125,gain=1,loss=0,new_early=0,new_unsafe=0,new_reject=0)
        data=[]
        for i in range(12):
            data.append(dict(seed=str(i),tile='x'+str(i%3),
                             features=dict(surplus=90.,required=.61,w=.3,r=.6),
                             values={a:base.copy()for a in p.ARMS}))
        return data

    def test_minimum_coverage(self):
        d=self.dataset()
        self.assertIsNone(v.fit(d[:7])['rule'])
        self.assertIsNotNone(v.fit(d[:8])['rule'])
        one=[dict(x,tile='one')for x in d]
        self.assertIsNone(v.fit(one)['rule'])
        for k in ('loss','new_reject','new_early','new_unsafe'):
            wrong=deepcopy(d)
            for z in wrong[0]['values'].values():z[k]=1
            self.assertIsNone(v.fit(wrong)['rule'])

    def test_held_cell_cannot_change_own_choice(self):
        d=self.dataset()
        r0,f0=v.crossfit(d)
        for x in d:
            if x['tile']=='x0':
                for y in x['values'].values():y.update(diff=-4.,gain=0,loss=1)
        r,f=v.crossfit(d)
        self.assertEqual(f['x0'],f0['x0'])
        self.assertEqual(len(r),len(d))
        for x in d:
            if x['tile']=='x0':self.assertEqual(r[x['seed']],r0[x['seed']])
            else:self.assertEqual(r[x['seed']],p.BASE)

    def test_advantage_labels(self):
        base=dict(G=0.,hit=0,reason='COMPLETED_MISS',time=1200.,violation=0)
        b=dict(base,against_base=dict(status='UNCHANGED',plan_s=None,adv=None))
        self.assertEqual(v.score(base,b)['active'],0)
        b['against_base'].update(status='MEASURED',plan_s=144,adv=0.)
        self.assertEqual(v.score(base,b)['active'],1)
        for bad in [dict(status='NOT_REACHED'),dict(status='MEASURED',adv=.1,plan_s=144),
                    dict(status='UNCHANGED',adv=0.,plan_s=None)]:
            with self.assertRaises(ValueError):v.score(base,dict(b,against_base=bad))


if __name__=='__main__':unittest.main()
