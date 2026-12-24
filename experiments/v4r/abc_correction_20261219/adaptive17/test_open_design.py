"""Independent accounting checks including a deliberately unsuccessful frontier."""
from collections import Counter
from unittest import TestCase, skipUnless
from . import contract as t, open_design as g, space, return_batch as rb, return_learning
from .test_runner import record


@skipUnless(rb.OPEN and space.CENTER_ONLY, 'requires the isolated open profile')
class OpenDesignTests(TestCase):
    def test_unbounded_indices_and_restart(self):
        self.assertEqual(g.bounds('x-1y10'),[2175.,2187.5,1575.,1600.])
        self.assertEqual(g.indices('x105y-33'),(105,-33))
        for key in ['x01y0','x-0y1','x1y2x','short1']:
            with self.assertRaises(ValueError):
                g.indices(key)
        d=g.depths()
        self.assertEqual(sum(g.direction(k)=='short_fast' for k in d['current']),9)
        for split in ['fit','hold']:
            a=g.sample(d,1,split,prior=g.PRIOR)
            self.assertEqual(a,g.sample(d,1,split,prior=g.PRIOR))
        with self.assertRaises(ValueError):
            g.sample(d,2,'fit',prior=g.PRIOR)
        with self.assertRaises(ValueError):
            g.sample(d,1,'fit',prior=dict(g.PRIOR,extra=25))

    def test_no_success_is_not_a_veto_on_data(self):
        prior, d, history = g.PRIOR, g.depths(), []
        seen=set()
        panel=g.panels()
        t.claim(panel,seen)
        self.assertEqual(Counter(p['panel'] for p in panel),{'fresh':1200,'historical':1200})
        for r in range(1,g.ROUNDS+1):
            fit=g.sample(d,r,'fit',prior=prior)
            hold=g.sample(d,r,'hold',prior=prior)
            t.claim(fit+hold,seen)
            self.assertEqual((len(fit),len(hold)),(320,32))
            visits=Counter(p['cell'] for p in fit)
            self.assertEqual(visits,dict(dict.fromkeys(g.CENTER,5),**dict.fromkeys(d['current'],25)))
            teacher=[dict(row=record(p,False)) for p in fit]
            for a in teacher:
                del a['row']['controller']['policy_sha256']
            student=[dict(row=record(p,False,'policy'),plans=[0]*25,labels=[0]*25) for p in fit]
            snap=g.observe(d,r,fit,dict(teacher=teacher,student=student,retained=student),history,'policy')
            self.assertEqual(set(snap['protected']),set(g.CENTER))
            self.assertFalse(snap['witnessed'])
            pts=g.sample(d,r,'admit',snap['groups'],prior=prior)
            t.claim(pts,seen)
            self.assertEqual(len(pts),g.admit_n(r))
            self.assertEqual(set(Counter(p['cell'] for p in pts).values()),{12})
            if r==g.ROUNDS:
                examples=[dict(p,teacher=a,student=b) for p,a,b in zip(fit,teacher,student,strict=True)]
                picked=rb.select(examples,'policy',r)
                self.assertEqual(Counter('initial' if x['index']==0 else 'early' if x['index']<=3
                    else 'mid' if x['index']<=12 else 'late' for x in picked),
                    {'initial':8,'early':4,'mid':2,'late':2})
                examples[0]['range_km']+=100
                with self.assertRaises(ValueError):
                    rb.select(examples,'policy',r)
            prev=d
            history.append(snap)
            d,prior=snap['next_depths'],snap['fit_totals']
            if r%4==0 and r<g.ROUNDS:
                self.assertEqual({g.direction(k) for k in d['current']},set(g.DIRECTIONS))
                self.assertFalse(set(prev['current'])&set(d['current']))
            else:
                self.assertEqual(d,prev)
        outer=set(prior)-set(g.CENTER)
        self.assertEqual(len(outer),120)
        self.assertTrue(all(prior[k]==100 for k in outer))
        self.assertEqual(sum(prior.values())-sum(g.PRIOR.values()),12800)
        self.assertTrue(any(g.indices(k)[0]<0 for k in outer))
        self.assertTrue(any(g.indices(k)[1]>9 for k in outer))
        extra=g.extension(d)
        self.assertGreater(len(extra),0)
        t.claim(extra,seen)
        self.assertEqual(len(seen),2*(2400+12800+1280+33600+len(extra)))
        self.assertEqual(return_learning.SPEC['max_flights'],114880)
