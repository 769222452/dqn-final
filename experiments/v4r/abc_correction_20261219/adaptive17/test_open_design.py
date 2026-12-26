"""Independent accounting checks including a deliberately unsuccessful frontier."""
from collections import Counter
from unittest import TestCase, skipUnless
from . import contract as t, open_design as g, space, return_batch as rb, return_learning, return_panel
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
        self.assertEqual(g.SPEC['schema'],'adaptive17/open100/2')
        self.assertEqual(Counter(map(g.direction,d['current'])),
                         {'short':3, 'long':3, 'fast':3, 'slow':3})
        self.assertEqual(t.digest(g.panels()),'7c0d8b48eb38ad99019eba5c29814fa27bdb58e4ca018ce00575efab8aef7c60')
        for split in ['fit','hold']:
            a=g.sample(d,1,split,prior=g.PRIOR)
            self.assertEqual(a,g.sample(d,1,split,prior=g.PRIOR))
        with self.assertRaises(ValueError):
            g.sample(d,2,'fit',prior=g.PRIOR)
        with self.assertRaises(ValueError):
            g.sample(d,1,'fit',prior=dict(g.PRIOR,extra=25))

    def test_fit_breaks_ties_but_cannot_skip_the_inner_ring(self):
        d=g.depths()
        for j in (4,5):
            metrics={k:dict(hits=0,n=100) for k in g.active(d)}
            metrics[f'x2y{j}']['hits']=70
            second=g.frontier(d,metrics)
            self.assertIn(f'x1y{j}',second['current'])
            self.assertEqual(Counter(map(g._depth,second['current'])),{1:8,2:4})
            self.assertEqual(second,g.frontier(d,dict(reversed(list(metrics.items())))))
            second['current'][-1]='x-9y18'
            prior={k:n+20 for k,n in g.PRIOR.items()}
            prior.update(dict.fromkeys(d['current'],100))
            with self.assertRaises(ValueError):
                g.validate(second,5,prior)

    def test_every_permitted_schedule_is_compact(self):
        # Visit every distinct reachable footprint, including ties that would
        # not occur for this study's actual retention metrics or random seed.
        states={frozenset(g.CENTER_TILES)}
        for b in range(1,11):
            following=set()
            for known in states:
                for tiles in g._choices(known):
                    self.assertEqual(len(set(tiles)),12)
                    self.assertTrue(set(tiles).isdisjoint(known))
                    before={g.indices(k) for k in known}
                    for x,y in map(g.indices,tiles):
                        self.assertTrue({(x+1,y),(x-1,y),(x,y+1),(x,y-1)} & before)
                    activated=known.union(tiles)
                    xy={g.indices(k) for k in activated}
                    self.assertEqual(len(xy),16+12*b)
                    self.assertEqual(xy,{(9-y,x) for x,y in xy})
                    radius=max(max(abs(2*x-9),abs(2*y-9)) for x,y in xy)
                    inner=range((11-radius)//2,(9+radius)//2)
                    self.assertTrue({(i,j) for i in inner for j in inner}<=xy)
                    for a in set(x for x,y in xy):
                        line=[y for x,y in xy if x==a]
                        self.assertEqual(max(line)-min(line)+1,len(line))
                    if b==7:
                        self.assertEqual(xy,{(i,j) for i in range(10) for j in range(10)})
                    following.add(activated)
            self.assertTrue(following)
            states=following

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
            screen=return_panel.sample(d,r)
            self.assertEqual(len(screen),12)
            t.claim(screen,seen)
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
        self.assertEqual(len(extra),36*12)
        t.claim(extra,seen)
        self.assertEqual(len(seen),2*(2400+12800+1280+33600+480+len(extra)))
        self.assertEqual(return_learning.SPEC['screen'],return_panel.SPEC)
        self.assertEqual((rb.MAX_FRESH,rb.MAX_EXTRA),(80,88))
        self.assertEqual(return_learning.SPEC['max_flights'],117120)
