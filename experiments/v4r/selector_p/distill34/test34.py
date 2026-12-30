"""Offline invariants. Does not evaluate any independent case."""
from bench import *
import unittest
import inspect
from copy import deepcopy
import population,compare34 as c
import options34 as opts
import response34 as res
from student34 import no_change,Observation,choice,first_change,identical

class Study(unittest.TestCase):
    def setUp(self):
        self.uid,self.r=verified('smoke')
        self.u=unpack(self.uid,next(k for k in self.r if k.endswith('_I')),next(a['sha'] for k,a in self.r.items() if k.endswith('_I')))
        self.aux=None
    def point(self,j):
        q=self.u['decisions'][j]
        lo,hi=np.array([.3,.3,.3,0.,0.,0.]),np.array([.95,.95,.95,1.,1.,1.])
        if j:
            v=np.asarray(q['prev'])
            step=np.asarray([.08,.08,.30,.10,.25,.30])
            lo=np.maximum(lo,v-step);hi=np.minimum(hi,v+step)
        return Observation(j,tuple(q['obs']),tuple(q['action']),tuple(lo),tuple(hi))
    def test_no_leakage(self):
        rows=sum([population.cases(k)for k in population.LEARN+population.DEVELOP+population.TEST],[])
        self.assertEqual(len(rows),len({x['seed'] for x in rows}))
        self.assertEqual(len(rows),len({(x['target_range_km'],x['target_speed_mps'])for x in rows}))
        for x in rows: normalized(x)
        self.assertEqual(len(set(x['tile'] for x in population.cases('confirm'))),136)
        self.assertEqual(set(Counter(x['tile'] for x in population.cases('confirm')).values()),{8})
    def test_selection_does_not_mask_losses(self):
        z=population.old()
        ids={r['seed'] for r in z if r['T_hit']+r['S_hit']=='01'}
        self.assertEqual(ids,{r['seed'] for r in population.cases('archive') if r['source']=='old_10'})
        self.assertEqual(len(ids),463)
        oldT={r['seed'] for r in z if r['T_hit']+r['S_hit']=='10'}
        self.assertEqual(sum(r['seed'] in oldT for r in population.cases('archive')),364)
        self.assertTrue(oldT.issubset({r['seed'] for k in ('historical','rescue_fit','archive') for r in population.cases(k)}))
    def test_never_fit_dev(self):
        for k in population.DEVELOP+population.TEST:
            with self.assertRaisesRegex(ValueError,'forbidden'):res.fit([k])
    def test_label_eligibility(self):
        a=first_change(self.u,self.u)
        self.assertIsNone(a['adv'])
        self.assertIsNone(a['plan_s'])
        bad=deepcopy(self.u)
        bad['data']['steps'][1][2]+=1e-9
        with self.assertRaises(ValueError):identical(self.u,bad)
    def test_changed_prefix(self):
        z=deepcopy(self.u)
        z['decisions'][8]['action'][3]+=.05
        z['decisions'][8]['state_sha256']='bad'
        with self.assertRaises(ValueError):first_change(self.u,z)
    def test_cache_identity(self):
        k=next(iter(self.r))
        with self.assertRaises(ValueError):unpack(self.uid,k,'0'*64)
    def test_causal_inputs(self):
        self.assertEqual(set(Observation.__dataclass_fields__),{'tick','obs','student','lower','upper'})
        for j in range(25):
            p=self.point(j)
            a,b=choice(no_change,[],p)
            self.assertEqual(a,p.student)
            self.assertIsNone(b)
    def test_illegal_update(self):
        p=self.point(12)
        for value in ([float('nan')]*6,[1.]*6,[],[-2.]*6):
            with self.assertRaises(ValueError):choice(lambda h,z:(value,'bad'),[],p)
        with self.assertRaisesRegex(ValueError,'opening'):choice(lambda h,z:(p.lower,'bad'),[],self.point(0))
        with self.assertRaisesRegex(ValueError,'unattributed'):choice(lambda h,z:(p.lower,None),[],p)
    def test_legal_exploration(self):
        X,y,i,w=zip(*res.step_pairs(self.u))
        beta=res.train(np.asarray(X),np.asarray(y))
        aux=dict(beta=beta.tolist(),per_level=[None]*6,sha=res.sha_self())
        for k in opts.DEFAULT+opts.TEST_ONLY:
            policy=opts.fixed(k,aux)
            for j in range(25):
                p=self.point(j)
                a,evt=choice(policy,[],p)
                if j<opts.PROGRAMS[k][0]:
                    self.assertEqual(p.student,a);self.assertIsNone(evt)
                for t,l,h in zip(a,p.lower,p.upper):self.assertTrue(l<=t<=h)
    def test_bad_training_record(self):
        z=deepcopy(self.u)
        z['data']['row']['hit']=False
        with self.assertRaisesRegex(ValueError,'hit drift'):row(z)
        z['data']['row']['dD_km']=float('nan')
        with self.assertRaisesRegex(ValueError,'invalid value'):row(z)
    def test_overlap_and_pairing(self):
        r=row(self.u)
        def result(a):
            return dict(r,hit=int(a),G=float(a))
        pairs=[dict(seed=str(j),tile='x',pair=k,I=result(k[0]=='1'),T=result(k[1]=='1'),J=result(on))
               for j,(k,on) in enumerate([('11',0),('00',1),('01',1),('10',1)])]
        m=c.metrics(pairs)
        self.assertEqual((m['gain_I'],m['loss_I'],m['lost_union'],m['rescued_both_miss']),(2,1,1,1))
        self.assertEqual(c.difference(pairs,'J','T')['net'],1)
        with self.assertRaises(ValueError):c.metrics(pairs+pairs[:1])
    def test_identical_statistics(self):
        r=row(self.u)
        z=[dict(seed='a',tile='x',I=r,T=r)]
        a=c.difference(z,'I','T')
        self.assertEqual((a['paired_p'],a['paired_ci']),(1.,[0.,0.]))
    def test_bucket_precedence(self):
        a=dict(hit=0,d=-12.,v=44.,time=1200.,violation=0)
        self.assertEqual(c.kind(a),'short')
        self.assertEqual(c.kind(dict(a,time=650.)),'early_or_unsafe')
        self.assertEqual(c.kind(dict(a,d=2.)),'fast')
        self.assertEqual(c.kind(dict(a,d=-1.,v=-28.)),'slow')
    def test_immutable_storage(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=D)as td:
            p=Path(td)/'test.json'
            save(p,dict(test=4));save(p,dict(test=4))
            with self.assertRaises(ValueError):save(p,dict(test=2))

if __name__=='__main__':unittest.main()
