from bench import *
from types import SimpleNamespace
from unittest.mock import patch
import unittest, prelude39 as pre, advance39 as lead
import test_sparse39 as fixture
import student34

def panel(n=30):
    rows=fixture.cases(n)
    for q in rows:
        i=int(q['seed']);q['lead']=dict(a=.45 if i%2 else .535,v=0.,d=5.)
        for a in lead.ARMS:
            r=dict(q['base'])
            r.update(status='MEASURED',adv=0.)
            if a=='lead_high' and i%2 and r['hit']==0:r.update(G=1.,adv=1.,hit=1)
            if a=='lead_medium' and (i%2==0 or i==1):r.update(G=1.,adv=1.-q['base']['G'],hit=1)
            q['trials'][a]=r
    return rows,{q['seed']:None for q in rows}

class TestEarly(unittest.TestCase):
    def test_agreement(self):
        rows,wait=panel();z,t=pre.fit_rules(rows,wait)
        self.assertEqual(len(z['keep']),1)
        self.assertEqual(len(z['protect']),2)
        self.assertTrue(all(pre.sp.outcome(q,pre.apply_rules(z['protect'],q['lead']))['hit']for q in rows))
        self.assertIsNone(pre.apply_rules(z['protect'],None))
    def test_never_takes_unlabelled(self):
        rows,wait=panel()
        for q in rows:q['lead']=None
        self.assertTrue(all(not z for z in pre.fit_rules(rows,wait)[0].values()))
        rows[7]['lead']=dict(a=.45,v=-1.,d=0.)
        rows[7]['trials']['lead_high']['status']='NOT_REACHED'
        with self.assertRaises(ValueError):pre.fit_rules(rows,wait)
    def test_wait_opportunity(self):
        rows,wait=panel()
        for q in rows:
            r=dict(q['base'])
            r.update(G=1.,adv=1.-r['G'],status='MEASURED',hit=1)
            q['trials']['trim']=r;wait[q['seed']]='trim'
        z,t=pre.fit_rules(rows,wait)
        for k in ('protect','keep','adaptive'):self.assertEqual(z[k],[])
    def test_exclude_risk(self):
        rows,wait=panel()
        for q in rows:
            for a in lead.ARMS:q['trials'][a]['violation']=1
        z,t=pre.fit_rules(rows,wait)
        for k in ('protect','keep','adaptive'):self.assertEqual(z[k],[])
    def test_only_uses_now(self):
        m=dict(base='forecast',fallback={},rules=[dict(arm='lead_high',limits={'a_lt':.5})],spec=dict(ramp={},coast=dict(coef=[1.])))
        high=lambda h,x:([1.],'lead_high')
        old=lambda h,x:([2.],None)
        with patch.object(lead,'eligible',return_value=True),patch.object(pre.sp,'point',return_value=dict(a=.43)),patch.object(
                lead,'program',return_value=high),patch.object(pre.sp,'actor',return_value=old):
            fn=pre.actor(m)
            h=[(None,[],None)]*9
            p=SimpleNamespace(tick=9)
            self.assertEqual(fn(h,p),([1.],'lead_high'))
            p.tick=10
            self.assertEqual(fn(h+[(p,[],'lead_high')],p),([1.],'lead_high'))
            self.assertEqual(fn(h+[(p,[],None)],p),([2.],None))
    def test_continuation_exact(self):
        aux=lead.improve37.material()
        c=lead.improve37.program('catch',aux)
        uid,rs=verified('ramp_historical')
        key=sorted(rs)[0]
        q=unpack(uid,key,rs[key]['sha'])
        for a in lead.ARMS:
            w=lead.program(a,aux)
            for d in q['decisions'][12:]:
                p=lead.at(d)
                self.assertEqual(w([],p)[0],c([],p)[0])
    def test_dispatch(self):
        p=lead.design('historical')
        self.assertEqual(p,json.loads(enc(p)))
        self.assertEqual(12,len(p['tasks']))
        x=p['tasks'][0]
        states=lead.branch34.fetch_student('historical',x)['decisions']
        for a in lead.ARMS:
            w=lead.program(a,p['aux'])
            for d in states[1:]:
                t=lead.at(d);v,k=student34.choice(w,[],t)
                if t.tick<9:self.assertIsNone(k)
                else:self.assertEqual(k,a)
                if t.tick<lead.SCHEDULE[a][0]:self.assertEqual(v,t.student)
    def test_eligible(self):
        p=SimpleNamespace(tick=lead.START,obs=None)
        with patch.object(lead,'variables',return_value=(0.,.60,1.)):self.assertTrue(lead.eligible(p))
        with patch.object(lead,'variables',return_value=(0.,.60001,1.)):self.assertFalse(lead.eligible(p))
        p.tick=11
        with self.assertRaises(ValueError):lead.eligible(p)
    def test_rules_no_teacher(self):
        rows,w=panel()
        a=pre.fit_rules(rows,w)
        for x in rows:x['teacher']=object()
        self.assertEqual(pre.fit_rules(rows,w),a)

if __name__=='__main__':unittest.main()
