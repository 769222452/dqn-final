from bench import *
import unittest
import sparse39 as s
from types import SimpleNamespace
from unittest.mock import patch

def cases(n=20,fault=False):
    out=[]
    for i in range(n):
        # Most opportunities are at the later decision, but 1/4 need
        # intervention now. Two original successes cannot be touched.
        adopt=i>=2 and i%4==0
        original=i<2
        def base(hit):
            return dict(G=float(hit),hit=int(hit),violation=0,time=1200,reason='END')
        b=base(original)
        def trial(gain):
            v=base(gain)
            if fault and i==8 and gain:v['violation']=1
            return dict(**v,status='MEASURED',adv=v['G']-b['G'])
        ctx=dict(v=-27. if adopt else 34.,a=.49 if adopt else .55,k=5.,d=4.,r=.91,next=5.)
        out.append(dict(seed=str(i),tile=str(i%7),base=b,menu={12:['catch'],17:['trim']},
           trials={'catch':trial(adopt),'trim':trial(not adopt)},criteria={12:ctx,17:dict(ctx,a=1.2)}))
    return out

class TestSparse(unittest.TestCase):
    def test_exact_schedule(self):
        r=cases()
        learned,t=s.fit(r);model=dict(rules=[learned],votes=1)
        self.assertTrue(all(y['loss']==0 and y['harm']==0 for y in t))
        self.assertTrue(all(x['objective']<y['objective'] for x,y in zip(t,t[1:])))
        self.assertEqual(set(learned),{'12','17'})
        arms=[s.predict(model,v) for v in r]
        self.assertEqual(arms[8],'catch')
        self.assertEqual(arms[10],'trim')
        self.assertEqual(sum(s.outcome(v,a)['hit']for v,a in zip(r,arms)),len(r))
    def test_danger(self):
        r=cases(fault=True)
        learned,t=s.fit(r)
        self.assertNotIn('12',learned)
    def test_reject(self):
        r=cases()[5]
        r['trials']['trim'].update(reason='EXECUTION_REJECTED')
        self.assertEqual(s.delta(r,'trim')[2],1)
        r['trials']['trim'].update(reason='CERTIFICATION_REJECTED')
        self.assertEqual(s.delta(r,'trim')[2],1)
    def test_not_observed(self):
        r=cases()[0];z=r['trials']['trim']
        z.update(status='UNCHANGED',adv=None)
        self.assertIs(s.outcome(r,'trim'),r['base'])
        z.update(status='NOT_REACHED')
        with self.assertRaises(Exception):s.outcome(r,'trim')
        z.update(status='MEASURED',adv=4.)
        with self.assertRaises(Exception):s.outcome(r,'trim')
    def test_retain(self):
        r=cases()
        for x in r:
            x['criteria'][12]=dict(r[4]['criteria'][12])
        self.assertNotIn('12',s.fit(r)[0])
    def test_no_teacher(self):
        r=cases()
        a=s.fit(r)
        for z in r:z['teacher']=object()
        self.assertEqual(s.fit(r),a)
    def test_impossible_vote(self):
        r=cases()[4]
        m=dict(rules=[s.fixed()]*2+[{}]*3,votes=3)
        self.assertIsNone(s.predict(m,r))
        m['rules'][2]=s.fixed()
        self.assertEqual(s.predict(m,r),'catch')
        r['menu'][12]=[]
        self.assertEqual(s.predict(m,r),'trim')
    def test_observability(self):
        p=SimpleNamespace(tick=12);history=[(object(),None,None)]
        m=dict(rules=[s.fixed()],votes=1,spec=dict(coast=dict(coef=[0])))
        test=cases()[4]
        with patch.object(s.bank,'clock',return_value={'catch':12}),patch.object(
              s.bank,'enabled',return_value=True),patch.object(s.bank,'program_table',return_value={
              'catch':lambda h,q:([1,2,3],'catch')}),patch.object(s,'point',return_value=test['criteria'][12]):
            run=s.actor(m)
            self.assertEqual(run(history,p),([1,2,3],'catch'))
            history.append((p,None,'catch'))
            p=SimpleNamespace(tick=17)
            self.assertEqual(run(history,p),([1,2,3],'catch'))
    def test_tie_endpoints(self):
        fixed=s.fixed()
        row=cases()[4]['criteria'][12]
        self.assertFalse(s.applies(dict(row,v=0.),fixed['12']['limits']))
        self.assertTrue(s.applies(dict(row,r=.90,k=-13.),fixed['15']['limits']))
        self.assertFalse(s.applies(dict(row,k=-12.),fixed['15']['limits']))
        self.assertFalse(s.applies(dict(row,k=-1.5,a=1.20),fixed['17']['limits']))
        self.assertTrue(s.applies(dict(row,k=-1.5,a=1.201),fixed['17']['limits']))
    def test_limited_support(self):
        x=cases()
        for r in x:r['tile']='same'
        self.assertEqual(s.fit(x),({},[]))
if __name__=='__main__':unittest.main()
