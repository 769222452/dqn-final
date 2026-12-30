from bench import *
import unittest
import value35 as L
import select35 as S
import evaluate34
from copy import deepcopy
from student34 import choice

def fake(i):
    tile='test'+str(i%15)
    v=float(1-2*(i%2))
    y=np.zeros(35);y[0]=v;y[4]=(i%15)/20.
    b=dict(seed=str(i),tile=tile,G=-.6,hit=0,time=1200.,d=-9.,v=-22.,violation=0)
    def val(flag):
        return dict(**dict(b,G=1. if flag else -.4,hit=int(flag),d=-.1 if flag else -8.),
             adv=(1. if flag else -.4)-b['G'],status='MEASURED')
    return dict(seed=str(i),tile=tile,group='synthetic',x={17:y,21:y},base=b,teacher=dict(b,hit=int(v>0)),
                trials={'balance':val(v<0),'late':val(v>0)})

class Stages(unittest.TestCase):
    def setUp(self):
        self.spec=dict(arms=['balance','late'],family='34')
        self.rows=[fake(i)for i in range(90)]
    def test_no_exposure(self):
        r=self.rows[0];r['trials']['balance']['status']='NOT_REACHED'
        with self.assertRaises(ValueError):L.score_outcomes(r,'balance',None)
    def test_strict_future_continuation(self):
        r=self.rows[0]
        y=L.score_outcomes(r,'balance',None)
        z=L.score_outcomes(r,'balance','late')
        self.assertAlmostEqual(y[0],.2)
        self.assertAlmostEqual(z[0],-1.4)
        self.assertEqual(y[2:],z[2:])
        self.assertEqual(y[1]-z[1],1.)
    def test_second_stage(self):
        s=L.settings()['reward']
        h,w=L.improve(self.rows,self.spec,s)
        self.assertTrue(all(w[(x['seed'],21)] is None for x in self.rows))
        self.assertTrue(all(w[(x['seed'],17)]=='late' for x in self.rows[::2]))
        d=L.infer(self.rows,h)
        self.assertEqual(L.first(d['0'],s),'late')
        self.assertEqual(L.first(d['1'],s),'balance')
    def test_unrelated_metadata(self):
        h=L.fit_heads(self.rows,self.spec)
        x=self.rows[0]
        b=L.infer([x],h)
        x['teacher']['hit']=0;x['trials']={};x['base']=None
        a=L.infer([x],h)
        for t in b['0']:
            for key in b['0'][t]:
                self.assertTrue(np.array_equal(a['0'][t][key][0],b['0'][t][key][0]))
    def test_split(self):
        for fold,tr,te in L.folds(self.rows):
            self.assertFalse(set(r['tile']for r in tr)&set(r['tile']for r in te))
    def test_single_commit(self):
        uid,rs=verified('smoke');ir=next(r for r in rs.values()if r['method']=='I')
        z=unpack(uid,ir['key'],ir['sha'])
        aux=read('runs/pilot/plan.json')['aux']
        spec=dict(self.spec,aux=aux)
        model=dict(spec=spec,constant='balance')
        policy=L.actor(model)
        history=[]
        for j in range(1,25):
            p=L.at(z['decisions'][j])
            a,evt=choice(policy,history,p)
            self.assertEqual(evt,None if j<17 else 'balance')
            history.append((p,a,evt))
    def test_confirmation(self):
        b=evaluate34.codebook(L.SOURCES)
        self.assertEqual(b,evaluate34.codebook(b))
        self.assertTrue({'response35','student34','compare34','value35'}<=set(b))
        for wrong in ('../value35','os','path34.py','__init__',''):
            with self.assertRaises(ValueError):evaluate34.codebook([wrong])
        for k in ('archive','confirm','focus_confirm'):
            with self.assertRaises(ValueError):evaluate34.eval_name('tune',k)
        self.assertEqual(evaluate34.eval_name('confirm','confirm'),'eval_confirm_confirm')
    def test_cv(self):
        z=S.cv(self.spec,self.rows)
        self.assertEqual(len(z),len(self.rows)*(len(self.spec['arms'])+2*len(L.settings())))
        self.assertEqual({r['n']for r in S.summarize(z)},{90})
if __name__=='__main__':unittest.main()
