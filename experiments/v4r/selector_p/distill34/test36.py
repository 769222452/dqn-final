from bench import *
import unittest
from student34 import choice
import improve36 as E, mix36 as M, value35 as L, energy35 as Q
import test_value35 as old
from learn34 import at
import response35

class Age(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.uid,c.rows=verified('historical')
        c.aux=dict(estimator=response35.fit(('historical',)))
        c.x=E.coverage('historical')
        c.spec=dict(family='36',arms=list(E.ARMS)+list(Q.DEFAULT),
            aux=dict(forecast=c.aux['estimator'],initial=read('runs/pilot/plan.json')['aux']))
    def load(self,key):
        return unpack(self.uid,key,self.rows[key]['sha'])['decisions']
    def test_coverage(self):
        self.assertEqual(len(self.x),23)
        self.assertEqual(len({r['seed'] for r in self.x}),len(self.x))
        self.assertEqual(sum(self.rows[r['seed']+'_I']['hit'] for r in self.x),17)
        with self.assertRaises(ValueError):E.coverage('archive')
    def test_invalid(self):
        k=next(s for s,r in self.rows.items() if s.endswith('_I') and s[:-2] not in {x['seed']for x in self.x})
        p=at(self.load(k)[13])
        self.assertFalse(E.eligible(p))
        self.assertIsNone(M.fixed(p))
        for name in E.ARMS:
            with self.assertRaises(ValueError):choice(E.program(name,self.aux),[],p)
    def test_actual_box(self):
        for r in self.x[::4]:
            d=self.load(r['seed']+'_I')
            for name in E.ARMS:
                history=[];f=E.program(name,self.aux)
                for j in range(12,25):
                    p=at(d[j]);a,event=choice(f,history,p)
                    self.assertEqual(event,None if j<13 else name)
                    history.append((p,a,event))
    def test_fixed_clock(self):
        f=M.actor(dict(spec=self.spec,simple=True))
        for r in self.x[::4]:
            d=self.load(r['seed']+'_I')
            history=[]
            target=M.fixed(at(d[13])) or 'joint'
            j0=L.choice_clock(self.spec)[target]
            for j in range(12,25):
                p=at(d[j]);a,event=choice(f,history,p)
                self.assertEqual(event,target if j>=j0 else None)
                history.append((p,a,event))
    def test_no_fabricated_label(self):
        rows=[old.fake(i) for i in range(48)]
        for i,r in enumerate(rows):
            if i%2:
                del r['trials']['late']
                r['disabled']=['late']
        head=L.fit_heads(rows,dict(family='34',arms=['balance','late']))
        self.assertEqual(len(head['21']['block']['late']['idx']),24)
        vals=L.infer(rows,head)
        self.assertEqual(vals['1'][21],{})
        self.assertIn('late',vals['2'][21])
        rows[1].pop('disabled')
        with self.assertRaises(KeyError):L.fit_heads(rows,dict(family='34',arms=['balance','late']))
    def test_controls_do_not_receive_seed(self):
        for s in self.x[:3]:
            d=self.load(s['seed']+'_I')
            q=at(d[13])
            self.assertEqual(set(vars(q)),{'tick','obs','student','lower','upper'})
            self.assertTrue(E.eligible(q))
            self.assertEqual(E.eligible(q),E.eligible(at(dict(d[13],seed='unrelated',hit=1))))
if __name__=='__main__':unittest.main()
