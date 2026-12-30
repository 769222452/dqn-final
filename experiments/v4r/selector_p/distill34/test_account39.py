from bench import *
import unittest
import account39 as a

def examples():
    rows=[]
    for i,k in enumerate(('x1y8','x10y1','x3y3','x3y4','x3y5','x0y7','x9y1','x5y4')):
        if k not in a.design()[0]:k=next(iter(a.design()[0]))
        def case(bit):
            return dict(hit=bit,G=1. if bit else -1.,d=1. if bit else -6.,v=0.,time=1200.,reason='END',
               margin=.3,violation=0,switch=4)
        o,t,j=i//4,(i//2)%2,i%2
        rows.append(dict(seed=str(1000+i),tile=k,I=case(o),T=case(t),J=case(j),direction='d',
                pair=str(o)+str(t),cause='hit' if o else 'short'))
    return rows

class Reports(unittest.TestCase):
    def test_manifest(self):
        z=a.verify_inputs()
        self.assertEqual((sum(r['n']for r in z),len(z)),(3639,8))
    def test_two_standards(self):
        z=[dict(tile='a',I=dict(hit=0),T=dict(hit=1),J=dict(hit=1)),
           dict(tile='b',I=dict(hit=1),T=dict(hit=0),J=dict(hit=1))]
        self.assertEqual(a.standardize(z,{'a':1,'b':3}),dict(I=.75,T=.25,J=1.))
        with self.assertRaises(ValueError):a.standardize(z,{'a':1})
    def test_by_both_outcomes(self):
        st=a.strata(examples())[0]
        self.assertEqual((st['union_size'],st['union_retained'],st['teacher_only_recovered'],st['shared_loss']),(6,3,1,1))
    def test_cost(self):
        z=examples()[:1]
        r=dict(seed=z[0]['seed'],tile=z[0]['tile'],I_wall=2,T_wall=3,J_wall=2.5,I_high=.05,T_high=1,J_high=.07,extra_s=.02)
        v=a.timings([r],z)
        self.assertEqual(v[5]['mean'],.07)
        with self.assertRaises(ValueError):a.timings([dict(r,extra_s=.11)],z)
        with self.assertRaises(ValueError):a.timings([dict(r,I_high='nan')],z)
    def test_no_cherry_pick(self):
        with self.assertRaises(ValueError):a.ablation(['a','b'],'confirm')
if __name__=='__main__':unittest.main()
