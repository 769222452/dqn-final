import unittest
import support67 as q

def row(s,hit,b,n=0):
    f=lambda x:dict(hit=x,G=float(x),time=1200,reason='END',violation=0)
    return dict(seed=s,tile=s%3,I=f(n),timing=f(hit),physical=f(b),key=(12,'a','wait'))


class Study(unittest.TestCase):
    def test_no_lookahead(self):
        self.assertIsNone(q.front(None,None))
        self.assertIsNone(q.front((12,'x'),(12,'x')))
        for a in (None,(15,'x'),(18,'b')):
            self.assertEqual(q.front((12,'a'),a),(12,'a','wait'))
            self.assertEqual(q.front(a,(12,'a')),(12,'wait','a'))
        self.assertEqual(q.front((12,'x'),(12,'y')),(12,'x','y'))

    def test_no_leaks(self):
        x=[row(i,1,0) for i in range(10)]
        with self.assertRaises(ValueError):q.evidence(x,{2})
        with self.assertRaises(ValueError):q.evidence(x+x[:1],{5})
        t=q.evidence(x,{4})
        self.assertEqual(q.choose((12,'a','wait'),'matched',t),'timing')
        self.assertEqual(q.choose((12,'a','y'),'matched',t),'physical')
        self.assertEqual(q.choose((12,'a','y'),'positive',t),'timing')
        self.assertEqual(q.choose((12,'a','y'),'volume',{}),'physical')
        self.assertEqual(q.choose(None,'positive',t),'physical')

    def test_no_gain_without_support(self):
        x=[row(i,1,0)for i in range(10)]
        self.assertTrue(q.assess(x)['positive'])
        self.assertFalse(q.assess(x[:-1])['enough'])
        self.assertFalse(q.assess([dict(y,tile=1)for y in x])['enough'])
        self.assertFalse(q.assess(x+[row(14,0,1,1)])['positive'])
        self.assertFalse(q.assess([row(i,0,0)for i in range(10)])['positive'])
        for change in (dict(violation=1),dict(time=800),dict(reason='CERTIFICATION_REJECTED'),dict(G=-50)):
            values=[dict(y,timing=dict(y['timing'],**change))if i==0 else y for i,y in enumerate(x)]
            self.assertFalse(q.assess(values)['positive'])

    def test_gate(self):
        x=dict(hit=10,mean_G=.4,miss_I=1,miss_T=2,new_bad_I=0,new_bad_j=0,new_bad_p=0)
        self.assertFalse(q.eligible(x,x,x))
        self.assertTrue(q.eligible(dict(x,miss_I=0),x,x))
        for y in [dict(new_bad_I=1),dict(new_bad_p=1),dict(miss_T=3),dict(mean_G=.39)]:
            self.assertFalse(q.eligible(dict(x,hit=11,**y),x,x))

    def test_unknown_choice(self):
        with self.assertRaises(ValueError):q.choose(None,'bad',{})
        self.assertEqual(q.choose(None,'I',{}),'I')

if __name__=='__main__':unittest.main()
