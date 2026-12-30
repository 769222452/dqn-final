import unittest
from unittest.mock import patch
import weights60 as w
from weights60 import np


class FrozenEvidence(unittest.TestCase):
    def setUp(self):
        self.y=np.arange(130,dtype=float).reshape(10,13)/20
        self.g=np.eye(10)
        self.ix=list(range(10))
        alpha=self.y/1.28
        alpha[:,7:10]=0.
        self.a=dict(index=np.array(self.ix),alpha=alpha,neighbors=self.y[:,:7].copy())

    def verify(self):
        return w.verify_arm(self.a,self.ix,self.y,self.g)

    def test_good_equations(self):
        self.assertLess(self.verify(),1.e-10)

    def test_wrong_alpha_or_teacher_auxiliary(self):
        for k in (0,8):
            val=self.a['alpha'][2,k]
            self.a['alpha'][2,k]=val+.002
            with self.assertRaises(ValueError):self.verify()
            self.a['alpha'][2,k]=val

    def test_bad_indices_or_neighbors(self):
        self.ix[0]=1
        with self.assertRaises(ValueError):self.verify()
        self.ix[0]=0
        self.a['neighbors'][0,2]=np.inf
        with self.assertRaises(ValueError):self.verify()

    def test_conditional_delay_uses_its_own_label(self):
        r=dict(seed='x',tile='a',base=dict(G=.1,hit=0),teacher=dict(hit=1),criteria={12:{'v':1.}},
               trials={'catch':dict(status='MEASURED',G=.5,hit=0,adv=.5-.1),
                       'catch_later':dict(status='MEASURED',G=1.,hit=1,adv=1.-.1)})
        c={'x':dict(arm='catch_later',J='1',adv='0.9')}
        with patch.object(w.bridge,'offline',return_value='catch'):
            got=w.dispatch([r],{},0.,c)
            self.assertEqual((got[0]['gain'],got[0]['delta']),(1,.5))
            c['x']['adv']='0.4'
            with self.assertRaises(ValueError):w.dispatch([r],{},0.,c)

    def test_unchanged_is_not_a_zero_label(self):
        r=dict(seed='x',base=dict(G=1.,hit=1))
        c={'x':dict(arm='I',J='1',adv='')}
        with patch.object(w.bridge,'offline',return_value=None):
            self.assertEqual(w.dispatch([r],{},0.,c),[])
            c['x']['adv']='0'
            with self.assertRaises(ValueError):w.dispatch([r],{},0.,c)


if __name__=='__main__':unittest.main()
