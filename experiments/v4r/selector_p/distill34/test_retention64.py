import unittest
import retention64 as q


class Support(unittest.TestCase):
    def test_finite_and_thresholds(self):
        for z in q.MODES:self.assertFalse(q.blocked(z,None))
        self.assertTrue(q.blocked('confidence',(.83,.072,.11,.001)))
        self.assertFalse(q.blocked('confidence',(.82,.072,.11,.001)))
        self.assertTrue(q.blocked('joint',(.5,.09,.049,.5)))
        self.assertFalse(q.blocked('joint',(.4,.09,.049,.5)))
        self.assertFalse(q.blocked('margin',(.9,.02,.021,.5)))
        self.assertTrue(q.blocked('change',(.51,.3,.4,-.008)))
        with self.assertRaises(ValueError):q.blocked('change',(.51,float('nan'),.4,-.008))

    def test_actual_label_and_unchanged(self):
        v=dict(hit=1,G=1.,margin=.06)
        t=dict(hit=0,G=.2,margin=.04,status='MEASURED',adv=.2-1.)
        z=dict(v,adv=None,status='UNCHANGED')
        r=dict(base=v,menu={12:['catch','x']},criteria={12:{'v':0.}},trials=dict(catch=z,catch_later=t,x=z))
        self.assertEqual(q.target(r,12),[1.,.06,.04,-1,.06,0])
        r['trials']['x']['margin']=.02
        with self.assertRaises(ValueError):q.target(r,12)


if __name__=='__main__':unittest.main()
