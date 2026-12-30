from bench import *
from student34 import Observation,choice
import unittest
import feedback77 as f,terminal77 as z,pulse76

def point(i=23,v=1420.,vf=1300.,k=0.,old=.4):
    o=[0.]*30
    t=1200-48*i
    o[0]=-1.5;o[1]=(v-2400.)/800.;o[3]=48*i/1200.
    o[12]=vf/1000.;o[4]=(.5*t*(v+vf)/(1+25000/6371000)/1000.-k)/1000.
    return Observation(i,tuple(o),(.7,.8,.8,.1,.2,old),
      (.6,.72,.5,.0,.0,max(0.,old-.3)),(.8,.88,.95,.2,.45,min(1.,old+.3)))

class TestSlew(unittest.TestCase):
    def test_ties(self):
        for i in range(5):
            for v in (i*.2+.1,i*.2+.1+1e-13):
                self.assertEqual(z.tier(v),i)
            self.assertEqual(z.tier(i*.2+.1+2e-12),i+1)
        for x in [-1.,1.1,float('nan')]:
            with self.assertRaises(ValueError):z.tier(x)
    def test_reach(self):
        self.assertEqual(list(z.reach(.0,1)),[0,1])
        self.assertEqual(list(z.reach(.2,1)),[0,1,2])
        self.assertEqual(list(z.reach(.299,1)),[0,1,2,3])
        self.assertEqual(list(z.reach(.2,3)),list(range(6)))
        with self.assertRaises(ValueError):z.reach(0.,4)
    def test_span_contains_enumerated(self):
        rng=np.random.default_rng(43)
        drops=[26.,37.,52.,66.,68.,88.]
        for i in range(21,25):
            p=point(i)
            for _ in range(80):
                w=float(rng.random())
                low,high=z.residual(p,w,drops)
                n=25-i
                loss=[]
                for k in range(n):
                    if k:w=float(np.clip(w+rng.uniform(-.3,.3),0.,1.))
                    loss.append(drops[z.tier(w)])
                v=1420.;d=0.
                for x in loss:
                    d+=(v-.5*x)*48./(1+25000/6371000)/1000.
                    v-=x
                truth=[d-p.obs[4]*1000.,v-1300.]
                self.assertTrue(all(a-1e-9<=b<=c+1e-9 for a,b,c in zip(low,truth,high)))
    def test_no_action_if_inside(self):
        p=point()
        w=p.student
        drops=[26.,37.,52.,66.,68.,88.]
        self.assertEqual(z.repair(p,w,drops),w)
        y=w[:-1]+(.2,)
        self.assertEqual(z.repair(p,y,drops),w)
        bad=point(k=-40)
        self.assertEqual(z.repair(bad,y,drops),y)
        # 52 + 26 removes at least 78 m/s. A 50 m/s demand is 28 m/s short.
        slow=point(v=1350.,vf=1300.,old=.2)
        self.assertEqual(z.repair(slow,slow.student[:-1]+(.4,),drops)[-1],.2)
    def test_keep_old(self):
        m=pulse76.verify_parent(read(D/'freeze/confirm.json'))
        j=lambda h,p: (p.student,None)
        for tick in (0,1,17,18,19,20):
            p=point(tick)
            self.assertEqual(f.actor(j,m,'box',True)((),p),j((),p))
    def test_marker(self):
        p=point()
        h=((p,p.student,'pace'),(p,p.student,f.MARK),(p,p.student,f.ABSTAIN),
           (p,p.student,'p76/3/ease'),(p,p.student,f.SHIELD))
        self.assertEqual([q[2]for q in f.original(h)],['pace',None,None,None,None])
        self.assertEqual([(p,a)for p,a,_ in h],[(p,a)for p,a,_ in f.original(h)])
    def test_abstention(self):
        p=point(13)
        self.assertFalse(f.at_risk('catch',p,None))
        with self.assertRaises(ValueError):f.at_risk('coast',point(12),None)
