from bench import *
from student34 import Observation,choice
import moments79 as m,deploy79
import unittest
from unittest.mock import patch

def point(t,speed,w=.2):
    o=[0.]*30
    o[0]=-1.;o[1]=(speed-2400.)/800.;o[3]=t*48/1200.
    o[4]=1.93;o[12]=1.4;o[7]=-1.3
    return Observation(t,tuple(o),(.66,.6,.6,w,.2,.6),(.58,.52,.3,max(0.,w-.10),0.,.3),
         (.74,.68,.9,min(1.,w+.10),.45,.9))
class TestMoment(unittest.TestCase):
    def test_consistency(self):
        p=point(4,2175);r=point(2,2267)
        z=m.indicator(p,r)
        t=1200.-192.;f=1.+30000./6371000.
        self.assertAlmostEqual(z.late,2.*(1.93e6*f/t-1400.)/t)
        v=2175.-92.;remaining=1930.-(2175.+v)*48./1000./f
        self.assertAlmostEqual(z.future,(v+1400.)*(t-96.)/(2000.*f)-remaining)
        with self.assertRaises(ValueError):m.indicator(p,point(1,2150))
    def test_quarantine(self):
        with self.assertRaises(ValueError):m.setup(.4,.5,blocked=[])
        with self.assertRaises(ValueError):m.setup(.4,.5,when=(2,3))
        with self.assertRaises(ValueError):m.setup(.4,.5,when=(7,7))
        with self.assertRaises(ValueError):m.setup(.5,.4)
        with self.assertRaises(ValueError):m.setup(.4,.5,directions=['bad'])
    def test_gate(self):
        a=m.Indicator(28.,12.,.7,18.,.05,1.,.6)
        b=a._replace(future=3.)
        self.assertEqual(m.regime(a,b,1,.4,.5),'release')
        self.assertIsNone(m.regime(a,b,2,.4,.5))
        self.assertIsNone(m.regime(a,b._replace(K=11.),1,.4,.5))
        self.assertIsNone(m.regime(a._replace(future=19.),b,1,.4,.5))
        c=a._replace(K=120.,future=74.,late=.46)
        self.assertEqual(m.regime(c,c,2,.4,.5),'burden')
        self.assertIsNone(m.regime(c,c,0,.4,.5))
        self.assertIsNone(m.regime(c,c._replace(late=.32),2,.4,.5))
    def test_no_unsafe_arm(self):
        h=[(q,q.student,None)for q in (point(i,2400.-60*i)for i in range(5))]
        p=point(5,2150.)
        with patch.object(m,'regime',return_value='release'):
            self.assertIsNone(m.propose(h,p,m.setup(.4,.5)))
            self.assertEqual(m.propose(h,point(5,2150.,.05),m.setup(.4,.5)),'p5_up')
    def test_once_and_release(self):
        c=m.setup(.4,.5)
        ctrl=m.router(c)
        h=[]
        for i in range(10):
            p=point(i,2400.-42*i)
            with patch.object(m,'regime',return_value='burden'):
                y=ctrl(h,p)
            if i in (3,4):
                self.assertEqual(y[1],'p76/p3_down')
                self.assertAlmostEqual(y[0][0],.60)
                self.assertEqual(y[0][1:],p.student[1:])
            else:self.assertIsNone(y)
            h.append((p,*(y or (p.student,None))))
    def test_no_early_without_conditions(self):
        c=deploy79.config(m.setup(.4,.5),gate='none',late='off')
        parent=read(D/'freeze/confirm.json')['policy']
        actor=deploy79.actor(lambda h,p:(p.student,None),parent,c)
        h=[]
        for i in range(25):
            p=point(i,2400.-40*i)
            with patch.object(m,'regime',return_value=None):
                out=choice(actor,h,p)
            self.assertEqual(out,(p.student,None))
            h.append((p,*out))
if __name__=='__main__':unittest.main()
