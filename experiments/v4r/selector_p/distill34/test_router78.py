from bench import *
import fit78,router78 as rt
import unittest
from replay77 import make_point
class TestRouter(unittest.TestCase):
    def test_masks(self):
        z=np.zeros((1,len(rt.ARMS)))
        q=dict(r=z+.3,pos=z+.4,neg=z,wins=z+.3,loss=z,margin=z,miss=z+.8,
            ok=np.ones_like(z,dtype=bool),strength=z+.2,delta=z+.3,cred=z+10)
        self.assertEqual(rt.choose(q,2,'selective'),['p2_ease'])
        q['r'][0,3]=.9
        self.assertEqual(rt.choose(q,2,'defer'),[None])
        self.assertEqual(rt.choose(q,7,'defer'),['p7_ease'])
        q['ok'][0,3]=False
        self.assertEqual(rt.choose(q,7,'selective'),[None])
        q['loss']=q['wins'].copy()
        self.assertEqual(rt.choose(q,3,'selective'),[None])
    def test_quarantine(self):
        x=np.zeros((30,25));y=np.zeros((30,6,6))
        y[:,:,:2]=1.;y[:,:,-1]=1.
        y[29,0,3]=1.
        model=rt.fit(x,y)
        p=rt.estimate(model,x[:1])
        self.assertEqual(rt.choose(p,2,'greedy'),[None])
        self.assertEqual(rt.choose(p,5,'greedy'),['p5_ease'])
        self.assertEqual(rt.choose(p,5,'only144'),[None])
    def test_time(self):
        points=[]
        a=[.7,.8,.9,.2,.4,.6]
        for i in range(8):
            o=[0.]*30;o[3]=i/25.;o[4]=1.5;o[12]=1.5;o[24:]=a
            points.append([o,a,a])
        f=fit78.points(points)
        self.assertEqual(set(f),set(rt.SLOTS))
        points[7][0][0]=.67
        self.assertTrue(np.array_equal(f[3],fit78.points(points)[3]))
        self.assertFalse(np.array_equal(f[7],fit78.points(points)[7]))
        with self.assertRaises(ValueError):fit78.points(points[:3])
        points[6][0][-1]=.72
        with self.assertRaises(ValueError):fit78.points(points)
    def test_no_unmeasured(self):
        good=dict(G=1,hit=1,time=1200,violation=0,margin=.5,reason='COMPLETED_HIT')
        bad=dict(good,G=-4,hit=0,time=744,violation=1,margin=-.1,reason='PHYSICAL_CONSTRAINT_VIOLATION')
        z={a:good for a in ['J',*rt.ARMS]}
        z[rt.ARMS[0]]=bad
        y=fit78.labels(z)
        self.assertEqual(y[0][:4],[-5,0,1,1])
        del z[rt.ARMS[-1]]
        with self.assertRaises(KeyError):fit78.labels(z)
    def test_multi_clock(self):
        # All options would be beneficial. Only the first selected time ever fires.
        y=np.ones((30,6,6));y[:,:,2:4]=0.
        def f(h,p):
            v=rt.feature(h,p) if p.tick in rt.SLOTS else np.zeros(25)
            model=rt.fit(np.repeat(v[None,:],30,axis=0),y)
            return rt.router({t:model for t in rt.SLOTS},'selective')(h,p)
        h=[];flag=[]
        for i in range(12):
            o=[0.]*30;o[3]=i/25.;o[4]=.8;o[12]=1.6;o[24:]=[.7]*6
            p=make_point(i,o,[.7]*6)
            r=f(h,p)
            if r:
                flag.append(i);h.append((p,*r))
            else:h.append((p,p.student,None))
        self.assertEqual(flag,[2,3])
    def test_tile_split(self):
        a=[dict(tile=str(i%12)) for i in range(96)]
        f=fit78.fold_ids(a)
        self.assertEqual(len(set(f)),5)
        for i in range(12):self.assertEqual(len(set(f[i::12])),1)
