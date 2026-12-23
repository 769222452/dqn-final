from .run import *
from .learning import features
import unittest,json
from unittest.mock import patch

def trace():
    return [[i*48,[0.,0.,0.,i/25]+[0.]*14+[1.]+[0.]*11,[.5]*6] for i in range(25)]
def toy(m,negative=False):
    keys=ids('fit')[:8]
    a={n:{k:dict(G=1. if n==m and not negative else -1. if n==m else 0.,dd=0.,dv=0.,
                 failed=False,physical=False)for k in keys}for n in NAMES}
    return a,{k:trace()for k in keys},keys,SETTINGS[0]
class Tests(unittest.TestCase):
    def test_separation(self):
        self.assertEqual(len(CASES),400)
        self.assertEqual(len(ids('repeat')),120)
        coords=lambda s:[(a['target']['range_km'],a['target']['speed_mps'])for a in PANELS[s]]
        pts=coords('repeat')
        self.assertEqual(len(set(pts)),60)
        self.assertEqual(pts[::2],pts[1::2])
        self.assertFalse(set(pts)&set(coords('fit')+coords('dev')+coords('hold')))
    def test_duration(self):
        for m,(t,n)in ACTIONS.items():
            self.assertTrue(0<=t<t+n<=1200 and n%48==0)
            self.assertEqual([weight(resolve(m),z)for z in [t-3,t,t+n-3,t+n]],[0.,.25,.25,0.])
    def test_clock(self):
        for m,(t,n) in ACTIONS.items():
            r=fit_model(*toy(m))
            self.assertEqual(predict(r,trace()),m)
            for q in (t,float(t),np.float64(t)):
                _,x,u=trace()[t//48]
                self.assertEqual(decide(r,q,x,u,None),resolve(m,[0.,0.]))
    def test_wait(self):
        m='a06';r=fit_model(*toy(m))
        _,x,u=trace()[0]
        self.assertIsNone(decide(r,0,x,u,None))
        self.assertEqual(decide(r,0,x,u,resolve('a00')),resolve('a00'))
        z=trace();z[1][1][18]=0
        self.assertEqual(predict(r,z),'base')
    def test_negative(self):
        self.assertEqual(predict(fit_model(*toy('a00',True)),trace()),'base')
    def test_isolation(self):
        args=toy('a03')
        args[0]['a03'][args[2][0]]['physical']=True
        self.assertEqual(predict(fit_model(*args),trace()),'base')
        args[2].append(ids('dev')[0])
        with self.assertRaises(ValueError):fit_model(*args)
    def test_invalid(self):
        args=toy('a00')
        del args[0]['a00'][args[2][0]]
        with self.assertRaises(ValueError):fit_model(*args)
        r=fit_model(*toy('a02'))
        del r['heads']['0']
        with self.assertRaises(KeyError):predict(r,trace())
    def test_roundtrip(self):
        self.assertEqual(SPEC,json.loads(json.dumps(SPEC,allow_nan=False)))
        self.assertEqual(TOTAL,3723)
        self.assertEqual(len(ACTIONS),22)
        r=fit_model(*toy('a01'))
        self.assertEqual(predict(json.loads(json.dumps(r)),trace()),'a01')
    def test_fit_all(self):
        ks=ids('fit');data,x,_,_=toy('a08')
        data={m:{k:dict(next(iter(v.values())),hit=m=='a08')for k in ks}for m,v in data.items()}
        r,s=fit(data,{k:trace() for k in ks})
        self.assertEqual(s['constant'],'a08')
        self.assertEqual(s['cv'][s['chosen']]['rescued'],120)
        self.assertEqual(predict(r,trace()),'a08')
def smoke(name):
    p=pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
    k=ids('fit')[0]
    if name=='old':
        c.clear();d=ca.fly(CASES[k],c.NET,p,True)
    else:
        r={'base':dict(mode='base'),'forced':options()['a02'],'learned':fit_model(*toy('a02')),
           'late':options()['a12'],'delay':fit_model(*toy('a12'))}[name]
        d=run_flight(p,r,k)
        validate(d,p,r,k)
        print(name,d['relay']['active'],d['relay']['different'],d['row']['failure_category'],d['row']['dD_km'],flush=True)
    save(ROOT.parent/'smoke'/(name+'.json.gz'),d)
if __name__=='__main__':
    if sys.argv[-1]=='smoke':
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn'))as pool:
            list(pool.map(smoke,['old','base','forced','learned','late','delay']))
        def read(x):return load(ROOT.parent/'smoke'/(x+'.json.gz'))
        for a,b in [('old','base'),('forced','learned'),('late','delay')]:equivalent(read(a),read(b))
        check_prefix(read('late'),read('base'),192)
        check(read('forced')['relay']['different']>0,'treatment')
        print('REPLAY_PASS')
    else:unittest.main()
