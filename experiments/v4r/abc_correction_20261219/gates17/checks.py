from .policy import *
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import unittest,sys

def smoke(mode):
    k=ids('fit')[0]
    p=pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
    d=run_flight(p,mode,k)
    validate(d,p,mode,k)
    if mode in ('zero','legacy'):
        key='a04' if mode=='zero' else 'final'
        first=old.ROOT/'flights'/key/f'{k}.json.gz'
        orig=load(first)['data']
        if d['requests']!=orig['requests']:
            print(mode,'platform differs',flush=True)
            ref=old.run_flight(p,dict(mode='forced',name='a04') if mode=='zero' else model()['legacy'],k)
            equivalent(d,ref)
        else:equivalent(d,orig)
    g=d['gate']
    print(mode,g['changes'],g['toggles'],len(g['decisions']),d['row']['failure_category'],d['row']['dD_km'],flush=True)
    save(ROOT.parent/'smoke'/(mode+'.json.gz'),d)

class Checks(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(len(SEVEN),7);self.assertEqual(len(DENSE),25)
        self.assertTrue(set(SEVEN)<set(DENSE))
        for t in DENSE:
            x=np.zeros(30);x[3]=t/1200.;x[18]=1
            for m in ('seven','dense'):
                act,q=next_state(m,t,x,[.5]*6,None)
                self.assertEqual(q is not None,t in (DENSE if m=='dense' else SEVEN))
                self.assertIsNone(next_state(m,t,[0.]*30,[.5]*6,None)[1])
    def test_panels(self):
        self.assertEqual(len(CASES),360)
        self.assertFalse(set(ids('fresh'))&set(old.CASES))
        q=[(x['target']['range_km'],x['target']['speed_mps'])for x in PANELS['fresh']]
        self.assertEqual(q[::2],q[1::2]);self.assertEqual(len(set(q)),60)
        self.assertFalse(set(q)&{(x['target']['range_km'],x['target']['speed_mps'])for x in old.CASES.values()})
    def test_level(self):
        for w in LEVELS:
            self.assertEqual(enabled('zero',0,None,w),not w)
            self.assertTrue(enabled('all',0,None,w))
            for j in (2,4,6,8,10):
                self.assertEqual(enabled('w'+str(j),0,None,w),w==0 or w==j/10)
        self.assertEqual(pulse('highnew10'),1.)
        self.assertEqual(pulse('highold8'),.8)
    def test_gate(self):
        self.assertEqual(lift_blend('guard',[5,0]),0)
        self.assertEqual(lift_blend('guard',[5.01,0]),.5)
        self.assertEqual(lift_blend('guard',None),0)
    def test_models(self):
        self.assertEqual(digest(model()),'7d2a50eacb11103e6bc36e24bb769f130ea9fab00b3120b66bebef23f9af0870')
        for u in model()['risk'].values():
            self.assertEqual(set(u),set(map(str,DENSE)))
            self.assertTrue(all(h['n']>0 for h in u.values()))
    def test_boundary(self):
        for m,(t,n)in old.ACTIONS.items():
            self.assertEqual([enabled('long',k,m,0.)for k in (t-3,t,t+n-3,t+n)],[False,True,True,False])
    def test_tie(self):
        from unittest.mock import patch
        arms=['a00','a01','a02']
        h=dict(pool=[[0,0],[1,0]],gain=[[1,1,2],[1,1,0]],names=arms)
        data=dict(legacy=dict(setting=dict(k=2),heads={'0':h}))
        with patch('gates17.policy.model',return_value=data),patch('gates17.policy.infer',return_value=('a00',None)),patch('gates17.policy.forecast',return_value=[0,0]):
            self.assertEqual(longer(0,None,None),('a01',['a00','a01']))
if __name__=='__main__':
    if sys.argv[-1]=='smoke':
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn'))as pool:
            list(pool.map(smoke,['zero','all','dense','half','legacy','long','guard','highnew10']))
    else:unittest.main()
