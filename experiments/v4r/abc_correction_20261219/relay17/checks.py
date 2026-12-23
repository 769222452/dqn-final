from .policy import *
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import unittest,sys
class Tests(unittest.TestCase):
    def test_relay(self):
        self.assertFalse(gate(288,-26.,0))
        self.assertTrue(gate(528,-9.,0))
        self.assertTrue(gate(912,0.,25.))
        self.assertFalse(gate(960,-10.,30.))
        a=[528,None,option(.1,144)]
        self.assertEqual([weight(a,t) for t in [525,528,669,672]],[0,.1,.1,0])
    def test_selection(self):
        self.assertEqual(pick([],[-15,5]),ZERO)
        self.assertEqual(pick([[[-20,1],[.0,.3],[ZERO,option(.1,48)]]],[-15,5]),option(.1,48))
    def test_segment(self):
        x=np.array([.5,.5,.5,.2,.2,.2]);prev=x.copy()
        self.assertEqual(modify(1008,x,prev,np.zeros(6),np.ones(6),np.ones(6)*.08,[912,[0,0],option(w=-.2)])[5],.2-.08)
    def test_roundtrip(self):
        from .search import SPEC
        import json
        self.assertEqual(SPEC,json.loads(json.dumps(SPEC,allow_nan=False)))
        self.assertEqual(len(SPEC['diagnostics']),39)
    def test_clock(self):
        from unittest.mock import patch
        proposal=np.array([.45,.6,.45,.1,.2,.3]);obs=np.zeros(30);obs[18]=1
        tests={str(t):[[[-34.,0.],[.50],[option(.25,288)]]] for t in TIMES}
        with patch('relay17.policy.forecast',return_value=(-34.,0.)):
            for t in TIMES:
                for clock in (t,float(t),np.float64(t)):
                    ans=decide({'mode':'policy','heads':tests},clock,obs,proposal,None)
                    self.assertEqual(ans[2],option(.25,288))
                with self.assertRaises(KeyError):decide({'mode':'policy','heads':{}},float(t),obs,proposal,None)
    def test_inputs(self):
        m=warning()
        self.assertEqual(m['fit_seeds'],ids('fit'))
        self.assertEqual(m['parent'],PARENT)
        self.assertEqual(len(m['heads']),25)
def smoke(name):
    p=pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
    k=ids('fit')[8]
    if name=='old':
        c.clear();d=ca.fly(CASES[k],c.NET,p,True)
    else:
        rule={'base':dict(mode='base'),'rank':dict(mode='probe',action=option(.25,288)),
              'lift':dict(mode='forced',start=0,action=option(initial=.5))}[name]
        d=run_flight(p,rule,k)
        validate(d,p,rule,k)
        print(name,k,d['relay']['active'],d['relay']['different'],d['row']['failure_category'],d['row']['dD_km'],flush=True)
    save(ROOT.parent/'smoke'/(name+'.json.gz'),d)
if __name__=='__main__':
    if sys.argv[-1]=='smoke':
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn'))as pool:
            list(pool.map(smoke,['old','base','rank','lift']))
        def read(x):return load(ROOT.parent/'smoke'/(x+'.json.gz'))
        equivalent(read('old'),read('base'))
        check(read('rank')['relay']['different']>0 and read('lift')['relay']['lift'][2]!=read('base')['relay']['lift'][2],'treatment')
        print('REPLAY_PASS')
    else:unittest.main()
