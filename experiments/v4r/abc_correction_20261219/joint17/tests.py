"""Interface, data isolation and replay checks. No development or independent test input."""
import unittest
from .learner import *
from .evaluate import verify
from .rollouts import normalized_snapshot
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parents=[unpack(paths(k))for k in PILOT]
    def test_separation(self):
        self.assertEqual(len(CASES),280)
        self.assertEqual([len(set(keys(k))) for k in ['fit','hold','dev']],[120,40,120])
        self.assertEqual(len(set(k for s in ('fit','hold','dev') for k in keys(s))),280)
        self.assertTrue(set(PILOT)<=set(keys('fit')))
    def test_policy_and_runtime(self):
        sim=ca.runtime()
        self.assertEqual(identity(),digest(read(ROOT/'protocol.json')))
        self.assertFalse(sim.oracle_enabled)
        self.assertIsNone(sim.lookahead_guard)
        self.assertEqual(len(set(sim.db.candidates)),2091)
        self.assertEqual(sim.transition.duration,8.)
        self.assertEqual(tuple(CL),(-.005,-.0025,0.,.0025,.005))
        self.assertEqual(tuple(W),(0.,.2,.4,.6,.8,1.))
        self.assertEqual(model(15)['sha256'],PARENT_SHA)
    def test_clock(self):
        for parent in self.parents:
            for e in parent['events']:
                t=e['obs']['t']
                for p in e['actions']:
                    self.assertEqual(p['end']-t,12 if t in EDGES else 36 if t==768 else 48)
                    self.assertEqual(phase(t),phase(p['end']-12))
                    self.assertLessEqual(abs(p['r']-e['obs']['r']),.0600000001)
                    self.assertLessEqual(abs(p['dw']),1)
                    self.assertEqual(p['initial_action']%6,e['obs']['level']+p['dw'])
    def test_edge_needs_no_future(self):
        parent=self.parents[1]
        e=next(x for x in parent['events']if x['obs']['t']==804)
        self.assertEqual(e['obs']['level'],1)
        self.assertEqual(e['obs']['old_w'],0)
        self.assertEqual(e['actions'][0]['dw'],-1)
        self.assertEqual(e['actions'][0]['end'],816)
    def test_floor_still_has_lift(self):
        for e in self.parents[1]['events']:
            if e['obs']['t'] in MAIN:
                self.assertTrue(any(a['tag'].startswith('r') for a in e['actions']))
    def test_noop_and_transition(self):
        for p in self.parents:
            k=p['k'];r=unpack(next((ROOT/'tails').glob(f'{k}_*_noop.json.gz')))
            e=next(o for o in p['events'] if o['obs']['t']==r['t'])
            validate(r,p,e,None)
            if k==45312078:self.assertTrue(e['obs']['under_transition'])
            r['advantage']=1.
            with self.assertRaises(ValueError):validate(r,p,e,None)
    def test_cl_integration_reject(self):
        d=deepcopy(self.parents[0]['base'])
        d['cl0']+=.0001
        with self.assertRaises(ValueError):verify_roll(d,PILOT[0])
    def test_reject_hold_and_dev(self):
        for s in ('dev','hold'):
            with self.assertRaises(ValueError):ref(keys(s)[0])
            with self.assertRaises(ValueError):train_record(keys(s)[0],{},None,{}, {})
    def test_real_pair_and_invalid_variant(self):
        f=next(f for f in sorted((ROOT/'tails').glob("*.json.gz")) if 'noop'not in f.name)
        r=unpack(f);p=unpack(paths(r['k']))
        e=next(x for x in p['events']if x['obs']['t']==r['t'])
        validate(r,p,e,r['plan'])
        r['flight']['requests'][int(r['t']/12)]['action']=-1
        with self.assertRaises(ValueError):validate(r,p,e,r['plan'])
    def test_onboard_only(self):
        for e in self.parents[0]['events']:
            for a in e['actions']:
                obs=e['obs'];x=features(obs,a)
                self.assertEqual(x.size,len(FEATURE_NAMES))
                forbidden=dict(obs,field=[-999],seed=78,terminal_reward=-4,future=[1e9])
                self.assertTrue(np.array_equal(x,features(forbidden,a)))
    def test_single_override(self):
        data=[];preds=[]
        for k in (2,10):
            for t in TIMES:
                data.append(dict(k=k,t=t,tag='r-',bad=False,y=[1,1,1,1,1]))
                preds.append(dict(k=k,t=t,tag='r-',scores=dict(supported=True,nets=dict(score=0 if t==96 else .8,risk=.95))))
        s=panel(data,preds,'nets',[.02,.15])
        self.assertEqual(s['selected'],2)
        self.assertEqual(s['net'],2)
        self.assertTrue(all(z[1]==408 for z in s['decisions']))
    def test_no_support(self):
        self.assertIsNone(decide({'r-':dict(supported=False)},'nets',[.02,.4]))
        self.assertIsNone(decide({'r-':dict(supported=True,nets=dict(score=.02,risk=.9))},'nets',[.02,.4]))
        self.assertIsNone(decide({'r-':dict(supported=True,nets=dict(score=.7,risk=.1))},'nets',[.02,.4]))
    def test_balanced_weights_and_serialization(self):
        data=[]
        for p in self.parents:
            for e in p['events']:
                for a in e['actions']:
                    data.append(dict(k=p['k'],t=e['obs']['t'],tag=a['tag'],x=features(e['obs'],a).tolist(),
                                     y=[0.]*5,endpoint_valid=1))
        g,n,w=group_info(data)
        for k in PILOT:self.assertAlmostEqual(w[[r['k']==k for r in data]].sum(),1/3)
        z=fit(data*2,steps=3)
        f=Predict(z);j=Predict(json.loads(encode(z)))
        for r in data:
            out=f.scores(r['t'],r['tag'],r['x'])
            self.assertEqual(out,j.scores(r['t'],r['tag'],r['x']))
            self.assertIsNone(decide({r['tag']:out},'nets',[.02,.15]))
if __name__=="__main__":unittest.main(verbosity=2)
