"""Checks for ancillary experiments. No fitting, no physics replay and no test access."""
import unittest
from .protocol import *
from . import duration, consensus, control_evaluation as ctrl
from .history import error,group
from .learner import decide
from unittest.mock import patch
from types import SimpleNamespace

class Extra(unittest.TestCase):
    def test_diagnostic_only(self):
        self.assertFalse(read(ROOT/'release.json')['promotion'])
        self.assertTrue(ctrl.sealed()['diagnostic_only'])
        for stem,fn in [('duration',duration.ident),('consensus',consensus.sealed)]:
            seal=read(ROOT/(stem+'_design_v2.json'))
            self.assertEqual(fn(),digest(seal))
            self.assertEqual(seal['run'],identity())
        self.assertFalse(read(ROOT/'consensus_design_v2.json')['test_access'])
    def test_matching(self):
        ids=duration.cases()
        self.assertEqual(len(set(ids)),50)
        self.assertTrue(set(ids)<=set(keys('fit')))
        for k in ids[::2]:self.assertFalse(duration.parent(k)['base']['row']['hit'])
        for k in ids[1::2]:self.assertTrue(duration.parent(k)['base']['row']['hit'])
    def test_duration_contract(self):
        plan=np.array([.75,.75,.75,0.,0.,0.])
        lo,hi=np.asarray(model(15)['bounds'])
        d=np.asarray(model(15)['delta'])
        a=SimpleNamespace(u=plan,decision_log=[],morph=True,lo=lo,hi=hi,delta=d)
        for t in (96,144,192,240):
            q=dict(t=t,retained=plan.tolist(),action=12)
            a.decision_log.append(q)
            env=SimpleNamespace(t=t,morph=True)
            plans=[[t-48,plan.tolist()],[t,plan.tolist()]]
            with patch.object(duration,'command',return_value=(13,.04,.72)):
                self.assertIsNone(duration.planned(env,a,plans,'w-'))
                self.assertEqual(duration.planned(env,a,plans,'w+')['dw'],1)
                for tag in ('r+','r-'):
                    seg=duration.planned(env,a,plans,tag)
                    self.assertEqual(seg['end'],t+48)
                    self.assertLessEqual(abs(seg['r']-plan[0]),d[0]+1.e-12)
    def test_selection_boundary(self):
        scores={'w+':dict(supported=True,control=dict(score=.02,risk=1.))}
        self.assertIsNone(decide(scores,'control',[.02,0]))
        scores['w+']['control']=dict(score=.021,risk=0.)
        self.assertEqual(decide(scores,'control',[.02,0]),'w+')
        scores['w+']['supported']=False
        self.assertIsNone(decide(scores,'control',[.02,0]))
    def test_calibration_data(self):
        z=read(ROOT/'oof_diagnostic.json')
        for m,row in z.items():
            self.assertEqual(row['changed_hits']['n'],19)
            self.assertEqual(row['changed_losses']['n'],81)
            self.assertEqual(row['chosen'],row['positive']+row['negative']+row['zero'])
    def test_success_geometry(self):
        self.assertEqual(error(-5.,25),1)
        self.assertEqual(group(-5.,25.),'hit')
        self.assertEqual(group(-6.,24.),'D')
        self.assertEqual(group(-6.,26.),'DV')
        self.assertEqual(group(3.,-26.),'V')
    def test_v15_reference_agreement(self):
        p=model(15)
        mu,sigma=pc.feature_scale(p,initial=False)
        low,high=np.array(p['bounds'])
        prev=(low+high)/2
        d=np.asarray(p['delta'])
        heads=[np.asarray(r,float)for r in p['correction_head']]
        for shift in (-.6,0.,.8):
            obs=mu+shift*sigma
            actual=consensus.outputs(obs,prev)
            own=pc.forward(heads,((obs-mu)/sigma)[None,:])[0][0]
            np.testing.assert_array_equal(actual[-1],np.clip(prev+pc.squash(own,-d,d),low,high))
            self.assertTrue(np.all(np.abs(actual-prev)<=d[None,:]+1.e-12))
if __name__=='__main__':unittest.main(verbosity=2)
