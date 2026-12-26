"""Adverse and neutral data, causal intervention and closed-loop accounting tests."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from . import selector as s, fitting, evaluate, pilot


def obs(i=0):
    x=[0.]*30
    x[3]=i*48/1200
    return x


def plan():
    lo,hi=pilot.pc.bounds(pilot.c.CFG)
    return ((lo+hi)/2).tolist()


def logged(i):
    return dict(index=i,obs=obs(i),prev=plan() if i else None,base=plan())


def mock(score=1.,risk=0.,support=4):
    return dict(mean=score,std=.01,risk=risk,support=support)


def frozen():
    return dict(gate=s.GATE,model=dict(weights={},clocks=[0,1,2]),
                thresholds={k:.1 for k in s.METHODS})


class SelectorProtocol(TestCase):
    def test_default_is_identity_at_every_clock(self):
        f=frozen()
        f['thresholds']['network']=None
        a=s.Once(f,'network')
        with patch.object(s.learner,'score',return_value=mock()):
            for i in range(25):
                q=logged(i)
                self.assertIs(a.act(i,q['obs'],q['prev'],q['base']),q['base'])
        self.assertIsNone(a.intervention)

    def test_first_change_short_circuits_without_future(self):
        def stream():
            yield logged(0)
            raise AssertionError('lookahead leak')
        with patch.object(s.learner,'score',return_value=mock()):
            iv,trace=s.first(frozen(),'network',stream())
        self.assertEqual(iv['index'],0)
        self.assertNotEqual(iv['action'],plan())
        self.assertEqual(len(trace),1)

    def test_later_intervention_retains_next_student_command(self):
        a=s.Once(frozen(),'network')
        a.model['clocks']=[1]
        with patch.object(s.learner,'score',return_value=mock()):
            self.assertEqual(a.act(0,obs(),None,plan()),plan())
            u=a.act(1,obs(1),plan(),plan())
            self.assertNotEqual(u,plan())
            later=deepcopy(plan())
            self.assertIs(a.act(2,obs(2),u,later),later)
        self.assertEqual(a.intervention['index'],1)
        self.assertEqual(len(a.log),2)

    def test_unknown_direction_risk_and_score_gates(self):
        for pred in (mock(risk=.3),mock(support=1),mock(score=0.)):
            with patch.object(s.learner,'score',return_value=pred):
                self.assertIsNone(s.first(frozen(),'network',[logged(0)])[0])

    def test_no_unobserved_or_skipped_label(self):
        sample=dict(scene=17,q=logged(0),skipped=2,observed=[
            dict(G=[1.,1.],hit=[True,True],action=s.menu(0,None,plan())[0]),
            dict(G=[1.,-.5],hit=[True,False],action=s.menu(0,None,plan())[1])])
        rows=fitting.examples([sample])
        self.assertEqual([x['adv'] for x in rows],[0.,-1.5])
        self.assertEqual([x['loss'] for x in rows],[False,True])
        self.assertTrue(all(set(r)=={'scene','adv','obs','loss','delta'} for r in rows))
        sample['skipped']=1
        with self.assertRaises(ValueError):
            fitting.examples([sample])

    def test_threshold_only_from_eligible_pair_set(self):
        high=dict(top={'value':.19},adv=1.,loss=False)
        low=dict(top={'value':.08},adv=-1.,loss=True)
        self.assertEqual(s.choose_cutoff([high,high,low])[0],.1)
        self.assertIsNone(s.choose_cutoff([high,low])[0])
        self.assertIsNone(s.choose_cutoff([high,high,dict(low,top=high['top'])])[0])

    def test_menus_clipped_and_unique(self):
        for i in (0,1,8,9,16,17,24):
            lo,hi=pilot.roll.bounds(None)
            for base in (lo.tolist(),hi.tolist(),plan()):
                prev=base if i else None
                candidates=s.menu(i,prev,base)
                low,high=pilot.roll.bounds(prev)
                self.assertEqual(len(candidates),len(set(tuple(a) for a in candidates)))
                for action in candidates:
                    self.assertNotEqual(action,base)
                    self.assertTrue(all(a<=b<=c for a,b,c in zip(low,action,high)))

    def test_do_not_collapse_panel_denominators(self):
        with self.assertRaises(ValueError):
            evaluate.summaries([])
        row=dict(hit=True,G=1.,dD_km=0.,dV_mps=1.,physical_violation=False,failure_category='HIT')
        r=dict(row=row,intervention=None)
        pairs=[dict(task=dict(role=k),results={j:deepcopy(r) for j in ('base',*s.METHODS)})
               for k,n in [('historical',4),('development',16)] for i in range(n)]
        pairs[-1]['results']['network']['row'].update(hit=False,G=-5.,failure_category='MISS')
        pairs[-1]['results']['network']['intervention']={'index':0}
        res=evaluate.summaries(pairs)
        self.assertEqual(res['development']['network']['losses'],1)
        self.assertEqual(res['development']['network']['n'],16)
        self.assertEqual(res['historical']['network']['hits'],4)

    def test_inconsistent_reference_does_not_pass(self):
        case={'test':0}
        obj=dict(actor=pilot.BASE,case=case,intervention=None,
                 data=dict(row=dict(hit=True,G=1.,dD_km=1.,dV_mps=1.)))
        setting=dict(case=case,expected=[True,1.,1.,1.+1.e-11])
        pilot.validate_ref(setting,obj)
        for expected in ([False,1.,1.,1.],[True,1.,1.,1.1]):
            with self.assertRaises(ValueError):
                pilot.validate_ref(dict(setting,expected=expected),obj)
