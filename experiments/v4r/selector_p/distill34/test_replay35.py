from bench import *
from unittest import TestCase
import replay35 as R, student34, value35, options34, population
import evaluate34 as ev

class Live(TestCase):
    def test_synthetic_without_unobserved_cases(self):
        ss=[dict(seed=str(i),choice=str(i%4))for i in range(96)]
        self.assertEqual(R.pick(ss,8),R.pick(list(reversed(ss)),8))
        self.assertEqual(len(set(x['choice'] for x in R.pick(ss,8))),4)
        with self.assertRaises(ValueError):R.pick(ss,97)
    def test_model_identity(self):
        with self.assertRaises(ValueError):
            ev.freeze('never_saved',{},'value35',value35.SOURCES,{'archive':'dummy'})
    def test_live_first_action(self):
        uid,r=verified('historical',True)
        z=next(u for u in r.values() if u['method']=='I')
        u=unpack(uid,z['key'],z['sha'])
        spec=dict(family='34',arms=options34.DEFAULT,aux=read('runs/pilot/plan.json')['aux'])
        for a,j in value35.choice_clock(spec).items():
            p=value35.actor(dict(spec=spec,constant=a))
            self.assertEqual(R.rollout_key(p,u),(a,j))
            self.assertEqual(R.offline(dict(spec=spec,constant=a),dict(x={})),None)
        self.assertEqual(R.rollout_key(student34.no_change,u),(None,None))
    def test_causal_lookup(self):
        uid,r=verified('historical')
        item=next(i for i in r.values() if i['method']=='I')
        u=unpack(uid,item['key'],item['sha'])
        def probe(hist,p):
            self.assertEqual(len(hist),p.tick)
            self.assertFalse(hasattr(p,'seed') or hasattr(p,'hit') or hasattr(p,'label'))
            if p.tick==17:return p.student,'same'
            if p.tick>17:raise AssertionError('actor read a future state')
            return p.student,None
        self.assertEqual(R.rollout_key(probe,u),('same',17))
