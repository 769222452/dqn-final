import unittest
import contrast39 as cp
from bench import *

def toy(n):
    def trial(g,h):
        return dict(hit=h,G=g,adv=g+1.,time=1200.,violation=0,status='MEASURED')
    return dict(seed=str(n),tile='t'+str(n//3),reference={16:'pace',17:'trim'},
       menu={13:('earlier',),16:('pace',),17:('trim',)},teacher=dict(hit=1),
       base=dict(G=-1.,hit=0,d=-12.,v=15.,time=1200.,violation=0),
       trials={'earlier':trial(1.,1),'pace':trial(-.1,0),'trim':trial(.3,0)},
       inputs={j:np.r_[0.,n*.01]for j in (13,16,17)})

class Contrast(unittest.TestCase):
    def test_future_is_only_a_target(self):
        r=toy(2)
        self.assertEqual(cp.fallback(r,12),'pace')
        self.assertEqual(cp.fallback(r,16),'pace')
        self.assertEqual(cp.fallback(r,17),'trim')
        self.assertIsNone(cp.fallback(r,18))
        y=cp.targets(r,13,'earlier')
        self.assertEqual((y[0],y[1],y[4],y[5],y[7]),(2.,1.,1.1,1.,1.))
        self.assertEqual(cp.targets(r,16,'pace')[4],0.)
    def test_missing_arms(self):
        r=toy(0)
        for a in ('pace','earlier'):
            for k in ('UNCHANGED','NOT_REACHED'):
                q=toy(0)
                q['trials'][a]['status']=k
                with self.assertRaises(ValueError):cp.targets(q,13,'earlier')
        r['trials']['pace'].update(status='UNCHANGED',G=-1.,adv=None)
        self.assertEqual(cp.targets(r,13,'earlier')[4],2.)
    def test_continuation_value(self):
        training=[toy(i) for i in range(36)]
        heads=cp.fit(training)
        q=toy(40)
        a=cp.choose_offline(heads,q,cp.settings()['evidence'])
        self.assertEqual(a,'earlier')
        q.pop('teacher');q.pop('base');q.pop('trials')
        q['reference']={17:'trim'}
        self.assertEqual(cp.choose_offline(heads,q,cp.settings()['evidence']),a)
        encoded=cp.kernel.encode_heads(heads)
        h=cp.kernel.as_arrays(json.loads(enc(encoded)))
        self.assertEqual(cp.choose_offline(h,q,cp.settings()['evidence']),a)
    def test_fallback_and_support(self):
        self.assertEqual(cp.infer({},'pace',cp.settings()['prior']),'pace')
        for k in ('screened','evidence','cautious'):
            self.assertIsNone(cp.infer({},'pace',cp.settings()[k]))
        q=toy(4)
        self.assertIsNone(cp.choose_offline(cp.fit([q]),q,cp.settings()['screened']))
        y=cp.targets(q,13,'earlier')
        y[3]=1
        info=(y,y[:7],1.,12.,12.)
        self.assertIsNone(cp.infer({'earlier':info},None,cp.settings()['evidence']))
    def test_rule_alignment(self):
        path=D/'reports/contrast_hist/crossfit.csv'
        if not path.is_file():self.skipTest('waiting for historical screen')
        z=[r for r in readt(path)if r['method']=='simple_late']
        r=readt(D/'reports/rule_historical/pairs.csv')
        def subset(v):return {(x['seed'],x['choice'],x['J'],x['gain_G'])for x in v}
        self.assertEqual(len(z),148)
        self.assertEqual(subset(z),subset(r))

if __name__=='__main__':unittest.main()
