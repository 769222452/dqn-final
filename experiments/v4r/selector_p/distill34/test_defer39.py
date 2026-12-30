from bench import *
import unittest, defer39 as d
from types import SimpleNamespace
from unittest.mock import patch

class Defer(unittest.TestCase):
    def test_threshold(self):
        self.assertTrue(d.delay(12,'catch',0.,'defer'))
        self.assertFalse(d.delay(12,'catch',-1.e-8,'defer'))
        self.assertFalse(d.delay(12,'catch',1.,'ordinary'))
        self.assertFalse(d.delay(12,'bound',1.,'defer'))
        self.assertFalse(d.delay(13,'catch',1.,'defer'))
        self.assertEqual(d.substitute('limited',25.,['light']),'light')
        self.assertIsNone(d.substitute('limited',25.01,['light']))
        self.assertIsNone(d.substitute('defer',20.,['reserve']))
    def test_no_future(self):
        hist=[(SimpleNamespace(tick=i),(),None) for i in range(12)]
        def baseline(h,p):
            if p.tick==12:
                self.assertEqual(len(h),12)
                return ([.1],'catch')
            return p.student,None
        m=dict(mode='defer',spec=dict(coast=dict(coef=[1])),early=[])
        op={'light':lambda h,p:([.3],'light')}
        act=d.policy(m,baseline,op)
        with patch.object(d.coast37,'demands',side_effect=lambda obs,c:(0.,obs,0.,0.)),patch.object(
              d.improve36,'eligible',return_value=True):
            p=SimpleNamespace(tick=12,student=[.2],obs=5.)
            out=act(hist,p)
            self.assertEqual(out,([.2],None))
            nextp=SimpleNamespace(tick=13,student=[.5],obs=-2.)
            self.assertEqual(act(hist+[(p,*out)],nextp),([.3],'light'))
            other=SimpleNamespace(tick=12,student=[.2],obs=-12.)
            self.assertEqual(act(hist,other),([.1],'catch'))
            with patch.object(d.improve36,'eligible',return_value=False):
                self.assertEqual(act(hist+[(p,*out)],nextp),([.5],None))
    def test_partial_coverage(self):
        r={'menu':{12:['catch'],13:['earlier']},'velocity':{12:10.,13:0.},'inputs':{12:None,13:None},'reference':{}}
        with patch.object(d.bridge,'decide',side_effect=['catch','earlier']):
            self.assertEqual(d.offline(r,{},'increment','defer'),'earlier')
        r['menu'][13].append('light')
        with patch.object(d.bridge,'decide',side_effect=['catch']):
            self.assertEqual(d.offline(r,{},'increment','defer'),'light')
    def test_exact_reference(self):
        old=D/'reports/hr_wide/crossfit.csv';new=D/'reports/hr_defer/crossfit.csv'
        if not new.exists():self.skipTest('need HR diagnostic')
        q={(x['seed'],x['method']):x for x in readt(old)}
        total=0
        for r in readt(new):
            if not r['method'].endswith('_ordinary'):continue
            c=q[r['seed'],r['method'].split('_')[0]]
            self.assertEqual((r['J'],r['choice'],r['gain_G']),(c['J'],c['choice'],c['gain_G']))
            total+=1
        self.assertEqual(total,920)
if __name__=='__main__':unittest.main()
