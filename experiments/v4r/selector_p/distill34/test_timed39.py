import unittest
import timed39 as tm
from types import SimpleNamespace
from unittest.mock import patch

def rows():
    return [dict(v=8.,tile='x'+str(i%4),change=float(i<2),gain=i<2,lost=False,risk=False)for i in range(9)]

class Timing(unittest.TestCase):
    def test_enough(self):
        z=rows()
        cutoff,trace=tm.calibrate(z)
        self.assertEqual(cutoff,0.)
        self.assertTrue(all(r['tiles_gained']==2 for r in trace if r['eligible']))
        self.assertIsNone(tm.calibrate(z[:7])[0])
        self.assertIsNone(tm.calibrate([dict(x,tile='same')for x in z])[0])
    def test_reject(self):
        for key in ['risk','lost']:
            z=rows();z[-1][key]=True
            self.assertIsNone(tm.calibrate(z)[0])
        z=rows();z[-1]['change']=-3.
        self.assertIsNone(tm.calibrate(z)[0])
    def test_support(self):
        prior=dict(hit=1,G=1.,violation=0,time=1200.,reason='COMPLETED_HIT')
        alt=dict(prior,adv=None,status='UNCHANGED')
        row=dict(tile='x',menu={12:('catch',)},criteria={12:dict(v=-2.)},base=prior,
            trials=dict(catch=alt,catch_later=alt))
        self.assertEqual(tm.contrast(row)['change'],0.)
        row['trials']['catch_later']=dict(alt,status='NOT_REACHED')
        with self.assertRaises(ValueError):tm.contrast(row)
        with self.assertRaises(ValueError):tm.offline(row,'catch','always')
        self.assertIsNone(tm.contrast(dict(row,menu={})))
    def test_cut(self):
        self.assertEqual(tm.replace('catch',0.,0.),'catch_later')
        self.assertEqual(tm.replace('catch',0.,-1.e-9),'catch')
        self.assertEqual(tm.replace('catch','always',-10.),'catch_later')
        self.assertEqual(tm.replace('catch',None,5.),'catch')
        self.assertEqual(tm.replace('prior_w','always',5.),'prior_w')
        with self.assertRaises(ValueError):tm.replace('catch',0.,float('nan'))
    def test_online_commitment(self):
        hist=[(None,None,None)]*12
        def raw(h,p):
            self.assertEqual(len(h),12)
            return 'current','catch'
        def next_step(h,p):
            return (p.student if p.tick==12 else p.obs),'catch_later'
        ctrl=tm.timing_policy(raw,None,0.,next_step)
        with patch.object(tm.improve37,'eligible',return_value=True),patch.object(tm.coast37,
                   'demands',side_effect=lambda obs,c:(0.,obs,0.,0.)):
            p=SimpleNamespace(tick=12,student='unchanged',obs=3.)
            sent=ctrl(hist,p)
            self.assertEqual(sent,('unchanged','catch_later'))
            later=SimpleNamespace(tick=13,student='different',obs=-9.)
            self.assertEqual(ctrl(hist+[(p,*sent)],later),(-9.,'catch_later'))
            p.obs=-3.
            self.assertEqual(ctrl(hist,p),('current','catch'))

if __name__=='__main__':unittest.main()
