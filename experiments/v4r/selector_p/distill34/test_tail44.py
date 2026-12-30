import unittest
import tail44 as t

def end(d,v):
    ok=int(abs(d)<=5. and abs(v)<=25.)
    return dict(hit=ok,d=d,v=v,time=1200,violation=False,
              reason='COMPLETED_HIT' if ok else 'COMPLETED_MISS')

class WitnessCounts(unittest.TestCase):
    def test_different_controls(self):
        w=t.witness({'I':end(-12.,-36.),'v':end(-6.,-21.),'d':end(-2.,-31.)})
        self.assertEqual((w['status'],w['joint'],w['nearest']),('separate',0,'v'))
        self.assertEqual(t.witness({'I':end(-8.,-39.),'a':end(-5.,25.)})['status'],'joint')
    def test_refused_is_not_a_witness(self):
        failed=dict(end(1.,2.),hit=0,reason='CERTIFICATION_REJECTED',time=1152)
        w=t.witness({'I':end(-17.,-46.),'a':failed})
        self.assertEqual((w['status'],w['n_valid_options'],w['measured_alternatives']),('neither',0,1))
        self.assertEqual((w['all_short'],w['all_slow']),(1,1))
    def test_bad_record(self):
        with self.assertRaises(ValueError):t.witness({'I':end(-7.,-23.),'q':dict(end(-3.,0.),violation=True)})
        with self.assertRaises(ValueError):t.report('confirm')
    def test_monodimensional(self):
        self.assertEqual(t.witness({'I':end(-7.,5.)})['status'],'speed_only')
        self.assertEqual(t.witness({'I':end(-7.,-26.),'s':end(-4.,-32.)})['status'],'range_only')

if __name__=='__main__':unittest.main()
