import unittest
import independent44 as audit

class Evidence(unittest.TestCase):
    def setUp(self):
        self.x = dict(task='case',seed='7',target_range_km=2222.,target_speed_mps=1421.)
        self.row = dict(case_id='case',seed=7,level='L2',target_range_km=2222.,target_speed_mps=1421.,
            G=1.,range_km=2217.,V_end=1446.,dD_km=-5.,dV_mps=25.,min_margin=.12,t_end=1200.,
            reason='END',hit=True,failure_category='COMPLETED_HIT',physical_violation=False,n_switches=8)

    def test_tolerances_inclusive(self):
        self.assertEqual(audit.endpoint(self.row,self.x)['hit'],1)
        self.assertEqual(audit.endpoint(dict(self.row,range_km=2216.99,dD_km=-5.01,hit=False,
            failure_category='COMPLETED_MISS'),self.x)['hit'],0)

    def test_corruption(self):
        for v in [dict(G=float('nan')),dict(V_end=1421.),dict(dD_km=5.),dict(seed=8),
                  dict(t_end=1197),dict(hit=False),dict(physical_violation=True),
                  dict(failure_category='COMPLETED_MISS')]:
            with self.assertRaises(ValueError):audit.endpoint({**self.row,**v},self.x)

    def test_exact(self):
        a = dict(J=1,T=0)
        b = dict(J=0,T=1)
        c = dict(J=1,T=1)
        self.assertEqual(audit.paired([c]*8,'J','T')['paired_p'],1.)
        self.assertEqual(audit.paired([a]*6+[c],'J','T')['paired_p'],1/32)
        self.assertEqual(audit.paired([a]*9+[b]+[c]*14,'T','J'),dict(win=1,loss=9,net=-8,paired_p=22/1024))

    def test_lock(self):
        with self.assertRaises(ValueError):audit.verify(None,'confirm')
        with self.assertRaises(ValueError):audit.candidates('other','archive','',[],{})
        with self.assertRaises(ValueError):audit.candidates('wrong/subdir','development','',[],{})

if __name__=='__main__':unittest.main()
