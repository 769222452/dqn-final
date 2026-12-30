from safety63 import evidence,summarize
import unittest


def fake():
    rr=dict(G=-4.,dD_km=-5.,dV_mps=0,min_margin=-.01,t_end=600.,hit=0,reason='TRUTH_VIOLATION',
       physical_violation=True,failure_category='PHYSICAL_CONSTRAINT_VIOLATION',level='L2',
       violated_constraints=['dynamic_pressure'],n_switches=3,evidence_stats=dict(
       quantity_extrema=dict(q_pa=[1.,80800.]),minimum_margins=dict(dynamic_pressure=-.01),
       attempted_certificates=200,certificate_passes=200,actual_truth_violation_steps=1))
    return dict(data=dict(row=rr))


class TruthReport(unittest.TestCase):
    def test_truth_after_nominal_pass(self):
        r=evidence(fake())
        self.assertEqual((r['passed'],r['truth_violating_steps'],r['q_peak_kpa']),(200,1,80.8))
        one=dict(seed='sample',**r)
        t=summarize('a','J',[one])
        self.assertEqual((t['violations'],t['rejects'],t['early'],t['q_above_limit']),(1,0,1,1))
        with self.assertRaises(ValueError):summarize('a','J',[one,one])

    def test_wrong_physical_units(self):
        x=fake()
        x['data']['row']['evidence_stats']['quantity_extrema']['q_pa'][1]=80.8
        with self.assertRaises(ValueError):evidence(x)


if __name__=='__main__':unittest.main()
