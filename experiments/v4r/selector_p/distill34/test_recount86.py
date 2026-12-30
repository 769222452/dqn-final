import unittest
from recount86 import js,validate,pair
from confirm86 import repeated,as_arm

def example():
    return dict(key='s_J',seed='s',tile='q',task='z',method='J',time=1200.,G=1.,hit=1,
      d=4.5,v=-24.5,reason='COMPLETED_HIT',violation=0,violations='',q_peak_kpa=78.,
      truth_violating_steps=0,certificates=400,passed=400,plant='p',actions='a',sequence='u',final_signal='END')

class Recount(unittest.TestCase):
    def test_no_duplicate(self):
        self.assertEqual(js(b'{"q":1}'),{'q':1})
        with self.assertRaises(ValueError):js(b'{"q":1,"q":2}')
    def test_adversarial_receipts(self):
        a=example();validate(a,'s_J',a,'J')
        for kv in (dict(d=5.001),dict(task='q'),dict(q_peak_kpa=80.001),dict(time=1199.99),dict(hit=False),
                   dict(passed=399),dict(G=0.99),dict(v=float('nan')),dict(violation=1),dict(final_signal='OTHER')):
            with self.assertRaises(ValueError):validate({**a,**kv},'s_J',a,'J')
    def test_repeat_and_relabel(self):
        a=example()
        b=as_arm(a,'L')
        self.assertEqual(a['method'],'J')
        self.assertEqual(b['key'],'s_L')
        repeated(a,dict(a,sim_s=23))
        for change in (dict(plant='other'),dict(actions='b'),dict(G=.95),dict(q_peak_kpa=78.000001),dict(sequence='v')):
            with self.assertRaises(ValueError):repeated(a,{**a,**change})
    def test_cost_and_adverse_changes(self):
        a=example();b=as_arm(a,'L')
        b.update(hit=0,G=-4.,reason='PHYSICAL_CONSTRAINT_VIOLATION',time=1032.,plant='other',q_peak_kpa=80.2,violation=1,
          violations='dynamic_pressure',truth_violating_steps=1,final_signal='FAIL')
        result=pair({'s_J':a,'s_L':b},['s'],'J','L')
        self.assertEqual(result,dict(rescued=0,lost=1,new_violation=1,new_q=1,new_reject=0,new_early=1,changed=1,mean_gain=-5.))
if __name__=='__main__':unittest.main()
