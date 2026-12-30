"""Check early replacement accounting and same-state coverage."""
import unittest
import copy
from precheck74 import item,equality,group


def response(s,I,T,J,A):
    x=dict(seed=s,source='test',fold=0,tile='x0y0',selected='unused',pattern=f'{I}{T}',
           I=str(I),T=str(T),J=str(J),JG=float(J),Junsafe=0,Jreject=0,Jearly=0,observed_success=int(I or J))
    z=dict(hit=A,G=float(A),time=1200,reason='COMPLETED_HIT'if A else 'COMPLETED_MISS',violation=0)
    return item(x,'phase','test',z)


class TestEarly(unittest.TestCase):
    def test_recovery_vs_lost(self):
        vals=[response('a',1,1,1,0),response('b',0,1,0,1),response('c',0,0,1,0),
              response('d',1,0,1,1)]
        x=group(vals)
        self.assertEqual((x['gain'],x['loss'],x['net'],x['loss_union'],x['loss_both_failed']),(1,2,-1,1,1))
        self.assertEqual((x['loss_common'],x['gain_T_no_late'],x['gain_tiles']),(1,1,1))

    def test_do_not_pool(self):
        a=response('1',1,1,1,1)
        for other in (a,dict(a,seed='2',arm='alternate'),dict(a,seed='2',family='advance')):
            with self.assertRaises(ValueError):group([a,other])

    def test_clock_and_prefix(self):
        data=dict(steps=[1]*49,requests=[2]*13,
                  row=dict(case_id='a',scenario_id='b',seed=3,target_range_km=11,target_speed_mps=12))
        a=dict(restart_s=0,decisions=[dict(t=48*i,obs=i,prev=i,base=i,state_sha256=i)for i in range(4)],data=data)
        b=copy.deepcopy(a)
        b['restart_s']=144
        b['data']['steps'][48]=5
        equality(a,b,144)
        b['data']['requests'][11]=3
        with self.assertRaises(ValueError):equality(a,b,144)
        b['data']['requests'][11]=2
        b['decisions'][3]['state_sha256']=0
        with self.assertRaises(ValueError):equality(a,b,144)
