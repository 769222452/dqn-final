import unittest
import lineage39 as lineage,tradeoffs39 as tr
from bench import *

def example(a,b,c,seed='100'):
    o=dict(seed=seed,tile='x0y0',target_range_km=2192.,target_speed_mps=1348.,
         task='cv17_fit_'+seed+'_0',split='fit',student_mode='student',policy='z',
         S_D=22.,S_V=3.,T_D=0.,T_V=1.,S_hit='0',T_hit='1')
    r={k:o[k]for k in ('seed','tile','target_range_km','target_speed_mps','task')}
    r.update(pair=str(a)+str(b),I_hit=str(a),T_hit=str(b),J_hit=str(c),J_time='1200',J_violation='0')
    return o,r

class Ledger(unittest.TestCase):
    def test_index(self):
        self.assertEqual({k:len(x)for k,x in lineage.registered().items()},
               dict(historical=10,rescue_fit=156,archive=827))
    def test_crosswalk(self):
        rows=[]
        for u in range(8):
            z=lineage.transform(*example(u//4,(u//2)%2,u%2,str(u+100)),group='g',mode='mode')
            self.assertEqual(z['original'],'01')
            rows.append(z)
        m=lineage.measure(rows)
        self.assertEqual((m['I_gain'],m['I_loss'],m['current_J'],m['common_lost'],m['T_only_found']),
                         (2,2,4,1,1))
        with self.assertRaises(Exception):lineage.measure(rows+rows[:1])
    def test_identity(self):
        old,new=example(0,1,0)
        for key,item in [('target_range_km',2193.),('pair','11'),('I_hit','2'),('seed','102')]:
            bad={**new,key:item}
            with self.assertRaises(Exception):
                lineage.transform(old,bad,'fit','suffix')
    def test_arm_diagnostics(self):
        r=dict(I=0,T=1,J=0,gain=0,loss=0,observed=0,base_chance=1,choice='I',gain_G=0.,early=0,unsafe=0)
        z=tr.stats([r,dict(r,base_chance=0),dict(r,choice='a',observed=1),
                    dict(r,J=1,gain=1,choice='b',observed=1,gain_G=2.)])
        self.assertEqual((z['gains'],z['wrong_choice'],z['bypassed'],z['no_known_rescue']),(1,1,1,1))
        self.assertEqual(z['possible'],3)
        geom={'constant_a':{'1':r},'constant_b':{'1':dict(r,J=1,gain=1)}}
        pairs=tr.recovery_matrix(geom,{})
        self.assertEqual(pairs[0]['alt_only_teacher_gain'],1)
        self.assertEqual(pairs[1]['alt_harms'],1)

if __name__=='__main__':unittest.main()
