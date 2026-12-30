from bench import *
from types import SimpleNamespace
from unittest.mock import patch
import schedule39 as sg, test_prelude39 as mock, unittest, reflight39 as replay

def cases():
    rows,ref=mock.panel()
    for i,r in enumerate(rows):
        r['base']['hit']=int(i<3)
        r['base']['G']=float(i<3)
        r['criteria']={12:dict(a=.47,d=-1.,v=-5.),13:dict(a=.5,d=5.,v=5.)}
        group=i%3
        if i<3:r['criteria'][12].update(a=.55,v=10.,d=35.);r['criteria'][13].update(a=.56,d=30.,v=50.)
        elif group:r['criteria'][12].update(a=.54,v=21.,d=39.)
        r['menu']={12:('catch','catch_later','light_now'),13:('light',)}
        for a in ('catch','light_now','catch_later','light')+sg.lead.ARMS:
            v=int(i>=3 and ((group==0 and a=='catch_later')or (group and a=='light')))
            r['trials'][a]=dict(status='MEASURED',G=float(v),hit=v,adv=v-r['base']['G'],violation=0,time=1200,reason='END')
    return rows

class Schedule(unittest.TestCase):
    def test_joint(self):
        rows=cases()
        m,z=sg.train(rows)
        self.assertEqual(z['mid']['gain'],27)
        self.assertEqual(z['mid']['lost'],0)
        self.assertEqual(z['mid']['unsafe'],0)
        self.assertEqual(m['paired']['schedule']['12']['arm'],'catch_later')
        self.assertEqual(m['paired']['schedule']['13']['arm'],'light')
        for i in range(3):self.assertIsNone(sg.offline(m['paired'],rows[i]))
        self.assertEqual(sg.offline(m['staged'],rows[4]),'light')
        self.assertEqual(sg.offline(m['staged'],rows[6]),'catch_later')
    def test_original_independent_of_future(self):
        rows=cases()
        m=sg.train(rows)[0]['paired']
        rows[6]['criteria'][13]=object()
        self.assertEqual(sg.offline(m,rows[6]),'catch_later')
    def test_all_unsafe(self):
        rows=cases()
        for r in rows:
            for k in ('light','catch_later','catch','light_now'):r['trials'][k]['violation']=1
        plain,log=sg.solve(rows,{})
        self.assertEqual(plain,{})
        self.assertEqual(log['gain'],0)
    def test_schedule_keeps_later_gains(self):
        rows=cases()
        for r in rows:
            r['criteria'][17]=dict(k=-7.,a=1.05)
            r['menu'][17]=('trim',)
            r['trials']['trim']=dict(G=1.,hit=1,adv=1.-r['base']['G'],status='MEASURED',
                                  time=1200,violation=0,reason='END')
        plan,z=sg.solve(rows,{'17':sg.sp.node('trim')})
        self.assertEqual(z['gain'],27)
        self.assertEqual(set(plan),{'17'})
    def test_clock_sources(self):
        self.assertEqual(replay.source_for(None,'a'),'a')
        self.assertEqual(replay.source_for('light','a'),'early_a')
        self.assertEqual(replay.source_for('catch_later','g'),'clock_g')
        self.assertEqual(replay.source_for('lead_first','k'),'advance_k')
        self.assertEqual(replay.source_for('nominal','k'),'memory_k')
    def test_second_time_needs_first(self):
        cfg={'spec':{'ramp':{},'coast':{'coef':[1.]}},'early':[],'schedule':{'13':sg.sp.node('light')}}
        fn=lambda h,p:([0.2],'light')
        q=SimpleNamespace(tick=13,student=[.7])
        h=[(SimpleNamespace(tick=j),[],None)for j in range(13)]
        with patch.object(sg.bank,'program_table',return_value={'light':fn}),patch.object(
             sg.bank,'clock',return_value={'light':13}),patch.object(sg.crossed,'program',return_value=fn),patch.object(
             sg.lead,'program',return_value=fn),patch.object(sg.sp,'point',return_value={}),patch.object(
             sg.improve36,'eligible',return_value=True):
            act=sg.actor(cfg)
            with patch.object(sg.improve37,'eligible',return_value=False):
                self.assertEqual(act(h,q),(q.student,None))
            with patch.object(sg.improve37,'eligible',return_value=True):
                self.assertEqual(act(h,q),([0.2],'light'))
    def test_never_look_up_teacher(self):
        rows=cases();a=sg.train(rows)
        for r in rows:r['teacher']=object()
        self.assertEqual(sg.train(rows),a)
if __name__=='__main__':unittest.main()
