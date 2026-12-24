"""Synthetic checks of sampling boundaries, expansion and rolling model roles."""
from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase, skipUnless
from unittest.mock import patch
from . import contract as t, curriculum_design as plan, space
from .test_runner import record


def sample_roles(fit,miss=(),actor="A"):
    out={k:[] for k in ('teacher','student','retained')}
    for p in fit:
        teacher=record(p)
        del teacher['controller']['policy_sha256']
        out['teacher'].append(dict(row=teacher))
        out['student'].append(dict(row=record(p,True,'B')))
        out['retained'].append(dict(row=record(p,p['cell'] not in miss,actor)))
    return out


@skipUnless(space.CENTER_ONLY,'requires center')
class CourseTests(TestCase):
    def test_equal_area_and_no_overlap(self):
        cells=plan.grid()
        self.assertEqual(len(cells),16)
        for k,x in cells.items():
            a,b,u,v=x['bounds']
            self.assertEqual((b-a)*(v-u),1250.)
            for j,c in cells.items():
                s,e,l,h=c['bounds']
                self.assertTrue(k==j or min(e,b)<=max(s,a) or min(h,v)<=max(l,u))
        self.assertEqual(cells['short1']['bounds'],[2212.5,2225,1400,1500])
        self.assertEqual(cells['fast3']['bounds'],[2225,2275,1550,1575])
        seen=set()
        t.claim(plan.sample(plan.depths(),0,'evaluation'),seen)
        for r in range(1,13):
            d={s:1+(r+i)%3 for i,s in enumerate(plan.SIDES)}
            for split in ['fit','hold','admit']:
                groups=dict.fromkeys(plan.quotas(d,'admit'),'core') if split=='admit' else None
                p=plan.sample(d,r,split,groups)
                t.claim(p,seen)
                self.assertEqual(len(p),plan.SIZES[split])
                for x in p:
                    self.assertLessEqual(x['depth'],d.get(x['direction'],0))
                    self.assertEqual(x['generation'],11+r)
                    a,b,u,v=cells[x['cell']]['bounds']
                    self.assertTrue(a<=x['range_km']<b and u<=x['speed_mps']<v)
        self.assertEqual(len(seen),2*(672+384*12))
        with self.assertRaises(ValueError): t.claim(plan.sample(plan.depths(3),0,'evaluation'),seen)

    def test_retained_actor_controls_expansion(self):
        d=plan.depths()
        fit=plan.sample(d,1,'fit')
        raw=sample_roles(fit,['slow1'])
        snap=plan.observe(d,1,fit,raw,[],'A')
        self.assertEqual(snap['next_depths'],dict(short=2,long=2,slow=1,fast=2))
        self.assertEqual(snap['groups']['slow1'],'new')
        self.assertNotIn('slow1',snap['protected'])
        with self.assertRaises(ValueError):plan.observe(d,1,fit,raw,[],'B')
        with self.assertRaises(ValueError):plan.observe(d,1,plan.sample(d,1,'hold'),raw,[],'A')
        raw=sample_roles(fit,plan.CENTER)
        self.assertEqual(plan.observe(d,1,fit,raw,[],'A')['next_depths'],d)
        raw=sample_roles(fit)
        k=next(i for i,p in enumerate(fit) if p['cell']=='long1')
        raw['retained'][k]['row'].update(hit=False,physical_violation=True,failed=True)
        self.assertEqual(plan.observe(d,1,fit,raw,[],'A')['next_depths']['long'],1)

    def test_arm_protection_and_preassigned_gate(self):
        d=plan.depths()
        fit=plan.sample(d,1,'fit')
        snap=plan.observe(d,1,fit,sample_roles(fit),[],'A')
        d=snap['next_depths']
        fit=plan.sample(d,2,'fit')
        nxt=plan.observe(d,2,fit,sample_roles(fit,['slow1','slow2']),[snap],'A')
        self.assertEqual(nxt['groups']['slow1'],'historical_mastered')
        pts=plan.sample(d,2,'admit',nxt['groups'])
        receipt=plan.admission(nxt,2,pts)
        self.assertEqual(receipt['insufficient_cells'],[])
        old=[record(x,x['cell']!='fast2')for x in pts]
        new=[record(x)for x in pts]
        k=next(i for i,p in enumerate(pts)if p['cell']=='slow1')
        new[k]=record(pts[k],False)
        gate=t._paired_gate(pts,old,new,receipt)
        self.assertFalse(gate['accepted'])
        self.assertIn('RETENTION_LOSS:cell_slow1',gate['reasons'])
        pts[k]['admission_group']='new'
        with self.assertRaises(ValueError):plan.admission(nxt,2,pts)

    def test_full_schedule_when_every_candidate_rejected(self):
        from . import curriculum as run
        study=object.__new__(run.Curriculum)
        study.history,study.trajectory,study.training=[],[],[]
        study.registry=set()
        study.depths=plan.depths()
        study.latest=study.champion=dict(sha256='retained')
        study.collectors={}
        study.total=0
        study.save=lambda *args:None
        study.fit=lambda r:dict(sha256=str(r))
        def fly(tag,points,models,collect=False):
            study.total+=len(points)*len(models)
            out={}
            for m,model in models.items():
                out[m]=[dict(row=record(p,m!='candidate',model['sha256'] if model else None))for p in points]
                if m=='teacher':
                    for s in out[m]:del s['row']['controller']['policy_sha256']
            return out
        study.fly=fly
        with patch.object(run,'file_sha256',return_value='synthetic'),redirect_stdout(StringIO()):
            for r in range(1,13):study.advance(r)
        self.assertEqual(study.total+4*672,plan.MAX_FLIGHTS)
        self.assertEqual(study.depths,plan.depths(3))
        self.assertTrue(all(h['champion_after']=='retained' for h in study.history))
        self.assertEqual([h['collector'] for h in study.history],['retained']+list(map(str,range(1,12))))
        self.assertEqual(study.latest['sha256'],'12')
        self.assertEqual(len(study.trajectory),12*192)
