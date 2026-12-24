"""Local coverage checks. Never dispatch a simulator, read a test set or submit a job."""
import csv
import io
import json
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from itertools import product
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import contract as t, coverage_design as p, coverage_report as rep, curriculum as run
from . import curriculum_source as source, learn, space
from .test_curriculum_design import sample_roles
from .test_evidence import fixture_row
from .test_learn import EXPERIMENT, history, visit
from .test_runner import record

OK=dict(n=10,hits=9,failed=0,physical=0)


def step(d,r,miss=()):
    return p.expansion(d,r,OK,{k:dict(OK,hits=8) if k in miss else OK for k in p.active(d)})[0]


@skipUnless(space.CENTER_ONLY,'requires center profile')
class CoverageSpec(TestCase):
    def test_hybrid96_uses_same_coverage_tasks_and_pins_all_worker_counts(self):
        def env(panel,*,workers):
            return dict(runtime=dict(workers=workers),design=dict(workers=workers))
        with patch.object(run,'publish'),patch.object(t,'identity',side_effect=env):
            a,old=run.seal('check',expanded=True)
            b,new=run.seal('check',expanded=True,hybrid=True)
            self.assertEqual(old,new)
            self.assertEqual(a['design']['workers'],48)
            self.assertEqual(run.study_design(False,False)['workers'],48)
            self.assertEqual(b['design'],dict(a['design'],workers=96))
            self.assertEqual(b['environment'],env(None,workers=96))
            self.assertEqual(b['start'],source.MODEL)
            self.assertEqual(b['design']['rounds'],12)
            self.assertNotEqual(a['id'],b['id'])
            with self.assertRaises(ValueError):run.seal('check',hybrid=True)
        with patch.object(t,'identity',return_value=env(None,workers=48)):
            with self.assertRaisesRegex(ValueError,'allocation mismatch'):
                run.seal('check',expanded=True,hybrid=True)

    def test_geometry_is_exact_and_preserves_existing_strata(self):
        self.assertEqual(sum(p.AREA.values()),100)
        self.assertEqual(len(p.CELLS),28)
        self.assertEqual(Counter(z for cell in p.CELLS.values() for z in cell['tiles']),
                         dict.fromkeys(p.TILES,1))
        for k,old in p.old.CELLS.items():
            a,b,u,v=old['bounds']
            self.assertEqual(p.AREA[k],4)
            for z in p.CELLS[k]['tiles']:
                x,y,s,h=p.TILES[z]['bounds']
                self.assertTrue(a<=x<y<=b and u<=s<h<=v)
        for corner in p.CORNERS:
            self.assertEqual([p.AREA[corner+str(i)] for i in (1,2,3)],[1,3,5])
        coords=set()
        for t0 in p.TILES.values():
            a,b,u,v=t0['bounds']
            self.assertEqual((b-a,v-u),(12.5,25))
            coords.add((a,u))
        self.assertEqual(coords,set(product([2187.5+12.5*i for i in range(10)],
                                            [1325+25*i for i in range(10)])))

    def test_adjacent_bands_and_corner_chain(self):
        d=p.depths()
        nxt=step(d,1,['fast1'])
        self.assertEqual((nxt['long_fast'],nxt['short_fast'],nxt['long_slow']),(0,0,1))
        nxt=step(nxt,2,['long_slow1'])
        self.assertEqual((nxt['long_fast'],nxt['long_slow'],nxt['short_slow']),(1,1,2))
        self.assertEqual(step(d,12),d)
        m=dict.fromkeys(p.active(d),OK)
        for item in (dict(OK,failed=1),dict(OK,physical=1),dict(OK,n=9)):
            self.assertEqual(p.expansion(d,1,item,m)[0],d)
        with self.assertRaises(ValueError):p.active(dict(d,short_fast=2))
        fit=p.sample(d,1,'fit',prior=p.PRIOR)
        roles=sample_roles(fit,['fast1'])
        snap=p.observe(d,1,fit,roles,[],'A')
        self.assertEqual(snap['next_depths'],step(d,1,['fast1']))
        self.assertIn('fast1',snap['blockers']['long_fast'])
        with self.assertRaises(ValueError):p.observe(d,1,fit,roles,[],'B')

    def test_quotas_and_determinism(self):
        registry=set()
        panel=p.sample(p.depths(3),0,'evaluation')
        self.assertEqual(Counter(x['tile']for x in panel),dict.fromkeys(p.TILES,12))
        t.claim(panel,registry)
        d=p.depths()
        prior=p.PRIOR.copy()
        for r in range(1,13):
            keys=p.active(d)
            fit=p.sample(d,r,'fit',prior=prior)
            self.assertEqual(fit,p.sample(d,r,'fit',prior=prior))
            hold=p.sample(d,r,'hold',prior=prior)
            groups=dict.fromkeys(keys,'core')
            admit=p.sample(d,r,'admit',groups,prior=prior)
            self.assertEqual((len(fit),len(hold),len(admit)),(320,32,max(192,12*len(keys))))
            for rows in (fit,hold,admit):
                t.claim(rows,registry)
                self.assertEqual(set(x['cell'] for x in rows),set(keys))
                for row in rows:
                    a,b,u,v=p.TILES[row['tile']]['bounds']
                    self.assertTrue(a<=row['range_km']<b and u<=row['speed_mps']<v)
            self.assertGreaterEqual(min(Counter(a['cell']for a in admit).values()),12)
            self.assertGreaterEqual(min(Counter(a['cell']for a in fit).values()),10)
            self.assertEqual(len(set(a['tile'] for a in fit)),sum(p.AREA[k] for k in keys))
            for row in fit:prior[row['cell']]+=1
            with self.assertRaises(ValueError):p.allocate(d,r,'fit',prior)
            d=step(d,r)
        self.assertEqual(len(p.active(d)),28)
        self.assertEqual(sum(prior.values()),1920+12*320)
        self.assertEqual(min(prior.values()),107)
        with self.assertRaises(ValueError):t.claim(panel,registry)

    def test_cumulative_deficit_and_bounded_oversampling(self):
        d=p.depths(3)
        prior=p.PRIOR.copy()
        prior['long1']+=320
        q=p.allocate(d,2,'fit',prior)
        self.assertEqual(q['long1'],10)
        self.assertGreater(q['fast1'],q['long1'])
        self.assertEqual(q['r00v00'],10)
        with self.assertRaises(ValueError):p.allocate(p.depths(),2,'fit',dict(prior,fast3=1,long1=319))
        self.assertEqual(p.allocate(d,1,'fit',p.PRIOR),p.allocate(d,1,'fit',dict(reversed(list(p.PRIOR.items())))))
        for r in range(1,13):
            d2=step(p.depths(),1)
            counts=p.allocate(d2,r,'fit',dict(p.PRIOR,fast1=320*(r-1)))
            self.assertLessEqual(counts['long_fast1'],13)

    def test_all_geometrically_valid_frontiers(self):
        n=0
        prior=dict(p.PRIOR)
        prior['fast1']+=10*320
        for axes in product(range(1,4),repeat=4):
            sides=dict(zip(p.SIDES,axes))
            limits=[range(1+min(sides[i],sides[j])) for i,j in p.CORNERS.values()]
            for corners in product(*limits):
                d={**sides,**dict(zip(p.CORNERS,corners))}
                cells=p.active(d)
                for split,floor,budget in [('fit',10,320),('hold',1,32),('admit',12,max(192,12*len(cells)))]:
                    q=p.allocate(d,11,split,prior)
                    self.assertEqual(set(q),set(cells))
                    self.assertEqual(sum(q.values()),budget)
                    self.assertGreaterEqual(min(q.values()),floor)
                nxt=step(d,11)
                self.assertTrue(all(0<=nxt[k]-d[k]<=1 for k in d))
                self.assertTrue(all(nxt[k]<=min(d[i],d[j]) for k,(i,j) in p.CORNERS.items()))
                n+=1
        self.assertEqual(n,3879)

    def test_area_scaling_and_no_match_for_unlabelled_tasks(self):
        rows=[(i,key,j,str(j),False,None,None) for i in (1,2)
              for j,key in enumerate(('fast1','short_fast1','short_fast3'))]
        weights=learn._weights(rows,2,True,region_area=p.AREA)
        learn.np.testing.assert_allclose(weights,[.2,.05,.25]*2)
        with self.assertRaises(ValueError):learn._weights(rows,2,True,region_area={'fast1':4})
        spec=deepcopy(learn.SPEC)
        for key in ('bc','dagger'):spec[key]['steps']=2
        spec['optimizer'].update(eval_every=1,batch=8)
        with patch.object(learn,'SPEC',spec):
            data=history()
            for item in data:item['cell']='r00v00'
            bc=learn.fit(data,None,0,EXPERIMENT)[0]
            for g in range(1,12):
                for j,split in enumerate(('fit','hold')):
                    data.append(dict(visit(6+2*g+j,split,parent=bc,generation=g),cell='r00v00'))
            root=learn.fit(data,bc,11,EXPERIMENT)[0]
            for i,(split,key,ok) in enumerate([('fit','fast1',True),('fit','short_fast1',False),
                                               ('hold','fast1',True)]):
                data.append(dict(visit(30+i,split,ok,parent=root,generation=12),cell=key,
                                 tile=p.CELLS[key]['tiles'][0]))
            with patch.object(source,'SEQ_ID',EXPERIMENT),patch.object(source,'MODEL',root['sha256']):
                model,diag=learn.fit(data,root,12,'b'*64,import_center=(EXPERIMENT,root['sha256']),
                                     region_area=p.AREA)
            self.assertEqual(model['fit_identity']['region_area_sha256'],t.digest(p.AREA))
            self.assertEqual([x['used']for x in diag['visits']],[25,0,25])
            self.assertNotIn('short_fast1',diag['weights']['train_plan']['support'])
            with self.assertRaisesRegex(ValueError,'region weighting changed'):
                learn.fit(data,model,13,'b'*64)

    def test_resume_and_reject_mixed_label_evidence(self):
        d=p.depths()
        fit=p.sample(d,1,'fit',prior=p.PRIOR)
        hold=p.sample(d,1,'hold',prior=p.PRIOR)
        batch=[]
        visits=[]
        for item in fit+hold:
            data=dict(row=dict(hit=False),labels=[(0,0,0,'FEASIBLE_HOLD')]*2)
            batch.append(dict(item,student=data,teacher=data))
            visits.append(dict(case_id=item['case']['case_id'],split=item['split'],cell=item['cell'],
                               tile=item['tile'],teacher_hit=False,student_hit=False,raw=2,
                               used=0,plan=0,correction=0))
        diag=dict(visits=visits,per_round={'12_fit':dict(flights=320,raw_labels=640),
                 '12_hold':dict(flights=32,raw_labels=64)},
                 weights={k:dict(support={}) for k in ('train_plan','train_correction')})
        rep.check_labels(batch,diag,12)
        snap=p.observe(d,1,fit,sample_roles(fit),[],'A')
        self.assertTrue(all(row['no_labels'] for row in rep.summarize(diag,1,snap)))
        visits[1]['used']=1
        with self.assertRaises(ValueError):rep.check_labels(batch,diag,12)
        frozen=json.loads(t.c.encode(t.ca.json_value(snap)))
        self.assertEqual(p.sample(snap['next_depths'],2,'fit',prior=snap['fit_totals']),
                         p.sample(frozen['next_depths'],2,'fit',prior=frozen['fit_totals']))

    def test_full_single_policy_schedule_and_report(self):
        self._schedule(False)

    def test_stalled_high_speed_must_not_drop_corners_from_evaluation(self):
        self._schedule(True)

    def test_full_hybrid_schedule_including_three_resets(self):
        self._schedule(False,hybrid=True)

    def _schedule(self,blocked,hybrid=False):
        study=object.__new__(run.Curriculum)
        study.scheme,study.expanded=p,True
        study.hybrid,study.pool=hybrid,None
        study.history,study.trajectory,study.training=[],[],[]
        study.registry=set()
        study.depths=p.depths()
        study.key=t.digest('coverage-synthetic')
        study.latest=study.champion=study.start=dict(sha256=source.MODEL)
        study.collectors={}
        study.total=0
        study.verify=False
        study.panel=p.sample(p.depths(3),0,'evaluation')
        t.claim(study.panel,study.registry)
        store={}
        study.save=lambda name,obj:store.update({name:deepcopy(obj)})
        def explore(pool,key,r,actor,visits,verify):
            self.assertTrue(hybrid)
            self.assertEqual(actor,study.behavior['sha256'])
            self.assertEqual(len(visits),320)
            self.assertTrue(all(x['split']=='fit' and x['generation']==11+r for x in visits))
            self.assertTrue(all(x['student']['row']['controller']['policy_sha256']==actor for x in visits))
            self.assertNotIn(f'r{r:02d}_admit',store)
            return dict(flights=80,evidence=t.digest(['evidence',r]),
                        summary=dict(references=16,branches=64,skipped=0,positive=0,negative=1,
                                     zero=63,trainable=1,rescued=0,lost=0))
        def fit(r):
            key=t.digest(['synthetic',r])
            diag=dict(visits=[dict(case_id=x['case']['case_id'],split=x['split'],cell=x['cell'],tile=x['tile'],
                                   teacher_hit=True,student_hit=True,raw=25,used=25,plan=1,correction=24)
                              for x in study.trajectory[-352:]],
                      weights={k:dict(support={}) for k in ['train_plan','train_correction']})
            if hybrid:
                self.assertEqual(study.improvement['batch']['evidence'],t.digest(['evidence',r]))
                diag['return_updates']=dict(plan={},correction={})
            store[f'r{r:02d}.json']=dict(diagnostics=diag)
            return dict(sha256=key)
        study.fit=fit
        def fly(tag,points,models,collect=False):
            study.total+=len(points)*len(models)
            store[tag]=True
            if tag=='evaluation':
                self.assertEqual(set(models),{'champion'})
                return {'champion':[dict(row=fixture_row(a,'champion',store['frozen.json'],hit=i!=1))
                                   for i,a in enumerate(points)]}
            out={}
            for m,model in models.items():
                out[m]=[dict(row=record(point,m!='candidate' and not (blocked and point['cell']=='fast1'
                                and m in ('student','retained')),model['sha256'] if model else None))
                        for point in points]
                if m=='teacher':
                    for s in out[m]:del s['row']['controller']['policy_sha256']
            return out
        study.fly=fly
        with patch.object(run.return_batch,'run',side_effect=explore), \
                patch.object(run,'file_sha256',return_value='synthetic'),redirect_stdout(io.StringIO()), \
                patch.object(t.c,'read',side_effect=lambda f:store[f.name]):
            for r in range(1,13):study.advance(r)
        expected=p.depths(3)
        if blocked:expected.update(fast=1,short_fast=0,long_fast=0)
        self.assertEqual(study.depths,expected)
        self.assertTrue(all(e['champion_after']==source.MODEL for e in study.history))
        self.assertLessEqual(study.total+p.EVAL_N,run.return_learning.SPEC['max_flights'] if hybrid else p.MAX_FLIGHTS)
        frozen=dict(experiment=study.key,history_sha=t.digest(study.history),applied=source.MODEL,
                    models=dict(champion=source.MODEL),depths=study.depths,accepted=[],
                    teacher_sha=t.c.teacher_model()['sha256'],panel_sha=t.digest(study.panel))
        if hybrid:
            frozen.update(hybrid=True,return_protocol=t.digest(run.return_learning.SPEC))
            self.assertEqual([e['generation'] for e in study.history if e['lineage']['rollback']],[4,7,10])
        store['frozen.json']=frozen
        rows=run.outcome(fly('evaluation',study.panel,dict(champion=study.champion)))
        files=rep.render(study.panel,rows,study.history,frozen)
        stats={x['group']:x for x in csv.DictReader(io.StringIO(files['results.csv'].decode()))}
        self.assertEqual(stats['all']['hits'],'1199')
        self.assertEqual(stats['corners']['n'],'432')
        if blocked:
            self.assertEqual(stats['unopened']['n'],str(26*12))
            self.assertEqual(stats['opened']['n'],str(74*12))
        else:
            self.assertEqual(stats['opened']['n'],'1200')
            self.assertNotIn('unopened',stats)
        self.assertNotIn('paired.csv',files)
        self.assertEqual('return_learning.csv' in files,hybrid)
        self.assertEqual(len(files['training_tiles.csv'].splitlines()),1201)
        with self.assertRaises(ValueError):rep.render(study.panel,dict(rows,start=[]),study.history,frozen)
        with self.assertRaises(ValueError):rep.render(study.panel,{'champion':rows['champion'][:-1]},study.history,frozen)
        study.history[3]['fit_totals']['fast1']+=1
        with self.assertRaises(ValueError):rep.validate_history(study.history,dict(frozen,history_sha=t.digest(study.history)))
