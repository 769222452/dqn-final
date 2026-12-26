"""Interface-only checks. All outcome rows are synthetic, and no dynamics are called."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from concurrent.futures import Future
import json
import gzip
from contextlib import redirect_stdout
import io
from . import run, space, contract as t, flights
from .test_space import record as fit_record
from .test_evidence import fixture_row

def record(x,hit=True,actor=None):
    a=x['case']
    return dict(case_id=a['case_id'],level='L2',scenario_id=a['scenario_id'],seed=a['scenario']['seed'],
                target_range_km=x['range_km'],target_speed_mps=x['speed_mps'],
                dD_km=0. if hit else 9.,dV_mps=0.,t_end=1200.,failed=False,hit=hit,physical_violation=False,
                G=1. if hit else -.5,min_margin=.02,n_switches=8,evidence_stats={'nominal_audit_rejections':0},
                controller=dict(morph=True,policy_sha256=actor),
                failure_category='COMPLETED_HIT' if hit else 'COMPLETED_MISS')

class Checks(TestCase):
    def test_disjoint_seeds(self):
        seen=set()
        for split,n in [('fit',160),('hold',32),('admit',192),('refresh',3360),('final',672),('search',96)]:
            for i in range(14) if split in ('fit','hold','admit') else [0]:
                batch=t.cases([dict(range_km=2.,speed_mps=1.)]*n,i,split)
                seeds={s for s,xy in t.indexes(batch)}
                self.assertEqual(len(seeds),n)
                self.assertTrue(seeds.isdisjoint(seen))
                seen.update(seeds)

    def test_gate_and_denominator(self):
        initial=space.initialize()
        draws=space.propose(initial,0,160,'fit')
        state=space.advance(initial,0,[fit_record(p,i,teacher=True) for i,p in enumerate(draws)],None)
        items=t.cases(space.propose(state,0,192,'admit',focus=[p['cell'] for p in draws]),0,'admit')
        a=[record(x,i!=0)for i,x in enumerate(items)]
        b=[record(x)for x in items]
        self.assertTrue(t.gate(items,a,b,state)['accepted'])
        self.assertFalse(t.gate(items,b,a,state)['accepted'])
        self.assertFalse(t.gate(items,a,a,state)['accepted'])
        with self.assertRaises(ValueError):t.gate(items,a,b[:-1],state)
        with self.assertRaises(ValueError):t.gate(items,a,b[::-1],state)
        b[1]=dict(b[1],physical_violation=True)
        self.assertIn('NEW_PHYSICAL_EVENT',t.gate(items,a,b,state)['reasons'])

    def test_block_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            name=flights.pack(root,0,{'a':b'x'})
            self.assertEqual(flights.manifest(root),[name])
            (root/name).write_bytes(b'bad')
            with self.assertRaises(ValueError):flights.manifest(root)

    def test_no_duplicate_or_bad_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            d=dict(row={'seed':1})
            entry=dict(key='ok',name='a',case={},actor=None,mode='relabel',body_hash=t.digest(d),data=d)
            name=flights.pack(root,0,{'a':gzip.compress(json.dumps(entry).encode())})
            jobs={'a':({},None,'relabel')}
            args=((root/name).read_bytes(),'ok',jobs,{},False)
            with patch.object(flights,'check_flight'):
                flights.unpack(*args)
                with self.assertRaises(ValueError):flights.unpack(*args)
                with self.assertRaises(ValueError):flights.unpack(args[0],'wrong',jobs,{},False)

    def test_full_schedule_synthetic(self):
        """Check policy rollback, cohort continuity, report and closure without any simulator."""
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'ROOT',Path(tmp)), redirect_stdout(io.StringIO()):
            root=Path(tmp)
            t.save(root/'sealed.json',t.cases(space.independent(),0,'final'))
            fake=dict(id='x'*64,independent_manifest=t.file_sha256(root/'sealed.json'))
            def policy(g):return dict(sha256=f'{g+1:064x}')
            archived_phase=flights.phase
            class SyntheticPool:
                def submit(self,fn,key,name,case,h,mode,collect):
                    frozen=t.c.read(root/'frozen.json')
                    row=fixture_row(dict(case=case),name.split('.')[0],frozen)
                    data=dict(row=row)
                    payload=dict(key=key,name=name,case=case,actor=h,mode=mode,
                                 body_hash=t.digest(data),data=data)
                    task=Future()
                    task.set_result((gzip.compress(t.c.encode(payload),mtime=0),data,0))
                    return task
            def phase(pool,key,tag,points,actors,collect=False):
                if tag=='independent':
                    with patch.object(flights,'ROOT',root),patch.object(flights,'model'),\
                         patch.object(flights,'publish_model',lambda p:p and p['sha256']):
                        return archived_phase(SyntheticPool(),key,tag,points,actors,collect)
                t.save(root/'packets'/tag/'receipt.json',dict(n=len(actors)*len(points)))
                return {name:[dict(row=record(x,True,p['sha256']if p else None))for x in points]
                        for name,p in actors.items()}
            with patch.object(flights,'phase',phase),patch.object(run.Study,'fit',lambda self,g:policy(g)),\
                 patch.object(run,'templates',lambda:{m:dict(sha256=h) for m,h in t.HIST.items()}),\
                 patch.object(run,'shifted',lambda p,q,k:p):
                study=run.Study(fake,object())
                study.generations()
                self.assertEqual(study.incumbent,policy(0))
                if space.CENTER_ONLY:
                    with self.assertRaises(ValueError):
                        study.rewards()
                    study.freeze()
                else:
                    study.rewards()
                study.evaluate()
                self.assertEqual(study.models['dagger'],policy(0))
                self.assertTrue((root/'report/manifest.json').exists())
                self.assertLessEqual(study.total,t.SPEC['budgets']['total'])
                self.assertFalse(any(h['accepted'] for h in study.history[1:]))
                self.assertEqual(study.history,t.c.read(root/'history.json'))
                self.assertEqual(t.digest(study.history),t.c.read(root/'frozen.json')['decisions'])
                if space.CENTER_ONLY:
                    self.assertEqual(study.total,13040)
                    self.assertEqual(study.history[-1]['stage'],'DAgger')
                    self.assertEqual(study.history[-1]['map_generation'],12)
                    self.assertTrue(study.history[-1]['observations']['stop'])
                    self.assertFalse((root/'targets/13_search.json').exists())
                else:
                    self.assertIsNone(study.history[-1]['observations'])
                    self.assertEqual(study.history[-1]['map_generation'],study.history[-2]['generation'])
                self.assertFalse((root/'report/maps/g13.svg').exists())
                self.assertEqual(t.c.read(root/'report/manifest.json')['aliases'],{'dagger':'bc'})
                t.save(root/'identity.json',fake)
                inventory=run.hashes(root)
                t.save(root/'complete.json',dict(experiment=fake['id'],flights=study.total,files=inventory))
                # This synthetic pool emits rows only, without trajectories.
                with patch.object(flights,'check_flight'):
                    run.main('verify')
                self.assertEqual(inventory,run.hashes(root))
                frozen=t.c.read(root/'frozen.json')
                frozen['models']['dagger']='e'*64
                with self.assertRaisesRegex(ValueError,'independent job identities'):
                    flights.archived_panel(root,frozen)

    def test_adopted_student_gets_a_collection_before_soft_stop(self):
        # Reproduce a stalled collector and a 0/192 -> 192/192 candidate at g6.
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'ROOT',Path(tmp)), redirect_stdout(io.StringIO()):
            def policy(g):return dict(sha256=f'{g:064x}')
            def phase(pool,key,tag,points,actors,collect=False):
                g=int(tag[1:3])
                def row(x,name,m):
                    hit=x['cell']=='r03v04' if name=='teacher' else g==6 and name=='candidate'
                    return dict(row=record(x,hit,m['sha256'] if m else None))
                return {name:[row(x,name,m) for x in points] for name,m in actors.items()}
            with patch.object(flights,'phase',phase),patch.object(run.Study,'fit',lambda self,g:policy(g)):
                study=run.Study(dict(id='a'*64,independent_manifest='b'*64),None)
                study.generations()
                accepted=study.history[6]
                self.assertTrue(accepted['observations']['coverage_stalled'])
                self.assertTrue(accepted['accepted'])
                self.assertFalse(accepted['observations']['stop'])
                self.assertEqual(accepted['observations']['stagnant'],0)
                self.assertEqual(accepted['candidate_metrics']['hits'],192)
                self.assertEqual(accepted['parent_metrics']['hits'],0)
                self.assertEqual(study.history[7]['collector'],accepted['model'])
                self.assertEqual(study.history[-1]['generation'],9)
                self.assertEqual(study.stop,'NO_NEW_COVERAGE_AFTER_GLOBAL_PASS')

    def test_hard_limit_still_applies_after_acceptance(self):
        actor='a'*64
        state=dict(generation=space.LIMIT,policy_hash=actor,stagnant=5,
                   history=[dict(stage='fit',generation=space.LIMIT,policy_hash=actor,coverage_stalled=True)])
        updated=space.after_admission(state,'b'*64)
        self.assertTrue(updated['stop'])
        self.assertEqual(updated['policy_hash'],actor)
        with self.assertRaises(ValueError):space.after_admission(updated,'c'*64)
