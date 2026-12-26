"""Two real sampler batches with synthetic flight scores, including a sign reversal."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import return_memory as m, return_batch as b, return_learning as rl, open_report
from .contract import c, digest, pc
from .test_curriculum_return_batch import H, mock_fit


@skipUnless(b.OPEN, 'requires open curriculum')
class Memory(TestCase):
    def test_relabel_across_rollback_and_sealed_replay(self):
        a,second = mock_fit(n=25),mock_fit(2,25)
        other='5'*64
        for p in second:
            p['student']['row']['controller']['policy_sha256']=other
        lookup={x['case']['case_id']:x['student'] for x in a+second}
        def fly(case,h,u):
            data=deepcopy(lookup[case['case_id']])
            # The new policy hits old cases, so yesterday's good intervention is bad.
            row=data['row']
            if h==other and case['scenario']['seed']<58104000:
                row['controller']['policy_sha256']=other
                row.update(hit=not u,G=-.75 if u else 1.,
                           failure_category='COMPLETED_MISS' if u else 'COMPLETED_HIT')
            elif u:
                row.update(hit=True,G=1.,failure_category='COMPLETED_HIT')
            dec=[dict(obs=x[0],prev=None if not i else data['plans'][i-1][1],action=data['plans'][i][1])
                 for i,x in enumerate(data['labels'])]
            result=dict(data=data,decisions=dec)
            return dict(result,sha256=digest(result))
        def delta(x,y,*_):
            return dict(advantage=y['data']['row']['G']-x['data']['row']['G'],
                        request_changed=True,execution_changed=True)
        with TemporaryDirectory() as root, patch.object(b,'ROOT',Path(root)), \
             patch.object(b.roll,'simulate',side_effect=fly) as sim,patch.object(b.roll,'verify'), \
             patch.object(b.roll,'paired',side_effect=delta), ThreadPoolExecutor(2) as pool, \
             redirect_stdout(StringIO()):
            queue=[]
            one=b.run(pool,'c'*64,1,H,a,bank=queue)
            self.assertEqual((one['flights'],len(queue)),(80,14))
            self.assertEqual(one['memory']['rows'],[])
            rl.validate_visits(a,12,one)
            saved=deepcopy(queue)
            args=(pool,'c'*64,2,other,second)
            two=b.run(*args,bank=queue)
            metrics=two['summary']['memory']
            self.assertEqual((metrics['lost'],metrics['trainable'],metrics['negative']),(4,4,4))
            self.assertEqual((two['flights'],sim.call_count),(88,168))
            self.assertEqual(metrics['before'],one['summary']['memory']['after'])
            rl.validate_visits(a+second,13,two)
            self.assertTrue(all(x['advantage']==-1.75 for x in two['examples'][-4:]))
            fresh=c.read(Path(root)/'returns/r02/jobs.json')['selected']
            self.assertEqual(fresh,b.design(second,other,2)[0])
            self.assertEqual(two['summary']['branches'],64)
            self.assertEqual(two['summary']['skipped'],0)
            expected=[dict(case=s['case'],collector=other,
                           reference=b._outcome(dict(data=lookup[s['case']['case_id']])))
                      for s in fresh if s['student_hit']][:2]
            self.assertEqual(two['memory']['sentinels'],expected)
            self.assertEqual(len(expected),2)
            for row in two['memory']['rows']:
                self.assertEqual(row['collector'],other)
                self.assertTrue(row['reference']['hit'])
                self.assertEqual(row['reference']['G'],1.)
                self.assertFalse(lookup[row['case']['case_id']]['row']['hit'])
            self.assertEqual(two,b.run(*args,bank=deepcopy(saved),verify=True))
            self.assertEqual(168,sim.call_count)
            bad=deepcopy(two)
            bad['examples'][-1]['advantage']=1.75
            with self.assertRaises(ValueError):rl.validate_visits(a+second,13,bad)
            for mutate in (lambda m:m['sentinels'].reverse(),
                           lambda m:m['sentinels'].pop(),
                           lambda m:m['sentinels'][0].update(collector=H),
                           lambda m:m['sentinels'][0]['reference'].update(dD_km=12.),
                           lambda m:m['rows'][0]['reference'].update(G=.5),
                           lambda m:m['rows'][0].pop('reference')):
                bad=deepcopy(two)
                mutate(bad['memory'])
                with self.assertRaises(ValueError):rl.validate_visits(a+second,13,bad)
                bad['summary']['memory']['sha256']=digest(bad['memory'])
                with self.assertRaises(ValueError):rl.validate_visits(a+second,13,bad)
            with self.assertRaises(ValueError):rl.validate_visits(second,13,two)
            with self.assertRaises(ValueError):b.run(*args,bank=[],verify=True)
            path=Path(root)/'returns/r02/retest/m0.json.gz'
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):b.run(*args,bank=deepcopy(saved))
            self.assertEqual(168,sim.call_count)

    def test_sentinels_follow_available_fresh_hits_only(self):
        fit=mock_fit(n=25)
        current={p['case']['case_id']:p for p in fit}
        for n in (0,1,len(fit)):
            for i,p in enumerate(fit):
                p['student']['row'].update(hit=i<n,G=1. if i<n else -.5,
                    failure_category='COMPLETED_HIT' if i<n else 'COMPLETED_MISS')
            selected=b.select(fit,H,1)
            cases=[s['case'] for s in selected if s['student_hit']][:2]
            self.assertEqual(len(cases),min(n,2))
            points=[dict(case=case,collector=H,
                         reference=b._outcome(dict(data=current[case['case_id']]['student'])))
                    for case in cases]
            for p in points:
                p['reference']['wall_s']=12.
            memory=dict(rows=[],sentinels=points)
            batch=dict(memory=memory,round=1,actor=H,examples=[],
                       summary=dict(references=16,trainable=0,memory=dict(references=0,sha256=digest(memory))))
            m.validate_sources({},batch,12,current=current)
            del memory['sentinels']
            batch['summary']['memory']['sha256']=digest(memory)
            with self.assertRaises(ValueError):m.validate_sources({},batch,12,current=current)

    def test_legacy_donor_reconstruction_requires_explicit_shared_cap(self):
        bank=[dict(origin=1,case=p['case'],index=0,group='both_miss',
                   actions=[[.5]*6],last=0,visits=0) for p in mock_fit()[:4]]
        fresh,jobs=b.design(mock_fit(2,25),H,2)
        before=deepcopy(fresh)
        self.assertEqual(len(m.schedule(bank,2,fresh,jobs,80)),4)
        self.assertEqual(len(jobs),76)
        donors=[s for s in fresh if any(t['skipped']=='reserved_for_retest' for t in s['trials'])]
        self.assertEqual(len(donors),8)
        self.assertTrue(all(s['group']=='both_miss' and s['actual_period']!='late' for s in donors))
        fresh,jobs=b.design(mock_fit(2,25),H,2)
        self.assertEqual(len(m.schedule(bank,2,fresh,jobs,b.MAX_EXTRA)),4)
        self.assertEqual(len(jobs),84)
        self.assertEqual(fresh,before)

    def test_skip_and_project_on_current_state(self):
        base=[.6]*3+[.5]*3
        entry=dict(index=13,proposal=[.9]*3+[1.]*3)
        d=dict(action=base,prev=base)
        ref=dict(decisions=[d]*13)
        self.assertEqual(m.project(entry,ref)['status'],'unreached')
        ref['decisions'].append(d)
        u=m.project(entry,ref)['intervention']['action']
        self.assertEqual([i for i in range(6) if u[i]!=base[i]],[1,4])
        self.assertTrue(all(abs(a-b)<=limit+1e-12 for a,b,limit in zip(u,base,pc.DELTA)))
        self.assertEqual(m.project(dict(entry,proposal=base),ref)['status'],'unchanged')

    def test_queue_does_not_forget_and_rotates(self):
        bank=[dict(origin=1,case=p['case'],index=0,group='both_miss',
                   actions=[[.5]*6,[.6]*6],last=0,visits=0) for p in mock_fit()[:8]]
        seen=[]
        for r in (2,3,4):
            chosen=m.schedule(bank,r,[],{},80)
            seen.append({x['case']['case_id'] for x in chosen})
            self.assertEqual(chosen[0]['proposal'],[.6 if r==4 else .5]*6)
            bank=m.advance(bank,r,chosen,[])
        self.assertFalse(seen[0]&seen[1])
        self.assertEqual(seen[0],seen[2])
        for item in bank:item['case']['split']='admit'
        with self.assertRaises(ValueError):m.schedule(bank,5,[],{},80)

    def test_memory_flight_ledger(self):
        from .test_open_report import returns_for
        rec=returns_for(2)
        s=rec['summary']
        s['memory']=dict(references=0,branches=0,positive=0,negative=0,zero=0,
            trainable=0,rescued=0,lost=0,added=0,size=0,statuses={},eligible_by_head={},
            before=digest([]),after=digest([]),sha256=digest('test'))
        self.assertEqual(open_report._check_returns(rec,2),80)
        s['memory'].update(references=1,statuses={'unreached':1})
        with self.assertRaises(ValueError):open_report._check_returns(rec,2)
        rec['flights']=81
        self.assertEqual(open_report._check_returns(rec,2),81)
        s['memory'].update(references=4,branches=4,zero=4,statuses={'zero':4})
        rec['flights']=88
        self.assertEqual(open_report._check_returns(rec,2),88)
        s['memory'].update(references=5,statuses={'zero':4,'unreached':1})
        rec['flights']=89
        with self.assertRaises(ValueError):open_report._check_returns(rec,2)
