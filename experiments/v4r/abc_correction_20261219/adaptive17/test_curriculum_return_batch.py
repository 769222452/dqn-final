"""Synthetic archives and manifests, with the production sampler and pair reducer."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import space, return_batch as b
from .contract import c, digest, pc

H = '3'*64


def mock_fit(r=1,n=4):
    grid = b.grid
    d,prior = grid.depths(),Counter(grid.PRIOR)
    for previous in range(1,r):
        prior.update(grid.allocate(d,previous,'fit',prior))
        if previous%grid.REPEATS==0:
            d = grid.frontier(d,{key:dict(n=count,hits=0) for key,count in prior.items()})
    items = grid.sample(d,r,'fit',prior=prior)
    for i, item in enumerate(items):
        case = item['case']
        s = i%5==0
        row = dict(seed=case['scenario']['seed'],case_id=case['case_id'],hit=s,
                   controller=dict(policy_sha256=H),G=1. if s else -.5,t_end=1200.,
                   failure_category='COMPLETED_HIT' if s else 'COMPLETED_MISS',
                   n_switches=0,range_km=2200.,V_end=1400.,min_margin=.1,
                   physical_violation=False,dD_km=0.,dV_mps=0.,wall_s=30.)
        item.update(student=dict(row=row,plans=[[48*j,[.6]*3+[.5]*3] for j in range(n)],
                                 labels=[[[j]*30] for j in range(n)]),
                    teacher=dict(row=dict(row,controller={},hit=i%3==0)))
    return items


@skipUnless(space.CENTER_ONLY, 'requires center profile')
class Batch(TestCase):
    def test_blind_stratification_and_empty_stratum(self):
        f=mock_fit()
        a,jobs=b.design(f,H,1)
        self.assertEqual((a,jobs),b.design(f[::-1],H,1))
        self.assertEqual(Counter(k['group'] for k in a),b.SPEC['quotas'])
        self.assertEqual(len(jobs),80)
        self.assertEqual(sum(k['index']==0 for k in a),8)
        for p in f:
            p['teacher']['row']['hit']=True
            p['student']['row']['hit']=True
        self.assertEqual(len(b.select(f,H,1)),16)
        self.assertEqual({k['group'] for k in b.select(f,H,1)},{'student_hit'})

    def test_fold_round_and_collector_guards(self):
        for field,value in [('split','hold'),('curriculum_round',2),('generation',11)]:
            f=mock_fit()
            f[-1][field]=value
            with self.assertRaises(ValueError):b.select(f,H,1)
        f=mock_fit()
        with self.assertRaises(ValueError):b.select(f,'4'*64,1)
        with self.assertRaises(ValueError):b.select(f[:-1]+f[:1],H,1)
        f[0]['case']['split']='admit'
        with self.assertRaises(ValueError):b.select(f,H,1)

    def test_proposals_use_executed_box_and_deduplicate_joint_moves(self):
        lo,hi=pc.bounds(c.CFG)
        a=list(b.proposals(0,None,hi.tolist(),False))
        self.assertEqual([t['skipped'] for t in a],['unchanged',None,'unchanged',None])
        prev=[.6]*3+[.5]*3
        trials=list(b.proposals(1,prev,prev,False))
        self.assertAlmostEqual(trials[2]['action'][3]-.5,.1)
        self.assertAlmostEqual(trials[2]['raw'][3]-.5,.2)
        t=list(b.proposals(17,prev,prev,True))[0]
        self.assertEqual(t['action'][:2],prev[:2])
        self.assertGreater(t['action'][5],prev[5])
        self.assertGreater(t['action'][2],prev[2])
        with self.assertRaises(ValueError):list(b.proposals(1,prev,lo.tolist(),True))

    def test_archive_resume_refuses_lost_or_corrupt_flights(self):
        f=mock_fit()
        lookup={p['case']['case_id']:p['student'] for p in f}
        def fly(case,h,intervention):
            s=deepcopy(lookup[case['case_id']])
            if intervention:
                s['row'].update(hit=True,G=1.,failure_category='COMPLETED_HIT')
            dec=[dict(obs=x[0],prev=None if not i else s['plans'][i-1][1],action=s['plans'][i][1])
                 for i,x in enumerate(s['labels'])]
            return dict(data=s,decisions=dec)
        def compare(a,v,*_):
            return dict(advantage=v['data']['row']['G']-a['data']['row']['G'],
                        request_changed=True,execution_changed=True)
        with TemporaryDirectory() as root,patch.object(b,'ROOT',Path(root)), \
             patch.object(b.roll,'simulate',side_effect=fly) as sim,patch.object(b.roll,'verify'), \
             patch.object(b.roll,'paired',side_effect=compare),ThreadPoolExecutor(2) as pool, \
             redirect_stdout(StringIO()):
            args=(pool,'d'*64,1,H,f)
            batch=b.run(*args)
            self.assertEqual(sim.call_count,80)
            self.assertEqual(batch['summary']['rescued'],14)
            self.assertEqual(len(batch['examples']),56)
            self.assertEqual(batch,b.run(*args,verify=True))
            self.assertEqual(sim.call_count,80)
            folder=Path(root)/'returns'/'r01'
            if b.OPEN:
                schedule = c.read(folder/'receipt.json')['summary']['schedule']
                self.assertEqual(len(schedule['support']),24)
                self.assertEqual(schedule['planned'],dict(initial=8,early=4,middle=2,late=2))
                self.assertEqual(schedule['actual'],dict(initial=8,early=8,middle=0,late=0))
                self.assertEqual(schedule['shortfall'],dict(initial=0,early=0,middle=2,late=2))
                self.assertEqual(schedule['fallback_reasons'],dict(period_unreached=4))
                jobs = c.read(folder/'jobs.json')
                self.assertEqual(schedule,b._schedule_summary(jobs['selected']))
                periods = batch['summary']['period_outcomes']
                self.assertEqual(set(periods),set(schedule['actual']))
                for p,n in schedule['actual'].items():
                    self.assertEqual(periods[p],dict(references=n,branches=n*4,skipped=0,
                        positive=n*4-n//2,negative=0,zero=n//2,trainable=n*4-n//2))
            else:
                self.assertNotIn('schedule',batch['summary'])
                self.assertNotIn('period_outcomes',batch['summary'])
            with self.assertRaises(ValueError):b.run(pool,'e'*64,1,H,f)
            # A seal freezes the inventory. Removing one completed job cannot
            # silently turn verification into a new flight.
            path=folder/'01_ref.json.gz'
            path.unlink()
            with self.assertRaises(ValueError):b.run(*args)
            self.assertEqual(sim.call_count,80)
            (folder/'receipt.json').unlink()
            self.assertEqual(batch,b.run(*args))
            self.assertEqual(sim.call_count,81)
            (folder/'03_ref.json.gz').write_bytes(path.read_bytes())
            with self.assertRaises(ValueError):b.run(*args,verify=True)

    def test_zero_absent_and_failure_are_distinct(self):
        row=mock_fit()[1]['student']['row']
        ref=dict(data=dict(row=row),decisions=[dict(obs=[1],prev=None,action=[1])])
        alt=dict(data=dict(row=dict(row)))
        u=dict(action=[2],index=0)
        with patch.object(b.roll,'paired',return_value=dict(
                advantage=0.,request_changed=False,execution_changed=False,trajectory_changed=False)):
            value,e=b.compare(ref,alt,{},H,u)
            self.assertEqual((value['status'],e),('unchanged_request',None))
        alt['data']['row'].update(G=-4.,failure_category='CERTIFICATION_REJECTED')
        with patch.object(b.roll,'paired',return_value=dict(
                advantage=-3.5,request_changed=True,execution_changed=True)):
            _,e=b.compare(ref,alt,dict(case_id='x'),H,u)
            self.assertEqual(e['advantage'],-3.5)


@skipUnless(b.OPEN and space.CENTER_ONLY, 'requires open center profile')
class OpenSchedule(TestCase):
    periods = dict(initial=8,early=4,middle=2,late=2)
    quotas = dict(both_miss=12,teacher_only=2,student_hit=2)

    @staticmethod
    def limit(item,n):
        for field in ('plans','labels'):
            del item['student'][field][n:]

    def test_eight_round_cross_and_uniform_reached_index(self):
        self.assertEqual(b.SPEC['schema'],'adaptive17/return-batch/open/2')
        cross = Counter()
        for r in range(1,9):
            f = mock_fit(r,25)
            rows,jobs = b.design(f,H,r)
            self.assertEqual((rows,jobs),b.design(f[::-1],H,r))
            self.assertEqual(len({x['case']['case_id'] for x in rows}),16)
            self.assertEqual(len(jobs),80)
            self.assertEqual(Counter(x['group'] for x in rows),self.quotas)
            self.assertEqual(Counter(x['actual_period'] for x in rows),self.periods)
            for name,totals in [('group',self.quotas),('actual_period',self.periods)]:
                self.assertEqual(Counter(x[name] for x in rows if x['joint']),
                                 {k:n//2 for k,n in totals.items()})
            misses = Counter(x['actual_period'] for x in rows if x['group']=='both_miss')
            self.assertEqual(misses,dict(initial=6,early=2 if r%2 else 4,
                                         middle=2 if r%2 else 1,late=2 if r%2 else 1))
            for x in rows:
                p,g = x['actual_period'],x['group']
                self.assertEqual((p,g,[]),(x['planned_period'],x['planned_group'],x['fallback_reasons']))
                lo,hi = dict(initial=(0,0),early=(1,3),middle=(4,12),late=(13,24))[p]
                rank = digest([172403,r,x['case']['case_id']])
                self.assertEqual(x['index'],lo+int(digest([rank,'cycle']),16)%(hi-lo+1))
                cross[g,p,x['joint']] += 1
            if r%4==0:
                for g,q in self.quotas.items():
                    for p,n in self.periods.items():
                        self.assertEqual(cross[g,p,False]+cross[g,p,True],r*q*n//16)
        for g,q in self.quotas.items():
            for p,n in self.periods.items():
                self.assertEqual(cross[g,p,False],q*n//4)
                self.assertEqual(cross[g,p,True],q*n//4)

    def test_preserve_rare_clocks_even_when_all_cases_belong_to_one_group(self):
        f = mock_fit(n=25)
        for i,x in enumerate(f):
            x['teacher']['row']['hit'] = x['student']['row']['hit'] = False
            self.limit(x,14 if i<2 else 5 if i<4 else 2 if i<8 else 1)
        rows = b.select(f,H,1)
        self.assertEqual(Counter(x['index'] for x in rows),{0:8,1:4,4:2,13:2})
        self.assertEqual(len({x['case']['case_id'] for x in rows}),16)
        info = b._schedule_summary(rows)
        self.assertEqual(info['actual'],self.periods)
        self.assertEqual(info['group_shortfall'],dict(both_miss=0,teacher_only=2,student_hit=2))
        self.assertEqual(info['fallback_reasons'],dict(group_shortfall=4))

    def test_original_regional_order_is_independent_of_clock_and_move_rank(self):
        rows = b.select(mock_fit(n=25),H,1)
        # Case inventory from the original sampler on this synthetic round.
        self.assertEqual(digest([x['case']['case_id'] for x in rows]),
                         '8a0f86a9aac00f82a978a804fff433b9b6667c7d1262943fe1959c8fc094eecf')
        def slot_rank(x):
            return digest([digest([172403,1,x['case']['case_id']]),'slot'])
        for group in self.quotas:
            chosen = sorted((x for x in rows if x['group']==group),key=slot_rank)
            self.assertEqual([(x['actual_period'],x['joint']) for x in chosen],
                             [(p,j) for p,g,j in b._open_slots(1) if g==group])

    def test_skips_are_neither_executed_branches_nor_zero_advantages(self):
        f = mock_fit(n=25)
        _,hi = pc.bounds(c.CFG)
        for item in f:
            for plan in item['student']['plans']:
                plan[1] = hi.tolist()
        rows,jobs = b.design(f,H,1)
        ref = dict(data=f[0]['student'])
        zero = dict(status='zero',advantage=0.,outcome=ref['data']['row'])
        with patch.object(b,'_read',return_value=ref),patch.object(b,'_reference'), \
             patch.object(b,'compare',return_value=(zero,None)):
            stats = b._reduce(None,None,rows,f,H)['summary']
        self.assertEqual(stats['branches'],len(jobs)-16)
        for period,counts in stats['period_outcomes'].items():
            n = self.periods[period]
            self.assertGreater(counts['skipped'],0)
            executed = n*4-counts['skipped']
            self.assertEqual(counts,dict(references=n,branches=executed,skipped=n*4-executed,
                                         positive=0,negative=0,zero=executed,trainable=0))
        for key in counts:
            self.assertEqual(stats[key],sum(x[key] for x in stats['period_outcomes'].values()))

    def test_group_swap_saves_late_slots_before_falling_back(self):
        f = mock_fit(n=25)
        for item in f:
            if not item['student']['row']['hit']:
                self.limit(item,13)
        rows = b.select(f,H,1)
        self.assertEqual(Counter(x['group'] for x in rows),self.quotas)
        self.assertEqual(Counter(x['actual_period'] for x in rows),self.periods)
        self.assertEqual([x['group'] for x in rows if x['index']>=13],['student_hit']*2)
        self.assertEqual(b._schedule_summary(rows)['fallback_reasons'],dict(reach_swap=4))

    def test_fallback_preserves_corrections_and_prioritizes_planned_late_double_miss(self):
        f = mock_fit(2,4)
        for item in f:
            if item['teacher']['row']['hit'] or item['student']['row']['hit']:
                self.limit(item,1)
        rows = b.select(f,H,2)
        self.assertEqual(Counter(x['group'] for x in rows),self.quotas)
        self.assertEqual(Counter(x['actual_period'] for x in rows),dict(initial=8,early=8))
        self.assertEqual(b._schedule_summary(rows)['fallback_reasons']['period_unreached'],4)

        # The two reached correction slots can both match their requested
        # clocks. Keep the sole late visit on the scheduled double-miss move.
        f = mock_fit(2,25)
        for i,item in enumerate(f):
            self.limit(item,14 if i==1 else 5 if i==0 else 1)
        rows = b.select(f,H,2)
        self.assertEqual(Counter(x['actual_period'] for x in rows),dict(initial=14,middle=1,late=1))
        late, = (x for x in rows if x['actual_period']=='late')
        self.assertEqual((late['planned_group'],late['group'],late['joint']),('both_miss','both_miss',True))
        self.assertEqual(late['fallback_reasons'],[])

    def test_partial_group_and_unavoidable_clock_shortfalls(self):
        f = mock_fit(n=25)
        for i,item in enumerate(f):
            item['student']['row']['hit'] = i==0
            item['teacher']['row']['hit'] = i in (1,2)
            self.limit(item,14 if i==0 else 5 if i<=2 else 1)
        rows = b.select(f,H,1)
        self.assertEqual(rows,b.select(f[::-1],H,1))
        self.assertEqual(Counter(x['group'] for x in rows),dict(both_miss=13,teacher_only=2,student_hit=1))
        self.assertEqual(sum(x['index']>0 for x in rows),3)
        lengths = {p['case']['case_id']:len(p['student']['plans']) for p in f}
        for x in rows:
            self.assertLess(x['index'],lengths[x['case']['case_id']])
        info = b._schedule_summary(rows)
        self.assertEqual(sum(info['shortfall'].values()),5)
        self.assertEqual(info['fallback_reasons']['period_unreached'],5)
        self.assertEqual(info['group_shortfall'],dict(both_miss=0,teacher_only=0,student_hit=1))
        for p in f:
            self.limit(p,1)
        rows = b.select(f,H,1)
        self.assertEqual([x['index'] for x in rows],[0]*16)
        self.assertEqual(b._schedule_summary(rows)['fallback_reasons']['period_unreached'],8)

    def test_no_hold_or_admission_seed_or_malformed_visit_can_enter_capacity(self):
        f = mock_fit()
        for split in ('hold','admit'):
            point = deepcopy(f[0])
            seed = b.grid.OFFSET[split]+2000
            key = f'cv17_fit_{seed}_0'
            point['case']['scenario']['seed'] = seed
            point['case']['case_id'] = key
            for role in ('teacher','student'):
                point[role]['row'].update(seed=seed,case_id=key)
            with self.assertRaises(ValueError):
                b.select([point]+f[1:],H,1)
        f[-1]['student']['labels'].pop()
        with self.assertRaises(ValueError):
            b.select(f,H,1)
