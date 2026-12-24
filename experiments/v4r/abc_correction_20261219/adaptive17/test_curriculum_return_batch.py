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

from . import coverage_design as grid, space, return_batch as b
from .contract import c, digest, pc

H = '3'*64


def mock_fit():
    items = grid.sample(grid.depths(),1,'fit',prior=grid.PRIOR)
    for i, item in enumerate(items):
        case = item['case']
        s = i%5==0
        row = dict(seed=case['scenario']['seed'],case_id=case['case_id'],hit=s,
                   controller=dict(policy_sha256=H),G=1. if s else -.5,t_end=1200.,
                   failure_category='COMPLETED_HIT' if s else 'COMPLETED_MISS',
                   n_switches=0,range_km=2200.,V_end=1400.,min_margin=.1,
                   physical_violation=False,dD_km=0.,dV_mps=0.,wall_s=30.)
        item.update(student=dict(row=row,plans=[[48*j,[.6]*3+[.5]*3] for j in range(4)],
                                 labels=[[[j]*30] for j in range(4)]),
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
