"""Interface-only checks. All outcome rows are synthetic, and no dynamics are called."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
import json
import gzip
from contextlib import redirect_stdout
import io
from . import run, space, contract as t, flights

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
        items=t.cases(space.independent()[:50],3,'admit')
        a=[record(x,i!=0)for i,x in enumerate(items)]
        b=[record(x)for x in items]
        self.assertTrue(t.gate(items,a,b,set())['accepted'])
        self.assertFalse(t.gate(items,b,a,set())['accepted'])
        self.assertFalse(t.gate(items,a,a,set())['accepted'])
        with self.assertRaises(ValueError):t.gate(items,a,b[:-1],set())
        with self.assertRaises(ValueError):t.gate(items,a,b[::-1],set())
        b[1]=dict(b[1],physical_violation=True)
        self.assertIn('NEW_PHYSICAL_EVENT',t.gate(items,a,b,set())['reasons'])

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
            def phase(pool,key,tag,points,actors,collect=False):
                t.save(root/'packets'/tag/'receipt.json',dict(n=len(actors)*len(points)))
                return {name:[dict(row=record(x,True,p['sha256']if p else None))for x in points]
                        for name,p in actors.items()}
            with patch.object(flights,'phase',phase),patch.object(run.Study,'fit',lambda self,g:policy(g)),\
                 patch.object(run,'templates',lambda:dict(v15=policy(50),prior_ars=policy(51))),\
                 patch.object(run,'shifted',lambda p,q,k:p):
                study=run.Study(fake,object())
                study.generations()
                self.assertEqual(study.incumbent,policy(0))
                study.rewards()
                study.evaluate()
                self.assertEqual(study.models['dagger'],policy(0))
                self.assertTrue((root/'report/manifest.json').exists())
                self.assertLessEqual(study.total,18240)
                self.assertFalse(any(h['accepted'] for h in study.history[1:]))
