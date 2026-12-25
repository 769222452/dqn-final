from collections import Counter
from pathlib import Path
import os,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rectangle as m

def row(p):
    case=p['case']
    return dict(tile=p['tile'],case_id=case['case_id'],seed=case['scenario']['seed'],
        target_range_km=p['range_km'],target_speed_mps=p['speed_mps'],hit=False,
        failure_category='COMPLETED_MISS',G=-.5,failed=False,physical_violation=False,
        min_margin=0.,n_switches=1)

class Grid(unittest.TestCase):
    def test_signed_and_distinct(self):
        self.assertEqual(len(m.TILES),650)
        self.assertEqual(m.grid.bounds(m.TILES[0]),[2075.,2087.5,1175.,1200.])
        self.assertEqual(m.grid.bounds(m.TILES[-1]),[2387.5,2400.,1775.,1800.])
        a=m.sample(0)
        self.assertEqual(a,m.sample(0))
        seen=set()
        m.t.claim(a+m.sample(99),seen)
        with self.assertRaises(ValueError):m.t.claim(a,seen)
        with self.assertRaises(ValueError):m.sample(100)
    def test_strict_summary(self):
        a=m.sample(1)
        rows=[dict(row(v),case_id=str(i),seed=i) for i,v in enumerate(a*m.N)]
        rows[0].update(physical_violation=True,failed=True,failure_category='PHYSICAL_CONSTRAINT_VIOLATION')
        tiles=m.summarize(rows)
        self.assertEqual(len(tiles),650)
        self.assertEqual(sum(y['physical'] for y in tiles),1)
        self.assertEqual(sum(y['completed_miss'] for y in tiles),64999)
        with self.assertRaises(ValueError):m.summarize(rows[1:])
        with self.assertRaises(ValueError):m.summarize(rows[:-1]+[rows[0]])
        rows[0]['target_range_km']=1.
        with self.assertRaises(ValueError):m.summarize(rows)
    def test_wilson(self):
        self.assertEqual(m.intervals(0,100)[0],0.)
        self.assertEqual(m.intervals(100,100)[1],1.)
        self.assertAlmostEqual(m.intervals(0,100)[1],.03699,4)
    def test_first_batch_consistency(self):
        tag,pts=next(m.batches())
        self.assertEqual(tag,'eval_00')
        self.assertEqual(Counter(x['tile'] for x in pts),dict.fromkeys(m.TILES,5))
        self.assertEqual(len(pts),3250)
        self.assertEqual(len(set(x['case']['scenario']['seed'] for x in pts)),3250)

def smoke(p):
    from concurrent.futures import ProcessPoolExecutor
    model=m.c.read(p)
    actors=dict(champion=model)
    frozen=dict(applied=model['sha256'],models=dict(champion=model['sha256']),teacher_sha=m.c.teacher_model()['sha256'])
    assert not m.ROOT.exists() and m.ROOT.name.endswith('_smoke')
    z=m.grid._draw(list(m.TILES),0,'evaluation',61000000,panel='rectangle')
    pts=[x for x in z if x['tile'] in ('x-9y18','x16y-6','x3y4','x-8y-6')]
    key=m.digest(pts)
    limits=m.evidence.audit.validate_paired_config(m.c.CFG)
    with ProcessPoolExecutor(4,mp_context=m.get_context('spawn'),initializer=m.curriculum.init_worker) as pool:
        res=m.flights.phase(pool,key,'diag',pts,actors,False)
    raw=m.records.archive(m.ROOT,'diag',key,pts,actors,False)
    assert res==raw
    print('DIAGNOSTIC_ONLY',m.t.metrics(m.validate(pts,raw['champion'],frozen,limits)))

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='smoke':
        smoke(sys.argv[2])
    else:
        unittest.main(verbosity=2)
