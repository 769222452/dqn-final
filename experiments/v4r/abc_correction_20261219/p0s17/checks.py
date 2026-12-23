"""Local unit tests plus exact zero-output replay on a fit trajectory."""
from .search import *
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import unittest,sys
class Tests(unittest.TestCase):
    def test_slew(self):
        self.assertEqual(adjacent(.04,1,0,.1),(.04,'bounded'))
        self.assertEqual(adjacent(.12,-1,.1,.3),(.1,'changed'))
        self.assertEqual(adjacent(.0,-1,0,.1),(.0,'edge'))
        self.assertEqual(adjacent(.7,0,0,1),(.7,'keep'))
        self.assertEqual(nearest_index(LEVELS,.3),1)
    def test_groups(self):
        self.assertEqual([context(x) for x in (0,.10,.14,.22,.40,.47)],[0,0,1,2,3,4])
        self.assertEqual([phase(t) for t in [384,408,768,804]],[0,1,1,2])
    def test_search(self):
        a=[blank()for _ in range(NG)]
        for i in range(1,5):
            pop=proposals(a,i)
            self.assertEqual(pop,proposals(a,i))
            for e in pop.values():
                for o,f in zip(ablate(e,True),ablate(e,False)):
                    self.assertTrue(np.all(np.array(o['bias'])[1:]==0))
                    self.assertTrue(np.all(np.array(f['bias'])[0]==0))
                    self.assertTrue(o['moves'][1]==f['moves'][0]==0)
    def test_early_failure(self):
        a=[blank()for _ in range(NG)]
        x=proposals(a,1)
        base={k:dict(context=0,hit=False,G=-.5,failed=False,physical=False,changed0=False,changed408=False)for k in ids('fit')}
        rows={'base':base,**{m:copy.deepcopy(base)for m in x}}
        for m in x:
            for r in rows[m].values():r['G']=.1
            rows[m][ids('fit')[0]]['failed']=True
        args=({'base':a},rows,['base']*NG,x)
        self.assertEqual(evolve(*args)[0],['base']*NG)
        rows['g01c1'][ids('fit')[0]]['failed']=False
        self.assertEqual(evolve(*args)[0],['g01c1']+['base']*(NG-1))
        rows['base'][ids('dev')[0]]=next(iter(rows['base'].values()))
        with self.assertRaises(Exception):evolve(*args)
def smoke(which):
    p=pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
    a=[blank()for _ in range(NG)]
    k=ids('fit')[8]
    if which=='original':
        c.clear()
        d=ca.fly(CASES[k],c.NET,p,True)
    else:
        if which!='zero':a=proposals(a,1)[which]
        d=run_flight(p,a,k)
        validate(d,p,a,k)
    save(ROOT/'checks'/(which+'.json.gz'),d)
    print(which,k,d['row']['failure_category'],d['requests'][0]['requested_w'],d['row']['dD_km'],flush=True)
if __name__=='__main__':
    if sys.argv[-1]=='smoke':
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn'))as pool:
            list(pool.map(smoke,['original','zero','g01c1','g01c2']))
        def read(x):return load(ROOT/'checks'/(x+'.json.gz'))
        equivalent(read('original'),read('zero'))
        check(len({read(m)['requests'][0]['requested_w'] for m in ('zero','g01c1','g01c2')})==3,'tier coverage')
        print('ZERO_REPLAY_AND_TIER_PASS')
    else:unittest.main()
