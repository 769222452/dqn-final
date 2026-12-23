"""Excluded preflight, using separate fresh draws and one historical replay."""
from .flight import *
from concurrent.futures import ProcessPoolExecutor
def smoke(i):
    setup()
    k=HS[1] if not i else 46179000+i
    if i:
        a=copy.deepcopy(CASES[ids('fit')[24*i]])
        name=f'course17_smoke_{k}_0'
        a.update(case_id=name,target_id=name,scenario_id=f'L2_{k}',scenario=c.asdict(c.scenario('L2',k,c.CFG)),split='smoke')
        a['target']=dict(name=name,range_km=[0,2214.,2286.,2246.,2252.][i],speed_mps=[0,1412.,1488.,1378.,1522.][i])
        C[k]=a
    p=policy(parent(),[0.]*6 if not i else [.15]*6,'a'*64)
    d=simulate(k,p)
    if not i:
        e.equivalent(load(e.ROOT.parent/'smoke/zero.json.gz'),d)
        v=load(e.ROOT/'flights/ref'/f'{k}.json.gz')['data']
        check(v['execution']==d['execution']and
              np.max(np.abs(np.array([r[1]for r in v['plans']])-np.array([r[1]for r in d['plans']])))<1e-10 and
              np.max(np.abs(np.array([r[:6]for r in v['steps']])-np.array([r[:6]for r in d['steps']])))<1e-7,'cross-platform')
    row=summary(k,d)
    check(row['seed']==k and (row['end']==1200 or row['failed']),'smoke')
    path=ROOT.parent/'smoke'/f'{k}.json.gz'
    if path.exists():e.equivalent(load(path),d)
    else:save(path,d)
    print('SMOKE',i,k,row['category'],round(row['dd'],3),round(row['dv'],3),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5)as pool:list(pool.map(smoke,range(5)))