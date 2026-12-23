"""Run controls on local immutable inputs before cloud launch."""
from .design import *
def smoke(k,m):
    p=load(cloud.OUT/'policies/final.json')
    d,r=simulate(m,k,p)
    if m=='replay':
        old=load(cloud.OUT/'flights/final'/(str(k)+'.json.gz'))['data']
        check(old['execution']==d['execution'] and abs(old['row']['dD_km']-r['dD_km'])<1e-7,'replay differs')
    if m=='hold83':check(k==45314070 and r['hit'],'hold83 witness')
    save(ROOT/'precheck'/(m+'.json.gz'),d)
    return (m,k,r['hit'],r['dD_km'],r['dV_mps'])
if __name__=='__main__':
    p=load(cloud.OUT/'policies/final.json')
    check(p['sha256']==FINAL,'student sha')
    rows=[load(cloud.OUT/'flights/v15'/(str(k)+'.json.gz'))['data']['row']for k in DEV]
    check(HARD==[r['seed']for r in rows if r['dD_km']< -10],'strata')
    check(OTHER==[k for k in DEV if k not in HARD and not load(cloud.OUT/'flights/final'/(str(k)+'.json.gz'))['data']['row']['hit']],'complement')
    for m in NINE+WIDE+OTHERS:
        prev=None
        for i in range(25):
            new=np.asarray(p['bounds'][i%2])
            if prev is not None:new=np.clip(new,prev-p['delta'],prev+p['delta'])
            u=modify(m,i,new,prev,*np.array(p['bounds']),np.array(p['delta']))
            check(np.all(u>=p['bounds'][0]) and np.all(u<=p['bounds'][1]) and (prev is None or np.all(np.abs(u-prev)<=np.array(p['delta'])+1e-12)),'illegal probe')
            prev=u
    save(ROOT/'protocol.json',protocol())
    print('SEALED',digest(protocol()),len(jobs()),flush=True)
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn'))as pool:
        fs=[pool.submit(smoke,k,m)for k,m in [(45314003,'replay'),(45314070,'hold83'),(45314010,'dip750'),(45314104,'startW')]]
        for f in as_completed(fs):print(f.result(),flush=True)
