from .engine import *
from concurrent.futures import ProcessPoolExecutor
def test(item):
    m,k=item;p=pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
    o=ARMS.get(m,PROBES.get(m)) if m!='energy'else option(kind='energy',lam=.4,q=.75,brake=1056,w=.4)
    d=fly(k,o,p);validate(k,o,p,d)
    if m in ('zero','w2'):
        CASES[k]=C[k];ref=g.run_flight(p,m,k)
        equivalent(ref,d)
    save(ROOT.parent/'smoke'/f'{m}.json.gz',d)
    print(m,k,d['row']['failure_category'],d['row']['dD_km'],d['row']['dV_mps'],d['row']['protect_fraction'],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4)as pool:
        list(pool.map(test,[('energy',CORE[1]),('keep',45596034),('gate',45596057),('p004',CORE[2]),('zero',CORE[1]),('w2',45596034)]))
