"""Local mechanics probe only. New independent comparisons use the Linux chain throughout."""
from bench import *
import pulse76,timed39,feedback77,student34,safety63
from results76 import STORE,ROOT

def task(x):
    model=pulse76.verify_parent(read(D/'freeze/confirm.json'))
    j=timed39.actor(model)
    policy=feedback77.actor(j,model,late='box',retain=True)
    z=student34.fly(x,policy)
    stamp=dict(anchor=pulse76.FROZEN,files={n:sha((D/(n+'.py')).read_bytes())for n in
                  ('pulse76','terminal77','feedback77','probe77')},build=buildid(),case=x)
    target=STORE/'probe77'/(x['seed']+'.xz')
    raw=lzma.compress(enc(dict(stamp=stamp,data=z)),preset=2)
    atom(target,raw)
    print(x['seed'],safety63.evidence(z),flush=True)
    return dict(seed=x['seed'],sha=sha(raw),protocol=digest(stamp),**safety63.evidence(z))

if __name__=='__main__':
    rows=readt(ROOT/'first_change_scout.csv')
    known=readt(ROOT/'sensitivity/ledger.csv')
    selected={x['seed']for x in rows if x['mode']=='box'}|{r['seed']for r in known if
              r['arm']=='J' and r['intervention']in ('wait1','coast')}
    xs=[r for r in read(ROOT/'scout.json')['tasks']if r['seed']in selected]
    check(len(xs)==4,'targeted changes')
    with ProcessPoolExecutor(2,mp_context=get_context('spawn'))as pool:
        results=list(pool.map(task,xs))
    table(ROOT/'probe77.csv',results)
