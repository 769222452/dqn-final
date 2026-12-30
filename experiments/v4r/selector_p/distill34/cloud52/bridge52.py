"""Matched operating-system diagnostic. Pass the bridge only on agreement.
This panel reuses completed development cases, not inference data.
"""
from design52 import *
from independent44 import evidence
CATS=('t','committed','channel','certified_index','source','target','switches','reason')
NUM=('G','d','v','margin')
def diff(a,b):
    x,y=map(row,(a,b))
    e,f=(i['data']['execution']for i in (a,b))
    ctrl=all(x[k]==y[k] for k in ('hit','time','violation','reason','switch'))
    actions=len(e)==len(f) and all(all(z.get(k)==u.get(k)for k in CATS) for z,u in zip(e,f))
    worst={k:abs(x[k]-y[k]) for k in NUM}
    return dict(status_same=ctrl,actions_same=actions,exact_row=x==y,trajectory_equal=a['data']['steps']==b['data']['steps'],
                ok=ctrl and actions and max(worst.values())<=1e-6,**worst)
def assess():
    s=manifest('bridge')
    ids={name:verified(name)for name in ('development','bridge52','eval_physical_development','eval_physical_bridge52')}
    out=[]
    for x in s['panels']['bridge52']:
        for k in ('T','I','J'):
            key=x['seed']+'_'+k
            prefix='eval_physical_'if k=='J'else ''
            pair=[]
            for g in ['development','bridge52']:
                uid,rs=ids[prefix+g]
                case,start,r=evidence(VAULT,uid,rs[key],k,x,s['training_binding'],s['frozen_id']if k=='J'else None)
                pair.append(unpack(uid,key,rs[key]['sha']))
            out.append(dict(seed=x['seed'],role=k,**diff(*pair)))
    check(len(out)==48,'bridge size')
    table(D/'reports/bridge52.csv',out)
    totals={k:sum(z[k] for z in out) for k in ('actions_same','trajectory_equal','exact_row','status_same')}
    worst={k:max(z[k] for z in out)for k in NUM}
    frozen=dict(n=len(out),ok=all(z['ok']for z in out),counts=totals,maxima=worst,
               uids={k:q[0] for k,q in ids.items()},comparison=digest(out),module=sha(Path(__file__).read_bytes()))
    save(D/'reports/bridge52.json',frozen)
    print('PLATFORM',frozen['ok'],totals,worst)
if __name__=='__main__':assess()
