"""Compare prepositioned control memory with its centered control and audit reused programs."""
from bench import *
import argparse, population, student34, improve38
from itertools import zip_longest

def repeat():
    pid,p=verified('pilot',True)
    eid,e=verified('energy_historical',True)
    check(set(e)==set(p),'different historical rows')
    audit=[]
    for k in sorted(e):
        a=unpack(pid,k,p[k]['sha'])
        b=unpack(eid,k,e[k]['sha'])
        student34.identical(a,b)
        y=a['trials']['joint'];z=b['trials']['joint']
        student34.identical(y,z)
        check(y['events34']==z['events34'] and p[k]['trials']['joint']==e[k]['trials']['joint'],'repeat difference')
        audit.append(dict(seed=p[k]['seed'],same_anchor=1,same_intervention=1,
                   same_outcome=1,n_execution=len(y['data']['execution'])))
    table(D/'reports/consistency/paired_repeats.csv',audit)
    save(D/'reports/consistency/repeats.json',dict(n=len(audit),pilot=pid,repeated=eid,all_identical=True))
    print('Repeatability in identical simulator',len(audit),'baselines and',len(audit),'interventions')

def earliest(a,b,keys,dt):
    for i,(left,right) in enumerate(zip_longest(a,b)):
        if left is None or right is None or any(left[k]!=right[k]for k in keys):
            return int(i*dt)

def compare(a,b):
    effect=student34.first_change(a,b)
    q1=a['decisions'];q2=b['decisions']
    sets=[]
    if effect['plan_s'] is not None:
        ctrl=int(effect['plan_s']/48)
        # Only the final continuous braking value differs at the initial intervention.
        u=q1[ctrl]['action'];v=q2[ctrl]['action']
        check(u[:5]==v[:5] and improve38.tier(u[5])==improve38.tier(v[5]),'not an isolated first memory shift')
    for j,(x,y) in enumerate(zip(q1,q2)):
        if j<15:continue
        aa=x['action'][5];bb=y['action'][5]
        amax=improve38.tier(min(1.,aa+.30));bmax=improve38.tier(min(1.,bb+.30))
        if amax!=bmax and j<24:sets.append((j,amax,bmax))
    aa=a['data']['requests'];bb=b['data']['requests']
    d1=earliest(aa,bb,['requested_w'],12)
    d2=earliest(aa,bb,['delta_cl'],12)
    effect.update(level_s=d1,lift_s=d2,first_different_upper_s=48*(sets[0][0]+1) if sets else None,
                 raised=sum(hi>lo for _,lo,hi in sets),lowered=sum(hi<lo for _,lo,hi in sets))
    return effect

def memory(group):
    check(group in population.LEARN,'fit only')
    k='memory_'+group
    pid,p=verified(k,True)
    exposures=improve38.coverage(group)
    check(len(exposures)==len(p),'panel')
    out=[]
    for x in exposures:
        h=x['seed']+'_B'
        u=unpack(pid,h,p[h]['sha'])
        a,b=[u['trials'][key]for key in ('centered','prepared')]
        stats=compare(a,b)
        out.append(dict(seed=x['seed'],tile=x['tile'],I=row(u)['hit'],C=row(a)['hit'],P=row(b)['hit'],
              D0=row(u)['d'],DC=row(a)['d'],DP=row(b)['d'],VC=row(a)['v'],VP=row(b)['v'],**stats))
    root=D/'reports'/k
    table(root/'memory_effects.csv',out)
    summary=dict(n=len(out),**{l:sum(r[l] for r in out)for l in ('I','C','P','recovered','lost','new_violation')},
        **{'different_'+l:sum(r[l] is not None for r in out)for l in ('plan_s','first_different_upper_s','level_s','lift_s','physical_s')},
        G_diff=float(np.mean([r['adv'] or 0. for r in out])))
    save(root/'memory_summary.json',dict(source=pid,program=sha(Path(__file__).read_bytes()),summary=summary))
    print(group,summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('jobs',nargs='+',choices=population.LEARN+('repeat',))
    for x in parser.parse_args().jobs:
        if x=='repeat':repeat()
        else:memory(x)
