"""Separate action support, intervention and outcomes. Only v15 controls define eligibility."""
from .rollout import *
from .advantage import frozen

def describe(k,d):
    a=d['row']
    if CASES[k]['split']!='fit':
        check(a['controller']['policy_sha256']==model(15)['sha256'],'Unexpected baseline')
    else:
        check(a['method']=='frozen','Unexpected training parent')
    seq=[x for x in d['requests'] if x['t']>=48 and x['t']%48==0]
    elig=[q['t'] for q in seq if neighbor(q['t'],q['continuous_w'],q['action']) is not None]
    return dict(k=k,original_hit=a['hit'],group=CASES[k]['split'],dD=a['dD_km'],dV=a['dV_mps'],
                complete=a['t_end']==1200,updates=len(seq),wmax=max((x['continuous_w'] for x in seq),default=None),
                zero_count=sum(q['requested_w']==0 for q in seq),
                all_zero=bool(seq and not any(q['requested_w'] for q in seq)),
                all_requests_zero=not any(q['requested_w'] for q in d['requests']),
                first=elig[0] if elig else None,eligible=len(elig),late=sum(t>=800 for t in elig))

def summary(rows):
    def counts(arr):
        return dict(n=len(arr),covered=sum(bool(x['eligible']) for x in arr),
                    unobserved=sum(not x['eligible'] for x in arr),
                    floor=sum(x['all_zero'] for x in arr if not x['eligible']),
                    short_floor=sum(x['all_zero'] and x['dD']<-5 for x in arr if not x['eligible']),
                    always_floor=sum(x['all_requests_zero'] for x in arr if not x['eligible']),
                    later=sum(x['late']>0 for x in arr),
                    late_excluded=sum(x['late']>0 and x['first']<800 for x in arr),
                    mean_eligible=float(np.mean([x['eligible'] for x in arr])))
    return dict(all=counts(rows),hit=counts([x for x in rows if x['original_hit']]),
                miss=counts([x for x in rows if not x['original_hit']]))

def process():
    sha,_=frozen()
    full=[]; results={}
    for split in ('fit','hold','dev'):
        if split=='dev':
            base=dict(archive(15,True))
        rows=[]
        for k in keys(split):
            if split=='fit':
                z=unpack(OUT/'train'/f'{k}.json.gz')
                check(z['run']==run_id() and z['k']==k,'Unexpected record')
                a=z['flight']
            elif split=='hold':
                a=unpack(OUT/'hold_v15'/f'{k}.json.gz')
            else:
                a=base[k]
            r=describe(k,a)
            rows.append(r)
        results[split]=summary(rows)
        full.extend(rows)
    save(OUT/'opportunities.json',dict(policy=sha,stats=results))
    table("opportunities.csv",full)
    for k,z in results.items():print(k,z['miss'])
if __name__=='__main__':process()
