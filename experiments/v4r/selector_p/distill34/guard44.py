"""Audit interactions in the student coverage stratum described by EXPOSURE_ZH.md."""
from bench import *
from collections import defaultdict,Counter
import argparse

def group(rows):
    unique={r['seed']:r for r in rows}
    check(len(rows)==len(unique),'duplicate')
    return unique

def exposed(g):
    check(g in ('historical','rescue_fit','fresh_fit'),'training evidence only')
    inp=group(readt(D/'reports'/('eligibility_'+g)/'initial.csv'))
    raw=verified('early_'+g,True)[1]
    anchors=verified(g)[1]
    ramp=verified('ramp_'+g,True)[1]
    check(set(inp)=={r['seed']for r in anchors.values()},'cases')
    for s,v in inp.items():
        check((s+'_B'in raw)==bool(int(v['low'])) and (s+'_B'in ramp)==bool(int(v['ramp']))
              and int(v['I'])==anchors[s+'_I']['hit'],'eligibility')
    sub=[v for v in inp.values() if int(v['low'])]
    counts=[]
    for prior in (1,0):
        a=[x for x in sub if int(x['ramp'])==prior]
        t=[(int(x['I']),raw[x['seed']+'_B']['trials']['light'])for x in a]
        loss=[y for i,y in t if i and not y['hit']]
        counts.append(dict(group=g,matched576=prior,n=len(a),original=sum(i for i,y in t),
                 lost=len(loss),recovered=sum(not i and y['hit']for i,y in t),
                 excess=sum(y['time']==1200 and not y['violation'] and y['d']>5. for y in loss)))
    return counts,group([r for r in sub if not int(r['ramp'])])

def audit(tag,models):
    check(len(set(models))==len(models)>0 and all(k.isidentifier()for k in [tag]+models),'arguments')
    stats=[]
    for g in ('historical','rescue_fit','fresh_fit'):
        records,s=exposed(g)
        stats+=records
    check(len(s)==49 and all(x['I']=='1'for x in s.values()),'stratum')
    path=D/'reports'/('guard44_'+tag)
    table(path/'light.csv',stats)
    counts=[];cases=[];ids={}
    def append(source,key,rows):
        z=group(rows)
        check(len(z)==408 and set(s)<=set(z),'sample count')
        selected=[]
        for seed,v in sorted(s.items()):
            q=z[seed]
            check(q['I']==v['I'] and q['T']==v['T'] and q['tile']==v['tile'],'misaligned')
            a=q['arm'] if 'arm'in q else q['choice']
            record=dict(source=source,method=key,seed=seed,tile=v['tile'],I=1,T=int(q['T']),J=int(q['J']),
                arm=a,triggered=int(a!='I'),light=int(a=='light'),
                plan_changed=int(bool(q['plan_s'])) if 'plan_s'in q else int(q['observed']),
                physical_changed=int(bool(q['physical_s']))if 'physical_s'in q else None)
            check(not record['plan_changed']or record['triggered'],'change without choice')
            selected.append(record)
        cases.extend(selected)
        total=dict(source=source,method=key,n=len(selected),**{k:sum(x[k]for x in selected)for k
                   in ('I','T','J','triggered','light','plan_changed')})
        total['physical_changed']=sum(x['physical_changed']for x in selected)if source=='refit_replay'else None
        total['lost']=total['I']-total['J']
        counts.append(total)
        if source=='refit_replay':print(total)
    for source,filename in [('HR_transfer','transfer44/decisions.csv'),('held_tiles','full_timed/crossfit.csv')]:
        p=D/'reports'/filename
        ids[source]=sha(p.read_bytes())
        by=defaultdict(list)
        for r in readt(p):
            if r['run']=='energy_fresh_fit':by[r['method']].append(r)
        check(len(by)==(19 if source=='HR_transfer'else 16),'missing evaluation variant')
        for method,rows in sorted(by.items()):append(source,method,rows)
    for name in models:
        base=D/'reports'/('check_'+name)
        model=read(D/'freeze'/(name+'.json'))
        meta=read(base/'fresh_fit.json')
        check(meta['model']==model['policy_sha'] and meta['file']==digest(model),'refit identity')
        p=base/'fresh_fit.csv'
        ids[name]=sha(p.read_bytes())
        append('refit_replay',name,readt(p))
    table(path/'counts.csv',counts)
    table(path/'selected.csv',cases)
    save(path/'ids.json',dict(inputs=ids,script=sha(Path(__file__).read_bytes()),
        scope='49 original successes in training. No causal claim or independent confirmation.'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('models',nargs='+')
    a=ap.parse_args()
    audit(a.tag,a.models)
