"""Confirmatory count checks, historical standardization and descriptive strata."""
from bench import *
from itertools import combinations
import population, compare34 as cp, evaluate34 as ev, confirm36
import argparse

def design():
    index=read(population.BASE/'index.json')
    grid=index['grid'];old=population.old()
    oldtiles=Counter(r['tile'] for r in old)
    p={r['tile'] for r in old if r['round']=='4' or r['direction']=='center'}
    check(len(p)==28 and set(oldtiles)==set(grid) and len(grid)==136,'historical footprint')
    tag={k:('center' if grid[k]=='center' else 'initial_outer' if k in p else 'later')for k in grid}
    check(Counter(tag.values())=={'center':16,'initial_outer':12,'later':108},'tile count')
    check(sum(oldtiles[k]for k in p)==1040 and sum(oldtiles.values())==11840,'reference weights')
    return grid,oldtiles,tag

def verify_inputs():
    # Only predeclared input manifests. Never open a flight, model output or label here.
    grid,oldtiles,tag=design()
    splits=population.LEARN+population.DEVELOP+population.TEST
    fields=set();targets=set();cases=set();hist=population.old()
    original={x['seed']for x in hist}
    all_original={(float(x['target_range_km']),float(x['target_speed_mps'])) for x in hist}
    counts=[]
    for g in splits:
        rows=population.cases(g);seen=Counter()
        for x in rows:
            seed=x['seed'];task=x['task'];target=x['target_range_km'],x['target_speed_mps']
            check(x['tile']in grid and all(x[a]==z for a,z in normalized(x).items()),'input identity')
            check(seed not in fields and task not in cases and target not in targets,'split overlap')
            fields.add(seed);cases.add(task);targets.add(target)
            seen[x['tile']]+=1
            if g in population.NEW:
                check(seed not in original and target not in all_original,'reuse of historical sample')
        if g in population.NEW:
            lo,quota=population.NEW[g]
            expected={k for k,t in grid.items() if not g.startswith('focus_') or t=='long_slow'}
            check(set(seen)==expected and set(seen.values())=={quota},'changed sample design')
        counts.append(dict(group=g,n=len(rows),tiles=len(seen),min_n=min(seen.values()),max_n=max(seen.values()),
                 input_digest=digest(rows)))
    check(len(targets)==3639,'total cohort size')
    return counts

def audit(name,g,raw=True):
    check(g in population.DEVELOP+population.TEST,'complete flights only')
    fn=ev.eval_name(name,g)
    model=ev.artifact(name)
    if g in population.TEST:
        z=model['description']
        check(z['winner']==confirm36.best(z['audit_candidates']) and
              z['parent']==digest(ev.artifact(z['winner'])) and
              model['policy_sha']==ev.artifact(z['winner'])['policy_sha'],'different candidate')
    uid0,r=cp.source(g,raw);uid1,y=verified(fn,raw)
    plan=read(D/'runs'/fn/'plan.json')
    check(plan['basis']==uid0 and plan['cohort']==g and plan['tasks']==population.cases(g)
           and plan['frozen_id']==digest(model) and plan['policy_sha']==model['policy_sha'],'identity mismatch')
    check(set(y)=={x['seed']+'_J'for x in population.cases(g)},'missing or additional J')
    z=cp.sample(g,{x['seed']:x for x in y.values()},raw=False)
    out=D/'reports'/fn
    totals=read(out/'totals.json')
    check(cp.metrics(z)==totals['stats'],'count drift')
    for pair in ('J-T','J-I','T-I'):
        plus,minus=pair.split('-')
        check(totals['comparisons'][pair]==cp.difference(z,plus,minus,g in ('confirm','focus_confirm')),'pair mismatch')
    check(readt(out/'pairs.csv')==[{k:''if v is None else str(v) for k,v in r.items()}for r in cp.details(z)],
             'pair export changed')
    return z,out,totals,dict(policy=model['policy_sha'],baseline=uid0,final=uid1,totals=digest(totals))

def standardize(rows,weights):
    grouped=cp.by(rows,'tile')
    check(set(grouped)==set(weights) and all(w>0 for w in weights.values()),'all tiles required')
    total=sum(weights.values())
    return {m:float(sum(weights[t]*sum(q[m]['hit']for q in rs)/len(rs) for t,rs in grouped.items())/total)
          for m in 'ITJ'}

def strata(z):
    grid,weights,tag=design()
    groups=[('all','all',z)]
    for x in z:
        x['coverage']=tag[x['tile']]
        x['r03']='later_108' if x['coverage']=='later' else 'earlier_28'
    for label in ('r03','coverage','cause','direction','pair'):
        groups.extend((label,k,v)for k,v in cp.by(z,label).items())
    summary=[]
    for t,k,a in groups:
        s=cp.metrics(a)
        s['I_only_loss']=sum(q['pair']=='10' and not q['J']['hit'] for q in a)
        s['shared_loss']=sum(q['pair']=='11' and not q['J']['hit']for q in a)
        s['teacher_only_recovered']=sum(q['pair']=='01' and q['J']['hit']for q in a)
        s['new_reject']=sum(q['J']['reason']in ('CERTIFICATION_REJECTED','EXECUTION_REJECTED')and
                      q['I']['reason']not in ('CERTIFICATION_REJECTED','EXECUTION_REJECTED')for q in a)
        s['union_size']=s['n']-s['n_00']
        s['union_retained']=s['union_size']-s['lost_union']
        check(s['loss_I']==s['I_only_loss']+s['shared_loss'] and
              s['loss_T']==s['n_01']-s['teacher_only_recovered']+s['shared_loss'] and
              s['J_hit']==s['union_retained']+s['rescued_both_miss'],'paired gain identity')
        summary.append(dict(partition=t,stratum=k,**s))
    return summary

def timings(trace,z):
    check(len(trace)==len(z) and len(z)>0,'time denominator')
    keys=('I_wall','T_wall','J_wall','I_high','T_high','J_high','extra_s')
    times=[]
    for row,x in zip(trace,z):
        check(row['seed']==x['seed'] and row['tile']==x['tile'],'time pairing')
        fields=[float(row[k])for k in keys]
        check(all(math.isfinite(v) and v>=0 for v in fields),'invalid time')
        check(all(a>=b for a,b in zip(fields[:3],fields[3:6])) and fields[5]>=fields[6],'timer inclusion')
        times.append(fields)
    v=np.array(times)
    return [dict(metric=k,n=len(trace),mean=float(t.mean()),median=float(np.median(t)),p90=float(np.quantile(t,.9)),
          p95=float(np.quantile(t,.95)),sum=float(sum(t))) for k,t in zip(keys,v.T)]

def additional(name,group):
    z,folder,totals,ids=audit(name,group)
    trace=readt(folder/'trace.csv')
    tab=timings(trace,z)
    table(folder/'timing39.csv',tab)
    st=strata(z)
    table(folder/'strata39.csv',st)
    out=dict(entry=sha(Path(__file__).read_bytes()),ids=ids,n=len(z),
         trace=sha((folder/'trace.csv').read_bytes()),hypothesis='J-T confirmation only' if group=='confirm'else 'descriptive')
    if group in ('confirm','development'):
        grid,w,_=design()
        out['uniform']=standardize(z,{k:1 for k in w})
        out['historical_weighting']=standardize(z,w)
        check(all(abs(out['uniform'][m]-st[0][m+'_hit']/len(z))<1.e-12 for m in 'ITJ'),'unequal target weights')
    a=totals['comparisons']['J-T']
    if group=='confirm':
        out['superiority']=a['net']>0 and a['paired_p']<.05 and a['paired_ci'][0]>0
    out['preserved_both']=st[0]['lost_union']==0
    out['preserved_student']=st[0]['loss_I']==0
    save(folder/'secondary39.json',out)
    print(group,name,*(st[0][k]for k in ('n','I_hit','T_hit','J_hit','loss_I','loss_T','teacher_only_recovered','rescued_both_miss')))
    return z

def ablation(names,g):
    check(g in population.DEVELOP and len(names)==len(set(names))>=2,'paired development only')
    frozen={n:ev.artifact(n)['policy_sha']for n in names}
    data={n:audit(n,g,raw=False)[0]for n in names}
    rows=[]
    for a,b in combinations(sorted(names),2):
        u=data[a];v=data[b]
        check(all(x['seed']==y['seed'] and x['tile']==y['tile'] and x['I']==y['I']
                  and x['T']==y['T']for x,y in zip(u,v)) and len(u)==len(v),'pairing')
        z=[dict(seed=x['seed'],tile=x['tile'],a=x['J'],b=y['J']) for x,y in zip(u,v)]
        diff=cp.difference(z,'a','b',False)
        rows.append(dict(A=a,B=b,n=len(u),A_hits=sum(x['a']['hit']for x in z),
            B_hits=sum(x['b']['hit']for x in z),A_only=diff['win'],B_only=diff['loss'],net=diff['net'],
            G_delta=diff['G_difference']))
    root=D/'reports'/('comparison_'+digest(frozen)[:10])
    table(root/(g+'.csv'),rows)
    save(root/'models.json',frozen)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=('manifest',)+population.DEVELOP+population.TEST)
    p.add_argument('names',nargs='*')
    a=p.parse_args()
    if a.group=='manifest':
        z=verify_inputs()
        table(D/'reports/design39.csv',z)
        print([(r['group'],r['n'],r['tiles'])for r in z])
    else:
        for name in a.names:additional(name,a.group)
        if len(a.names)>1:print(ablation(a.names,a.group))
