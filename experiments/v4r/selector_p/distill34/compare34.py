"""Paired, simulation-only assessment. No missing tasks, repeated seeds or de-duplicated failures."""
from bench import *
from scipy.stats import binomtest
import population
from itertools import groupby
from collections import defaultdict

def source(k,raw=True):
    uid,rs=verified(k,raw)
    plan=read(D/'runs'/k/'plan.json')
    check(plan['tasks']==population.cases(k) and plan['roles']==['T','I'] and plan['binding']==buildid(),'identity mismatch')
    check(set(rs)=={x['seed']+'_'+t for x in plan['tasks'] for t in plan['roles']},'pair mismatch')
    return uid,rs

def kind(r):
    if r['hit']:return 'hit'
    if r['time']!=1200. or r['violation']:return 'early_or_unsafe'
    if r['d']< -5.:return 'short'
    if r['d']>5.:return 'excess'
    if r['v']>25.:return 'fast'
    if r['v']< -25.:return 'slow'
    raise ValueError('contradictory failure')

def sample(k,alt=None,raw=True):
    uid,rs=source(k,raw)
    rows=[]
    grid=read(population.BASE/'index.json')['grid']
    check(alt is None or set(alt)=={x['seed'] for x in population.cases(k)},'candidate denominator')
    for x in population.cases(k):
        s=x['seed']
        p={m:rs[s+'_'+m] for m in 'IT'}
        for m,r in p.items():
            check((s,m,x['tile'])==(r['seed'],r['method'],r['tile']),'mispaired')
            if raw:
                u=unpack(uid,r['key'],r['sha'])
                check(all(r[h]==v for h,v in row(u).items()),'outcome divergence')
        if alt is not None:
            a=alt[s]
            check(a['seed']==s and a['tile']==x['tile'],'candidate alignment')
            p['J']=a
        rows.append(dict(seed=s,task=x['task'],tile=x['tile'],source=x['source'],direction=grid[x['tile']],
            target_range_km=x['target_range_km'],target_speed_mps=x['target_speed_mps'],
            pair=str(p['I']['hit'])+str(p['T']['hit']),cause=kind(p['I']),**p))
    return rows

def details(pairs):
    out=[]
    for x in pairs:
        b={k:v for k,v in x.items() if k not in ('I','T','J')}
        for m in ('I','T','J'):
            if m not in x:continue
            b.update({m+'_'+k:x[m][k] for k in ('hit','G','d','v','time','reason','margin','violation','switch')})
        if 'J'in x:
            b.update(keep_I=int(not x['I']['hit'] or x['J']['hit']),keep_T=int(not x['T']['hit'] or x['J']['hit']),
                 new_unsafe_I=int(x['J']['violation'] and not x['I']['violation']),
                 early_I=int(x['J']['time']<1200<=x['I']['time']),
                 lost_union=int(bool(x['I']['hit'] or x['T']['hit']) and not x['J']['hit']))
        out.append(b)
    return out

def by(pairs,attr):
    groups=defaultdict(list)
    for x in pairs:groups[x[attr]].append(x)
    return {k:groups[k] for k in sorted(groups)}

def metrics(pairs):
    check(len(pairs)==len({r['seed']for r in pairs})>0,'paired denominator')
    m={'n':len(pairs)}
    for g in ('11','10','01','00'):
        m['n_'+g]=sum(r['pair']==g for r in pairs)
    for r in ('I','T','J'):
        if r not in pairs[0]:continue
        vals=[x[r] for x in pairs]
        end=[x for x in vals if x['time']==1200 and not x['violation']]
        m.update({
            r+'_hit':sum(q['hit'] for q in vals),
            r+'_G':sum(q['G'] for q in vals)/len(vals),
            r+'_early':sum(q['time']<1200 for q in vals),
            r+'_unsafe':sum(q['violation'] for q in vals),
            r+'_refused':sum(q['reason']=='CERTIFICATION_REJECTED' for q in vals),
            r+'_other_rejected':sum(q['reason']=='EXECUTION_REJECTED' for q in vals),
            r+'_min_margin':min(q['margin'] for q in vals),
            r+'_n_end':len(end),
            r+'_abs_d':sum(abs(q['d']) for q in end)/len(end) if end else None,
            r+'_abs_v':sum(abs(q['v']) for q in end)/len(end) if end else None})
    if 'J' in pairs[0]:
        m.update(lost_union=sum((x['I']['hit'] or x['T']['hit']) and not x['J']['hit'] for x in pairs),
                 rescued_both_miss=sum(x['pair']=='00' and x['J']['hit'] for x in pairs))
        for s in 'IT':
            m['gain_'+s]=sum(v['J']['hit']>v[s]['hit'] for v in pairs)
            m['loss_'+s]=sum(v['J']['hit']<v[s]['hit'] for v in pairs)
            m['new_unsafe_'+s]=sum(v['J']['violation']>v[s]['violation'] for v in pairs)
            m['new_early_'+s]=sum(v['J']['time']<1200<=v[s]['time'] for v in pairs)
    return m

def difference(pairs,plus,minus,boot=True):
    check(plus!=minus,'method')
    delta=np.array([x[plus]['hit']-x[minus]['hit'] for x in pairs])
    a,b=int(sum(delta>0)),int(sum(delta<0))
    out=dict(n=len(pairs),win=a,loss=b,net=a-b,rate_difference=float(delta.mean()),
             G_difference=float(np.mean([q[plus]['G']-q[minus]['G']for q in pairs])),
             paired_p=float(binomtest(a,a+b,p=.5,alternative='two-sided').pvalue) if a+b else 1.)
    if boot:
        rng=np.random.default_rng(2026122903)
        p=np.zeros((10000,2))
        for z in by(pairs,'tile').values():
            d=np.array([[x[plus]['hit']-x[minus]['hit'],x[plus]['G']-x[minus]['G']]for x in z])
            for i in range(0,len(p),500):
                draw=rng.integers(len(z),size=(500,len(z)))
                p[i:i+500]+=d[draw].sum(axis=1)
        q=np.quantile(p/len(pairs),[.025,.975],axis=0).T
        out.update(paired_ci=q[0].tolist(),G_ci=q[1].tolist())
    return out

def summarize(folder,rows,boot=False):
    names='ITJ' if 'J'in rows[0] else 'IT'
    total=metrics(rows)
    a=dict(stats=total,categories={s:dict(Counter(r[s]['reason'] for r in rows))for s in names},
           comparisons={l+'-'+r:difference(rows,l,r,boot) for l in names for r in names if names.index(l)>names.index(r)})
    save(folder/'totals.json',a)
    u=details(rows)
    table(folder/'pairs.csv',u)
    if 'J' in names:
        bad=[x for x in u if x['lost_union'] or x['new_unsafe_I'] or x['early_I']]
        if bad:table(folder/'losses.csv',bad)
    for key in ('source','tile','direction','pair','cause'):
        table(folder/('by_'+key+'.csv'),[dict(group=k,**metrics(g)) for k,g in by(rows,key).items()])
    return a

if __name__=='__main__':
    for k in sys.argv[1:]:
        p=sample(k)
        a=summarize(D/'reports'/k,p,k in ('confirm','focus_confirm'))
        print(k,a)
