"""Compare fixed programs with one and two return-gate updates, kept separate by complete target tiles."""
from bench import *
import value35 as val
import options34, energy35, evaluate34
import argparse

def inputs(runs):
    plan=read(D/'runs'/runs[0]/'plan.json')
    family='35' if plan.get('module')=='energy35' else '34'
    menu=energy35.DEFAULT if family=='35' else options34.DEFAULT
    spec=dict(family=family,arms=list(menu),aux=plan['aux'])
    rows=[]
    for run in runs:rows.extend(val.data(run,spec))
    check(len(rows)==len(set(r['seed'] for r in rows)),'do not mix repeated fields across runs')
    return spec,rows

def score(row,method,key,fold):
    b=row['base'];t=row['teacher'];w=row['trials'][key] if key else b
    check(w.get('status')!='NOT_REACHED','not available to a deployable policy')
    q='T' if t['hit'] else '-'
    group=('S'if b['hit'] else '-')+q
    return dict(seed=row['seed'],tile=row['tile'],run=row['group'],fold=fold,method=method,choice=key or 'I',pair=group,
        I=b['hit'],T=t['hit'],J=w['hit'],gain=int(w['hit']>b['hit']),loss=int(w['hit']<b['hit']),
        Tgain=int(w['hit']>b['hit'] and t['hit']),both_miss_gain=int(w['hit']>b['hit'] and not t['hit']),
        lostShared=int(b['hit'] and t['hit'] and not w['hit']),lostS=int(b['hit'] and not t['hit'] and not w['hit']),
        lostT=int(t['hit'] and not w['hit']),short_gain=int(w['hit']>b['hit'] and b['d']< -5.),
        d0=b['d'],d1=w['d'],v0=b['v'],v1=w['v'],gain_G=w['G']-b['G'],against_T=w['G']-t['G'],
        observed=int(bool(key) and w['status']=='MEASURED'),unsafe=int(w['violation']>b['violation']),
        early=int(w['time']<1200<=b['time']))

def summarize(z):
    summary=[]
    for k in sorted({r['method']for r in z}):
        rows=[r for r in z if r['method']==k]
        check(len(rows)==len({r['seed'] for r in rows}),'duplicate outcome')
        a=dict(method=k,n=len(rows),choose=sum(x['choice']!='I'for x in rows))
        a.update({j:sum(r[j] for r in rows) for j in ('I','T','J','gain','loss','Tgain','both_miss_gain','lostShared','lostS',
                'lostT','short_gain','observed','unsafe','early')})
        a.update(mean_G_I=float(np.mean([r['gain_G'] for r in rows])),mean_G_T=float(np.mean([r['against_T']for r in rows])))
        summary.append(a)
    return summary

def cv(spec,rows):
    stats=[]
    clock=val.choice_clock(spec)
    for i,tr,te in val.folds(rows):
        base=val.fit_heads(tr,spec)
        preds=val.infer(te,base)
        for r in te:
            for a in spec['arms']:
                opt=a if clock[a] in r['x'] and a not in r.get('disabled',()) else None
                stats.append(score(r,'constant_'+a,opt,i))
        for label,setting in val.settings().items():
            second,_=val.improve(tr,spec,setting)
            preds2=val.infer(te,second)
            for r in te:
                for number,values in ((1,preds),(2,preds2)):
                    a=val.first(values[r['seed']],setting)
                    stats.append(score(r,'q%d_'%number+label,a,i))
    return stats

def run(name,runs):
    spec,rows=inputs(runs)
    out=D/'reports'/name
    z=cv(spec,rows)
    stats=summarize(z)
    table(out/'all.csv',z)
    table(out/'scores.csv',stats)
    print('method, J/I/T, +, -, T-only gains, both-miss gains, short gains, new risks')
    for q in stats:
        print(q['method'],q['J'],q['I'],q['T'],q['gain'],q['loss'],q['Tgain'],q['both_miss_gain'],q['short_gain'],q['unsafe']+q['early'])
    for k in runs:
        table(out/(k+'.csv'),summarize([r for r in z if r['run']==k]))
    save(out/'definition.json',dict(runs={k:verified(k)[0]for k in runs},spec=spec,conditions=val.settings(),
        description='Whole-tile out of fold gate fitting. Shared auxiliary model prefit. Not a new evaluation cohort.',
        source=evaluate34.codebook(val.SOURCES),entry=sha(Path(__file__).read_bytes())))

def model(spec,rows,key):
    if key.startswith('constant_'):
        arm=key.removeprefix('constant_')
        check(arm in spec['arms'],'unknown constant')
        return dict(spec=spec,constant=arm),{}
    n,kind=key.split('_')
    check(n in ('q1','q2'),'stage')
    s=val.settings()[kind]
    h,w=val.improve(rows,spec,s) if n=='q2' else (val.fit_heads(rows,spec),{})
    return dict(spec=spec,setting=s,heads=h),w

def freeze(name,runs,key):
    check(name!='confirm','use a separate confirmation freeze after development')
    spec,rows=inputs(runs)
    m,w=model(spec,rows,key)
    if w:table(D/'freeze'/(name+'_waits.csv'),[dict(seed=s,tick=j,continuation=p or 'I')for(s,j),p in sorted(w.items())])
    sources={k:verified(k)[0]for k in runs}
    for k in (spec['aux'].get('forecast') or spec['aux'])['sources']:sources[k]=verified(k)[0]
    b=evaluate34.freeze(name,m,'value35',val.SOURCES,sources,dict(method=key,n=len(rows),entry=sha(Path(__file__).read_bytes())))
    print(name,b['policy_sha'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('runs',nargs='+')
    parser.add_argument('--freeze')
    opt=parser.parse_args()
    if opt.freeze:freeze(opt.name,opt.runs,opt.freeze)
    else:run(opt.name,opt.runs)
