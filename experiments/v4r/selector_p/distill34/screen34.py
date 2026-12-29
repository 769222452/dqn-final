"""Tile-held gate diagnostics. The intervention library is fixed. Never use these as independent flights."""
from bench import *
import learn34 as l
import options34
from collections import defaultdict
from itertools import chain

def folds(rows):
    # Every intervention and endpoint with the same task tile is on one side.
    h={r['tile'] for r in rows}
    order=sorted(h,key=lambda t:sha(('holdgate'+t).encode()))
    ids={t:j%5 for j,t in enumerate(order)}
    for i in range(5):
        train=[r for r in rows if ids[r['tile']]!=i]
        test=[r for r in rows if ids[r['tile']]==i]
        check(train and test and not ({r['tile']for r in train}&{r['tile']for r in test}),'tile overlap')
        yield i,train,test

def prepare(runs,arms):
    rows=[]
    for k in runs:
        z=l.rows_of(k,arms)
        rows.extend(z)
    check(len(rows)==len({r['seed']for r in rows}),'repeat case')
    check(all(set(arms)<=set(r['trials']) for r in rows),'all considered options must have trials')
    return rows

def evaluate(rows,arms,configs):
    out=[]
    for i,tr,te in folds(rows):
        heads=l.train(tr,arms)
        for r in te:
            predictions={tick:l.scores(heads[str(tick)],r['obs'][tick])for tick in sorted(r['obs']) if str(tick)in heads}
            base=r['base']
            for method,c in configs.items():
                k=None
                for t,v in predictions.items():
                    k=l.select(v,c)
                    if k:break
                z=r['trials'][k] if k else base
                check(not k or z['status']!='NOT_REACHED','time travel')
                out.append(dict(method=method,seed=r['seed'],tile=r['tile'],fold=i,source=r['run'],arm=k or 'I',
                   measured=int(bool(k) and z['status']=='MEASURED'),hit=z['hit'],before=base['hit'],
                   gain=int(z['hit']>base['hit']),loss=int(z['hit']<base['hit']),
                   unsafe=int(z['violation']>base['violation']),newearly=int(z['time']<1200<=base['time']),
                   delta_G=z['G']-base['G'],d0=base['d'],v0=base['v'],d1=z['d'],v1=z['v']))
    return out

def summary(rows):
    out=[]
    subsets=['all']+sorted({r['source'] for r in rows})
    for name in dict.fromkeys(subsets):
        for k in sorted({r['method']for r in rows}):
            z=[r for r in rows if r['method']==k and (name=='all' or r['source']==name)]
            check(len(z)==len({r['seed']for r in z}),'wrong denominator')
            out.append(dict(source=name,method=k,n=len(z),chosen=sum(q['arm']!='I' for q in z),
                **{key:sum(q[key] for q in z) for key in ('measured','hit','before','gain','loss','unsafe','newearly')},
                mean_adv=float(np.mean([r['delta_G']for r in z]))))
    return out

def potential(rows,arms):
    out=[]
    for r in rows:
        b=r['base']
        x=dict(seed=b['seed'],tile=b['tile'],d=b['d'],v=b['v'],base=b['hit'])
        wins=[k for k in arms if r['trials'][k].get('hit')==1 and r['trials'][k].get('violation')==0]
        alt_losses=[k for k in arms if r['trials'][k].get('lost')]
        out.append(dict(**x,possible=int(bool(b['hit'] or wins)),positive=sum((r['trials'][k].get('adv')or 0)>1e-10 for k in arms),
                     wins=' '.join(wins),harmful=' '.join(alt_losses)))
    return out

def report(name,runs,arms=options34.DEFAULT):
    rows=prepare(runs,arms)
    tests=evaluate(rows,arms,l.settings())
    stats=summary(tests)
    opt=potential(rows,arms)
    folder=D/'reports'/name
    table(folder/'oof.csv',tests)
    table(folder/'scores.csv',stats)
    table(folder/'potential.csv',opt)
    print('known feasible in measured options, incl. original',sum(x['possible'] for x in opt),'/',len(rows))
    for r in stats:
        if r['source']=='all':print(r)
if __name__=='__main__':
    report(sys.argv[1],sys.argv[2:])
