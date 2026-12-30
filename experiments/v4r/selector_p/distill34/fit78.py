"""Paired real-return router. Every evaluated deployment mode is replayed by its
first action, not assigned the maximum return from actions observed in hindsight.
"""
from results76 import *
import replay77,cohort77,router78 as rt
from collections import defaultdict
OUT=ROOT/'learning'
MODEL=D/'freeze'/'local78.json.gz'

def fold_ids(rows):
    cells=sorted({x['tile']for x in rows})
    rng=np.random.default_rng(7697801)
    m={str(t):j%5 for j,t in enumerate(rng.permutation(cells))}
    return np.array([m[r['tile']]for r in rows],int)
def points(z):
    history=[];ticks={}
    for i,(o,a,base) in enumerate(z[:max(rt.SLOTS)+1]):
        p=replay77.make_point(i,o,base,a if i==0 else base)
        check(i==0 or tuple(o[24:])==history[-1][1],'lagged action mismatch')
        check(i==0 or a==base,'parent must be student on prefix')
        if i in rt.SLOTS:ticks[i]=rt.feature(history,p)
        history.append((p,tuple(a),None))
    check(set(ticks)==set(rt.SLOTS),'unreached states are not zero labels')
    return ticks

def labels(r):
    b=r['J']
    truth=[]
    for a in rt.ARMS:
        y=r[a]
        risk=(y['violation']>b['violation'] or y['time']<1200<=b['time'] or
              (y['reason'].endswith('_REJECTED') and not b['reason'].endswith('_REJECTED')))
        truth.append([y['G']-b['G'],int(y['hit']>b['hit']),int(y['hit']<b['hit']),
                      int(risk),y['margin']-b['margin'],1-b['hit']])
    return truth

def dataset():
    spec,m,db=load76('learn',True)
    check(spec['tasks']==cohort77.split('learn') and spec['arms']==['J',*rt.ARMS],'unregistered data')
    feats=[];obs=[]
    for x in spec['tasks']:
        item=db[x['seed']]
        feats.append(points(item['J']['obs']));obs.append(labels(item))
    y=np.asarray(obs,float)
    return (spec,m,db,{t:np.asarray([r[t]for r in feats])for t in rt.SLOTS},y)

def choices(x,y,fold):
    n=len(y)
    picked={k:[None]*n for k in rt.METHODS}
    for g in range(5):
        tr,te=fold!=g,fold==g
        check(min(tr.sum(),te.sum())>0,'empty folds')
        for t in rt.SLOTS:
            model=rt.fit(x[t][tr],y[tr])
            q=rt.estimate(model,x[t][te])
            for k in rt.METHODS:
                for j,a in zip(np.flatnonzero(te),rt.choose(q,t,k)):
                    if picked[k][j] is None:picked[k][j]=a
    return picked
def summary_table(task,db,fold,allchoices):
    rows=[];metrics=[]
    for name,actions in allchoices.items():
        pairs=[]
        cnt=Counter()
        for x,g,a in zip(task,fold,actions):
            s=x['seed'];b=db[s]['J']
            c=db[s][a or 'J'];pairs.append((b,c))
            if a:cnt[int(a[1])]+=1
            rows.append(dict(seed=s,tile=x['tile'],fold=int(g),mode=name,action=a or 'J',hit_J=b['hit'],hit=c['hit'],
                             current_G=b['G'],observed_G=c['G'],**compare(b,c)))
        metrics.append(dict(mode=name,selected=sum(cnt.values()),**{'at_'+str(t*48):cnt[t]for t in rt.SLOTS},**summary(pairs)))
    return rows,metrics

def freeze(tag,model,meta):
    payload=dict(heads={str(t):{k:a.tolist()for k,a in hd.items()}for t,hd in model.items()},
             schema='early-decision/78',source=meta,parent=pulse76.FROZEN,
             code={n:sha((D/(n+'.py')).read_bytes()) for n in ('fit78','router78','pulse76','cohort77','replay77')})
    raw=gzip.compress(enc(payload),compresslevel=6,mtime=0)
    path=D/'freeze'/(tag+'.json.gz')
    atom(path,raw)
    return dict(identity=digest(payload),file=sha(raw),size=len(raw))

def run():
    spec,m,db,x,y=dataset()
    task=spec['tasks'];fold=fold_ids(task)
    C=choices(x,y,fold)
    constants={'fixed_'+k:[k]*len(task) for k in rt.ARMS}
    rows,metrics=summary_table(task,db,fold,{**C,**constants})
    # Keep methods distinct. Do not select a pulse based on its own realized return.
    table(OUT/'selection.csv',rows)
    table(OUT/'scores.csv',metrics)
    labs=[]
    for i,t in enumerate(task):
        s=t['seed'];rs=db[s];j=rs['J']
        for a in rt.ARMS:
            r=rs[a];d=compare(j,r)
            labs.append(dict(seed=s,tile=t['tile'],fold=int(fold[i]),arm=a,J_hit=j['hit'],hit=r['hit'],
                J_d=j['d'],J_v=j['v'],d=r['d'],v=r['v'],q_peak=r['q_peak_kpa'],J_q_peak=j['q_peak_kpa'],
                status=r['reason'],**d))
    table(OUT/'labels.csv',labs)
    nfit=len(y)
    can_win=np.any(y[:,:,1],axis=1);can_lose=np.any(y[:,:,2],axis=1)
    groups=dict(n=nfit,windows=rt.SLOTS,options=rt.ARMS,
        rewards=nfit*len(rt.ARMS),new_safe_failures=y[:,:,3].sum(0).astype(int).tolist(),
        n_win=int(can_win.sum()),n_loss=int(can_lose.sum()),positive=int((y[:,:,0]>0.).sum()),
        negative=int((y[:,:,0]<0.).sum()),zero=int((y[:,:,0]==0.).sum()))
    heads={t:rt.fit(x[t],y)for t in rt.SLOTS}
    fp=freeze('local78',heads,dict(study=digest(spec),records=m['records'],n=nfit))
    save(OUT/'meta.json',dict(preview_only=True,model=fp,budget=groups,order=rt.METHODS))
    print(groups)
    for r in metrics:
        print(r['mode'],r['selected'],r['win'],r['loss'],r['hit'],r['new_violation'],round(r['adv'],3))
if __name__=='__main__':run()
