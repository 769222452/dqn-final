"""Recompose fully observed, one-change policies. A trajectory cannot be spliced twice."""
from collections import Counter
import gzip,sys
from pilot import D,check,read,enc,save,sha
from audit import table,signed
from value import infer,fit_fold,CLOCKS,MODELS,features,predict,fit_endpoint
import numpy as np

def validate(labels,pool):
    check(len(labels)==84 and len({r['seed'] for r in labels})==28,'wrong denominator')
    keys={(a['seed'],a['i']):a for a in pool}
    check(len(keys)==len(pool) and len({r['seed'] for r in pool})==132,'endpoint pool')
    for s in {r['seed'] for r in labels}:
        seq=[r for r in labels if r['seed']==s]
        check(sorted(r['i'] for r in seq)==list(CLOCKS) and len({r['tile'] for r in seq})==1,'sequence')
        for r in seq:
            b=r['before'];a=r['after']
            check(b==seq[0]['before'] and r['observed']==(r['adv'] is not None)==(r['status']=='MEASURED'),'status')
            if r['reached']:
                e=keys[s,r['i']]
                check(e['tile']==r['tile'] and e['base']==r['base'] and e['obs']==r['obs']
                      and b['d']==e['d'] and b['v']==e['v'],'wrong baseline')
            if r['observed']:
                check(r['adv']==a['g']-b['g'] and r['target']!=r['base'] and np.isfinite(r['adv']),'wrong value')
            else:check(b==a,'ineligible action executed')
def auc(y,p):
    d=[(a>b)+.5*(a==b) for a,ok in zip(p,y) if ok for b,bad in zip(p,y) if not bad]
    return float(np.mean(d)) if d else None
def score(rows):
    base=[r['before'] for r in rows]
    z=[r['after'] for r in rows]
    gain=np.array([a['hit']-b['hit'] for a,b in zip(z,base)])
    delta=np.array([a['g']-b['g'] for a,b in zip(z,base)])
    tiles=np.array([r['tile'] for r in rows])
    unique=sorted(set(tiles))
    g=np.array([[gain[tiles==k].sum(),delta[tiles==k].sum(),(tiles==k).sum()] for k in unique])
    rng=np.random.default_rng(33017)
    boot=g[rng.integers(len(g),size=(10000,len(g)))].sum(1)
    lo,hi=np.quantile(boot[:,:2]/boot[:,2:],[.025,.975],axis=0)
    return dict(n=len(rows),base=sum(a['hit'] for a in base),hits=sum(a['hit'] for a in z),
                win=int((gain>0).sum()),loss=int((gain<0).sum()),net=int(gain.sum()),
                edge_loss=sum(b['group']=='edge' and not a['hit'] for b,a in zip(base,z)),
                short_win=sum(b['group']=='short' and a['hit'] for b,a in zip(base,z)),
                long_win=sum(b['group']=='long' and a['hit'] for b,a in zip(base,z)),
                chosen=sum(r['tag']!='I' for r in rows),
                positive=int((delta>1e-10).sum()),negative=int((delta< -1e-10).sum()),
                mean_G=float(np.mean([a['g'] for a in z])),dg=float(delta.mean()),
                hit_lo=float(lo[0]),hit_hi=float(hi[0]),dg_lo=float(lo[1]),dg_hi=float(hi[1]),
                MAE_D=float(np.mean([abs(a['d']) for a in z])),MAE_V=float(np.mean([abs(a['v']) for a in z])),
                physical=sum(a['physical'] for a in z),min_margin=min(a['margin'] for a in z))
def resolve(seq,model):
    # Only already-observed state / teacher proposals until the first take.
    b=seq[0]
    out=dict(seed=b['seed'],tile=b['tile'],before=b['before'],after=b['before'],method=model,tag='I')
    for r in seq:
        if r['observed'] and (model==r['tag'] or (model in MODELS and r['pred'][model]['take'])):
            out.update(after=r['after'],tag=r['tag'])
            break
    return out
def endpoint_metrics(pool):
    # Predictions for all observations, out of tile. Only historical 120 summarized separately.
    rows=[]
    for k in sorted({r['tile'] for r in pool}):
        tr=[r for r in pool if r['tile']!=k]
        te=[r for r in pool if r['tile']==k]
        check(not {r['seed'] for r in te}.intersection(r['seed'] for r in tr),'group contamination')
        for i in CLOCKS:
            f=fit_endpoint(tr,i)
            for r in te:
                if r['i']!=i:continue
                z=predict(f,features(i,r['obs'],r['base']))
                rows.append(dict(seed=r['seed'],tile=k,clock=i*48,group=r['group'],d=r['d'],v=r['v'],
                    predD=float(z[0]),predV=float(z[1]),rawD=100*r['obs'][13],rawV=100*r['obs'][14],valid=r['obs'][18]))
    table('forecast.csv',rows)
def run():
    labels=read(D/'labels.json')
    pool=read(D/'endpoint_pool.json')
    validate(labels,pool)
    models={tile:fit_fold(labels,pool,tile) for tile in sorted({r['tile'] for r in labels})}
    z=dict(models=models,code=sha((D/'value.py').read_bytes()),labels=sha(enc(labels)),pool=sha(enc(pool)))
    save(D/'folds.json.gz',gzip.compress(enc(z),mtime=0))
    endpoint_metrics(pool)
    predictions=[]
    for r in labels:
        if not r['reached']:continue
        pred=infer(models[r['tile']],r['i'],r['obs'],r['base'],r['target'],r['observed'])
        r['pred']=pred
        x=dict(seed=r['seed'],tile=r['tile'],clock=r['clock_s'],group=r['before']['group'],
               observed=r['observed'],adv=r['adv'],pred_D=pred['pred_D'],pred_V=pred['pred_V'])
        for m in MODELS:
            x.update({m+'_'+k:v for k,v in pred[m].items()})
        predictions.append(x)
    table('oof.csv',predictions)
    outcomes=[];details=[];summary=[]
    for method in ('I','Q1','Q12','Q17',*MODELS):
        rows=[]
        for s in sorted({r['seed'] for r in labels}):
            seq=sorted([r for r in labels if r['seed']==s],key=lambda r:r['i'])
            a=resolve(seq,method)
            b=a['before'];z=a['after']
            rows.append(a)
            details.append(dict(seed=s,tile=a['tile'],group=b['group'],method=method,selected=a['tag'],
                hit0=b['hit'],hit1=z['hit'],dD=z['d'],dV=z['v'],deltaG=z['g']-b['g'],
                physical=z['physical'],reason=z['reason']))
        summary.append(dict(method=method,**score(rows)))
        if method in MODELS:
            for t in CLOCKS:
                rr=[r for r in labels if r['i']==t and r['observed']]
                eff=[r for r in rr if r['pred'][method]['value'] is not None]
                y=[r['adv']>1e-10 for r in eff]
                v=[r['pred'][method]['value'] for r in eff]
                take=[r for r in eff if r['pred'][method]['take']]
                outcomes.append(dict(model=method,clock=t*48,measured=len(rr),scored=len(eff),positive=sum(y),
                    auc=auc(y,v),take=len(take),take_good=sum(r['adv']>1e-10 for r in take),
                    take_bad=sum(r['adv']< -1e-10 for r in take),
                    saves=sum(r['after']['hit']>r['before']['hit'] for r in take),losses=sum(r['lost'] for r in take)))
    table('policies.csv',details)
    table('summary.csv',summary)
    table('actions.csv',outcomes)
    for r in summary:print(*(r[k] for k in ('method','hits','win','loss','chosen','positive','negative','dg')))
if __name__=='__main__':run()
