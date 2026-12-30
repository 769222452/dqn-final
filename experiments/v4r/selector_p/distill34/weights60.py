"""Reconstruct frozen KRR support and actual dispatch using training data only.

This reader does not call fit, choose a model, or request any validation results.
The delayed program is evaluated with its own return, even when the first-stage
proposal was scored using evidence for the immediately deployed program.
"""
from bench import D, read, readt, save, sha, digest, check, table, np
from pathlib import Path
from collections import Counter
import math
import contrast39 as cv, return37 as kernel, timed39 as timed, bridge39 as bridge
from sparse39 import outcome

OUT=D/'reports'/'weights60'


def finite(v):
    check(np.isfinite(v).all(),'non-finite evidence')


def verify_arm(a,ind,Y,gram):
    mask=np.array([7,8,9])
    check(len(ind)==len(set(ind))==len(Y)>=10,'missing or duplicate fitted support')
    check(np.array_equal(a['index'],ind),'different support order')
    check(Y.shape==(len(ind),13) and a['alpha'].shape==Y.shape,'target dimensions')
    for m in (Y,a['alpha'],a['neighbors'],gram):finite(m)
    check(np.array_equal(a['neighbors'],Y[:,:7]),'wrong local support')
    check(np.all(a['alpha'][:,mask]==0),'teacher outcome weights active')
    y=Y.copy()
    y[:,mask]=0.
    # Confirm normal equations directly, without estimating a new model.
    residual=gram[np.ix_(ind,ind)]@a['alpha']+.28*a['alpha']-y
    err=float(np.max(np.abs(residual)))
    check(math.isfinite(err) and err<1e-8,'bad regularized equations')
    return err


def audit(rows,heads):
    report=[]
    covered=Counter()
    check(len(rows)==len({q['seed'] for q in rows})>0,'repeated training row')
    check(set(heads)=={j for q in rows for j in q['menu']},'head mismatch')
    for j,h in sorted(heads.items()):
        sub=[r for r in rows if j in r['menu']]
        x=np.stack([cv.features(r['inputs'][j],r['reference'].get(j)) for r in sub])
        check(np.array_equal(x,h['x']),'input matrix drift')
        gram=kernel.similarity(x,x)
        expected=set()
        for k in sorted({k for r in sub for k in r['menu'][j]}):
            inds=[u for u,r in enumerate(sub) if k in r['menu'][j]]
            check(all(sub[u]['trials'][k]['status'] in ('MEASURED','UNCHANGED','NOT_REACHED')
                      for u in inds),'unknown label')
            idx=[u for u in inds if sub[u]['trials'][k]['status']=='MEASURED']
            if len(idx)<10:continue
            expected.add(k)
            check(k in h['arms'],'missing fitted arm')
            y=np.stack([cv.targets(sub[u],j,k) for u in idx])
            err=verify_arm(h['arms'][k],idx,y,gram)
            for u in idx:covered[sub[u]['seed']]+=1
            z=y[:,0]
            report.append(dict(t_s=48*j,arm=k,n=len(idx),unique_tiles=len({sub[u]['tile'] for u in idx}),
                     positive=int(sum(z>0)),zero=int(sum(z==0)),negative=int(sum(z<0)),
                     recovered=int(sum(y[:,1])),lost=int(sum(y[:,2])),risk_flag=int(sum(y[:,3])),
                     better_than_reference=int(sum(y[:,5])),worse_than_reference=int(sum(y[:,6])),
                     max_abs_residual=err))
        check(set(h['arms'])==expected,'extra action in head')
    return report,covered


def dispatch(rows,heads,cut,expected):
    check(len(rows)==len(expected) and set(expected)=={q['seed'] for q in rows},'denominator drift')
    trace=[]
    for r in rows:
        s=r['seed'];case=expected[s]
        raw=bridge.offline(heads,r,'increment')
        choice=timed.offline(r,raw,cut)
        before,after=[outcome(r,a) for a in (raw,choice)]
        measured=bool(choice and r['trials'][choice]['status']=='MEASURED')
        check((choice or 'I')==case['arm'] and int(case['J'])==after['hit'] and
              bool(case['adv'])==measured and
              (not measured or float(case['adv'])==after['G']-r['base']['G']),'deployment credit error')
        if raw==choice:continue
        check((raw,choice)==('catch','catch_later'),'unregistered postprocessing')
        trace.append(dict(seed=s,tile=r['tile'],I=r['base']['hit'],T=r['teacher']['hit'],
                   predicted_surplus=r['criteria'][12]['v'],immediate_hit=before['hit'],delayed_hit=after['hit'],
                   immediate_G=before['G'],delayed_G=after['G'],delta=after['G']-before['G'],
                   gain=int(after['hit']>before['hit']),loss=int(after['hit']<before['hit'])))
    return trace


def main():
    f=read(D/'freeze'/'timing.json');c=read(D/'freeze'/'confirm.json')
    check(digest(f['policy'])==f['policy_sha']==c['policy_sha']==digest(c['policy']),'different frozen policy')
    groups=['historical','rescue_fit','fresh_fit']
    check(f['description']['groups']==groups and f['description']['omit_teacher_outputs'] and
          not f['policy']['early'] and f['policy']['cut']==0,'wrong version')
    spec,rows,ids=timed.data(groups)
    ctrl=f['policy']['controller']
    check(ids==f['training'] and digest(spec)==digest(ctrl['spec']) and ctrl['algorithm']=='increment' and
          ctrl['scope']=='wide' and len(rows)==f['description']['n'],'source drift')
    heads=kernel.as_arrays(ctrl['heads'])
    details,covered=audit(rows,heads)
    expected=[x for g in groups for x in readt(D/'reports'/'check_timing'/(g+'.csv'))]
    check(len(expected)==len(rows),'wrong fitted task count')
    diff=dispatch(rows,heads,f['policy']['cut'],{x['seed']:x for x in expected})
    totals={k:sum(q[k] for q in details) for k in ('n','positive','negative','zero','recovered','lost','risk_flag')}
    hist=[covered[x['seed']] for x in rows]
    check(totals['n']==sum(hist)==totals['positive']+totals['negative']+totals['zero'],'label denominator')
    summary=dict(coefficients=totals,unique_training_cases=len(rows),with_measured_labels=len(covered),
                 max_abs_residual=max(q['max_abs_residual'] for q in details),
                 n_arms=len(details),n_times=len(heads),
                 labels_per_task_min_median_max=[min(hist),float(np.median(hist)),max(hist)],
                 retimed=len(diff),retimed_gains=sum(x['gain'] for x in diff),
                 retimed_losses=sum(x['loss'] for x in diff),retimed_delta_G_sum=math.fsum(x['delta'] for x in diff),
                 policy=c['policy_sha'],sources=digest(ids),script=sha(Path(__file__).read_bytes()))
    table(OUT/'support.csv',details)
    if diff:table(OUT/'retimed_training.csv',diff)
    save(OUT/'audit.json',summary)
    print(summary)


if __name__=='__main__':main()
