"""Held-tile veto diagnostics on measured training outcomes only. Does not export a policy."""
from bench import D,read,readt,table,save,digest,sha,check,np
from pathlib import Path
import math
import align61 as fit
import value35, timed39, bridge39, contrast39 as cv, return37
from sparse39 import outcome

OUT=D/'reports'/'retention64'
MODES=('current','anchor','confidence','margin','joint','change','combined')
REJECT={'CERTIFICATION_REJECTED','EXECUTION_REJECTED'}


def target(r,j):
    b=r['base']
    y=[float(b['hit']),b['margin']]
    for a in sorted(r['menu'][j]):
        real=timed39.offline(r,a,0.)
        data=outcome(r,real)
        if r['trials'][real]['status']=='UNCHANGED':
            check(data['margin']==r['trials'][real]['margin'],'unchanged trajectory evidence')
        y.extend([data['margin'],data['hit']-b['hit']])
    check(all(math.isfinite(v) for v in y),'bad training value')
    return y


def fit_aux(rows):
    # Within a decision time several eligibility sets may occur. Fit the anchor
    # on all available rows and each option on *only* its actual complete subset.
    heads={}
    for j in sorted({k for r in rows for k in r['menu']}):
        sub=[r for r in rows if j in r['menu']]
        x=np.stack([cv.features(r['inputs'][j],r['reference'].get(j))for r in sub])
        gram=return37.similarity(x,x)
        Y=[target(r,j) for r in sub]
        def solve(ix,w):
            v=np.asarray(w,float)
            avg=v.mean(0)
            z=np.linalg.solve(gram[np.ix_(ix,ix)]+.28*np.eye(len(ix)),v-avg)
            check(np.isfinite(z).all(),'nonfinite coefficients')
            return x[ix],avg,z
        group={}
        for a in sorted({a for r in sub for a in r['menu'][j]}):
            idx=[i for i,r in enumerate(sub) if a in r['menu'][j]]
            vals=[]
            for i in idx:
                n=2+2*sorted(sub[i]['menu'][j]).index(a)
                vals.append(Y[i][n:n+2])
            if len(idx)>=10:group[a]=solve(idx,vals)
        heads[j]=(solve(list(range(len(sub))),[y[:2]for y in Y]),group)
    return heads


def first(r,policy,aux):
    for j,opts in sorted(r['menu'].items()):
        now=r['reference'].get(j)
        x=r['inputs'][j]
        action=bridge39.decide(policy.get(j),x,opts,now,'increment')
        if not action:continue
        check(action in opts,'unobserved dispatch')
        xx=cv.features(x,now)
        def pred(m):
            matrix,center,weights=m
            return center+return37.similarity(xx[None,:],matrix)[0]@weights
        anchor,options=aux[j]
        check(action in options,'missing risk support')
        return action,j,tuple(map(float,(*pred(anchor),*pred(options[action]))))
    return None,None,None


def blocked(mode,p):
    check(mode in MODES,'unknown rule')
    if p is None or mode=='current':return False
    if mode=='anchor':return True
    check(all(math.isfinite(v)for v in p),'nonfinite inputs')
    probability,base_margin,updated,delta=p
    margin=updated<min(.05,base_margin)
    joint=margin and probability>=.5
    change=delta<0. and probability>=.5
    return {'confidence':probability>.82,'margin':margin,'joint':joint,
            'change':change,'combined':change or joint}[mode]


def evaluate(r,fold,choice):
    raw,j,p=choice
    actual=timed39.offline(r,raw,0.)
    b=r['base'];t=r['teacher'];z=outcome(r,actual)
    prob,bm,am,delta=p if p is not None else (None,)*4
    for method in MODES:
        veto=blocked(method,p)
        a=b if veto else z
        yield dict(seed=r['seed'],tile=r['tile'],source=r['group'],fold=fold,
            mode=method,arm=actual or 'I',clock=48*j if j is not None else None,
            vetoed=int(veto),p_I=prob,predicted_I_margin=bm,predicted_option_margin=am,
            predicted_hit_delta=delta,I=b['hit'],T=t['hit'],original=z['hit'],hit=a['hit'],
            original_G=z['G'],G=a['G'],original_margin=z['margin'],margin=a['margin'],
            lost_I=int(a['hit']<b['hit']),uncovered_T=int(a['hit']<t['hit']),
            both_gained=int(a['hit']>max(t['hit'],b['hit'])),
            gain=int(a['hit']>z['hit']),loss=int(a['hit']<z['hit']),
            violation=a['violation'],early=int(a['time']<1200),reject=int(a['reason']in REJECT),
            new_unsafe=int(a['violation']>z['violation'] or a['time']<1200<=z['time'] or
                          (a['reason']in REJECT and z['reason']not in REJECT)))


def rollup(rows,mode):
    x=[r for r in rows if r['mode']==mode]
    check(len(x)==len({r['seed']for r in x})>0,'rows')
    counts={k:sum(r[k]for r in x)for k in ('vetoed','I','T','hit','lost_I','uncovered_T','both_gained',
            'gain','loss','violation','early','reject','new_unsafe')}
    check(counts['hit']==sum(r['original']for r in x)+counts['gain']-counts['loss'],'pairing')
    return dict(mode=mode,n=len(x),**counts,low05=sum(r['margin']<.05 for r in x),
        low02=sum(r['margin']<.02 for r in x),new_low05=sum(r['margin']<.05<=r['original_margin']for r in x),
        mean_G=math.fsum(r['G']for r in x)/len(x))


def run():
    ref=read(D/'freeze/timing.json')
    spec,rows,ids=timed39.data(fit.GROUPS)
    check(ref['training']==ids and len(rows)==868 and
          digest(spec)==digest(ref['policy']['controller']['spec']),'training manifest')
    expected=readt(D/'reports/align61/cases.csv')
    source={r['seed']:r for r in expected}
    check(len(source)==len(rows)==len(expected),'support')
    result=[]
    for fold,tr,te in value35.folds(rows):
        check({r['tile']for r in tr}.isdisjoint({r['tile']for r in te}),'tile leak')
        heads=fit.model(tr);aux=fit_aux(tr)
        for r in te:
            trigger=first(r,heads,aux)
            records=list(evaluate(r,fold,trigger))
            refrow=source[r['seed']]
            v=records[0]
            check(v['arm']==refrow['original'] and v['hit']==int(refrow['hit0']) and
                  v['G']==float(refrow['G0']) and fold==int(refrow['fold']),'fold reference')
            result.extend(records)
    table(OUT/'cases.csv',[r for r in result if r['mode']=='current'])
    table(OUT/'changed.csv',[dict(seed=r['seed'],mode=r['mode'],hit=r['hit'],G=r['G'],margin=r['margin'])
           for r in result if r['vetoed']])
    summary=[rollup(result,m)for m in MODES]
    table(OUT/'summary.csv',summary)
    save(OUT/'receipt.json',dict(training=digest(ids),reference=ref['policy_sha'],script=sha(Path(__file__).read_bytes()),
         registration=sha((D/'RETENTION64_ZH.md').read_bytes()),tables={k:sha((OUT/k).read_bytes())
         for k in ('cases.csv','changed.csv','summary.csv')}))
    for q in summary:print(q['mode'],q['vetoed'],q['hit'],q['lost_I'],q['uncovered_T'],q['low05'],q['mean_G'])


if __name__=='__main__':run()
