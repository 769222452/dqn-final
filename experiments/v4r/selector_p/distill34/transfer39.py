"""Measure transfer to new training points and the incremental value of extra data.

No new rollout is generated here. Every non-null training choice has an
observed outcome on the exact same physical trajectory. Final model selection
and statistical confirmation use separate from-zero experiments.
"""
from bench import *
import argparse, select35, value35, evaluate34, population, defer39 as defer
import bridge39, contrast39, return37, schedule39, sparse39, improve36
from learn34 import at
SOURCES=schedule39.SOURCES+defer.SOURCES+('transfer39',)
GROUPS=('historical','rescue_fit','fresh_fit')
CURRENT='energy_fresh_fit'

def disable_outcome_auxiliary(head):
    """Remove only the three teacher-conditioned regressions.

    The shared Gram matrix and inputs are fixed and independent of teacher
    results. The multiple right-hand sides of the linear solve are separate.
    Neighbor moments include only the first seven (teacher-free) columns.
    """
    clean={}
    for j,z in head.items():
        arms={}
        for a,r in z['arms'].items():
            alpha=r['alpha'].copy()
            check(alpha.shape[1]==13 and r['neighbors'].shape[1]==7,'output layout')
            alpha[:,7:10]=0.
            arms[a]=dict(r,alpha=alpha)
        clean[j]=dict(x=z['x'],arms=arms)
    return clean

def deploy_score(head,rows,tag,fold):
    clean=disable_outcome_auxiliary(head)
    scores=[]
    for r in rows:
        check(r['group']==CURRENT,'fresh training only')
        for h,aux in ((head,'observed'),(clean,'excluded')):
            for mode in ('ordinary','defer'):
                arm=defer.offline(r,h,'increment',mode)
                label='_'.join((tag,aux,mode))
                scores.append(select35.score(r,label,arm,fold))
    return scores

def subsets(rows):
    tasks=population.cases('fresh_fit')
    rank={x['seed']:x['rep'] for x in tasks}
    check(len(tasks)==len(rank)==408 and Counter(rank.values())=={0:136,1:136,2:136},'fresh ledger')
    for fold,tr,te in value35.folds(rows):
        observed={q['tile']for q in tr}
        test=[q for q in te if q['group']==CURRENT]
        check(observed.isdisjoint({q['tile']for q in test}),'held tile in training')
        for k in range(4):
            fit=[q for q in tr if q['group']!=CURRENT or rank[q['seed']]<k]
            check(sum(r['group']==CURRENT for r in fit)==k*len(observed),'unequal tile exposure')
            yield fold,k,fit,test

def fixed(rows):
    out=[]
    uid,rs=verified('fresh_fit',True)
    forecast=np.asarray(bridge39.improve37.material()['coast']['coef'])
    for r in rows:
        s=r['seed'];key=s+'_I'
        q=unpack(uid,key,rs[key]['sha'])['decisions']
        for name,m in [('forecast',sparse39.fixed()),('physical',schedule39.fixed())]:
            a=None
            for j,arms in sorted(r['menu'].items()):
                if str(j)not in m:continue
                if j==13 and 12 not in r['menu']:continue
                point=sparse39.point(at(q[j]),at(q[j-1]),forecast)
                a=schedule39.decide(m,j,point,arms)
                if a:break
            out.append(select35.score(r,name,a,'fixed'))
        a=bridge39.offline({},r,'rule')
        out.append(select35.score(r,'wide_rule',a,'fixed'))
    return out

def review(z,policy,ref):
    sub={r['seed']:r for r in z if r['method']==policy}
    other={r['seed']:r for r in z if r['method']==ref}
    check(set(sub)==set(other) and len(sub)==408 and
          sum(r['method']==policy for r in z)==sum(r['method']==ref for r in z)==408,'common sample')
    pairs=[(sub[k],other[k])for k in sub]
    return dict(A=policy,B=ref,n=len(sub),A_only=sum(a['J']>b['J']for a,b in pairs),
                B_only=sum(a['J']<b['J']for a,b in pairs),decisions_changed=sum(a['choice']!=b['choice']for a,b in pairs),
                gain_G=float(np.mean([a['gain_G']-b['gain_G']for a,b in pairs])))

def analyze():
    spec,rows,ids=defer.inputs(GROUPS,False)
    fresh=[r for r in rows if r['group']==CURRENT]
    check(len(rows)==868 and len(fresh)==408,'scope')
    output=fixed(fresh);meta=[]
    for n,tags in (('H',('energy_historical',)),('HR',('energy_historical','energy_rescue_fit'))):
        train=[r for r in rows if r['group'] in tags]
        check(not {r['seed']for r in train}&{r['seed']for r in fresh},'same scenario')
        output.extend(deploy_score(contrast39.fit(train),fresh,n,'transfer'))
        meta.append(dict(fold='transfer',method=n,n=len(train),n_new=0,targets=len(fresh),cells=len({r['tile']for r in train})))
    for fold,k,tr,te in subsets(rows):
        output.extend(deploy_score(contrast39.fit(tr),te,'N'+str(k),fold))
        meta.append(dict(fold=fold,method='N'+str(k),n=len(tr),n_new=sum(r['group']==CURRENT for r in tr),
                         targets=len(te),cells=len({r['tile']for r in tr})))
    root=D/'reports/transfer39'
    table(root/'predicted_choices.csv',output)
    table(root/'splits.csv',meta)
    v=select35.summarize(output)
    check(len(v)==27 and all(z['n']==408 for z in v),'missing program or denominator')
    table(root/'counts.csv',v)
    changes=[]
    for tag in ('H','HR','N0','N1','N2','N3'):
        policy=tag+'_observed_defer'
        for contrast in (tag+'_excluded_defer',tag+'_observed_ordinary','physical','wide_rule'):
            changes.append(review(output,policy,contrast))
    for name,ref in [('HR','H'),('N1','N0'),('N2','N1'),('N3','N2'),('N3','N0')]:
        changes.append(review(output,name+'_observed_defer',ref+'_observed_defer'))
    table(root/'paired.csv',changes)
    save(root/'sources.json',dict(identities=ids,versions=evaluate34.codebook(SOURCES),
         indices=sha((population.BASE/'index.json').read_bytes()),cohorts=GROUPS,
         scope='Training assessment. Shared historical auxiliary response fits. No independent test or policy selection.'))
    for z in v:
        if z['method'].endswith('ordinary'):continue
        print(*(z[k]for k in ('method','I','T','J','gain','loss','Tgain','both_miss_gain','lostS','short_gain','unsafe')))

def actor(model):
    # Expose a separate signed-return selector with the three auxiliary
    # columns zeroed for an optional development comparison.
    return defer.actor(model)
def freeze(name):
    check(name.isidentifier()and name!='confirm','identity')
    spec,rows,ids=defer.inputs(GROUPS,False)
    raw=contrast39.fit(rows)
    h=disable_outcome_auxiliary(raw)
    sub=dict(algorithm='increment',scope='wide',spec=spec,
             heads={str(k):v for k,v in return37.encode_heads(h).items()})
    policy=dict(spec=spec,controller=sub,mode='defer',early=[])
    b=evaluate34.freeze(name,policy,'transfer39',SOURCES,ids,dict(n=len(rows),groups=GROUPS,
          auxiliary_teacher_outputs=False,opening_distillation='unchanged',mode='defer'))
    print(name,b['policy_sha'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze')
    a=p.parse_args()
    if a.freeze:freeze(a.freeze)
    else:analyze()
