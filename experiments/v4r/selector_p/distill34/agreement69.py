"""Observable disagreement at decision time. Diagnostic training replay only."""
import math
from collections import Counter
from pathlib import Path
from itertools import product
from bench import D,read,readt,check,save,sha,digest,table
import value35,timed39,bridge39,sparse39,schedule39,align61,support67

DEST=D/'reports/agreement69'
MODES=tuple(product((3,4),('anchor','rule','wait'),(False,True)))
BAD={'CERTIFICATION_REJECTED','EXECUTION_REJECTED'}

def method(mode):
    req,fall,always=mode
    return str(req)+'_'+fall+('_always' if always else '_disagree')

def opinion(r,model,j):
    a=bridge39.decide(model.get(j),r['inputs'][j],r['menu'][j],r['reference'].get(j),'increment')
    check(not a or a in r['menu'][j],'invalid proposal')
    return timed39.offline(r,a,0.)

def votes(r,models):
    schedule=schedule39.fixed()
    for j,opts in sorted(r['menu'].items()):
        fixed=schedule39.decide(schedule,j,r['criteria'][j],opts)
        if j==13 and 12 not in r['menu']:fixed=None
        primary=opinion(r,models[0],j)
        if not primary and not fixed:continue
        backup=[opinion(r,m,j)for m in models[1:]]
        check(len(backup)==4,'ensemble')
        yield j,primary,fixed,backup.count(primary)

def route(events,mode):
    check(mode in MODES,'design')
    required,fallback,include_agreed=mode
    owner=None
    ignored=0
    first=-1
    for tick,primary,physical,vote in events:
        check(0<=vote<=4 and (primary or physical),'invalid decision')
        if owner=='rule':
            if physical:return physical,first,ignored
            continue
        if owner=='timing':
            if primary:return primary,first,ignored
            continue
        if primary==physical and not include_agreed:return primary,first,ignored
        if first<0:first=vote
        if vote>=required:
            owner='timing'
            if primary:return primary,first,ignored
            continue
        ignored+=1
        if fallback=='anchor':return None,first,ignored
        if fallback=='rule':
            owner='rule'
            if physical:return physical,first,ignored
        # waiting leaves the unmodified baseline at this tick
    return None,first,ignored

def case(r,models,fold,expected):
    events=list(votes(r,models))
    t=next((v[1]for v in events if v[1]),None)
    p=next((v[2]for v in events if v[2]),None)
    b=r['base'];teacher=r['teacher']['hit']
    before=sparse39.outcome(r,t)
    check(expected['action']==(t or 'I') and int(expected['fold'])==fold and
          before['G']==float(expected['G']) and before['hit']==int(expected['hit']),'replay')
    for mode in MODES:
        a,v,blocked=route(events,mode)
        u=sparse39.outcome(r,a)
        best=max(b['hit'],teacher)
        yield dict(seed=r['seed'],tile=r['tile'],fold=fold,source=r['group'],mode=method(mode),first_votes=v,
            blocks=blocked,old=t or 'I',rule=p or 'I',decision=a or 'I',I=b['hit'],T=teacher,J=before['hit'],
            hit=u['hit'],G=u['G'],ref_G=before['G'],changed=int(t!=a),
            kept_before=int(before['hit'] and best),recovered_old=int(u['hit']>before['hit'] and best),
            newly_lost_old=int(u['hit']<before['hit'] and best),loss_I=int(u['hit']<b['hit']),
            loss_T=int(u['hit']<teacher),gain=int(u['hit']>before['hit']),loss=int(u['hit']<before['hit']),
            rescue=int(u['hit']>best),low05=int(u['margin']<.05),violation=u['violation'],early=int(u['time']<1200),
            reject=int(u['reason'] in BAD),new_bad=support67.adverse(u,before),new_bad_I=support67.adverse(u,b))

def summary(name,rows):
    n=len(rows)
    check(n==len({v['seed']for v in rows})>0 and all(v['mode']==name for v in rows),'incomplete')
    k=('I','T','J','hit','changed','recovered_old','newly_lost_old','loss_I','loss_T','gain','loss',
       'rescue','low05','violation','early','reject','new_bad','new_bad_I')
    d={q:sum(v[q]for v in rows)for q in k}
    check(d['hit']-d['J']==d['gain']-d['loss'],'paired counts')
    base=math.fsum(v['ref_G'] for v in rows)/n
    new=math.fsum(v['G'] for v in rows)/n
    ok=d['hit']>=d['J'] and new>=base and d['recovered_old']>0 and not (
       d['newly_lost_old'] or d['new_bad'] or d['new_bad_I'])
    return dict(mode=name,n=n,**d,ref_G=base,mean_G=new,eligible=int(ok))

def run():
    proof=read(D/'reports/support67/receipt.json')
    x=D/'reports/support67/cases.csv'
    check(proof['files'][x.name]==sha(x.read_bytes()) and
          proof['code']==sha(Path(support67.__file__).read_bytes()),'support receipt')
    prev={v['seed']:v for v in readt(x)if v['policy']=='timing'}
    spec,rows,ids=timed39.data(align61.GROUPS)
    check(len(rows)==len(prev)==868 and {v['seed']for v in rows}==set(prev) and
          digest(ids)==proof['training'],'training inputs')
    splits={i:{v['tile']for v in te}for i,_,te in value35.folds(rows)}
    totals=[];folds=[];detail=[]
    for i,train,te in value35.folds(rows):
        check(not splits[i]&{r['tile']for r in train},'outer')
        models=[align61.model(train)]
        for j in sorted(splits):
            if j==i:continue
            tr=[r for r in train if r['tile'] not in splits[j]]
            check(not (splits[i]|splits[j])&{r['tile']for r in tr},'member')
            models.append(align61.model(tr))
        subs=[]
        for r in te:subs.extend(case(r,models,i,prev[r['seed']]))
        for mode in MODES:
            label=method(mode)
            folds.append(dict(held=i,**summary(label,[x for x in subs if x['mode']==label])))
        detail.extend(subs)
        print('fold',i,len(train),len(te),flush=True)
    for mode in MODES:
        m=method(mode)
        sub=[v for v in detail if v['mode']==m]
        out=summary(m,sub)
        check(out['n']==len(rows) and out['J']==743,'missing data')
        totals.append(out)
        print(m,out['hit'],out['loss_I'],out['loss_T'],out['recovered_old'],out['newly_lost_old'],out['eligible'])
    files={}
    for name,entries in (('summary',totals),('folds',folds),('cases',detail)):
        f=DEST/(name+'.csv')
        table(f,entries);files[f.name]=sha(f.read_bytes())
    save(DEST/'receipt.json',dict(code=sha(Path(__file__).read_bytes()),training=proof['training'],link=digest(proof),
        protocol=sha((D/'AGREEMENT69_ZH.md').read_bytes()),files=files,approved=[r['mode']for r in totals if r['eligible']]))

if __name__=='__main__':run()
