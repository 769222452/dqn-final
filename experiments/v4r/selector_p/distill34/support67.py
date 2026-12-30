"""Nested held-tile diagnostic on already observed training branches only.

The decision front includes the proposals observable *now*, never a future
program after deferral. No classifier or table is exported for deployment.
"""
from collections import Counter,defaultdict
from pathlib import Path
import math
import align61,bridge39,timed39,schedule39,sparse39,value35
from bench import D,check,read,readt,digest,table,save,sha

DEST=D/'reports/support67'
ACTIVE=('volume','positive','matched')
ALL=('I','physical','timing')+ACTIVE
REJECT={'EXECUTION_REJECTED','CERTIFICATION_REJECTED'}

def proposal(r,m):
    # Keep the P action when the first recommendation is still in the future.
    rules=schedule39.fixed()
    decision={'timing':None,'physical':None}
    for j,options in sorted(r['menu'].items()):
        if not decision['timing']:
            selected=bridge39.decide(m.get(j),r['inputs'][j],options,r['reference'].get(j),'increment')
            if selected:
                check(selected in options,'unknown proposal')
                decision['timing']=(j,timed39.offline(r,selected,0.))
        if not decision['physical']:
            if j==13 and 12 not in r['menu']:continue
            a=schedule39.decide(rules,j,r['criteria'][j],options)
            if a:decision['physical']=(j,a)
        if decision['timing'] and decision['physical']:break
    return decision

def front(a,b):
    if a==b:return None
    first=min(t[0] for t in (a,b) if t is not None)
    def now(t):
        return t[1] if t is not None and first==t[0] else 'wait'
    check(now(a)!=now(b),'apparent divergence')
    return (first,now(a),now(b))

def adverse(new,ref):
    return int(new['violation']>ref['violation'] or new['time']<1200<=ref['time'] or
               (new['reason'] in REJECT and ref['reason'] not in REJECT))

def result(r,m):
    picks=proposal(r,m)
    a,b=picks['timing'],picks['physical']
    arm=lambda v:v[1] if v else None
    item=dict(seed=r['seed'],source=r['group'],tile=r['tile'],I=r['base'],T=r['teacher']['hit'],
        key=front(a,b),timing_name=arm(a) or 'I',physical_name=arm(b) or 'I',
        timing=sparse39.outcome(r,arm(a)),physical=sparse39.outcome(r,arm(b)))
    if item['key'] is None:check(item['timing']==item['physical'],'matched programs differ')
    return item

def support_key(front,kind):
    check(kind in ACTIVE and front is not None,'support requested without decision')
    return front if kind=='matched' else front[:2]

def assess(examples):
    check(len({r['seed'] for r in examples})==len(examples),'inner duplicate')
    n=len(examples);tiles=len({r['tile']for r in examples})
    net=sum(r['timing']['hit']-r['physical']['hit']for r in examples)
    delta=math.fsum(r['timing']['G']-r['physical']['G']for r in examples)
    new_loss=sum(r['I']['hit']and r['physical']['hit']and not r['timing']['hit']for r in examples)
    new_danger=sum(adverse(r['timing'],r['physical'])for r in examples)
    enough=n>=10 and tiles>=3
    return dict(n=n,tiles=tiles,net=net,G_change=delta,new_loss=new_loss,new_danger=new_danger,
        enough=int(enough),positive=int(enough and net>0 and delta>0. and new_loss==new_danger==0))

def evidence(inner,outer_tiles):
    check(len(inner)==len({e['seed']for e in inner}) and not outer_tiles&{e['tile']for e in inner},'outer leak')
    index=defaultdict(list)
    for e in inner:
        if e['key'] is not None:
            for k in ('positive','matched'):index[support_key(e['key'],k)].append(e)
    return {k:assess(x)for k,x in index.items()}

def choose(key,mode,stats):
    if mode not in ACTIVE:
        check(mode in ALL,'variant')
        return mode
    if not key:return 'physical'
    stat=stats.get(support_key(key,mode))
    return 'timing' if stat and stat['enough' if mode=='volume' else 'positive'] else 'physical'

def detail(x,fold,stats):
    b=x['I'];a=x['timing'];p=x['physical'];t=x['T']
    front_key=x['key']
    tick,j_now,p_now=front_key or ('','','')
    label=str(b['hit'])+str(t)
    for mode in ALL:
        method=choose(front_key,mode,stats)
        m=x[method]
        v=(stats.get(support_key(front_key,mode)) if mode in ACTIVE and front_key else None)
        yield dict(seed=x['seed'],source=x['source'],tile=x['tile'],fold=fold,pattern=label,
            I=b['hit'],T=t,policy=mode,selected=method,disagree=int(front_key is not None),
            first_tick=tick,J_now=j_now,P_now=p_now,action=x.get(method+'_name','I'),n_inner=v['n'] if v else '',
            tiles_inner=v['tiles'] if v else '',hit=m['hit'],G=m['G'],unsafe=m['violation'],
            early=int(m['time']<1200),reject=int(m['reason'] in REJECT),low05=int(m['margin']<.05),
            new_bad_I=adverse(m,b),miss_I=int(m['hit']<b['hit']),miss_T=int(m['hit']<t),
            both_added=int(m['hit']>max(t,b['hit'])),new_bad_j=adverse(m,a),new_bad_p=adverse(m,p),
            better_j=int(m['hit']>a['hit']),worse_j=int(m['hit']<a['hit']),
            better_p=int(m['hit']>p['hit']),worse_p=int(m['hit']<p['hit']),
            either=max(a['hit'],p['hit']),new_miss_I_j=int(b['hit'] and m['hit']<a['hit']),
            new_miss_I_p=int(b['hit'] and m['hit']<p['hit']))

def combine(group,items):
    check(set(r['policy']for r in items)==set(ALL),'variant coverage')
    seeds={r['seed']for r in items}
    for mode in ALL:
        sub=[r for r in items if r['policy']==mode]
        check(len(sub)==len(seeds) and {r['seed'] for r in sub}==seeds,'pair coverage')
        keys=('I','T','disagree','hit','miss_I','miss_T','both_added','unsafe','reject','early','low05',
              'better_j','worse_j','better_p','worse_p','new_bad_I','new_bad_j','new_bad_p','new_miss_I_j','new_miss_I_p','either')
        yield dict(group=group,policy=mode,n=len(sub),
            prefer_timing=sum(r['selected']=='timing' and r['disagree'] for r in sub),
            mean_G=math.fsum(r['G'] for r in sub)/len(sub),
            **{k:sum(r[k]for r in sub)for k in keys})

def eligible(x,a,p):
    # No new harm may be hidden by gains on other examples.
    strict=(x['new_bad_j']==x['new_bad_p']==x['new_bad_I']==0)
    for base in (a,p):
        strict=strict and x['hit']>=base['hit'] and x['mean_G']>=base['mean_G'] and x['miss_I']<=base['miss_I'] and x['miss_T']<=base['miss_T']
    return bool(strict and (x['hit']>max(a['hit'],p['hit']) or x['miss_I']<min(a['miss_I'],p['miss_I'])
                              or x['miss_T']<min(a['miss_T'],p['miss_T'])))

def main():
    ref=read(D/'freeze/timing.json')
    rule=read(D/'freeze/physical.json')
    spec,data,ids=timed39.data(align61.GROUPS)
    check(len(data)==len({r['seed'] for r in data})==868 and ref['training']==rule['training']==ids,'inputs')
    check(rule['policy']==dict(spec=spec,early=[],schedule=schedule39.fixed()) and
          spec==ref['policy']['controller']['spec'] and ref['policy']['cut']==0. and not ref['policy']['early'],'controller')
    check(len({r['tile']for r in data})>5,'fold count')
    # These reference records verify replay. They never train the inner support table.
    reference={r['seed']:r for r in readt(D/'reports/retention64/cases.csv')}
    strong={r['seed']:r for g in align61.GROUPS for r in readt(D/'reports/check_physical'/(g+'.csv'))}
    check(len(strong)==len(reference)==868,'reference population')
    split={i:te for i,_,te in value35.folds(data)}
    tile_sets={i:{x['tile']for x in v}for i,v in split.items()}
    check(all(tile_sets[i].isdisjoint(tile_sets[j])for i in split for j in split if i!=j),'fold overlap')
    rows=[];descriptions=[];links=[]
    for i,tr,te in value35.folds(data):
        ab=[]
        for j in split:
            if j==i:continue
            learn=[r for r in tr if r['tile']not in tile_sets[j]]
            check(len(learn)+len(split[j])==len(tr) and not {r['tile']for r in learn}&(tile_sets[i]|tile_sets[j]),'nested split')
            small=align61.model(learn)
            ab.extend(result(r,small)for r in split[j])
            links.append(dict(outer=i,held=j,fit=len(learn),inner=len(split[j]),outer_count=len(te),
               fit_ids=digest([r['seed']for r in learn]),inner_ids=digest([r['seed']for r in split[j]])))
        check({r['seed']for r in tr}=={r['seed']for r in ab},'missed inner results')
        stats=evidence(ab,tile_sets[i])
        descriptions.extend(dict(outer=i,key='|'.join(map(str,k)),**v)for k,v in sorted(stats.items()))
        heads=align61.model(tr)
        for r in te:
            x=result(r,heads)
            a=reference[x['seed']];p=strong[x['seed']]
            check(a['arm']==x['timing_name'] and int(a['fold'])==i and float(a['G'])==x['timing']['G'],'outer timing')
            check(p['arm']==x['physical_name'] and int(p['J'])==x['physical']['hit'],'outer rule')
            rows.extend(detail(x,i,stats))
        print('fold',i,len(tr),len(te),len(stats),flush=True)
    result_rows=list(combine('all',rows))
    for k in ('pattern','source','fold'):
        for group in sorted({r[k]for r in rows}):
            result_rows.extend(combine(k+'_'+str(group),[r for r in rows if r[k]==group]))
    summary={x['policy']:x for x in result_rows if x['group']=='all'}
    ok=[name for name in ACTIVE if eligible(summary[name],summary['timing'],summary['physical'])]
    files={}
    for name,values in (('summary',result_rows),('folds',links),('support',descriptions),('cases',rows)):
        path=DEST/(name+'.csv')
        table(path,values)
        files[path.name]=sha(path.read_bytes())
    save(DEST/'receipt.json',dict(protocol=sha((D/'SUPPORT67_ZH.md').read_bytes()),code=sha(Path(__file__).read_bytes()),
        training=digest(ids),source=ref['policy_sha'],strong=rule['policy_sha'],files=files,eligible=ok))
    for k,v in summary.items():
        print(k,v['hit'],v['miss_I'],v['miss_T'],v['mean_G'],v['prefer_timing'],v['either'])
    print('eligible',ok)

if __name__=='__main__':main()
