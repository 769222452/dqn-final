"""Re-fly all 166 overlapping historical teacher wins from t=0 with the locked candidate.

The fit role never changes. Equality with the exact measured training branch is
checked only after the autonomous run. A policy cannot see that branch at runtime.
"""
from bench import *
import argparse, population,bank37, student34, confirm36, evaluate34 as ev, compare34 as cmp
import advance39,clock39

RUN='refly_confirm_fit_wins'
FIT=('historical','rescue_fit')

def selection():
    old={r['seed']:r for r in population.old()}
    index={}
    jobs=[]
    for g in FIT:
        for x in population.cases(g):
            s=x['seed']
            if s not in old:continue
            check(normalized(old[s])==normalized(x),'task changed')
            a=old[s]['S_hit']+old[s]['T_hit']
            check(a!='10','student-only task contaminated')
            if a!='01':continue
            check(s not in index,'duplicate')
            index[s]=g
            jobs.append(x)
    check(Counter(index.values())=={'historical':10,'rescue_fit':156},'selection size')
    return jobs,index

def freeze():
    b=ev.artifact('confirm')
    d=b['description']
    check(d['winner']==confirm36.best(d['audit_candidates']) and
          d['parent']==digest(ev.artifact(d['winner'])) and ev.artifact(d['winner'])['policy_sha']==b['policy_sha']
          and d['selection_version']==sha(Path(confirm36.__file__).read_bytes()),'confirmation lock')
    jobs,index=selection()
    bases={g:cmp.source(g,False)[0] for g in FIT}
    check(all(b['training'].get(g)==u for g,u in bases.items()),'group not used in training')
    return dict(selected=b['policy_sha'],candidate=digest(b),tasks=jobs,groups=index,baseline=bases,source=population.SOURCE,
        scope='complete new overlap flights, still in sample',code=ev.codebook(('reflight39','bank37','confirm36','student34','advance39','clock39')))

def verify_same(src,u,chosen):
    a=[e['method']for e in u['events34']]
    check(all(k==chosen for k in a) and (chosen is None)==(not a),'more than one program')
    check(u['restart_s']==0 and not u['labels'],'must start at zero without the teacher')
    student34.identical(src,u)
    check(src.get('events34',[])==u['events34'],'different activated program')

def audit():
    p=freeze()
    b=ev.artifact('confirm')
    check(read(D/'runs'/RUN/'plan.json')==p,'wrong inputs')
    uid,rs=verified(RUN,True)
    check({x['seed']+'_J'for x in p['tasks']}==set(rs),'denominator')
    pairs={}
    sources={}
    for g in FIT:
        for name in (g,'energy_'+g,'early_'+g,'ramp_'+g,'memory_'+g,'advance_'+g,'clock_'+g):
            if name in b['training']:
                sources[name]=verified(name,True)
                check(sources[name][0]==b['training'][name],'physical references changed')
        for v in cmp.sample(g,raw=False):
            if v['seed']in p['groups']:pairs[v['seed']]=v
    out=[]
    for x in p['tasks']:
        s=x['seed'];key=s+'_J';g=p['groups'][s]
        q=rs[key];u=unpack(uid,key,q['sha'])
        check(u['frozen_id']==p['candidate'] and q['method']=='J' and q['tile']==x['tile'] and
              q['seed']==s and all(q[k]==v for k,v in row(u).items()),'candidate evidence')
        action=u['events34'][0]['method'] if u['events34']else None
        source=source_for(action,g)
        check(source in sources,'program was not trained here')
        tag=s+('_B' if action else '_I')
        rid,rr=sources[source]
        raw=unpack(rid,tag,rr[tag]['sha'])
        ref=raw['trials'][action] if action else raw
        check(ref is not None,'unmeasured program')
        verify_same(ref,u,action)
        pairs[s]['J']=q
        out.append(dict(seed=s,group=g,source=source,choice=action or 'I',independent_start=1,identical_branch=1,
                 measured_status=rr[tag]['trials'][action]['status'] if action else 'NO_OVERRIDE',
                 executed=len(u['data']['execution']),I=pairs[s]['I']['hit'],T=pairs[s]['T']['hit'],J=q['hit']))
    ordered=[pairs[x['seed']]for x in p['tasks']]
    folder=D/'reports'/RUN
    table(folder/'repeat.csv',out)
    totals=cmp.summarize(folder,ordered)
    save(folder/'source.json',dict(inputs=digest(p),uid=uid,h=digest(totals),policy=p['selected'],
        replay=sha((folder/'repeat.csv').read_bytes()),result=sha((folder/'pairs.csv').read_bytes())))
    print('Past teacher-only fit tasks all re-flown from 0 s. Exact branch reproductions',len(out),
      'I T J',*(totals['stats'][k+'_hit']for k in 'ITJ'))
    return ordered

def source_for(action,g):
    if not action:return g
    if action in advance39.ARMS:return 'advance_'+g
    if action in clock39.ARMS:return 'clock_'+g
    return bank37.where(action,g)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--report',action='store_true')
    a=p.parse_args()
    if not a.report:
        plan=freeze()
        pool_run(RUN,plan,ev.simulate,[(x,'confirm',plan['candidate'])for x in plan['tasks']])
    audit()
if __name__=='__main__':main()
