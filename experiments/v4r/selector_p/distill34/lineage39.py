"""Reconcile the two historical win sets with the current P and a single frozen student.
The fit rows are identified explicitly. No reclassification of original wins is permitted.
"""
from bench import *
import population, compare34 as cmp, evaluate34 as ev, readlive37, confirm36
import argparse

def verify_pair(b,x):
    check(normalized(b)==normalized(x),'historical target or disturbance changed')
    a=b['S_hit']+b['T_hit']
    check(a in ('10','01','11','00'),'historical outcome')
    return a

def registered():
    rows=population.old()
    lut={r['seed']:r for r in rows}
    groups={}
    for g in ('historical','rescue_fit','archive'):
        z={}
        for x in population.cases(g):
            s=x['seed']
            if s not in lut:
                check(g=='historical','unregistered reference seed')
                continue
            pair=verify_pair(lut[s],x)
            if pair not in ('10','01'):continue
            check(s not in z,'duplicate')
            z[s]=lut[s]
        groups[g]=z
    validate_index(groups,lut)
    return groups

def validate_index(groups,lut):
    n=sum(len(d)for d in groups.values())
    sample={s for g in groups.values() for s in g}
    expected={s for s,v in lut.items() if v['S_hit']+v['T_hit'] in ('01','10')}
    check(n==len(sample)==993 and sample==expected,'wrong reference denominator')
    counts={g:Counter(r['S_hit']+r['T_hit'] for r in v.values())for g,v in groups.items()}
    check(counts=={'historical':{'01':10},'rescue_fit':{'01':156},'archive':{'10':463,'01':364}},
          'unexpected training overlap')

def load_rows(g,name):
    b=ev.artifact(name)
    if g in ('historical','rescue_fit'):
        out=D/'reports'/('replay_'+name+'_'+g+'_complete')
        idx=read(out/'identity.json')
        check(idx['cohort']==g and idx['uid']==cmp.source(g,False)[0] and idx['frozen']==digest(b)
              and idx['policy']==b['policy_sha'] and idx['code']==sha(Path(readlive37.__file__).read_bytes())
              and idx['pairs_sha']==sha((out/'pairs.csv').read_bytes()),'invalid training replay')
        check(all(b['training'][src]==id for src,id in idx['panels'].items()),'panel identity')
        mode='fitted_suffix'
    else:
        check(g=='archive' and name=='confirm','archive inaccessible')
        k=ev.eval_name(name,g)
        out=D/'reports'/k
        plan=read(D/'runs'/k/'plan.json')
        src=cmp.source(g,False)[0]
        check(plan['frozen_id']==digest(b) and plan['policy_sha']==b['policy_sha'] and
              plan['tasks']==population.cases(g) and plan['basis']==src,'audit reference')
        _,j=verified(k,True)
        expected=cmp.details(cmp.sample(g,{x['seed']:x for x in j.values()},raw=False))
        check(len(expected)==len(j) and
              [{k:str(v) if v is not None else '' for k,v in r.items()} for r in expected]==readt(out/'pairs.csv'),
              'discrepancy with sealed archive')
        mode='reflown'
    rows=readt(out/'pairs.csv')
    lut={r['seed']:r for r in rows}
    check(len(lut)==len(rows) and set(lut)=={r['seed']for r in population.cases(g)},'bad report')
    return mode,lut,sha((out/'pairs.csv').read_bytes())

def transform(old,new,group,mode):
    pair=verify_pair(old,dict(**new,split='fit'))
    check(pair in ('01','10'),'not a win contrast')
    hits=tuple(int(new[k+'_hit'])for k in 'ITJ')
    check(all(a in (0,1)for a in hits),'binary required')
    i,t,j=hits
    check(str(i)+str(t)==new['pair'],'unmatched roles')
    fields={'old_'+k:old[k]for k in ('student_mode','policy','S_D','S_V','T_D','T_V','S_hit','T_hit')}
    return dict(original=pair,cohort=group,status=mode,**fields,**new,
        current_I=i,current_T=t,current_J=j,I_gain=int(j>i),I_loss=int(j<i),
        T_gain=int(j>t),T_loss=int(j<t),I_only_lost=int(i and not t and not j),
        T_only_found=int(t and not i and j),common_lost=int(i and t and not j),
        both_missed_recovered=int(j and not i and not t),historical_uncovered=int(not j))

def measure(z):
    check(len(set(r['seed']for r in z))==len(z),'duplicate cases')
    ans=dict(n=len(z))
    for a in ('current_I','current_T','current_J','I_gain','I_loss','T_gain','T_loss',
              'I_only_lost','T_only_found','common_lost','both_missed_recovered','historical_uncovered'):
        ans[a]=sum(r[a] for r in z)
    for c in ('11','10','01','00'):
        ans['pair_'+c]=sum(r['pair']==c for r in z)
        ans['J_in_'+c]=sum(r['pair']==c and r['current_J']for r in z)
    ans['J_risk']=sum(bool(int(r['J_violation']) or float(r['J_time'])<1200.)for r in z)
    check(ans['current_J']==ans['current_I']+ans['I_gain']-ans['I_loss']
          ==ans['current_T']+ans['T_gain']-ans['T_loss']==ans['n']-ans['historical_uncovered'],'balance')
    return ans

def main(direct=False):
    b=ev.artifact('confirm')
    check(b['description']['selection_version']==sha(Path(confirm36.__file__).read_bytes()) and
          b['description']['winner']==confirm36.best(b['description']['audit_candidates']),'wrong final decision')
    z=[];inputs={}
    if direct:
        import reflight39 as live
        rec=live.audit()
        p=D/'reports'/live.RUN/'pairs.csv'
        joint={r['seed']:r for r in readt(p)}
        check(len(joint)==len(rec)==166 and {r['seed']for r in rec}==set(joint),'reflight set')
        inputs[live.RUN]=sha(p.read_bytes())
    for g,old in registered().items():
        if direct and g!='archive':
            mode,q='fitted_full',joint
        else:mode,q,inputs[g]=load_rows(g,'confirm')
        z.extend(transform(x,q[s],g,mode)for s,x in sorted(old.items()))
    out=D/'reports'/('win_sets39_full' if direct else 'win_sets39')
    table(out/'reconciled.csv',z)
    uncovered=[r for r in z if not r['current_J']]
    if uncovered:table(out/'uncovered.csv',uncovered)
    grp=[]
    for k,x in cmp.by(z,'original').items():
        grp.append(dict(original=k,status='all',**measure(x)))
        for s,sub in cmp.by(x,'status').items():
            grp.append(dict(original=k,status=s,**measure(sub)))
    table(out/'counts.csv',grp)
    table(out/'directions.csv',[dict(original=k,status=s,direction=d,**measure(v))
        for k,x in cmp.by(z,'original').items()for s,p in cmp.by(x,'status').items()for d,v in cmp.by(p,'direction').items()])
    save(out/'identity.json',dict(inputs=inputs,source=population.SOURCE,entry=sha(Path(__file__).read_bytes()),
        candidate=digest(b),policy=b['policy_sha'],total=measure(z),
        scope='Legacy selected rows including fitted tasks. Not an independent deployment rate.',full_flights=direct))
    for r in grp:print(r['original'],r['status'],'I/T/J/n',*(r[k]for k in ('current_I','current_T','current_J','n')))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--direct',action='store_true')
    main(parser.parse_args().direct)
