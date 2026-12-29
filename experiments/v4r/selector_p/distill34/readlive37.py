"""Check whether the frozen actor really selects the recorded training suffix.

No task in the audit or development cohorts is replaced by such a lookup.
"""
from bench import *
import bank37, compare34, evaluate34, population, replay35, student34, value35
import argparse

def sources(b,group):
    check(group in population.LEARN and b['entry'] in ('value35','mix36','return37','rule37','contrast39'),'training replay only')
    if b['entry']=='value35' and b['policy']['spec']['family']=='34':
        check(group=='historical','pilot did not cover this training cohort')
        main='pilot'
    else:main='energy_'+group
    names=[name for name in (main,'early_'+group,'ramp_'+group,'memory_'+group) if name in b['training']]
    check(main in names,'not trained here')
    options={}
    for name in names:
        uid,z=verified(name,True)
        plan=read(D/'runs'/name/'plan.json')
        check(b['training'][name]==uid and plan['group']==group and
              plan['reference']==verified(group)[0],'inconsistent task version')
        options[name]=(uid,z)
    return main,options

def selected(group,db,main,s,arm):
    name=main if main=='pilot' or not arm else bank37.where(arm,group)
    check(name in db,'missing response panel')
    uid,items=db[name]
    key=s+'_B'
    r=items[key];u=unpack(uid,key,r['sha'])
    z=u if not arm else u['trials'][arm]
    truth=r if not arm else r['trials'][arm]
    check(z is not None and all(truth[k]==value for k,value in row(z).items()),'unavailable counterfactual')
    return name,z

def audit(name,group):
    body=evaluate34.artifact(name)
    main,db=sources(body,group)
    p=evaluate34.deployed(name,digest(body))
    h,rs=compare34.source(group,True)
    outcomes={}; trace=[]
    for x in population.cases(group):
        s=x['seed'];r=rs[s+'_I']
        u=unpack(h,r['key'],r['sha'])
        arm,when=replay35.rollout_key(p,u)
        chosen,v=selected(group,db,main,s,arm)
        student34.validate(x,p,v)
        change=student34.first_change(u,v)
        # A committed program can defer action; a lack of plan change is not a measured zero label.
        check((not v['events34'] and not arm) or
              (v['events34'][0]['method']==arm and v['events34'][0]['i']==when),'first choice')
        outcomes[s]=dict(seed=s,tile=x['tile'],**row(v))
        trace.append(dict(seed=s,tile=x['tile'],source=chosen,choice=arm or 'I',tick=when,
            **change,old_hit=r['hit'],new_hit=outcomes[s]['hit']))
    q=compare34.sample(group,outcomes,raw=False)
    out=D/'reports'/('replay_'+name+'_'+group+'_complete')
    table(out/'trace.csv',trace)
    summary=compare34.summarize(out,q,boot=False)
    save(out/'identity.json',dict(cohort=group,uid=h,frozen=digest(body),policy=body['policy_sha'],
        code=sha(Path(__file__).read_bytes()),panels={k:v[0] for k,v in db.items()},
        pairs_sha=sha((out/'pairs.csv').read_bytes()),use='training diagnostics only, existing physical continuations'))
    print(name,group,{k:summary['stats'][k] for k in ('n','I_hit','T_hit','J_hit','gain_I','loss_I','lost_union')})
    return trace

def rerun(name,group,n):
    rows=audit(name,group)
    selected_rows=replay35.pick(rows,n)
    tasks=population.cases(group);xmap={x['seed']:x for x in tasks}
    b=evaluate34.artifact(name)
    h=digest(b)
    main,db=sources(b,group)
    key='newstart_'+name+'_'+group+'_'+str(n)
    plan=dict(training_only=True,frozen=h,jobs=selected_rows,entry=sha(Path(__file__).read_bytes()),
              sources={k:v[0]for k,v in db.items()})
    pool_run(key,plan,evaluate34.simulate,[(xmap[x['seed']],name,h) for x in selected_rows],min(n,5))
    uid,rs=verified(key,True)
    for item in selected_rows:
        s=item['seed'];r=rs[s+'_J']
        _,z=selected(group,db,main,s,item['choice'] if item['choice']!='I' else None)
        u=unpack(uid,r['key'],r['sha'])
        student34.identical(u,z)
        check(u['restart_s']==0 and u['events34']==z['events34'] and u['frozen_id']==h,'different execution')
    save(D/'runs'/key/'checked.json',dict(complete=n,id=uid,model=h,exact=True))
    print('full reflight equals matched suffixes',n)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('groups',nargs='+',choices=population.LEARN)
    ap.add_argument('--rerun',type=int,default=0)
    arg=ap.parse_args()
    for g in arg.groups:
        if arg.rerun:rerun(arg.name,g,arg.rerun)
        else:audit(arg.name,g)
