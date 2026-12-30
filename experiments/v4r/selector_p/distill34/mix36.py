"""Optional pre-terminal menu, run only for eligible states and fitted with real returns."""
from bench import *
from learn34 import at
import energy35, improve36 as ext, select35, sweep35, evaluate34, student34, population
import value35 as val
import argparse
from response34 import variables

SOURCES=val.SOURCES+('improve36','mix36','select35','sweep35','branch34')
def inputs(groups):
    check(groups and set(groups)<=set(population.LEARN) and len(groups)==len(set(groups)),'training set only')
    spec,rows=select35.inputs(['energy_'+g for g in groups])
    check(spec['family']=='35' and 'earlier' in spec['arms'],'expected full-action panels')
    target={r['seed']:r for r in rows}
    aux=ext.material()
    check(aux['estimator']==spec['aux']['forecast'],'auxiliary mismatch')
    for group in groups:
        panel='early_'+group
        idx,rs=verified(panel,True)
        plan=read(D/'runs'/panel/'plan.json')
        check(plan['files']==sweep35.signature('improve36') and plan['binding']==buildid() and
              plan['module']=='improve36' and plan['group']==group and plan['aux']==aux,'wrong early panel')
        uid,base=verified(group,True)
        check(plan['reference']==uid,'wrong cohort')
        covered=ext.coverage(group)
        check(covered==plan['tasks'] and set(rs)=={x['seed']+'_B' for x in covered},'selective exposure')
        for x in population.cases(group):
            s=x['seed'];r=target[s]
            key=s+'_B'
            if key not in rs:
                r['disabled']=ext.ARMS
                r['before']=None
                continue
            z=rs[key];u=unpack(idx,key,z['sha'])
            student34.identical(u,unpack(uid,s+'_I',base[s+'_I']['sha']))
            p=at(u['decisions'][ext.START])
            check(ext.eligible(p) and np.array_equal(r['x'][ext.START],
                  val.representation(p,at(u['decisions'][ext.START-1]))),'reconstructed environment mismatch')
            check(set(z['trials'])==set(ext.ARMS),'partial menu')
            r['before']=p
            for a in ext.ARMS:
                w=z['trials'][a];trial=u['trials'][a]
                check(w['status'] in ('MEASURED','UNCHANGED') and all(w[j]==v for j,v in row(trial).items()),'return coverage')
                effects=student34.first_change(u,trial)
                check(all(w[j]==v for j,v in effects.items()) and
                      (w['status']=='UNCHANGED')==(w['adv'] is None),'incorrect improvement')
                r['trials'][a]=w
    sp=dict(spec,family='36',arms=spec['arms']+list(ext.ARMS))
    return sp,rows

def fixed(p):
    if p is None or not ext.eligible(p):return None
    k,a,t=variables(p.obs)
    return 'reserve' if a<.48 and k<18. else None

def act_table(spec):
    check(spec['family']=='36' and set(spec['arms'])==set(ext.ARMS)|set(energy35.DEFAULT),'invalid deployment menu')
    return {a:(ext.program(a,dict(estimator=spec['aux']['forecast'])) if a in ext.ARMS
               else energy35.program(a,spec['aux'])) for a in spec['arms']}

def actor(model):
    spec=model['spec']
    clock=val.choice_clock(spec)
    programs=act_table(spec)
    heads=model.get('heads',{})
    def run(history,p):
        earlier=next((name for q,a,name in history if name),None)
        if earlier is not None:return programs[earlier](history,p)
        if model.get('simple'):
            a=fixed(p) if p.tick==ext.START else ('joint' if p.tick==clock['joint'] else None)
        else:
            h=heads.get(str(p.tick))
            if not h:return p.student,None
            options=val.evaluate_head(h,val.representation(p,history[-1][0]))
            if p.tick==ext.START and not ext.eligible(p):
                options={name:z for name,z in options.items() if name not in ext.ARMS}
            a=val.choose(options,model['setting'])
        if a is None:return p.student,None
        check(p.tick==clock[a],'wrong start')
        command,event=programs[a](history,p)
        check(event==a,'event')
        return command,a
    return run

def sources(groups,spec):
    return {k:verified(k)[0] for k in (list(groups)+['energy_'+g for g in groups]+
        ['early_'+g for g in groups]+list(spec['aux']['forecast']['sources'])+list(spec['aux']['initial']['sources']))}

def validate_cv(name,groups):
    spec,rows=inputs(groups)
    results=select35.cv(spec,rows)
    for r in rows:
        a=fixed(r['before']) or ('joint' if 17 in r['x'] else None)
        results.append(select35.score(r,'simple',a,'none'))
    stats=select35.summarize(results)
    out=D/'reports'/name
    save(out/'definition.json',dict(sources=sources(groups,spec),spec=spec,conditions=val.settings(),
        description='Exploratory tile-held-out gates. Shared response model. Ineligible early arms are not labeled.',
        code=evaluate34.codebook(SOURCES+('select35',))))
    table(out/'scores.csv',stats)
    table(out/'all.csv',results)
    for g in groups:table(out/(g+'.csv'),select35.summarize([r for r in results if r['run']=='energy_'+g]))
    for r in stats:
        print(*(r[k]for k in ('method','J','I','T','gain','loss','Tgain','both_miss_gain','lostS','short_gain','unsafe','early')))

def freeze(name,groups,method):
    check(name!='confirm','confirmation is separate')
    spec,rows=inputs(groups)
    model,w=select35.model(spec,rows,method) if method!='simple' else (dict(spec=spec,simple=True),{})
    if w:table(D/'freeze'/(name+'_waits.csv'),[dict(seed=s,tick=j,continuation=a or 'I') for(s,j),a in sorted(w.items())])
    b=evaluate34.freeze(name,model,'mix36',SOURCES,sources(groups,spec),
            dict(method=method,n=len(rows),selection_program=sha((D/'select35.py').read_bytes())))
    print(name,b['policy_sha'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('groups',nargs='+',choices=population.LEARN)
    parser.add_argument('--freeze')
    opt=parser.parse_args()
    if opt.freeze:freeze(opt.name,opt.groups,opt.freeze)
    else:validate_cv(opt.name,opt.groups)
