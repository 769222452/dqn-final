"""Export a previously fitted H+R selector and verify its choices on the separate F panel.

F is a training study, not the final holdout. Its identifers must not occur in
the training manifest for a selector that claims to use H and R only. Verify
each measured suffix and compare the live dispatch to the offline score.
"""
from bench import *
import transfer44,transfer39,timed39 as tm,defer39 as de
import population,student34,compare34, evaluate34 as ev,reflight39,replay35
import argparse
from collections import Counter

F='fresh_fit'
def export(name,label):
    check(name.isidentifier() and name!='confirm' and not (D/'freeze'/(name+'.json')).exists(),'model id')
    check(not any((D/'runs'/g).exists()for g in population.TEST),'test open')
    saved=transfer44.load()
    spec,_,_=de.inputs(transfer44.HR,False)
    check(digest(spec)==saved['spec'],'response model')
    is_defer=label in ('HR_excluded_defer','HR_observed_defer')
    if is_defer:
        key='removed' if 'excluded'in label else 'inc'
        rule=None
    else:
        rule=saved['rules'][label.removesuffix('_lead')]
        key=label.split('_')[0]
    h=transfer44.heads(tm.kernel.as_arrays(saved['coefficients']))[key]
    ctrl=dict(spec=spec,algorithm='increment',scope='wide',
              heads={str(j):v for j,v in tm.kernel.encode_heads(h).items()})
    if is_defer:
        cfg=dict(controller=ctrl,spec=spec,mode='defer',early=[])
        module='defer39'
    else:
        cfg=dict(controller=ctrl,early=rule['early'] if label.endswith('_lead') else [],cut=rule['cut'])
        module='timed39'
    description=dict(groups=transfer44.HR,label=label,n=460,no_teacher_outputs=key=='removed',
                     fitted=digest(saved),entry=sha(Path(__file__).read_bytes()))
    body=ev.freeze(name,cfg,module,tm.SOURCES,saved['ids'],description)
    print('transfer actor',name,label,body['policy_sha'])

def expected(label):
    root=D/'reports'
    if label.startswith('HR_'):path=root/'transfer39/predicted_choices.csv'
    else:path=root/'transfer44/decisions.csv'
    z=[x for x in readt(path)if x['method']==label]
    by={x['seed']:x for x in z}
    check(len(z)==len(by)==408,'wrong label')
    return by,sha(path.read_bytes())

def check_sources(panel,training):
    check(F not in training and all(k not in training for k in panel),'F entered fitting')
    for prefix in panel:
        if prefix==F:continue
        allowed=[prefix.removesuffix(F)+g for g in transfer44.HR]
        check(all(x in training and verified(x)[0]==training[x]for x in allowed),'missing trained option family')

def verify(name):
    body=ev.artifact(name)
    label=body['description']['label']
    check(body['description']['fitted']==digest(transfer44.load()),'model changed')
    want,source=expected(label)
    act=ev.deployed(name,digest(body))
    cases=population.cases(F)
    uid,anchors=compare34.source(F,True)
    data={F:(uid,anchors)}
    for kind in ('energy','early','ramp','memory','advance','clock'):
        branch=kind+'_'+F
        # Some selectors need no 432 or 576 timing cross. Read a family only
        # when a live decision selected one of its measured programs.
        if kind=='energy' or any(x['choice']!='I' and reflight39.source_for(x['choice'],F)==branch
                                for x in want.values()):
            p=read(D/'runs'/branch/'plan.json')
            check(p['reference']==uid and p['group']==F,'replay parent')
            data[branch]=verified(branch,True)
    check_sources(data,body['training'])
    records=[]
    for x in cases:
        s=x['seed']
        b=anchors[s+'_I']
        u=unpack(uid,b['key'],b['sha'])
        a,t=replay35.rollout_key(act,u)
        candidate=want[s]
        check(candidate['choice']==(a or 'I') and candidate['tile']==x['tile'],'offline dispatch mismatch')
        kind=reflight39.source_for(a,F) if a else 'energy_'+F
        pid,rs=data[kind]
        anchor=rs[s+'_B']
        container=unpack(pid,anchor['key'],anchor['sha'])
        student34.identical(u,container)
        v=container['trials'][a] if a else container
        student34.validate(x,act,v)
        check((not a and not v['events34'])or(a and len(v['events34']) and v['events34'][0]['i']==t
              and all(q['method']==a for q in v['events34'])),'dispatch history')
        diff=student34.first_change(u,v)
        if a:
            trial=anchor['trials'][a]
            check(all(trial[k]==y for k,y in {**row(v),**diff}.items()),'altered receipt')
        r=row(v)
        check(int(candidate['J'])==r['hit'] and float(candidate['gain_G'])==r['G']-b['G'],'paired outcome')
        records.append(dict(seed=s,tile=x['tile'],arm=a or 'I',time=None if t is None else int(48*t),
            I=b['hit'],T=anchors[s+'_T']['hit'],J=r['hit'],**diff))
    root=D/'reports'/('check_'+name)
    table(root/(F+'.csv'),records)
    totals={k:sum(a[k]for a in records)for k in ('I','T','J','recovered','lost','new_violation')}
    save(root/(F+'.json'),dict(model=body['policy_sha'],file=digest(body),transfer=True,n=len(records),counts=totals,
         chosen=dict(Counter(x['arm']for x in records)),panels={k:v[0]for k,v in data.items()},
         entry=sha(Path(__file__).read_bytes()),choice_file=source,scope='Transfer to F. No fitting on F. Not an independent test.'))
    print('replayed transfer',name,totals)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('name')
    cli.add_argument('--export')
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    check(args.verify or args.export,'choose export or verify')
    if args.export:export(args.name,args.export)
    if args.verify:verify(args.name)
