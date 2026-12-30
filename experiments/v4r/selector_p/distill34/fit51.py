"""One training-only return update conditional on the previously untested 144 s band.

No fitted threshold is exported to any deployment or final evaluation.
The case value is observed, including valid negative and zero differences.
"""
from pathlib import Path
from collections import Counter
import math

import probe51 as probe, compare34 as cp
from bench import D,check,digest,readt,save,sha,table,verified

B=probe.BASE
CUTS = {'surplus':(70.,80.,90.,100.,110.,120.,130.,140.),
        'required':(.56,.58,.60,.62,.64,.66,.68),
        'r':(.45,.5,.55,.6,.65,.7,.75),
        'w':(.2,.3,.4,.5,.6,.7)}
REJECT={'EXECUTION_REJECTED','CERTIFICATION_REJECTED'}


def decision(f,rule):
    if rule is None:
        return B
    check(probe.allowed(f),'outside support')
    k,t,side,arm=rule
    check(k in CUTS and t in CUTS[k] and side in ('lower','upper') and arm in probe.ARMS,'rule')
    if (f[k] < t)==(side=='lower'):
        return arm
    return B


def score(a,b):
    v=b['against_base']
    check(v['status'] in ('MEASURED','UNCHANGED'),'missing outcomes')
    if v['status']=='MEASURED':
        check(v['adv']==b['G']-a['G'] and v['plan_s'] is not None,'mislabeled')
    else:
        check(v['adv'] is None and v['plan_s'] is None and b['hit']==a['hit'] and b['G']==a['G'],
              'false zero label')
    return dict(active=int(v['status']=='MEASURED'),diff=b['G']-a['G'],
                gain=int(b['hit']>a['hit']),loss=int(b['hit']<a['hit']),
                new_early=int(b['time']<1200<=a['time']),new_unsafe=int(b['violation']>a['violation']),
                new_reject=int(b['reason'] in REJECT and a['reason'] not in REJECT))


def fit(rows):
    check(rows and len(rows)==len({r['seed'] for r in rows}),'duplicate fit')
    eligible=[]
    # No use of teacher fit, final conditions, or region as controller inputs.
    for k,values in CUTS.items():
        for t in values:
            for side in ('lower','upper'):
                sel=[r for r in rows if (r['features'][k]<t)==(side=='lower')]
                if len(sel)<8:
                    continue
                for arm in probe.ARMS:
                    data=[(r['tile'],r['values'][arm]) for r in sel]
                    n=sum(v['active'] for _,v in data)
                    if n<8 or any(v['loss'] or v['new_early'] or v['new_unsafe'] or v['new_reject'] for _,v in data):
                        continue
                    tiles={j for j,v in data if v['gain']}
                    total=math.fsum(v['diff'] for _,v in data)
                    if len(tiles)<2 or total<=0:
                        continue
                    hits=sum(v['gain'] for _,v in data)
                    eligible.append((total,hits,-n,(k,t,side,arm)))
    if not eligible:
        return dict(rule=None,feasible=0,benefit=0,gain=0,active=0)
    score_,hits,neg,rule=max(eligible)
    return dict(rule=rule,feasible=len(eligible),benefit=score_,gain=hits,active=-neg)


def crossfit(records):
    folds={}
    result={}
    for grid in sorted({r['tile']for r in records}):
        train=[r for r in records if r['tile']!=grid]
        test=[r for r in records if r['tile']==grid]
        check({q['seed']for q in train}.isdisjoint(q['seed'] for q in test),'split')
        rule=fit(train)
        folds[grid]=dict(n_train=len(train),n_hold=len(test),**rule)
        for r in test:
            result[r['seed']]=decision(r['features'],rule['rule'])
    check(len(result)==len(records),'lost held-out row')
    return result,folds


def get():
    plan=probe.design()
    uid,raw=verified(probe.TAG,True)
    check(uid==digest(plan),'inconsistent estimand')
    z={x['seed']:x for x in cp.sample(probe.GROUP,raw=False)}
    path=D/'reports/check_hold460/fresh_fit.csv'
    prev={x['seed']:x for x in readt(path)}
    prior=D/'reports/cover44_fresh_fit/cases.csv'
    old={x['seed']:x for x in readt(prior)}
    check(prev.keys()==old.keys()==z.keys() and len(raw)==len(plan['tasks']),'manifest')
    records=[]
    for task in plan['tasks']:
        s=task['seed'];r=z[s]
        k=s+'_B'
        q=raw[k];tr=q['trials']
        check(set(tr)=={B,*probe.ARMS} and probe.allowed(q['features']),'actions')
        check(all(q[key]==r['I'][key]for key in ('seed','tile','hit','G','time','d','v','violation')),'parent')
        check(tr[B]['hit']==int(prev[s]['J']) and tr[B]['G']-r['I']['G']==float(prev[s]['adv'] or 0.)
              and tr[B]['against_student']['adv']==(float(prev[s]['adv']) if prev[s]['adv'] else None),
              'different incumbent')
        check(bool(int(old[s]['found'])) or not tr[B]['hit'],'new baseline outside earlier comparisons')
        vals={arm:score(tr[B],tr[arm]) for arm in tr}
        records.append(dict(seed=s,tile=r['tile'],pair=r['pair'],anchor=r['I'],teacher=r['T'],
                            group='severe' if r['cause']=='short' and r['I']['d']< -10. else r['cause'],
                            found=int(old[s]['found']),features=q['features'],values=vals,arms=tr))
    check(Counter(x['pair'] for x in records)=={'00':55,'01':5,'10':2,'11':13},'source counts')
    check(sum(r['group']=='severe' and not r['found']for r in records)==37,'severity counts')
    return records,dict(uid=uid,check_460=sha(path.read_bytes()),earlier=sha(prior.read_bytes()),
                 code=sha(Path(__file__).read_bytes()),reference=plan['policy_sha'])


def detail(r,method,name):
    t=r['arms'][name];b=r['arms'][B];i=r['anchor'];v=r['values'][name]
    return dict(seed=r['seed'],tile=r['tile'],pair=r['pair'],stratum=r['group'],method=method,selected=name,
                I=i['hit'],T=r['teacher']['hit'],base=b['hit'],J=t['hit'],**v,
                previous_found=r['found'],new_path=int(t['hit'] and not r['found']),
                held_student_loss=int(i['hit'] and not t['hit']),
                teacher_gap=int(r['teacher']['hit'] and not t['hit']),
                teacher_rescue=int(r['pair']=='01' and t['hit']),
                double_rescue=int(r['pair']=='00' and t['hit']),
                baseline_d=b['d'],after_d=t['d'],baseline_v=b['v'],after_v=t['v'],
                first_plan=t['against_base']['plan_s'],first_state=t['against_base']['physical_s'],
                state_changed=int(t['against_base']['physical_s'] is not None),
                closer_speed=int(abs(t['v'])<abs(b['v'])),closer_range=int(abs(t['d'])<abs(b['d'])),
                **r['features'])


def summarize(group,what,rows):
    check(rows and len(rows)==len({r['seed']for r in rows}),'repeated result')
    agg={key:sum(r[key]for r in rows) for key in
        ('I','T','base','J','previous_found','new_path','held_student_loss','teacher_gap',
         'teacher_rescue','double_rescue','gain','loss','new_early','new_reject','new_unsafe',
         'active','state_changed','closer_range','closer_speed')}
    check(agg['base']+agg['gain']-agg['loss']==agg['J'],'balance')
    return dict(method=what,stratum=group,n=len(rows),**agg,mean_delta=math.fsum(r['diff']for r in rows)/len(rows))


def report():
    data,inputs=get()
    # Only the training fold and the four observable features are passed to the decision.
    fitted=[{k:r[k] for k in ('seed','tile','features','values')}for r in data]
    labels,folds=crossfit(fitted)
    cases=[];rows=[];records=[]
    for r in data:
        wins=[a for a in probe.ARMS if r['arms'][a]['hit']]
        cases.append(dict(seed=r['seed'],tile=r['tile'],old=r['found'],pair=r['pair'],stratum=r['group'],
                          first=int(bool(wins) and not r['found']),wins=' '.join(wins),modifier=labels[r['seed']]))
    for mode in (B,*probe.ARMS,'held_cell'):
        z=[detail(r,mode,labels[r['seed']] if mode=='held_cell' else mode)for r in data]
        records.extend(z)
        groups=[('all',z),('severe_missing',[v for v in z if v['stratum']=='severe' and not v['previous_found']])]
        groups += [('pair_'+p,v)for p,v in cp.by(z,'pair').items()]
        for k,subset in groups:
            rows.append(summarize(k,mode,subset))
        t=rows[-len(groups)]
        print(*(t[k] for k in ('method','n','I','T','base','J','gain','loss','new_path','mean_delta')))
    out=D/'reports'/probe.TAG
    table(out/'details.csv',records)
    table(out/'results.csv',rows)
    table(out/'witnesses.csv',cases)
    save(out/'folds.json',dict(inputs=inputs,folds=folds,scope='training only, no candidate exported'))
    print('New trajectories',sum(x['first'] for x in cases),'severe',sum(x['first']for x in cases if x['stratum']=='severe'))


if __name__=='__main__':report()
