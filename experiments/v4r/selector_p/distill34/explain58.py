"""Localize failures in the existing TRAINING bank only. No prospective successes here."""
from collections import Counter
from pathlib import Path
import math
import numpy as np

from bench import D,check,digest,read,readt,save,sha,table,verified,unpack
import compare34 as cp, coverage44, evaluate34 as ev, population
import bank37,bridge39,coast37,contrast39 as cv,return37,replay35,timed39
from learn34 import at

HERE=D/'reports'/'explain58'


def describe(records):
    check(len(records)==len({r['seed'] for r in records})>0,'not unique')
    n=Counter(r['classification'] for r in records)
    kinds=('already_hit','actual_menu','extra_program','teacher_alone','no_witness')
    check(not set(n)-set(kinds),'unknown evidence type')
    fields={k:sum(x[k] for x in records) for k in ('I','T','J','I_lost','T_not_covered','both_gained')}
    check(n['already_hit']==fields['J'] and sum(n.values())==len(records),'lost or duplicated')
    return dict(n=len(records),**fields,**{k:n[k] for k in kinds[1:]})


def why(stamp,clock,reference,choice,raw,setting):
    if stamp is not None and clock>stamp:return 'earlier_program_committed'
    if raw is None:return 'no_estimator'
    if choice==reference:return 'reference_overridden'
    base,delta,unsafe,protect,credible,support=cv.scores(raw,setting)
    if unsafe or protect:return 'risk_or_loss_filter'
    if raw[2]<setting['min_support'] or raw[3]<setting['needs'] or support<setting['needs']:
        return 'insufficient_support'
    if not credible or min(base,delta)<=setting['floor']:return 'gain_below_threshold'
    return 'other_program_ranked_first'


def menu(decisions,controller,heads,cut):
    spec=controller['spec']
    co=np.asarray(spec['coast']['coef'])
    settings=cv.settings()['prior']
    clock=bank37.clock(spec)
    stamps=sorted(set(clock.values()))
    selected=None
    out={}
    for j in stamps:
        if j>=len(decisions):continue
        p=at(decisions[j]);prev=at(decisions[j-1])
        arms=[k for k,t in clock.items() if j==t and bank37.enabled(k,p)]
        if not arms:continue
        ref=bridge39.reference(p,prev,co,controller['scope'])
        features=bridge39.encode(bank37.features(p,prev,co),ref)
        est=cv.measure(heads.get(j),cv.features(features,ref),arms)
        pick=cv.infer(est,ref,settings)
        check(not pick or pick in arms,'unexposed action')
        def mapped(a):
            if a=='catch':
                check(j==12,'wrong clock')
                return timed39.replace(a,cut,coast37.demands(p.obs,co)[1])
            return a
        if pick and selected is None:selected=(mapped(pick),j)
        for a in arms:
            value=est.get(a)
            actual=mapped(a)
            score=cv.scores(value,settings) if value is not None else None
            check(actual not in out,'alias')
            bypass=why(selected[1] if selected else None,j,ref,a,value,settings)
            out[actual]=dict(tick=j,raw=a,reference=ref,local_pick=mapped(pick),
                  entered=int(selected is None or j<=selected[1]),predicted_gain=float(value[0][0]) if value else None,
                  score_I=float(score[0]) if score else None,score_reference=float(score[1]) if score else None,
                  bypass=bypass)
    return out,selected or (None,None)


def find_witnesses(original,sets,seed):
    wins={}
    for name in coverage44.ORDER:
        entries=sets[name]
        if seed+'_B' not in entries:continue
        r=entries[seed+'_B']
        check(r['seed']==seed and all(r[k]==original[k] for k in ('G','d','v','hit','time','violation')),
              'different pre-intervention parent')
        check(set(r['trials'])==set(coverage44.PROGRAMS[name]),'missing action')
        for arm,t in r['trials'].items():
            if t['status']=='NOT_REACHED':
                check(t['adv'] is None,'invented outcome')
                continue
            if t['status']=='UNCHANGED':
                check(t['adv'] is None and t['hit']==original['hit'],'changed outcome')
                continue
            check(t['status']=='MEASURED' and t['adv']==t['G']-original['G'],'bad advantage')
            if t['hit']:
                check(t['time']==1200 and not t['violation'] and abs(t['d'])<=5 and abs(t['v'])<=25,
                      'invalid witness')
                wins[name+'/'+arm]=t
    return wins


def category(j,t,measured,available):
    check(j in (0,1) and t in (0,1) and 0<=available<=measured,'inconsistent reachability')
    if j:return 'already_hit'
    if available:return 'actual_menu'
    if measured:return 'extra_program'
    if t:return 'teacher_alone'
    return 'no_witness'


def review(g,frozen,actor,heads):
    check(g in population.LEARN,'training only')
    ctl=frozen['policy']['controller']
    check(ctl['scope']=='wide' and ctl['algorithm']=='increment' and frozen['policy']['early']==[],
          'policy structure')
    root=D/'reports'/('cover44_'+g)
    cov=read(root/'source.json')
    check(cov['script']==sha(Path(coverage44.__file__).read_bytes()) and
          cov['order']==list(coverage44.ORDER),'data source drift')
    idx={k:verified(k) for k in cov['inputs']}
    check({name:i[0] for name,i in idx.items()}==cov['inputs'],'source receipt')
    uid,base=idx[g]
    sets={m:idx[m+'_'+g][1] for m in coverage44.ORDER}
    spot=D/'reports'/'check_timing'
    proof=read(spot/(g+'.json'))
    check(proof['file']==digest(frozen) and proof['panels'][g]==uid,'policy mismatch')
    coverage=readt(root/'cases.csv')
    checks=readt(spot/(g+'.csv'))
    checked={r['seed']:r for r in checks}
    check(len(coverage)==len(checked)==len(checks)==len(population.cases(g))==proof['n'] and
          set(checked)=={r['seed'] for r in coverage} and
          {k:sum(int(q[k]) for q in checks) for k in proof['counts']}==proof['counts'],'denominator')
    data=[];trace=[]
    for r in coverage:
        s=r['seed'];key=s+'_I'
        chosen=checked[s];initial=base[key]
        i,t,j=(int(chosen[k]) for k in 'ITJ')
        check((i,t)==(initial['hit'],base[s+'_T']['hit'])==(int(r['I']),int(r['T'])) and
              r['pair']==str(i)+str(t),'group')
        winners=find_witnesses(initial,sets,s)
        check(set(r['winners'].split())==set(winners) and
              int(r['found'])==int(bool(winners) or bool(i)),'library disagreement')
        eligible=[]
        if not j and winners:
            raw=unpack(uid,key,initial['sha'])
            avail,first=menu(raw['decisions'],ctl,heads,frozen['policy']['cut'])
            check(first==replay35.rollout_key(actor,raw) and chosen['arm']==(first[0] or 'I'),
                  'dispatch disagreement')
            for path,treatment in winners.items():
                name,arm=path.split('/')
                q=avail.get(arm)
                if q:
                    check((name=='clock' and arm=='catch_later') or
                          bank37.where(arm,g)==name+'_'+g,'arm belongs to another program')
                    check(arm!=first[0],'reached successful path but claimed failure')
                    eligible.append(arm)
                empty=dict(tick=None,raw=None,reference=None,local_pick=None,entered=None,
                           predicted_gain=None,score_I=None,score_reference=None,bypass='outside_active_menu')
                trace.append(dict(group=g,seed=s,pair=r['pair'],tile=r['tile'],selected=chosen['arm'],
                           witness=path,in_menu=int(q is not None),observed_gain=treatment['adv'],
                           observed_d=treatment['d'],observed_v=treatment['v'],**(q or empty)))
        data.append(dict(group=g,seed=s,tile=r['tile'],pair=r['pair'],cause=r['cause'],
            direction=r['direction'],I=i,T=t,J=j,I_lost=int(i>j),T_not_covered=int(t>j),both_gained=int(j>max(i,t)),
            classification=category(j,t,len(winners),len(eligible)),selected=chosen['arm'],
            prior_measured_hits=len(winners),winners=r['winners'] if not j else '',
            alternatives_for_miss=' '.join(eligible)))
    return data,trace,dict(seals=cov['inputs'],dispatch=sha((spot/(g+'.csv')).read_bytes()),
                           coverage=sha((root/'cases.csv').read_bytes()))


def run():
    frozen=ev.artifact('timing')
    check(ev.artifact('confirm')['description']['parent']==digest(frozen),'selected model')
    actor=ev.deployed('timing',digest(frozen))
    heads=return37.as_arrays(frozen['policy']['controller']['heads'])
    cases=[];log=[];pin={}
    for g in population.LEARN:
        x,y,h=review(g,frozen,actor,heads)
        cases.extend(x);log.extend(y);pin[g]=h
    check(len(cases)==868,'training count')
    summary=[dict(by='all',value='all',**describe(cases))]
    for label in ('group','pair','direction','cause'):
        summary.extend(dict(by=label,value=k,**describe(v))for k,v in cp.by(cases,label).items())
    outputs={'cases.csv':cases,'breakdown.csv':summary,'missed_options.csv':log}
    for name,rows in outputs.items():table(HERE/name,rows)
    save(HERE/'evidence.json',dict(model=digest(frozen),source=pin,entry=sha(Path(__file__).read_bytes()),
        files={k:sha((HERE/k).read_bytes()) for k in outputs},scope='training before probe51 only'))
    print(summary[0],Counter(x['bypass'] for x in log))

if __name__=='__main__':run()
