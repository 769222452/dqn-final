"""Dev-only controlled diagnostic. Exchange the fitted return heads and the timing rule.
For any trigger we re-fly both alternative timings from zero. All references checked
by replay, including whole trajectories shared with the untriggered controls.
"""
import argparse
import math
from pathlib import Path
from functools import lru_cache
from itertools import combinations
from copy import deepcopy

import compare34 as cp
import defer39, timed39, evaluate34 as ev, population, replay35, student34
from bench import (D, check, digest, pool_run, read, record, row, save, sha, table, unpack, verified)

GROUPS = {'development':272, 'focus_dev':112}
PARENTS = {'h460':('hold460','light'), 'h868':('timing','later')}
MODES = ('now','light','later')
RUN = 'factor55_development'
ROOT = D/'reports'/RUN


def variant(a,b,head,mode):
    check(head in PARENTS and mode in MODES,'unsupported arm')
    ca,cb=a['controller'],b['controller']
    check(a['mode']=='defer' and a['early']==b['early']==[] and b['cut']==0.
          and ca['algorithm']==cb['algorithm']=='increment' and
          ca['scope']==cb['scope']=='wide' and a['spec']==ca['spec']==cb['spec'] and
          dict(ca,heads=cb['heads'])==cb and ca['heads'] and cb['heads'] and
          ca['heads']!=cb['heads'],'non-comparable controllers')
    m=deepcopy(a if mode=='light' else b)
    m['controller']=deepcopy(ca if head=='h460' else cb)
    if mode=='now':m['cut']=None
    return m


@lru_cache(None)
def models():
    a,b=ev.artifact('hold460'),ev.artifact('timing')
    signed=ev.artifact('confirm')
    check(a['entry']=='defer39' and b['entry']=='timed39' and
          a['description']['n']==460 and b['description']['n']==868 and
          signed['description']['parent']==digest(b) and signed['policy']==b['policy'],
          'model or screening identity changed')
    m={(h,c):variant(a['policy'],b['policy'],h,c) for h in PARENTS for c in MODES}
    check(a['policy']==m['h460','light'] and b['policy']==m['h868','later'],'baseline')
    return {'h460':digest(a),'h868':digest(b)},m


@lru_cache(None)
def actor(h,c):
    m=models()[1][h,c]
    return (defer39 if c=='light' else timed39).actor(m)


def code():
    parents,m=models()
    return dict(parents=parents,variants={h+'_'+c:digest(p) for (h,c),p in m.items()},
        script=sha(Path(__file__).read_bytes()),protocol=sha((D/'FACTOR55_ZH.md').read_bytes()),
        lookup=sha(Path(replay35.__file__).read_bytes()))


def check_eligible(g):
    check(g in GROUPS and g in population.DEVELOP,'development only')


def slot(x,h,c):
    check(h in PARENTS and c in MODES and PARENTS[h][1]!=c,'not an alternative')
    return x['seed']+'_'+h+'_'+c


def source(g):
    check_eligible(g)
    refs={'original':cp.source(g,True)}
    tasks=population.cases(g)
    check(len(tasks)==len({x['seed'] for x in tasks})==GROUPS[g],'task count')
    for h,(name,_) in PARENTS.items():
        key=ev.eval_name(name,g)
        uid,records=verified(key,True)
        p=read(D/'runs'/key/'plan.json')
        check(p['tasks']==tasks and p['frozen_id']==models()[0][h] and
              p['basis']==refs['original'][0] and p['cohort']==g and
              set(records)=={x['seed']+'_J' for x in tasks},'wrong reference')
        refs[h]=(uid,records)
    return tasks,refs


def read_record(pair,k,x):
    uid,records=pair
    r=records[k]
    u=unpack(uid,k,r['sha'])
    check(r['seed']==x['seed'] and r['tile']==x['tile'] and
          all(r[key]==val for key,val in row(u).items()) and not u['labels'] and
          u['data']['row']['case_id']==x['task'],'trajectory identity')
    return u


def trigger(h,orig):
    choice,j=replay35.rollout_key(actor(h,'later'),orig)
    if choice!='catch_later':return False
    check(j==12 and replay35.rollout_key(actor(h,'now'),orig)==('catch',12),
          'unmatched 576 s treatment')
    return True


def design():
    roles=code()
    extra=[];bases={};selected={}
    for g in GROUPS:
        tasks,refs=source(g)
        bases[g]={name:pair[0] for name,pair in refs.items()}
        for x in tasks:
            s=x['seed']
            check(s not in selected,'overlapping tasks')
            orig=read_record(refs['original'],s+'_I',x)
            selected[s]=[h for h in PARENTS if trigger(h,orig)]
            for h in selected[s]:
                for c in MODES:
                    if c!=PARENTS[h][1]:extra.append(dict(group=g,task=x,head=h,mode=c))
    check(len(selected)==sum(GROUPS.values()) and 0<len(extra)<=96,'exploratory reflight budget')
    return dict(code=roles,sources=bases,trigger=selected,tasks=extra)


def launch(uid,w,codes):
    g,x,h,c=(w[k] for k in ('group','task','head','mode'))
    check_eligible(g)
    check(codes==code() and x in population.cases(g),'unfrozen input')
    key=slot(x,h,c)
    ident=codes['variants'][h+'_'+c]
    act=actor(h,c)
    def review(u):
        check(u['factor55']==ident and u['restart_s']==0 and not u['labels'],'arm or restart')
        student34.validate(x,act,u)
    def make():
        u=student34.fly(x,act)
        u['factor55']=ident
        return u
    return record(uid,key,x,h+'_'+c,make,review,extra=ident)


def contrast(rows,left,right):
    data={k:{} for k in (left,right)}
    for r in rows:
        k=r['head']+'_'+r['timing']
        if k in data:
            check(r['seed'] not in data[k] and r['hit'] in (0,1) and
                  math.isfinite(r['G']),'invalid score')
            data[k][r['seed']]=r
    a,b=data[left],data[right]
    check(left!=right and a and set(a)==set(b),'not paired')
    pairs=[(a[s],b[s]) for s in sorted(a)]
    plus=sum(l['hit']<r['hit'] for l,r in pairs)
    minus=sum(l['hit']>r['hit'] for l,r in pairs)
    return dict(left=left,right=right,n=len(a),gain=plus,loss=minus,net=plus-minus,
        new_violation=sum(l['violation']<r['violation'] for l,r in pairs),
        new_early=sum(r['time']<1200<=l['time'] for l,r in pairs),
        mean_return_gain=math.fsum(r['G']-l['G'] for l,r in pairs)/len(a))


def audit(p):
    uid,rr=verified(RUN,True)
    check(digest(p)==uid and set(rr)=={slot(w['task'],w['head'],w['mode']) for w in p['tasks']},
          'missing or wrong run')
    allrows=[];pairs=[];counts=[]
    for g in GROUPS:
        tasks,refs=source(g)
        check(p['sources'][g]=={name:pair[0] for name,pair in refs.items()},'source changed')
        rows=[]
        for x in tasks:
            s=x['seed']
            orig=read_record(refs['original'],s+'_I',x)
            for h,(_,native) in PARENTS.items():
                expose=h in p['trigger'][s]
                parent=read_record(refs[h],s+'_J',x)
                check(parent['frozen_id']==models()[0][h],'wrong head')
                for c in MODES:
                    if c==native or not expose:
                        u=parent
                        material='reference' if c==native else 'identical_replay'
                    else:
                        u=read_record((uid,rr),slot(x,h,c),x)
                        check(u['factor55']==p['code']['variants'][h+'_'+c],'wrong factor')
                        material='full_reflight'
                    check(u['restart_s']==0,'restart')
                    student34.validate(x,actor(h,c),u)
                    change=student34.first_change(orig,u)
                    if expose:
                        check(change['plan_s'] is None or change['plan_s']>=(576 if c=='now' else 624),
                              'change before intervention')
                    rows.append(dict(group=g,seed=s,tile=x['tile'],head=h,timing=c,
                        exposure=int(expose),evidence=material,I=row(orig)['hit'],
                        T=refs['original'][1][s+'_T']['hit'],
                        method=u['events34'][0]['method'] if u['events34'] else 'I',
                        plan_s=change['plan_s'],physical_s=change['physical_s'],**row(u)))
        check(len(rows)==6*len(tasks),'denominator')
        for h in PARENTS:
            for c in MODES:
                v=[r for r in rows if r['head']==h and r['timing']==c]
                counts.append(dict(group=g,head=h,timing=c,n=len(v),triggers=sum(t['exposure'] for t in v),
                    reflown=sum(t['evidence']=='full_reflight' for t in v),
                    hit=sum(t['hit'] for t in v),lost_I=sum(t['hit']<t['I'] for t in v),
                    lost_T=sum(t['hit']<t['T'] for t in v),violation=sum(t['violation'] for t in v),
                    early=sum(t['time']<1200 for t in v),mean_G=math.fsum(t['G'] for t in v)/len(v)))
            for a,b in combinations(MODES,2):
                pairs.append(dict(group=g,**contrast(rows,h+'_'+a,h+'_'+b)))
        for c in MODES:pairs.append(dict(group=g,**contrast(rows,'h460_'+c,'h868_'+c)))
        allrows.extend(rows)
    check(sum(t['reflown'] for t in counts)==len(rr),'flight count')
    table(ROOT/'cases.csv',allrows)
    table(ROOT/'counts.csv',counts)
    table(ROOT/'contrasts.csv',pairs)
    save(ROOT/'manifest.json',dict(uid=uid,flights=len(rr),code=p['code'],
        evidence={k:sha((ROOT/k).read_bytes()) for k in ('cases.csv','counts.csv','contrasts.csv')}))
    print('verified',len(rr),'new flights',[(r['head'],r['timing'],r['hit']) for r in counts])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('command',choices=('prepare','run','report'))
    cli.add_argument('--workers',type=int,default=5,choices=range(1,6))
    args=cli.parse_args()
    p=design()
    if args.command=='prepare':
        save(ROOT/'plan.json',p)
        print('budget',len(p['tasks']),'extra flights')
    else:
        check(p==read(ROOT/'plan.json'),'unregistered branches')
        if args.command=='run':pool_run(RUN,p,launch,[(w,p['code']) for w in p['tasks']],args.workers)
        audit(p)
