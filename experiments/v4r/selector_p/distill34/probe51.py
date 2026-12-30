"""Disjoint training-only extension of phase39 to the omitted surplus band.

Each alternative gets the same post-576 loop.  A fresh hold460 continuation
from the common state is the comparator for return fitting. No training code
or endpoint ever enters the callable controller.
"""
from functools import lru_cache
from pathlib import Path

import student34 as sim, branch34 as branch, population, evaluate34 as ev
import phase39, improve37, compare34
from learn34 import at
from response34 import variables
from bench import D, check, sha, read, verified, digest, buildid, pool_run, record, check_space, unpack, row

GROUP = 'fresh_fit'
TAG = 'surplus51_' + GROUP
ENTRY = 3
BASE = 'hold460'
# arm -> first pressure update and first morph update. A value of 9 leaves
# that channel untouched until the start of the common continuation.
ARMS = {'wait':(9,9), 'pressure':(3,9), 'late':(9,6), 'late_both':(3,6),
        'early':(9,3), 'early_both':(3,3)}


def features(p):
    check(p.tick == ENTRY, 'must use the original proposal at 144 s')
    k,a,_ = variables(p.obs)
    return dict(surplus=k, required=a, w=p.student[3], r=p.student[0])


def allowed(f):
    return f['required'] <= .70 and f['surplus'] > 60.


def first(p, name):
    r0,w0 = ARMS[name]
    y = list(p.student)
    if r0 <= p.tick <= 8:
        y[0] = improve37.band(p,0,.90)
    if w0 <= p.tick <= 8:
        y[3] = improve37.band(p,3,0.)
    return y


def program(name,aux):
    check(name in ARMS, 'unmeasured program')
    later = phase39.program('combined_tail',aux)
    def act(hist,p):
        if p.tick < ENTRY:
            return p.student,None
        if p.tick == ENTRY:
            check(allowed(features(p)), 'out of training band')
        if p.tick < 12:
            return first(p,name),name
        y,_ = later(hist,p)
        return y,name
    return act


def version():
    return dict(protocol=sha((D/'PROBE51_ZH.md').read_bytes()),driver=sha(Path(__file__).read_bytes()),
                shared=ev.codebook(phase39.SOURCES+('phase39',)))


def design():
    uid,base=compare34.source(GROUP,True)
    policy=ev.artifact(BASE)
    check(policy['entry']=='defer39' and not policy['policy']['early'] and
          GROUP not in policy['training'] and not any(n.endswith('_'+GROUP) for n in policy['training']),
          'must use H+R incumbent with unchanged early segment')
    previous={r['seed'] for r in verified('phase_'+GROUP)[1].values()}
    tasks=[]
    for x in population.cases(GROUP):
        k=x['seed']+'_I'
        traj=unpack(uid,k,base[k]['sha'])
        if len(traj['decisions'])>ENTRY:
            p=at(traj['decisions'][ENTRY])
            if allowed(features(p)):
                check(x['seed'] not in previous and not phase39.eligible(p),'phase overlap')
                tasks.append(x)
    check(len(tasks)==len({x['seed'] for x in tasks})==75, 'wrong denominator')
    return dict(group=GROUP,binding=buildid(),files=version(),reference=uid,
                tasks=tasks,entry=ENTRY,policy=digest(policy),policy_sha=policy['policy_sha'],
                arms={k:list(v) for k,v in ARMS.items()},aux=improve37.material())


@lru_cache(1)
def cached(uid):
    spec=read(D/'runs'/TAG/'plan.json')
    check(digest(spec)==uid and spec['files']==version() and spec['binding']==buildid() and
          spec['group']==GROUP and spec['reference']==verified(GROUP)[0] and
          spec['arms']=={k:list(v) for k,v in ARMS.items()}, 'drift')
    actions={name:program(name,spec['aux']) for name in ARMS}
    return spec,{BASE:ev.deployed(BASE,spec['policy']),**actions}


def verify_flight(src,flight):
    check(flight['restart_s']==144 and not flight['labels'],'incorrect start')
    check(src['decisions'][ENTRY]['state_sha256']==flight['decisions'][ENTRY]['state_sha256'],
          'wrong state')
    change=sim.first_change(src,flight)
    check(change['plan_s'] is None or change['plan_s']>=144,'opening changed')
    return change


def delta(orig,changed):
    d=sim.first_change(orig,changed)
    return dict(status='UNCHANGED' if d['adv'] is None else 'MEASURED',**d)


def job(uid,x):
    spec,actors=cached(uid)
    check(x in spec['tasks'], 'unregistered task')
    anchor=branch.fetch_student(GROUP,x)
    key=x['seed']+'_B'
    def make():
        cp={144:None}
        parent=sim.fly(x,capture=cp)
        sim.identical(anchor,parent)
        check(cp[144] is not None and allowed(features(at(parent['decisions'][ENTRY]))),'missing state')
        results={}
        for name,act in actors.items():
            check_space()
            flight=sim.fly(x,act,resume=cp[144])
            verify_flight(parent,flight)
            results[name]=flight
        parent['trials']=results
        return parent
    desc=dict(policy=spec['policy'],arms=list(actors))
    receipt=record(uid,key,x,'paired_branches',make,lambda _:None,extra=desc)
    u=unpack(uid,key,receipt['sha'])
    sim.identical(anchor,u)
    check(set(u['trials'])==set(actors),'partial alternatives')
    choices={}
    incumbent=u['trials'][BASE]
    for name,act in actors.items():
        f=u['trials'][name]
        sim.validate(x,act,f)
        verify_flight(u,f)
        choices[name]=dict(**row(f),against_student=delta(u,f),against_base=delta(incumbent,f))
    return dict(**receipt,features=features(at(u['decisions'][ENTRY])),trials=choices)


def main():
    plan=design()
    pool_run(TAG,plan,job,[(x,) for x in plan['tasks']])


if __name__=='__main__':
    main()
