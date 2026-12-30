"""Conditional return-head ablation. Never included in candidate selection or deployed on confirmation data."""
import argparse
from copy import deepcopy

import account39, compare34 as cp, evaluate34 as ev, student34, population
from bench import D, check, digest, sha, save, table, verified, row, unpack
from pathlib import Path

PAIRS = {'hold460': 'rule460', 'timing': 'ruletime'}
SCREEN = {'joint816', 'physical'} | set(PAIRS)


def disable(m):
    controller = m['controller']
    check(controller['algorithm'] == 'increment' and controller['heads'] and
          controller['scope'] == 'wide', 'wrong fitted selection layer')
    result = deepcopy(m)
    result['controller'].update(algorithm='rule', heads={})
    return result


def binding(name, model):
    check(name in PAIRS and model['name'] == name, 'descriptive models only')
    check(model['entry'] == ('timed39' if name == 'timing' else 'defer39'), 'wrong branch')
    return dict(source=name, source_id=digest(model), parent_sha=model['policy_sha'],
                plan=sha((D / 'ABLATION50_ZH.md').read_bytes()),
                scope='development only, never eligible for selection',
                builder=sha(Path(__file__).read_bytes()))


def freeze(name):
    b = ev.artifact(name)
    y = disable(b['policy'])
    label = PAIRS[name]
    z = ev.freeze(label, y, b['entry'], list(b['modules']), b['training'], binding(name, b))
    check(b['policy_sha'] != z['policy_sha'], 'no changed controller')
    verify_model(name)
    print(label, z['policy_sha'])


def verify_model(name):
    b = ev.artifact(name)
    z = ev.artifact(PAIRS[name])
    check(all(b[k] == z[k] for k in ('entry','modules','training','binding','cohorts','protocol')) and
          z['description'] == binding(name, b) and z['policy'] == disable(b['policy']),
          'not a one-component substitution')


def protected():
    b = ev.artifact('confirm')['description']
    check(set(b['audit_candidates']) == SCREEN and b['winner'] in SCREEN,
          'the ablation must not participate in screening')


def launch(name, group):
    check(name in PAIRS and group in population.DEVELOP, 'development only')
    protected()
    verify_model(name)
    ev.run(PAIRS[name], group)


def count(z):
    check(z and len(z)==len({q['seed'] for q in z}), 'duplicate or empty')
    m = dict(n=len(z))
    keys=('I','T','off','on','recovered','lost','new_violation','new_early','new_reject')
    check(all(q[k] in (0,1) for q in z for k in keys), 'not binary')
    for k in keys:
        m[k]=sum(q[k] for q in z)
    check(all(q['on']-q['off']==q['recovered']-q['lost'] and not(q['recovered']and q['lost']) for q in z),
          'individual mismatch')
    m['net']=m['on']-m['off']
    m['mean_G_diff']=sum(q['G_diff'] for q in z)/len(z)
    for tag in ('plan','request','execute','physical'):
        m[tag+'_changed']=sum(q[tag+'_s'] is not None for q in z)
    return m


def contrast(name, group):
    check(name in PAIRS and group in population.DEVELOP, 'development only')
    protected()
    verify_model(name)
    sources={}
    for n in (PAIRS[name],name):
        task_list,_,_,ids=account39.audit(n, group)
        uid,data=verified(ev.eval_name(n,group))
        check(uid==ids['final'], 'unsealed data')
        sources[n]=(uid,data,task_list)
    results=[]
    for a,b in zip(sources[PAIRS[name]][2],sources[name][2],strict=True):
        check(all(a[k]==b[k] for k in ('seed','tile','I','T')), 'not paired')
        seed=b['seed']
        key=seed+'_J'
        runs=[]
        for n,r in ((PAIRS[name],a),(name,b)):
            uid,recs,_=sources[n]
            flight=unpack(uid,key,recs[key]['sha'])
            check(flight['restart_s']==0 and not flight['labels'] and
                  all(r['J'][k]==v for k,v in row(flight).items()), 'not a full run')
            runs.append(flight)
        delta=student34.first_change(*runs)
        off,on=a['J'],b['J']
        reject=('CERTIFICATION_REJECTED','EXECUTION_REJECTED')
        def arm(f):
            return f['events34'][0]['method'] if f['events34'] else 'I'
        record=dict(seed=seed,tile=b['tile'],pair=b['pair'],cause=b['cause'],
                    I=b['I']['hit'],T=b['T']['hit'],off=off['hit'],on=on['hit'],
                    rule_choice=arm(runs[0]),fitted_choice=arm(runs[1]),
                    G_diff=on['G']-off['G'],new_early=int(on['time']<1200<=off['time']),
                    new_reject=int(on['reason'] in reject and off['reason'] not in reject),**delta)
        check(delta['physical_s'] is not None or
              (on['hit']==off['hit'] and record['G_diff']==0.), 'changed reward without physical state change')
        results.append(record)
    out=D/'reports'/'ablation50'/(name+'_'+group)
    totals=[dict(group='all',**count(results))]
    for k in ('pair','cause'):
        totals.extend(dict(group=k+'_'+t,**count(v)) for t,v in cp.by(results,k).items())
    table(out/'effects.csv',results)
    table(out/'summary.csv',totals)
    save(out/'inputs.json',dict(runs={k:r[0] for k,r in sources.items()},
            algorithm=sha(Path(__file__).read_bytes()),data=digest(results)))
    print(name,group,totals[0])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['freeze','launch','report'])
    p.add_argument('name',choices=list(PAIRS))
    p.add_argument('group',nargs='?',choices=population.DEVELOP)
    args=p.parse_args()
    if args.action=='freeze':
        check(args.group is None,'one frozen twin per controller')
        freeze(args.name)
    else:
        check(args.group in population.DEVELOP,'group required')
        if args.action=='launch':launch(args.name,args.group)
        else:contrast(args.name,args.group)
