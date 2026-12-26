"""Prospective pilot evaluation. Up to one intervention per case, same frozen continuation."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from collections import Counter
import sys
import time

from . import pilot, selector, fitting
from .pilot import ROOT, BASE, c, check, digest, file_sha256, save, curriculum, roll

CHANNELS=('hit','G','failure_category','dD_km','dV_mps','min_margin','physical_violation',
          't_end','n_switches','wall_s')


@lru_cache(maxsize=1)
def runtime(sha):
    d=c.read(ROOT/'frozen.json')
    check(d['sha256']==sha==digest({k:v for k,v in d.items() if k!='sha256'})
          and d['base']==BASE,'unbound evaluation actor')
    return d


def tasks(study):
    for role in ('historical','development'):
        for case in study[role]:
            yield dict(role=role,case=case)


def path_for(sha,task):
    return ROOT/'eval'/digest(dict(policy=sha,task=task))


def prepare(sha,task):
    """Read observations exactly in time order and stop upon first deviation.

    Before that clock all preceding actions were the G11 actions, so this is
    online-equivalent for this deterministic simulator. Baseline outcomes are
    never arguments to the selector. No intervention means full trajectory reuse.
    """
    policy=runtime(sha)
    folder=path_for(sha,task)
    case=task['case']
    ref=pilot.simulate(folder/'reference.gz',case,None)
    policies={}
    commands={}
    for k in selector.METHODS:
        iv,trace=selector.first(policy,k,ref['decisions'])
        token=None
        if iv is not None:
            token=digest(dict(actor=BASE,task=task,policy=sha,iv=iv))
            commands[token]=iv
        policies[k]=dict(token=token,decisions=trace)
    receipt=dict(task=task,policy=sha,ref=ref['sha256'],policies=policies,commands=commands)
    save(folder/'choices.json',receipt)
    return list(commands)


def compact(rec):
    r=rec['data']['row']
    return {k:r[k] for k in CHANNELS}


def variant(sha,task,token):
    folder=path_for(sha,task)
    case=task['case']
    ref=pilot.checked(folder/'reference.gz',case,None)
    choices=c.read(folder/'choices.json')
    iv=choices['commands'][token]
    check(choices['task']==task and choices['ref']==ref['sha256'] and choices['policy']==sha
          and digest(dict(actor=BASE,task=task,policy=sha,iv=iv))==token,'alien intervention')
    out=pilot.simulate(folder/(token+'.gz'),case,iv)
    roll.paired(ref,out,case,BASE,iv)
    return token


def schedule(sha,items,workers):
    # Each complete task is evaluated with exactly the same parent, candidates and budget.
    pending={}
    with ProcessPoolExecutor(workers,mp_context=get_context('spawn'),
                             initializer=curriculum.init_worker) as pool:
        for item in items:
            pending[pool.submit(prepare,sha,item)]=(item,None)
        count=0
        while pending:
            fs,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in fs:
                task,tag=pending.pop(f)
                result=f.result()
                count+=1
                print(time.strftime('%H:%M:%S'),count,task['role'],task['case']['case_id'],
                      'baseline' if tag is None else 'variant',len(pending),flush=True)
                if tag is None:
                    for token in result:
                        pending[pool.submit(variant,sha,task,token)]=(task,token)


def validate_task(policy,task):
    sha=policy['sha256']
    folder=path_for(sha,task)
    case=task['case']
    ref=pilot.checked(folder/'reference.gz',case,None)
    receipt=c.read(folder/'choices.json')
    check(receipt['ref']==ref['sha256'] and receipt['task']==task and receipt['policy']==sha,
          'not the paired baseline')
    result={'base':dict(row=compact(ref),intervention=None,flight=ref['sha256'])}
    used=set()
    for k in selector.METHODS:
        choice=receipt['policies'][k]
        token=choice['token']
        iv,log=selector.first(policy,k,ref['decisions'])
        check(choice['decisions']==log,'selector choices changed')
        if iv is None:
            check(token is None,'spurious change')
            result[k]=result['base'].copy()
            continue
        used.add(token)
        check(receipt['commands'][token]==iv and
              token==digest(dict(actor=BASE,task=task,policy=sha,iv=iv)),'wrong action')
        out=pilot.checked(folder/(token+'.gz'),case,iv)
        contrast=roll.paired(ref,out,case,BASE,iv)
        # Recheck from the actual *new* trajectory. No old-state information can leak
        # beyond the first change, even if the new flight terminates earlier.
        actual=selector.Once(policy,k)
        for q in out['decisions']:
            expected=actual.act(q['index'],q['obs'],q['prev'],q['base'])
            check(q['action']==expected,'online action mismatch')
        check(actual.log==log and actual.intervention==iv,'causal replay mismatch')
        result[k]=dict(row=compact(out),intervention=iv,flight=out['sha256'],contrast=contrast)
    check(used==set(receipt['commands']),'missing variants')
    return dict(task=task,decisions_sha=file_sha256(folder/'choices.json'),results=result,
                n_flights=1+len(used))


def summaries(records):
    out={}
    for role in ('historical','development'):
        pairs=[x['results'] for x in records if x['task']['role']==role]
        check(len(pairs)==(4 if role=='historical' else 16),'missing denominator')
        out[role]={}
        for k in ('base',*selector.METHODS):
            v=[p[k]['row'] for p in pairs]
            mean=lambda col:sum(col)/len(v)
            out[role][k]=dict(n=len(v),hits=sum(r['hit'] for r in v),
                interventions=sum(p[k]['intervention'] is not None for p in pairs),
                rescues=sum(r['hit'] and not p['base']['row']['hit'] for p,r in zip(pairs,v,strict=True)),
                losses=sum(not r['hit'] and p['base']['row']['hit'] for p,r in zip(pairs,v,strict=True)),
                mean_G=mean(r['G'] for r in v),range_abs=mean(abs(r['dD_km']) for r in v),
                speed_abs=mean(abs(r['dV_mps']) for r in v),
                counts=dict(Counter(r['failure_category'] for r in v)),
                physical=sum(r['physical_violation'] for r in v))
    return out


def run(workers):
    policy=fitting.frozen()
    check(1<=workers<=pilot.CAP,'wrong concurrency')
    study=c.read(ROOT/'study.json')
    items=list(tasks(study))
    train={g['scene'] for g in c.read(ROOT/'fit_labels.json')['groups']}
    panel={t['case']['scenario']['seed'] for t in items}
    check(len(panel)==len(items)==20 and not train.intersection(panel),'evaluation leakage')
    save(ROOT/'panels.json',dict(role='development only',tasks=items,policy=policy['sha256'],
                                 methods=list(selector.METHODS),audit='no retuning'))
    schedule(policy['sha256'],items,workers)
    records=[validate_task(policy,t) for t in items]
    out=dict(policy=policy['sha256'],records=records,flights=sum(r['n_flights'] for r in records),
             totals=summaries(records))
    out['sha256']=digest(out)
    save(ROOT/'results.json',out)
    print('DONE',out['sha256'],out['flights'],out['totals'],flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
