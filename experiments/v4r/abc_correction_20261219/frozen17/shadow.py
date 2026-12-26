"""Secondary measurement only. Same three scoring models, positive scores instead of calibrated veto."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from copy import deepcopy
from pathlib import Path
import time

from . import selector, pilot, fitting, evaluate
from .pilot import ROOT, BASE, save, c, digest, check, file_sha256, curriculum, CAP

PLAN_SHA="ee2e4fa79ccb4fed49083c600fd887b6966d55f08b9335267c31893fc6775162"


def policy_for_shadow(parent,plan):
    check(plan['parent']==parent['sha256'] and plan['thresholds']==dict.fromkeys(selector.METHODS,0.),
          'wrong shadow configuration')
    child=deepcopy(parent)
    del child['sha256']
    child.update(thresholds=plan['thresholds'],parent=parent['sha256'],
                 status=plan['role'],shadow=PLAN_SHA,implementation=file_sha256(Path(__file__)))
    child['sha256']=digest(child)
    return child


def precheck(parent,child,task):
    """Never read the unselected arm's outcome to choose an action."""
    sha=child['sha256']
    src=evaluate.path_for(parent['sha256'],task)
    dst=evaluate.path_for(sha,task)
    rec=pilot.checked(src/'reference.gz',task['case'],None)
    choices={}
    commands={}
    for k in selector.METHODS:
        iv,log=selector.first(child,k,rec['decisions'])
        token=None
        if iv is not None:
            token=digest(dict(actor=BASE,task=task,policy=sha,iv=iv))
            commands[token]=iv
        choices[k]=dict(token=token,decisions=log)
    data=dict(task=task,policy=sha,ref=rec['sha256'],policies=choices,commands=commands)
    save(dst/'choices.json',data)
    c.atom(dst/'reference.gz',(src/'reference.gz').read_bytes())
    # Exact match only. Do not share branches on the basis of similarity.
    prior=c.read(src/'choices.json')
    check(prior['task']==task and prior['ref']==rec['sha256'] and prior['policy']==parent['sha256'],
          'invalid primary receipt')
    reused={}
    need=[]
    for token,iv in commands.items():
        alt=digest(dict(actor=BASE,task=task,policy=parent['sha256'],iv=iv))
        if alt in prior['commands']:
            check(prior['commands'][alt]==iv,'action binding')
            a=pilot.checked(src/(alt+'.gz'),task['case'],iv)
            pilot.roll.paired(rec,a,task['case'],BASE,iv)
            c.atom(dst/(token+'.gz'),(src/(alt+'.gz')).read_bytes())
            reused[token]=alt
        else:
            need.append(token)
    return need,reused


def run():
    parent=fitting.frozen()
    check(file_sha256(ROOT/'shadow_plan.json')==PLAN_SHA,'unsealed shadow plan')
    plan=c.read(ROOT/'shadow_plan.json')
    study=c.read(ROOT/'study.json')
    items=list(evaluate.tasks(study))
    check(c.read(ROOT/'panels.json')['tasks']==items and
          c.read(ROOT/'panels.json')['policy']==parent['sha256'],'panel change')
    child=policy_for_shadow(parent,plan)
    save(ROOT/'shadow_policy.json',child)
    sha=child['sha256']
    todo=[]
    shared={}
    for t in items:
        need,reused=precheck(parent,child,t)
        todo.extend((t,k) for k in need)
        shared[t['case']['case_id']]=reused
    save(ROOT/'shadow_allocation.json',dict(policy=sha,shared=shared,
                                            jobs=[(t['case']['case_id'],k) for t,k in todo]))
    print('Additional flights',len(todo),flush=True)
    with ProcessPoolExecutor(CAP,mp_context=get_context('spawn'),initializer=curriculum.init_worker) as pool:
        fs=[pool.submit(evaluate.variant,sha,t,k) for t,k in todo]
        for i,f in enumerate(as_completed(fs)):
            print(time.strftime('%H:%M:%S'),i+1,f.result(),flush=True)
    records=[evaluate.validate_task(child,t) for t in items]
    result=dict(policy=sha,role=plan['role'],records=records,totals=evaluate.summaries(records),
                added=len(todo),reused=sum(map(len,shared.values())))
    result['sha256']=digest(result)
    save(ROOT/'shadow_results.json',result)
    print('DONE',result['sha256'],flush=True)


if __name__=='__main__':
    run()
