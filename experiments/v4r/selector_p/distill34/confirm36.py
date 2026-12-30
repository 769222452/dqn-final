"""One candidate for all audit partitions. Screen only sealed paired development cases."""
from bench import *
import evaluate34 as ev, compare34, population
import argparse

def assessment(name,k):
    check(k in population.DEVELOP,'only development scores may select a policy')
    key=ev.eval_name(name,k)
    b=ev.artifact(name)
    src,rs=compare34.source(k,True)
    uid,z=verified(key,True)
    plan=read(D/'runs'/key/'plan.json')
    check(plan['frozen_id']==digest(b) and plan['policy_sha']==b['policy_sha'] and
          plan['basis']==src and plan['tasks']==population.cases(k) and plan['cohort']==k,'wrong policy')
    alt={x['seed']:z[x['seed']+'_J'] for x in plan['tasks']}
    check(len(alt)==len(z),'duplicate or extra candidate')
    p=compare34.sample(k,alt,raw=False)
    r=compare34.metrics(p)
    saved=read(D/'reports'/key/'totals.json')
    check(saved['stats']==r,'development report drift')
    r.update(n10_lost=sum(x['pair']=='10' and not x['J']['hit'] for x in p),
             n11_lost=sum(x['pair']=='11' and not x['J']['hit'] for x in p),
             n01_gained=sum(x['pair']=='01' and x['J']['hit'] for x in p),
             new_reject=sum(x['J']['reason'] in ('CERTIFICATION_REJECTED','EXECUTION_REJECTED') and
                            x['I']['reason'] not in ('CERTIFICATION_REJECTED','EXECUTION_REJECTED') for x in p))
    return dict(stats=r,student_teacher=src,eval_id=uid,results=digest(z),
                summary=digest(saved),policy=b['policy_sha'],frozen=digest(b))

def score(pair):
    # A new safety/termination failure is disqualifying. Preserve original student
    # wins before breaking ties by extra successes. Focus cases are secondary.
    a,b=[pair[k]['stats'] for k in ('development','focus_dev')]
    check(a['n']==272 and b['n']==112,'fixed sample size')
    harm=sum(m['new_unsafe_I']+m['new_early_I']+m['new_reject'] for m in (a,b))
    loss=sum(m['loss_I'] for m in (a,b))
    old=sum(m['n10_lost'] for m in (a,b))
    joint=sum(m['n01_gained'] for m in (a,b))
    check(loss==old+sum(m['n11_lost']for m in (a,b)),'retention counts')
    delta=a['J_hit']-a['I_hit']
    focus=b['J_hit']-b['I_hit']
    # Separate strata. No unweighted pooling of trajectories or reuse of final cases.
    valid=(harm==0 and delta>=0 and focus>=0 and delta+focus>0)
    return dict(eligible=valid,losses=loss,extra_risk=harm,rank=[int(valid),int(loss==0),-loss,-old,
          delta,joint,focus,a['J_G']-a['I_G'],b['J_G']-b['I_G']])

def options(names):
    check(names and len(names)==len(set(names)) and 'confirm' not in names,'distinct model names required')
    out={}
    for n in sorted(names):
        check(n.isidentifier(),'name')
        t={k:assessment(n,k)for k in population.DEVELOP}
        out[n]=dict(measures=t,score=score(t))
    return out

def best(results):
    check(any(d['score']['eligible'] for d in results.values()),'no eligible research candidate')
    return max(sorted(results),key=lambda n:results[n]['score']['rank'])

def freeze(names):
    check(not (D/'freeze/confirm.json').exists(),'already fixed')
    for k in population.TEST:
        check(not (D/'runs'/k).exists() and not (D/'runs'/ev.eval_name('confirm',k)).exists(),
              'audit started before lock')
    z=options(names)
    w=best(z)
    b=ev.artifact(w)
    extra=dict(selection_version=sha(Path(__file__).read_bytes()),winner=w,parent=digest(b),audit_candidates=z,
               role='research comparison only, never automatic adoption')
    f=ev.freeze('confirm',b['policy'],b['entry'],list(b['modules']),b['training'],extra)
    check(f['policy_sha']==b['policy_sha'] and ev.artifact('confirm')==f,'parameter drift')
    print('sealed',w,digest(f),f['policy_sha'])

def show(names):
    for name,obj in options(names).items():
        print(name,obj['score'])
        for k,a in obj['measures'].items():
            m=a['stats']
            print(k,'I/T/J, gain/loss/teacher gain/both-miss gain',*(m[z]for z in
                ('I_hit','T_hit','J_hit','gain_I','loss_I','n01_gained','rescued_both_miss')))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='+')
    parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    if args.freeze:freeze(args.models)
    else:show(args.models)
