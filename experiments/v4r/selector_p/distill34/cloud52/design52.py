"""Common manifest for a preselected bridge or the one frozen confirmation.
No flight engines imported here, and no reassignment of test cases.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *
import population, evaluate34 as ev

def manifest(which):
    if which=='bridge':
        # Diagnose platform changes with 16 development points. Four types of
        # paired history, plus gaps filled in original order if necessary.
        name='physical'
        rows=population.cases('development')
        _,a=verified('development')
        _,j=verified('eval_physical_development')
        groups={}
        for x in rows:
            s=x['seed']
            label=tuple(r[s+'_'+t]['hit'] for t,r in [('I',a),('T',a),('J',j)])
            groups.setdefault(label,[]).append(x)
        picks=[lst[i] for i in range(16) for label,lst in sorted(groups.items()) if i<len(lst)][:16]
        check(len({x['seed'] for x in picks})==16,'bridge')
        panels={'bridge52':picks}
        bridge=None
    else:
        check(which=='audit','phase')
        # Lock once, require a passed cross-platform diagnostic.
        bridge=read(D/'reports/bridge52.json')
        check(bridge['ok'] and bridge['n']==48,'bridge did not pass')
        name='confirm'
        panels={k:population.cases(k) for k in ('confirm','archive','focus_confirm')}
        check([len(rows) for rows in panels.values()]==[1088,963,336],'denominators')
        check(len({x['seed'] for rows in panels.values() for x in rows})==2387,'case leakage')
    b=ev.artifact(name)
    return dict(schema='p52/v1',stage=which,actor=name,frozen_id=digest(b),
                training_binding=b['binding'],panels=panels,bridge=bridge)

def check_spec(s):
    check(s['schema']=='p52/v1','schema')
    panels=s['panels']
    check(s['stage'] in ('bridge','audit'),'stage')
    if s['stage']=='bridge':
        check(s['actor']=='physical' and list(panels)==['bridge52'] and len(panels['bridge52'])==16 and
              s['bridge'] is None,'bridge design')
        valid={x['seed']:x for x in population.cases('development')}
        check(all(valid.get(x['seed'])==x for x in panels['bridge52']),'not a dev case')
    else:
        check(s['actor']=='confirm' and s['bridge']['ok'] and s['bridge']['n']==48,'audit freeze')
        check(panels=={k:population.cases(k) for k in ('confirm','archive','focus_confirm')},'panels')
    seeds=[x['seed'] for xs in panels.values() for x in xs]
    check(len(set(seeds))==len(seeds),'duplicate')
    b=read(D/'freeze'/(s['actor']+'.json'))
    check(digest(b)==s['frozen_id'] and b['name']==s['actor'] and digest(b['policy'])==b['policy_sha']
      and b['modules']==ev.codebook(b['modules']) and b['entry'] in b['modules']
      and sha((D/'protocol.md').read_bytes())==b['protocol']
      and b['cohorts']==sha((population.BASE/'index.json').read_bytes())
      and b['binding']==s['training_binding'],'model provenance')
    p=lock.verify_profile()
    z=b['binding']
    check([z[k] for k in ('model','open','cfg','rule','p','physical','driver')]==
          [p['model'],p['opening'],p['cfg'],'P',lock.LOCK,p['physics'],p['driver']],'wrong retained student')
    check(z['files']['bench.py']==sha((D/'bench.py').read_bytes()) and
          z['files']['retained.py']==sha((B/'retained.py').read_bytes()),'source files')
    return b

def batches(s,b,linux):
    # binding = source experiment of the frozen model. platform is mandatory
    # and carries the actual simulator and Linux binary used on all three arms.
    out={}
    for g in ('bridge52','confirm','archive','focus_confirm'):
        if g not in s['panels']:continue
        rows=s['panels'][g]
        metadata=dict(platform=linux,manifest52=digest(s),tasks=rows,cohort=g)
        ref=dict(**metadata,binding=s['training_binding'],roles=['T','I'],mode='Linux P matched controls')
        query=dict(**metadata,role='J',frozen_model=b['name'],frozen_id=digest(b),
                   policy_sha=b['policy_sha'],basis=digest(ref),description='teacher-free full simulation')
        out[g]=ref
        out['eval_'+b['name']+'_'+g]=query
    return out

def order(batch):
    names=list(batch)
    for name in names[::2]:
        jname=names[names.index(name)+1]
        for x in batch[name]['tasks']:
            for r in ('T','I','J'):
                yield (name if r!='J' else jname),x,r
