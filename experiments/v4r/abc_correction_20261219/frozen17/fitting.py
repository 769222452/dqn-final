"""Build paired evidence from G11 only. Tune thresholds using fit scenarios only."""
from pathlib import Path
from . import selector
from .pilot import (c, check, pc, digest, save, BASE, ROOT, file_sha256, roll, require,
                    menu, validate_ref, checked, FIXED_SEED, CAP)
from audit_pair48.diagnose import read


def verify_study(study):
    require()
    check(study['actor']==BASE and study['science']==c.PIN and digest(study['config'])==digest(c.CFG)
          and study['engine_sha']==file_sha256(Path(__file__).with_name('pilot.py')), 'study mismatch')
    from adaptive17 import curriculum
    folder=Path(curriculum.__file__).parent
    check(all(file_sha256(folder/k)==h for k,h in study['source'].items()),'driver changed')
    check(pc.verify_policy(c.read(ROOT/'models'/(BASE+'.json')),cfg=c.CFG)['sha256']==BASE,'wrong G11')
    data=c.identity(dict(training=digest(study['trials'])),CAP,False)
    check(c.read(ROOT/'identity.json')['id']==data['id'],'source or environment drift')
    return data['id']


def collect(study,audit,prior):
    """Revalidate earlier single-action comparisons, preserving neutral and adverse results."""
    pack=read(audit/'audit_576.json.gz')
    old=read(prior/'paired_check.json.gz')
    check(pack['experiment']==old['identity']['id']==study['pilot'] and
          old['history'][0]['collector']==BASE,'only first-round evidence can be reused')
    blocked={s['scenario']['seed'] for s in study['historical']+study['development']}
    imported=[s for s in pack['rounds'][0]['samples'] if s['case']['scenario']['seed'] not in blocked]
    check(digest(imported)==digest(study['imported']),'incomplete or foreign initial comparisons')
    groups=[]
    evidence={}
    for s in imported:
        seed=s['case']['scenario']['seed']
        q=s['decision']
        check(q['base']==q['action'] and s['case']['split']=='fit' and q['index']==s['index'],
              'observed reference')
        legal=selector.menu(q['index'],q['prev'],q['base'])
        observed=[]
        for t in s['trials']:
            check(t['seed']==seed and t['case_id']==s['case']['case_id'] and t['hit'][0]==s['ref']
                  and t['full'] and t['action6'] in legal and
                  t['target_range_km']==s['case']['target']['range_km'] and
                  t['target_speed_mps']==s['case']['target']['speed_mps'],'unverified original menu')
            observed.append(dict(action=t['action6'],hit=t['hit'],G=t['G'],slot=t['trial']))
        groups.append(dict(scene=seed,q=q,stratum=s['group'],origin='pilot_R1',observed=observed,
                           skipped=4-len(observed)))
    for i,s in enumerate(study['trials']):
        case=s['case']
        check(case['split']=='fit','invalid source')
        folder=ROOT/'paired'/str(i)
        path=folder/'ref.gz'
        ref=checked(path,case,None)
        validate_ref(s,ref)
        evidence[path.relative_to(ROOT).as_posix()]=file_sha256(path)
        b=ref['data']['row']
        observed=[]
        for k,item in enumerate(menu(ref,s)):
            if item['skipped'] is not None:
                continue
            path=folder/f'{k}.gz'
            iv=dict(index=s['index'],action=item['action'])
            alt=checked(path,case,iv)
            metadata=roll.paired(ref,alt,case,BASE,iv)
            evidence[path.relative_to(ROOT).as_posix()]=file_sha256(path)
            a=alt['data']['row']
            observed.append(dict(action=iv['action'],hit=[b['hit'],a['hit']],G=[b['G'],a['G']],
                                 slot=k,delay=metadata,reason=a['failure_category']))
        groups.append(dict(scene=case['scenario']['seed'],q=ref['decisions'][s['index']],
                           stratum=s['stratum'],origin='local_G11',observed=observed,skipped=4-len(observed)))
    ids={g['scene'] for g in groups}
    check(len(groups)==len(ids)==27 and not ids.intersection(blocked) and len(blocked)==20,
          'fit/dev leakage')
    return groups,evidence


def examples(groups):
    out=[]
    for g in groups:
        check(len(g['observed'])+g['skipped']==4 and len(g['observed'])>0,'retention count')
        q=g['q']
        for t in g['observed']:
            out.append(dict(scene=g['scene'],obs=q['obs'],delta=selector.delta(q['base'],t['action']),
                            adv=t['G'][1]-t['G'][0],loss=t['hit']==[True,False]))
    return out


def loo(groups):
    probes={k:[] for k in selector.METHODS}
    for group in groups:
        train=[g for g in groups if g['scene']!=group['scene']]
        check(len(train)==len(groups)-1,'scenario split')
        model=selector.train(examples(train))
        q=group['q']
        opts=[t['action'] for t in group['observed']]
        for method in probes:
            # The learner only sees the online input and observed action list.
            top=selector.rank(model,method,q['index'],q['obs'],q['base'],opts)
            action=None if top is None else group['observed'][top['slot']]
            probes[method].append(dict(scene=group['scene'],top=top,
                adv=action['G'][1]-action['G'][0] if action else 0.,
                loss=bool(action and action['hit']==[True,False]),
                recovery=bool(action and action['hit']==[False,True])))
    return probes


def freeze(audit,prior):
    study=c.read(ROOT/'study.json')
    identity=verify_study(study)
    groups,evidence=collect(study,audit,prior)
    data=dict(groups=groups,evidence=evidence,identity=identity,actor=BASE)
    save(ROOT/'fit_labels.json',data)
    rows=examples(groups)
    probes=loo(groups)
    calibration={}
    thresholds={}
    for name,p in probes.items():
        threshold,sweep=selector.choose_cutoff(p)
        calibration[name]=dict(probes=p,sweep=sweep)
        thresholds[name]=threshold
    save(ROOT/'calibration.json',calibration)
    model=selector.train(rows)
    files={x.name:file_sha256(x) for x in Path(__file__).parent.glob('*.py')
           if x.stem in ('selector','learner','fitting','pilot','evaluate')}
    policy=dict(model=model,gate=selector.GATE,thresholds=thresholds,seed=FIXED_SEED,base=BASE,
                study=digest(study),identity=identity,source=files,calibration=digest(calibration),
                labels=digest(data),status='experimental / one intervention / no official gate')
    policy['sha256']=digest(policy)
    save(ROOT/'frozen.json',policy)
    print('FROZEN',policy['sha256'],thresholds,len(rows),flush=True)
    return policy


def frozen():
    study=c.read(ROOT/'study.json')
    identity=verify_study(study)
    policy=c.read(ROOT/'frozen.json')
    check(policy['sha256']==digest({k:v for k,v in policy.items() if k!='sha256'}) and
          policy['identity']==identity and policy['study']==digest(study) and policy['base']==BASE and
          policy['labels']==digest(c.read(ROOT/'fit_labels.json')) and
          policy['calibration']==digest(c.read(ROOT/'calibration.json')) and
          policy['gate']==selector.GATE,'frozen selector mismatch')
    check(all(file_sha256(Path(__file__).parent/n)==h for n,h in policy['source'].items()),'code drift')
    return policy


if __name__=='__main__':
    import sys
    freeze(*(Path(a) for a in sys.argv[1:]))
