"""Read-only verification of a local diagnostic archive, no new flights."""
import gzip
import json

from . import flights, return_batch as batch, return_actor, return_learning, return_smoke
from . import curriculum_source as source
from .contract import c, pc, ROOT, SRC, check, digest, file_sha256


def _flight(path,case,actor,mode,manifest):
    payload=path.read_bytes()
    check(c.sha(payload)==manifest.get(path.name),'diagnostic flight digest '+path.name)
    d=json.loads(gzip.decompress(payload),object_pairs_hook=flights._unique_keys)
    flights.check_flight(d,case,actor,mode)
    return d


def verify():
    spec=c.read(ROOT/'diagnostic.json')
    summary=c.read(ROOT/'smoke.json')
    key=digest(spec)
    check(key==summary['key'] and summary['diagnostic_only'] is True and spec['actor']==source.MODEL
          and spec['config']==digest(c.CFG) and spec['seed']==c.SEED and spec['protocol']==batch.SPEC
          and spec['update']==return_actor.SPEC and spec['probe']==[list(x) for x in return_smoke.TRIALS],
          'diagnostic contract')
    check(spec['sources']=={p.name:file_sha256(p) for p in SRC.glob('*.py')},
          'changed diagnostic implementation')
    policy=flights.model(source.MODEL)
    student=flights.model(summary['probe'])
    before=c.read(ROOT/'attempts.json')
    selected,fit,post,requests=[],[],[],[]
    jobs={}
    manifest = summary.get('probe_files')
    check(isinstance(manifest,dict),'missing diagnostic flight manifest')
    expected=set()
    for p,(seed,d,v,j) in zip(before,return_smoke.TRIALS,strict=True):
        case=p['case']
        name=f'return_smoke_{seed}_0'
        check(case['case_id']==name and case['scenario']==c.asdict(c.scenario('L2',seed,c.CFG))
              and case['target']==dict(name=name,range_km=d,speed_mps=v) and p['index']==j,
              'wrong diagnostic case')
        expected.add(name+'.json.gz')
        data=_flight(ROOT/(name+'.json.gz'),case,source.MODEL,c.LABEL,manifest)
        if j>=len(data['plans']):
            check(p.get('status')=='unreached' and 'trials' not in p and
                  p['outcome']==data['row']['failure_category'],'invalid skipped case')
            continue
        joint = return_smoke.joint_probe(j)
        check(p.get('joint',False) is joint,'changed diagnostic proposal family')
        trials=list(batch.proposals(j,data['plans'][j-1][1] if j else None,data['plans'][j][1],joint))
        check(p['trials']==trials,'changed interventions')
        i=len(selected)
        selected.append(p)
        fit.append(dict(case=case,student=data,generation=0,split='fit'))
        jobs[f'{i:02d}_ref']=(case,None)
        for a,t in enumerate(trials):
            if t['skipped'] is None:
                jobs[f'{i:02d}_{a}']=(case,dict(index=j,action=t['action']))
        expected.add(name+'_after.json.gz')
        after=_flight(ROOT/(name+'_after.json.gz'),case,summary['probe'],c.NET,manifest)
        x,y=data['row'],after['row']
        post.append(dict(case=name,g_before=x['G'],g_after=y['G'],hit_before=x['hit'],
                         hit_after=y['hit'],outcome=y['failure_category']))
        changes={}
        for field in ('requested_w','delta_cl'):
            times=[a['t'] for a,b in zip(data['requests'],after['requests']) if a[field]!=b[field]]
            changes[field]=dict(n_changed=len(times),first_s=times[0] if times else None)
        requests.append(dict(case=name,common_requests=min(len(data['requests']),len(after['requests'])),
                             changes=changes))
    check(expected==set(manifest)=={p.name for p in ROOT.glob('*.json.gz')},'diagnostic flight inventory')
    check(post==summary['in_sample'] and len(selected)==summary['reached']
          and len(before)==summary['attempts'],'changed probe outcomes')
    check(summary['files']==batch._dispatch(ROOT/'raw',None,key,jobs,source.MODEL,True),
          'raw file digest')
    result=batch._reduce(ROOT/'raw',key,selected,fit,source.MODEL)
    check(result==c.read(ROOT/'advantages.json') and summary['stats']==result['summary']
          and student['fit_identity']['diagnostic_batch']==digest(result)
          and student['fit_identity']['diagnostic_probe']==key
          and student['fit_identity']['diagnostic_parent']==source.MODEL
          and student['fit_identity']['pooled_diagnostic'] is True,'return replay drift')
    for head in ('plan','correction'):
        mu,sd=pc.feature_scale(policy,initial=head=='plan')
        weights=policy[head+'_head']
        update,info=return_learning.improve(head,weights,mu,sd,result)
        info['fit_probes']=return_learning.effect(head,weights,update,mu,sd,fit,0)
        check(summary['updates'][head]==info and student[head+'_head']==update,'weight replay drift')
    return dict(key=key,raw_branches=len(jobs),cases=post,request_differences=requests)


if __name__=='__main__':
    print(json.dumps(verify(),ensure_ascii=False,allow_nan=False,indent=2))
