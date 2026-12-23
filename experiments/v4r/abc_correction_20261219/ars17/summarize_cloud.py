"""Apply the sealed scoring and screening rules to the 96-CPU paired experiment."""
import csv,io,json,os
from .cloud_audit import validate as audit_cloud
from .evaluate import (OUT,c,ca,check,load,save,parent,pc,ids,paired,table,metrics,digest,file_sha256,SPLITS)
from .diagnostics import effects
from . import report
from collections import Counter

TRAIN=OUT/'training'
def pair_report(split,used,protocol):
    cases=c.cohort(False)[split]
    a,b=[[load(OUT/'flights'/role/(str(k)+'.json.gz'))['data'] for k in ids(split)]for role in ('v15','final')]
    for role,data in [('v15',a),('final',b)]:
        policy=load(OUT/'policies'/(role+'.json'))
        pc.verify_policy(policy,cfg=c.CFG)
        for i,x in enumerate(data):
            row=ca.validate_record(x,cases[i],c.NET,policy['sha256'],True)
            c.validate_outcome(row,cfg=c.CFG)
    records=[table(split,k,x,y,used)for k,x,y in zip(ids(split),a,b,strict=True)]
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(records[0]),lineterminator='\n')
    w.writeheader();w.writerows(records)
    f=OUT/(split+'_pairs.csv')
    c.atom(f,s.getvalue().encode('utf-8-sig'))
    def rows(xs):return [r['row']for r in xs]
    u=dict(protocol=protocol,split=split,v15=metrics(a),final=metrics(b),table=file_sha256(f),
           pair=paired(rows(a),rows(b),SPLITS.index(split)),same_path=sum(x['same_path']for x in records),
           changed={k:sum(x[k] is not None for x in records)for k in records[0]if k.startswith('first_')})
    if split=='fit':
        u['strata']={}
        for j,(label,flag) in enumerate([('searched',True),('unused_by_ars',False)]):
            v,t=[[r for r in rows(xs)if (r['seed']in used)==flag] for xs in (a,b)]
            u['strata'][label]=dict(v15=c.summary(v),final=c.summary(t),pair=paired(v,t,3+j))
    save(OUT/(split+'_report.json'),u)
    groups={}
    for r in records:
        name='hit'if r['v15_hit']else ('miss_short_gt10'if not r['v15_failed'] and r['v15_dD_km']< -10 else 'other_miss')
        groups.setdefault(name,[]).append(r)
    return u,dict(overall=effects(records),groups={k:effects(g) for k,g in groups.items()})

def platform_delta():
    diffs=[]
    for k in ids('fit'):
        x,y=[load(d/'flights/v15'/(str(k)+'.json.gz'))['data'] for d in (TRAIN,OUT)]
        a,b=x['row'],y['row']
        check(a['seed']==b['seed']==k and a['case_id']==b['case_id'],'wrong match')
        diffs.append(dict(seed=k,local_hit=a['hit'],cloud_hit=b['hit'],local_category=a['failure_category'],
                        cloud_category=b['failure_category'],delta_G=b['G']-a['G'],
                        range_diff_km=b['dD_km']-a['dD_km'],speed_diff_mps=b['dV_mps']-a['dV_mps'],
                        identical_steps=x['steps']==y['steps'],identical_execution=x['execution']==y['execution'],
                        identical_actions=[q['action']for q in x['requests']]==[q['action']for q in y['requests']]))
    stream=io.StringIO(newline='');w=csv.DictWriter(stream,fieldnames=list(diffs[0]),lineterminator='\n')
    w.writeheader();w.writerows(diffs)
    c.atom(OUT/'platform_delta.csv',stream.getvalue().encode('utf-8-sig'))
    return dict(n=len(diffs),local_hits=sum(x['local_hit']for x in diffs),cloud_hits=sum(x['cloud_hit']for x in diffs),
                classification_changes=sum(x['cloud_category']!=x['local_category']for x in diffs),
                same_actions=sum(x['identical_actions']for x in diffs),same_execution=sum(x['identical_execution']for x in diffs),
                same_steps=sum(x['identical_steps'] for x in diffs),
                max_abs_range_km=max(abs(x['range_diff_km']) for x in diffs),
                max_abs_speed_mps=max(abs(x['speed_diff_mps']) for x in diffs))

def run():
    audit=audit_cloud(OUT)
    check(c.cohort(False)==load(OUT/'cohorts.json') and c.CFG==load(OUT/'protocol.json')['cfg'],'local scoring drift')
    save(OUT/'audit.log',audit)
    platform=load(OUT/'platform.json')
    frozen=load(OUT/'frozen.json')
    used=set(frozen['fit_used'])
    check(len(used)==48 and used<=set(ids('fit')),'search tasks')
    results={};panels={}
    for split in SPLITS:
        r,panels[split]=pair_report(split,used,audit['protocol'])
        results[split]=r
        print(split,r['v15']['hit'],r['final']['hit'],r['pair']['mean_delta_G'],flush=True)
    release=dict(policy=audit['final'],protocol=audit['protocol'],passes_screen=all(results[s]['pair']['gate'] for s in ('hold','dev')),
                 results={s:digest(r)for s,r in results.items()},replaced_parent=False,official_test_used=False)
    save(OUT/'release.json',release)
    rounds=[]
    for i in range(1,5):
        f=TRAIN/f'round{i:02}.json'
        check(file_sha256(f)==frozen['trials'][i-1],'training change')
        h=load(f);v=h['base'];u=h['updated'];s=h['scores']
        gains=[q['weighted_G']-v['weighted_G']for q in s.values()]
        rounds.append(dict(i=i,hits_v15=v['hits'],hits_update=u['hits'],weighted_delta=u['weighted_G']-v['weighted_G'],
                           probes_G_up=sum(g>0 for g in gains),probes_G_down=sum(g<0 for g in gains),
                           physical=sum(q['physical']for q in s.values())+u['physical']))
    workloads={}
    for base in (TRAIN,OUT):
        for f in sorted((base/'flights').glob('*/*.json.gz')):
            role=f.parent.name
            group=('search' if role.startswith(('g0','update')) else 'local_'+role) if base==TRAIN else role
            workloads.setdefault(group,[]).append(load(f)['data']['row'])
    count={'local_v15':120,'local_zero':6,'search':432,'v15':280,'final':280,'reload':3}
    check({k:len(v)for k,v in workloads.items()}==count,'cost inventory')
    data=dict(evaluation=digest(release),panels=panels,rounds=rounds,
              cost={k:c.summary(v)for k,v in workloads.items()},actual_launches=sum(count.values()),
              worker_hours=sum(sum(r['wall_s']for r in q)for q in workloads.values())/3600,
              cloud=dict(job=audit['job'],elapsed=audit['elapsed'],workers=audit['workers'],cross=platform_delta()))
    save(OUT/'diagnostics.json',data)
    print(data['cloud'],flush=True)
    report.build()

if __name__=='__main__':run()
