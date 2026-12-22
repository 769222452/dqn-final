"""Paired, budget-matched three-generation L2 curriculum experiment."""
from collections import Counter
from pathlib import Path
from statistics import fmean
from copy import deepcopy
import csv, io, json, math, hashlib
import numpy as np
from target_rl.plan_identity import _store_initialization_lock
from target_rl.scenario import density_field,scenario
from . import area_design as d, area_queue, batches as b, balanced, cohorts, fitting, runner, admission
from .contract import CFG,NET,LABEL,check,content_hash,file_sha256,read,identity

INPUT='c97ba42c3041f8e9bede761524e27314b9b9eaaed90c9578c7fe5570137b0a6d'

def spec(workers):
    root=cohorts.BASE
    path=cohorts.I/'area_targets.json'
    check(file_sha256(path)==INPUT,'area targets changed')
    targets=read(path)
    d.validate_pool(targets)
    hold=d.make_panel(targets['hold'],'hold')
    dev=d.make_panel(targets['dev'],'dev')
    gates=[d.make_panel(xs,'gate'+str(j+2)) for j,xs in enumerate(targets['gates'])]
    held=sorted({z['case_id'][:-2] for z in hold})
    check(len(held)==20 and len(dev)==120 and [len(g) for g in gates]==[120,120],'pilot limits')
    cases=dict(targets=targets,dev=dev,hold=hold,gates=gates,held=held,protocol=d.PROTOCOL)
    code={k:file_sha256(root/k) for k in ['train_area.py','ops/area_draw.py','ops/inside_area.sh','ops/area.sbatch']}
    if (root/'DRIVER_COMMIT').exists():
        code.update(driver=(root/'DRIVER_COMMIT').read_text().strip(),launch=file_sha256(root/'launch.sha256'))
    digest=hashlib.sha256()
    for name,start in sorted(d.S.items()):
        for k in range(start,start+(20 if name=='hold' else 60)):
            v=density_field(scenario('L2',k,CFG),CFG)[1]
            check(np.isfinite(v).all() and (v>0).all(),'bad L2 density')
            digest.update(np.asarray(v,dtype='<f8').tobytes())
    manifest=dict(name=d.PROTOCOL['method'],variant='balanced',fit_seed=17,rounds=3,test_access=False,
        binding=cohorts.input_identity(),holdout_sha256=content_hash(held),train=[None]*3,probe=[None]*2,
        dev=cohorts.entry("development",dev),gate=[cohorts.entry("admission",x) for x in gates],
        plan=dict(source=balanced.SOURCE,profile='curriculum_pilot',held_scenes=20,
                  roles=sorted(d.ROUTES),inputs=content_hash(cases),code=code,
                  protocol=d.PROTOCOL,density_sha256=digest.hexdigest()))
    meta=identity(17,'balanced',workers,manifest,'uniform')
    check(meta['source']['source_clean'] and meta['test_access'] is False,'upstream changed')
    return meta,cases

def route_meta(master,route):
    check(route in d.ROUTES,'route name')
    meta=deepcopy(master)
    meta['area_pilot']=route
    meta['id']=content_hash([master['id'],route])
    return meta

def stat(rows):
    check(rows and len(rows)==len({z['case_id'] for z in rows}),'panel denominators')
    return dict(n=len(rows),hits=sum(int(r['hit']) for r in rows),mean_G=fmean(r['G'] for r in rows),
                statuses=dict(Counter(r['failure_category'] for r in rows)),
                worker_seconds=math.fsum(r['wall_s'] for r in rows))

def xy(row):
    return row['target_range_km'],row['target_speed_mps']

def score(old,new,gate,targets):
    comp=admission.compare(old,new,gate,rule=runner.adjusted_rule())
    zones=d.neighborhoods(targets['train'],targets['gates'][0] if
        (gate[0]['target']['range_km'],gate[0]['target']['speed_mps'])==d.key_xy(targets['gates'][0][0])
        else targets['gates'][1])
    comp['legacy_accepted']=comp['accepted']
    by_zone={}
    for zone in ('near','far'):
        left=[z for z in old if zones[xy(z)]==zone]
        right=[z for z in new if zones[xy(z)]==zone]
        check(len(left)==len(right)==60,'zones')
        gain=sum(int(z['hit']) for z in right)-sum(int(z['hit']) for z in left)
        by_zone[zone]=dict(parent=stat(left),candidate=stat(right),net=gain)
        if gain < int(zone=='far'):
            comp['reasons'].append('NEAR_REGRESSION' if zone=='near' else 'NO_FAR_GAIN')
    comp['zones']=by_zone
    comp['accepted']=not comp['reasons']
    return comp

def devstats(rows,targets):
    counts=Counter()
    for z in rows:counts[xy(z)]+=int(z['hit'])
    check(len(rows)==120 and len(counts)==30 and set(Counter(map(xy,rows)).values())=={4},'dev four')
    bands={d.key_xy(x):x['band'] for x in targets['dev']}
    zones=d.neighborhoods(targets['train'],targets['dev'])
    return dict(**stat(rows),success_counts_0_to_4=[sum(x==k for x in counts.values()) for k in range(5)],
                bands={k:stat([x for x in rows if bands[xy(x)]==k]) for k in ('core','edge','explore')},
                zones={k:stat([x for x in rows if zones[xy(x)]==k]) for k in ('near','far')})

def paired(left,right):
    check(len(left)==len(right)==120 and all((x['case_id'],xy(x))==(y['case_id'],xy(y))
          for x,y in zip(left,right,strict=True)),'paired development')
    change=np.asarray([[int(y['hit'])-int(x['hit']),y['G']-x['G']] for x,y in zip(left,right)])
    # Every closed block of 5 targets has 10 paired L2 scenarios and 20 rows.
    by_block=change.reshape(6,20,2).mean(1)
    take=np.random.default_rng(2026122217).integers(0,6,(10000,6))
    lohi=np.quantile(by_block[take].mean(axis=1),[.025,.975],axis=0).T.tolist()
    return dict(wide=stat(left),grow=stat(right),only_grow=int((change[:,0]>0).sum()),
                only_wide=int((change[:,0]<0).sum()),delta_hit=float(change[:,0].mean()),
                delta_G=float(change[:,1].mean()),exploratory_ci95_hit=lohi[0],exploratory_ci95_G=lohi[1],
                blocks=6,seed=2026122217)

def compute(root,master,co,verify):
    targets=co['targets'];pool=targets['train']
    def seal(path,data):
        if verify:check(path.is_file(),'missing evidence '+str(path))
        b.save(path,data)
    routes=d.ROUTES
    meta={r:route_meta(master,r) for r in routes}
    agg={r:fitting.Aggregate(True,meta[r],co['held']) for r in routes}
    dirs={r:root/r/'morph' for r in routes}
    chosen={r:[] for r in routes};probe={r:None for r in routes}
    parent={r:None for r in routes};keep={r:None for r in routes}
    generations=[];all_dev={};receipts={};seen=Counter()
    def run(stage,panels):
        q=area_queue.run(root,stage,panels,verify)
        for (r,name),rows in q.items():
            f=dirs[r]/name/'index.json'
            receipts[str(f.relative_to(root).as_posix())]=file_sha256(f)
            seen[r]+=len(rows)
        return q
    for i in range(3):
        n=i+1;batch=f'round_{i:02d}';tasks={};train={}
        for r in routes:
            xs,info=d.select(r,pool,chosen[r],probe[r])
            chosen[r].append(xs)
            rows=d.make_panel(xs,'fit'+str(i))+(co['hold'] if not i else [])
            train[r]=rows
            meta[r]['design']['train'][i]=cohorts.entry('fit',rows)
            seal(dirs[r]/f'task_draw_{i:02d}.json',dict(route=r,experiment=meta[r]['id'],generation=n,
                selection=info,targets=xs,cases=rows,collector=(parent[r] or {}).get('sha256')))
            tasks[r,batch]=(meta[r],LABEL,rows,parent[r])
        collected=run(batch,tasks)
        candidates={}; diag={}; devname=f'development_v{n:02d}'
        gate=co['gates'][i-1] if i else None
        tasks={}
        for r in routes:
            if not verify:b.progress(root,'fit',generation=n,route=r)
            folder=dirs[r];a=agg[r]
            a.add(folder,i,collected[r,batch],train[r],parent[r])
            if verify: check(fitting.model_path(folder,n).is_file(),'missing frozen candidate')
            current,counts=a.fit(folder,n)
            candidates[r]=current
            diag[r]=dict(label_ledger=a.weighting,holdout=fitting.reference_loss(a,current),counts=counts)
            tasks[r,devname]=(meta[r],NET,co['dev'],current)
            if i:
                tasks[r,f'parent_v{n:02d}']=(meta[r],NET,gate,parent[r])
                tasks[r,f'candidate_v{n:02d}']=(meta[r],NET,gate,current)
        result=run(f'eval_v{n:02d}',tasks)
        tasks={};generation={}
        for r in routes:
            oldgen=keep[r]
            comp=score(result[r,f'parent_v{n:02d}'],result[r,f'candidate_v{n:02d}'],gate,targets) if i else None
            keep[r],decision=runner.transition(n,'balanced',oldgen,comp)
            if keep[r]==n:parent[r]=candidates[r]
            dev=result[r,devname]
            all_dev[r,n]=dev
            rec=dict(experiment=meta[r]['id'],route=r,generation=n,prior=oldgen,
                     collected_fit=stat(collected[r,batch][:120]),candidate=candidates[r]['sha256'],
                     retained=keep[r],retained_sha256=parent[r]['sha256'],fit=diag[r],decision=decision,
                     gate=comp,development=devstats(dev,targets))
            seal(dirs[r]/f'generation_{n:02d}.json',rec)
            generation[r]=rec
            if n<3:
                probes=d.make_panel(chosen[r][-1],'probe'+str(n))
                meta[r]['design']['probe'][n-1]=cohorts.entry('probe',probes)
                seal(dirs[r]/f'probe_tasks_{n:02d}.json',probes)
                tasks[r,f'probe_v{n:02d}']=(meta[r],NET,probes,parent[r])
        generation['paired_candidates']=paired(all_dev['wide',n],all_dev['grow',n])
        generation['paired_retained']=paired(all_dev['wide',keep['wide']],all_dev['grow',keep['grow']])
        seal(root/f'paired_{n:02d}.json',generation)
        generations.append(generation)
        if not verify:b.progress(root,'stage_checked',generation=n,hits={r:generation[r]['development']['hits'] for r in routes},retained=keep.copy())
        if tasks:
            found=run(f'probe_v{n:02d}',tasks)
            probe={r:found[r,f'probe_v{n:02d}'] for r in routes}
    check(dict(seen)==dict(wide=1480,grow=1480),'flight count mismatch')
    seal(root/'receipts.json',receipts)
    summary={'experiment':master['id'],'flights':dict(seen),'retained':keep,'generations':generations,
             'test_access':False,'receipts_sha256':content_hash(receipts)}
    seal(root/'summary.json',summary)
    return summary,all_dev
