"""Retrospective validation only. No policy calls or changes to frozen panels."""
from collections import Counter
import csv, json, math
from io import BytesIO
from pathlib import Path
import numpy as np
from .audit import (S,BUILD,PROBE,MODES,ok,put,encode,write_csv,P,HERE,digest,sha,co)
from .design import axes,scopes,support,BANDS,ORD,box,counts,direct


def area(rs):
    """Continuous area of the union of original-tolerance rectangles, clipped to B."""
    events=[]
    for i,r in enumerate(rs):
        d,v=r['D_km'],r['V_mps']
        a,b=max(1500.,d-5),min(2700.,d+5)
        lo,hi=max(1050.,v-25),min(1850.,v+25)
        if a<b and lo<hi:
            events.extend(((a,1,i,lo,hi),(b,-1,i,lo,hi)))
    active={}
    prev=1500.
    total=0.
    for d,op,i,y,z in sorted(events):
        if prev!=d:
            end=1050.
            for lo,hi in sorted(active.values()):
                total+=(d-prev)*max(0.,hi-max(end,lo))
                end=max(end,hi)
            prev=d
        if op==1: active[i]=y,z
        else: del active[i]
    return total


def regions(rs):
    a,b=[area([r for r in rs if r['mode']==k]) for k in MODES]
    c=area(rs)
    return dict(fixed=a,morph=b,union=c,both=a+b-c,fixed_only=c-b,morph_only=c-a)


def data_by_mode(rows, out):
    table=[]; strata=[]
    for s in sorted(S):
        rr=[r for r in rows if r["seed"]==s]
        reg=regions([r for r in rr if r['complete']])
        table.append(dict(seed=s,**reg,delta=reg['morph']-reg['fixed']))
    write_csv(out/'areas_by_scene.csv',table)
    for phase in ['all','A','B1','B2']:
        for mode in MODES:
            part=[r for r in rows if r['mode']==mode and (phase=='all' or r['subset']==phase)]
            cs=Counter(r['status'] for r in part)
            strata.append(dict(reference=phase,mode=mode,n=len(part),**{k:cs[k] for k in
                ('END','CERTIFICATION_REJECTED','PHYSICAL_CONSTRAINT_VIOLATION','AERODYNAMIC_MODEL_DOMAIN_EXIT','EXECUTION_REJECTED')}))
    write_csv(out/'attempts.csv',strata)
    rand=np.random.default_rng(P["bootstrap_seed"])
    b=rand.integers(0,len(S),size=(P["bootstrap"],len(S)))
    stats={}
    for k in ['fixed','morph','union','both','fixed_only','morph_only','delta']:
        a=np.array([r[k] for r in table])
        stats[k]=dict(mean=float(a.mean()),ci95=np.percentile(a[b].mean(axis=1),[2.5,97.5]).tolist())
    return stats


def match_matrix(witness,targets,scenes):
    fields=sorted(scenes)
    xy=np.array([[r["D_km"],r["V_mps"]] for r in targets])
    hits={k:np.zeros((len(targets),len(fields)),dtype=bool) for k in MODES}
    for r in witness:
        ok(r["seed"] in scenes and r["complete"],"invalid probe")
        hit=(abs(xy[:,0]-r["D_km"])<=5)&(abs(xy[:,1]-r["V_mps"])<=25)
        hits[r["mode"]][:,fields.index(r["seed"])] |= hit
    hits['union']=hits['fixed']|hits['morph']
    return hits


def summarize_test(name,targets,hit,scenes,out,by=['all']):
    ordered=sorted(scenes)
    v=[]
    for i,t in enumerate(targets):
        row=dict(target_id=t["target_id"],split=t["split"],band=t["band"],D_km=t["D_km"],V_mps=t["V_mps"])
        for k,a in hit.items():
            row[k]=int(a[i].sum())
            row[k+"_fields"]=" ".join(str(s) for s,m in zip(ordered,a[i]) if m)
        v.append(row)
    write_csv(out/('matches_'+name+'.csv'),v)
    stats=[]
    for role in by:
        for band in [*BANDS,'all']:
            idx=[i for i,t in enumerate(targets) if (role=='all' or role==t['split']) and (band=='all' or band==t['band'])]
            if not idx: continue
            f,m,u=[hit[k][idx] for k in (*MODES,'union')]
            n=len(idx)
            anyf,anym=f.any(1),m.any(1)
            stats.append(dict(probe=name,split=role,band=band,targets=n,fields=len(scenes),
                replicated=int(u.any(1).sum()),fraction=float(u.any(1).mean()),
                replicated_twice=int((u.sum(1)>=2).sum()),both=int((anyf&anym).sum()),
                fixed_only=int((anyf&~anym).sum()),morph_only=int((anym&~anyf).sum()),neither=int((~anyf&~anym).sum()),
                same_field_both=int((m&f).any(1).sum()),avg_fields=float(u.sum(1).mean()),
                paired_field_fraction=float(u.mean()),field_fixed=float(f.mean()),field_morph=float(m.mean())))
    return stats


def review(rows,targets,design,out):
    from .figures import draw
    sealed=json.loads((out/'panels/SEAL.json').read_bytes())
    ok(sealed==json.loads((HERE/'SEAL.json').read_bytes()) and digest(targets)==sealed['targets'],'not frozen')
    allrs=scopes(rows,S,('A','B1','B2'))
    full=support(allrs)
    measure={}
    grids=[]
    for role,sub in [('design',scopes(rows)),('all',allrs)]:
        measure[role]=regions(sub)
        for step in [2.,1.,.5]:
            layer=support(sub,step)
            for k,a in layer.items():
                ar=float((a>0).sum()*step*step)
                grids.append(dict(population=role,step=step,mode=k,witnessed_area=ar,
                    exact_area=measure[role][k],relative_raster_error=ar/measure[role][k]-1,
                    at_least_two=float((a>=2).sum()*step*step),at_least_five=float((a>=5).sum()*step*step)))
    write_csv(out/'resolution.csv',grids)
    ar=data_by_mode(rows,out)
    buf=BytesIO()
    np.savez_compressed(buf,**dict(zip(['range_km','speed_mps'],axes(1))),
        **{role+'_'+k:z for role,g in [('design',design),('all',full)] for k,z in g.items()})
    put(out/'support_grids.npz',buf.getvalue())
    draw(out,full,design,targets)
    probes=[('reference',BUILD,('A','B1')),('reserved20',PROBE,('A','B1')),
            ('other_plans40',BUILD,('B2',)),('joint20',PROBE,('B2',))]
    checks=[]
    for name,fields,subsets in probes:
        hit=match_matrix(scopes(rows,fields,subsets),targets,fields)
        if name=='reference':
            ok(all(t[k]==int(hit[k][i].sum()) for i,t in enumerate(targets) for k in hit),'different matches')
        checks+=summarize_test(name,targets,hit,fields,out,['all']+ORD)
    # Original public development manifest is a contextual check, not an additional test set.
    old=json.loads((co.historical.I/'legacy_dev.json').read_bytes())
    prev=[dict(target_id=r["case_id"],split="legacy",band="historic",D_km=r['target']['range_km'],
               V_mps=r['target']['speed_mps']) for r in old]
    for key,fields,subsets in probes[1:]:
        hits=match_matrix(scopes(rows,fields,subsets),prev,fields)
        checks+=summarize_test('legacy_'+key,prev,hits,fields,out)
    write_csv(out/'replication.csv',checks)
    warnings=[]
    for r in ['all',*ORD]:
        f=[next(z['fraction'] for z in checks if z['probe']=='reserved20' and z['split']==r and z['band']==k) for k in BANDS]
        if not (f[0]>=.5 and f[0]>=f[1]>=f[2]): warnings.append(r)
    adjacency=[]
    for i,k in enumerate(ORD):
        for j in ORD[i+1:]:
            a,b=[np.array([[z['D_km'],z['V_mps']] for z in targets if z['split']==role]) for role in (k,j)]
            delta=np.abs(a[:,None,:]-b[None,:,:])
            adjacency.append(dict(first=k,second=j,identical=int(np.all(delta==0,axis=2).sum()),
                tolerance_boxes_intersect=int(np.all(delta<=[10,50],axis=2).sum()),
                within_tolerance=int(np.all(delta<=[5,25],axis=2).sum()),all_pairs=len(a)*len(b)))
    report=dict(exact_area=measure,per_field=ar,task_adjacency=adjacency,
                screens_failed=warnings,retrospective=True,performance_estimated=False)
    put(out/'review.json',encode(report))
    return report,checks


def load_panels(folder):
    """Read only the three disjoint manifests. Reject altered or recombined rows."""
    from return_study.records import unpack
    folder=Path(folder)
    expected=json.loads((HERE/'SEAL.json').read_bytes())
    ok(unpack((folder/'SEAL.json').read_bytes())==expected and digest(P)==expected['protocol'],
       'different protocol or panel seal')
    cases={}
    for role in ORD:
        value=unpack((folder/(role+'.json')).read_bytes())
        ok(digest(value)==expected['panels'][role], 'different manifest '+role)
        co.audit.validate_manifest(value,['fixed','morph'])
        cases[role]=value
    ok(unpack((folder/'train.json').read_bytes())==cases['fit']+cases['holdout'],'training split mismatch')
    return cases


def supplemental(rows, targets, out):
    """After sealing, isolate reference-budget effects and stress the reserve near the floors."""
    def reserve(r):
        return r['Mach_min']>=3.5005 and r['h_m_min']>=20012.
    tab=[]
    for group in [('A',),('B1',),('B2',),('A','B1')]:
        subset=scopes(rows,PROBE,group)
        for flag in [False,True]:
            ref=[r for r in subset if not flag or reserve(r)]
            matrix=match_matrix(ref,targets,PROBE)
            for band in ['all',*BANDS]:
                idx=[i for i,t in enumerate(targets) if band=='all' or t['band']==band]
                x=matrix['union'][idx]
                tab.append(dict(reference='+'.join(group),posthoc_reserve=flag,band=band,
                    fields=len(PROBE),plans_per_mode=12*len(group),records=24*len(group)*len(PROBE),
                    valid=len(subset),kept=len(ref),targets=len(idx),at_least_one=int(x.any(1).sum()),
                    at_least_two=int((x.sum(1)>=2).sum()),combinations=x.size,covered=int(x.sum())))
    write_csv(out/'same_budget.csv',tab)
    # Pair all combinations of two schedule batches, so budget stays at 24 in each arm.
    old=json.loads((co.historical.I/'legacy_dev.json').read_bytes())
    panels={'new_all':targets,'new_development':[r for r in targets if r['split']=='development'],
            'legacy_development':[dict(D_km=r['target']['range_km'],V_mps=r['target']['speed_mps']) for r in old]}
    comparisons=[]
    for sub in [('A','B1'),('A','B2'),('B1','B2'),('A',),('B1',),('B2',)]:
        part=scopes(rows,PROBE,sub)
        for panel,items in panels.items():
            z=match_matrix(part,items,PROBE)['union']
            comparisons.append(dict(panel=panel,reference='+'.join(sub),per_mode=12*len(sub),
                fields=len(PROBE),targets=len(items),replicated=int(z.any(1).sum()),
                combinations=z.size,covered=int(z.sum()),fraction=float(z.mean())))
    write_csv(out/'plan_comparison.csv',comparisons)
    # This table INCLUDES the design evidence. Never treat it as an independent result.
    all_hits=match_matrix(scopes(rows,S,('A','B1','B2')),targets,S)
    describe=summarize_test('descriptive60',targets,all_hits,S,out,['all',*ORD])
    write_csv(out/'descriptive60.csv',describe)
    paired=Counter()
    for seed in S:
        bycase={(r['k'],r['mode']):r for r in rows if r['seed']==seed}
        for k in range(36):
            f,m=(bycase[k,mode]['complete'] for mode in MODES)
            paired['both' if f and m else 'fixed_only' if f else 'morph_only' if m else 'neither']+=1
    good=[r for r in rows if r['complete']]
    diag=dict(completion_pairs=dict(paired),reserve_excluded=dict(Counter(
        r['mode'] for r in good if not reserve(r))),full_support_after_reserve=regions([r for r in good if reserve(r)]),
        target_span={key:[min(z[key] for z in targets),max(z[key] for z in targets)] for key in ('D_km','V_mps')})
    put(out/'sensitivity.json',encode(diag))
