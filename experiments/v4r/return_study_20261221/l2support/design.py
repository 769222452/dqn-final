"""Selection has access only to the defined 40 historical fields and A+B1."""
from collections import Counter,defaultdict
from dataclasses import asdict
import itertools
import numpy as np
from .audit import (P, S, BUILD, PROBE, CF, MODES, co, scenario, ok, encode, digest, rank, put, write_csv)
from target_rl.dynamics import Atmosphere

ORD=list(P['splits'])
BANDS=P['bands']
D,V=P['half_width']


def box(x,y,d,v,scale=1):
    return abs(x-d)<=scale*D and abs(y-v)<=scale*V


def scopes(rows,scenes=BUILD,subsets=('A','B1')):
    return [r for r in rows if r['seed'] in scenes and r['subset'] in subsets and r['complete']]


def axes(step):
    return [np.arange(lo+step/2,hi,step) for lo,hi in P['window']]


def support(sub,step=1.,scale=1):
    """Clip each flight's success rectangle at the grid boundary. OR before counting fields."""
    x,y=axes(step)
    shapes=(len(x),len(y))
    tally={k:np.zeros(shapes,dtype=np.uint8) for k in (*MODES,'union')}
    parts=defaultdict(list)
    for r in sub:
        ok(r['complete'] and r['status']=='END' and r['mode'] in MODES,'invalid support input')
        parts[r['seed']].append(r)
    for group in parts.values():
        buf={k:np.zeros(shapes,dtype=bool) for k in MODES}
        for r in group:
            d,v=r["D_km"],r["V_mps"]
            buf[r['mode']][x.searchsorted(d-D*scale):x.searchsorted(d+D*scale,'right'),
                           y.searchsorted(v-V*scale):y.searchsorted(v+V*scale,'right')]=True
        for k in MODES:
            tally[k]+=buf[k]
        tally['union']+=buf['fixed']|buf['morph']
    return tally


def bands(witness):
    ok(all(r['seed'] in BUILD and r['subset'] in {'A','B1'} for r in witness),'reserved data in design')
    layers=support(witness)
    aa,bb=(support([r for r in witness if r['subset']==s])['union']>0 for s in ('A','B1'))
    n=layers['union']
    core=(n>=2)&aa&bb
    edge=(n>=1)&~core
    exploration=(n==0)&(support(witness,scale=2)['union']>0)
    return layers,dict(core=core,edge=edge,explore=exploration)


def scalar_compatibility():
    # A common altitude suffices for these four inequalities, not for the whole mission.
    mission=CF["mission"]; lim=mission["limits"]; h=lim["altitude_m"][0]
    sound=Atmosphere(CF['atmosphere']).speed_of_sound(h)
    ok(lim['gamma_rad'][0]<=0<=lim['gamma_rad'][1],'gamma')
    low=max(lim["velocity_mps"][0],sound*mission["mach_support"][0])
    high=min(lim["velocity_mps"][1],sound*mission["mach_support"][1])
    y=axes(1)[1]
    return ((y-V>=low)&(y+V<=high)),dict(altitude=h,sound=sound,lo=low,hi=high)


def exclusion():
    # No outcomes or target scores are read by this function.
    co._inputs()
    blocked,seen,_=co._archive()
    for size in ('full','smoke'):
        for group in co.make(size).values():
            blocked.update(c['scenario']['seed'] for c in group)
            seen.update((c['target']['range_km'],c['target']['speed_mps']) for c in group)
    for s in [*CF["v4r"]["splits"].values(),co.P["test_scenario_range"],*co.paired_design.TRAIN.values(),
              co.paired_design.DEV,(1000000,1200399),*(v for k,v in CF["seeds"].items() if k!="training_runs"),
              (43900000,43969999), (18260400,18260459)]:
        blocked.update(range(s[0],s[1]+1))
    blocked.update(range(140000,140400))
    return blocked,seen


def owner(i,j):
    v=int(rank("block",[int(i),int(j)]),16)%8
    return ORD[0 if v<3 else 1 if v==3 else 2]


def draw_cells(mask,rng,n,role,seen):
    bins=defaultdict(list)
    for i,j in np.argwhere(mask):
        i,j=int(i),int(j)
        cell=i//10,j//50
        if owner(*cell)==role and (1500.5+i,1050.5+j) not in seen:
            bins[cell].append((i,j))
    count=sum(map(len,bins.values()))
    ok(count>=n,f'insufficient candidate cells: {role}, {n}, {count}')
    for group in bins.values():
        rng.shuffle(group)
    selected=[]
    while len(selected)<n:
        keys=[k for k,v in bins.items() if v]
        rng.shuffle(keys)
        for k in keys:
            selected.append(bins[k].pop())
            if len(selected)==n: break
    return selected,len(bins),count


def direct(witness,x,y,scale=1):
    return [r for r in witness if box(x,y,r["D_km"],r["V_mps"],scale)]


def counts(rs):
    return {key:len({r["seed"] for r in rs if key=="union" or r["mode"]==key})
            for key in (*MODES,"union")}


def assign(selected,role,seed0,blocked):
    ok(len(selected)%5==0,'cross groups')
    cases=[];links=[]
    for j in range(0,len(selected),5):
        group=selected[j:j+5]
        # Orient K5 as a regular tournament to make both command slots equally frequent.
        for i in range(5):
            for s in (1,2):
                sid=seed0+len(cases)//2
                ok(sid not in blocked,'overlapping scenario')
                blocked.add(sid)
                for slot,t in enumerate((group[i],group[(i+s)%5])):
                    cid=f'l2d17_{role}_{sid}_{slot}'
                    cases.append(dict(case_id=cid,scenario_id=f'L2_{sid}',target_id=cid,
                        scenario=asdict(scenario("L2",sid,CF)),
                        target=dict(name=cid,range_km=t["D_km"],speed_mps=t["V_mps"]),
                        split=role,stream=17,slot=slot))
                    links.append(dict(case_id=cid,split=role,block=t['block'],target_id=t['target_id'],
                                seed=sid,slot=slot,D_km=t['D_km'],V_mps=t['V_mps'],band=t['band']))
    co.audit.validate_manifest(cases,['fixed','morph'])
    return cases,links


def select(witness):
    layers,masks=bands(witness)
    allowed,threshold=scalar_compatibility()
    blocked,seen=exclusion()
    targets=[];links=[];metadata=[];cases={};cross=[]
    for idx,(role,(start,n)) in enumerate(P['splits'].items()):
        rng=np.random.default_rng([P['draw_salt'],idx])
        pending=[]
        for band,q in zip(BANDS,P['quotas'],strict=True):
            sample,blocks,count=draw_cells(masks[band]&allowed[None,:],rng,n*q//10,role,seen)
            metadata.append(dict(split=role,band=band,blocks=blocks,available_cells=count,
                                 selected=len(sample),domain_cells=int(masks[band].sum())))
            pending.extend((i,j,band) for i,j in sample)
        rng.shuffle(pending)
        group=[]
        for idx0,(i,j,band) in enumerate(pending):
            x,y=1500.5+i,1050.5+j
            ok((x,y) not in seen,'target repetition')
            seen.add((x,y))
            tid=f'l2d_{role}_{idx0:03d}'
            recs=direct(witness,x,y)
            c=counts(recs)
            ok(c=={k:int(m[i,j]) for k,m in layers.items()},'grid differs from direct count')
            context=recs if recs else direct(witness,x,y,2)
            ok(context and band==('explore' if c['union']==0 else
                'core' if c['union']>=2 and len({u['subset'] for u in recs})==2 else 'edge'), 'wrong evidence layer')
            for r in context:
                cross.append(dict(target_id=tid,reference_id=r['case_id'],seed=r['seed'],mode=r['mode'],
                     stage=r['subset'],in_tolerance=bool(recs),dD_km=r['D_km']-x,dV_mps=r['V_mps']-y))
            group.append(dict(target_id=tid,split=role,block=f'{role}_{idx0//5:02d}',band=band,
                   D_km=x,V_mps=y,cell_D=i//10,cell_V=j//50,**c))
        pairs,annotations=assign(group,role,start,blocked)
        targets.extend(group);cases[role]=pairs;links.extend(annotations)
    return cases,targets,links,cross,layers,metadata,threshold


def validate(cases,targets,links):
    ok(set(cases)==set(ORD) and len(targets)==len({t['target_id'] for t in targets})==
       len({(t['D_km'],t['V_mps']) for t in targets})==400,'target uniqueness')
    ok(len(links)==len({z["case_id"] for z in links})==1600 and
       len({z['seed'] for z in links})==800,'scene count')
    labels={t["target_id"]:t for t in targets}
    index={z['case_id']:z for z in links}
    def point(z):
        return index[z['case_id']]['target_id']
    for role,(start,n) in P['splits'].items():
        rows=cases[role]
        co.audit.validate_manifest(rows,['fixed','morph'])
        ok(len(rows)==n*4 and {r['scenario']['seed'] for r in rows}==set(range(start,start+2*n)),'scene list')
        ok(Counter(labels[point(z)]['band'] for z in rows)==
           {b:q*n*4//10 for b,q in zip(BANDS,P["quotas"])},'quota')
        ok(all(k==2 for k in Counter((point(z),z['slot']) for z in rows).values()),'slot balance')
        for z in rows:
            t=labels[point(z)]
            ok(role==t['split']==owner(t['cell_D'],t['cell_V']) and
               z['target']==dict(name=z['case_id'],range_km=t["D_km"],speed_mps=t['V_mps']) and
               z['scenario']==asdict(scenario('L2',z['scenario']['seed'],CF)) and
               index[z['case_id']]['target_id']==t['target_id'],'binding')
        groups=defaultdict(set)
        for a,b in zip(rows[0::2],rows[1::2],strict=True):
            x,y=point(a),point(b)
            ok(x!=y and labels[x]["block"]==labels[y]["block"] and a["scenario"]==b["scenario"],'cross')
            groups[labels[x]["block"]].add(tuple(sorted((x,y))))
        ok(len(groups)==n//5 and all(len(g)==10 for g in groups.values()),'pair coverage')


def seal(witness,out):
    cases,targets,links,cross,layers,frame,threshold=select(witness)
    validate(cases,targets,links)
    folder=out/'panels'
    for role,values in cases.items():
        put(folder/(role+'.json'),encode(values))
    put(folder/'train.json',encode(cases['fit']+cases['holdout']))
    write_csv(folder/'targets.csv',targets)
    write_csv(folder/'tasks.csv',links)
    write_csv(folder/'reference_links.csv',cross)
    write_csv(folder/'frame.csv',frame)
    result=dict(policy='none',protocol=digest(P),threshold=threshold,library=P['physical'],
        fit_fields=sorted(BUILD),reserved_fields=sorted(PROBE),
        panels={role:digest(rows) for role,rows in cases.items()},targets=digest(targets),
        pair_map=digest(links),evidence=digest(cross),frame=frame)
    put(folder/'SEAL.json',encode(result))
    return targets,layers,result
