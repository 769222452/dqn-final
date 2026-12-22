"""L2 target curriculum. Only training-probe outcomes can change target choice."""
from collections import Counter
from dataclasses import asdict
import hashlib
from target_rl.scenario import scenario
from . import paired_evidence
from .contract import CFG, check, content_hash, teacher_model

ROUTES = ("wide", "grow")
S = {"fit0":45220000,"fit1":45220100,"fit2":45220200,
     "hold":45220300,"dev":45220400,"gate2":45220500,"gate3":45220600,
     "probe1":45220700,"probe2":45220800}
PROTOCOL = dict(method="L2-DAgger-area-v1",seed=17,rounds=3,
                routes=list(ROUTES),scenario_start=S,training_draw="K5_four_repeats",
                bootstrap_core="30 high-support targets around densest observed core",
                subsequent={"replay":12,"adjacent":15,"exploration":3},
                decision="legacy adjusted gate + no near regression + positive far net",
                no_final_test=True,fit="aggregate refit with accepted student collector",
                normalization="fit fold only",training_seed=20261222,
                diagnostic="4/4 means observed four successes, no guarantee")

def rank(stage, x):
    return hashlib.sha256(("20261222|"+stage+"|"+x['key']).encode()).digest()

def dist(x,y):
    # Equal displacements in units of the original task tolerance.
    return ((x['D']-y['D'])/5)**2+((x['V']-y['V'])/25)**2

def ordered(xs,stage):
    return sorted(xs,key=lambda z:rank(stage,z))

def initial(pool):
    good=[x for x in pool if x['band']=='core' and x['support']>=3 and x['V']>=1100]
    check(len(good)>=30,'insufficient jointly witnessed targets')
    center=min(good,key=lambda x:(sorted(dist(x,y) for y in good)[29],-x['support'],rank('center',x)))
    return sorted(good,key=lambda x:(dist(x,center),-x['support'],rank('near',x)))[:30]

def stratified(xs,counts,stage):
    out=[]
    for band,n in zip(('core','edge','explore'),counts,strict=True):
        band_rows=ordered([x for x in xs if x['band']==band],stage+band)
        check(len(band_rows)>=n,"short stratum "+band)
        out+=band_rows[:n]
    return out

def key_xy(r):
    return (r['D'],r['V'])

def split_rows(plan):
    return [plan['train'],plan['hold'],plan['dev'],*plan['gates']]

def validate_pool(plan):
    check(len(plan['gates'])==2,'two one-use gates')
    seen=set(); ids=set(); blocks=set()
    for xs,n in zip(split_rows(plan),(150,10,30,120,120),strict=True):
        check(len(xs)==n and Counter(x['band'] for x in xs)==
              {'core':n*6//10,'edge':n*3//10,'explore':n//10},'counts')
        own=set()
        for x in xs:
            d,v=key_xy(x)
            check(1500<=d<=2700 and 1057.744<=v<=1850 and (d,v) not in seen
                  and x['key'] not in ids and (x['support']==0)==(x['band']=='explore')
                  and x['support']>=0,'target invalid or repeated')
            seen.add((d,v));ids.add(x['key'])
            own.add((int((d-1500)//10),int((v-1050)//50)))
        check(not blocks&own,'cross-split spatial block');blocks.update(own)
    initial(plan['train'])
    check(len(S)==9 and len({x+i for x in S.values() for i in range(60)})==540,'split collision')
    teacher_seeds={int(k.rsplit('_',2)[1]) for k in teacher_model()['fit_cases']}
    check(not teacher_seeds.intersection(x+i for x in S.values() for i in range(60)),'teacher overlap')

def crossed(rows,tag):
    # A complete pair graph per five targets. Two slots per L2 field.
    check(len(rows)%5==0,'partial block')
    v=ordered(rows,tag)
    return [(v[j+i],v[j+(i+k)%5]) for j in range(0,len(v),5)
            for i in range(5) for k in (1,2)]

def make_panel(rows,tag,*,first_seed=None):
    gate=tag.startswith('gate')
    pairs=list(zip(rows[::2],rows[1::2],strict=True)) if gate else crossed(rows,tag)
    out=[]
    for j,pair in enumerate(pairs):
        seed=(S[tag] if first_seed is None else first_seed)+j
        sc=asdict(scenario('L2',seed,CFG))
        for slot,x in enumerate(pair):
            key=f"area17_{tag}_{seed}_{slot}"
            out.append(dict(case_id=key,scenario_id=f"L2_{seed}",target_id=key,scenario=sc.copy(),
                            target=dict(name=key,range_km=x['D'],speed_mps=x['V']),split=tag,stream=17,slot=slot))
    paired_evidence.validate_manifest(out,['student'])
    check(len(rows)==len(set(map(key_xy,rows))) and
          set(Counter((x['target']['range_km'],x['target']['speed_mps']) for x in out).values())
          =={1 if gate else 4},'replication')
    return out

def probe_hits(chosen,rows):
    by_xy={key_xy(x):x['key'] for x in chosen}
    got=Counter(); hits=Counter()
    check(len(rows)==len({r['case_id'] for r in rows})==4*len(chosen),'probe denominator')
    for r in rows:
        k=by_xy[r['target_range_km'],r['target_speed_mps']]
        got[k]+=1
        hits[k]+=int(r['hit'])
    check(set(got.values())=={4} and set(got)==set(by_xy.values()),'wrong probe')
    return dict(hits)

def select(route,pool,history,probe=None):
    i=len(history)
    check(i in range(3) and route in ROUTES,'unknown route or round')
    used={x['key'] for stage in history for x in stage}
    fresh=[x for x in pool if x['key'] not in used]
    stage=route+str(i)
    evidence={}
    if not i:
        check(probe is None,'unexpected probe')
        picked=initial(pool) if route=='grow' else stratified(pool,(18,9,3),stage)
        parts={'initial':picked}
    else:
        old=history[-1]
        hits=probe_hits(old,probe)
        evidence={'previous_probe':hits,'probe_digest':content_hash(probe)}
        if route=='wide':
            # Uses no outputs to select tasks. Same number of revisits and new coordinates.
            parts={'replay':stratified(old,(7,4,1),stage+'r'),
                   'new':stratified(fresh,(11,5,2),stage+'n')}
        else:
            anchors=sorted([x for x in old if hits[x['key']]>0],
                           key=lambda x:(abs(hits[x['key']]-2),rank(stage+'a',x)))
            check(anchors,'no successful training anchor: stop expansion')
            # Revisit the original easy subset even if a later frontier moves away.
            core=ordered(history[0],stage+'base')[:6]
            seen={x['key'] for x in core}
            replay=core+sorted([r for r in old if r['key'] not in seen],
                key=lambda x:(-hits[x['key']],rank(stage+'keep',x)))[:6]
            nearby=[x for x in fresh if x['band']!='explore']
            front=[];dirs=[]
            for j in range(15):
                center=anchors[j%len(anchors)]
                x=min(nearby,key=lambda y:(dist(center,y),-y['support'],rank(stage+'f',y)))
                nearby.remove(x);front.append(x)
                dirs.append([center['key'],x['key'],dist(center,x)**.5])
            far=ordered([x for x in fresh if x['band']=='explore'],stage+'outside')[:3]
            parts={'replay':replay,'frontier':front,'explore':far}
            evidence['anchor_distances']=dirs
        picked=[x for xs in parts.values() for x in xs]
    check(len(picked)==len(set(map(key_xy,picked)))==30 and
          sum(x['key'] in used for x in picked)==(12 if i else 0),'selection count')
    return picked,dict(parts={k:[x['key'] for x in g] for k,g in parts.items()},**evidence)

def neighborhoods(pool,rows):
    start=initial(pool)
    ordered_rows=sorted(rows,key=lambda x:(min(dist(x,y) for y in start),rank('zone',x)))
    return {key_xy(x):('near' if j<len(rows)//2 else 'far') for j,x in enumerate(ordered_rows)}
