"""Elitist joint policy search, full return only. A generation is evaluated on the entire fixed 120-case fit panel."""
from .policy import *
from math import fsum
from statistics import mean
SPEC=dict(seed=17,generations=4,children=4,panel='fit',min_cases=5,hold_after_freeze=True,
          cuts=list(CUTS),scale=[1.,.70,.50,.34],stages=[0,48,432,816],tier_times=[0,384],
          training='state-conditioned (1+4) evolution with antithetic output-layer bias mutation and legal tier moves',
          objective='highest mean original G by initial context, incumbent wins ties, no fewer hits and no new early failures or violations',
          decoding='actual previous plan, unchanged delta and cap, lower tier on ties, unchanged on unattainable moves',
          test=False,ablation='same frozen backbone; open or feedback residual removed after freeze',
          acceptance='strict paired hit and mean G gain on hold and dev with no new failures or physical violations')
def proposals(current,generation):
    check(generation in range(1,5),'round')
    rng=np.random.default_rng([17,619,generation])
    gain=SPEC['scale'][generation-1]
    # Offsets act on logits of each output layer. No change in normalizers, hidden layers, or physical inputs.
    scale=np.array([[.32,.16,.12,0.,.105,.09],[.095,.050,.04,.08,.042,.032],
                    [0.,.115,.055,0.,.085,.048],[0.,0.,.125,0.,0.,.11]])
    moves=[(-1,0),(1,0),(0,-1),(0,1)]
    children=[[None]*NG for _ in range(4)]
    for h,e in enumerate(current):
        pair=rng.standard_normal((2,4,6))*scale*gain
        for j in range(4):
            v=np.asarray(e['bias'])+pair[j//2]*(1 if j%2==0 else -1)
            v=np.clip(v,-2,2)
            if generation==1:
                s,m=moves[j]
                if h==0 and s<0:s,m=0,0
                if j==0:v[0,0]=.46
                if j==1:v[0,0]=-.36
            elif generation==2:
                s,m=[(-1,1),(-1,-1),(1,-1),(0,0)][j]
                if h==0 and s<0:s=0
            elif j<2:
                s,m=e['moves']
            elif generation==3:
                s,m=(-1 if j==2 and h else 0),0
            else:
                s,m=e['moves'][0],(-1 if j==2 else 1)
            children[j][h]=dict(bias=v.tolist(),moves=[s,m])
    for child in children:validate_experts(child)
    return {f'g{generation:02}c{j+1}':a for j,a in enumerate(children)}
def score(rows,keys):
    n=len(keys)
    return dict(n=n,hits=sum(rows[k]['hit']for k in keys),G=fsum(rows[k]['G']for k in keys)/n if n else 0.,
                fail=[k for k in keys if rows[k]['failed']],violations=[k for k in keys if rows[k]['physical']],
                changed0=sum(rows[k]['changed0']for k in keys),changed408=sum(rows[k]['changed408']for k in keys))
def evolve(pop,reports,parents,candidates):
    keys=ids('fit')
    check(set(candidates)==set(reports)-set(pop) and set(pop)<=set(reports),'roles')
    for x in reports.values():
        check(set(x)==set(keys) and all(x[k]['context']==reports['base'][k]['context'] for k in keys),'training partition')
    choices=[];audit_rows=[]
    for j,inc in enumerate(parents):
        ks=[k for k in keys if reports['base'][k]['context']==j]
        scores={m:score(reports[m],ks)for m in [inc]+sorted(candidates)}
        keep=inc;ref=scores[inc]
        for m,s in scores.items():
            if len(ks)<SPEC['min_cases']:continue
            if set(s['fail'])-set(ref['fail']) or set(s['violations'])-set(ref['violations']) or s['hits']<ref['hits']:continue
            if s['G']>scores[keep]['G']+1e-12:keep=m
        choices.append(keep)
        audit_rows.append(dict(bucket=j,old=inc,selected=keep,scores=scores))
    merged={**pop,**candidates}
    fitted={k:reports[choices[reports['base'][k]['context']]][k]for k in keys}
    return choices,[merged[m][j]for j,m in enumerate(choices)],dict(contexts=audit_rows,fit=score(fitted,keys))
def ablate(experts,opening):
    result=copy.deepcopy(experts)
    for e in result:
        for j in range(4):
            if (j==0)!=opening:e['bias'][j]=[0.]*6
        e['moves'][int(opening)]=0
    return result
def summary(k,d,h):
    r=d['row']
    return dict(seed=k,context=d['context'],hit=r['hit'],G=r['G'],failed=r['failed'],physical=r['physical_violation'],
                category=r['failure_category'],seconds=r['wall_s'],dd=r['dD_km'],dv=r['dV_mps'],sha256=h,
                changed0=d['trace'][0][-1]=='changed',changed408=len(d['requests'])>34 and d['trace'][8][-1]=='changed')
