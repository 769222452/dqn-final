"""Freeze paired two-phase terminal sampling before seeing flight results."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json, hashlib, itertools, math, random, csv

HERE = Path(__file__).resolve().parent
SEED = 20261214
CONFIG = 'configs/v4r_decision_restart_s23.yaml'
COMMIT = 'eb80a4c2300c3b4a03027e4e57617ae98ae38067'
N = 50
W = [0., .2, .4, .6, .8, 1.]
BASELINE = 'F8D_01351'
CL = [round(.02 + .10*i/(N-1), 12) for i in range(N)]
PROTOCOL = dict(schema='paired-reach/v1', source_commit=COMMIT, config=CONFIG,
    config_sha256='6ea7f9bbf57fb2ef97ecca17249a10f956fe22e3a8a59d22810c67defd0e31ae',
    resolved_config_sha256='11002db389fe4dcf5264422d9b05ea0d5a6ade82ff22c6dafe88760b80d8d4f7',
    runtime_sha256='7f4f5945f04bc2ac03908ec93ec3aaede8f2a1797aa0b92fd8d7793aea85ae1b',
    physical_inputs_sha256='89781e2350194faf76cbb74b285810670ea02bc086ae3c0eec331590761e18a9',
    scenario=dict(level='L0',seed=0,dh=0.,dv=0.,k_lift=1.,k_drag=1.),
    scope='Two-phase endpoint scan on the configured V4R plant. No fitting, arrival-target selection or policy scoring.',
    duration_s=1200.,switch_s=600.,cl_levels=CL,w_levels=W,
    candidates=2091,library='F8D2000B',locked_geometry=BASELINE,
    paired_grid=[N,N],flights=5000,cpus=48,workers=44,seed=SEED,
    schedule='One random permutation of 36 two-phase w pairs per interior 6x6 tile. The perimeter receives five full permutations plus a subset of 16. One w pair for each of 2500 CL pairs, paired with geometry lock at the same CL.',
    support='END at 1200s, no failure or violation, 400 committed steps. Keep every other outcome in ledger and outside terminal map.',
    tolerance=dict(range_km=5.,speed_mps=25.),
    display='Actual endpoints and exact union of the original tolerance windows. No interpolation or convex filling.')
def require(value,msg):
    if not value: raise RuntimeError(msg)
def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def fingerprint(obj): return hashlib.sha256(canonical(obj)).hexdigest()
def digest(f):
    with Path(f).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def design():
    rng=random.Random(SEED)
    sched=list(itertools.product(W,repeat=2))
    assignments={}
    for low_i,low_j in itertools.product(range(1,N-1,6),repeat=2):
        grid=itertools.product(range(low_i,low_i+6),range(low_j,low_j+6))
        assignments.update(zip(grid,rng.sample(sched,36)))
    edge=[ij for ij in itertools.product(range(N),repeat=2) if ij not in assignments]
    rng.shuffle(edge)
    a,b=divmod(len(edge),36)
    assignments.update(zip(edge,sched*a+rng.sample(sched,b)))
    rows=[]
    pairs=sorted(assignments)
    rng.shuffle(pairs)
    for i,j in pairs:
        pair_id='p%04d'%(i*N+j)
        for mode in rng.sample(['fixed','morph'],2):
            rows.append(dict(case_id=pair_id+'_'+mode,pair_id=pair_id,mode=mode,
                             ij=[i,j],cl=[CL[i],CL[j]],w=list(assignments[i,j]) if mode=='morph' else [0.,0.]))
    validate(rows)
    return rows
def validate(rows):
    require(len(rows)==N*N*2 and len(set(r['case_id'] for r in rows))==N*N*2,'missing or repeated flight')
    a={r['pair_id']:r for r in rows if r['mode']=='fixed'}
    b={r['pair_id']:r for r in rows if r['mode']=='morph'}
    require(len(a)==2500 and set(a)==set(b),'incomplete pair ledger')
    require(set(tuple(r['cl']) for r in a.values())==set(itertools.product(CL,repeat=2)),'CL grid')
    for k,u in a.items():
        v=b[k]; i,j=u['ij']
        require(u['ij']==v['ij'] and u['cl']==v['cl']==[CL[i],CL[j]] and u['w']==[0.,0.],'pair mismatch')
        require(k=='p%04d'%(i*N+j) and all(r['case_id']==k+'_'+r['mode'] for r in (u,v)),'case id')
    c=Counter(tuple(x['w']) for x in b.values())
    require(set(c)==set(itertools.product(W,repeat=2)) and Counter(c.values())=={69:20,70:16},'schedule balance')
def freeze():
    docs=design()
    for fn,data in [('protocol.json',PROTOCOL),('plans.json',docs)]:
        p=HERE/fn
        by=canonical(data)+b'\n'
        if not p.exists(): p.write_bytes(by)
        require(p.read_bytes()==by,'frozen bytes differ: '+fn)
    with (HERE/'plans.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case_id','pair_id','mode','i','j','CL1','CL2','w1','w2'])
        for p in docs: w.writerow([p['case_id'],p['pair_id'],p['mode'],*p['ij'],*p['cl'],*p['w']])
    print('FROZEN',len(docs),'PLANS',fingerprint(docs),'group counts',dict(Counter(p['mode'] for p in docs)))
def load():
    plans=json.loads((HERE/'plans.json').read_text(encoding='utf-8'))
    validate(plans)
    require(json.loads((HERE/'protocol.json').read_text(encoding='utf8'))==PROTOCOL,'protocol changed')
    require(plans==design(),'plan list changed')
    return plans
if __name__=='__main__': freeze()
