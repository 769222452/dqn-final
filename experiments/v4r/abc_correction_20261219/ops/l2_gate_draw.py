"""Freeze independent admission problems before either model is trained."""
import sys, json, csv
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE.parent/'return_study_20261221'))
import run
import numpy as np
from l2support.audit import digest,sha,put,encode,P,HERE,BUILD
from l2support.design import bands,scopes,scalar_compatibility,exclusion
from l2support.review import load_panels

def freeze(out):
    path=out/'panels'
    cases=load_panels(path)
    locked=json.loads((HERE/'SEAL.json').read_bytes())
    with (path/'tasks.csv').open(encoding='utf-8-sig') as src:
        links=list(csv.DictReader(src))
    for row in links:
        for k in ('seed','slot'):row[k]=int(row[k])
        for k in ('D_km','V_mps'):row[k]=float(row[k])
    assert digest(links)==locked['pair_map']
    taken={((int(r['D_km'])-1500)//10,(int(r['V_mps'])-1050)//50) for r in links}
    blocked,seen=exclusion()
    for r in links:
        blocked.add(r['seed'])
        seen.add((r['D_km'],r['V_mps']))
    # Verify original selection evidence by the exact target-link digest before drawing.
    raw=(out/'original/flights.jsonl').read_bytes()
    assert sha(raw)==json.loads((out/'original/done.json').read_bytes())['files']['flights.jsonl']
    entries=[json.loads(line) for line in raw.splitlines()]
    for r in entries:r['subset']=('A','B1','B2')[r['k']//12]
    refs=scopes(entries)
    assert len(refs)==1167 and {r['seed'] for r in refs}==BUILD
    _,masks=bands(refs)
    allow,scalar=scalar_compatibility()
    x,y,seeds,stage=[np.array([r[k] for r in refs]) for k in ('D_km','V_mps','seed','subset')]
    def level(d,v):
        u=abs(x-d);w=abs(y-v)
        hit=(u<=5)&(w<=25)
        if hit.any():
            return 'core' if len(set(seeds[hit]))>=2 and len(set(stage[hit]))==2 else 'edge'
        if ((u<=10)&(w<=50)).any():return 'explore'
    rng=np.random.default_rng(2026122108)
    free=np.ones_like(masks['core'])
    for i,j in taken:free[i*10:i*10+10,j*50:j*50+50]=False
    pools={k:np.argwhere(m&free&allow[None,:]) for k,m in masks.items()}
    gate=[]
    for gen in range(2,31):
        slots=[[],[]]
        for slot in [0,1]:
            for band,n in zip(P['bands'],[240,120,40],strict=True):
                pool=pools[band]
                selected=0
                for _ in range(50000):
                    i,j=pool[rng.integers(len(pool))]
                    d,v=map(float,np.round([1500.5+i,1050.5+j]+rng.uniform(-.49,.49,2),6))
                    if (d,v) in seen or v-25<scalar['lo'] or v+25>scalar['hi'] or level(d,v)!=band:continue
                    seen.add((d,v));slots[slot].append([band,d,v]);selected+=1
                    if selected==n:break
                assert selected==n
            rng.shuffle(slots[slot])
        rows=[]
        for idx,(a,b) in enumerate(zip(*slots,strict=True)):
            seed=44700000+(gen-2)*400+idx
            assert seed not in blocked
            blocked.add(seed)
            rows.append([seed,a,b])
        gate.append(rows)
    payload=dict(design=locked['targets'],source=sha(raw),rng=2026122108,
                 slots=[len(pool) for pool in pools.values()],gate=gate)
    print("Gate SHA",digest(payload),"pools",payload['slots'])
    target=BASE/'inputs'
    put(target/'l2_gates.json',encode(payload))
    for name in ['fit.json','holdout.json','development.json','SEAL.json','tasks.csv']:
        put(target/('l2_'+name),(path/name).read_bytes())
    put(target/'l2_protocol.json',(HERE/'protocol.json').read_bytes())
    print('sealed papers',len(links),len(gate)*800,sha((path/'tasks.csv').read_bytes()))

if __name__=='__main__':
    freeze(Path(sys.argv[1]))
