"""Small training-only pilot. Bind every task to G11, its precise machinery and scene."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import gzip
import hashlib
import json
import math
import time
import sys
from collections import Counter

from adaptive17.contract import c, pc, check, ROOT, digest, file_sha256, save
from adaptive17 import flights, return_rollout as roll, return_batch, open_design, curriculum
from audit_pair48.diagnose import read
from audit_pair48.risks import used

BASE = '1e7b3f42339b7374d5bfbcd4512501f877bd399b31ff56850e854d387ef743d4'
FIXED_SEED=17
# New exploratory panel, never the original admission, hold, fresh, extension or final sets.
NEW_OFFSET=79126000
OTHER=['x2y3','x2y4','x2y5','x3y7','x4y7','x5y7','x7y4','x7y5','x7y6',
       'x4y2','x5y2','x6y2','x3y3','x4y5','x5y4','x6y6']
CAP=4


def require():
    check(curriculum.OPEN and curriculum.PILOT and ROOT.name.startswith("frozen17_"),"isolate study")
    check(c.CFG["mission"]["duration_s"]==1200 and pc.CYCLE==48,"unexpected control horizon")


def point(t):
    seed = t['seed']
    name = f'cv17_fit_{seed}_0'
    check(t['case_id']==name and t['level']=='L2','not fit')
    return dict(case_id=name,scenario_id=f'L2_{seed}',target_id=name,split='fit',stream=17,slot=0,
                scenario=c.asdict(c.scenario('L2',seed,c.CFG)),
                target=dict(name=name,range_km=t['target_range_km'],speed_mps=t['target_speed_mps']))


def register(audit,prior):
    require()
    old=read(prior/'paired_check.json.gz')
    pack=read(audit/'audit_576.json.gz')
    check(old['identity']['id']==pack['experiment'] and old['history'][0]['collector']==BASE,'source')
    p=c.read(prior/'diagnostic'/'models'/(BASE+'.json'))
    check(pc.verify_policy(p,cfg=c.CFG)['sha256']==BASE,'initial parent')
    meta=c.read(audit/'crossover'/'manifest.json')
    history=list(meta['cases'].values())
    check({x['scenario']['seed'] for x in history}=={58102069,58102182,58102284,58104224},'history')
    reserve={s['scenario']['seed'] for s in history}
    imported=[s for s in pack['rounds'][0]['samples'] if s['case']['scenario']['seed'] not in reserve]
    extra=[]
    for n,r in enumerate(pack['rounds'][1:]):
        good=[t for t in r['train'] if t['hit'][0] and t['seed'] not in reserve]
        failed=[t for t in r['train'] if not t['hit'][0] and t['seed'] not in reserve]
        ordinary=[t for t in good if used(t)<.6]
        rank=lambda t:digest(['frozen17-v1',t['seed']])
        # Use ONLY retained outcomes to choose fitting points. No candidate response in the ranking.
        picks=sorted(good,key=lambda t:(-used(t),t['seed']))[:3]+sorted(ordinary,key=rank)[:1]+sorted(failed,key=rank)[:2]
        for j,(t,idx) in enumerate(zip(picks,[0,2,0,2,0,2],strict=True)):
            extra.append(dict(case=point(t), index=idx, joint=bool((j//2+n)%2),
                         stratum=['edge','edge','edge','ordinary','miss','miss'][j],
                         expected=[t[k][0] for k in ('hit','G','dD_km','dV_mps')]))
    fresh=[r['case'] for r in open_design._draw(list(OTHER),0,'fit',NEW_OFFSET)]
    seeds=[s['case']['scenario']['seed'] for s in imported+extra]+[s['scenario']['seed'] for s in history+fresh]
    check(len(seeds)==len(set(seeds))==47,'panel leakage')
    check(not {s['scenario']['seed'] for s in fresh}.intersection(
        t['seed'] for r in pack['rounds'] for role in ('train','admission','screen') for t in r[role]),'reused seed')
    control=Path(curriculum.__file__).parent
    source={x.name:file_sha256(x) for x in sorted(control.glob('*.py')) if not x.name.startswith('test')}
    manifest=dict(version='frozen17-v1',source=source,engine_sha=file_sha256(Path(__file__)),
                  config=c.CFG,science=c.PIN,actor=BASE,pilot=pack['experiment'],seed=FIXED_SEED,
                  trials=extra,imported=imported,historical=history,development=fresh,
                  max_new_train=60, label='exploratory only, no final test or admission')
    # Old preflight required bit-identical Linux vs Windows floats and halted
    # before launching any interventions. Only migrate its verified G11 refs.
    oldfile=ROOT/'manifest.json'
    if oldfile.exists():
        prior_engine='26ea05235b5bf20c4811c9f42f487641cfee6767864584ae06951e84e52587c1'
        check(digest(c.read(oldfile))==digest(dict(manifest,engine_sha=prior_engine)),
              'preflight reference mismatch')
    manifest['cross_platform_check']='same hit, absolute differences in G, dD, dV <= 1e-8; local pair exact'
    save(ROOT/'study.json',manifest)
    check(flights.publish_model(p)==BASE,'actor publish')
    return manifest


def validate_ref(s,rec):
    check(rec['actor']==BASE and rec['case']==s['case'] and rec['intervention'] is None,'reference identity')
    row=rec['data']['row']
    check(row['hit']==s['expected'][0] and
          all(math.isclose(row[k],v,abs_tol=1e-8,rel_tol=0)
              for k,v in zip(('G','dD_km','dV_mps'),s['expected'][1:],strict=True)),
          'local G11 drift')


def checked(path,case,iv):
    rec=json.loads(gzip.decompress(path.read_bytes()))
    roll.verify(rec,case,BASE,iv)
    return rec


def simulate(path,case,iv):
    if path.exists():
        r=checked(path,case,iv)
    else:
        r=roll.simulate(case,BASE,iv)
        c.atom(path,gzip.compress(c.encode(r),compresslevel=3,mtime=0))
    return r


def menu(ref,s):
    idx=s['index']
    q=ref['decisions'][idx]
    return list(return_batch.proposals(idx,q['prev'],q['base'],s['joint']))


def work(i,s,slot):
    t=time.monotonic()
    path=ROOT/'paired'/str(i)
    ref=simulate(path/'ref.gz',s['case'],None)
    validate_ref(s,ref)
    if slot is None:
        return [j for j,row in enumerate(menu(ref,s)) if row['skipped'] is None]
    iv=dict(index=s['index'],action=menu(ref,s)[slot]['action'])
    z=simulate(path/f'{slot}.gz',s['case'],iv)
    result=roll.paired(ref,z,s['case'],BASE,iv)
    return round(time.monotonic()-t,2), result['advantage']


def collect(m):
    from concurrent.futures import wait,FIRST_COMPLETED
    pending={}
    with ProcessPoolExecutor(CAP,mp_context=get_context('spawn'),initializer=curriculum.init_worker) as pool:
        for i,s in enumerate(m['trials']):
            pending[pool.submit(work,i,s,None)]=(i,None)
        count=0
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                i,slot=pending.pop(future)
                result=future.result()
                count+=1
                print(time.strftime('%H:%M:%S'),count,i,slot,result,flush=True)
                if slot is None:
                    for j in result:
                        pending[pool.submit(work,i,m['trials'][i],j)]=(i,j)
    print('TRAIN RECEIPTS',count,flush=True)


if __name__=='__main__':
    manifest=register(Path(sys.argv[1]),Path(sys.argv[2]))
    print('REGISTERED',digest(manifest),flush=True)
    if '--collect' in sys.argv:
        collect(manifest)
