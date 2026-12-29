"""P-only diagnostic. Same-platform full student continuation after one teacher decision."""
import os,sys,gzip,json,hashlib,time,argparse,csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from multiprocessing import get_context
from functools import lru_cache
D=Path(__file__).resolve().parent
B=D.parent
sys.path.insert(0,str(B))
import retained as lock
from retained import check,sha
MATCH=B.parents[3]/'curriculum_ops/paired_open_maps_20261226/matched48'
ARMS={'I':None,'Q1':1,'Q12':12,'Q17':17}
def enc(o):
    return json.dumps(o,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def read(p):
    return json.loads(p.read_bytes())
def save(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        check(p.read_bytes()==b,'conflicting artifact '+str(p))
        return
    q=p.with_suffix('.'+str(os.getpid())+'.part')
    q.write_bytes(b)
    q.replace(p)
def design():
    profile=lock.verify_profile()
    inputs={'selector32/cases32.csv':'370f923b7c606330c9b005b8f7107b3066a86917cb84c8a260335db60c21179e',
            'reward30/trajectories.csv':'51ade6dd0f879f2cc579eb4ddd08804a1785b6f68ceaf1e18a59f41a1d371210'}
    def rows(key):
        b=(MATCH/key).read_bytes()
        check(sha(b)==inputs[key],key)
        return list(csv.DictReader(b.decode('utf-8-sig').splitlines()))
    src={x['seed']:x for x in read(B/'evidence/pre32.json')['cases']}
    train={x['seed']:x for x in read(B/'design.json')['train']}
    old=[r for r in rows('reward30/trajectories.csv') if r['panel']=='learn' and r['method']=='I' and float(r['dD'])>5]
    p=[r for r in rows('selector32/cases32.csv') if r['panel']!='debug4' and r['arm']=='P']
    edge=[r for r in p if int(r['hit']) and max(abs(float(r['dD']))/5,abs(float(r['dV']))/25)>=.8]
    long=[r for r in p if float(r['dD'])>5]
    short=sorted([r for r in p if float(r['dD'])< -5],key=lambda r:-float(r['dD']))
    core=[r for r in p if r['panel']=='center32' and int(r['hit']) and r not in edge]
    check([len(a) for a in (old,p,edge,long,short)]==[12,120,8,1,24],'population')
    tasks=[]
    for group,subset,lookup in [('old_long',old,train),('P_edge',edge,src),('P_long',long,src),
                                ('P_short',[short[k] for k in [0,1,4,11,23]],src),('P_core',core[:2],src)]:
        for r in subset:
            x=lookup[r['seed']]
            check(x['split']=='fit' and x['tile']==r['tile'],'task')
            tasks.append(dict(source=group,x=x))
    check(len(set(o['x']['seed'] for o in tasks))==len(tasks)==28,'overlap')
    # Interleave source strata without observing any intervention outcomes.
    tasks=[tasks[j] for j in (0,12,20,21,26,1,13,22,2,14,3,15,4,16,23,5,17,6,18,24,7,19,8,25,9,27,10,11)]
    return dict(tasks=tasks,inputs=inputs,clocks=ARMS,arm='P',profile=lock.LOCK,opening=profile['opening'],
                source=sha(Path(__file__).read_bytes()),entry=sha((B/'retained.py').read_bytes()),
                aim='retrospective mechanism only; no adoption or independent test; all fit; 80% tolerance boundary',
                pairing='P+I vs P+I with one qualified teacher substitution, then ordinary student',
                outcome='retain all; report wins,losses,G,violations,execution differences per clock; diagnostic tile holdout only')
def path(seed,tag):
    return D/'raw'/str(seed)/(tag+'.gz')
def unpack(p):
    return json.loads(gzip.decompress(p.read_bytes()))
def flight(x,tag,uid):
    start=time.monotonic()
    p=path(x['seed'],tag)
    v,m,native,backend=lock.runtime()
    check(v.c.teacher_model()['sha256']==v.D['teacher'],'teacher')
    v.QUERY['Q17']=17
    check(tag in ARMS and v.QUERY.get(tag)==ARMS[tag],'clock')
    case=v.case_of(x)
    stamp=dict(uid=uid,backend=backend,case=case,tag=tag,teacher=v.D['teacher'])
    if p.exists():
        u=unpack(p)
        check(u['stamp']==stamp,'cache identity')
    else:
        with m.interface(v,'P'):
            u=dict(stamp=stamp,**v.simulate(case,tag,None))
    native.assert_clean()
    r=v.verify(u,x,tag,None)
    m.check_map(u['data'],'six',v.c.CFG['actions'])
    check(r['case_id']==x['task'] and r['hit']==(r['reason']=='END' and r['t_end']==1200 and abs(r['dD_km'])<=5 and abs(r['dV_mps'])<=25),'endpoint')
    if not p.exists():save(p,gzip.compress(enc(u),compresslevel=3,mtime=0))
    return [x['seed'],tag,round(time.monotonic()-start,2),sha(p.read_bytes())]
def run(n,workers):
    plan=design()
    uid=sha(enc(plan))
    save(D/'protocol.json',enc(plan))
    print('profile',uid,flush=True)
    work=[(q['x'],tag) for q in plan['tasks'][:n] for tag in ARMS]
    with ProcessPoolExecutor(workers,mp_context=get_context('spawn')) as pool:
        futures=[pool.submit(flight,x,tag,uid) for x,tag in work]
        try:
            for j,fut in enumerate(as_completed(futures),1):
                record=fut.result()
                print(j,len(work),*record[:3],flush=True)
                with (D/'progress.jsonl').open('ab') as log:log.write(enc(record)+b'\n')
        except BaseException:
            for fut in futures:fut.cancel()
            raise
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--count',type=int,default=28,choices=range(1,29))
    a.add_argument('--workers',type=int,default=5,choices=range(1,6))
    opt=a.parse_args()
    run(opt.count,opt.workers)
