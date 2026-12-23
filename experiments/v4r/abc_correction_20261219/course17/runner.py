"""One persistent worker pool, one archive writer. Replay completed stages on verified identity."""
from .flight import *
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import math
TRAIN=METHODS[1:]
ZERO=[0.]*6
FROZEN={'ref':ZERO}
WORK={}
def initialize(key):
    setup()
    WORK.update(key=key,p=parent())
    ca.runtime()
@lru_cache(4)
def model(theta):return policy(WORK['p'],theta,WORK['key'])
def run_one(tag,role,k,theta):
    p=model(tuple(theta))
    try:
        d=simulate(k,p)
    except Exception as exc:
        exc.add_note(f'flight tag={tag} role={role} seed={k} actor={p["sha256"]}')
        raise
    b=gzip.compress(encode(dict(protocol=WORK['key'],tag=tag,role=role,case=CASES[k],actor=p['sha256'],
                data=d,digest=digest(d))),compresslevel=2,mtime=0)
    row=dict(**summary(k,d),role=role,actor=p['sha256'],sha=sha(b))
    return b,row,os.getpid()
def put(t,name,buf):
    m=tarfile.TarInfo(name);m.mode=0o600;m.size=len(buf);m.mtime=1760000000
    t.addfile(m,io.BytesIO(buf))
def archive(path,records):
    check(not path.exists(),'archive already exists')
    temp=path.with_suffix('.part.'+str(os.getpid()))
    with tarfile.open(temp,'x:')as t:
        for name,b in records.items():put(t,name,b)
    with tarfile.open(temp,'r:')as t:
        check(t.getnames()==list(records),'archive list')
        for f in t:check(t.extractfile(f).read()==records[f.name],'archive roundtrip')
    temp.rename(path)
def queue(roster):
    return [(r,k)for r,(_,ks) in roster.items()for k in ks]
def sample_name(m,k):return f'flights/{m}/{k}.json.gz'
def read_packet(path,key,tag,roster,verify_raw=False):
    with tarfile.open(path,'r:')as t:
        seq=queue(roster)
        names=[sample_name(m,k)for m,k in seq]
        names+=['receipt.json']
        check(t.getnames()==names and all(f.isreg()for f in t),'packet inventory')
        data=json.loads(t.extractfile('receipt.json').read())
        check(data['protocol']==key and data['tag']==tag and data['roster']==roster,'wrong protocol')
        for (m,k),v in zip(seq,data['rows'],strict=True):
            check(v['role']==m and v['seed']==k and v['actor']==data['actors'][m],'wrong order')
            if verify_raw:
                b=t.extractfile(sample_name(m,k)).read()
                check(sha(b)==v['sha'],'receipt mismatch')
                x=json.loads(gzip.decompress(b))
                check(x['case']==CASES[k] and x['role']==m and x['actor']==v['actor'] and x['protocol']==key and
                      x['tag']==tag and x['digest']==digest(x['data']) and summary(k,x['data'])=={s:v[s]for s in summary(k,x['data'])},'raw mismatch')
        return data
def reduce(rows):
    return dict(n=len(rows),hits=sum(r['hit']for r in rows),failed=sum(r['failed']for r in rows),
        physical=sum(r['physical']for r in rows),mean_G=math.fsum(r['G']for r in rows)/len(rows),
        switches=math.fsum(r['switches']for r in rows)/len(rows))
def trials(j,t):
    return {m+'_'+name:[q,BATCH[m][j]['ids']]for m in TRAIN for name,q in ars.roles(BATCH[m][j],t[m]).items()}
def updated(j,t):return {m:[t[m],BATCH[m][j]['ids']]for m in TRAIN}
def proposals(j,t,rows):
    result={}
    for m in TRAIN:
        b=BATCH[m][j];w=np.asarray(b['weights']);scores={}
        for name in ars.roles(b,t[m]):
            a=[r for r in rows if r['role']==m+'_'+name]
            check([r['seed']for r in a]==b['ids'],'incomplete training sample')
            scores[name]=dict(weighted_G=float(w@np.array([r['G']for r in a])),**reduce(a))
        result[m]=dict(prior=t[m],search=ars.update(b,t[m],scores),scores=scores)
    return result
def panels():
    out={'fit':ids('fit'),'hold':ids('hold')}
    for z in BANDS:out['dev_'+z]=[k for k in ids('dev')if META[k]['zone']==z]
    out['regression']=list(HS)
    return out
def holdout(t,ks):return {m:[t[m],ks]for m in METHODS}
def check_times(d):
    check(all(all(np.isfinite(x[k])for k in ('dd','dv','margin','G','seconds'))for x in d['rows']),'nonfinite result')
    return d
def driver(proto,pool,job):
    key=digest(proto);p=parent()
    t={m:list(ZERO)for m in METHODS}
    ids_seen=set();packets={};workers=set();clock=time.perf_counter();prefix={}
    def phase(tag,roster):
        seq=queue(roster)
        check(len(seq)==len(set(seq))and not (ROOT/'STOP').exists(),'invalid queue')
        actors={r:policy(p,q,key)['sha256']for r,(q,_) in roster.items()}
        path=ROOT/(tag+'.tar')
        if path.exists():
            receipt=read_packet(path,key,tag,roster,True)
            print('REUSE',tag,len(seq),flush=True)
        else:
            print('START',tag,len(seq),round(time.perf_counter()-clock,2),flush=True)
            table={};bufs={}
            futures={pool.submit(run_one,tag,r,k,roster[r][0]):(r,k)for r,k in seq}
            try:
                for n,f in enumerate(as_completed(futures),1):
                    r,k=futures[f]
                    raw,row,pid=f.result();workers.add(pid)
                    check((r,k)not in table and row['role']==r and row['seed']==k and row['actor']==actors[r] and sha(raw)==row['sha'],'result')
                    table[r,k]=row;bufs[r,k]=raw
                    print('FLIGHT',tag,n,len(seq),len(ids_seen)+n,r,k,row['hit'],row['category'],pid,
                          round(row['seconds'],3),round(time.perf_counter()-clock,2),flush=True)
                    if n%96==0:check(not (ROOT/'STOP').exists(),'stopped')
            except BaseException:
                for f in futures:f.cancel()
                raise
            receipt=check_times(dict(tag=tag,protocol=key,roster=roster,actors=actors,job=job,rows=[table[z]for z in seq]))
            body={sample_name(*z):bufs[z]for z in seq}
            body['receipt.json']=encode(receipt)
            archive(path,body)
        check(receipt['actors']==actors and tag not in packets,'model drift')
        for v in receipt['rows']:
            k=v['seed'];check(prefix.setdefault(k,v['prefix'])==v['prefix'],'different first 48 seconds')
            ids_seen.add((tag,v['role'],k))
        packets[tag]=dict(count=len(seq),sha=file_sha256(path))
        print('ARCHIVE',tag,len(seq),packets[tag]['sha'],flush=True)
        if not tag.startswith('probe'):
            for r in roster:print('END',tag,r,json.dumps(reduce([x for x in receipt['rows']if x['role']==r])),flush=True)
        return receipt['rows']
    hist=[]
    for j in range(4):
        rows=phase(f'probe{j+1}',trials(j,t))
        prop=proposals(j,t,rows)
        for m in TRAIN:t[m]=prop[m]['search']['theta']
        post=phase(f'update{j+1}',updated(j,t))
        hist.append(dict(number=j+1,proposal=prop,train={m:reduce([r for r in post if r['role']==m])for m in TRAIN}))
        print('ROUND',j+1,json.dumps(t),flush=True)
    models={m:policy(p,t[m],key)for m in METHODS}
    freeze=dict(protocol=key,theta=t,history=hist,models={m:a['sha256']for m,a in models.items()},
         rule='final 4th iterate each; no extra intervention; no validation-based selection',actuator=e.option())
    path=ROOT/'frozen.tar'
    members={'freeze.json':encode(freeze),**{f'policies/{m}.json':encode(a)for m,a in models.items()}}
    if not path.exists():archive(path,members)
    with tarfile.open(path,'r:')as tar:
        check(tar.getnames()==list(members)and all(tar.extractfile(n).read()==b for n,b in members.items()),'freeze')
    print('FROZEN',digest(freeze),file_sha256(path),flush=True)
    for tag,ks in panels().items():phase(tag,holdout(t,ks))
    check(len(ids_seen)==sum(f['count']for f in packets.values())==SPEC['expected'],'incomplete')
    final=dict(protocol=key,workers=len(workers),flights=len(ids_seen),files=packets,job=job,formal_test=False,
               freeze=file_sha256(path),elapsed=time.perf_counter()-clock)
    save(ROOT/'complete.json',final)
    print('COMPLETE',final['flights'],len(workers),flush=True)
def main():
    proto=protocol()
    if sys.argv[1]=='check':
        save(BASE/'preflight_course.json',proto);print('READY',digest(proto),digest(manifest()));return
    check(sys.argv[1]=='run'and load(BASE/'preflight_course.json')==proto and
          int(os.environ['SLURM_CPUS_PER_TASK'])==96 and len(os.sched_getaffinity(0))>=96,'preflight or resource drift')
    check(not (ROOT/'complete.json').exists(),'already complete')
    job=os.environ['SLURM_JOB_ID']
    save(ROOT/'protocol.json',proto);save(ROOT/'manifest.json',manifest())
    save(ROOT/f'allocation_{job}.json',dict(job=job,affinity=sorted(os.sched_getaffinity(0)),key=digest(proto)))
    with ProcessPoolExecutor(max_workers=N,mp_context=get_context('spawn'),initializer=initialize,initargs=(digest(proto),))as pool:
        driver(proto,pool,job)
if __name__=='__main__':main()