"""Single writer continuation, only after the original worker pool exits.
Reuse validated physics records (including complete unpublished temporary files).
No edits to the frozen runner, controller, network or original outputs.
"""
from test17.run import *
import gzip,io,sys,tarfile,json
from collections import Counter
from hashlib import sha256
from pathlib import Path
P=Path(__file__).resolve().parent.parent
ORIG='39778633'
KEY='c2a623d933d0afdaf6629e77197099d6b4cf8d7fd5bbf557bae28bfd0b12c68a'
H=lambda b:sha256(b).hexdigest()
def compute(item):
    m,k,o=item
    data=fly(k,o,WORK['p'])
    validate(k,o,WORK['p'],data)
    z=dict(key=KEY,role=m,arm=o,case=C[k],backbone=PARENT,data=data,digest=digest(data))
    raw=gzip.compress(c.encode(ca.json_value(z)),compresslevel=2,mtime=0)
    return m,k,raw,summary(k,data,H(raw)),os.getpid()
def put(tar,path,buf):
    f=tarfile.TarInfo(path)
    f.mode=0o600;f.size=len(buf)
    tar.addfile(f,io.BytesIO(buf))
def write(out,entries):
    tmp=out.with_suffix('.part')
    check(not out.exists() and not tmp.exists(),'archive already active')
    with tarfile.open(tmp,'x:')as tar:
        for name,buf in entries.items():put(tar,name,buf)
    with tarfile.open(tmp,'r:')as tar:
        check(tar.getnames()==list(entries),'members')
        for f in tar:check(tar.extractfile(f).read()==entries[f.name],'archive data')
    tmp.rename(out)
    print('ARCHIVE',out.name,file_sha256(out),flush=True)
def main():
    key=prep();job=os.environ['SLURM_JOB_ID']
    check(key==load(ROOT/'protocol.json')==load(P/'preflight_test17.json') and digest(key)==KEY,'identity')
    check(int(os.environ['SLURM_CPUS_PER_TASK'])==N and len(os.sched_getaffinity(0))>=N and job!=ORIG,'cores')
    check((P/'prior_accounting.txt').read_text().startswith(ORIG+'|')and
          (P/'prior_accounting.txt').read_text().split('|')[1].split()[0]in ['TIMEOUT','CANCELLED','FAILED','NODE_FAIL'],'prior job')
    check(not (ROOT/'complete.json').exists(),'original already complete')
    s=time.perf_counter()
    def prior(tag):
        a=load(ROOT/'receipts'/f'{tag}.json')
        check(a['protocol']==KEY and a['tag']==tag,'source')
        return {m:{r['seed']:r for r in v}for m,v in a['records'].items()}
    short=shortlist(prior('probes'));rule=freeze(short,prior('controls'))
    check(rule==load(ROOT/'rule.json')and short==load(ROOT/'short.json'),'rule')
    ref=prior('reference')['ref']
    check(set(ref)==set(CO)|set(NEW),'reference')
    before=sum(len(a)for tag in ('probes','controls','reference')for a in prior(tag).values())
    check(before==1206,'prior size')
    p=cloud.models()['final']
    out=P/('resume_'+job)
    out.mkdir(exist_ok=False)
    allp=set();total=before;reuse=[];skipped=[]
    with ProcessPoolExecutor(max_workers=N,mp_context=get_context('spawn'),initializer=init,initargs=(KEY,))as pool:
        for tag in ('prior','replication'):
            who=inventory(tag,rule,ref)
            q=ROOT/'queues'/(tag+'.json')
            if q.exists():check(load(q)==who,'queue')
            tasks=[];rows={m:{}for m in who};entries={}
            for m,(o,ks)in who.items():
                directory=ROOT/'flights'/m
                for f in sorted(directory.glob('*'),key=lambda f:f.name.startswith('.')):
                    temp=f.name.startswith('.publish-')
                    raw=f.read_bytes()
                    try:
                        z=json.loads(gzip.decompress(raw))
                    except (OSError,EOFError,ValueError):
                        if temp:
                            skipped.append([m,f.name,len(raw),H(raw)]);continue
                        raise
                    data=z['data'];k=data['row']['seed']
                    check(k in ks and z['case']==C[k] and z['arm']==o and z['key']==KEY and z['role']==m
                        and z['backbone']==PARENT and z['digest']==digest(data),'partial')
                    check(temp or f.name==f'{k}.json.gz','filename')
                    dest=f'flights/{m}/{k}.json.gz'
                    if dest in entries:
                        check(entries[dest]==raw,'different duplicate');continue
                    validate(k,o,p,data)
                    entries[dest]=raw;rows[m][k]=summary(k,data,H(raw));reuse.append([m,k,f.name,H(raw)])
                tasks.extend((m,k,o)for k in ks if k not in rows[m])
            print('RESUME',tag,len(tasks),len(entries),flush=True)
            futures=[pool.submit(compute,item)for item in tasks]
            for i,fut in enumerate(as_completed(futures),1):
                m,k,raw,r,pid=fut.result();allp.add(pid)
                check(k not in rows[m] and H(raw)==r['sha256'],'new item')
                rows[m][k]=r;entries[f'flights/{m}/{k}.json.gz']=raw
                print('FLIGHT',tag,i,len(tasks),total+len(entries),m,k,int(r['hit']),r['category'],pid,round(r['seconds'],2),round(time.perf_counter()-s,2),flush=True)
            check(all(set(rows[m])==set(ks)for m,(_,ks)in who.items()),'missing')
            total+=len(entries)
            receipts=dict(tag=tag,protocol=KEY,records={m:[rows[m][k]for k in ks]for m,(o,ks)in who.items()})
            for m,rr in receipts['records'].items():
                print('END',tag,m,sum(r['hit']for r in rr),len(rr),flush=True)
            entries['queues/'+tag+'.json']=c.encode(ca.json_value(who))
            entries['receipts/'+tag+'.json']=c.encode(ca.json_value(receipts))
            write(out/(tag+'.tar'),entries)
    save(out/'complete.json',dict(job=job,first=ORIG,protocol=KEY,flights=total,reused=reuse,skipped=skipped,first_receipted=before,
        workers=len(allp),accessed_test=False,selection=digest(rule),elapsed=time.perf_counter()-s))
    print('RESUME_DONE',total,len(reuse),len(skipped),flush=True)
if __name__=='__main__':main()