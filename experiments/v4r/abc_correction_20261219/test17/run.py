"""Single staggered 96-CPU allocation: forced probes, collateral checks and held-out comparisons."""
from .engine import *
from gates17.run import prepare as original
import sys,time
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor,as_completed
def inputs():
    return {n:file_sha256(SRC/n)for n in ('__init__.py','design.py','engine.py','run.py','checks.py','inside.sh','job.sbatch')}
def prep():
    prev=original()
    check(prev['design']=='c314be7174e5aae9b8a6074bcffb55a58852f06b665ced91130e086e91dfc51f','anchor drift')
    check(len(CORE)==4 and len(FOCUS)==len(set(FOCUS))==18 and not set(NEW)&set(FOCUS),'sample')
    return dict(schema='test17/1',spec=SPEC,design=digest(SPEC),files=inputs(),key_prev=prev,
           cases=digest([C[k]for k in sorted(set(CO)|set(NEW)|set(FOCUS))]),
           revision=(SRC/'revision.txt').read_text().strip(),previous=file_sha256(c.BASE/'confirm.sha256'))
def shortlist(res):
    def score(m):
        a=[res[m][k]for k in CORE]
        return (-sum(r['hit']for r in a),-sum(r['G']for r in a),
            sum(abs(r['dd'])/5+abs(r['dv'])/25 for r in a),sum(r['switches']for r in a),m)
    cand=[m for m,o in PROBES.items()if m!='zero'and o['start']>=48 and not o['lift']and not any(z['failure']or z['truth']for z in res[m].values())]
    seen=set();out=[]
    for m in sorted(cand,key=score):
        key=tuple((res[m][k]['dd'],res[m][k]['dv']) for k in CORE)
        if key in seen:continue
        seen.add(key);out.append(m)
        if len(out)==6:break
    return out
def freeze(short,rows):
    data={}
    for tag in short:
        name='v'+tag
        q=rows[name];control=rows['control']
        check(set(q)==set(control)==set(FOCUS),'probe coverage')
        gain=sum(q[k]['G']-control[k]['G']for k in FOCUS)
        good=sum(q[k]['hit'] and not control[k]['hit']for k in CORE)
        bad=sum(not q[k]['hit'] and control[k]['hit']for k in FOCUS)
        unsafe=sum(q[k]['failure']or q[k]['truth']for k in FOCUS)
        data[tag]=dict(good=good,lost=bad,stops=unsafe,delta=gain,sw=sum(r['switches']for r in q.values()))
    valid=[m for m,a in data.items()if not a['lost']and not a['stops']and a['good']and a['delta']>0]
    best=min(valid,key=lambda m:(-data[m]['good'],-data[m]['delta'],data[m]['sw'],m))if valid else None
    return dict(candidates=data,selected=best,action=dict(PROBES[best],kind='energy')if best else None)
def inventory(tag,selected=None,z=None):
    if tag=='probes':return {m:[o,CORE]for m,o in PROBES.items()}
    if tag=='controls':return dict(control=[option(),FOCUS],**{'v'+m:[dict(PROBES[m],kind='energy'),FOCUS] for m in selected})
    if tag=='reference':return dict(ref=[option(),list(CO)+list(NEW)])
    cases=list(CO if tag=='prior'else NEW)
    arms={tag+m:[o,cases]for m,o in ARMS.items()}
    # A weak-branch policy first differs after the pre-command 48 s observation.
    # It is the reference on all other cases by construction.
    if selected['action']is not None:
        arms[tag+'energy']=[selected['action'],[k for k in cases if z[k]['weak']]]
    return arms
WORK={}
def init(key):
    WORK.update(key=key,p=cloud.models()['final'])
    ca.runtime()
def worker(item):
    m,k,o=item
    path=ROOT/'flights'/m/f'{k}.json.gz'
    check(not path.exists() and not (ROOT/'STOP').exists(),'duplicate or stopped')
    d=fly(k,o,WORK['p']);validate(k,o,WORK['p'],d)
    z=dict(key=WORK['key'],role=m,arm=o,case=C[k],backbone=PARENT,data=d,digest=digest(d))
    save(path,z);check(load(path)==z,'write')
    return m,k,summary(k,d,file_sha256(path)),os.getpid()
def main():
    protocol=prep()
    if sys.argv[1]=='preflight':
        save(c.BASE/'preflight_test17.json',protocol);print('READY',digest(protocol));return
    check(sys.argv[1]=='run'and int(os.environ['SLURM_CPUS_PER_TASK'])==N and len(os.sched_getaffinity(0))>=N and
          load(c.BASE/'preflight_test17.json')==protocol and not ROOT.exists(),'allocation or experiment')
    key=digest(protocol);job=os.environ['SLURM_JOB_ID']
    save(ROOT/'protocol.json',protocol);save(ROOT/'cohorts.json',[C[k]for k in sorted(set(CO)|set(NEW)|set(FOCUS))])
    save(ROOT/f'allocation_{job}.json',dict(job=job,affinity=sorted(os.sched_getaffinity(0)),protocol=key))
    start=time.perf_counter();pids=set();tally=set()
    def batch(tag,who):
        save(ROOT/'queues'/f'{tag}.json',who)
        tasks=[(m,k,o)for m,(o,ks)in who.items()for k in ks]
        pairs={(m,k)for m,k,_ in tasks}
        check(len(tasks)==len(pairs)and not pairs&tally,'duplicate')
        rows={m:{}for m in who}
        print('START',tag,len(tasks),flush=True)
        fs=[pool.submit(worker,item)for item in tasks]
        try:
            for j,f in enumerate(as_completed(fs),1):
                m,k,r,pid=f.result()
                check((m,k)in pairs and (m,k)not in tally and not(ROOT/'STOP').exists(),'case')
                rows[m][k]=r;tally.add((m,k));pids.add(pid)
                print('FLIGHT',tag,j,len(tasks),len(tally),m,k,int(r['hit']),r['category'],pid,round(r['seconds'],2),round(time.perf_counter()-start,2),flush=True)
        except BaseException:
            for f in fs:f.cancel()
            raise
        check(all(set(rows[m])==set(w[1])for m,w in who.items()),'missing')
        save(ROOT/'receipts'/f'{tag}.json',dict(tag=tag,protocol=key,records={m:[a[k]for k in who[m][1]]for m,a in rows.items()}))
        if tag!='probes':
            for m,v in rows.items():
                a=list(v.values())
                print('END',tag,m,sum(x['hit']for x in a),len(a),sum(x['failure']for x in a),sum(x['truth']for x in a),round(sum(x['switches']for x in a)/max(len(a),1),3),flush=True)
        else:
            for k in CORE:print('DIAG',k,sum(a[k]['hit']for a in rows.values()),len(rows),sum(a[k]['failure']for a in rows.values()),flush=True)
        return rows
    with ProcessPoolExecutor(max_workers=N,mp_context=get_context('spawn'),initializer=init,initargs=(key,))as pool:
        screen=batch('probes',inventory('probes'))
        short=shortlist(screen);save(ROOT/'short.json',short)
        ctr=batch('controls',inventory('controls',short))
        for k in CORE:
            for tag in short:
                x=ctr['v'+tag][k];y=screen[tag][k]
                if x['weak']:check(all(x[a]==y[a]for a in ('dd','dv','G','switches','category')),'replay')
        rule=freeze(short,ctr);save(ROOT/'rule.json',rule)
        print('FROZEN',short,rule['selected'],flush=True)
        z=batch('reference',inventory('reference'))['ref']
        for t in ('prior','replication'):batch(t,inventory(t,rule,z))
    check(len(tally)==len(list((ROOT/'flights').glob('*/*.json.gz'))),'inventory')
    save(ROOT/'complete.json',dict(job=job,protocol=key,workers=len(pids),flights=len(tally),elapsed=time.perf_counter()-start,
           accessed_test=False,selection=digest(rule)))
    print('COMPLETE',len(tally),len(pids),flush=True)
if __name__=='__main__':main()
