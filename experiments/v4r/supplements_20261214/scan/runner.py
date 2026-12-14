"""Paired V4R nominal flight scan. One job, durable per-case checkpoints, fail closed."""
from __future__ import annotations
import os, sys, traceback, json, gzip, tempfile, time, csv, io, hashlib, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
from design import require, canonical, fingerprint, load, digest, HERE, PROTOCOL as P
from flights import identity, check_runtime, check_record, reduced, fly, ROOT
def now(): return datetime.now(timezone.utc).isoformat()
def publish(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        require(path.read_bytes()==data, 'different content exists: '+str(path))
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.'+path.name+'.',suffix='.partial',delete=False) as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.link(f.name,path)
    Path(f.name).unlink()
def pack(rec):
    return gzip.compress(canonical(dict(data=rec,sha256=fingerprint(rec))),compresslevel=4,mtime=0)
def unpack(path,p,expid):
    wire=path.read_bytes()
    envelope=json.loads(gzip.decompress(wire))
    require(envelope['sha256']==fingerprint(envelope['data']), 'invalid hash '+str(path))
    r=check_record(envelope['data'],p,expid)
    return dict(**reduced(r),trace_sha256=hashlib.sha256(wire).hexdigest())
def work(p,expid,dst,job):
    path=dst/'records'/(p['case_id']+'.json.gz')
    try:
        if not path.exists():
            r=fly(p,expid)
            publish(path,pack(r))
        return unpack(path,p,expid)
    except Exception as exc:
        msg=dict(experiment=expid,plan=p,job=job,utc=now(),exception=type(exc).__name__,traceback=traceback.format_exc())
        publish(dst/'errors'/(job+'_'+p['case_id']+'.json'),canonical(msg))
        raise
def coverage(rows):
    return {g:dict(Counter(r['status'] for r in rows if r['mode']==g)) for g in ['fixed','morph']}
def check_group(rows,plans):
    by={r['case_id']:r for r in rows}
    require(len(rows)==len(by)==len(plans) and set(by)=={p['case_id'] for p in plans},'missing or duplicate result')
    pairs=Counter()
    for p in plans:
        if p['mode']!='fixed': continue
        fixed=by[p['pair_id']+'_fixed'];morph=by[p['pair_id']+'_morph']
        require(fixed['switches']==0 and (fixed['cl1'],fixed['cl2'])==(morph['cl1'],morph['cl2']),'unpaired input')
        pairs[['neither','morph_only','fixed_only','both'][int(fixed['complete'])*2+int(morph['complete'])]]+=1
    return {k:pairs[k] for k in ['both','fixed_only','morph_only','neither']}
def pool_run(pending,workers,out,expid,job,progress):
    # Only one flight at a time inside each independent process.
    jobs=iter(pending)
    pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'))
    active={}
    def submit():
        if (out.parent/'STOP').exists(): return
        p=next(jobs,None)
        if p is not None: active[pool.submit(work,p,expid,out,job)]=p
    try:
        for _ in range(workers):submit()
        while active:
            done,_=wait(active,timeout=60,return_when=FIRST_COMPLETED)
            if not done:
                print("ALIVE",now(),'active',len(active),'records',len(list((out/'records').glob('*.json.gz'))),flush=True)
            for f in done:
                plan=active.pop(f);r=f.result()
                require(r['case_id']==plan['case_id'],'misdirected record')
                progress(r);submit()
    except BaseException:
        # Stop the allocation on an engineering failure. Preserve every published result.
        for f in active: f.cancel()
        for pr in list((getattr(pool,'_processes',{}) or {}).values()):
            if pr.is_alive(): pr.terminate()
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
def preflight():
    plans=load()
    m=identity(plans)
    print('INPUT_CHECK',m['id'],m['source']['commit'],m['physical']['candidate_count'],len(plans),flush=True)
    return plans,m
def main():
    os.chdir(ROOT)
    plans,m=preflight()
    if sys.argv[1:]==['--preflight']: return
    require(sys.argv[1:]==['--run'],'expected --run or --preflight')
    job=os.environ['SLURM_JOB_ID']
    require(job.isdigit() and int(os.environ['SLURM_CPUS_PER_TASK'])==P['cpus'],'unexpected Slurm allocation')
    require(len(os.sched_getaffinity(0))>=P['workers'],'insufficient CPU affinity')
    ops=HERE.parent; out=ops/'results'
    require(not (ops/'STOP').exists() and not (out/'done.json').exists(),'stop or complete')
    started=now(); start=time.monotonic()
    require(not (out/'errors').exists() or not list((out/'errors').glob('*.json')),'prior error requires inspection')
    if not (out/'identity.json').exists():
        require(not out.exists() or not any(out.iterdir()),'artifacts without identity')
    publish(out/'identity.json',canonical(m))
    fdir=out/'records';fdir.mkdir(exist_ok=True)
    expid=m['id']
    ids={p['case_id'] for p in plans}
    existing={p.name.removesuffix('.json.gz') for p in fdir.glob('*.json.gz')}
    require(existing<=ids,'unknown flight in records')
    print('START',job,started,'existing',len(existing),'new',len(plans)-len(existing),'workers',P['workers'],flush=True)
    runtime=check_runtime()
    print('RUNTIME_OK',runtime.db.ids[runtime.start],len(runtime.db.candidates),'true_ocp',runtime.oracle_enabled,'lookahead',runtime.lookahead_guard is not None,flush=True)
    ordered=sorted(plans,key=lambda x:x['case_id'] not in existing)
    done={}
    with (ops/('progress-'+job+'.jsonl')).open('x',encoding='utf8') as log:
        def collect(r):
            k=r['case_id'];require(k in ids and k not in done,'unexpected result')
            done[k]=r
            log.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
            log.flush()
            n=len(done)
            if n<=2 or n%50==0:
                print('PROGRESS',now(),n,'/ 5000',coverage(done.values()),'elapsed_s',round(time.monotonic()-start,2),flush=True)
        pool_run(ordered,P['workers'],out,expid,job,collect)
    if (ops/'STOP').exists() and len(done)<len(plans):
        print('INTERRUPTED_WITH_CHECKPOINTS',len(done),flush=True)
        return
    rows=[done[p['case_id']] for p in plans]
    pairs=check_group(rows,plans)
    require({p.name for p in fdir.glob('*.json.gz')}=={k+'.json.gz' for k in ids},'record set mismatch')
    require(identity(plans)['id']==expid,'source or configuration changed during run')
    # All workers have already re-opened and audited their own compressed records.
    publish(out/'flights.jsonl',b''.join(canonical(r)+b'\n' for r in rows))
    buf=io.StringIO(newline=''); writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    publish(out/'flights.csv',buf.getvalue().encode('utf-8-sig'))
    publish(out/'records.sha256',''.join(r['trace_sha256']+'  records/'+r['case_id']+'.json.gz\n' for r in rows).encode())
    audit=dict(experiment=expid,records=len(rows),unique_cases=len(done),unique_pairs=len(set(r['pair_id'] for r in rows)),
               verified_traces=len(rows),counts=coverage(rows),paired_completion=pairs,validation='VALID',
               fixed_switches=sum(r['switches'] for r in rows if r['mode']=='fixed'),
               nonzero_switch_morph=sum(r['switches']>0 for r in rows if r['mode']=='morph'),
               status_semantics='END = complete 1200 s under the V4R model. No target was prescribed.')
    publish(out/'validation.json',canonical(audit))
    print('VERIFIED',json.dumps(audit),flush=True)
    from plots import report
    report(out,rows,audit)
    files={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='done.json' and not p.name.startswith('.')}
    publish(out/'done.json',canonical(dict(experiment=expid,job=job,started=started,finished=now(),records=len(done),
           existing=len(existing),files=files,elapsed_s_this_job=time.monotonic()-start)))
    print('REACH5000_COMPLETE',now(),flush=True)
if __name__=='__main__':main()
