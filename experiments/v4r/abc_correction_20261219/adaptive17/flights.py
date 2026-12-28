"""One real simulator, one persistent pool and a single writer. No simulated labels."""
from concurrent.futures import as_completed
from functools import lru_cache
import os
import gzip
import io
import json
import time
import zipfile
import traceback
from .contract import BASE, ROOT, c, ca, pc, prior, check, digest, save, file_sha256, SPEC, np
from ars17 import verify_pairs as evidence
from . import trajectory
from .arm import FIXED, MORPH, PAIRED
from .learn import check_arm

def init():
    ca.runtime()

def publish_model(p):
    if p is None:return None
    pc.verify_policy(p,cfg=c.CFG)
    if PAIRED:check_arm(p)
    h=p['sha256']
    save(ROOT/'models'/(h+'.json'),p)
    return h

@lru_cache(3)
def model(h):
    if h is None:return None
    p=pc.verify_policy(c.read(ROOT/'models'/(h+'.json')),cfg=c.CFG)
    check(p['sha256']==h and p['seed']==17 and p['drag_model']==c.teacher_model(),'model identity')
    if PAIRED:check_arm(p)
    return p

def check_flight(d,case,h,mode,*,policies=None,legacy_center=False):
    r=ca.validate_record(d,case,mode,h,MORPH)
    c.validate_outcome(r,cfg=c.CFG)
    check(r['level']=='L2' and r['seed']==case['scenario']['seed'] and r['scenario_id']==case['scenario_id'],
          'wrong L2 field')
    evidence.execution(d)
    policy = None
    if h:
        policy = model(h) if policies is None else policies[h]
        check(policy['sha256']==h, 'archive policy mismatch')
        if PAIRED:check_arm(policy)
        # ARS's request verifier assumes exactly six w levels. The paired
        # actor validates the fixed schema and trajectory.validate checks
        # the one-level action table independently, also on teacher flights.
        if MORPH:evidence.requests(d,policy,c.CFG['actions'])
    evidence.outcome(d,case['target'])
    trajectory.validate(d,case,policy,legacy_center=legacy_center)
    return r

def simulate(case,h,mode):
    """Equivalent to the previously deployed static zero-tier regularization.
    _visit relabels the student's actual visited state from the student's held plan.
    """
    c.clear()
    sim=ca.runtime()
    db=sim.db
    check(sim.start==1262 and 'generate' not in vars(db),'unexpected selector override')
    if FIXED:
        # The paired controller locks the underlying database to sim.start.
        # A zero morphing request without this lock can still change geometry.
        try:
            return ca.fly(case,mode,model(h),False)
        finally:
            c.clear()
    normal=db.generate
    original=ca.Flight
    active=[None]
    class Flight(original):
        def _chain_step(self,level):
            zero=not (level or 0.)
            if active[0]!=zero:c.core(False)['certifier'].cache.clear()
            active[0]=zero
            return super()._chain_step(level)
    def select(mach,CL_des,current=None):
        if active[0] and not db.level:
            return prior.generate(db,1262,mach,CL_des,current,.25,normal)
        return normal(mach,CL_des,current=current)
    try:
        ca.Flight=Flight
        db.generate=select
        body=ca.fly(case,mode,model(h),True)
        engine=getattr(db,"_paired_aero",None)
        if engine is not None:
            engine.assert_clean()
        return body
    finally:
        ca.Flight=original
        del db.generate
        c.clear()

def compact(d,collect):
    return {k:d[k] for k in (('row','labels','plans') if collect else ('row',))}

def work(key,name,case,h,mode,collect):
    d=None
    try:
        d=simulate(case,h,mode)
        check_flight(d,case,h,mode)
        value=dict(key=key,name=name,case=case,actor=h,mode=mode,body_hash=digest(d),data=d)
        return gzip.compress(c.encode(value),compresslevel=2,mtime=0), compact(d,collect),os.getpid()
    except Exception as exc:
        error=dict(key=key,case=case,mode=mode,actor=h,trace=traceback.format_exc())
        if d is not None:error['data']=d
        c.atom(ROOT/'errors'/key/(name+'.json.gz'),gzip.compress(c.encode(error),mtime=0))
        exc.add_note(f'failed {key} / {name}')
        raise

def unpack(buf,key,jobs,result,collect,*,attested=False,policies=None,legacy_center=False):
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        for name in z.namelist():
            check(name in jobs and name not in result,'duplicate/foreign record')
            case,h,mode=jobs[name]
            raw=z.read(name)
            rec=json.loads(gzip.decompress(raw),object_pairs_hook=_unique_keys)
            d=rec.pop('data')
            check(rec==dict(key=key,name=name,case=case,actor=h,mode=mode,body_hash=digest(d)),
                  'archived job mismatched')
            # A seal authenticates bytes. Recheck semantics before dropping the trajectory.
            check_flight(d,case,h,mode,policies=policies,legacy_center=legacy_center)
            result[name]=compact(d,collect)

def _unique_keys(pairs):
    result=dict(pairs)
    check(len(result)==len(pairs),'duplicate archived JSON key')
    return result

def archived_panel(root,frozen):
    """Read-only reconstruction for verify. Never dispatch work or populate a cache."""
    folder=root/'packets'/'independent'
    panel=c.read(root/'sealed.json')
    book=dict(teacher=None,**frozen['models'])
    spec=dict(schema='adaptive17/jobs1',experiment=frozen['key'],tag='independent',models=book,
              collect=False,teacher=frozen['teacher_sha'],points=panel)
    key=digest(spec)
    check(c.read(folder/'jobs.json')==dict(key=key,**spec),'independent job identities')
    jobs={f'{m}.{i}.json.gz':(p['case'],h,c.NET if h else c.LABEL)
          for m,h in book.items() for i,p in enumerate(panel)}
    receipt=c.read(folder/'receipt.json')
    blocks=manifest(folder)
    check(receipt['key']==key and receipt['blocks']==blocks and receipt['n']==len(jobs),
          'independent receipt')
    result={}
    for name in blocks:
        unpack((folder/name).read_bytes(),key,jobs,result,False,attested=True)
    check(set(jobs)==set(result),'incomplete independent archive')
    rows={m:[result[f'{m}.{i}.json.gz']['row'] for i in range(len(panel))] for m in book}
    check(digest(rows)==receipt['rows'],'independent row digest')
    return [dict(method=m,cell=p['cell'],case=p['case'],row=row)
            for m,arr in rows.items() for p,row in zip(panel,arr,strict=True)]

def pack(folder,part,packets):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_STORED) as z:
        for name,raw in packets.items():z.writestr(name,raw)
    b=buf.getvalue()
    path=folder/f'block{part:05d}_{c.sha(b)}.zip'
    c.atom(path,b)
    check(file_sha256(path)==c.sha(b),'archive write verification')
    return path.name

def manifest(folder):
    result=[]
    for n,p in enumerate(sorted(folder.glob('block*.zip'))):
        check(p.name==f'block{n:05d}_{file_sha256(p)}.zip','archive checksum or ordering')
        result.append(p.name)
    return result

def phase(pool,exp,tag,points,actors,collect=False):
    """One ordered list of tasks, dynamic dispatch. Committed blocks survive interruption."""
    start=time.monotonic()
    check(points and actors and not (ROOT/'STOP').exists(),'empty phase or STOP')
    book={name:publish_model(p) for name,p in actors.items()}
    for h in book.values():
        if h:model(h)
    jobs={}
    for i,x in enumerate(points):
        for a,h in book.items():
            jobs[f'{a}.{i}.json.gz']=(x['case'],h,c.LABEL if h is None or collect else c.NET)
    check(len(jobs)==len(points)*len(book),'invalid phase inventory')
    spec=dict(schema='adaptive17/jobs1',experiment=exp,tag=tag,models=book,collect=collect,
              teacher=c.teacher_model()['sha256'],points=points)
    key=digest(spec)
    folder=ROOT/'packets'/tag
    save(folder/'jobs.json',dict(key=key,**spec))
    seal=folder/'receipt.json'
    blocks=manifest(folder)
    result={}
    for name in blocks:unpack((folder/name).read_bytes(),key,jobs,result,collect)
    if seal.exists():
        old=c.read(seal)
        check(len(result)==len(jobs) and old['blocks']==blocks and old['key']==key and old['n']==len(jobs),
              'changed or incomplete phase')
    queue={pool.submit(work,key,k,*v,collect):k for k,v in jobs.items() if k not in result}
    print('PHASE',tag,'completed',len(result),'pending',len(queue),'total',len(jobs),flush=True)
    batch={}
    try:
        for f in as_completed(queue):
            k=queue[f]
            raw,fragment,pid=f.result()
            batch[k]=raw
            result[k]=fragment
            r=fragment['row']
            print('FLIGHT',tag,len(result),len(jobs),k,r['seed'],r['failure_category'],pid,
                  round(r['wall_s'],3),round(time.monotonic()-start,2),flush=True)
            if len(batch)==48:
                blocks.append(pack(folder,len(blocks),batch))
                batch.clear()
                check(not (ROOT/'STOP').exists(),'STOP')
    except BaseException:
        for f in queue:f.cancel()
        raise
    finally:
        if batch:blocks.append(pack(folder,len(blocks),batch))
    check(set(result)==set(jobs),'flight coverage')
    stats={a:[result[f'{a}.{j}.json.gz']for j in range(len(points))]for a in book}
    records=digest({a:[d['row'] for d in arr] for a,arr in stats.items()})
    elapsed=c.read(seal)['seconds'] if seal.exists() else time.monotonic()-start
    save(seal,dict(key=key,n=len(jobs),rows=records,seconds=elapsed,blocks=blocks))
    print('VERIFIED',tag,len(jobs),round(elapsed,2),flush=True)
    return stats
