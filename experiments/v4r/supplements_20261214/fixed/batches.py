"""One collection or evaluation batch. Per-flight atomic records and binding checks."""
from locked import *
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime,timezone
import multiprocessing as mp
import tempfile,gzip,traceback

def utc():
    return datetime.now(timezone.utc).isoformat()
def atom(path,b,replace=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and not replace:
        check(path.read_bytes()==b,'existing record differs '+str(path))
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.publish-',delete=False) as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    if replace:
        os.replace(f.name,path)
    else:
        os.link(f.name,path);os.unlink(f.name)
def save(path,d,replace=False):
    atom(path,encode(d)+b'\n',replace)
def progress(root,phase,**detail):
    d=dict(time=utc(),phase=phase,**detail)
    print(json.dumps(d,ensure_ascii=False,allow_nan=False),flush=True)
    with (root/'events.jsonl').open('ab') as f:f.write(encode(d)+b'\n');f.flush()
    save(root/'progress.json',d,True)

def init_worker(model):
    global active
    active=pc.verify_policy(model,cfg=CFG) if model is not None else None
    runtime()
def payload(path,case,method,binding,actor_hash):
    b=path.read_bytes()
    wrapper=json.loads(gzip.decompress(b))
    d=wrapper['data']
    check(wrapper['sha256']==sha(encode(d)) and d['batch']==binding and d['case_sha256']==content_hash(case),'record integrity '+str(path))
    validate_record(d,case,method,actor_hash)
    return d,sha(b)
def work(args):
    name,folder,method,case,binding,actor_hash=args
    key=case['case_id']
    folder=Path(folder)
    path=folder/'records'/(key+'.json.gz')
    try:
        policy=active if method!=PC else None
        check((None if policy is None else policy['sha256'])==actor_hash,'worker policy mismatch')
        if not path.exists():
            d=fly(case,method,policy)
            d.update(batch=binding,case_sha256=content_hash(case))
            validate_record(d,case,method,actor_hash)
            atom(path,gzip.compress(encode(dict(data=d,sha256=sha(encode(d)))),compresslevel=3,mtime=0))
        d,h=payload(path,case,method,binding,actor_hash)
        row=d['row'];row['record_sha256']=h
        return name,row
    except BaseException:
        save(folder/'errors'/(key+'.json'),dict(time=utc(),case=key,job=os.getenv('SLURM_JOB_ID'),traceback=traceback.format_exc()))
        raise
def summarize(rows,methods,cohort):
    checks=audit.audit_rows(rows,methods,cohort,cfg=CFG)
    audit.require_valid(checks,expected=len(methods)*len(cohort))
    check(all(r['n_switches']==0 and r['controller']['geometry']==LOCK for r in rows),'nonzero switches')
    metrics=paired._summarize_valid_rows(rows,methods,cohort,seed=P['bootstrap_seed'],replicates=P['bootstrap_replicates'])
    return dict(validation=checks,summary=metrics)
def receipt(d):
    return {k:d[k] for k in ('case_id','method','hit','G','t_end','failure_category','n_switches','wall_s','record_sha256')}
def prepare(root,identity_id,spec,policy):
    name,method,cohort=spec
    folder=root/name
    actor=policy if method!=PC else None
    actor_hash=actor['sha256'] if actor else None
    if method==LABEL:
        actors={'drag_model':teacher_model()}
        if actor:actors['policy']=actor
        paired._check_collect_overlap(cohort,actors,actor is not None)
    elif method==NET:
        paired._refuse_fit_overlap(cohort,{'policy':actor})
    check(not (folder/'errors').exists(),'prior engineering failure in '+name)
    manifest=dict(experiment=identity_id,name=name,mode=method,actor=actor_hash,cases_sha256=content_hash(cohort),
                  seed=SEED,geometry=LOCK,n=len(cohort),teacher=teacher_model()['sha256'] if method==LABEL else None)
    bound=content_hash(manifest)
    save(folder/'binding.json',dict(**manifest,binding=bound))
    (folder/'records').mkdir(exist_ok=True)
    return [(name,str(folder),method,c,bound,actor_hash) for c in cohort]
def batch(root,exid,specs,policy,workers):
    batches={s[0]:prepare(root,exid,s,policy) for s in specs}
    check(len(set(map(len,batches.values())))==1,'unequal batch length')
    rows={n:{} for n in batches}
    def report(label):
        progress(root,label,stages={k:dict(returned=len(v),expected=len(batches[k]),hits=sum(r['hit'] for r in v.values()),
                  statuses=dict(Counter(r['failure_category'] for r in v.values()))) for k,v in rows.items()})
    report('batch_start')
    tasks=iter(arg for group in zip(*batches.values()) for arg in group)
    pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=init_worker,initargs=(policy,))
    pending={}
    def submit():
        if (root.parent/'STOP').exists():raise RuntimeError('stop flag, no further work')
        item=next(tasks,None)
        if item is not None:pending[pool.submit(work,item)]=item
    try:
        for _ in range(workers):submit()
        while pending:
            finished,_=wait(pending,timeout=90,return_when=FIRST_COMPLETED)
            if not finished:report('running')
            for f in finished:
                original=pending.pop(f);name,row=f.result();key=row['case_id']
                check(name==original[0] and original[3]['case_id']==key and key not in rows[name],'duplicate/wrong result')
                rows[name][key]=row
                if len(rows[name])%25==0 or len(rows[name])<=2:report('running')
                submit()
    except BaseException:
        for f in pending:f.cancel()
        for child in list(pool._processes.values()):
            if child.is_alive():child.terminate()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    for name,method,cohort in specs:
        folder=root/name
        seq=[rows[name][c['case_id']] for c in cohort]
        check({f.name for f in (folder/'records').glob('*.json.gz')}=={r['case_id']+'.json.gz' for r in seq},'extra records')
        summary=summarize(seq,[method],cohort)
        atom(folder/'flights.jsonl',b''.join(encode(r)+b'\n' for r in seq))
        save(folder/'index.json',dict(binding=batches[name][0][4],records=[receipt(r) for r in seq],
                                     flights_sha256=file_sha256(folder/'flights.jsonl'),**summary))
    report('batch_complete')
def read_rows(root,name,method,cohort,exid,policy=None):
    folder=root/name
    checks=prepare(root,exid,(name,method,cohort),policy)
    idx=read(folder/'index.json')
    check(idx['binding']==checks[0][4] and idx['flights_sha256']==file_sha256(folder/'flights.jsonl'),'changed batch')
    seq=[audit.strict_json(l) for l in (folder/'flights.jsonl').read_text(encoding='utf8').splitlines()]
    check([receipt(r) for r in seq]==idx['records'] and len(seq)==len(cohort),'rows versus index')
    for r,checkrow in zip(seq,checks):
        check(r['case_id']==checkrow[3]['case_id'] and r['controller'].get('policy_sha256')==checkrow[5] and
              r['controller']['kind']==method and r['n_switches']==0,'row actor or geometry')
    audit.require_valid(audit.audit_rows(seq,[method],cohort,cfg=CFG),expected=len(cohort))
    return seq
