"""Purely local paired evaluation, no refresher training or test access."""
from inner import *
import csv, datetime
from multiprocessing import get_context
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def writeonce(p,by):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        require(p.read_bytes()==by,'conflicting file',p);return
    tmp=p.with_suffix('.'+str(os.getpid())+'.part')
    with tmp.open('xb') as f:f.write(by);f.flush();os.fsync(f.fileno())
    tmp.rename(p)
def setup():
    refs=list(csv.DictReader((OUT.parent/'stopped_39759874.csv').open(encoding='utf-8-sig')))
    ref={(z['role'],z['case_id']):z for z in refs}
    require(len(ref)==360,'original panel')
    focus=[i for i,c in enumerate(cases) if ref['teacher',c['case_id']]['failure_category'] in
           ['CERTIFICATION_REJECTED','PHYSICAL_CONSTRAINT_VIOLATION']]
    require(len(focus)==12 and len(cases)==120,'denominator')
    # First occurrence per coordinate for a balanced interim summary. Then all remaining rows.
    first={};rem=[]
    for i,c in enumerate(cases):
        k=c['target']['range_km'],c['target']['speed_mps']
        if k in first:rem.append(i)
        else:first[k]=i
        require(ref['v8',c['case_id']]['oracle_solver_calls']=='0' and c['scenario']['level']=='L2','reference')
    require(len(first)==30,'coverage')
    order=list(first.values())+rem
    tasks=[]
    for j,i in enumerate(order):
        if j in range(0,24,2):
            tasks.extend([('teacher',focus[j//2],a) for a in 'BCD'])
        seq='BCD'
        if j%20==0:seq='ABCD'
        b=j%len(seq)
        tasks.extend([('v8',i,a) for a in seq[b:]+seq[:b]])
    require(len(set(tasks))==len(tasks)==402,'runs')
    def git(*arg):return subprocess.check_output(['git','-C',str(ROOT),*arg]).decode().strip()
    rev=git('rev-parse','HEAD')
    require(rev=='dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd' and not git('status','--porcelain','--untracked-files=no'),'upstream version',rev)
    meta=dict(schema=1,upstream=rev,panel=sha(CO.read_bytes()),driver_sha256=sha(Path(__file__).read_bytes()),
            impl_sha256=sha(Path(__file__).with_name('inner.py').read_bytes()),policy=cp.V8,
            cfg=cp.CFG,chain=rt,teacher=ac.teacher_model()['sha256'],workers=6,
            case_order=order,first_30=list(first.values()),teacher_stress=focus,
            reference_job=39759874,reference_csv=sha((OUT.parent/'stopped_39759874.csv').read_bytes()),
            arms={'A':'archived full for all; 6 local student controls','B':'no online OCP',
                  'C':'physical inverse, no OCP, SLSQP retained','D':'physical inverse without OCP or SLSQP'},
            protocol='Frozen v8, common 120 tasks. Temperature and atmosphere as original L2. Matched scenario bootstrap, no training or final test. Prior teacher adverse subset separately.',
            seeds={'policy':17,'resampling':20261222},versions=[platform.platform(),platform.python_version(),scipy.__version__,np.__version__,casadi.__version__],tasks=tasks)
    return tasks,meta
def path(item):
    role,i,a=item
    return OUT/'paired'/role/a/(cases[i]['case_id']+'.json.gz')
def one(item,mid):
    role,i,a=item; f=path(item)
    if not f.exists():
        try:
            d=fly(a,role,i)
            enc=pack(dict(data=d,sha256=sha(pack(d)),identity=mid))
            writeonce(f,gzip.compress(enc,compresslevel=3,mtime=0))
        except BaseException:
            writeonce(OUT/'errors'/(f'{role}_{i}_{a}_{time.time_ns()}.txt'),traceback.format_exc().encode())
            raise
    file=f.read_bytes()
    z=json.loads(gzip.decompress(file));d=z['data'];r=d['row']
    require(z['identity']==mid and sha(pack(d))==z['sha256'] and d['case']==cases[i] and
            (r['arm'],r['role'])==(a,role),'record mismatch')
    validate(d)
    return dict(arm=a,role=role,i=i,sha=sha(file),hit=r['hit'],category=r['failure_category'],wall=r['wall_s'],
                switches=r['n_switches'],ocp=sum(r['evidence_stats']['oracle_solver_calls'].values()))
def run():
    tasks,meta=setup()
    rec=OUT/'paired';mid=sha(pack(meta));writeonce(rec/'meta.json',pack(meta))
    writeonce(rec/'cases.json',CO.read_bytes())
    log=rec/'events.jsonl'
    def event(d):
        with log.open('ab') as fp:fp.write(pack(dict(utc=utc(),**d))+b'\n')
    event(dict(phase='start',identity=mid))
    print(utc(),mid,len(tasks),'tasks',flush=True)
    results={}
    with ProcessPoolExecutor(max_workers=meta['workers'],mp_context=get_context('spawn')) as pool:
        q={pool.submit(one,k,mid):k for k in tasks}
        try:
            for ft in as_completed(q):
                key=q[ft];results[key]=v=ft.result()
                event(dict(phase='verified',**v))
                if len(results)%18==0 or len(results)<7:print(utc(),len(results),v['role'],v['arm'],v['i'],v['category'],round(v['wall'],2),flush=True)
        except BaseException:
            for f in q:f.cancel()
            event(dict(phase='error',detail=traceback.format_exc()))
            raise
    require(len(results)==402,'incomplete')
    writeonce(rec/'done.json',pack(dict(identity=mid,records=[results[k] for k in tasks])))
    event(dict(phase='complete',identity=mid));print('COMPLETE',utc(),flush=True)
if __name__=='__main__':run()
