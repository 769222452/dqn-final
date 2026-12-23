"""Single policy executes in the unmodified simulator. No counterfactual code or labels."""
import os,sys,time,copy,json,gzip,platform
from functools import lru_cache
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor,as_completed
import center17 as c
from center17 import ca,pc,np,digest,file_sha256,check
OUT=Path(os.environ['ARS17_ROOT']).resolve()
SRC=Path(__file__).resolve().parent
OLD=OUT.parent/'gen15'/'verified'
FILE=OLD/'morph'/'policy_v15.json'
PARENT='f1c24494561f89f02b7e07a1021c3c64147506c5950ebfd86c8dd311b89bcb4a'
ARCHIVE='b9875ef9e0c5db6fb50621c8a54b9e4d4dd6c013df816745942584a45da7e9cb'
PANELS=c.cohort(False)
CASES={a['scenario']['seed']:a for group in PANELS.values() for a in group}
def ids(split):return [x['scenario']['seed'] for x in PANELS[split]]
def save(path,obj):
    buf=c.encode(ca.json_value(obj))
    c.atom(path,gzip.compress(buf,compresslevel=2,mtime=0) if path.suffix=='.gz' else buf)
def load(path):
    b=path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix=='.gz' else b)
@lru_cache(None)
def parent():
    p=pc.verify_policy(load(FILE),cfg=c.CFG)
    check(p['sha256']==PARENT and p['seed']==17 and p['fit_identity']['arm']=='morph','unexpected v15')
    check(file_sha256(FILE)=='6b90707bc04dc28a250e29bc80eb1b136224e7c0711525b817a072d8c35d6799','v15 file changed')
    check(load(OLD/'identity.json')['id']==ARCHIVE and load(OLD/'cohorts.json')==PANELS,'cohort drift')
    check(p['drag_model']['sha256']==c.teacher_model()['sha256'] and p['cycle_s']==48,'student mismatch')
    return p
def definition():
    lineage=c.source_identity(c.ROOT)
    check(lineage['commit']==c.PIN and lineage['source_clean'],'physical source changed')
    check(len(CASES)==280 and list(map(len,PANELS.values()))==[120,40,120],'unexpected population')
    check(c.config.load()==load(OLD/'identity.json')['config']==c.CFG,'configuration changed')
    check(c.CFG['hit']=={'range_km':5.,'speed_mps':25.},'limits')
    check(ca.runtime().transition.duration==8,'runtime')
    paths=[c.BASE/'center17.py',c.BASE/'inputs/center17.yaml',SRC/'engine.py']+sorted((c.BASE/'app').glob('*.py'))
    return dict(version='ars17/base1',parent=parent()['sha256'],base_commit='cd8e46ce6838dba2ed37a6cfd5f0dc1e8445bd3a',
                code={str(f.relative_to(c.BASE)):file_sha256(f)for f in paths},core=c.PIN,executable=file_sha256(Path(sys.executable)),
                archived_physics=load(OLD/'identity.json')['physics']['sha256'],cfg=c.CFG,
                python=platform.python_version(),numpy=np.__version__,cohorts=digest(PANELS),test_access=False,
                action_time=12,execution_time=3,workers=6,oracle=False,lookahead=False,search='correction_head final bias only')
@lru_cache(None)
def seal():
    d=definition()
    check(digest(d)==digest(load(OUT/'protocol.json')) and load(OUT/'cohorts.json')==PANELS,'changed setup')
    return digest(d)
def check_model(p):
    pc.verify_policy(p,cfg=c.CFG)
    v=parent()
    check(np.isfinite(p['correction_head'][-1]).all() and len(p['correction_head'][-1])==6,'output dimensions')
    check(p['correction_head'][:-1]==v['correction_head'][:-1],'earlier layers changed')
    check({k:t for k,t in v.items() if k not in ('correction_head','sha256')}==
          {k:t for k,t in p.items() if k not in ('correction_head','sha256','direct_search')},'changed frozen inputs')
    return p
def shifted(offset,protocol_hash):
    delta=np.asarray(offset,float)
    check(delta.shape==(6,) and np.isfinite(delta).all(),'invalid offset')
    p=copy.deepcopy(parent())
    if np.any(delta):
        p['correction_head'][-1]=(np.asarray(p['correction_head'][-1])+delta).tolist()
        p['direct_search']=dict(parent=PARENT,source=protocol_hash,offset=delta.tolist(),fit_identity_role='parent pretraining')
        p.pop('sha256')
        p['sha256']=digest(p)
    return check_model(p)
def path(role,k):return OUT/'flights'/role/(str(k)+'.json.gz')
def validate(z,role,k,p):
    check(z['role']==role and z['protocol']==seal() and z['case']==CASES[k] and z['model']==p['sha256'],'stale flight')
    d=z['data'];check(z['digest']==digest(d),'damaged flight')
    r=ca.validate_record(d,CASES[k],c.NET,p['sha256'],True)
    c.validate_outcome(r,cfg=c.CFG)
    st=r['evidence_stats']
    check(not st['oracle_attempts'] and not st['oracle_accepted'] and not any(st['oracle_solver_calls'].values()),'OCP used')
    check(r['seed']==k and not d['labels'] and r['hit']==(not r['failed'] and not st['actual_truth_violation_steps'] and
          r['t_end']==1200 and r['reason']=='END' and abs(r['dD_km'])<=5 and abs(r['dV_mps'])<=25),'mission rule')
    for (_,old),(_,new) in zip(d['plans'],d['plans'][1:]):
        check(np.all(np.abs(np.array(new)-old)<=np.array(p['delta'])+1e-12),'correction beyond bounds')
    return r
def get_data(role,k,p):
    z=load(path(role,k))
    validate(z,role,k,p)
    return z['data']
def equivalent(x,y):
    for f in ('plans','steps','requests','execution','certified_cl_values'):
        check(x[f]==y[f],'replay drift '+f)
    for f in ('G','hit','dD_km','dV_mps','n_switches','min_margin','failure_category','t_end'):
        check(x['row'][f]==y['row'][f],'outcome drift '+f)
@lru_cache(None)
def get_model(role):
    if role=='v15':return parent()
    if role=='zero':return shifted([0.]*6,seal())
    return check_model(load(OUT/'policies'/(role+'.json')))
def job(item):
    role,k=item
    check(k in CASES,'unknown scenario')
    if role not in ('v15','final','reload'):check(k in ids('fit'),'training case leakage')
    p=get_model(role);f=path(role,k)
    if not f.exists():
        seal();c.clear()
        d=ca.fly(CASES[k],c.NET,p,True)
        z=dict(protocol=seal(),role=role,case=CASES[k],model=p['sha256'],data=d,digest=digest(d))
        validate(z,role,k,p);save(f,z)
    d=get_data(role,k,p)
    if role in ('zero','reload'):
        alt='v15' if role=='zero' else 'final'
        equivalent(d,get_data(alt,k,get_model(alt)))
    if role not in ('v15','zero','reload'):
        prev=load(path('v15',k))['data']
        check(prev['plans'][0]==d['plans'][0] and prev['requests'][:4]==d['requests'][:4] and
              prev['steps'][:16]==d['steps'][:16] and prev['execution'][:16]==d['execution'][:16],'different initial control')
    return role,k,d['row']['hit'],d['row']['failure_category'],round(d['row']['wall_s'],3)
def run(work):
    check(work and len(work)==len(set(work)),'duplicate batch')
    clock=time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(6,len(work)),mp_context=get_context('spawn'))as pool:
        fs=[pool.submit(job,x) for x in work]
        try:
            for j,f in enumerate(as_completed(fs),1):
                print(j,len(work),round(time.perf_counter()-clock,1),f.result(),flush=True)
        except BaseException:
            for f in fs:f.cancel()
            raise
def reference():
    save(OUT/'protocol.json',definition())
    save(OUT/'cohorts.json',PANELS)
    print('seal',seal(),flush=True)
    smoke=[45312000,45312001,45312020,45312046,45312078,45312116]
    run([('v15',k)for k in smoke])
    run([('zero',k)for k in smoke])
    for k in smoke:equivalent(get_data('v15',k,parent()),get_data('zero',k,parent()))
    print('ZERO REPLAY PASS',len(smoke),flush=True)
    run([('v15',k) for k in ids('fit') if k not in smoke])
    rows={str(k):file_sha256(path('v15',k))for k in ids('fit')}
    hit=sum(get_data('v15',k,parent())['row']['hit']for k in ids('fit'))
    save(OUT/'fit_baseline.json',dict(seal=seal(),n=len(rows),hits=hit,flights=rows))
    print('complete fit v15',hit,len(rows),flush=True)
