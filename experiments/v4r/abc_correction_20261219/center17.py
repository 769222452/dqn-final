"""One generation, two geometry permissions, one independent target per L2 field."""
import os, sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=Path(os.environ['LABEL_SRC']).resolve()
sys.path[:0]=[str(BASE),str(ROOT/'src'),str(ROOT)]
for env in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[env]='1'
os.environ['TARGET_RL_CONFIG']=str(BASE/'inputs/center17.yaml')
os.environ['CERTIFIED_FLIGHT_REQUIRE_COMPILED']='1'
os.environ['CF_RUNTIME']='configs/runtime_v4r_morph_no_lookahead.json'
import csv, io, gzip, json, time, argparse, subprocess, traceback
from copy import deepcopy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
import numpy as np
from target_rl.scenario import scenario
from target_rl.chain import core
from target_rl import config
from target_rl.plan_identity import content_hash as digest, file_sha256, dependency_manifest, runtime_versions, source_identity
from target_rl.v4r import policy_control as pc
from target_rl.v4r.validation import validate_outcome
from app import center_actors as ca
from app.contract import check, LOCK, Q, NET, LABEL, teacher_model, read, encode, sha
from app.batches import atom, save, progress
from app.weighting import Projection

CFG=config.load()
SEED=17
ARMS=('fixed','morph')
LEGACY_PIN='dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd'
PIN='8a226cd23fa53c60ba52d5da9e06aae24ee915c4'
DESIGN=dict(version='center17-v1',intervals_km_mps=[[2225,2275],[1400,1500]],outer_km_mps=[[2000,2500],[1200,1700]],
            distribution='independent continuous uniform',sample_seed=2026122201,fields=[45312000,45313000,45314000],
            n=[120,40,120],bootstrap_seed=2026122202,training_seed=SEED,stages=['round_00','development_v01'],
            new_generation_count=1,online_oracle=False,lookahead=False,teacher_weights_frozen=True,final_test=False)
def cohort(smoke=False):
    parts={}
    for k,(name,n) in enumerate(zip(['fit','hold','dev'],[5,3,3] if smoke else DESIGN['n'])):
        gen=np.random.Generator(np.random.PCG64([DESIGN['sample_seed'],k,int(smoke)]))
        cases=[]
        for j in range(n):
            seed=(45319000+k*100 if smoke else DESIGN['fields'][k])+j
            sc=asdict(scenario('L2',seed,CFG))
            key=f"center17_{name}_{seed}_0"
            c=dict(case_id=key,target_id=key,scenario_id=f"L2_{seed}",scenario=sc,slot=0,split=name,stream=SEED,
                   target=dict(name=key,range_km=float(gen.uniform(2225,2275)),speed_mps=float(gen.uniform(1400,1500))))
            cases.append(c)
        parts[name]=cases
    check_cases(parts,smoke)
    return parts

def check_cases(data,smoke=False):
    check(set(data)=={'fit','hold','dev'},'unknown split')
    cases=[]
    for name,n in zip(['fit','hold','dev'],[5,3,3] if smoke else DESIGN['n']):
        check(len(data[name])==n and all(c['split']==name for c in data[name]),'split')
        cases+=data[name]
    seeds=set();pts=set();ids=set()
    for c in cases:
        k=c['case_id']; t=c['target'];s=c['scenario'];a,b=t['range_km'],t['speed_mps']
        check(2225<=a<2275 and 1400<=b<1500 and s==asdict(scenario('L2',s['seed'],CFG)) and
              c['scenario_id']==f"L2_{s['seed']}" and k==c['target_id']==t['name'],'bad draw')
        seeds.add(s['seed']);pts.add((a,b));ids.add(k)
    check(len(cases)==len(ids)==len(pts)==len(seeds),'repeated field, target or id')
def identity(parts,workers,smoke):
    base=deepcopy(config.load(ROOT/'configs/v4r_decision_restart_s23.yaml'))
    check(base['chain']['true_ocp_fallback'] is True,'parent')
    base['chain']['true_ocp_fallback']=False
    base['experiment']['tag']='v4r_center17_no_ocp_20261222'
    check(CFG==base==ca.CFG,'unplanned config change')
    dep=dependency_manifest(CFG,ROOT,active_only=True)
    sc=source_identity(ROOT)
    check(sc['commit']==PIN and sc['source_clean'],'upstream dirty or wrong revision')
    check(dep['candidate_count']==dep['geometry_count']==2091 and dep['candidate_mode']=='all' and
          not dep['runtime']['safety_options']['lookahead_enabled'] and dep['runtime']['safety_options']['constraint_aware_post_enabled'],'wrong execution setup')
    code={p.relative_to(BASE).as_posix():file_sha256(p) for p in [BASE/'center17.py',BASE/'inputs/center17.yaml',
          *sorted((BASE/'app').glob('*.py')),*sorted((BASE/'ops').glob('*center17*'))]}
    actorfile=ROOT/'experiments/v4r/paired_admission_20261216/actors.py'
    src=actorfile.read_text(encoding='utf8'); local=(BASE/'app/center_actors.py').read_text(encoding='utf8')
    check(local[local.index('def fly('):]==src[src.index('def fly('):src.index('def _check_requests(')]+src[src.index('def validate_record('):],'actor drift')
    driver=(BASE/'DRIVER_COMMIT').read_text().strip() if (BASE/'DRIVER_COMMIT').exists() else 'local-check'
    manifest=BASE/'launch.sha256'
    rec=dict(schema='v4r-center-paired-no-solver/1',driver=driver,code=code,package_sha256=file_sha256(manifest) if manifest.exists() else None,
             actor_source=file_sha256(actorfile),config=CFG,physics=dep,source=sc,design=DESIGN,smoke=smoke,seed=SEED,
             panels=digest(parts),teacher=teacher_model()['sha256'],workers=workers,training=pc.TRAIN,hidden=pc.HIDDEN,
             runtime=runtime_versions(),test_access=False,lock=LOCK,python=file_sha256(sys.executable))
    return dict(rec,id=digest(rec))

def binding(exp,arm,phase,cases,model):
    d=dict(experiment=exp,arm=arm,phase=phase,cases=digest(cases),controller=model['sha256'] if model else teacher_model()['sha256'],
           morph=arm=='morph',fallback=False,mode=LABEL if phase.startswith('round_') or not model else NET)
    return dict(d,sha=digest(d))
def verify_record(d,c,b):
    check(d['binding']==b['sha'] and d['case']==c,'case/binding')
    r=ca.validate_record(d,c,b['mode'],None if b['phase']=='round_00' else b['controller'],b['morph'])
    validate_outcome(r,cfg=CFG)
    stats=r['evidence_stats']
    check(not any(stats['oracle_solver_calls'].values()) and stats['oracle_accepted']==0 and not r['channels'].get('TRUE_DUAL_OCP_ON_DEMAND',0),
          'real OCP invoked')
    return r
def load_record(path,c,b):
    by=path.read_bytes();z=json.loads(gzip.decompress(by));data=z['data']
    check(sha(encode(data))==z['sha256'],'record digest mismatch')
    r=verify_record(data,c,b)
    return data,dict(r,record_sha256=sha(by))
def clear():
    cert=core(False)['certifier']
    cert.cache.clear();cert.retry_records.clear();cert.oracle_events.clear()
    ca.runtime().oracle_events.clear()
def worker_init(models):
    global ACTIVE
    ACTIVE=models
    ca.runtime()
def perform(item):
    path,c,b=item
    model=ACTIVE[b['arm']]
    check(b['controller']==(model['sha256'] if model else teacher_model()['sha256']),'wrong weights')
    if not path.exists():
        clear()
        d=ca.fly(c,b['mode'],model,b['morph'])
        d.update(case=c,binding=b['sha'])
        verify_record(d,c,b)
        atom(path,gzip.compress(encode(dict(data=d,sha256=sha(encode(d)))),compresslevel=3,mtime=0))
    _,r=load_record(path,c,b)
    return r
def build_stage(root,meta,phase,cases,models,verify=False):
    todo=[];rows={a:{} for a in ARMS}
    for arm in ARMS:
        folder=root/arm/phase; b=binding(meta['id'],arm,phase,cases,models[arm])
        emit(folder/'binding.json',b,verify)
        for c in cases:todo.append((folder/'records'/(c['case_id']+'.json.gz'),c,b))
    todo=[todo[k*len(cases)+j] for j in range(len(cases)) for k in range(2)]
    if not verify:
        progress(root,phase,total=len(todo),complete=0)
        with ProcessPoolExecutor(max_workers=min(meta['workers'],len(todo)),mp_context=get_context('spawn'),initializer=worker_init,initargs=(models,)) as pool:
            jobs={pool.submit(perform,task):task for task in todo}
            try:
                for j,f in enumerate(as_completed(jobs),1):
                    path,c,b=jobs[f];r=f.result()
                    check(r['case_id']==c['case_id'],'wrong result')
                    rows[b['arm']][r['case_id']]=r
                    if j%8==0 or j==len(todo):
                        progress(root,phase,total=len(todo),complete=j,by_arm={a:dict(Counter(x['failure_category'] for x in q.values())) for a,q in rows.items()})
                    check(not (root/'STOP').exists(),'stopped')
            except BaseException:
                for f in jobs:f.cancel()
                if hasattr(pool,'terminate_workers'):pool.terminate_workers()
                else:
                    for proc in list((getattr(pool,'_processes',{}) or {}).values()):
                        if proc.is_alive():proc.terminate()
                raise
    res={}
    for arm in ARMS:
        folder=root/arm/phase
        check(set(p.name for p in (folder/'records').glob('*.json.gz'))=={c['case_id']+'.json.gz' for c in cases},'incomplete or extra records')
        if verify:
            for p,c,b in todo:
                if b['arm']==arm:rows[arm][c['case_id']]=load_record(p,c,b)[1]
        results=[rows[arm][x['case_id']] for x in cases];res[arm]=results
        by=b''.join(encode(x)+b'\n' for x in results)
        emit_bytes(folder/'flights.jsonl',by,verify)
        emit(folder/'index.json',dict(n=len(results),flights_sha256=sha(by),hashes=[r['record_sha256'] for r in results]),verify)
    return res
def emit_bytes(p,b,verify):
    if verify:check(p.read_bytes()==b,'artifact mismatch '+str(p))
    else:atom(p,b)
def emit(p,v,verify):
    emit_bytes(p,encode(v)+b'\n',verify)

def fit(root,arm,meta,cases,verify=False):
    folder=root/arm/'round_00';b=read(folder/'binding.json')
    check(b==binding(meta['id'],arm,'round_00',cases,None),'teacher binding')
    samples=[];keys=[];groups=[];sts=[];targets=[];skipped=[]
    held={c['case_id'][:-2] for c in cases if c['split']=='hold'}
    for c in cases:
        key=c['case_id']
        d,_=load_record(folder/'records'/(key+'.json.gz'),c,b)
        rows=d['labels']
        if len(rows)<2:
            skipped.append(key)
            continue
        keys.append(key);groups.append(key[:-2])
        samples.append(('r0_'+key,np.array([e[0] for e in rows],float),np.array([e[1] for e in rows],float)))
        sts.append(np.array([e[3] for e in rows],str))
        targets.append(np.array([e[2] for e in rows],float))
    in_hold=held.intersection(groups)
    check(in_hold and in_hold<set(groups),'no fitting data')
    view=Projection(samples,keys,groups,sts,targets,in_hold,1)
    rec=dict(experiment=meta['id'],fit_seed=SEED,variant='center17',repeated_scenarios=True,
             label_contract=dict(schema=pc.LABEL_CONTRACT,fit_mode='use_validated_executable_training_targets'),
             plan_data=[dict(binding=b['sha'],index_sha256=file_sha256(folder/'index.json'))],
             teacher=meta['teacher'],holdout_sha256=digest(sorted(held)),initial_data_sha256=view.signature,
             weighting=view.ledger,short_visits=skipped,arm=arm)
    if arm=='fixed':rec['geometry_lock']=LOCK
    return fit_projected(root/arm/'policy_v01.json',folder,view,rec,in_hold,skipped,verify)

def fit_projected(path,folder,view,rec,in_hold,skipped,verify):
    if not verify and not path.exists():
        m=pc.fit_policy(samples=view.samples,drag_model=teacher_model(),certifier_q_margin=Q,hidden=pc.HIDDEN,
                seed=SEED,fit_identity=rec,scenario_groups=view.groups,holdout_groups=sorted(in_hold),
                label_statuses=view.statuses,initial_case_keys=view.keys,training_targets=view.targets)
        pc.verify_policy(m,cfg=CFG);view.verify(m);save(path,m)
    policy=pc.verify_policy(read(path),cfg=CFG)
    check(policy['fit_identity']==rec and policy['seed']==SEED and policy['holdout_scenarios']==sorted(in_hold)
          and policy['drag_model']==teacher_model() and policy['training']==pc.TRAIN and policy['hidden']==pc.HIDDEN
          and policy['certifier_q_margin']==Q and policy['fit_cases']==sorted(x[0] for x in view.samples),'training identity')
    emit(folder/'weights.json',dict(ledger=view.ledger,counts=view.verify(policy),skipped=skipped),verify)
    return policy
def summary(q):
    good=[r for r in q if r['failure_category'] in ('COMPLETED_HIT','COMPLETED_MISS')]
    return dict(n=len(q),hit=sum(int(r['hit']) for r in q),rate=float(np.mean([r['hit'] for r in q])),
       categories=dict(Counter(x['failure_category'] for x in q)),mean_G=float(np.mean([r['G'] for r in q])),
       completed=len(good),range_mae_completed_km=float(np.mean([abs(r['dD_km']) for r in good])) if good else None,
       speed_mae_completed_mps=float(np.mean([abs(r['dV_mps']) for r in good])) if good else None,
       switches=sum(x['n_switches'] for x in q),worker_seconds=sum(r['wall_s'] for r in q),
       p50_s=float(np.median([r['wall_s'] for r in q])),p95_s=float(np.quantile([r['wall_s'] for r in q],.95)),
       attempted_fallback_events=sum(r['evidence_stats']['oracle_attempts'] for r in q),
       solver_calls=sum(sum(r['evidence_stats']['oracle_solver_calls'].values()) for r in q),
       physics_attempts=sum(r['evidence_stats']['physics_attempts'] for r in q))
def compare(q):
    a,b=q['fixed'],q['morph']
    check([z['case_id'] for z in a]==[z['case_id'] for z in b],'pairing failure')
    diffs=np.array([[int(y['hit'])-int(x['hit']),y['G']-x['G']] for x,y in zip(a,b,strict=True)])
    rng=np.random.default_rng(DESIGN['bootstrap_seed'])
    ci=np.quantile(diffs[rng.integers(0,len(a),(10000,len(a)))].mean(1),[.025,.975],axis=0)
    return dict(fixed=summary(a),morph=summary(b),pair=dict(n=len(a),only_fixed=int(sum(diffs[:,0]<0)),
        only_morph=int(sum(diffs[:,0]>0)),both=sum(bool(x['hit'] and y['hit']) for x,y in zip(a,b,strict=True)),
        neither=sum(bool(not x['hit'] and not y['hit']) for x,y in zip(a,b,strict=True)),
        delta_hit_pp=float(100*diffs[:,0].mean()),ci95_pp=(100*ci[:,0]).tolist(),
        delta_G=float(diffs[:,1].mean()),ci95_G=ci[:,1].tolist()))
def table(parts):
    f=io.StringIO(newline='');w=csv.writer(f,lineterminator='\n')
    w.writerow(['split','case_id','range_km','speed_mps','seed','dh','dv','k_lift','k_drag'])
    for split in ['fit','hold','dev']:
        for c in parts[split]:
            w.writerow([split,c['case_id'],c['target']['range_km'],c['target']['speed_mps']]+[c['scenario'][k] for k in ['seed','dh','dv','k_lift','k_drag']])
    return f.getvalue().encode()
def run(mode,out,workers,smoke):
    check(workers==96 if not smoke else 1<=workers<=8,'worker count')
    parts=cohort(smoke);meta=identity(parts,workers,smoke)
    verify=mode=='verify'
    out=out.resolve()
    for f,d in [('identity.json',meta),('cohorts.json',parts)]:emit(out/f,d,verify)
    emit_bytes(out/'targets.csv',table(parts),verify)
    if mode=='prepare':
        print('CENTER_PREPARED',meta['id'],meta['panels'],file_sha256(out/'targets.csv'),flush=True)
        return
    if not verify:
        check(not (out/'done.json').exists() and not (out/'STOP').exists(),'already finished or stopped')
        progress(out,'start',pid=os.getpid(),workers=workers,id=meta['id'])
    visits=parts['fit']+parts['hold']
    teachers=build_stage(out,meta,'round_00',visits,dict.fromkeys(ARMS),verify)
    n=len(parts['fit'])
    tr={arm:q[:n] for arm,q in teachers.items()};va={arm:q[n:] for arm,q in teachers.items()}
    report=dict(identity=meta['id'],teachers=compare(teachers),fit=compare(tr),hold=compare(va),test_access=False)
    emit(out/'teacher_report.json',report,verify)
    if not verify:progress(out,'fit',hits={a:summary(teachers[a])['hit'] for a in ARMS})
    models={a:fit(out,a,meta,visits,verify) for a in ARMS}
    students=build_stage(out,meta,'development_v01',parts['dev'],models,verify)
    final=dict(report,dev=compare(students),policies={a:m['sha256'] for a,m in models.items()},flights=2*(len(visits)+len(parts['dev'])))
    check(all(final[stage][a]['solver_calls']==0 for a in ARMS for stage in ('dev','teachers')),'solver')
    emit(out/'summary.json',final,verify)
    keys=['summary.json','identity.json','cohorts.json','targets.csv','teacher_report.json']+[
        a+'/'+f for a in ARMS for f in ['policy_v01.json','round_00/weights.json','round_00/index.json','development_v01/index.json']]
    receipt=dict(identity=meta['id'],flights=final['flights'],files={f:file_sha256(out/f) for f in keys},test_access=False)
    emit(out/'done.json',receipt,verify)
    if verify:
        print('VERIFIED_CENTER',meta['id'],final['flights'],flush=True)
    else:progress(out,'complete',dev=final['dev'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','train','verify'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=96)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    try:run(a.mode,a.out,a.workers,a.smoke)
    except BaseException:
        if a.mode=='train':progress(a.out,'error',trace=traceback.format_exc())
        raise
