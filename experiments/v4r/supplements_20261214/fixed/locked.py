"""Fixed-geometry adapter for V4R. No monkey patches or changes to the original checkout."""
from __future__ import annotations
import os, sys, json, hashlib, time
from pathlib import Path
from copy import deepcopy
from collections import Counter
from functools import lru_cache
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['V4R_SOURCE']).resolve()
REF=Path(os.environ['V4R_REFERENCE']).resolve()
BASE=ROOT/'experiments/v4r/full_dagger_convergence_20261210'
os.chdir(ROOT)
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(BASE)]
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
for k in ('TARGET_RL_LIBRARY','AOA_OBJECTIVE','AOA_SURROGATE','AOA_SAFETY_VARIANT','CF_RUNTIME'):
    os.environ.pop(k,None)
os.environ['TARGET_RL_CONFIG']='configs/v4r_decision_restart_s23.yaml'
os.environ['CERTIFIED_FLIGHT_REQUIRE_COMPILED']='1'
import numpy as np
from target_rl import config
from target_rl.plan_identity import file_sha256,content_hash,source_identity,runtime_versions,dependency_manifest
from target_rl.plan_evidence import RecordedChainFlight, flight_result, json_value
from target_rl.chain import core
from target_rl.joint_plan import JointController
from target_rl.scenario import Scenario,Target
from target_rl.v4r import policy_control as pc, paired_evidence as audit
from target_rl.v4r.contracts import validate
from target_rl.v4r.drag_residual import LearnedDrag, LearnedDragController
import driver as base
import v4r_learned_drag as paired
from convergence import assess
SEED=17
LOCK='F8D_01351'
COMMIT='eb80a4c2300c3b4a03027e4e57617ae98ae38067'
PC='strong_pc_fixed'
NET='dagger_fixed_s17'
LABEL='fixed_relabel'
CFG=config.load()
P=base.protocol()
Q=P['certifier_q_margin']
TFILE=ROOT/P['teacher_model']
def check(test,message):
    if not test:raise ValueError(message)
def read(p):return audit.strict_json(Path(p).read_text(encoding='utf-8'))
def encode(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def cases(name):
    check(name in ('train','dev'),'training/development only')
    cs=read(HERE/(name+'.json'))
    audit.validate_manifest(cs,[NET])
    old=read(REF/'identity.json')
    key=old['scenario_cohorts']['17'] if name=='train' else old['development_cohort_sha256']
    first=80000 if name=='train' else 90000
    check(len(cs)==800 and content_hash(cs)==key and
          {c['scenario']['seed'] for c in cs}==set(range(first,first+400)),name+' cohort mismatch')
    return cs
@lru_cache(None)
def teacher_model():
    return paired._load_model(TFILE,'df3c52361d45896cd96ad4e70e0e3ec6c3b0e777b2d457a01ea0479f71e4fe2f')
def identity():
    validate(CFG)
    old=read(REF/'identity.json')
    check(file_sha256(REF/'identity.json')=='bbd287a5aa41e950a03fbb89a6f4cb34697338caac7770623ff19fe00fac9d78','original experiment identity')
    src=source_identity(ROOT);ph=dependency_manifest(CFG,ROOT,active_only=True)
    check(src['source_clean'] and src['commit']==COMMIT and src['tree']==old['source_tree'] and src['sha256']==old['source_files_sha256'],'source changed')
    check(ph==old['physical_dependencies'] and ph['candidate_count']==2091 and ph['candidate_mode']=='all','dependencies')
    check(CFG['chain']['true_ocp_fallback'] and not ph['runtime']['safety_options']['lookahead_enabled'],'frozen runtime')
    check(content_hash(CFG)==old['resolved_config_sha256'] and content_hash(P)==old['protocol_sha256'] and
          Q==.05 and P['workers']==44 and P['batch_flights']==800,'protocol drift')
    check(file_sha256(TFILE)==old['teacher_file_sha256'],'teacher drift')
    teacher=teacher_model()
    cohorts={s:cases(s) for s in ('train','dev')}
    paired._check_collect_overlap(cohorts['train'],{'drag_model':teacher},False)
    paired._refuse_fit_overlap(cohorts['dev'],{'drag_model':teacher})
    rt=runtime_versions()
    # ChainFlight binds CF_RUNTIME on first use. Record the effective runtime in both phases.
    rt['execution_environment']['CF_RUNTIME']=CFG['chain']['runtime']
    files={f.name:file_sha256(f) for f in HERE.iterdir() if f.is_file() and f.name!='SHA256SUMS'}
    record=dict(schema='v4r-fixed17/1',commit=COMMIT,tree=src['tree'],source_hash=src['sha256'],base_id=old['id'],
                config=CFG,protocol=P,code=files,base_driver={f.name:file_sha256(f) for f in BASE.glob('*.py')},
                physical=ph,teacher_sha256=teacher['sha256'],teacher_file=file_sha256(TFILE),runtime=rt,
                python=file_sha256(sys.executable),fixed=LOCK,morph=False,training_seed=SEED,
                cohorts={k:content_hash(v) for k,v in cohorts.items()},test_access=False,workers=44,
                limit='same 8-30 generations and v2 convergence; one fixed seed and one fixed PC on development',
                network='base 30-48-48-6 heads, three final entries forced to zero for actions, observations and teacher labels')
    record['id']=content_hash(record)
    return record
def runtime():
    env=core(False)['env']
    check(env.db.ids[env.start]==LOCK and env.oracle_enabled and env.lookahead_guard is None and
          len(set(env.db.candidates))==2091,'chain runtime mismatch')
    return env
def locked_plan(u):
    v=np.asarray(u,float)
    check(v.shape==(6,) and np.isfinite(v).all() and (v[3:]==0).all(),'nonzero or invalid fixed plan')
    return v
class Teacher(LearnedDragController):
    def __init__(self,env,model):
        check(not env.morph,'fixed teacher needs fixed plant')
        spec=dict(pc.SPEC,kind='legacy_pc_fixed',id='fixed_nn_teacher',model_sha256=model['sha256'],certifier_q_margin=Q)
        JointController.__init__(self,spec,env)
        self.learned=LearnedDrag(model);self.q_margin=Q;self.n_r=len(self.phases)+1
        check(not self.legacy.morph and self.legacy.strong and self.legacy._free(0)==[0,1,2],'fixed degrees of freedom')
    def _predict(self,env,u,*args,**kw):
        locked_plan(u)
        check(not env.morph and not env.w['drag'].morph,'teacher nominal copy not fixed')
        return super()._predict(env,u,*args,**kw)
class Student(pc.PolicyController):
    def __init__(self,env,policy):
        check(not env.morph and policy['fit_identity'].get('geometry_lock')==LOCK and policy['seed']==SEED,'wrong policy or permissions')
        super().__init__(env,policy)
    def plan(self,env):
        if self.u is not None:locked_plan(self.u)
        y=super().plan(env)
        check(y.shape==(6,) and np.isfinite(y).all(),'student output')
        y[3:]=0.
        return y
class FixedFlight(RecordedChainFlight):
    def __init__(self,case):
        super().__init__(Scenario(**case['scenario']),Target(**case['target']),False)
        self.log=[]
        check(self.w['w_levels']==[0.] and not self.w['drag'].morph and not self.phys,'incorrect fixed environment')
    def _chain_step(self,level):
        check(level is None and self.w_cur==0. and not self.morph,'unauthorized morph request')
        t0=self.t
        super()._chain_step(level)
        sim=core(False)['env']; tr=self.chain_state['transition']
        check(sim.db.fixed==sim.start==tr.source==tr.target and not tr.active(self.t) and self.n_switches==0 and
              sim.db.ids[sim.start]==LOCK,'physical lock failed')
        self.log.append([t0,self.t,*self.x,self.cl_t,self.w_cur,int(tr.source),int(tr.target),self.n_switches,self.min_margin,self.reason])
def fly(case,method,policy=None):
    t=time.perf_counter();sim=runtime();env=FixedFlight(case)
    check(method in (NET,PC,LABEL) and (method!=NET or policy is not None) and (method!=PC or policy is None),'invalid flight role')
    teacher=Teacher(env,teacher_model()) if method==LABEL else None
    actor=(JointController(dict(id='v4r_pc',kind='legacy_pc_fixed',phases=[400.,800.]),env) if method==PC
           else teacher if policy is None else Student(env,policy))
    plans=[];labels=[]
    while not env.done:
        if teacher is not None and env.t>=teacher.next_cycle-1e-9:
            prev=locked_plan(teacher.u if policy is None else (pc.U0 if actor.u is None else actor.u)).copy()
            obs=pc.observe(env,teacher.learned,prev)
            if policy is not None:
                teacher.u=prev.copy();teacher.legacy.u=prev.copy()
            teacher.prepare(env,label_diagnostics=True)
            detail=deepcopy(teacher.last_label_diagnostic)
            raw=locked_plan(teacher.u).copy()
            detail.update(raw_delta=(raw-prev).tolist(),label_role='correction' if labels else 'absolute_plan')
            target=pc._qualified_training_target(teacher,env,prev,detail,initial=not labels)
            locked_plan(target)
            pc.validate_label_record(obs,raw,target,detail['status'],detail,initial=not labels)
            labels.append([obs.tolist(),raw.tolist(),target.tolist(),detail['status'],json.loads(pc._label_trace_json(detail))])
        action=actor.action(env)
        if env.t%48==0:plans.append([env.t,locked_plan(actor.u).tolist()])
        env.step(action)
    sec=time.perf_counter()-t
    r=flight_result(env,sec)
    ctrl=dict(kind=method,cycles=actor.cycles,geometry=LOCK,morph=False)
    if policy is None:
        ctrl.update(predictions=actor.n_predictions,optimization_wall_s=actor.optimization_wall_s)
    else:
        ctrl.update(policy_sha256=policy['sha256'],inference_wall_s=actor.inference_wall_s)
    if teacher is not None:
        ctrl.update(teacher_sha256=teacher_model()['sha256'],teacher_cycles=teacher.cycles,teacher_s=teacher.optimization_wall_s)
    if method!=PC:ctrl['certifier_q_margin']=Q
    row=dict(r,method=method,case_id=case['case_id'],stratum=case['case_id'][-1],scenario_id=case['scenario_id'],controller=ctrl)
    return json_value(dict(row=row,steps=env.log,plans=plans,labels=labels,start_index=int(sim.start)))
def validate_record(d,case,method,actor_hash):
    r=d['row'];s=r['evidence_stats'];a=r['controller']
    check(r['case_id']==case['case_id'] and r['method']==method and a['kind']==method and a['geometry']==LOCK and
          a['morph'] is False and a.get('policy_sha256')==actor_hash and r['n_switches']==0,'case or actor mismatch')
    audit.check_row(r,case,CFG,*audit.validate_paired_config(CFG))
    check(len(d['steps'])==s['attempted_steps'] and d['steps'] and d['start_index']==runtime().start,'trace length or index')
    for j,x in enumerate(d['steps']):
        check(len(x)==13 and all(math_finite(v) for v in x[:-1]) and x[0]==3.*j and x[1]==min(3.*(j+1),r['t_end'])
              and x[7]==0 and x[8]==x[9]==d['start_index'] and x[10]==0 and
              x[-1]==(r['reason'] if j+1==len(d['steps']) else None),'trace mismatch')
    x=d['steps'][-1]
    check(x[2]==r['h_end'] and x[3]==r['V_end'] and x[11]==r['min_margin'] and x[1]==r['t_end'],'terminal mismatch')
    check(len(d['plans'])==a['cycles']==(len(d['steps'])+15)//16,'plan count')
    for j,(t,u) in enumerate(d['plans']):
        check(t==48*j,'bad clock')
        locked_plan(u)
    check(len(d['labels'])==(a['cycles'] if method==LABEL else 0),'missing teacher visits')
    if method==LABEL:
        check(a['teacher_sha256']==teacher_model()['sha256'] and a['teacher_cycles']==a['cycles'],'wrong teacher')
    for j,(obs,raw,target,st,detail) in enumerate(d['labels']):
        check(obs[-6:]==(pc.U0.tolist() if j==0 else d['plans'][j-1][1]) and obs[15]==obs[22]==0.,'previous plan or morph input changed')
        locked_plan(raw);locked_plan(target)
        pc.validate_label_record(np.array(obs),np.array(raw),np.array(target),st,detail,initial=(j==0))
    return r
def math_finite(x):
    import math
    return type(x) in (int,float) and math.isfinite(x)
