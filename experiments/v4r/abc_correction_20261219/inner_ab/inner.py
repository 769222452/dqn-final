"""Isolated execution-layer comparison. Use LABEL_SRC and INNER_OUT, never a formal training folder."""
import os, sys, time, json, gzip, hashlib, platform, subprocess, argparse, traceback
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from collections import Counter
BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE))
import launch
from app import core_pilot as cp
from target_rl import chain
from target_rl.plan_evidence import json_value,flight_result
from target_rl.v4r.validation import validate_outcome
from experiments.v4r.paired_admission_20261216 import actors as ac
from certified_flight.build import ROOT,runtime_config,build_flight
from certified_flight.certification import Certifier
from certified_flight.environment import CertifiedFlightEnvironment
from certified_flight.mission import Mission
from certified_flight.aero import AeroDatabase
from certified_flight.objectives import contract
from certified_flight.plant import CompiledPlant
from certified_flight.surrogate import PhysicalBaseline,SurrogateController
from certified_flight.truth import TruthPlant
from certified_flight.state import STATE_FIELDS
from certified_flight.transition import Transition
import numpy as np, casadi, scipy
OUT=Path(os.environ['INNER_OUT']).resolve()
CO=OUT.parent/'core_local_plan1/cohorts.json'
V8=BASE/'evidence/legacy/morph/policy_v08.json'
ACTORS={'v8':V8, 'v1':OUT.parent/'verified_39752422/grow/morph/policy_v01.json'}
raw=lambda p:json.loads(p.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
pack=lambda o:json.dumps(json_value(o),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def require(ok,*args):
    if not ok:raise RuntimeError(str(args))
require(sha(CO.read_bytes())=='4c47986c6a4816d7947a47d4f0498e45caf89ae3bf1a613efbc4c83ba15dc206','cohort')
require(sha(V8.read_bytes())=='df2ea05ed0e6380e33804eb0875af04604e5216dfc88eab2be154f83d08f7454','v8')
cases=raw(CO)['panels']['witness']
os.environ['CF_RUNTIME']=chain.runtime_path()
rt=runtime_config(ROOT)
require(not rt['safety_options']['lookahead_enabled'] and rt['safety_options']['constraint_aware_post_enabled'] and cp.CFG['chain']['true_ocp_fallback'],'underlying chain')
cache={}
def state(arm):
    if arm in cache:return cache[arm]
    chain._quiet_certification()
    run=OUT/'scratch'/str(os.getpid())/arm
    if arm in 'AB':
        env,cert=build_flight(run,'v4c',config=rt)
        require(isinstance(env.controller,SurrogateController),'surrogate')
    else:
        cfg=deepcopy(rt['physical'])
        opts=deepcopy(rt['safety_options'])
        opts['constraint_aware_post_enabled']=arm=='C'
        m=Mission(ROOT,cfg['mission'])
        db=AeroDatabase(ROOT/cfg['snapshot'],candidate_mode=cfg.get('candidate_mode','file'))
        plant=CompiledPlant(m,db)
        controller=PhysicalBaseline(db,m,contract(cfg))
        # This object supplies only the physical identity required by the environment.
        # There is no solve() method. A call into a true solver would fail loudly.
        identity=SimpleNamespace(db=db,m=m,cfg=cfg['ocp'])
        env=CertifiedFlightEnvironment(plant,controller,cfg,identity,opts,ood_physics_fallback=False)
        tag=dict(label='physical-'+arm,physical=cfg,safety_options=opts,controller='PhysicalBaseline')
        cert=Certifier(env,run/'proofs',tag,memo=rt['exact_integration_memo'],retry_options=rt['dead_end_retry'])
        require(not hasattr(env.oracle,'solve') and type(env.controller)==PhysicalBaseline,'unexpected solver')
    cert.tag.update(diagnostic_arm=arm,allow_true_ocp=arm=='A')
    env.oracle_enabled=arm=='A'
    env.event_sink=env.artifact_sink=None
    env.truth=TruthPlant(env.ocp.plant,rt['physical']['start_geometry'])
    require((env.post_corrector is not None)==(arm!='D') and env.lookahead_guard is None,'guard')
    require(len(set(env.db.candidates))==len(env.db.ids)==2091 and env.transition.duration==8 and
            len(env.cl_actions)==19 and env.cfg['ocp']['audit_dt_s']==.1,'physical')
    result=dict(env=env,certifier=cert,fields=STATE_FIELDS,x0=env.x.copy(),alpha0=float(env.alpha))
    cache[arm]=result
    return result

def install(arm):
    c=state(arm)
    chain._CORE[chain.runtime_path(),False]=c
    cert=c['certifier']
    cert.cache.clear()
    cert.retry_records.clear()
    cert.oracle_events.clear()
    c['env'].oracle_events.clear()
    return c['env'],cert

def fly(arm,role,i,full=True):
    require(arm in list('ABCD'),'bad arm')
    case=cases[i]
    sim,cert=install(arm)
    policy=raw(ACTORS[role]) if role!='teacher' else None
    if policy:require(policy['sha256']=={'v8':cp.V8,'v1':cp.V1}[role],'policy')
    trace=[]
    orig=cert._execute
    def log(pool,a):
        res=orig(pool,a)
        info=res[2]
        require(info['actual_execution_reintegrated'] and info['precommit_audit']['valid']
                and info['execution_audit']['valid'] and info['execution_audit_dt_s']==.1,'audit')
        p=info['post_context']
        gen=info['generator']
        if arm in 'CD':
            for stage in ['pre','post']:
                require(info[stage+'_surrogate'].get('support_basis','').startswith('No learned coverage model'),'physical head')
        require(('post_correction' in info)==(arm!='D') or info['channel']=='TRUE_DUAL_OCP_ON_DEMAND','post')
        trace.append(dict(t=info['t_start_s'],M=info['planned_mach'],cl=info['CL_cmd'],cl_actual=info['executed_CL_mean'],
                    picked=gen.get('geometry_index'),selection=gen.get('selection'),feasible=gen['feasible_count'],
                    w=p.get('morph_level'),src=p['source'],dst=p['target'],alpha=info['plant']['alpha'],
                    f0=info['fraction_start'],f1=info['fraction_end'],locked=info['transition_locked'],
                    start=info['transition_started'],origin=info['transition_start_s'],
                    correction=info.get('post_correction',{}).get('status'),channel=info['channel']))
        return res
    cert._execute=log
    try:
        t=time.perf_counter()
        env=ac.Flight(case,True)
        actor=ac.Student(env,policy) if policy else ac.Teacher(env,ac.teacher_model())
        plans=[];labels=[]
        while not env.done:
            if not policy and env.t>=actor.next_cycle-1e-9:
                labels.append(ac._visit(env,actor,actor,initial=not labels))
            action=actor.action(env)
            if env.t%48==0:plans.append([env.t,ac._plan(actor.u,True).tolist()])
            env.step(action)
            if not full and env.t>=12:break
        dur=time.perf_counter()-t
        if not full:return dict(role=role,arm=arm,wall=dur,first=trace[0],end=env.t)
        r=flight_result(env,dur)
        r.update(case_id=case['case_id'],seed=case['scenario']['seed'],arm=arm,role=role,
                 policy=policy['sha256'] if policy else ac.teacher_model()['sha256'],
                 inner=type(sim.controller).__name__,true_solver=sim.oracle_enabled,
                 post=sim.post_corrector is not None,cycles=actor.cycles)
        data=json_value(dict(row=r,steps=env.log,execution=env.execution_log,plans=plans,labels=labels,
                             requests=actor.decision_log,trace=trace,case=case,start_index=int(sim.start),
                             certified_cl_values=sim.cl_actions))
        validate_outcome(r,cfg=cp.CFG)
        ac._check_steps(data,True,sim)
        ac._check_requests(data,True)
        validate(data)
        return data
    finally:
        cert._execute=orig

def validate(d):
    r=d['row']; st=r['evidence_stats'];arm=r['arm']
    require(r['hit']==(r['failure_category']=='COMPLETED_HIT'),'outcome')
    require(r['hit']==(r['feasible'] and r['t_end']==1200 and abs(r['dD_km'])<=5 and abs(r['dV_mps'])<=25),'terminal')
    require(len(d['trace'])==st['committed_steps'] and (arm=='A' or not any(st['oracle_solver_calls'].values())),'oracle')
    require((arm in 'CD')==(r['inner']=='PhysicalBaseline') and r['true_solver']==(arm=='A') and r['post']==(arm!='D'),'inner')
    tr=Transition(d['start_index'],d['start_index'],duration=8.)
    n=0
    for j,u in enumerate(d['trace']):
        t=3*j
        tr.settle(t)
        require(u['t']==t and u['locked']==tr.active(t),'locked',j,u)
        change=u['picked'] is not None and tr.command(u['picked'],t)
        n+=int(change)
        require((change,tr.source,tr.target,tr.fraction(t),tr.fraction(t+3))==
                (u['start'],u['src'],u['dst'],u['f0'],u['f1']),'transition',j,u)
        ex=d['execution'][j]
        if u['selection'] is not None:
            require(u['selection']==('DRAG_LEVEL_AT_CL' if ex['requested_w']>0 else 'MIN_CD_AT_CL'),'generator',j,u,ex)
        require(len(u['alpha'])==6 and u['w']==(ex['requested_w'] if ex['requested_w']>0 else None) and ex['committed'] and ex['switches']==n,'request',j,u,ex)
    require(n==r['n_switches'],'switches')
if __name__=='__main__' and sys.argv[1]=='smoke':
    for a in 'ABCD':
        print(a,fly(a,'v8',0,False),flush=True)
