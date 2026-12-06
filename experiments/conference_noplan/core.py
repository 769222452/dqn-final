"""Current-state flight-path-angle feedback. No plan/reference/future rollout."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from certified_flight.aero import AeroDatabase
from certified_flight.mission import Mission
from certified_flight.plant import CompiledPlant
from certified_flight.diagnostics import MARGIN_NAMES

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def make_world(p):
    mission=Mission(ROOT,p['mission'])
    db=AeroDatabase(ROOT/p['snapshot'],allowed_ids=[p['geometry']])
    return mission,db,CompiledPlant(mission,db),db.index[p['geometry']]

def invert_cl(pc,requested,lo,hi):
    low,high=float(pc(lo)),float(pc(hi))
    if high<=low:raise ValueError('Nonmonotone lift curve cannot use a single branch')
    target=float(np.clip(requested,low,high))
    if target==low:return float(lo),target,low<=requested<=high
    if target==high:return float(hi),target,low<=requested<=high
    return float(brentq(lambda a:float(pc(a))-target,lo,hi,xtol=1e-13)),target,True

class Controller:
    def __init__(self,world,gamma_deg,T):
        self.world=world;self.mission,self.db,self.plant,self.geometry=world
        self.gamma_deg=float(gamma_deg);self.gamma_set=float(np.deg2rad(gamma_deg));self.T=float(T)
        self.c=self.plant._dm(self.geometry)
        self.mass=self.mission.data['model']['mass_kg'];self.area=self.mission.data['model']['reference_area_m2']
        lim=self.mission.data['limits']
        self.lo=max(self.db.A[0],lim['alpha_rad'][0]);self.hi=min(self.db.A[-1],lim['alpha_rad'][1])
        self.max_step=lim['alpha_rate_radps']*.5

    def block(self,x,previous):
        mach=float(x[1]/self.plant.atmosphere.speed_of_sound(float(x[0])))
        curve=self.db.curves(mach,[self.geometry])[0,:,0]
        if not np.all(np.diff(curve)>0):raise ValueError('Nonmonotone G42 CL curve')
        pc=PchipInterpolator(self.db.A,curve,extrapolate=False)
        rhs,qty=self.plant._quantities_fn(x,float(previous),0.,self.c,self.c)
        rhs,qty=np.asarray(rhs).ravel(),np.asarray(qty).ravel()
        # Exact inversion of the original gamma equation, retaining its spherical
        # gravity and curvature terms. Only the CURRENT state is evaluated.
        gain=qty[0]*self.area/(self.mass*max(float(x[1]),1.))
        drift=rhs[2]-gain*qty[4]
        desired=(self.gamma_set-x[2])/self.T
        requested=(desired-drift)/gain
        goal,target,reachable=invert_cl(pc,requested,self.lo,self.hi)
        commands=[];diagnostics=[]
        for _ in range(6):
            u=float(np.clip(goal,max(self.lo,previous-self.max_step),min(self.hi,previous+self.max_step)))
            commands.append(u)
            diagnostics.append([self.gamma_set,desired,requested,target,goal,u,float(reachable),float(abs(u-goal)>1e-12)])
            previous=u
        return np.asarray(commands),np.asarray(diagnostics)

def fly(world,p,controller,scenario,folder):
    started=time.perf_counter();mission,db,plant,k=world
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    x=np.array(mission.data['initial_state']['x_h_V_gamma_s'],float)
    x[:2]+=[scenario['offset_h_m'],scenario['offset_V_mps']]
    x0=x.copy();previous=mission.data['initial_state']['alpha_rad']
    states,times,alpha,quantities,dm,am,diag=[x.copy()],[0.],[],[],[],[],[]
    G=0.;outcome='INCOMPLETE';failure=None;feedback_s=0.
    for slot in range(0,int(p['horizon_s']/.5),6):
        t=slot*.5;tick=time.perf_counter();commands,diagnostics=controller.block(x,previous)
        feedback_s+=time.perf_counter()-tick;before=x.copy()
        actual=plant.integrate(before,commands,np.arange(7)*.5,k,k,0.,0.,.5)
        x=actual['x'][-1].copy()
        # Passive evaluation AFTER executing. Never changes or rejects controls.
        dense=plant.integrate(before,commands,np.arange(7)*.5,k,k,0.,0.,.1)
        states.extend(actual['x']);times.extend(t+np.arange(1,7)*.5);alpha.extend(commands)
        quantities.extend(actual['samples'][4:,4::5].T);dm.append(dense['margins']);am.append(actual['margins']);diag.extend(diagnostics)
        margins=np.minimum(dense['margins'],actual['margins'])
        violations=[name for name,value in zip(MARGIN_NAMES,margins) if value < -1e-7]
        if not np.isfinite(np.r_[x,margins]).all():outcome='NUMERICAL_FAILURE'
        elif violations:outcome='AERO_DOMAIN_EXIT' if any('mach' in v.lower() for v in violations) else 'CONSTRAINT_VIOLATION'
        else:outcome=mission.outcome(t+3,x)
        G+=mission.reward(float(x[3]-before[3]),outcome)['reward']
        if outcome not in ['INCOMPLETE','SUCCESS']:
            failure={'segment_start_s':t,'segment_end_s':t+3,'violations':violations,
              'dense_min_margin':dense['min_margin'],'actual_min_margin':actual['min_margin'],
              'scoring_after_execution':True,'controls_changed_by_scoring':False};break
        previous=float(commands[-1])
    path=folder/'trajectory.npz'
    np.savez_compressed(path,t=times,x=states,alpha=alpha,quantities=quantities,dense_margins=dm,
                        actual_margins=am,feedback_diagnostics=diag)
    dd=np.asarray(diag)
    r={'scenario':scenario,'method':'fixed_G42_no_planning_gamma_feedback','geometry':p['geometry'],
      'gamma_set_deg':controller.gamma_deg,'T_s':controller.T,'completed':outcome=='SUCCESS','outcome':outcome,
      't_end_s':float(times[-1]),'range_km':float((x[3]-x0[3])/1000),'G':float(G),'end_state':x.tolist(),
      'min_margin':float(np.min(np.r_[dm,am])),'failure':failure,'geometry_changes':0,
      'offline_planning_calls':0,'reference_trajectory_reads':0,'online_OCP_calls':0,'RL_calls':0,
      'TVLQR_calls':0,'future_prediction_calls':0,'lookahead_calls':0,'certifier_calls':0,'corrector_calls':0,'emergency_takeovers':0,
      'unreachable_lift_slots':int(np.sum(dd[:,6]==0)),'slew_limited_slots':int(np.sum(dd[:,7])),
      'feedback_wall_s':feedback_s,'wall_s':time.perf_counter()-started,'trajectory_sha256':sha(path)}
    write(folder/'summary.json',r);return r
