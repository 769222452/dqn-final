"""NDI of the unchanged fixed-G42 altitude dynamics; no active safety filter."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator, PPoly
from experiments.conference_classical import core as C


def select_inverse(curve, target, lo, hi, preferred):
    """All piecewise-cubic roots, including nonmonotone curves; no extrapolation."""
    roots = np.asarray(curve.solve(target, extrapolate=False))
    roots = roots[np.isfinite(roots) & (roots >= lo-1e-12) & (roots <= hi+1e-12)]
    roots = np.clip(roots,lo,hi)
    if len(roots):
        u = min(roots, key=lambda a:(abs(a-preferred),a))
        return float(u), True
    stationary = np.asarray(curve.derivative().roots(extrapolate=False))
    candidates = np.r_[lo,hi,curve.x,stationary]
    candidates = candidates[np.isfinite(candidates) & (candidates >= lo) & (candidates <= hi)]
    u = min(candidates,key=lambda a:(abs(float(curve(a))-target),abs(a-preferred),a))
    return float(u), False


def acceleration_command(x, xr, reference_hdd, T, zeta):
    eh = float(x[0]-xr[0])
    ev = float(x[1]*np.sin(x[2])-xr[1]*np.sin(xr[2]))
    return float(reference_hdd-2*zeta/T*ev-eh/T**2)


class Tracker:
    def __init__(self,world,reference,T,zeta):
        self.world,self.reference,self.T,self.zeta=world,reference,float(T),float(zeta)
        self.mission,self.db,self.plant,self.geometry,self.step,_=world
        self.c=self.plant._dm(self.geometry)
        self.mass=self.mission.data['model']['mass_kg']
        self.area=self.mission.data['model']['reference_area_m2']
        lim=self.mission.data['limits']
        self.lo=max(self.db.A[0],lim['alpha_rad'][0])
        self.hi=min(self.db.A[-1],lim['alpha_rad'][1])
        self.hdd_ref=np.array([self.hdd(x,a) for x,a in zip(reference['x'],reference['alpha'])])

    def hdd(self,x,alpha):
        rhs,_=self.plant._quantities_fn(x,float(alpha),0.,self.c,self.c)
        rhs=np.asarray(rhs).ravel()
        return float(rhs[1]*np.sin(x[2])+x[1]*np.cos(x[2])*rhs[2])

    def curve(self,x):
        # hdd = q*S/m*(CL*cos(gamma)-CD*sin(gamma)) - g + V^2/r*cos(gamma)^2.
        # The constant is obtained from the exact compiled RHS, retaining every
        # gravity/curvature convention. PCHIP is identical to the plant table.
        mach=float(x[1]/self.plant.atmosphere.speed_of_sound(float(x[0])))
        y=self.db.curves(mach,[self.geometry])[0]
        pc=PchipInterpolator(self.db.A,y,axis=0,extrapolate=False)
        rhs,qty=self.plant._quantities_fn(x,float(self.lo),0.,self.c,self.c)
        rhs,qty=np.asarray(rhs).ravel(),np.asarray(qty).ravel()
        sg,cg=np.sin(x[2]),np.cos(x[2])
        scale=qty[0]*self.area/self.mass
        coeff=scale*(pc.c[:,:,0]*cg-pc.c[:,:,1]*sg)
        hdd_at_lo=rhs[1]*sg+x[1]*cg*rhs[2]
        constant=hdd_at_lo-scale*(qty[4]*cg-qty[5]*sg)
        coeff[-1]+=constant
        return PPoly(coeff,self.db.A,extrapolate=False)

    def block(self,x,previous,start_slot):
        state=np.array(x,float,copy=True)
        controls,diagnostics=[],[]
        predicted_domain_exit=False
        for k in range(start_slot,start_slot+6):
            desired=acceleration_command(state,self.reference['x'][k],self.hdd_ref[k],self.T,self.zeta)
            try:
                if predicted_domain_exit:raise C.DomainExit('Previous predicted state left support')
                curve=self.curve(state)
                proposed,reachable=select_inverse(curve,desired,self.lo,self.hi,self.reference['alpha'][k])
            except C.DomainExit:
                # No extrapolated inverse; a passive score will detect an actual
                # exit after the segment. This fallback does not invoke OCP.
                proposed,reachable=previous,False
                predicted_domain_exit=True
            u=C.clipped_command(proposed,previous,self.mission,self.db)
            diagnostics.append([desired,self.hdd(state,u),proposed,u,float(reachable),
                                float(abs(u-proposed)>1e-12),float(predicted_domain_exit)])
            controls.append(u)
            state=np.asarray(self.step(state,u)[0]).ravel()
            previous=u
        return np.asarray(controls),np.asarray(diagnostics)


def fly(world,protocol,tracker,scenario,folder):
    started=time.perf_counter()
    mission,db,plant,geometry,_,_=world
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    x=np.array(mission.data['initial_state']['x_h_V_gamma_s'],float)
    x[:2]+=[scenario['offset_h_m'],scenario['offset_V_mps']]
    initial=x.copy();previous=float(mission.data['initial_state']['alpha_rad'])
    states,times,controls,quantities,dm,am,diagnostics=[x.copy()],[0.],[],[],[],[],[]
    outcome,G,failure='INCOMPLETE',0.,None
    feedback_seconds=0.
    for slot in range(0,int(protocol['horizon_s']/.5),6):
        t=slot*.5
        tick=time.perf_counter();u,diag=tracker.block(x,previous,slot)
        feedback_seconds+=time.perf_counter()-tick
        before=x.copy()
        actual=plant.integrate(before,u,np.arange(7)*.5,geometry,geometry,0.,0.,.5)
        x=actual['x'][-1].copy()
        # Scoring only AFTER execution: cannot veto or change this command.
        dense=plant.integrate(before,u,np.arange(7)*.5,geometry,geometry,0.,0.,.1)
        states.extend(actual['x']);times.extend(t+np.arange(1,7)*.5);controls.extend(u)
        quantities.extend(actual['samples'][4:,4::5].T)
        dm.append(dense['margins']);am.append(actual['margins']);diagnostics.extend(diag)
        margins=np.minimum(dense['margins'],actual['margins'])
        violations=[name for name,v in zip(C.MARGIN_NAMES,margins) if v < -1e-7]
        if not np.isfinite(np.r_[x,margins]).all():outcome='NUMERICAL_FAILURE'
        elif violations:outcome='AERO_DOMAIN_EXIT' if any('mach' in v.lower() for v in violations) else 'CONSTRAINT_VIOLATION'
        else:outcome=mission.outcome(t+3,x)
        G+=mission.reward(float(x[3]-before[3]),outcome)['reward']
        if outcome not in ('INCOMPLETE','SUCCESS'):
            failure={'segment_start_s':t,'segment_end_s':t+3,'violations':violations,
                     'dense_min_margin':dense['min_margin'],'actual_min_margin':actual['min_margin'],
                     'recorded_after_execution':True,'control_modified_by_scoring':False}
            break
        previous=float(u[-1])
    arrays=folder/'trajectory.npz'
    np.savez_compressed(arrays,t=times,x=states,alpha=controls,quantities=quantities,
                        dense_margins=dm,actual_margins=am,feedback_diagnostics=diagnostics)
    diagnostic=np.asarray(diagnostics)
    result={'scenario':scenario,'method':'fixed_G42_offline_OCP_NDI','geometry':protocol['geometry'],
      'T_s':tracker.T,'zeta':tracker.zeta,'completed':outcome=='SUCCESS','outcome':outcome,
      't_end_s':float(times[-1]),'range_km':float((x[3]-initial[3])/1000),'G':float(G),'end_state':x.tolist(),
      'geometry_changes':0,'RL_calls':0,'TVLQR_calls':0,'online_OCP_calls':0,'lookahead_calls':0,
      'corrector_calls':0,'certifier_calls':0,'emergency_takeovers':0,'failure':failure,
      'min_margin':float(np.min(np.r_[dm,am])),
      'unreachable_acceleration_slots':int(np.sum(diagnostic[:,4]==0)),
      'slew_limited_slots':int(np.sum(diagnostic[:,5])),
      'predicted_domain_exit_slots':int(np.sum(diagnostic[:,6])),
      'feedback_wall_s':feedback_seconds,'wall_s':time.perf_counter()-started,
      'trajectory_sha256':C.sha(arrays)}
    C.write(folder/'summary.json',result)
    return result
