"""Read-only numerical and evidence checks after the frozen baseline evaluation."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.conference_classical import core as C


def load(path):return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    out=ROOT/"runs/g42_classical_20261206"
    protocol=load(Path(__file__).with_name("PROTOCOL.json"))
    before=C.sha(out/"FROZEN.json")
    frozen=load(out/"FROZEN.json")
    assert frozen["tracker_sha256"]==C.sha(out/"frozen_tracker.npz")
    assert frozen["protocol_sha256"]==C.sha(Path(__file__).with_name("PROTOCOL.json"))
    assert frozen["development_sha256"]==C.sha(out/"DEVELOPMENT.json")
    assert frozen["identity_sha256"]==C.sha(out/"identity.json")
    identity=load(out/"identity.json")
    for path,digest in identity["files"].items():
        assert C.sha(ROOT/path)==digest,path
    mission,db,plant,geometry,step,jac=C.make_world(protocol)
    z=dict(np.load(out/"frozen_tracker.npz",allow_pickle=False))
    errors=[]
    for k in (0,12,90,180,300,450,590):
        x,u=z["x"][k],float(z["alpha"][k]);a,b=jac(x,u)
        # A 1e-7 rad perturbation loses digits when differencing a ~700 km
        # downrange coordinate. Five-point differences permit larger steps
        # without the O(h^2) truncation error of a two-point derivative.
        eps=[.1,.01,1e-4,.1]
        fd=[]
        for j,h in enumerate(eps):
            dx=np.zeros(4);dx[j]=h
            fd.append((-np.asarray(step(x+2*dx,u)[0]).ravel()+8*np.asarray(step(x+dx,u)[0]).ravel()
                       -8*np.asarray(step(x-dx,u)[0]).ravel()+np.asarray(step(x-2*dx,u)[0]).ravel())/(12*h))
        fd=np.asarray(fd).T
        du=1e-4
        fb=(-np.asarray(step(x,u+2*du)[0])+8*np.asarray(step(x,u+du)[0])
            -8*np.asarray(step(x,u-du)[0])+np.asarray(step(x,u-2*du)[0]))/(12*du)
        np.testing.assert_allclose(a,fd,rtol=3e-5,atol=2e-6)
        np.testing.assert_allclose(b,fb,rtol=3e-5,atol=2e-6)
        errors.append(float(max(np.max(abs(np.asarray(a)-fd)),np.max(abs(np.asarray(b)-fb)))))
    maximum_replay_error=0.
    checked=0
    failures=Counter()
    peaks=[]
    for summary in sorted((out/"development").glob("R_*/dev_*/summary.json"))+sorted((out/"evaluation").glob("*/summary.json")):
        data=load(summary); path=summary.with_name("trajectory.npz")
        assert data["trajectory_sha256"]==C.sha(path)
        tr=dict(np.load(path,allow_pickle=False));n=len(tr["alpha"])
        assert tr["x"].shape==(n+1,4) and len(tr["t"])==n+1 and n%6==0
        initial=np.asarray(mission.data["initial_state"]["x_h_V_gamma_s"],float)
        initial[:2]+=[data["scenario"]["offset_h_m"],data["scenario"]["offset_V_mps"]]
        np.testing.assert_array_equal(tr["x"][0],initial)
        assert data["geometry"]==protocol["geometry"] and data["geometry_changes"]==0
        for field in ("RL_calls","online_OCP_calls","lookahead_calls","corrector_calls","certifier_calls","emergency_takeovers"):
            assert data[field]==0
        lim=mission.data["limits"]
        assert np.all(tr["alpha"]>=max(db.A[0],lim["alpha_rad"][0])-1e-12)
        assert np.all(tr["alpha"]<=min(db.A[-1],lim["alpha_rad"][1])+1e-12)
        assert np.max(abs(np.diff(np.r_[mission.data["initial_state"]["alpha_rad"],tr["alpha"]])))<=lim["alpha_rate_radps"]*.5+1e-10
        for k in sorted(set((0,max(0,n-6)))):
            replay=plant.integrate(tr["x"][k],tr["alpha"][k:k+6],np.arange(7)*.5,geometry,geometry,0.,0.,.5)
            error=float(np.max(abs(replay["x"]-tr["x"][k+1:k+7])))
            maximum_replay_error=max(error,maximum_replay_error)
            assert error<1e-9
        minmargin=float(min(np.min(tr["dense_margins"]),np.min(tr["actual_margins"])))
        assert abs(minmargin-data["min_margin"])<1e-12
        if data["completed"]:
            assert tr["t"][-1]==300. and minmargin>=-1e-7
        else:
            assert data["failure"] is not None
            if "evaluation" in summary.parts:
                failures.update(data["failure"]["violations"])
                peaks.append({"scenario":data["scenario"]["scenario_id"],"failure":data["failure"],
                    "q_peak_pa":float(np.max(tr["quantities"][:,0])),
                    "mach_peak":float(np.max(tr["quantities"][:,3]))})
        checked+=1
    assert checked==68
    assert before==C.sha(out/"FROZEN.json")
    # Check nominal TVLQR recovers its reference without a spurious tracking error.
    nominal=dict(np.load(out/"evaluation/nominal/trajectory.npz"))
    np.testing.assert_allclose(nominal["x"],z["x"],atol=1e-7,rtol=1e-12)
    result={"status":"VERIFIED","cases_checked":checked,"jacobian_checks":len(errors),
        "max_jacobian_absolute_difference":max(errors),"max_replay_absolute_error":maximum_replay_error,
        "nominal_reference_recovered":True,"frozen_unchanged":True,
        "test_violation_counts":dict(failures),"test_failures":peaks,
        "source_assets_unchanged":True,"aero_mach_domain":[float(db.M[0]),float(db.M[-1])],
        "reference_minimum_path_margin":float(load(out/"plan/PLAN.json")["replays"]["0.1"]["min_margin"])}
    C.write(out/"NUMERICAL_VERIFICATION.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="test_failures"},indent=2))


if __name__=="__main__":main()
