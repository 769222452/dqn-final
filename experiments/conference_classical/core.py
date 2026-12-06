"""Offline OCP + TVLQR; online path contains no optimization or active safety filter.

The existing exact plant, aero table and Mission are imported unchanged. Fine-grid
scoring is performed *after* executing a proposed 3 s segment and cannot change
that segment's controls. Any failed case is retained and terminated.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import casadi as ca
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from certified_flight.aero import AeroDatabase, DomainExit
from certified_flight.mission import Mission
from certified_flight.plant import CompiledPlant
from certified_flight.surrogate import Features
from certified_flight.diagnostics import MARGIN_NAMES


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def make_world(protocol):
    mission = Mission(ROOT, protocol["mission"])
    db = AeroDatabase(ROOT / protocol["snapshot"], allowed_ids=[protocol["geometry"]])
    plant = CompiledPlant(mission, db)
    geometry = db.index[protocol["geometry"]]
    x = ca.MX.sym("x_fixed", 4)
    a = ca.MX.sym("a_fixed")
    coefficients = ca.DM(db.parameters[geometry])
    nxt, samples = plant.rk(x, a, 0., 0., coefficients, coefficients, .5, 0.)
    step = ca.Function("fixed_step", [x, a], [nxt, samples])
    jac = ca.Function("fixed_jac", [x, a], [ca.jacobian(nxt, x), ca.jacobian(nxt, a)])
    return mission, db, plant, geometry, step, jac


def clipped_command(command, previous, mission, db):
    limits = mission.data["limits"]
    lo = max(float(db.A[0]), limits["alpha_rad"][0], previous-limits["alpha_rate_radps"]*.5)
    hi = min(float(db.A[-1]), limits["alpha_rad"][1], previous+limits["alpha_rate_radps"]*.5)
    return float(np.clip(command, lo, hi))


def offline_plan(world, protocol, folder):
    """600 fixed-geometry multiple-shooting intervals; every RK stage constrained."""
    started = time.perf_counter()
    mission, db, plant, geometry, step, _ = world
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    spec = protocol["planning"]
    n = int(protocol["horizon_s"]/.5)
    x0 = np.asarray(mission.data["initial_state"]["x_h_V_gamma_s"], float)
    previous = float(mission.data["initial_state"]["alpha_rad"])
    scales = np.array([1e4, 1e3, .1, 1e5])
    alpha_scale = .05
    X = ca.MX.sym("X", 4, n+1)
    U = ca.MX.sym("U", n)
    xx, aa = ca.times(X, ca.repmat(ca.DM(scales), 1, n+1)), U*alpha_scale
    expressions, lower, upper = [], [], []

    def add(value, lo, hi):
        value = ca.vec(value)
        expressions.append(value)
        lower.extend([lo]*value.numel())
        upper.extend([hi]*value.numel())

    add(X[:, 0]-x0/scales, 0, 0)
    lim = mission.data["limits"]
    margin = spec["normalized_path_backoff"]
    for k in range(n):
        nxt, ss = step(xx[:, k], aa[k])
        add(X[:, k+1]-nxt/scales, 0, 0)
        for j, name, scale in ((0,"altitude_m",1e4),(1,"velocity_mps",1e3),(2,"gamma_rad",.1)):
            add((ss[j, :]-lim[name][0])/scale, margin, ca.inf)
            add((lim[name][1]-ss[j, :])/scale, margin, ca.inf)
        for j, name in ((4,"dynamic_pressure_pa_max"),(5,"heat_proxy_wm2_max"),(6,"load_factor_g_max")):
            add(1-ss[j, :]/lim[name], margin, ca.inf)
        add(ss[7, :]-db.M[0], margin, ca.inf)
        add(db.M[-1]-ss[7, :], margin, ca.inf)
        add((aa[k]-(previous if k == 0 else aa[k-1]))/(lim["alpha_rate_radps"]*.5), -1, 1)
    terminal = mission.data["terminal"]
    add((xx[0,-1]-terminal["altitude_m_min"])/1e4, 0, ca.inf)
    add((xx[1,-1]-terminal["velocity_mps_min"])/1e3, 0, ca.inf)
    add((xx[3,-1]-x0[3]-terminal["required_downrange_m_min"])/1e5, 0, ca.inf)
    variables = ca.vertcat(ca.vec(X), U)
    cost = -(xx[3,-1]-x0[3])/1e5
    options = {"print_time": False, "ipopt": {"print_level": 3, "max_iter": spec["max_iterations"],
        "tol": spec["tol"], "max_cpu_time": spec["max_cpu_time_s"], "mu_strategy": "adaptive",
        "bound_relax_factor": 0.}}
    print("building exact fixed-G42 OCP", flush=True)
    solver = ca.nlpsol("g42_reference", "ipopt", {"x": variables, "f": cost, "g": ca.vertcat(*expressions)}, options)
    # Deterministic physical initial guess. No evaluated RL/test trajectory used.
    f = Features(db, mission)
    warm_x, warm_u = [x0.copy()], []
    for k in range(n):
        c = {"x": warm_x[-1], "t": .5*k, "alpha_prev": previous,
             "source": geometry, "target": geometry, "fraction": 0., "rate": 0., "CL_des": .025}
        try:
            u = float(f.alpha_reference(c)[0])
        except DomainExit:
            u = previous
        nxt, _ = step(warm_x[-1], u)
        warm_x.append(np.asarray(nxt).ravel())
        warm_u.append(u)
        previous = u
    guess = np.r_[(np.asarray(warm_x)/scales).ravel(), np.asarray(warm_u)/alpha_scale]
    lbx = np.r_[np.full(4*(n+1), -np.inf), np.full(n, max(db.A[0],lim["alpha_rad"][0])/alpha_scale)]
    ubx = np.r_[np.full(4*(n+1), np.inf), np.full(n, min(db.A[-1],lim["alpha_rad"][1])/alpha_scale)]
    print("solving nominal reference", flush=True)
    result = solver(x0=guess, lbx=lbx, ubx=ubx, lbg=lower, ubg=upper)
    vec = np.asarray(result["x"]).ravel()
    x = vec[:4*(n+1)].reshape(n+1,4)*scales
    u = vec[4*(n+1):]*alpha_scale
    gg = np.asarray(result["g"]).ravel()
    violation = float(max(np.max(np.asarray(lower)-gg), np.max(gg-np.asarray(upper)), 0.))
    # Independently replay prescribed commands at both physical/scoring resolutions.
    replays = {}
    for dt in (.5, .1):
        state = x0.copy(); states = [state.copy()]; worst = np.inf
        for k in range(0,n,6):
            replay = plant.integrate(state, u[k:k+6], np.arange(7)*.5, geometry, geometry, 0., 0., dt)
            worst = min(worst, replay["min_margin"])
            state = replay["x"][-1]
            states.extend(replay["x"])
        replays[str(dt)] = {"range_km": float((state[3]-x0[3])/1000), "min_margin": float(worst),
                            "end_state": state.tolist()}
        if dt == .5:
            reference_x = np.asarray(states)
    stats = solver.stats()
    valid = (stats["return_status"] in ("Solve_Succeeded","Solved_To_Acceptable_Level") and
             violation <= 1e-6 and all(r["min_margin"] >= -1e-7 for r in replays.values()))
    np.savez_compressed(folder/"reference.npz", t=np.arange(n+1)*.5, x=reference_x, shooting_x=x, alpha=u)
    receipt = {"status": "VALID" if valid else "FAILED", "solver_status": stats["return_status"],
        "iterations": int(stats["iter_count"]), "constraint_violation": violation,
        "planned_range_km": float((x[-1,3]-x0[3])/1000), "replays": replays,
        "wall_s": time.perf_counter()-started, "reference_sha256": sha(folder/"reference.npz")}
    write(folder/"PLAN.json", receipt)
    print(json.dumps(receipt), flush=True)
    if not valid:
        raise RuntimeError("Offline reference failed; all solver evidence preserved")
    return receipt


def riccati_gains(A, B, Q, R, terminal):
    """Backward finite-horizon Riccati recursion in dimensionless coordinates."""
    P = np.asarray(terminal, float).copy()
    gains = np.zeros((len(A),1,Q.shape[0]))
    for k in range(len(A)-1,-1,-1):
        a,b = A[k], B[k]
        K = np.linalg.solve(R + b.T@P@b, b.T@P@a)
        gains[k] = K
        P = Q + a.T@P@a - a.T@P@b@K
        P = .5*(P+P.T)
    return gains


def build_gains(world, protocol, reference, r):
    *_, jac = world
    x, u = reference["x"], reference["alpha"]
    spec = protocol["tracking"]
    scales = np.asarray(spec["state_error_scales"])
    D, Di = np.diag(scales), np.diag(1/scales)
    us = spec["control_error_scale_rad"]
    aa, bb = [], []
    for state, ctrl in zip(x[:-1],u):
        a,b = jac(state,float(ctrl))
        aa.append(Di@np.asarray(a)@D)
        bb.append(Di@np.asarray(b)*us)
    Q = np.diag(spec["Q_diagonal"])
    K = riccati_gains(np.asarray(aa),np.asarray(bb),Q,np.array([[r]]),Q*spec["Q_terminal_multiplier"])
    return K


def command_block(world, protocol, reference, K, x, previous, start_slot):
    """One state observation every 3 s; predict six 0.5 s feedback commands."""
    mission, db, _, _, step, _ = world
    state = np.asarray(x,float).copy()
    scales = np.asarray(protocol["tracking"]["state_error_scales"])
    us = protocol["tracking"]["control_error_scale_rad"]
    controls = []
    for k in range(start_slot,start_slot+6):
        error = (state-reference["x"][k])/scales
        proposal = float(reference["alpha"][k] - us*(K[k]@error).item())
        control = clipped_command(proposal,previous,mission,db)
        controls.append(control)
        state = np.asarray(step(state,control)[0]).ravel()
        previous = control
    return np.asarray(controls)


def fly(world, protocol, reference, K, scenario, folder):
    started = time.perf_counter()
    mission, db, plant, geometry, _, _ = world
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    x = np.asarray(mission.data["initial_state"]["x_h_V_gamma_s"],float)
    x[:2] += [scenario["offset_h_m"],scenario["offset_V_mps"]]
    initial = x.copy()
    previous = float(mission.data["initial_state"]["alpha_rad"])
    states, times, controls, quantities, dense_margins, actual_margins = [x.copy()],[0.],[],[],[],[]
    outcome, G, failure = "INCOMPLETE",0.,None
    for start_slot in range(0,600,6):
        t = start_slot*.5
        u = command_block(world,protocol,reference,K,x,previous,start_slot)
        before = x.copy()
        # The .1 s check is passive scoring AFTER the actual segment. Never a filter.
        actual = plant.integrate(before,u,np.arange(7)*.5,geometry,geometry,0.,0.,.5)
        x = actual["x"][-1].copy()
        dense = plant.integrate(before,u,np.arange(7)*.5,geometry,geometry,0.,0.,.1)
        states.extend(actual["x"]); times.extend(t+np.arange(1,7)*.5); controls.extend(u)
        quantities.extend(actual["samples"][4:,4::5].T)
        dense_margins.append(dense["margins"]); actual_margins.append(actual["margins"])
        margins = np.minimum(dense["margins"],actual["margins"])
        violations = [name for name,v in zip(MARGIN_NAMES,margins) if v < -1e-7]
        if not np.isfinite(np.r_[x,margins]).all():
            outcome = "NUMERICAL_FAILURE"
        elif violations:
            outcome = "AERO_DOMAIN_EXIT" if any("mach" in v.lower() for v in violations) else "CONSTRAINT_VIOLATION"
        else:
            outcome = mission.outcome(t+3,x)
        G += mission.reward(float(x[3]-before[3]),outcome)["reward"]
        if outcome not in ("INCOMPLETE","SUCCESS"):
            failure = {"segment_start_s":t,"segment_end_s":t+3,"violations":violations,
                "dense_min_margin":dense["min_margin"],"actual_min_margin":actual["min_margin"],
                "recorded_after_execution":True,"control_modified_by_scoring":False}
            break
        previous = float(u[-1])
    arrays = folder/"trajectory.npz"
    np.savez_compressed(arrays,t=times,x=states,alpha=controls,quantities=quantities,
                        dense_margins=dense_margins,actual_margins=actual_margins)
    result = {"scenario":scenario,"method":"fixed_G42_offline_OCP_TVLQR","geometry":"ladder_00000",
        "completed":outcome=="SUCCESS","outcome":outcome,"t_end_s":float(times[-1]),
        "range_km":float((x[3]-initial[3])/1000),"G":float(G),"end_state":x.tolist(),
        "geometry_changes":0,"RL_calls":0,"online_OCP_calls":0,"lookahead_calls":0,
        "corrector_calls":0,"certifier_calls":0,"emergency_takeovers":0,
        "failure":failure,"min_margin":float(np.min(np.r_[dense_margins,actual_margins])),
        "wall_s":time.perf_counter()-started,"trajectory_sha256":sha(arrays)}
    write(folder/"summary.json",result)
    return result
