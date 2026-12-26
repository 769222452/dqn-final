"""Check archived measurements, commands and labels without rerunning the controller."""
import math

from .contract import c, ca, check, np, pc
from .open_initial import initial_cl
from .refine_actor import _transitions
from .arm import FIXED
from ars17.verify_pairs import nearest
from certified_flight.diagnostics import MARGIN_NAMES
from target_rl.chain import _initial_cl as center_initial_cl
from target_rl.dynamics import Model
from target_rl.flight import law_cl
from target_rl.plan_evidence import SAMPLE_NAMES
from target_rl.scenario import Field, Target
from target_rl.v4r.paired_evidence import number


def _path(d, states, density, model):
    stats = d["row"]["evidence_stats"]
    n = stats["committed_steps"]
    peaks = stats.get("quantity_extrema")
    running = [1e9] + [x[11] for x in d["steps"]]
    if n < len(d["steps"]):
        check(np.array_equal(states[-1], states[-2]) and running[-1] == running[-2],
              "refusal changed state or margin")
    if not n:
        check(peaks == {}, "refusal with realized extrema")
        return
    check(isinstance(peaks, dict) and set(peaks) == set(SAMPLE_NAMES)
          and all(isinstance(v, list) and len(v) == 2 and all(map(number, v)) and v[0] <= v[1]
                  for v in peaks.values()), "missing or invalid truth extrema")
    # The normalized margins are monotone in their respective sample rows.
    # Their minima are determined exactly by the two extrema, including RK stages.
    plant = ca.runtime().ocp.plant
    bounds = np.array([peaks[k] for k in SAMPLE_NAMES])
    minima = plant.normalized_margins(bounds).min(axis=1)
    saved = stats["minimum_margins"]
    check(set(saved) == set(MARGIN_NAMES) and
          all(abs(saved[k]-x) <= 1e-12 for k, x in zip(MARGIN_NAMES, minima, strict=True))
          and abs(running[-1]-min(minima)) <= 1e-12, "truth extrema and margins disagree")
    check(np.all(np.diff(running) <= 0) and min(running[:-1]) >= -1e-7
          and (running[-1] < -1e-7) == d["row"]["physical_violation"]
          and stats["actual_truth_violation_steps"] == int(running[-1] < -1e-7),
          "running margin or first violation drift")
    h, v, gamma, s = states[:n+1].T
    radius, g = model.atm.R_earth, model.atm.g0
    energy = .5*v*v + g*radius*h/(radius+h)
    check(np.all(np.diff(s) > 0) and np.all(np.diff(energy) < 0), "range or energy drift")
    # Bound angular motion by the recorded maximum aerodynamic load and
    # gravity/curvature. This also catches jumps inside the global gamma box.
    vmin, vmax = peaks["V_mps"]
    rmin = radius + peaks["h_m"][0]
    check(vmin > 0 and rmin > 0, "invalid trajectory envelope")
    rate = (peaks["load_g"][1]*g + max(g*(radius/rmin)**2, vmax*vmax/rmin))/vmin
    check(np.all(abs(np.diff(gamma)) <= 3.*rate + 1e-12), "flight path angle jump")
    rho = density[:n+1] * np.array([model.atm.density(x) for x in h])
    q = .5*rho*v*v
    heat = model.heat_C*np.sqrt(rho/model.heat_Rn)*v**3
    mach = v/np.array([model.atm.speed_of_sound(x) for x in h])
    samples = np.vstack((h, v, gamma, s, q, heat, np.zeros_like(q), mach))
    # Load depends on unarchived controls. Never reconstruct its endpoint values.
    for i in (0, 1, 2, 3, 4, 5, 7):
        check(bounds[i, 0]-1e-6 <= samples[i].min() and samples[i].max() <= bounds[i, 1]+1e-6,
              "endpoint outside truth extrema " + SAMPLE_NAMES[i])
    margin = plant.normalized_margins(samples).min(axis=0)
    check(np.all(np.asarray(running[1:n+1]) <= np.minimum(margin[:-1], margin[1:])+1e-10),
          "running margin exceeds endpoint margin")


def _labels(d, target, policy, states, density, pressure, lift):
    """Bind teacher visits to the preceding student state, memory and retained plan."""
    if not d["labels"]:
        return
    lo, hi = pc.bounds(c.CFG)
    if policy:
        heads = [[np.asarray(w) for w in policy[k]] for k in ("plan_head", "correction_head")]
    distance, speed = target.range_km, target.speed_mps
    qmax = c.CFG["mission"]["limits"]["dynamic_pressure_pa_max"]
    for i, (obs, raw, _, _, detail) in enumerate(d["labels"]):
        t, retained = d["plans"][i]
        j = 16*i
        h, v, gamma, s = states[j]
        cl, w = d["steps"][j-1][6:8] if i else (lift, 0.)
        x = [(h-40000.)/1e4, (v-2400.)/800., gamma/.1, t/1200.,
             (distance-(s-states[0, 3])/1000.)/1000., (v-speed)/500.,
             (density[j]-1.)/.1, (pressure[4*i]/qmax-.9)/.1]
        phase = pc.phase(t, pc.SPEC["phases"])
        check(np.allclose(obs[:8], x, atol=1e-12, rtol=0.) and
              abs(obs[10]-(density[max(0, j-4)]-1.)/.1) <= 1e-12 and
              obs[11:13] == [distance/1000., speed/1000.] and obs[15:18] == [w, 10.*cl, 0.] and
              obs[18] in (0., 1.) and obs[19:22] == [float(k == phase) for k in range(3)]
              and (i or obs[8:10] == [0., 0.]), "label observation inconsistent with execution")
        prev = obs[-6:]
        accepted, count = detail["accepted_candidates"], detail["candidate_count"]
        check(detail["t"] == t and detail["initial_plan"] == prev and detail["final_plan"] == raw
              and type(accepted) is type(count) is int and 0 <= accepted <= count
              and (accepted or raw == prev) and np.all((lo <= raw) & (raw <= hi)),
              "teacher correction trace")
        status = ("ACCEPTED_IMPROVEMENT" if accepted and raw != prev else
                  "FEASIBLE_HOLD" if detail["base_feasible"] is True and
                  detail["stop_reason"] in ("ITERATION_BUDGET", "NO_ACCEPTABLE_STEP") else "FAILED_HOLD")
        check(detail["teacher_status"] == status, "teacher status drift")
        clip = detail["clip_validation"]
        if clip["performed"]:
            check(clip["target_range_km"] == distance and clip["target_speed_mps"] == speed,
                  "wrong clipped-label target")
        if policy:
            mean, std = pc.feature_scale(policy, initial=not i)
            z = pc.forward(heads[int(i > 0)], ((np.asarray(obs)-mean)/std)[None, :])[0][0]
            plan = (np.clip(prev + pc.squash(z, -pc.DELTA, pc.DELTA), lo, hi)
                    if i else pc.squash(z, lo, hi))
            if FIXED:
                plan[3:] = 0.
            check(np.allclose(retained, plan, atol=1e-12, rtol=0.), "labelled student plan drift")


def _fixed_commands(d, policy, deltas):
    """Audit fixed action IDs and the geometry lock on every recorded step."""
    lo, hi = pc.bounds(c.CFG)
    if policy is not None:
        check(policy["fit_identity"].get("geometry_lock") == ca.LOCK, "missing fixed lock")
    for i, (t, u) in enumerate(d["plans"]):
        check(t == 48*i and np.all(lo <= u) and np.all(u <= hi) and not np.any(u[3:]),
              "invalid fixed plan")
        if policy is not None and i:
            check(np.all(np.abs(np.asarray(u)-d["plans"][i-1][1]) <= pc.DELTA+1e-12),
                  "fixed correction exceeds bounds")
    for j, req in enumerate(d["requests"]):
        idx = req["action"]
        check(req["morph"] is False and req["continuous_w"] == req["requested_w"] == 0.
              and type(idx) is int and 0 <= idx < len(deltas) and req["delta_cl"] == deltas[idx]
              and req["retained"] == d["plans"][j//4][1] and not np.any(req["capped"][3:]),
              "fixed command or action ID drift")
    check(d["start_index"] == 1262 and d["row"]["n_switches"] == 0 and
          all(e["source"] == e["target"] == 1262 and e["requested_w"] == e["switches"] == 0
              for e in d["execution"]), "fixed geometry changed during execution")


def validate(d, case, policy, *, legacy_center=False):
    """Called after schema/clock checks on both new flights and sealed archives."""
    cfg = c.CFG
    seed = case["scenario"]["seed"]
    sc = c.scenario("L2", seed, cfg)
    check(case["scenario"] == c.asdict(sc) and case["scenario_id"] == f"L2_{seed}", "scenario drift")
    _transitions(d)
    h, v, gamma, s = cfg["mission"]["initial_state"]
    states = np.array([[h+sc.dh, v+sc.dv, gamma, s]] + [x[2:6] for x in d["steps"]])
    field = Field(sc, cfg)
    density = np.array([field(x) for x in states[:, 3]])
    model = Model(cfg)
    _path(d, states, density, model)
    target = Target(**case["target"])
    lift = center_initial_cl(target) if legacy_center else initial_cl(target)
    a = cfg["actions"]
    deltas, levels = a["cl_levels"], [0.] if FIXED else a["morph_levels"]
    if FIXED:
        _fixed_commands(d, policy, deltas)
    qmax, prot = cfg["mission"]["limits"]["dynamic_pressure_pa_max"], cfg["protection"]
    pressure = []
    cl = lift
    for j, req in enumerate(d["requests"]):
        x, kr = states[4*j], density[4*j]
        q = .5*model.atm.density(x[0])*kr*x[1]**2
        pressure.append(q)
        plan = d["plans"][j//4][1]
        cap = [min(r, (1.-c.Q)*kr) for r in plan[:3]]
        k = pc.phase(12*j, pc.SPEC["phases"])
        command = law_cl(model, x, q, cap[k], qmax, prot["kp"], prot["kg"]) + cfg["execution"]["kg"]*x[2]
        check(np.allclose(req["capped"][:3], cap, atol=1e-12, rtol=0.) and
              abs(req["continuous_cl"]-command) <= 1e-12, f"density cap or continuous lift at {12*j}")
        ic, iw = nearest(deltas, command-cl), nearest(levels, plan[3+k])
        cl = min(a["cl_clip"][1], max(a["cl_clip"][0], cl+deltas[ic]))
        check(req["action"] == ic*len(levels)+iw and
              all(abs(e["cl_target"]-cl) <= 1e-12 for e in d["execution"][4*j:4*j+4]),
              f"lift or morph mapping at {12*j}")
    _labels(d, target, policy, states, density, pressure, lift)
