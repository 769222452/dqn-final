"""Early17's online selector on a supplied, verified morphing student and L2 case."""
import math

from .contract import c, ca, pc, np, check, prior
from .arm import FIXED
from .learn import check_arm
from ars17 import verify_pairs as audit
from ars17.engine import equivalent
from certified_flight.transition import Transition


def _inputs(case, p, rule):
    pc.verify_policy(p, cfg=c.CFG)
    fit = p["fit_identity"]
    check_arm(p)
    check(p["seed"] == fit["fit_seed"] == c.SEED and p["certifier_q_margin"] == c.Q
          and p["drag_model"] == c.teacher_model(), "wrong student identity")
    seed = case["scenario"]["seed"]
    check(type(seed) is int and case["scenario"] == c.asdict(c.scenario("L2", seed, c.CFG))
          and case["scenario_id"] == f"L2_{seed}"
          and case["target"]["name"] == case["target_id"] == case["case_id"], "wrong L2 case")
    if rule == {"mode": "base"}:
        return
    check(not FIXED, "geometry selector unavailable for a fixed actor")
    if rule.get("mode") == "forced":
        check(set(rule) == {"mode", "name"} and rule["name"] in prior.ACTIONS, "unknown schedule")
        return
    check(rule.get("mode") == "learned" and set(rule) == {"mode", "setting", "heads"}
          and set(rule["heads"]) == set(map(str, prior.TIMES)), "unknown selector or clock")
    setting = rule["setting"]
    check(type(setting["k"]) is int and setting["k"] > 0 and type(setting["wait"]) is bool
          and math.isfinite(setting["threshold"]) and setting["threshold"] >= 0, "selector setting")
    for t in prior.TIMES:
        names = rule["heads"][str(t)]["names"]
        check(len(set(names)) == len(names)
              and all(m in prior.ACTIONS and prior.ACTIONS[m][0] == t for m in names),
              "wrong schedule clock")


def simulate(case, p, rule):
    """Use the original relay and process-local hook without touching its pinned case table."""
    check(not FIXED, "refinement relay is morph-only")
    _inputs(case, p, rule)
    c.clear()
    with prior.isolated(rule) as log:
        actors = []

        def build(env, policy):
            actor = prior.Relay(env, policy, rule, log)
            actors.append(actor)
            return actor

        d = ca.fly(case, c.NET, p, True, student=build)
        d.update(trace=actors[0].trace, relay=ca.json_value(log))
    return d


def _transitions(d):
    """Reconstruct 8 s blends on the actual 3 s clock, including a refused last attempt."""
    tr = Transition(d["start_index"], d["start_index"], duration=8.)
    switches = 0
    for e in d["execution"]:
        if e["committed"]:
            switches += int(tr.command(e["target"], e["t"]))
            tr.settle(e["end"])
        check((tr.source, tr.target, switches) == (e["source"], e["target"], e["switches"]),
              "geometry transition drift")


def _decisions(d, case, p, rule):
    old, lift, x0 = d["relay"]["lift"]
    initial = c.core(False)["x0"].copy()
    initial[0] += case["scenario"]["dh"]
    initial[1] += case["scenario"]["dv"]
    check(old == lift and np.array_equal(initial, x0), "initial state or lift changed")
    a, first = c.CFG["actions"], d["requests"][0]
    dc = a["cl_levels"][audit.nearest(a["cl_levels"], first["continuous_cl"] - lift)]
    check(first["delta_cl"] == dc and np.clip(lift + dc, *a["cl_clip"]) == d["execution"][0]["cl_target"],
          "first lift action")

    active = prior.resolve(rule["name"]) if rule["mode"] == "forced" else None
    prev = pc.U0
    lo, hi = np.asarray(p["bounds"])
    delta = np.asarray(p["delta"])
    heads = [[np.asarray(w, float) for w in p[n]] for n in ("plan_head", "correction_head")]
    distance, speed = case["target"]["range_km"], case["target"]["speed_mps"]
    for i, ((t, plan), (clock, obs, raw)) in enumerate(zip(d["plans"], d["trace"], strict=True)):
        x = np.asarray(obs)
        check(t == clock == i * 48 and x.shape == (pc.OBS_DIM,) and np.isfinite(x).all()
              and np.array_equal(x[-6:], prev) and raw == plan, "trace memory or intervention")
        h, v, gamma, s, cl, w = d["steps"][16*i-1][2:8] if i else [*x0, lift, 0.]
        state = [(h-40000.)/1e4, (v-2400.)/800., gamma/.1, t/1200.,
                 (distance-(s-x0[3])/1000.)/1000., (v-speed)/500.]
        check(np.allclose(x[:6], state, atol=1e-12, rtol=0)
              and obs[11:13] == [distance/1000., speed/1000.]
              and obs[15:18] == [w, 10.*cl, 0.] and obs[18] in (0., 1.) and obs[22] == w
              and obs[19:22] == [float(j == pc.phase(t, p["phases"])) for j in range(3)],
              "observation inconsistent with flight")
        mu, sd = pc.feature_scale(p, initial=not i)
        z = pc.forward(heads[int(i > 0)], ((x-mu)/sd)[None, :])[0][0]
        expected = np.clip(prev + pc.squash(z, -delta, delta), lo, hi) if i else pc.squash(z, lo, hi)
        check(np.allclose(raw, expected, atol=1e-10, rtol=1e-10), "student proposal drift")
        prev = np.asarray(plan)
        active = prior.decide(rule, t, x, prev, active)
    return active


def _selector(d, active):
    log = d["relay"]
    end = d["execution"][-1]["t"]
    check(log["active"] == active and log["clock"] == end and log["weight"] == prior.weight(active, end),
          "wrong intervention")
    samples = log["samples"]
    check(log["touched"] == len(samples) and log["different"] == sum(z[4] != z[5] for z in samples),
          "selector counts")
    last = 0.
    for t, mach, cl, current, nominal, picked in samples:
        check(last <= t <= end and t % 3 == 0 and prior.weight(active, t) > 0.
              and d["requests"][int(t//12)]["requested_w"] == 0., "wrong selector gate")
        check(math.isfinite(mach) and math.isfinite(cl)
              and all(type(k) is int and 0 <= k < 2091 for k in (nominal, picked))
              and (current is None or type(current) is int and 0 <= current < 2091),
              "invalid selector sample")
        last = t


def validate(d, case, p, rule):
    """Check the certification receipts, student replay and the realized intervention."""
    check(not FIXED, "refinement relay is morph-only")
    _inputs(case, p, rule)
    r = ca.validate_record(d, case, c.NET, p["sha256"], True)
    c.validate_outcome(r, cfg=c.CFG)
    check(r["level"] == "L2" and r["seed"] == case["scenario"]["seed"]
          and r["scenario_id"] == case["scenario_id"] and d["labels"] == []
          and not {"teacher_sha256", "teacher_s", "teacher_cycles"}.intersection(r["controller"]),
          "wrong case or teacher use")
    audit.execution(d)
    audit.requests(d, p, c.CFG["actions"])
    audit.outcome(d, case["target"])
    _transitions(d)
    _selector(d, _decisions(d, case, p, rule))
    return r


def check_prefix(d, b, t):
    """The observation and proposal at t precede the selector. Execution at t may diverge."""
    check(t in prior.TIMES, "invalid intervention clock")
    for attr, dt in (("steps", 3), ("execution", 3), ("requests", 12), ("trace", 48), ("plans", 48)):
        n = int(t)//dt + int(attr in ("trace", "plans"))
        # Slice each record separately. Early exits must match, including any refusal.
        check(d[attr][:n] == b[attr][:n], "counterfactual prefix drift " + attr)


def replay(d, b):
    """Compare scientific outputs of two realizations of the same schedule."""
    equivalent(d, b)
