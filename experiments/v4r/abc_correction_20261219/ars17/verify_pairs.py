"""Read-only audit of complete ARS17 pairs. Run with python -B -m ars17.verify_pairs fit hold dev."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path


# Bind the recorded run, including its cohort hash, configuration and source hashes.
SEAL = "8c1eae5dd936021210384f494d839582e5bee1502f2b1727b13588ff9d545da5"
SEARCH = "a6f9d045838cd489954d71994347dc4ca8742c69d4e00ff5c08236ca893a6fc5"
V15 = "f1c24494561f89f02b7e07a1021c3c64147506c5950ebfd86c8dd311b89bcb4a"
SIZES = {"fit": 120, "hold": 40, "dev": 120}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        return json.load(stream)


def digest(obj):
    buf = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(buf.encode("utf-8")).hexdigest()


def setup(root):
    protocol = read(root / "protocol.json")
    panels = read(root / "cohorts.json")
    cfg = protocol["cfg"]
    require(digest(protocol) == SEAL and protocol["parent"] == V15, "unexpected run")
    require(digest(panels) == protocol["cohorts"] and {s: len(x) for s, x in panels.items()} == SIZES,
            "cohort mismatch")
    seeds = [case["scenario"]["seed"] for group in panels.values() for case in group]
    require(len(set(seeds)) == len(seeds), "repeated seed")
    require(protocol["oracle"] is protocol["lookahead"] is cfg["chain"]["true_ocp_fallback"] is False
            and cfg["execution"]["morph"]["transition_s"] == 8, "runtime changed")
    return panels, cfg


def model_check(final, design, frozen):
    require(digest(design) == SEARCH == frozen["search"] and frozen["source"] == V15
            and frozen["selected"] == "round04" and frozen["test_access"] is False, "search identity")
    model = {k: v for k, v in final.items() if k != "sha256"}
    require(digest(model) == final["sha256"] == frozen["policy"], "final policy hash mismatch")
    require(model["seed"] == 17 and model["fit_identity"]["arm"] == "morph"
            and "geometry_lock" not in model["fit_identity"], "unexpected geometry lock")
    bias, theta = frozen["original"], frozen["theta"]
    require(len(theta) == len(bias) == 6 and all(type(x) in (int, float) and abs(x) <= 1 for x in theta),
            "invalid final iterate")
    offset = [x * scale for x, scale in zip(theta, design["spec"]["scale"])]
    require(offset == frozen["bias_shift"] and model["correction_head"][-1] == frozen["final"]
            == [x + dx for x, dx in zip(bias, offset)], "final bias mismatch")
    # Restore just the allowed differences. The fixed v15 hash authenticates every other weight and field.
    expected = dict(parent=V15, source=SEARCH, offset=offset, fit_identity_role="parent pretraining")
    if any(offset):
        require(model.pop("direct_search", None) == expected, "search provenance")
    else:
        require(final["sha256"] == V15, "zero update changed v15")
    model["correction_head"] = model["correction_head"][:-1] + [bias]
    require(digest(model) == V15, "frozen v15 parameters changed")
    return dict(model, sha256=V15), offset


def nearest(levels, value):
    distances = [abs(x - value) for x in levels]
    cutoff = min(distances) + 1e-12
    return next(i for i, d in enumerate(distances) if d <= cutoff)


def requests(data, policy, actions):
    plans, req, exe = data["plans"], data["requests"], data["execution"]
    require(len(plans) == (len(exe) + 15) // 16 and len(req) == (len(exe) + 3) // 4, "request count")
    lo, hi = policy["bounds"]
    for i, (t, u) in enumerate(plans):
        require(t == 48 * i and len(u) == 6 and all(l <= x <= h for x, l, h in zip(u, lo, hi)),
                f"plan bounds or clock at {t}")
        if i:
            require(all(abs(x - y) <= d + 1e-12 for x, y, d in zip(u, plans[i-1][1], policy["delta"])),
                    f"correction exceeds delta at {t}")
    levels, deltas = actions["morph_levels"], actions["cl_levels"]
    cl_min, cl_max = actions["cl_clip"]
    for j, q in enumerate(req):
        u = plans[j // 4][1]
        cap = q["capped"]
        require(q["t"] == 12 * j and q["cycle"] == j // 4 + 1 and q["morph"] is True
                and q["retained"] == u and cap[3:] == u[3:] and min(cap[:3]) > 0
                and cap[:3] == [min(x, max(cap[:3])) for x in u[:3]], f"request state at {12*j}")
        w = u[3 + sum(q["t"] >= t for t in policy["phases"])]
        iw = nearest(levels, w)
        a = q["action"]
        require(math.isfinite(q["continuous_cl"]) and type(a) is int and 0 <= a < len(deltas) * len(levels)
                and a % len(levels) == iw
                and q["continuous_w"] == w and q["requested_w"] == levels[iw]
                and q["delta_cl"] == deltas[a // len(levels)], f"action mapping at {12*j}")
        # The log begins after the initial CL update. Both flights must match through 48 s.
        cl = exe[4*j]["cl_target"]
        require(cl_min <= cl <= cl_max, f"CL bounds at {12*j}")
        if j:
            prev = exe[4*j-1]["cl_target"]
            require(a // len(levels) == nearest(deltas, q["continuous_cl"] - prev)
                    and cl == min(cl_max, max(cl_min, prev + q["delta_cl"])), f"CL update at {12*j}")
        require(all(e["requested_w"] == levels[iw] and e["cl_target"] == cl for e in exe[4*j:4*j+4]),
                f"request/execution mismatch at {12*j}")


def execution(data):
    row, steps, exe = data["row"], data["steps"], data["execution"]
    stats, table = row["evidence_stats"], data["certified_cl_values"]
    require(0 < len(steps) == len(exe) == stats["attempted_steps"] <= 400, "execution count")
    require(data["start_index"] == 1262 and exe[0]["source"] == data["start_index"], "initial geometry")
    channels = Counter()
    switches = 0
    for j, (x, e) in enumerate(zip(steps, exe)):
        last = j == len(exe) - 1
        require(len(x) == 13 and e["t"] == 3*j and x[:2] == [e["t"], e["end"]]
                and x[6:11] == [e["cl_target"], e["requested_w"], e["source"], e["target"], e["switches"]]
                and all(type(v) is int and 0 <= v < 2091 for v in x[8:10])
                and e["switches"] - switches in (0, 1)
                and x[12] == e["reason"] == (row["reason"] if last else None), f"execution at {3*j}")
        index = e["certified_index"]
        if e["committed"] is True:
            require(e["end"] == e["t"] + 3 and type(index) is int and 0 <= index < len(table)
                    and e["certified_cl"] == table[index] and e["channel"], f"certificate at {3*j}")
            channels[e["channel"]] += 1
        else:
            require(e["committed"] is False and last and e["end"] == e["t"] and switches == e["switches"]
                    and index is e["certified_cl"] is e["channel"] is None, "invalid uncommitted step")
        switches = e["switches"]
    require(stats["committed_steps"] == sum(channels.values()) and switches == row["n_switches"]
            and dict(channels) == stats["channels"] == row["channels"], "execution totals")
    require(stats["oracle_attempts"] == stats["oracle_accepted"] == 0
            and stats["oracle_solver_calls"] == {"pre": 0, "post": 0}
            and "TRUE_DUAL_OCP_ON_DEMAND" not in channels, "OCP evidence")


def outcome(data, target):
    row, last = data["row"], data["steps"][-1]
    stats = row["evidence_stats"]
    distance, speed = last[5] / 1000, last[3]
    dr, dv = distance - target["range_km"], speed - target["speed_mps"]
    require(row["range_km"] == distance and row["V_end"] == speed and row["h_end"] == last[2]
            and row["target"] == target["name"] and row["target_range_km"] == target["range_km"]
            and row["target_speed_mps"] == target["speed_mps"]
            and row["dD"] == row["dD_km"] == dr and row["dV"] == row["dV_mps"] == dv, "endpoint")
    margins = stats["minimum_margins"]
    count = stats["actual_truth_violation_steps"]
    truth = count > 0
    require(type(count) is int and 0 <= count <= stats["committed_steps"]
            and row["exception"] is None and row["numerical_failure"] is False
            and not stats.get("nonfinite_executed_samples") and row["physical_violation"] is truth
            and row["min_margin"] == last[11] and bool(margins) == bool(stats["committed_steps"])
            and (not margins or abs(min(margins.values()) - last[11]) <= 1e-7)
            and (min(margins.values(), default=0) < -1e-7) == truth, "truth evidence")
    complete = last[1] == 1200 and last[12] == "END" and not truth and stats["committed_steps"] == 400
    hit = complete and abs(dr) <= 5 and abs(dv) <= 25
    reward = -4.0
    if complete:
        category = "COMPLETED_HIT" if hit else "COMPLETED_MISS"
        reward = 1.0 if hit else -min(3.0, 0.5 * math.log2(max(1.0, math.hypot(dr / 5, dv / 25))))
    elif truth and last[12] == "TRUTH_VIOLATION":
        category = "PHYSICAL_CONSTRAINT_VIOLATION"
    else:
        require(not truth, "unexpected truth violation reason")
        category = {"NOT_CERTIFIED": "CERTIFICATION_REJECTED",
                    "OUT_OF_DOMAIN:DomainExit": "AERODYNAMIC_MODEL_DOMAIN_EXIT"}.get(last[12])
        if last[12].startswith("EXECUTION_REFUSED:"):
            category = "EXECUTION_REJECTED"
    require(category and row["failure_category"] == category and row["t_end"] == last[1]
            and row["feasible"] is complete and row["failed"] is row["total_failure"] is (not complete)
            and row["hit"] is hit and row["G"] == row["G_end"] and abs(row["G"] - reward) <= 1e-12,
            "terminal classification or reward")
    return hit, reward, not complete, truth


def flight(root, role, case, policy, cfg, protocol=SEAL):
    seed = case["scenario"]["seed"]
    z = read(root / "flights" / role / f"{seed}.json.gz")
    data = z["data"]
    row = data["row"]
    ctrl = row["controller"]
    require(z["role"] == role and z["protocol"] == protocol and z["case"] == case and z["digest"] == digest(data)
            and row["seed"] == seed and row["scenario_id"] == case["scenario_id"]
            and row["case_id"] == case["case_id"], "case or record identity")
    require(z["model"] == ctrl["policy_sha256"] == policy["sha256"] and ctrl["kind"] == row["method"] == "student"
            and ctrl["geometry"] is None and ctrl["morph"] is True and ctrl["cycles"] == len(data["plans"])
            and ctrl["certifier_q_margin"] == policy["certifier_q_margin"] and data["labels"] == [], "controller")
    execution(data)
    requests(data, policy, cfg["actions"])
    return data, outcome(data, case["target"])


def check_pair(a, b):
    require(a["plans"][0] == b["plans"][0] and a["certified_cl_values"] == b["certified_cl_values"],
            "initial plan or certificate table mismatch")
    for key, count in (("requests", 4), ("steps", 16), ("execution", 16)):
        require(a[key][:count] == b[key][:count], f"initial {key} differ")


def audit(root, split, cases, models, cfg, protocol=SEAL):
    pairs = []
    for case in cases:
        try:
            a, old = flight(root, "v15", case, models[0], cfg, protocol)
            b, new = flight(root, "final", case, models[1], cfg, protocol)
            check_pair(a, b)
            pairs.append((old, new))
        except Exception as exc:
            raise ValueError(f"{case['case_id']}: {exc}") from exc
    summary = dict(split=split, pairs=len(pairs), initial_matches=len(pairs))
    for role, rows in zip(("v15", "final"), zip(*pairs)):
        hits, rewards, failures, violations = zip(*rows)
        summary[role] = dict(hits=sum(hits), mean_G=math.fsum(rewards) / len(rows),
                             failures=sum(failures), violations=sum(violations))
    summary.update(gained=sum(y[0] and not x[0] for x, y in pairs), lost=sum(x[0] and not y[0] for x, y in pairs),
                   mean_delta_G=math.fsum(y[1]-x[1] for x, y in pairs) / len(pairs),
                   new_failures=sum(y[2] and not x[2] for x, y in pairs),
                   new_violations=sum(y[3] and not x[3] for x, y in pairs))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", choices=tuple(SIZES), nargs="+")
    splits = parser.parse_args().splits
    require(len(set(splits)) == len(splits), "duplicate split")
    root = Path(os.environ["ARS17_ROOT"]).resolve()
    panels, cfg = setup(root)
    final = read(root / "policies" / "final.json")
    parent, offsets = model_check(final, read(root / "search_design.json"), read(root / "frozen.json"))
    reports = [audit(root, s, panels[s], (parent, final), cfg) for s in splits]
    print(json.dumps(dict(verified=True, protocol=SEAL, v15=V15, final=final["sha256"],
                          offset=offsets, results=reports), allow_nan=False))


if __name__ == "__main__":
    main()
