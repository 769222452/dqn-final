"""Crossing and case ordering are determined without outcome data."""
from dataclasses import asdict
from itertools import product

from experiments.v4r.teacher_pairs32_20261216.protocol import check, dump, sha

TARGET_DRAW = 16121620
DISTURBANCES = tuple(range(16121640, 16121648))
SPEC = dict(schema="crossdiag/1", target_seed=TARGET_DRAW, disturbance_seeds=DISTURBANCES,
            policy="v09_seed17", update=False, test=False, common_morph=True,
            scope="diagnostic_only", crossing=["SS","TT"], panel=["ST","TT"],
            previous=["SS","TS"], historical_tt="repeat_and_compare", period_s=48,
            label_archive="all training R9 visits, including excluded labels",
            task_level="L2", uncertainty="paired target and disturbance resampling within strata",
            bootstrap_seed=16121673, draws=10000, holdout="fourth target in F and M, last two environments")


def grid(targets, scenes, strata):
    out = []
    for label in ("F", "M"):
        for i, (d, v) in enumerate(targets[label][:4]):
            name = f"cx_{label}{i+1}"
            for j, scene in enumerate(scenes):
                out.append(dict(
                    case_id=f"cx_{i+1}_{j+1}_{label}", stratum=strata[label],
                    scenario_id=f"L2_{scene['seed']}", scenario=scene.copy(),
                    target_id=name, target=dict(name=name, range_km=d, speed_mps=v)))
    verify_grid(out)
    return out


def verify_grid(cases):
    ids, coords, environments, pairs = set(), {}, {}, set()
    for c in cases:
        k, t, s = c["case_id"], c["target_id"], c["scenario_id"]
        p, u = c["target"], c["scenario"]
        check(k not in ids and (t,s) not in pairs, "duplicate cell")
        check(t == p["name"] and t == f"cx_{k[-1]}{k.split('_')[1]}" and
              u["level"] == "L2" and u["seed"] in DISTURBANCES and
              s == f"L2_{u['seed']}" and u["seed"] == DISTURBANCES[int(k.split('_')[2])-1],
              "case identity")
        ids.add(k)
        pairs.add((t,s))
        x = (p["range_km"], p["speed_mps"])
        check(coords.setdefault(t,x) == x and environments.setdefault(s,dump(u)) == dump(u),
              "inconsistent shared factor")
    check(set(coords) == {f"cx_{g}{i}" for g in "FM" for i in range(1,5)} and
          len(set(coords.values())) == len(environments) == 8 and
          pairs == set(product(coords,environments)), "incomplete crossing")


def make_cases(cfg, train):
    from target_rl.scenario import scenario
    from target_rl.v4r import paired_design as cells
    from target_rl.v4r.contracts import STRATA
    from experiments.v4r.paired_admission_20261216 import cohorts
    cohorts._check_ranges(cfg)
    reserved = [*cells.TRAIN.values(),cells.DEV,(cohorts.FRESH_START,cohorts.RESERVED_TEST[1]),
                *cfg["v4r"]["splits"].values(),
                *(v for k,v in cfg.get("seeds",{}).items() if k != "training_runs")]
    check(not any(lo <= seed <= hi for lo,hi in reserved for seed in [*DISTURBANCES,TARGET_DRAW]),
          "reserved split overlap")
    check(cfg["disturbance"]["main_level"] == "L2", "unexpected disturbance")
    targets = cells._draw(cfg,TARGET_DRAW)
    scenes = [asdict(scenario("L2",s,cfg)) for s in DISTURBANCES]
    cases = grid(targets,scenes,STRATA)
    for column in ("case_id","target_id","scenario_id"):
        check(not {x[column] for x in train} & {x[column] for x in cases},"training overlap")
    def xy(x):
        return x["target"]["range_km"],x["target"]["speed_mps"]
    check(not set(map(xy,train)) & set(map(xy,cases)), "training coordinates recur")
    return cases


def queue(panel, cases):
    verify_grid(cases)
    tasks = [("panel",x["case"],a) for x in panel for a in SPEC["panel"]]
    tasks += [("grid",c["case_id"],a) for c in cases for a in SPEC["crossing"]]
    check(len(tasks) == len(set(tasks)) == 192 and len({t[1] for t in tasks}) == 96,
          "unexpected denominator")
    return tasks


def verify_returns(rows, tasks):
    actual = [(x["group"], x["key"], x["arm"]) for x in rows]
    check(len(actual) == len(set(actual)) == len(tasks) and set(actual) == set(tasks),
          "duplicate, missing or unknown returns")


def compare_prefix(d, origin):
    # All 3 s execution receipts and all 12 s commands, including an early stop.
    return [key for key,n in (("steps",16),("execution",16),("requests",4),("plans",1))
            if d[key][:n] != origin[key][:n]]


def metrics(v, x, grade, raw, scale, j):
    from math import isfinite, sqrt
    check(all(len(a)==6 and all(isfinite(n) for n in a) for a in (v,x,raw,scale))
          and min(scale)>0, "bad plan or normalization")
    d = sqrt(sum(((p-q)/s)**2 for p,q,s in zip(v,x,scale))/6)
    return dict(index=j, t_s=48*j, status=grade,
                eligible=grade in ("ACCEPTED_IMPROVEMENT","FEASIBLE_HOLD"),
                clipped=raw!=v, student_equals_target=x==v,
                norm_rmse=d, target_sha=sha(dump(v)), student_sha=sha(dump(x)))
