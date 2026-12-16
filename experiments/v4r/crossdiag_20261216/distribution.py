"""Reconstruct the original 800 training coordinates and audit the provenance of F/M."""
from collections import Counter, defaultdict
import numpy as np
from scipy.spatial import ConvexHull
from target_rl.v4r.paired_design import design, TRAIN as SEEDS
from target_rl.v4r.contracts import region,_inside_batch
from experiments.v4r.teacher_pairs32_20261216.protocol import check,sha,dump,TRAIN


def distribution(cfg,groups,grid):
    orig,identity=design(cfg,SEEDS[17],"collect")
    check(identity["cases_sha256"]==sha(dump(orig))==TRAIN,"training cases changed")
    check({x["case_id"] for x in orig}==set(groups),"wrong cases")
    scenes=defaultdict(list)
    for x in orig:
        key=x["case_id"]
        check(x["scenario_id"]==groups[key]["scenario"] and key[-1]==groups[key]["stratum"],"wrong scene")
        scenes[sha(dump(x["scenario"]))].append(key[-1])
    check(len(scenes)==400 and all(sorted(g)==["F","M"] for g in scenes.values()),"scene pairing")
    r=region(cfg)
    sources={"sha256":sha(dump(r)),"path":cfg["v4r"]["region_file"]}
    points={}
    for name,morph in (("fixed",False),("morph",True)):
        samples=[x for x in r["rows"] if x["morph"] is morph]
        valid=[v for v in samples if v["feasible"]]
        xy=np.array([(v["range_km"],v["V_end"]) for v in valid],float)
        hull=ConvexHull(xy)
        check(len(valid)==r["feasible"][name] and
              {tuple(q) for q in xy[hull.vertices]}==set(map(tuple,r[name+"_hull"])),
              "unverified hull vertices")
        points[name]=xy
        sources[name]=dict(attempts=len(samples),feasible=len(valid),vertices=len(hull.vertices),
                           outcomes=dict(Counter(v["reason"] for v in samples)),
                           channels=dict(Counter(ch for v in valid for ch in v["channels"])),
                           polygon=r[name+"_hull"],endpoints=xy.tolist())
    width=np.array([cfg["hit"]["range_km"],cfg["hit"]["speed_mps"]])
    xy=np.array([(x["target"]["range_km"],x["target"]["speed_mps"]) for x in orig])
    check(len(set(map(tuple,xy)))==800,"duplicate train targets")
    fixed=_inside_batch(r["fixed_hull"],xy)
    morph=_inside_batch(r["morph_hull"],xy)
    cover={}
    for k,pts in points.items():
        cover[k]=(np.max(abs(xy[:,None,:]-pts[None,:,:])/width,axis=2)<=1).any(axis=1)
    overlap=cover["fixed"]|cover["morph"]
    for i,x in enumerate(orig):
        f=x["case_id"].endswith("_F")
        check(bool(fixed[i])==f and (f or morph[i]),"classification mismatch")
    check(not set(map(tuple,xy)) & {(x["range_target"],x["speed_target"]) for x in grid},
          "new target overlap")
    check(not set(g["scenario"] for g in groups.values()) & {x["scenario"] for x in grid},
          "new environment overlap")
    info=dict(train=TRAIN,distinct_targets=len(xy),distinct_scenarios=len(scenes),empirical=sources,
              grid_cells=identity["coverage"],cell_width=identity["cell_width_km_mps"],
              fixed_proximity=int(cover["fixed"].sum()),morph_proximity=int(cover["morph"].sum()),
              any_proximity=int(overlap.sum()),area_warning="Sampling strata only")
    table={x["case_id"]:dict(target_range_km=x["target"]["range_km"],
           target_speed_mps=x["target"]["speed_mps"],inside_historical_fixed=bool(fixed[i]),
           inside_historical_morph=bool(morph[i]),near_fixed_endpoint=bool(cover["fixed"][i]),
           near_morph_endpoint=bool(cover["morph"][i])) for i,x in enumerate(orig)}
    return info,table
