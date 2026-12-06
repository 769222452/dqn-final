"""Small independent classical-baseline experiment; no training/cloud jobs."""
from __future__ import annotations
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import json
from pathlib import Path
import platform
import sys
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.conference_classical import core as C


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def identity(protocol_path):
    p = load(protocol_path)
    paths = [protocol_path,Path(__file__),Path(C.__file__),ROOT/p["mission"],
             ROOT/p["snapshot"]/"manifest.json",ROOT/p["snapshot"]/"aerodynamics/p2_grid.npz",
             ROOT/p["evaluation"]["scenarios"]]
    paths += list((ROOT/"src/certified_flight").glob("*.py"))
    paths += list((ROOT/"configs").glob("*"))
    return {"files":{str(path.relative_to(ROOT)):C.sha(path) for path in sorted(set(paths)) if path.is_file()},
            "python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform()}


def bind(path,value):
    if path.exists():
        if load(path) != value:
            raise RuntimeError("Existing experiment identity differs: "+str(path))
    else:
        C.write(path,value)


def choose_r(results):
    def key(item):
        rows = item["cases"]
        return (sum(r["completed"] for r in rows), np.mean([r["G"] for r in rows]),
                -abs(np.log10(item["R"])))
    return max(results,key=key)


def calibrate(world,protocol,out):
    reference = dict(np.load(out/"plan/reference.npz",allow_pickle=False))
    test = load(ROOT/protocol["evaluation"]["scenarios"])["test"]
    test_offsets = {(s["offset_h_m"],s["offset_V_mps"]) for s in test}
    dev = protocol["tracking"]["development_offsets_h_V"]
    assert not test_offsets.intersection(map(tuple,dev)), "Development/test overlap"
    results = []
    for r in protocol["tracking"]["R_candidates"]:
        K = C.build_gains(world,protocol,reference,r)
        folder = out/"development"/("R_%g"%r)
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/"gains.npz",K=K,R=r)
        cases = []
        for i,(dh,dv) in enumerate(dev):
            scenario = {"scenario_id":"dev_%02d"%i,"offset_h_m":dh,"offset_V_mps":dv,"split":"development"}
            result = C.fly(world,protocol,reference,K,scenario,folder/scenario["scenario_id"])
            cases.append(result)
            print("development R=%g %s %s %.6f km"%(r,scenario["scenario_id"],result["outcome"],result["range_km"]),flush=True)
        results.append({"R":r,"cases":cases})
    selected = choose_r(results)
    K = C.build_gains(world,protocol,reference,selected["R"])
    np.savez_compressed(out/"frozen_tracker.npz",K=K,R=selected["R"],**reference)
    C.write(out/"DEVELOPMENT.json",results)
    C.write(out/"FROZEN.json",{"selected_R":selected["R"],"freeze_time_unix":time.time(),
        "tracker_sha256":C.sha(out/"frozen_tracker.npz"),"development_sha256":C.sha(out/"DEVELOPMENT.json"),
        "protocol_sha256":C.sha(Path(__file__).with_name("PROTOCOL.json")),"test_results_used":False,
        "selection_rule":protocol["tracking"]["selection"],"identity_sha256":C.sha(out/"identity.json")})


def evaluate(world,protocol,out):
    frozen = load(out/"FROZEN.json")
    if frozen["tracker_sha256"] != C.sha(out/"frozen_tracker.npz"):
        raise RuntimeError("Frozen controller changed")
    reference = dict(np.load(out/"frozen_tracker.npz",allow_pickle=False))
    scenarios = load(ROOT/protocol["evaluation"]["scenarios"])
    rows = []
    for split,items in (("nominal",[scenarios["nominal"]]),("test",scenarios["test"])):
        for original in items:
            scenario = dict(original,split=split)
            result = C.fly(world,protocol,reference,reference["K"],scenario,out/"evaluation"/scenario["scenario_id"])
            rows.append(result)
            print("evaluation %d/41 %s %s %.6f km"%(len(rows),scenario["scenario_id"],result["outcome"],result["range_km"]),flush=True)
    C.write(out/"EVALUATION.json",{"frozen_sha256":C.sha(out/"FROZEN.json"),"cases":rows,
        "expected":41,"recorded":len(rows),"completed":sum(r["completed"] for r in rows)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("plan","calibrate","evaluate","all"))
    parser.add_argument("--out",type=Path,default=ROOT/"runs/g42_classical_20261206")
    args = parser.parse_args()
    protocol_path = Path(__file__).with_name("PROTOCOL.json")
    protocol = load(protocol_path)
    args.out.mkdir(parents=True,exist_ok=True)
    bind(args.out/"identity.json",identity(protocol_path))
    started = time.perf_counter()
    stages = ("plan","calibrate","evaluate") if args.stage == "all" else (args.stage,)
    world = C.make_world(protocol)
    for stage in stages:
        receipt = args.out/(stage.upper()+"_COMPLETE.json")
        if receipt.exists():
            print("Already complete: "+stage,flush=True)
            continue
        marker = args.out/(stage.upper()+"_STARTED.json")
        if marker.exists():
            raise RuntimeError("Review prior partial/failed stage before retry: "+stage)
        stage_start = time.perf_counter()
        C.write(marker,{"time_unix":time.time(),"identity_sha256":C.sha(args.out/"identity.json")})
        try:
            if stage == "plan": C.offline_plan(world,protocol,args.out/"plan")
            elif stage == "calibrate": calibrate(world,protocol,args.out)
            else: evaluate(world,protocol,args.out)
        except BaseException:
            C.write(args.out/(stage.upper()+"_ERROR.json"),{"traceback":traceback.format_exc(),"wall_s":time.perf_counter()-stage_start})
            raise
        C.write(receipt,{"wall_s":time.perf_counter()-stage_start,"time_unix":time.time()})
    print("Requested stages complete; wall_s=%.3f"%(time.perf_counter()-started),flush=True)


if __name__ == "__main__":
    main()
