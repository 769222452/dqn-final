"""Frozen diagnostic only. No fitting, test loading or publication to production."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import multiprocessing
import os
from pathlib import Path
import time
import traceback

from experiments.v4r.paired_admission_20261216 import actors as a
from experiments.v4r.paired_admission_20261216.contract import CFG, LABEL, runtime, teacher_model
from experiments.v4r.teacher_pairs32_20261216 import run as pair
from experiments.v4r.teacher_pairs32_20261216.protocol import (
    BINDING, INDEX, POLICY, check, compare_baseline, dump, read, sha)
from target_rl.plan_evidence import flight_result, json_value
from target_rl.plan_identity import content_hash
from target_rl.v4r import policy_control as pc
from .design import SPEC, compare_prefix, make_cases, metrics, queue, verify_returns

OLD_INDEX = "0bee12f90912481dd8dc8136f0ea1c8bdd8d3cf2bd74cab92c4b7e18d2be2618"
OLD_MANIFEST = "3c24489c4fa35397e6618b0b375b61a9fb67fb7fbd22bff23cc6cda3c354780c"
R0_INDEX = "113a239cafc6c7a36b27dff076f6483cc5e5897bf4ea251dfdb3dd6cc6f615c2"


def switch(case, policy):
    """S for t < 48. At the hand-off, use the student's actual plan as teacher memory."""
    t0 = time.monotonic()
    sim = runtime()
    env = a.Flight(case,True)
    s, t = a.Student(env,policy), a.Teacher(env,teacher_model())
    plans, labels = [], []
    while not env.done:
        if env.t >= t.next_cycle - 1.e-9:
            # _visit seeds BOTH teacher memories with the actor's previous plan.
            label = a._visit(env,t,s if env.t <= 48 else t,initial=not labels)
            if plans:
                check(label[0][-6:] == plans[-1][1], "wrong plan at hand-off")
            labels.append(label)
        actor = s if env.t < 48 else t
        action = actor.action(env)
        if env.t % 48 == 0:
            plans.append([env.t,actor.u.tolist()])
        env.step(action)
    result = flight_result(env,time.monotonic()-t0)
    ctrl = dict(kind=LABEL, cycles=len(plans), geometry=None, morph=True, certifier_q_margin=a.Q,
                schedule="ST", opening_policy_sha256=policy["sha256"], student_cycles=s.cycles,
                teacher_sha256=teacher_model()["sha256"], teacher_cycles=t.cycles,
                teacher_s=t.optimization_wall_s, inference_wall_s=s.inference_wall_s,
                teacher_action_cycles=t.cycles-1, handoff_reached=t.cycles>1)
    row = dict(result, method=LABEL, case_id=case["case_id"], stratum=case["case_id"][-1],
               scenario_id=case["scenario_id"], controller=ctrl)
    record = json_value(dict(row=row, steps=env.log, plans=plans, labels=labels,
        start_index=int(sim.start), requests=s.decision_log+t.decision_log, execution=env.execution_log,
        certified_cl_values=[float(x) for x in sim.cl_actions]))
    # Verify the original relabel contract with the opening student explicitly identified.
    ctrl = record["row"]["controller"]
    ctrl["policy_sha256"] = policy["sha256"]
    check(s.cycles==1 and len(s.decision_log)<=4 and all(x["t"]>=48 for x in t.decision_log),
          "handoff timing")
    check(all(plans[j][1] == labels[j][1] for j in range(1,len(labels))),"teacher action changed")
    return record


def get_record(meta, key, case):
    path, h, bind = meta
    log = pair.load(path/"records"/(key+".json.gz"), h)
    d = log["data"]
    check(log["sha256"] == sha(dump(d)) and d["batch"] == bind and
          d["case_sha256"] == content_hash(case) and d["row"]["case_id"] == key,
          "historical record association")
    return d


def fly(task, case, origin):
    group, key, arm = task
    s = time.monotonic()
    if arm == "ST":
        d = switch(case,pair.MODEL)
    else:
        d = a.fly(case,LABEL,pair.MODEL if arm=="SS" else None,True)
    row = a.validate_record(d,case,LABEL,None if arm=="TT" else POLICY,True)
    receipt = dict(group=group, key=key, arm=arm, experiment=pair.EID, outcome=row["failure_category"],
                   case_sha256=content_hash(case), hit=row["hit"], G=row["G"])
    if group=="panel":
        old = get_record(origin,key,case)
        a.validate_record(old,case,LABEL,None if arm=="TT" else POLICY,True)
        receipt["prefix_difference"] = compare_prefix(d,old)
        if arm=="TT":
            receipt["historical_difference"] = compare_baseline(d,old,0)
            if d["steps"] != old["steps"]:
                receipt["historical_difference"].append("steps")
        else:
            receipt["opening_label_match"] = d["labels"][0][:4] == old["labels"][0][:4]
    receipt["seconds"] = time.monotonic()-s
    record = dict(receipt=receipt, data=d)
    return dict(receipt,sha256=pair.save(pair.DEST/(key+"_"+arm+".json.gz"),record))


def historical_labels(train,meta):
    """All 800 training records, including every failed and rejected visit."""
    p = pair.MODEL
    scale = [[b-a for a,b in zip(*p["bounds"])],[2*x for x in p["delta"]]]
    data = {}
    for case in train:
        key = case["case_id"]
        d = get_record(meta[key],key,case)
        check(d["row"]["controller"]["policy_sha256"]==POLICY and
              len(d["plans"])==len(d["labels"])>0,"label identity or count")
        rows = []
        for j, (obs,raw,target,grade,detail) in enumerate(d["labels"]):
            check(grade in pc.LABEL_STATUSES and (not j or obs[-6:]==d["plans"][j-1][1])
                  and d["plans"][j][0]==48*j, "recorded label mismatch")
            r = metrics(target,d["plans"][j][1],grade,raw,scale[int(j>0)],j)
            r.update(obs_sha=sha(dump(obs)),raw_sha=sha(dump(raw)),teacher_status=detail["teacher_status"])
            rows.append(r)
        data[key] = dict(source=meta[key][1], scenario=case["scenario_id"], labels=rows,
                         outcome=d["row"]["failure_category"], G=d["row"]["G"],
                         fold="internal_holdout" if key[:-2] in p["holdout_scenarios"] else "fit")
    check(len(data)==800,"training denominator")
    return pair.save(pair.DEST/"labels.json.gz",dict(id=pair.EID, records=data))


def schedule(arg):
    model, specs, frozen = pair.inputs(arg)
    train = read(arg.history/"app/train.json")
    previous = read(arg.previous/"manifest.json",OLD_MANIFEST)
    index = read(arg.previous/"index.json",OLD_INDEX)
    check(index["id"] == previous["id"] and len(index["rows"])==142 and
          all(previous[k]==frozen[k] for k in ("inputs","physical","policy_file","panel","config")),
          "previous trial mismatch")
    cases = make_cases(CFG,train)
    tasks = queue(frozen["panel"]["rows"],cases)
    lookup = {q["case_id"]:q for q in cases}
    lookup.update({k:v[0] for k,v in specs.items()})
    sources = {}
    histories = {}
    for arm,r,h in (("TT",0,R0_INDEX),("ST",9,INDEX)):
        folder = arg.history/"results/morph"/f"round_{r:02d}"
        ix = read(folder/"index.json",h)
        hashes = {x["case_id"]:x["record_sha256"] for x in ix["records"]}
        check(len(ix["records"])==len(hashes)==800 and set(hashes)=={x["case_id"] for x in train},
              "archive incomplete")
        check(r==0 or ix["binding"]==BINDING,"wrong R9")
        sources[arm] = {k:(folder,value,ix["binding"]) for k,value in hashes.items()}
        histories[arm] = dict(index_sha=h,binding=ix["binding"],records=hashes)
    manifest = dict(spec=SPEC, frozen=frozen, previous_index=OLD_INDEX, previous_manifest=OLD_MANIFEST,
                    prior_run=index["id"], cases=lookup, queue=tasks, historical=histories,
                    teacher_sha=teacher_model()["sha256"], grid_sha=sha(dump(cases)),
                    versions_equal=previous["versions"]==frozen["versions"],
                    code={p.name:sha(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")})
    manifest["id"] = sha(dump(manifest))
    return model,manifest,sources,train


def run(arg):
    start = time.monotonic()
    check(1<=arg.workers<=min(44,len(os.sched_getaffinity(0))), "invalid worker count")
    model,m,refs,train = schedule(arg)
    out = arg.out
    out.mkdir(exist_ok=False)
    pair.save(out/"manifest.json",m)
    print("READY",m["id"],len(m["queue"]),m["grid_sha"],flush=True)
    pool = ProcessPoolExecutor(max_workers=arg.workers,mp_context=multiprocessing.get_context("spawn"),
                               initializer=pair.init,initargs=(out,model,m["id"]))
    results = []
    try:
        futures = {}
        for task in m["queue"]:
            group,k,arm = task
            origin = None if group=="grid" else refs[arm][k]
            futures[pool.submit(fly,task,m["cases"][k],origin)] = task
        ledger = pool.submit(historical_labels,train,refs["ST"])
        for f in as_completed(futures):
            r = f.result()
            check(tuple(r[k] for k in ("group","key","arm"))==futures[f],"worker mismatch")
            results.append(r)
            print("RETURN",len(results),r["key"],r["arm"],r["outcome"],round(r["seconds"],1),flush=True)
        verify_returns(results,m["queue"])
        labels = ledger.result()
        result = dict(id=m["id"],rows=results,labels=labels,wall_s=time.monotonic()-start)
        print("COMPLETE",pair.save(out/"index.json",result),result["wall_s"],flush=True)
    except BaseException:
        pair.save(out/"error.json",dict(traceback=traceback.format_exc(),completed=results))
        for child in list((pool._processes or {}).values()):
            if child.is_alive():
                child.terminate()
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("history","panel","previous","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--source",required=True)
    run(parser.parse_args())
