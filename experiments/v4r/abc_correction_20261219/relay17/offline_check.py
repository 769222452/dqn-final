"""Portable, read-only audit. Use Python 3.10+ on the delivered ZIP; no simulator or NumPy required."""
import gzip
import hashlib
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict

BACKBONE = "10754cbb311303702c06fe6c425e426f0c3b81f382b92a29e05259b47ec3dd47"
P0_KEY = "9da59639ee7ca2037097078934a76b13442dc4e54d43bd01735daf105e14fd58"
P0_MODEL = "46ae439df871fb28abe86bae185dd7f20a715ed5414f65a7cae873caff83f03e"
PANEL = "5a5c04412b4454f01cc95c34b394fdb70784c110ad0019fcf44513bc66236170"
PHYSICS = "89781e2350194faf76cbb74b285810670ea02bc086ae3c0eec331590761e18a9"
CORE = "dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd"
TRAINING = "4feaece47dd38f9e8256878466594dde2aec95dcc971ebf0daf668dc389527f9"
FIT = list(range(45312000, 45312120))


def check(test, why):
    if not test:
        raise ValueError(why)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(d):
    return sha(json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def without_hash(d):
    return digest({k:v for k,v in d.items() if k != "sha256"})


def safe(name):
    return bool(name) and not (set(name.split("/")) & {"", ".", ".."}) and not set("\\:\0").intersection(name)


def unique(pairs):
    d = dict(pairs)
    check(len(d)==len(pairs), "duplicate JSON field")
    return d


def parse(b):
    return json.loads(b, object_pairs_hook=unique)


def nearest(levels, v):
    ds = [abs(t-v) for t in levels]
    bound = min(ds) + 1e-12
    return next(i for i,d in enumerate(ds) if d <= bound)


def endpoint(d, case):
    r = d["row"]
    steps, exe = d["steps"], d["execution"]
    last = steps[-1]
    s, t = r["evidence_stats"], case["target"]
    check(r["seed"]==case["scenario"]["seed"] and r["scenario_id"]==case["scenario_id"] and
          r["case_id"]==case["case_id"] and r["level"]=="L2" and r["target"]==t["name"] and
          r["target_range_km"]==t["range_km"] and r["target_speed_mps"]==t["speed_mps"], "identity")
    check(len(steps)==len(exe)==s["attempted_steps"] and 0<len(exe)<=400 and not d["labels"], "steps")
    check(len(d["plans"])==(len(exe)+15)//16 and len(d["requests"])==(len(exe)+3)//4, "plan count")
    check(r["controller"]["morph"] is True and r["controller"]["policy_sha256"]==BACKBONE and
          r["controller"]["geometry"] is None and d["start_index"]==exe[0]["source"]==1262, "controller")
    check(s["oracle_accepted"]==s["oracle_attempts"]==0 and not any(s["oracle_solver_calls"].values()),
          "unexpected fallback")
    committed = 0
    channels = Counter()
    for i, (x,e) in enumerate(zip(steps,exe)):
        check(e["t"]==3*i and x[:2]==[e["t"],e["end"]] and
              x[6:11]==[e["cl_target"],e["requested_w"],e["source"],e["target"],e["switches"]] and
              x[-1]==e["reason"]==(r["reason"] if i==len(exe)-1 else None) and
              all(type(v) is int and 0<=v<2091 for v in x[8:10]), "execution log")
        j = e["certified_index"]
        if e["committed"] is True:
            check(e["end"]==3*(i+1) and type(j) is int and 0<=j<len(d["certified_cl_values"]) and
                  d["certified_cl_values"][j]==e["certified_cl"] and e["channel"], "committed action")
            committed += 1
            channels[e["channel"]] += 1
        else:
            check(e["committed"] is False and i==len(exe)-1 and e["end"]==3*i and
                  j is e["certified_cl"] is e["channel"] is None, "rejected step")
    check(committed==s["committed_steps"] and dict(channels)==r["channels"]==s["channels"] and
          r["n_switches"]==exe[-1]["switches"], "execution totals")
    truth = s["actual_truth_violation_steps"] > 0
    check(0<=s["actual_truth_violation_steps"]<=committed and r["physical_violation"] is truth and
          r["exception"] is None and not r["numerical_failure"] and not s.get("nonfinite_executed_samples") and
          (min(s["minimum_margins"].values(),default=0)<-1e-7)==truth, "audit evidence")
    dr, dv = last[5]/1000-t["range_km"], last[3]-t["speed_mps"]
    check(r["range_km"]==last[5]/1000 and r["V_end"]==last[3] and r["h_end"]==last[2] and
          r["dD"]==dr==r["dD_km"] and r["dV"]==dv==r["dV_mps"] and r["t_end"]==last[1], "endpoint")
    done = last[1]==1200 and last[-1]=="END" and committed==400 and not truth
    hit = done and abs(dr)<=5 and abs(dv)<=25
    reward = -4.
    if done:
        category = "COMPLETED_HIT" if hit else "COMPLETED_MISS"
        reward = 1. if hit else -min(3.,.5*math.log2(max(1.,math.hypot(dr/5,dv/25))))
    elif truth:
        check(last[-1]=="TRUTH_VIOLATION", "violation reason")
        category = "PHYSICAL_CONSTRAINT_VIOLATION"
    elif str(last[-1]).startswith("EXECUTION_REFUSED:"):
        category = "EXECUTION_REJECTED"
    else:
        category = {"NOT_CERTIFIED":"CERTIFICATION_REJECTED",
                    "OUT_OF_DOMAIN:DomainExit":"AERODYNAMIC_MODEL_DOMAIN_EXIT"}.get(last[-1])
    check(category and r["failure_category"]==category and r["hit"] is hit and r["feasible"] is done and
          r["failed"] is r["total_failure"] is (not done) and r["G"]==r["G_end"] and abs(reward-r["G"])<=1e-12,
          "classification or reward")
    return hit


def requests(d, parent, cfg):
    lo,hi = parent["bounds"]
    prev = None
    for i,(t,u) in enumerate(d["plans"]):
        check(t==i*48 and len(u)==6 and all(a<=b<=h for a,b,h in zip(lo,u,hi)), "bound")
        if prev is not None:
            check(all(abs(x-y)<=v+1e-12 for x,y,v in zip(u,prev,parent["delta"])), "slew")
        prev = u
    wlevels,cllevels = cfg["morph_levels"],cfg["cl_levels"]
    cl0 = d["relay"]["lift"][2] if "relay" in d else d["cl_initial"]
    for i,q in enumerate(d["requests"]):
        u = d["plans"][i//4][1]
        e = d["execution"][4*i]
        w = u[3+int(i*12>=400)+int(i*12>=800)]
        j = nearest(wlevels,w)
        a = q["action"]
        check(i*12==q["t"] and q["retained"]==u and w==q["continuous_w"] and q["requested_w"]==wlevels[j] and
              type(a) is int and 0<=a<len(cllevels)*len(wlevels) and a%len(wlevels)==j and
              q["delta_cl"]==cllevels[a//len(wlevels)], "action")
        if cl0 is not None:
            k = nearest(cllevels,q["continuous_cl"]-cl0)
            low,high = cfg["cl_clip"]
            check(k==a//len(wlevels) and e["cl_target"]==min(high,max(low,cl0+cllevels[k])), "CL action")
        cl0 = e["cl_target"]
        check(all(v["requested_w"]==q["requested_w"] and v["cl_target"]==cl0
                  for v in d["execution"][4*i:4*i+4]), "command mismatch")


def record(z, role, case, key, model, parent, actions):
    d = z["data"]
    check(z["role"]==role and z["case"]==case and z["key"]==key and z["model"]==model and
          z["backbone"]==BACKBONE and z["digest"]==digest(d), "flight binding")
    hit = endpoint(d,case)
    requests(d,parent,actions)
    return hit


def verify_fit(obj, cases, parent, actions):
    warning = obj("relay17/warning.json")
    check(warning["fit_seeds"]==FIT and warning["source_key"]==P0_KEY and warning["source_model"]==P0_MODEL and
          warning["parent"]==BACKBONE and set(warning["heads"])==set(map(str,range(0,1200,48))), "forecast sources")
    hashes = []
    for k in FIT:
        z = obj(f"p0_fit/flights/base/{k}.json.gz")
        record(z,"base",cases[k],P0_KEY,P0_MODEL,parent,actions)
        check(not z["data"]["row"]["failed"] and len(z["data"]["trace"])==25, "incomplete predictor training row")
        hashes.append([k,z["digest"]])
    check(digest(hashes)==warning["data_sha256"]==TRAINING, "predictor training panel")


def verify_archive(obj, files, idx):
    protocol=obj("output/protocol.json")
    complete=obj("output/complete.json")
    frozen=obj("output/frozen.json")
    cohort=obj("output/cohorts.json")
    check(digest(cohort)==protocol["cohorts"]==PANEL and cohort==obj("reference/cohorts.json"), "cohorts")
    cases={r["scenario"]["seed"]:r for rows in cohort.values() for r in rows}
    ids={group:[r["scenario"]["seed"] for r in rows] for group,rows in cohort.items()}
    check(len(cases)==280 and ids["fit"]==FIT, "fit group")
    parent=obj("reference/policies/final.json")
    ref=obj("reference/protocol.json")
    check(digest(ref)=="8c1eae5dd936021210384f494d839582e5bee1502f2b1727b13588ff9d545da5" and
          idx["physics_commit"]==ref["core"]==CORE and protocol["physics"]==ref["archived_physics"]==PHYSICS,
          "physics and parent protocol")
    check(parent==frozen["backbone"] and without_hash(parent)==parent["sha256"]==protocol["parent"]==BACKBONE,
          "backbone")
    key=digest(protocol)
    check(key==complete["trained"]==frozen["run"]==idx["protocol"] and
          complete["model"]==frozen["sha256"]==without_hash(frozen), "checkpoint")
    check(frozen["warning"]==obj("relay17/warning.json") and idx["experiment"]==protocol["run_source"],
          "prediction and source")
    check(protocol["workers"]==96 and complete["job"]==idx["job"] and complete["flights"]==idx["flights"] and
          complete["accessed_test"] is False and complete["fit_replay"]==120 and complete["reload"]==3,
          "run identity")
    allocation=obj(f"output/allocation_{complete['job']}.json")
    check(allocation["job"]==complete["job"] and allocation["protocol"]==key and
          len(set(allocation["affinity"]))>=96 and 1<=complete["workers"]<=96, "allocation")
    for item in (protocol, frozen):
        for f,h in item["files"].items():
            check(files["relay17/"+f]==h,f"code mismatch {f}")
    actions=ref["cfg"]["actions"]
    verify_fit(obj,cases,parent,actions)
    spec=protocol["search"]
    check(spec["seed"]==idx["seed"]==17 and spec["test"] is False and protocol["fit"]==FIT and
          protocol["design"]==digest(spec) and len(spec["options"])==26 and len(spec["diagnostics"])==39,
          "search definition")
    rules={"base":{"mode":"base"}, "final":frozen["rule"], "reload":frozen["rule"]}
    probes={f"a{i:02}":{"mode":"probe","action":a} for i,a in enumerate(spec["options"])}
    diagnostics={f"d{i:02}":{"mode":"forced","start":t,"action":a} for i,(t,a) in enumerate(spec["diagnostics"])}
    rules.update(probes)
    rules.update(diagnostics)
    policies={}
    for role,rule in rules.items():
        policy=obj(f"output/policies/{role}.json")
        check(policy==dict(role=role,key=key,parent=BACKBONE,rule=rule), "policy "+role)
        policies[role]=digest(policy)
    rows=defaultdict(dict)
    paths={}
    flights=set()
    def batch(tag,roles,seeds):
        doc=obj(f"output/receipts/{tag}.json")
        check(doc["protocol"]==key and doc["tag"]==tag and set(doc["records"])==set(roles),tag+" scope")
        for role, group in doc["records"].items():
            check([r["seed"] for r in group]==seeds, f"{tag} {role} seed mismatch")
            for r in group:
                k=r["seed"]
                name=f"output/flights/{role}/{k}.json.gz"
                check(name not in flights and files[name]==r["sha256"],name)
                flights.add(name)
                try:
                    z=obj(name)
                    hit=record(z,role,cases[k],key,policies[role],parent,actions)
                    d=z["data"]
                    a=d["row"]
                    log=d["relay"]
                    check(r["hit"] is hit and r["physical"] is a["physical_violation"] and
                          r["failed"] is a["failed"] and r["category"]==a["failure_category"] and
                          r["G"]==a["G"] and r["seconds"]==a["wall_s"] and r["dd"]==a["dD_km"] and
                          r["dv"]==a["dV_mps"], "receipt")
                    check(r["active"]==log["active"] and r["touched"]==log["touched"]==len(log["samples"]) and
                          r["different"]==log["different"]==sum(x[4]!=x[5] for x in log["samples"]), "selection")
                    paths[role,k]=digest([d[f] for f in ("plans","steps","execution","requests","certified_cl_values")])
                except Exception as exc:
                    raise ValueError(name+" verification failed") from exc
                rows[role][k]=r
    batch("baseline",["base"],FIT)
    alert=[k for k in FIT if rows["base"][k]["active"]]
    check(0<len(alert)==complete["training_alerts"]<=45,"training gate")
    batch("actions",probes,alert)
    heads={}
    for t in (288,528,912):
        keys=[k for k in alert if rows["base"][k]["active"][0]==t]
        allowed=[m for m in probes if all(not rows[m][k]["failed"] and not rows[m][k]["physical"] for k in keys)]
        heads[str(t)]=[]
        for k in keys:
            original=rows["base"][k]
            x=original["active"][1]
            check(all(rows[m][k]["active"]==[t,x,probes[m]["action"]] for m in probes),"different alert state")
            if allowed:
                heads[str(t)].append([x,[rows[m][k]["G"]-original["G"] for m in allowed],
                                      [probes[m]["action"] for m in allowed]])
    check(frozen["rule"]==dict(mode="policy",heads=heads), "reconstructed training advantages")
    batch("fit",["final"],FIT)
    replay=obj("output/replay.json")
    check(set(replay)==set(map(str,FIT)), "fit replay coverage")
    for k in FIT:
        now=rows["final"][k]["active"]
        which="base" if not now or not any(now[2]) else next(m for m,a in probes.items()if a["action"]==now[2])
        check(replay[str(k)]==which and paths["final",k]==paths[which,k],"fit trajectory")
    chosen=[k for k in FIT if replay[str(k)]!="base"]
    reload_seeds=(chosen+[k for k in FIT if k not in chosen])[:3]
    batch("reload",["reload"],reload_seeds)
    check(all(paths["reload",k]==paths["final",k] for k in reload_seeds), "reload")
    for part in ("hold","dev"):
        batch(part,["base","final"],ids[part])
    for k in cases:
        a,b=rows["base"][k]["active"],rows["final"][k]["active"]
        check((a is b is None) or (a and b and a[:2]==b[:2]),"first alert not paired")
        if not b or not any(b[2]):
            check(paths["final",k]==paths["base",k],"no-change trajectory")
    misses=[k for k in ids["dev"] if not rows["base"][k]["hit"]]
    check(len(misses)==19 and complete["diagnostic"]==len(misses)*len(diagnostics), "diagnostic cohort")
    batch("diagnostic",diagnostics,misses)
    check(flights=={n for n in files if n.startswith("output/flights/")} and len(flights)==complete["flights"],
          "missing or extra flights")
    check({n for n in files if n.startswith("p0_fit/")}=={f"p0_fit/flights/base/{k}.json.gz" for k in FIT},
          "unexpected predictor input")
    for panel in ("fit","hold","dev"):
        pairs=Counter((rows["base"][k]["hit"],rows["final"][k]["hit"]) for k in ids[panel])
        print(panel,"base",pairs[True,False]+pairs[True,True],"final",pairs[False,True]+pairs[True,True],
              "gained",pairs[False,True],"lost",pairs[True,False],"N",len(ids[panel]))
    print("VERIFIED",len(flights),"flights",len(files),"members",complete["job"])


def verify(path):
    with zipfile.ZipFile(path) as z:
        def obj(name):
            b=z.read(name)
            return parse(gzip.decompress(b) if name.endswith(".gz") else b)
        idx=obj("manifest.json")
        files=idx["files"]
        names=z.namelist()
        check(idx["schema"]=="relay17_evidence/1" and len(set(names))==len(names)==len(files)+1 and
              set(names)==set(files)|{"manifest.json"} and len(set(p.casefold() for p in names))==len(names),
              "ZIP inventory")
        for n,h in files.items():
            check(safe(n) and sha(z.read(n))==h,"member "+n)
        verify_archive(obj,files,idx)


if __name__=="__main__":
    verify(sys.argv[1])